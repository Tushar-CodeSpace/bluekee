mod local_ops;
mod manifest;
mod model_ref;
mod registry;

use std::collections::HashSet;
use std::path::Path;

use chrono::{DateTime, Utc};
use sha2::{Digest, Sha256};

use crate::config::Config;
use crate::error::{BluekeeError, Result};

pub use manifest::{
    LocalModelRecord, MEDIA_TYPE_LICENSE, MEDIA_TYPE_MODEL, MEDIA_TYPE_PARAMS, MEDIA_TYPE_SYSTEM,
    MEDIA_TYPE_TEMPLATE, Manifest, ModelSource, PullProgress, ResolvedModel, digest_to_filename,
    inspect_gguf_header, short_digest,
};
use manifest::{collect_files_recursive, guess_quant_from_name};
pub use model_ref::ModelRef;

#[derive(Debug, Clone)]
pub struct ModelStore {
    config: Config,
    http: reqwest::Client,
}

impl ModelStore {
    pub fn new(config: Config) -> Self {
        let http = reqwest::Client::builder()
            .user_agent(format!("bluekee/{}", crate::config::VERSION))
            .build()
            .unwrap_or_default();
        Self { config, http }
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn list_models(&self) -> Result<Vec<ResolvedModel>> {
        let mut models = Vec::new();
        let mut seen = HashSet::new();

        // 1. Bluekee local imported GGUFs
        let local_root = self.config.local_dir();
        if local_root.is_dir() {
            let mut files = Vec::new();
            collect_files_recursive(&local_root, &mut files);
            for path in files {
                if path.extension().and_then(|e| e.to_str()) != Some("json") {
                    continue;
                }
                if let Ok(model) = self.load_local_record(&path)
                    && seen.insert(model.name.clone())
                {
                    models.push(model);
                }
            }
        }

        // 2. Bluekee pulled manifests
        self.scan_manifest_store(
            &self.config.models_dir,
            ModelSource::Bluekee,
            &mut seen,
            &mut models,
        );

        // 3. External read-only Ollama stores
        for dir in &self.config.external_ollama_dirs {
            self.scan_manifest_store(dir, ModelSource::ExternalOllama, &mut seen, &mut models);
        }

        models.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(models)
    }

    pub fn resolve(&self, name_or_path: &str) -> Result<ResolvedModel> {
        let trimmed = name_or_path.trim();

        // Direct path to a GGUF file!
        let direct_path = Path::new(trimmed);
        if (trimmed.ends_with(".gguf") || direct_path.is_absolute() || trimmed.starts_with("./"))
            && direct_path.is_file()
        {
            return self.resolve_direct_gguf(direct_path);
        }

        let mref = ModelRef::parse(trimmed)?;

        // 1. Check Bluekee local imports
        let local_manifest = self.config.local_dir().join(mref.local_rel_path());
        if local_manifest.is_file() {
            return self.load_local_record(&local_manifest);
        }

        // 2. Check Bluekee pulled manifests
        let bk_manifest = self.config.manifests_dir().join(mref.manifest_rel_path());
        if bk_manifest.is_file() {
            return self.load_ollama_manifest(
                &self.config.models_dir,
                &bk_manifest,
                &mref,
                ModelSource::Bluekee,
            );
        }

        // 3. Check external Ollama stores
        for dir in &self.config.external_ollama_dirs {
            let ext_manifest = dir.join("manifests").join(mref.manifest_rel_path());
            if ext_manifest.is_file() {
                return self.load_ollama_manifest(
                    dir,
                    &ext_manifest,
                    &mref,
                    ModelSource::ExternalOllama,
                );
            }
        }

        Err(BluekeeError::ModelNotFound(mref.display_name()))
    }

    fn gc_unreferenced_blobs(&self) -> Result<()> {
        let mut referenced = HashSet::new();

        // Blobs referenced by Bluekee pulled manifests
        let manifests_dir = self.config.manifests_dir();
        if manifests_dir.is_dir() {
            let mut files = Vec::new();
            collect_files_recursive(&manifests_dir, &mut files);
            for path in files {
                if let Ok(bytes) = std::fs::read(&path)
                    && let Ok(manifest) = serde_json::from_slice::<Manifest>(&bytes)
                {
                    referenced.insert(digest_to_filename(&manifest.config.digest));
                    for l in manifest.layers {
                        referenced.insert(digest_to_filename(&l.digest));
                    }
                }
            }
        }

        // Blobs referenced by copied local imports
        let local_dir = self.config.local_dir();
        if local_dir.is_dir() {
            let mut files = Vec::new();
            collect_files_recursive(&local_dir, &mut files);
            for path in files {
                if let Ok(bytes) = std::fs::read(&path)
                    && let Ok(rec) = serde_json::from_slice::<LocalModelRecord>(&bytes)
                    && rec.copied_blob
                {
                    referenced.insert(digest_to_filename(&rec.digest));
                }
            }
        }

        let blobs_dir = self.config.blobs_dir();
        if blobs_dir.is_dir() {
            for entry in std::fs::read_dir(&blobs_dir)? {
                let entry = entry?;
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if fname.starts_with("sha256-")
                    && !fname.ends_with(".part")
                    && !referenced.contains(fname)
                {
                    let _ = std::fs::remove_file(&path);
                }
            }
        }
        Ok(())
    }

    fn scan_manifest_store(
        &self,
        store_root: &Path,
        source: ModelSource,
        seen: &mut HashSet<String>,
        out: &mut Vec<ResolvedModel>,
    ) {
        let manifests_root = store_root.join("manifests");
        if !manifests_root.is_dir() {
            return;
        }
        let mut files = Vec::new();
        collect_files_recursive(&manifests_root, &mut files);
        for path in files {
            let Ok(rel) = path.strip_prefix(&manifests_root) else {
                continue;
            };
            let comps: Vec<&str> = rel
                .components()
                .filter_map(|c| c.as_os_str().to_str())
                .collect();
            let [reg, ns, model, tag] = comps.as_slice() else {
                continue;
            };
            let mref = ModelRef {
                registry: (*reg).to_string(),
                namespace: (*ns).to_string(),
                model: (*model).to_string(),
                tag: (*tag).to_string(),
            };
            let name = mref.display_name();
            if seen.contains(&name) {
                continue;
            }
            if let Ok(resolved) = self.load_ollama_manifest(store_root, &path, &mref, source) {
                seen.insert(name);
                out.push(resolved);
            }
        }
    }

    fn load_ollama_manifest(
        &self,
        store_root: &Path,
        manifest_path: &Path,
        mref: &ModelRef,
        source: ModelSource,
    ) -> Result<ResolvedModel> {
        let raw = std::fs::read(manifest_path)?;
        let manifest: Manifest = serde_json::from_slice(&raw)?;
        let modified_at = std::fs::metadata(manifest_path)?
            .modified()
            .map(DateTime::<Utc>::from)
            .unwrap_or_else(|_| Utc::now());

        let blobs_dir = store_root.join("blobs");
        let model_layer = manifest
            .layers
            .iter()
            .find(|l| l.media_type == MEDIA_TYPE_MODEL)
            .ok_or_else(|| {
                BluekeeError::Other(anyhow::anyhow!(
                    "manifest for '{}' has no model layer",
                    mref.display_name()
                ))
            })?;

        let gguf_path = blobs_dir.join(digest_to_filename(&model_layer.digest));
        if !gguf_path.is_file() {
            return Err(BluekeeError::Other(anyhow::anyhow!(
                "missing blob '{}' for model '{}'",
                model_layer.digest,
                mref.display_name()
            )));
        }

        let read_layer_text = |media_type: &str| -> Option<String> {
            let layer = manifest
                .layers
                .iter()
                .find(|l| l.media_type == media_type)?;
            let p = blobs_dir.join(digest_to_filename(&layer.digest));
            std::fs::read_to_string(p).ok()
        };

        let system = read_layer_text(MEDIA_TYPE_SYSTEM).map(|s| s.trim().to_string());
        let template = read_layer_text(MEDIA_TYPE_TEMPLATE);
        let license = read_layer_text(MEDIA_TYPE_LICENSE);
        let parameters = read_layer_text(MEDIA_TYPE_PARAMS)
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());

        let total_size: u64 = manifest.layers.iter().map(|l| l.size).sum();
        let meta = inspect_gguf_header(&gguf_path).unwrap_or_default();
        let quantization = meta.quantization.unwrap_or_else(|| {
            guess_quant_from_name(&mref.tag).unwrap_or_else(|| "unknown".into())
        });

        Ok(ResolvedModel {
            name: mref.display_name(),
            digest: model_layer.digest.clone(),
            size: total_size,
            modified_at,
            gguf_path,
            source,
            manifest_path: manifest_path.to_path_buf(),
            system,
            template,
            parameters,
            license,
            messages: Vec::new(),
            parent_model: None,
            architecture: meta.architecture.unwrap_or_else(|| "unknown".into()),
            quantization,
            context_length: meta.context_length,
            general_name: meta.general_name,
        })
    }

    fn load_local_record(&self, path: &Path) -> Result<ResolvedModel> {
        let raw = std::fs::read(path)?;
        let rec: LocalModelRecord = serde_json::from_slice(&raw)?;
        if !rec.gguf_path.is_file() {
            return Err(BluekeeError::ModelNotFound(format!(
                "{} (missing file {})",
                rec.name,
                rec.gguf_path.display()
            )));
        }
        let meta = inspect_gguf_header(&rec.gguf_path).unwrap_or_default();
        let file_name = rec
            .gguf_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");
        let quantization = meta.quantization.unwrap_or_else(|| {
            guess_quant_from_name(file_name).unwrap_or_else(|| "unknown".into())
        });

        Ok(ResolvedModel {
            name: rec.name,
            digest: rec.digest,
            size: rec.size,
            modified_at: rec.modified_at,
            gguf_path: rec.gguf_path,
            source: ModelSource::BluekeeLocal,
            manifest_path: path.to_path_buf(),
            system: rec.system,
            template: rec.template,
            parameters: rec.parameters,
            license: rec.license,
            messages: rec.messages,
            parent_model: rec.parent_model,
            architecture: meta.architecture.unwrap_or_else(|| "unknown".into()),
            quantization,
            context_length: meta.context_length,
            general_name: meta.general_name,
        })
    }

    fn resolve_direct_gguf(&self, path: &Path) -> Result<ResolvedModel> {
        let abs = std::fs::canonicalize(path)?;
        let fs_meta = std::fs::metadata(&abs)?;
        let modified_at = fs_meta
            .modified()
            .map(DateTime::<Utc>::from)
            .unwrap_or_else(|_| Utc::now());
        let gguf_meta = inspect_gguf_header(&abs)?;
        let file_name = abs
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("local.gguf");
        let quantization = gguf_meta.quantization.unwrap_or_else(|| {
            guess_quant_from_name(file_name).unwrap_or_else(|| "unknown".into())
        });

        // Fast synthetic digest for direct path (avoid hashing gigabytes on startup).
        let mut hasher = Sha256::new();
        hasher.update(abs.to_string_lossy().as_bytes());
        hasher.update(fs_meta.len().to_le_bytes());
        let digest = format!("sha256:{}", hex::encode(hasher.finalize()));

        Ok(ResolvedModel {
            name: abs.display().to_string(),
            digest,
            size: fs_meta.len(),
            modified_at,
            gguf_path: abs.clone(),
            source: ModelSource::BluekeeLocal,
            manifest_path: abs,
            system: None,
            template: None,
            parameters: None,
            license: None,
            messages: Vec::new(),
            parent_model: None,
            architecture: gguf_meta.architecture.unwrap_or_else(|| "unknown".into()),
            quantization,
            context_length: gguf_meta.context_length,
            general_name: gguf_meta.general_name,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuses_external_ollama_store_read_only() {
        let root = std::env::temp_dir().join(format!("bluekee-store-{}", uuid::Uuid::new_v4()));
        let bk_dir = root.join("bluekee");
        let ol_dir = root.join("ollama");
        let m_dir = ol_dir.join("manifests/registry.ollama.ai/library/tiny");
        let b_dir = ol_dir.join("blobs");
        std::fs::create_dir_all(&m_dir).unwrap();
        std::fs::create_dir_all(&b_dir).unwrap();

        let blob_bytes = b"not-a-real-gguf-header";
        let digest = format!("sha256:{}", hex::encode(Sha256::digest(blob_bytes)));
        std::fs::write(b_dir.join(digest_to_filename(&digest)), blob_bytes).unwrap();

        let manifest = Manifest {
            schema_version: 2,
            media_type: None,
            config: manifest::ManifestLayer {
                media_type: "application/vnd.docker.container.image.v1+json".into(),
                digest: digest.clone(),
                size: blob_bytes.len() as u64,
            },
            layers: vec![manifest::ManifestLayer {
                media_type: MEDIA_TYPE_MODEL.into(),
                digest: digest.clone(),
                size: blob_bytes.len() as u64,
            }],
        };
        std::fs::write(m_dir.join("q4_0"), serde_json::to_vec(&manifest).unwrap()).unwrap();

        let cfg = Config {
            models_dir: bk_dir,
            external_ollama_dirs: vec![ol_dir],
            host: "127.0.0.1:0".into(),
            default_keep_alive: std::time::Duration::from_secs(60),
            threads: 2,
            max_loaded_models: 1,
            prefill_chunk: 128,
            streaming: false,
            streaming_layers: None,
        };
        let store = ModelStore::new(cfg);

        let models = store.list_models().unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "tiny:q4_0");
        assert_eq!(models[0].source, ModelSource::ExternalOllama);
        assert_eq!(models[0].quantization, "Q4_0");

        let resolved = store.resolve("tiny:q4_0").unwrap();
        assert_eq!(resolved.digest, digest);

        // Must refuse to delete models owned by external Ollama.
        assert!(matches!(
            store.delete("tiny:q4_0"),
            Err(BluekeeError::ReadOnlyModel(_))
        ));

        let _ = std::fs::remove_dir_all(&root);
    }
}
