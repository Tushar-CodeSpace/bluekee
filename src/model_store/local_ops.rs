use std::path::Path;

use chrono::Utc;
use sha2::{Digest, Sha256};

use super::ModelStore;
use super::manifest::{
    LocalModelRecord, ModelSource, ResolvedModel, cleanup_empty_parents, digest_to_filename,
    hash_file_sha256, inspect_gguf_header,
};
use super::model_ref::ModelRef;
use crate::error::{BluekeeError, Result};
use crate::modelfile::{ParsedModelfile, parse_modelfile};

impl ModelStore {
    pub fn import_gguf(
        &self,
        name: &str,
        gguf_path: &Path,
        copy: bool,
        system: Option<String>,
        template: Option<String>,
    ) -> Result<ResolvedModel> {
        let abs_path = std::fs::canonicalize(gguf_path).map_err(|e| {
            BluekeeError::BadRequest(format!(
                "cannot access GGUF file '{}': {e}",
                gguf_path.display()
            ))
        })?;
        if !abs_path.is_file() {
            return Err(BluekeeError::BadRequest(format!(
                "'{}' is not a file",
                abs_path.display()
            )));
        }

        // Validate GGUF header before registering.
        let _meta = inspect_gguf_header(&abs_path)?;
        let mref = ModelRef::parse(name)?;
        let display_name = mref.display_name();

        let (digest, size) = hash_file_sha256(&abs_path)?;

        let final_path = if copy {
            let blobs_dir = self.config.blobs_dir();
            std::fs::create_dir_all(&blobs_dir)?;
            let blob_path = blobs_dir.join(digest_to_filename(&digest));
            if !blob_path.exists() {
                std::fs::copy(&abs_path, &blob_path)?;
            }
            blob_path
        } else {
            abs_path
        };

        let record = LocalModelRecord {
            name: display_name,
            gguf_path: final_path,
            digest,
            size,
            modified_at: Utc::now(),
            system,
            template,
            license: None,
            parameters: None,
            messages: Vec::new(),
            parent_model: None,
            copied_blob: copy,
        };

        let manifest_path = self.config.local_dir().join(mref.local_rel_path());
        if let Some(parent) = manifest_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&manifest_path, serde_json::to_vec_pretty(&record)?)?;

        self.load_local_record(&manifest_path)
    }

    /// Create a zero-duplication copy/alias of an existing model (local, bluekee, or external Ollama).
    pub fn copy_model(&self, source: &str, destination: &str) -> Result<ResolvedModel> {
        let src = self.resolve(source)?;
        let dst_ref = ModelRef::parse(destination)?;
        let record = LocalModelRecord {
            name: dst_ref.display_name(),
            gguf_path: src.gguf_path,
            digest: src.digest,
            size: src.size,
            modified_at: Utc::now(),
            system: src.system,
            template: src.template,
            license: src.license,
            parameters: src.parameters,
            messages: src.messages,
            parent_model: Some(src.name),
            copied_blob: false,
        };
        let manifest_path = self.config.local_dir().join(dst_ref.local_rel_path());
        if let Some(parent) = manifest_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&manifest_path, serde_json::to_vec_pretty(&record)?)?;
        self.load_local_record(&manifest_path)
    }

    /// Create a custom model from an Ollama Modelfile text.
    pub fn create_from_modelfile(
        &self,
        name: &str,
        modelfile_text: &str,
        base_dir: Option<&Path>,
    ) -> Result<(ResolvedModel, Vec<String>)> {
        let parsed = parse_modelfile(modelfile_text)?;
        self.create_from_parsed(name, parsed, base_dir)
    }

    pub fn create_from_parsed(
        &self,
        name: &str,
        parsed: ParsedModelfile,
        base_dir: Option<&Path>,
    ) -> Result<(ResolvedModel, Vec<String>)> {
        let dst_ref = ModelRef::parse(name)?;

        // Resolve FROM as either a file path (relative to base_dir) or an existing model.
        let candidate_path = {
            let p = Path::new(&parsed.from);
            if p.is_absolute() {
                p.to_path_buf()
            } else if let Some(dir) = base_dir {
                dir.join(p)
            } else {
                p.to_path_buf()
            }
        };

        let base = if candidate_path.is_file() {
            self.resolve_direct_gguf(&candidate_path)?
        } else {
            self.resolve(&parsed.from)?
        };

        // Merge base parameters with Modelfile overrides.
        let mut merged_params = match base.parameters {
            Some(serde_json::Value::Object(m)) => m,
            _ => serde_json::Map::new(),
        };
        for (k, v) in parsed.parameters {
            merged_params.insert(k, v);
        }
        let parameters = if merged_params.is_empty() {
            None
        } else {
            Some(serde_json::Value::Object(merged_params))
        };

        let messages = if parsed.messages.is_empty() {
            base.messages
        } else {
            parsed.messages
        };

        let record = LocalModelRecord {
            name: dst_ref.display_name(),
            gguf_path: base.gguf_path,
            digest: base.digest,
            size: base.size,
            modified_at: Utc::now(),
            system: parsed.system.or(base.system),
            template: parsed.template.or(base.template),
            license: parsed.license.or(base.license),
            parameters,
            messages,
            parent_model: Some(parsed.from),
            copied_blob: false,
        };

        let manifest_path = self.config.local_dir().join(dst_ref.local_rel_path());
        if let Some(parent) = manifest_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&manifest_path, serde_json::to_vec_pretty(&record)?)?;
        let resolved = self.load_local_record(&manifest_path)?;
        Ok((resolved, parsed.warnings))
    }

    pub fn has_blob(&self, digest: &str) -> bool {
        let fname = digest_to_filename(digest);
        if self.config.blobs_dir().join(&fname).is_file() {
            return true;
        }
        self.config
            .external_ollama_dirs
            .iter()
            .any(|d| d.join("blobs").join(&fname).is_file())
    }

    pub async fn store_blob_bytes(&self, digest: &str, bytes: &[u8]) -> Result<()> {
        if !digest.starts_with("sha256:") || digest.contains("..") || digest.contains('/') {
            return Err(BluekeeError::BadRequest(format!(
                "invalid blob digest '{digest}'"
            )));
        }
        let actual = format!("sha256:{}", hex::encode(Sha256::digest(bytes)));
        if actual != digest {
            return Err(BluekeeError::BadRequest(format!(
                "blob sha256 mismatch: expected {digest}, got {actual}"
            )));
        }
        let blobs_dir = self.config.blobs_dir();
        tokio::fs::create_dir_all(&blobs_dir).await?;
        let dst = blobs_dir.join(digest_to_filename(digest));
        if !dst.exists() {
            tokio::fs::write(&dst, bytes).await?;
        }
        Ok(())
    }

    pub fn delete(&self, name: &str) -> Result<()> {
        let resolved = self.resolve(name)?;
        match resolved.source {
            ModelSource::ExternalOllama => Err(BluekeeError::ReadOnlyModel(resolved.name)),
            ModelSource::BluekeeLocal => {
                let raw = std::fs::read(&resolved.manifest_path)?;
                let rec: LocalModelRecord = serde_json::from_slice(&raw)?;
                std::fs::remove_file(&resolved.manifest_path)?;
                cleanup_empty_parents(&resolved.manifest_path, &self.config.local_dir());
                if rec.copied_blob {
                    self.gc_unreferenced_blobs()?;
                }
                Ok(())
            }
            ModelSource::Bluekee => {
                std::fs::remove_file(&resolved.manifest_path)?;
                cleanup_empty_parents(&resolved.manifest_path, &self.config.manifests_dir());
                self.gc_unreferenced_blobs()?;
                Ok(())
            }
        }
    }
}
