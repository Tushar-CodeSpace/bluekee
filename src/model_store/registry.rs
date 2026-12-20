use std::path::Path;

use futures_util::StreamExt;
use tokio::io::AsyncWriteExt;
use tokio::sync::mpsc;

use super::ModelStore;
use super::manifest::ModelSource;
use super::manifest::{
    Manifest, ManifestLayer, PullProgress, ResolvedModel, digest_to_filename, hash_file_sha256,
    short_digest,
};
use super::model_ref::ModelRef;
use crate::error::{BluekeeError, Result};

impl ModelStore {
    pub async fn pull(
        &self,
        name: &str,
        progress_tx: Option<mpsc::Sender<PullProgress>>,
    ) -> Result<ResolvedModel> {
        let mref = ModelRef::parse(name)?;
        emit(
            &progress_tx,
            PullProgress {
                status: "pulling manifest".into(),
                digest: None,
                total: None,
                completed: None,
            },
        )
        .await;

        let manifest_url = format!(
            "https://{}/v2/{}/{}/manifests/{}",
            mref.registry, mref.namespace, mref.model, mref.tag
        );
        let resp = self
            .http
            .get(&manifest_url)
            .header(
                "Accept",
                "application/vnd.docker.distribution.manifest.v2+json",
            )
            .send()
            .await
            .map_err(|e| BluekeeError::Registry(format!("failed to fetch manifest: {e}")))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(BluekeeError::Registry(format!(
                "manifest fetch failed ({status}): {body}"
            )));
        }

        let manifest_bytes = resp
            .bytes()
            .await
            .map_err(|e| BluekeeError::Registry(format!("failed to read manifest body: {e}")))?;
        let manifest: Manifest = serde_json::from_slice(&manifest_bytes).map_err(|e| {
            BluekeeError::Registry(format!("invalid manifest JSON from registry: {e}"))
        })?;

        let blobs_dir = self.config.blobs_dir();
        tokio::fs::create_dir_all(&blobs_dir).await?;

        // Pull config blob + all layers.
        let mut all_layers = Vec::with_capacity(manifest.layers.len() + 1);
        all_layers.push(manifest.config.clone());
        all_layers.extend(manifest.layers.clone());

        for layer in &all_layers {
            self.pull_blob(&mref, layer, &blobs_dir, &progress_tx)
                .await?;
        }

        emit(
            &progress_tx,
            PullProgress {
                status: "writing manifest".into(),
                digest: None,
                total: None,
                completed: None,
            },
        )
        .await;

        let manifest_path = self.config.manifests_dir().join(mref.manifest_rel_path());
        if let Some(parent) = manifest_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        tokio::fs::write(&manifest_path, &manifest_bytes).await?;

        emit(
            &progress_tx,
            PullProgress {
                status: "success".into(),
                digest: None,
                total: None,
                completed: None,
            },
        )
        .await;

        self.load_ollama_manifest(
            &self.config.models_dir,
            &manifest_path,
            &mref,
            ModelSource::Bluekee,
        )
    }

    async fn pull_blob(
        &self,
        mref: &ModelRef,
        layer: &ManifestLayer,
        blobs_dir: &Path,
        progress_tx: &Option<mpsc::Sender<PullProgress>>,
    ) -> Result<()> {
        let filename = digest_to_filename(&layer.digest);
        let final_path = blobs_dir.join(&filename);
        let part_path = blobs_dir.join(format!("{filename}.part"));

        // If the blob already exists in Bluekee's store, skip download.
        if final_path.is_file() {
            emit(
                progress_tx,
                PullProgress {
                    status: format!("pulling {}", short_digest(&layer.digest)),
                    digest: Some(layer.digest.clone()),
                    total: Some(layer.size),
                    completed: Some(layer.size),
                },
            )
            .await;
            return Ok(());
        }

        // Check if any external Ollama store already has this exact blob (avoid re-downloading!).
        for ext in &self.config.external_ollama_dirs {
            let ext_blob = ext.join("blobs").join(&filename);
            if ext_blob.is_file() {
                // Hardlink if same filesystem, otherwise copy.
                if std::fs::hard_link(&ext_blob, &final_path).is_err() {
                    tokio::fs::copy(&ext_blob, &final_path).await?;
                }
                emit(
                    progress_tx,
                    PullProgress {
                        status: format!("reusing {}", short_digest(&layer.digest)),
                        digest: Some(layer.digest.clone()),
                        total: Some(layer.size),
                        completed: Some(layer.size),
                    },
                )
                .await;
                return Ok(());
            }
        }

        let blob_url = format!(
            "https://{}/v2/{}/{}/blobs/{}",
            mref.registry, mref.namespace, mref.model, layer.digest
        );

        let existing_len = tokio::fs::metadata(&part_path)
            .await
            .map(|m| m.len())
            .unwrap_or(0);

        let mut req = self.http.get(&blob_url);
        let resuming = existing_len > 0 && existing_len < layer.size;
        if resuming {
            req = req.header("Range", format!("bytes={existing_len}-"));
        }

        let resp = req
            .send()
            .await
            .map_err(|e| BluekeeError::Registry(format!("blob download failed: {e}")))?;

        let status = resp.status();
        let (mut file, mut completed) =
            if resuming && status == reqwest::StatusCode::PARTIAL_CONTENT {
                let f = tokio::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&part_path)
                    .await?;
                (f, existing_len)
            } else if status.is_success() {
                let f = tokio::fs::File::create(&part_path).await?;
                (f, 0u64)
            } else {
                let body = resp.text().await.unwrap_or_default();
                return Err(BluekeeError::Registry(format!(
                    "blob download failed ({status}) for {}: {body}",
                    layer.digest
                )));
            };

        let total = layer.size;
        let label = format!("pulling {}", short_digest(&layer.digest));
        let mut last_emit = std::time::Instant::now();
        let mut stream = resp.bytes_stream();

        while let Some(chunk_res) = stream.next().await {
            let chunk =
                chunk_res.map_err(|e| BluekeeError::Registry(format!("blob stream error: {e}")))?;
            file.write_all(&chunk).await?;
            completed += chunk.len() as u64;

            if last_emit.elapsed() >= std::time::Duration::from_millis(120) || completed >= total {
                emit(
                    progress_tx,
                    PullProgress {
                        status: label.clone(),
                        digest: Some(layer.digest.clone()),
                        total: Some(total),
                        completed: Some(completed.min(total)),
                    },
                )
                .await;
                last_emit = std::time::Instant::now();
            }
        }
        file.flush().await?;
        drop(file);

        emit(
            progress_tx,
            PullProgress {
                status: "verifying sha256 digest".into(),
                digest: Some(layer.digest.clone()),
                total: Some(total),
                completed: Some(total),
            },
        )
        .await;

        let part_clone = part_path.clone();
        let actual_digest = tokio::task::spawn_blocking(move || hash_file_sha256(&part_clone))
            .await
            .map_err(|e| BluekeeError::Other(e.into()))??
            .0;

        if actual_digest != layer.digest {
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err(BluekeeError::Registry(format!(
                "sha256 mismatch: expected {}, got {}",
                layer.digest, actual_digest
            )));
        }

        tokio::fs::rename(&part_path, &final_path).await?;
        Ok(())
    }
}

async fn emit(tx: &Option<mpsc::Sender<PullProgress>>, msg: PullProgress) {
    if let Some(tx) = tx {
        let _ = tx.send(msg).await;
    }
}
