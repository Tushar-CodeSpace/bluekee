use std::path::{Path, PathBuf};

use candle_core::quantized::gguf_file;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{BluekeeError, Result};
use crate::modelfile::StoredMessage;

pub const MEDIA_TYPE_MODEL: &str = "application/vnd.ollama.image.model";
pub const MEDIA_TYPE_TEMPLATE: &str = "application/vnd.ollama.image.template";
pub const MEDIA_TYPE_SYSTEM: &str = "application/vnd.ollama.image.system";
pub const MEDIA_TYPE_PARAMS: &str = "application/vnd.ollama.image.params";
pub const MEDIA_TYPE_LICENSE: &str = "application/vnd.ollama.image.license";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    #[serde(rename = "schemaVersion")]
    pub schema_version: u32,
    #[serde(rename = "mediaType", default)]
    pub media_type: Option<String>,
    pub config: ManifestLayer,
    pub layers: Vec<ManifestLayer>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestLayer {
    #[serde(rename = "mediaType")]
    pub media_type: String,
    pub digest: String,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalModelRecord {
    pub name: String,
    pub gguf_path: PathBuf,
    pub digest: String,
    pub size: u64,
    pub modified_at: DateTime<Utc>,
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default)]
    pub template: Option<String>,
    #[serde(default)]
    pub license: Option<String>,
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
    #[serde(default)]
    pub messages: Vec<StoredMessage>,
    #[serde(default)]
    pub parent_model: Option<String>,
    #[serde(default)]
    pub copied_blob: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ModelSource {
    Bluekee,
    BluekeeLocal,
    ExternalOllama,
}

#[derive(Debug, Clone)]
pub struct ResolvedModel {
    pub name: String,
    pub digest: String,
    pub size: u64,
    pub modified_at: DateTime<Utc>,
    pub gguf_path: PathBuf,
    pub source: ModelSource,
    pub manifest_path: PathBuf,
    pub system: Option<String>,
    pub template: Option<String>,
    pub parameters: Option<serde_json::Value>,
    pub license: Option<String>,
    pub messages: Vec<StoredMessage>,
    pub parent_model: Option<String>,
    pub architecture: String,
    pub quantization: String,
    pub context_length: Option<u64>,
    pub general_name: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PullProgress {
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed: Option<u64>,
}


#[derive(Debug, Default)]
pub struct GgufHeaderMeta {
    pub architecture: Option<String>,
    pub general_name: Option<String>,
    pub context_length: Option<u64>,
    pub quantization: Option<String>,
}

pub fn inspect_gguf_header(path: &Path) -> Result<GgufHeaderMeta> {
    let file = std::fs::File::open(path)?;
    let mut reader = std::io::BufReader::with_capacity(256 * 1024, file);
    let content = gguf_file::Content::read(&mut reader)
        .map_err(|e| BluekeeError::BadRequest(format!("invalid GGUF '{}': {e}", path.display())))?;

    let get_str = |key: &str| -> Option<String> {
        content
            .metadata
            .get(key)
            .and_then(|v| v.to_string().ok())
            .cloned()
    };
    let get_u64 = |key: &str| -> Option<u64> {
        let v = content.metadata.get(key)?;
        v.to_u64()
            .ok()
            .or_else(|| v.to_u32().ok().map(u64::from))
            .or_else(|| v.to_i32().ok().map(|x| x as u64))
    };

    let architecture = get_str("general.architecture");
    let general_name = get_str("general.name");
    let context_length = architecture
        .as_deref()
        .and_then(|arch| get_u64(&format!("{arch}.context_length")));
    let quantization = get_u64("general.file_type").and_then(gguf_file_type_name);

    Ok(GgufHeaderMeta {
        architecture,
        general_name,
        context_length,
        quantization: quantization.map(str::to_string),
    })
}

pub(crate) fn gguf_file_type_name(ft: u64) -> Option<&'static str> {
    match ft {
        0 => Some("F32"),
        1 => Some("F16"),
        2 => Some("Q4_0"),
        3 => Some("Q4_1"),
        7 => Some("Q8_0"),
        8 => Some("Q5_0"),
        9 => Some("Q5_1"),
        10 => Some("Q2_K"),
        11 => Some("Q3_K_S"),
        12 => Some("Q3_K_M"),
        13 => Some("Q3_K_L"),
        14 => Some("Q4_K_S"),
        15 => Some("Q4_K_M"),
        16 => Some("Q5_K_S"),
        17 => Some("Q5_K_M"),
        18 => Some("Q6_K"),
        19 => Some("IQ2_XXS"),
        20 => Some("IQ2_XS"),
        21 => Some("Q2_K_S"),
        22 => Some("IQ3_XS"),
        23 => Some("IQ3_XXS"),
        24 => Some("IQ1_S"),
        25 => Some("IQ4_NL"),
        26 => Some("IQ3_S"),
        27 => Some("IQ3_M"),
        28 => Some("IQ2_S"),
        29 => Some("IQ2_M"),
        30 => Some("IQ4_XS"),
        31 => Some("IQ1_M"),
        32 => Some("BF16"),
        _ => None,
    }
}

pub(crate) fn guess_quant_from_name(s: &str) -> Option<String> {
    let upper = s.to_uppercase();
    for q in [
        "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q6_K", "Q3_K_M", "Q3_K_S", "Q3_K_L", "Q2_K",
        "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "IQ4_XS", "IQ4_NL", "BF16", "F16", "F32",
    ] {
        if upper.contains(q) {
            return Some(q.to_string());
        }
    }
    None
}

pub fn digest_to_filename(digest: &str) -> String {
    digest.replace(':', "-")
}

pub fn short_digest(digest: &str) -> &str {
    let hex = digest.strip_prefix("sha256:").unwrap_or(digest);
    &hex[..hex.len().min(12)]
}

pub(crate) fn hash_file_sha256(path: &Path) -> Result<(String, u64)> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((format!("sha256:{}", hex::encode(hasher.finalize())), total))
}

pub(crate) fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_files_recursive(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

pub(crate) fn cleanup_empty_parents(file_path: &Path, stop_at: &Path) {
    let mut cur = file_path.parent();
    while let Some(dir) = cur {
        if dir == stop_at {
            break;
        }
        if std::fs::remove_dir(dir).is_err() {
            break;
        }
        cur = dir.parent();
    }
}
