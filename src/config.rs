use std::path::PathBuf;
use std::time::Duration;

pub const DEFAULT_HOST: &str = "127.0.0.1:11434";
pub const DEFAULT_REGISTRY: &str = "registry.ollama.ai";
pub const DEFAULT_NAMESPACE: &str = "library";
pub const DEFAULT_KEEP_ALIVE_SECS: u64 = 300;
pub const DEFAULT_PREFILL_CHUNK: usize = 128;
pub const DEFAULT_MAX_LOADED_MODELS: usize = 1;
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone)]
pub struct Config {
    /// Bluekee's own writable model store (e.g. ~/.bluekee/models).
    pub models_dir: PathBuf,
    /// Additional read-only Ollama model stores discovered on disk.
    pub external_ollama_dirs: Vec<PathBuf>,
    /// Bind address for `bluekee serve` and default target for CLI commands.
    pub host: String,
    /// Default model keep-alive duration when not specified per request.
    pub default_keep_alive: Duration,
    /// CPU inference threads (defaults to physical core count to avoid SMT thrashing).
    pub threads: usize,
    /// Maximum number of models kept resident in RAM simultaneously (LRU eviction).
    pub max_loaded_models: usize,
    /// Prompt prefill chunk size to keep attention temporaries cache-friendly on CPU.
    pub prefill_chunk: usize,
    /// Force layer-by-layer disk streaming mode even when a model fits in RAM.
    pub streaming: bool,
    /// Override how many transformer layers stay cached in RAM in streaming mode.
    pub streaming_layers: Option<usize>,
}

impl Config {
    pub fn from_env() -> Self {
        let models_dir = resolve_bluekee_models_dir();
        let external_ollama_dirs = discover_ollama_dirs(&models_dir);
        let host = resolve_host(None);
        let default_keep_alive = std::env::var("BLUEKEE_KEEP_ALIVE")
            .ok()
            .and_then(|s| parse_keep_alive(&s).ok().flatten())
            .unwrap_or(Duration::from_secs(DEFAULT_KEEP_ALIVE_SECS));
        let threads = std::env::var("BLUEKEE_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(detect_physical_cores);
        let max_loaded_models = std::env::var("BLUEKEE_MAX_LOADED")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_MAX_LOADED_MODELS);
        let prefill_chunk = std::env::var("BLUEKEE_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 16)
            .unwrap_or(DEFAULT_PREFILL_CHUNK);
        let streaming = std::env::var("BLUEKEE_STREAMING")
            .ok()
            .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "yes"));
        let streaming_layers = std::env::var("BLUEKEE_STREAMING_LAYERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1);

        Self {
            models_dir,
            external_ollama_dirs,
            host,
            default_keep_alive,
            threads,
            max_loaded_models,
            prefill_chunk,
            streaming,
            streaming_layers,
        }
    }

    pub fn with_streaming(mut self, force: bool, layers: Option<usize>) -> Self {
        if force {
            self.streaming = true;
        }
        if let Some(l) = layers
            && l >= 1
        {
            self.streaming_layers = Some(l);
        }
        self
    }

    pub fn with_host(mut self, host: Option<String>) -> Self {
        self.host = resolve_host(host);
        self
    }

    pub fn with_threads(mut self, threads: Option<usize>) -> Self {
        if let Some(t) = threads
            && t > 0
        {
            self.threads = t;
        }
        self
    }

    pub fn with_prefill_chunk(mut self, chunk: Option<usize>) -> Self {
        if let Some(c) = chunk
            && c >= 16
        {
            self.prefill_chunk = c;
        }
        self
    }

    pub fn manifests_dir(&self) -> PathBuf {
        self.models_dir.join("manifests")
    }

    pub fn blobs_dir(&self) -> PathBuf {
        self.models_dir.join("blobs")
    }

    pub fn local_dir(&self) -> PathBuf {
        self.models_dir.join("local")
    }

    pub fn base_url(&self) -> String {
        let h = self.host.trim_end_matches('/');
        if h.starts_with("http://") || h.starts_with("https://") {
            h.to_string()
        } else {
            format!("http://{h}")
        }
    }
}

pub fn resolve_host(explicit: Option<String>) -> String {
    let raw = explicit
        .or_else(|| std::env::var("BLUEKEE_HOST").ok())
        .or_else(|| std::env::var("OLLAMA_HOST").ok())
        .unwrap_or_else(|| DEFAULT_HOST.to_string());

    let trimmed = raw
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');

    if trimmed.is_empty() {
        return DEFAULT_HOST.to_string();
    }

    // Handle bare port like ":11434" or bare host like "0.0.0.0"
    if trimmed.starts_with(':') {
        format!("127.0.0.1{trimmed}")
    } else if !trimmed.contains(':') {
        format!("{trimmed}:11434")
    } else {
        trimmed.to_string()
    }
}

fn resolve_bluekee_models_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("BLUEKEE_MODELS")
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom);
    }

    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".bluekee")
        .join("models")
}

fn discover_ollama_dirs(bluekee_models: &PathBuf) -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Ok(custom) = std::env::var("OLLAMA_MODELS")
        && !custom.trim().is_empty()
    {
        candidates.push(PathBuf::from(custom));
    }

    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join(".ollama").join("models"));
        candidates.push(
            home.join("snap")
                .join("ollama")
                .join("common")
                .join(".ollama")
                .join("models"),
        );
    }
    candidates.push(PathBuf::from("/var/snap/ollama/common/models"));
    candidates.push(PathBuf::from("/usr/share/ollama/.ollama/models"));

    let mut out = Vec::new();
    for dir in candidates {
        if &dir == bluekee_models || out.contains(&dir) {
            continue;
        }
        if dir.is_dir() && dir.join("manifests").is_dir() && dir.join("blobs").is_dir() {
            out.push(dir);
        }
    }
    out
}

/// Detect physical CPU core count (excluding hyperthreads/SMT) so CPU matmuls
/// do not thrash L1/L2 caches on laptops.
pub fn detect_physical_cores() -> usize {
    #[cfg(target_os = "linux")]
    {
        use std::collections::HashSet;
        let mut pairs = HashSet::new();
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if let Some(rest) = name_str.strip_prefix("cpu")
                    && !rest.is_empty()
                    && rest.chars().all(|c| c.is_ascii_digit())
                {
                    let topo = entry.path().join("topology");
                    if let (Ok(pkg), Ok(core)) = (
                        std::fs::read_to_string(topo.join("physical_package_id")),
                        std::fs::read_to_string(topo.join("core_id")),
                    ) {
                        pairs.insert((pkg.trim().to_string(), core.trim().to_string()));
                    }
                }
            }
        }
        if !pairs.is_empty() {
            return pairs.len();
        }
    }

    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

/// Configure glibc arena cap immediately at process startup (before Tokio spawns threads).
/// Calling `mallopt(M_ARENA_MAX, 2)` takes effect even though glibc is already loaded.
pub fn apply_early_allocator_tuning() {
    if std::env::var_os("MALLOC_ARENA_MAX").is_some() {
        return;
    }
    #[cfg(all(unix, target_env = "gnu"))]
    unsafe {
        // M_ARENA_MAX is -8 in glibc <malloc.h>; keep 2 arenas to avoid multi-thread RSS bloat.
        libc::mallopt(-8, 2);
    }
    unsafe {
        std::env::set_var("MALLOC_ARENA_MAX", "2");
    }
}

/// Configure Candle/Rayon CPU thread pool and glibc arena env vars before pools initialize.
pub fn apply_thread_env(threads: usize) {
    let val = threads.max(1).to_string();
    // Safe to call early in `main()` before spawning worker threads/pools.
    unsafe {
        if std::env::var_os("RAYON_NUM_THREADS").is_none() {
            std::env::set_var("RAYON_NUM_THREADS", &val);
        }
        if std::env::var_os("CANDLE_NUM_THREADS").is_none() {
            std::env::set_var("CANDLE_NUM_THREADS", &val);
        }
    }
}

/// Parse an Ollama-style keep_alive string:
/// - "0", "0s" -> Some(Duration::ZERO) (unload immediately)
/// - "-1", "-1s" -> None (keep forever)
/// - "5m", "1h30m", "30s", "10" (seconds) -> Some(duration)
pub fn parse_keep_alive(s: &str) -> Result<Option<Duration>, String> {
    let s = s.trim();
    if s.is_empty() {
        return Ok(Some(Duration::from_secs(DEFAULT_KEEP_ALIVE_SECS)));
    }
    if s.starts_with('-') {
        return Ok(None);
    }
    if let Ok(secs) = s.parse::<u64>() {
        return Ok(Some(Duration::from_secs(secs)));
    }

    let mut total_secs: u64 = 0;
    let mut num_buf = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            num_buf.push(ch);
        } else {
            if num_buf.is_empty() {
                return Err(format!("invalid keep_alive duration: '{s}'"));
            }
            let val: u64 = num_buf
                .parse()
                .map_err(|_| format!("invalid keep_alive number in '{s}'"))?;
            num_buf.clear();
            let mult = match ch {
                's' => 1,
                'm' => 60,
                'h' => 3600,
                'd' => 86400,
                _ => return Err(format!("unsupported duration unit '{ch}' in '{s}'")),
            };
            total_secs = total_secs.saturating_add(val.saturating_mul(mult));
        }
    }
    if !num_buf.is_empty() {
        let val: u64 = num_buf
            .parse()
            .map_err(|_| format!("invalid keep_alive number in '{s}'"))?;
        total_secs = total_secs.saturating_add(val);
    }
    Ok(Some(Duration::from_secs(total_secs)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_keep_alive_variants() {
        assert_eq!(parse_keep_alive("0").unwrap(), Some(Duration::ZERO));
        assert_eq!(parse_keep_alive("0s").unwrap(), Some(Duration::ZERO));
        assert_eq!(parse_keep_alive("-1").unwrap(), None);
        assert_eq!(
            parse_keep_alive("5m").unwrap(),
            Some(Duration::from_secs(300))
        );
        assert_eq!(
            parse_keep_alive("1h30m").unwrap(),
            Some(Duration::from_secs(5400))
        );
        assert_eq!(
            parse_keep_alive("45").unwrap(),
            Some(Duration::from_secs(45))
        );
        assert!(parse_keep_alive("abc").is_err());
    }

    #[test]
    fn resolve_host_variants() {
        assert_eq!(
            resolve_host(Some("http://localhost:11435/".into())),
            "localhost:11435"
        );
        assert_eq!(resolve_host(Some(":8080".into())), "127.0.0.1:8080");
        assert_eq!(resolve_host(Some("0.0.0.0".into())), "0.0.0.0:11434");
        assert_eq!(
            resolve_host(Some("127.0.0.1:12345".into())),
            "127.0.0.1:12345"
        );
    }

    #[test]
    fn detect_physical_cores_is_positive() {
        assert!(detect_physical_cores() >= 1);
    }
}
