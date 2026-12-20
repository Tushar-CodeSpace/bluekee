use std::path::PathBuf;

use crate::config::{DEFAULT_NAMESPACE, DEFAULT_REGISTRY};
use crate::error::{BluekeeError, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRef {
    pub registry: String,
    pub namespace: String,
    pub model: String,
    pub tag: String,
}

impl ModelRef {
    pub fn parse(raw: &str) -> Result<Self> {
        let s = raw.trim();
        if s.is_empty() {
            return Err(BluekeeError::InvalidModelRef(
                raw.to_string(),
                "empty model name".into(),
            ));
        }

        // Split optional :tag (only after the last '/' so registry:port works).
        let last_slash = s.rfind('/');
        let last_colon = s.rfind(':');
        let (name_part, tag) = match (last_colon, last_slash) {
            (Some(c), Some(sl)) if c > sl => (&s[..c], &s[c + 1..]),
            (Some(c), None) => (&s[..c], &s[c + 1..]),
            _ => (s, "latest"),
        };

        if name_part.is_empty() || tag.is_empty() {
            return Err(BluekeeError::InvalidModelRef(
                raw.to_string(),
                "model name or tag is empty".into(),
            ));
        }

        let parts: Vec<&str> = name_part.split('/').collect();
        let (registry, namespace, model) = match parts.as_slice() {
            [m] => (
                DEFAULT_REGISTRY.to_string(),
                DEFAULT_NAMESPACE.to_string(),
                (*m).to_string(),
            ),
            [ns, m] => (
                DEFAULT_REGISTRY.to_string(),
                (*ns).to_string(),
                (*m).to_string(),
            ),
            [reg, ns, m] => ((*reg).to_string(), (*ns).to_string(), (*m).to_string()),
            _ => {
                return Err(BluekeeError::InvalidModelRef(
                    raw.to_string(),
                    "expected [registry/][namespace/]model[:tag]".into(),
                ));
            }
        };

        if model.contains("..") || namespace.contains("..") || tag.contains("..") {
            return Err(BluekeeError::InvalidModelRef(
                raw.to_string(),
                "path traversal not allowed".into(),
            ));
        }

        Ok(Self {
            registry,
            namespace,
            model,
            tag: tag.to_string(),
        })
    }

    /// Ollama-style short display name (omits default registry & library namespace).
    pub fn display_name(&self) -> String {
        if self.registry == DEFAULT_REGISTRY && self.namespace == DEFAULT_NAMESPACE {
            format!("{}:{}", self.model, self.tag)
        } else if self.registry == DEFAULT_REGISTRY {
            format!("{}/{}:{}", self.namespace, self.model, self.tag)
        } else {
            format!(
                "{}/{}/{}:{}",
                self.registry, self.namespace, self.model, self.tag
            )
        }
    }

    pub fn manifest_rel_path(&self) -> PathBuf {
        PathBuf::from(&self.registry)
            .join(&self.namespace)
            .join(&self.model)
            .join(&self.tag)
    }

    pub fn local_rel_path(&self) -> PathBuf {
        PathBuf::from(&self.namespace)
            .join(&self.model)
            .join(format!("{}.json", self.tag))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_model_refs() {
        let r = ModelRef::parse("llama3.2:1b").unwrap();
        assert_eq!(r.registry, "registry.ollama.ai");
        assert_eq!(r.namespace, "library");
        assert_eq!(r.model, "llama3.2");
        assert_eq!(r.tag, "1b");
        assert_eq!(r.display_name(), "llama3.2:1b");

        let r2 = ModelRef::parse("qwen2.5").unwrap();
        assert_eq!(r2.tag, "latest");
        assert_eq!(r2.display_name(), "qwen2.5:latest");

        let r3 = ModelRef::parse("user/custom:q4").unwrap();
        assert_eq!(r3.namespace, "user");
        assert_eq!(r3.display_name(), "user/custom:q4");

        let r4 = ModelRef::parse("localhost:5000/org/mod:v2").unwrap();
        assert_eq!(r4.registry, "localhost:5000");
        assert_eq!(r4.namespace, "org");
        assert_eq!(r4.model, "mod");
        assert_eq!(r4.tag, "v2");

        assert!(ModelRef::parse("../evil:latest").is_err());
        assert!(ModelRef::parse("").is_err());
    }

}
