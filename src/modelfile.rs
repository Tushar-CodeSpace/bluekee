use serde::{Deserialize, Serialize};

use crate::error::{BluekeeError, Result};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StoredMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ParsedModelfile {
    pub from: String,
    pub system: Option<String>,
    pub template: Option<String>,
    pub license: Option<String>,
    pub parameters: serde_json::Map<String, serde_json::Value>,
    pub messages: Vec<StoredMessage>,
    pub warnings: Vec<String>,
}

/// Parse an Ollama-compatible Modelfile supporting:
/// `FROM`, `SYSTEM`, `TEMPLATE`, `PARAMETER`, `MESSAGE`, `LICENSE`, `#` comments,
/// single/double quotes, and `"""..."""` multi-line blocks.
pub fn parse_modelfile(input: &str) -> Result<ParsedModelfile> {
    let mut out = ParsedModelfile::default();
    let lines: Vec<&str> = input.lines().collect();
    let mut i = 0;

    while i < lines.len() {
        let raw_line = lines[i];
        let trimmed = raw_line.trim();
        i += 1;

        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let (directive, rest) = split_first_token(trimmed);
        let directive_upper = directive.to_ascii_uppercase();

        match directive_upper.as_str() {
            "FROM" => {
                let val = parse_value(rest, &lines, &mut i)?;
                if val.trim().is_empty() {
                    return Err(BluekeeError::BadRequest(
                        "Modelfile FROM directive requires a model name or GGUF path".into(),
                    ));
                }
                out.from = val.trim().to_string();
            }
            "SYSTEM" => {
                let val = parse_value(rest, &lines, &mut i)?;
                out.system = Some(val);
            }
            "TEMPLATE" => {
                let val = parse_value(rest, &lines, &mut i)?;
                out.template = Some(val);
            }
            "LICENSE" => {
                let val = parse_value(rest, &lines, &mut i)?;
                out.license = Some(val);
            }
            "PARAMETER" => {
                let (key, raw_val) = split_first_token(rest.trim());
                if key.is_empty() || raw_val.is_empty() {
                    return Err(BluekeeError::BadRequest(format!(
                        "invalid PARAMETER line: '{trimmed}'"
                    )));
                }
                let val_str = parse_value(raw_val, &lines, &mut i)?;
                insert_parameter(&mut out.parameters, key, &val_str);
            }
            "MESSAGE" => {
                let (role, raw_content) = split_first_token(rest.trim());
                if role.is_empty() || raw_content.is_empty() {
                    return Err(BluekeeError::BadRequest(format!(
                        "invalid MESSAGE line: '{trimmed}'"
                    )));
                }
                let content = parse_value(raw_content, &lines, &mut i)?;
                out.messages.push(StoredMessage {
                    role: role.to_ascii_lowercase(),
                    content,
                });
            }
            "ADAPTER" => {
                out.warnings.push(
                    "ADAPTER (LoRA) directive is noted but not yet applied by Candle runtime"
                        .into(),
                );
            }
            other => {
                return Err(BluekeeError::BadRequest(format!(
                    "unknown Modelfile directive '{other}'"
                )));
            }
        }
    }

    if out.from.is_empty() {
        return Err(BluekeeError::BadRequest(
            "Modelfile is missing required FROM directive".into(),
        ));
    }

    Ok(out)
}

fn split_first_token(s: &str) -> (&str, &str) {
    let s = s.trim_start();
    if let Some(pos) = s.find(char::is_whitespace) {
        (&s[..pos], s[pos..].trim_start())
    } else {
        (s, "")
    }
}

fn parse_value(rest: &str, lines: &[&str], idx: &mut usize) -> Result<String> {
    let trimmed = rest.trim();

    // Multi-line triple quotes: """..."""
    if let Some(after_open) = trimmed.strip_prefix("\"\"\"") {
        if let Some(close_pos) = after_open.find("\"\"\"") {
            return Ok(after_open[..close_pos].to_string());
        }
        let mut buf = String::new();
        buf.push_str(after_open);
        while *idx < lines.len() {
            let line = lines[*idx];
            *idx += 1;
            if let Some(close_pos) = line.find("\"\"\"") {
                if !buf.is_empty() {
                    buf.push('\n');
                }
                buf.push_str(&line[..close_pos]);
                return Ok(buf);
            }
            if !buf.is_empty() {
                buf.push('\n');
            }
            buf.push_str(line);
        }
        return Err(BluekeeError::BadRequest(
            "unterminated triple-quoted block (\"\"\") in Modelfile".into(),
        ));
    }

    // Single-line double-quoted string
    if let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        return Ok(unescape_basic(inner));
    }
    // Single-line single-quoted string
    if let Some(inner) = trimmed
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
    {
        return Ok(inner.to_string());
    }

    Ok(trimmed.to_string())
}

fn unescape_basic(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn insert_parameter(
    map: &mut serde_json::Map<String, serde_json::Value>,
    key: &str,
    raw_val: &str,
) {
    let key_lower = key.to_ascii_lowercase();
    if key_lower == "stop" {
        let entry = map
            .entry("stop".to_string())
            .or_insert_with(|| serde_json::Value::Array(Vec::new()));
        if let serde_json::Value::Array(arr) = entry {
            arr.push(serde_json::Value::String(raw_val.to_string()));
        } else {
            *entry = serde_json::Value::Array(vec![serde_json::Value::String(raw_val.to_string())]);
        }
        return;
    }

    // Parse numbers/booleans when possible, otherwise keep as string.
    let val = if let Ok(i) = raw_val.parse::<i64>() {
        serde_json::Value::Number(i.into())
    } else if let Ok(f) = raw_val.parse::<f64>() {
        serde_json::Number::from_f64(f)
            .map(serde_json::Value::Number)
            .unwrap_or_else(|| serde_json::Value::String(raw_val.to_string()))
    } else if let Ok(b) = raw_val.parse::<bool>() {
        serde_json::Value::Bool(b)
    } else {
        serde_json::Value::String(raw_val.to_string())
    };
    map.insert(key_lower, val);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_full_modelfile() {
        let mf = r#"
# Example Modelfile
FROM qwen2.5:0.5b
PARAMETER temperature 0.3
PARAMETER num_ctx 4096
PARAMETER stop "<|end|>"
PARAMETER stop "DONE:"
SYSTEM """
You are a terse Rust expert.
Answer in one sentence.
"""
MESSAGE user "hi"
MESSAGE assistant "Hello."
LICENSE "MIT"
"#;
        let parsed = parse_modelfile(mf).unwrap();
        assert_eq!(parsed.from, "qwen2.5:0.5b");
        assert_eq!(parsed.parameters["temperature"], 0.3);
        assert_eq!(parsed.parameters["num_ctx"], 4096);
        assert_eq!(
            parsed.parameters["stop"],
            serde_json::json!(["<|end|>", "DONE:"])
        );
        assert!(parsed.system.unwrap().contains("terse Rust expert"));
        assert_eq!(parsed.messages.len(), 2);
        assert_eq!(parsed.messages[0].role, "user");
        assert_eq!(parsed.license.as_deref(), Some("MIT"));
    }

    #[test]
    fn rejects_missing_from() {
        assert!(parse_modelfile("SYSTEM \"hello\"").is_err());
    }
}
