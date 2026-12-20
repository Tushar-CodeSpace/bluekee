use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

/// Separate `<think>...</think>` reasoning blocks (Qwen3, DeepSeek-R1, etc.)
/// from the final assistant answer.
pub fn extract_thinking(text: &str) -> (Option<String>, String) {
    let trimmed = text.trim_start();
    if let Some(after_open) = trimmed.strip_prefix("<think>") {
        if let Some(end_idx) = after_open.find("</think>") {
            let thinking = after_open[..end_idx].trim().to_string();
            let rest = after_open[end_idx + "</think>".len()..].trim().to_string();
            let think_opt = if thinking.is_empty() {
                None
            } else {
                Some(thinking)
            };
            return (think_opt, rest);
        }
        // Unclosed `<think>` (stopped at max tokens while still reasoning).
        return (Some(after_open.trim().to_string()), String::new());
    }
    (None, text.to_string())
}

/// Build a compact system instruction for Ollama `format: "json"` or JSON schema objects
/// (and OpenAI `response_format`).
pub fn json_format_instruction(format: Option<&serde_json::Value>) -> Option<String> {
    let f = format?;
    match f {
        serde_json::Value::String(s) if s.eq_ignore_ascii_case("json") => Some(
            "Respond with valid JSON only. Do not include markdown fences or extra prose.".into(),
        ),
        serde_json::Value::Object(obj) => {
            if let Some(ty) = obj.get("type").and_then(|t| t.as_str()) {
                if ty == "json_object" {
                    return Some(
                        "Respond with valid JSON only. Do not include markdown fences or extra prose.".into(),
                    );
                }
                if ty == "json_schema"
                    && let Some(schema) = obj.get("json_schema").and_then(|j| j.get("schema"))
                {
                    return Some(format!(
                        "Respond with valid JSON only matching this JSON Schema (no markdown fences or extra prose):\n{schema}"
                    ));
                }
            }
            Some(format!(
                "Respond with valid JSON only matching this JSON Schema (no markdown fences or extra prose):\n{f}"
            ))
        }
        _ => None,
    }
}

/// Clean and validate JSON output when `format: "json"` or `response_format` is requested.
/// Strips markdown code fences and extracts the outermost valid JSON object/array.
pub fn sanitize_json_output(text: &str) -> String {
    let trimmed = text.trim();
    if serde_json::from_str::<serde_json::Value>(trimmed).is_ok() {
        return trimmed.to_string();
    }

    // Strip ```json ... ``` or ``` ... ``` markdown fences.
    if let Some(after_open) = trimmed.strip_prefix("```") {
        let body = after_open
            .strip_prefix("json")
            .or_else(|| after_open.strip_prefix("JSON"))
            .unwrap_or(after_open)
            .trim_start();
        if let Some(end) = body.rfind("```") {
            let candidate = body[..end].trim();
            if serde_json::from_str::<serde_json::Value>(candidate).is_ok() {
                return candidate.to_string();
            }
        }
    }

    // Extract outermost balanced JSON object `{...}` or array `[...]`.
    for (open, close) in [('{', '}'), ('[', ']')] {
        if let (Some(start), Some(end)) = (trimmed.find(open), trimmed.rfind(close))
            && end > start
        {
            let candidate = trimmed[start..=end].trim();
            if serde_json::from_str::<serde_json::Value>(candidate).is_ok() {
                return candidate.to_string();
            }
        }
    }

    trimmed.to_string()
}

/// Format tool definitions compactly for CPU-friendly small models.
pub fn tools_system_instruction(tools: &[serde_json::Value]) -> Option<String> {
    if tools.is_empty() {
        return None;
    }
    let defs: Vec<serde_json::Value> = tools
        .iter()
        .map(|t| t.get("function").cloned().unwrap_or_else(|| t.clone()))
        .collect();
    let json = serde_json::to_string(&defs).unwrap_or_else(|_| "[]".into());
    Some(format!(
        "You may call tools by responding ONLY with JSON wrapped in <tool_call>...</tool_call> tags:\n\
         <tool_call>{{\"name\": \"<tool_name>\", \"arguments\": {{...}}}}</tool_call>\n\
         Available tools:\n{json}\n\
         If no tool is needed, reply normally in plain text."
    ))
}

/// Extract `<tool_call>{...}</tool_call>` blocks (or raw JSON `{name, arguments}` objects)
/// from assistant output.
pub fn extract_tool_calls(text: &str) -> (Vec<ParsedToolCall>, String) {
    let mut calls = Vec::new();
    let mut remaining = String::new();
    let mut rest = text;
    let mut idx = 0usize;

    while let Some(start) = rest.find("<tool_call>") {
        remaining.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        if let Some(end) = after.find("</tool_call>") {
            let body = after[..end].trim();
            if let Some(call) = parse_call_json(body, idx) {
                calls.push(call);
                idx += 1;
            } else {
                remaining.push_str(
                    &rest[start..start + "<tool_call>".len() + end + "</tool_call>".len()],
                );
            }
            rest = &after[end + "</tool_call>".len()..];
        } else {
            remaining.push_str(&rest[start..]);
            rest = "";
            break;
        }
    }
    remaining.push_str(rest);

    // Fallback: if the entire output is a bare JSON tool call object.
    if calls.is_empty() {
        let t = text.trim();
        if t.starts_with('{')
            && t.ends_with('}')
            && let Some(call) = parse_call_json(t, 0)
        {
            return (vec![call], String::new());
        }
    }

    (calls, remaining.trim().to_string())
}

fn parse_call_json(body: &str, idx: usize) -> Option<ParsedToolCall> {
    let val: serde_json::Value = serde_json::from_str(body).ok()?;
    let name = val.get("name")?.as_str()?.to_string();
    let arguments = val
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    Some(ParsedToolCall {
        id: format!("call_{idx}"),
        name,
        arguments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_thinking_block() {
        let (t, c) = extract_thinking("<think>2+2 is 4</think>\nThe answer is 4.");
        assert_eq!(t.as_deref(), Some("2+2 is 4"));
        assert_eq!(c, "The answer is 4.");

        let (t2, c2) = extract_thinking("Plain answer.");
        assert_eq!(t2, None);
        assert_eq!(c2, "Plain answer.");
    }

    #[test]
    fn extracts_tool_calls() {
        let txt = "Let me check.\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Delhi\"}}</tool_call>";
        let (calls, rem) = extract_tool_calls(txt);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "Delhi");
        assert_eq!(rem, "Let me check.");
    }

    #[test]
    fn json_format_instruction_variants() {
        assert!(json_format_instruction(Some(&serde_json::json!("json"))).is_some());
        assert!(
            json_format_instruction(Some(&serde_json::json!({"type": "json_object"}))).is_some()
        );
        assert!(json_format_instruction(None).is_none());
    }

    #[test]
    fn sanitizes_fenced_and_prose_json_output() {
        assert_eq!(sanitize_json_output(r#"{"a":1}"#), r#"{"a":1}"#);
        assert_eq!(
            sanitize_json_output("```json\n{\"city\": \"Delhi\"}\n```"),
            r#"{"city": "Delhi"}"#
        );
        assert_eq!(
            sanitize_json_output("Here is your JSON: [1, 2, 3] hope that helps!"),
            "[1, 2, 3]"
        );
        assert_eq!(sanitize_json_output("not json"), "not json");
    }
}
