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

/// Output segment produced by `ThinkingStreamSplitter`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamSegment {
    Thinking(String),
    Content(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThinkState {
    /// Haven't seen the first non-whitespace token yet; buffering possible `<think>`.
    Pending,
    /// Inside `<think>...</think>`, emitting tokens as `Thinking`.
    InThink,
    /// Past any `<think>` block (or none present); passes content straight through.
    InContent,
}

/// Streaming splitter for `<think>...</think>` reasoning blocks (Qwen3, DeepSeek-R1).
/// Holds back only partial tag prefixes so regular content streams with zero lag.
pub struct ThinkingStreamSplitter {
    state: ThinkState,
    buf: String,
}

impl Default for ThinkingStreamSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkingStreamSplitter {
    pub fn new() -> Self {
        Self {
            state: ThinkState::Pending,
            buf: String::new(),
        }
    }

    pub fn push(&mut self, chunk: &str) -> Vec<StreamSegment> {
        let mut out = Vec::new();
        if chunk.is_empty() {
            return out;
        }
        self.buf.push_str(chunk);

        loop {
            match self.state {
                ThinkState::Pending => {
                    let trimmed = self.buf.trim_start();
                    if trimmed.is_empty() {
                        // Only whitespace so far; keep buffering.
                        break;
                    }
                    if let Some(after) = trimmed.strip_prefix("<think>") {
                        let rest = after.to_string();
                        self.buf = rest;
                        self.state = ThinkState::InThink;
                        continue;
                    }
                    if "<think>".starts_with(trimmed) {
                        // Partial prefix of `<think>` (e.g. `"<th"`).
                        break;
                    }
                    // Does not start with `<think>` -> emit everything as normal content.
                    let content = std::mem::take(&mut self.buf);
                    out.push(StreamSegment::Content(content));
                    self.state = ThinkState::InContent;
                    break;
                }
                ThinkState::InThink => {
                    if let Some(end_idx) = self.buf.find("</think>") {
                        let thought = self.buf[..end_idx].to_string();
                        let rest = self.buf[end_idx + "</think>".len()..]
                            .trim_start()
                            .to_string();
                        if !thought.is_empty() {
                            out.push(StreamSegment::Thinking(thought));
                        }
                        self.buf = rest;
                        self.state = ThinkState::InContent;
                        continue;
                    }
                    let hold = tag_prefix_suffix_len(&self.buf, "</think>");
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let thought = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        out.push(StreamSegment::Thinking(thought));
                    }
                    break;
                }
                ThinkState::InContent => {
                    if !self.buf.is_empty() {
                        let content = std::mem::take(&mut self.buf);
                        out.push(StreamSegment::Content(content));
                    }
                    break;
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<StreamSegment> {
        let mut out = Vec::new();
        if self.buf.is_empty() {
            return out;
        }
        let rem = std::mem::take(&mut self.buf);
        match self.state {
            ThinkState::InThink => {
                if !rem.is_empty() {
                    out.push(StreamSegment::Thinking(rem));
                }
            }
            ThinkState::Pending | ThinkState::InContent => {
                out.push(StreamSegment::Content(rem));
            }
        }
        out
    }
}

/// Output event produced by `ToolCallStreamBuffer`.
#[derive(Debug, Clone)]
pub enum ToolStreamEvent {
    Content(String),
    ToolCall(ParsedToolCall),
}

/// Streaming detector for `<tool_call>{...}</tool_call>` blocks.
/// Streams ordinary prose immediately and holds only partial tag prefixes or active tool JSON.
pub struct ToolCallStreamBuffer {
    buf: String,
    in_tool: bool,
    next_idx: usize,
    emitted_any: bool,
}

impl Default for ToolCallStreamBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolCallStreamBuffer {
    pub fn new() -> Self {
        Self {
            buf: String::new(),
            in_tool: false,
            next_idx: 0,
            emitted_any: false,
        }
    }

    pub fn push(&mut self, chunk: &str) -> Vec<ToolStreamEvent> {
        let mut out = Vec::new();
        if chunk.is_empty() {
            return out;
        }
        self.buf.push_str(chunk);

        loop {
            if !self.in_tool {
                if let Some(start) = self.buf.find("<tool_call>") {
                    if start > 0 {
                        let text = self.buf[..start].to_string();
                        self.emitted_any = true;
                        out.push(ToolStreamEvent::Content(text));
                    }
                    self.buf.drain(..start + "<tool_call>".len());
                    self.in_tool = true;
                    continue;
                }
                let hold = tag_prefix_suffix_len(&self.buf, "<tool_call>");
                let emit_len = self.buf.len() - hold;
                if emit_len > 0 && (self.emitted_any || !self.buf.trim_start().starts_with('{')) {
                    let text = self.buf[..emit_len].to_string();
                    self.buf.drain(..emit_len);
                    self.emitted_any = true;
                    out.push(ToolStreamEvent::Content(text));
                }
                break;
            }

            if let Some(end) = self.buf.find("</tool_call>") {
                let body = self.buf[..end].trim().to_string();
                self.buf.drain(..end + "</tool_call>".len());
                self.in_tool = false;
                if let Some(call) = parse_call_json(&body, self.next_idx) {
                    self.next_idx += 1;
                    self.emitted_any = true;
                    out.push(ToolStreamEvent::ToolCall(call));
                } else {
                    self.emitted_any = true;
                    out.push(ToolStreamEvent::Content(format!(
                        "<tool_call>{body}</tool_call>"
                    )));
                }
                continue;
            }
            break;
        }
        out
    }

    pub fn finish(&mut self) -> Vec<ToolStreamEvent> {
        let mut out = Vec::new();
        if self.buf.is_empty() {
            return out;
        }
        let rem = std::mem::take(&mut self.buf);
        if self.in_tool {
            self.in_tool = false;
            out.push(ToolStreamEvent::Content(format!("<tool_call>{rem}")));
            return out;
        }
        if !self.emitted_any {
            let trimmed = rem.trim();
            if trimmed.starts_with('{')
                && trimmed.ends_with('}')
                && let Some(call) = parse_call_json(trimmed, self.next_idx)
            {
                self.next_idx += 1;
                out.push(ToolStreamEvent::ToolCall(call));
                return out;
            }
        }
        out.push(ToolStreamEvent::Content(rem));
        out
    }
}

/// Returns the byte length of the longest suffix of `buf` that is a proper prefix of `tag`
/// (or matches on UTF-8 char boundaries).
fn tag_prefix_suffix_len(buf: &str, tag: &str) -> usize {
    let max_len = buf.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        let start = buf.len() - len;
        if buf.is_char_boundary(start) && tag.starts_with(&buf[start..]) {
            return len;
        }
    }
    0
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

    #[test]
    fn streaming_thinking_splitter_handles_split_tags() {
        let mut sp = ThinkingStreamSplitter::new();
        let mut thoughts = String::new();
        let mut content = String::new();
        for tok in [" <th", "ink>", "step 1", "</th", "ink>\n", "Answer", "!"] {
            for seg in sp.push(tok) {
                match seg {
                    StreamSegment::Thinking(t) => thoughts.push_str(&t),
                    StreamSegment::Content(c) => content.push_str(&c),
                }
            }
        }
        for seg in sp.finish() {
            match seg {
                StreamSegment::Thinking(t) => thoughts.push_str(&t),
                StreamSegment::Content(c) => content.push_str(&c),
            }
        }
        assert_eq!(thoughts, "step 1");
        assert_eq!(content, "Answer!");
    }

    #[test]
    fn streaming_thinking_splitter_passes_plain_text() {
        let mut sp = ThinkingStreamSplitter::new();
        let segs = sp.push("Hello world");
        assert_eq!(segs, vec![StreamSegment::Content("Hello world".into())]);
        assert!(sp.finish().is_empty());
    }

    #[test]
    fn streaming_tool_call_buffer_extracts_split_call() {
        let mut tb = ToolCallStreamBuffer::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        for tok in [
            "Checking... <tool",
            "_call>{\"name\":\"ping\",",
            "\"arguments\":{\"host\":\"localhost\"}}</tool_call>",
            " Done.",
        ] {
            for ev in tb.push(tok) {
                match ev {
                    ToolStreamEvent::Content(c) => content.push_str(&c),
                    ToolStreamEvent::ToolCall(tc) => calls.push(tc),
                }
            }
        }
        for ev in tb.finish() {
            match ev {
                ToolStreamEvent::Content(c) => content.push_str(&c),
                ToolStreamEvent::ToolCall(tc) => calls.push(tc),
            }
        }
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ping");
        assert_eq!(calls[0].arguments["host"], "localhost");
        assert_eq!(content, "Checking...  Done.");
    }

    #[test]
    fn streaming_tool_call_buffer_parses_bare_json_on_finish() {
        let mut tb = ToolCallStreamBuffer::new();
        assert!(tb.push(r#"{"name":"date","arguments":{}}"#).is_empty());
        let fin = tb.finish();
        assert_eq!(fin.len(), 1);
        assert!(matches!(&fin[0], ToolStreamEvent::ToolCall(c) if c.name == "date"));
    }
}
