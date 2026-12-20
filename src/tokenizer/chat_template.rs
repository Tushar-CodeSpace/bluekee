use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateStyle {
    ChatMl,
    Llama3,
    Gemma,
    Phi3,
    Mistral,
    Plain,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

pub(crate) fn detect_chat_style(
    raw_template: Option<&str>,
    arch: &str,
    vocab: &HashMap<String, u32>,
) -> ChatTemplateStyle {
    if let Some(tpl) = raw_template {
        if tpl.contains("<|start_header_id|>") || tpl.contains("<|eot_id|>") {
            return ChatTemplateStyle::Llama3;
        }
        if tpl.contains("<|im_start|>") || tpl.contains("<|im_end|>") {
            return ChatTemplateStyle::ChatMl;
        }
        if tpl.contains("<start_of_turn>") || tpl.contains("<end_of_turn>") {
            return ChatTemplateStyle::Gemma;
        }
        if tpl.contains("<|assistant|>") && tpl.contains("<|end|>") {
            return ChatTemplateStyle::Phi3;
        }
        if tpl.contains("[INST]") {
            return ChatTemplateStyle::Mistral;
        }
    }

    if vocab.contains_key("<|start_header_id|>") && vocab.contains_key("<|eot_id|>") {
        return ChatTemplateStyle::Llama3;
    }
    if vocab.contains_key("<|im_start|>") && vocab.contains_key("<|im_end|>") {
        return ChatTemplateStyle::ChatMl;
    }
    if vocab.contains_key("<start_of_turn>") {
        return ChatTemplateStyle::Gemma;
    }
    if vocab.contains_key("<|assistant|>") && vocab.contains_key("<|end|>") {
        return ChatTemplateStyle::Phi3;
    }

    match arch {
        "qwen2" | "qwen3" | "qwen3moe" => ChatTemplateStyle::ChatMl,
        "gemma" | "gemma2" | "gemma3" => ChatTemplateStyle::Gemma,
        "phi3" => ChatTemplateStyle::Phi3,
        "mistral" => ChatTemplateStyle::Mistral,
        _ => ChatTemplateStyle::Plain,
    }
}

impl super::GgufTokenizer {
    pub fn default_stop_strings(&self) -> Vec<String> {
        match self.chat_style {
            ChatTemplateStyle::ChatMl => vec!["<|im_end|>".into(), "<|im_start|>".into()],
            ChatTemplateStyle::Llama3 => vec!["<|eot_id|>".into(), "<|end_of_text|>".into()],
            ChatTemplateStyle::Gemma => vec!["<end_of_turn>".into()],
            ChatTemplateStyle::Phi3 => vec!["<|end|>".into(), "<|user|>".into()],
            ChatTemplateStyle::Mistral => vec!["</s>".into(), "[INST]".into()],
            ChatTemplateStyle::Plain => vec!["\nUser:".into(), "\nSystem:".into()],
        }
    }

    pub fn turn_end_str(&self) -> &'static str {
        match self.chat_style {
            ChatTemplateStyle::ChatMl => "<|im_end|>\n",
            ChatTemplateStyle::Llama3 => "<|eot_id|>",
            ChatTemplateStyle::Gemma => "<end_of_turn>\n",
            ChatTemplateStyle::Phi3 => "<|end|>\n",
            ChatTemplateStyle::Mistral => "</s>",
            ChatTemplateStyle::Plain => "\n",
        }
    }

    /// Format only appended chat messages (after a completed assistant turn) plus the
    /// next assistant header, used for zero-re-prefill KV-cache continuation.
    pub fn format_chat_continuation(&self, new_messages: &[ChatMessage]) -> String {
        let mut out = String::new();
        out.push_str(self.turn_end_str());
        match self.chat_style {
            ChatTemplateStyle::ChatMl => {
                for m in new_messages {
                    out.push_str(&format!(
                        "<|im_start|>{}\n{}<|im_end|>\n",
                        m.role, m.content
                    ));
                }
                out.push_str("<|im_start|>assistant\n");
            }
            ChatTemplateStyle::Llama3 => {
                for m in new_messages {
                    out.push_str(&format!(
                        "<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",
                        m.role, m.content
                    ));
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            ChatTemplateStyle::Gemma => {
                for m in new_messages {
                    let role = if m.role == "assistant" {
                        "model"
                    } else {
                        "user"
                    };
                    out.push_str(&format!(
                        "<start_of_turn>{role}\n{}<end_of_turn>\n",
                        m.content
                    ));
                }
                out.push_str("<start_of_turn>model\n");
            }
            ChatTemplateStyle::Phi3 => {
                for m in new_messages {
                    let role = match m.role.as_str() {
                        "system" => "system",
                        "assistant" => "assistant",
                        _ => "user",
                    };
                    out.push_str(&format!("<|{role}|>\n{}<|end|>\n", m.content));
                }
                out.push_str("<|assistant|>\n");
            }
            ChatTemplateStyle::Mistral => {
                for m in new_messages {
                    if m.role == "assistant" {
                        out.push(' ');
                        out.push_str(&m.content);
                        out.push_str("</s>");
                    } else {
                        out.push_str(&format!("[INST] {} [/INST]", m.content));
                    }
                }
            }
            ChatTemplateStyle::Plain => {
                for m in new_messages {
                    let label = match m.role.as_str() {
                        "system" => "System",
                        "assistant" => "Assistant",
                        _ => "User",
                    };
                    out.push_str(&format!("{label}: {}\n", m.content));
                }
                out.push_str("Assistant:");
            }
        }
        out
    }

    pub fn format_chat(&self, messages: &[ChatMessage], system_override: Option<&str>) -> String {
        let mut msgs: Vec<ChatMessage> = Vec::with_capacity(messages.len() + 1);
        let has_system = messages.iter().any(|m| m.role == "system");
        if !has_system
            && let Some(sys) = system_override
            && !sys.trim().is_empty()
        {
            msgs.push(ChatMessage {
                role: "system".into(),
                content: sys.trim().to_string(),
            });
        }
        msgs.extend(messages.iter().cloned());

        match self.chat_style {
            ChatTemplateStyle::ChatMl => {
                let mut out = String::new();
                for m in &msgs {
                    out.push_str(&format!(
                        "<|im_start|>{}\n{}<|im_end|>\n",
                        m.role, m.content
                    ));
                }
                out.push_str("<|im_start|>assistant\n");
                out
            }
            ChatTemplateStyle::Llama3 => {
                let mut out = String::new();
                if self.token_to_id.contains_key("<|begin_of_text|>") {
                    out.push_str("<|begin_of_text|>");
                }
                for m in &msgs {
                    out.push_str(&format!(
                        "<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",
                        m.role, m.content
                    ));
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                out
            }
            ChatTemplateStyle::Gemma => {
                let mut out = String::new();
                let mut pending_sys = String::new();
                for m in &msgs {
                    match m.role.as_str() {
                        "system" => {
                            if !pending_sys.is_empty() {
                                pending_sys.push_str("\n\n");
                            }
                            pending_sys.push_str(&m.content);
                        }
                        "assistant" => {
                            out.push_str(&format!(
                                "<start_of_turn>model\n{}<end_of_turn>\n",
                                m.content
                            ));
                        }
                        _ => {
                            out.push_str("<start_of_turn>user\n");
                            if !pending_sys.is_empty() {
                                out.push_str(&pending_sys);
                                out.push_str("\n\n");
                                pending_sys.clear();
                            }
                            out.push_str(&format!("{}<end_of_turn>\n", m.content));
                        }
                    }
                }
                out.push_str("<start_of_turn>model\n");
                out
            }
            ChatTemplateStyle::Phi3 => {
                let mut out = String::new();
                for m in &msgs {
                    let role = match m.role.as_str() {
                        "system" => "system",
                        "assistant" => "assistant",
                        _ => "user",
                    };
                    out.push_str(&format!("<|{role}|>\n{}<|end|>\n", m.content));
                }
                out.push_str("<|assistant|>\n");
                out
            }
            ChatTemplateStyle::Mistral => {
                let mut out = String::new();
                let mut pending_sys = String::new();
                for m in &msgs {
                    match m.role.as_str() {
                        "system" => {
                            pending_sys.push_str(&m.content);
                            pending_sys.push_str("\n\n");
                        }
                        "user" => {
                            out.push_str("[INST] ");
                            if !pending_sys.is_empty() {
                                out.push_str(&pending_sys);
                                pending_sys.clear();
                            }
                            out.push_str(&m.content);
                            out.push_str(" [/INST]");
                        }
                        "assistant" => {
                            out.push(' ');
                            out.push_str(&m.content);
                            out.push_str("</s>");
                        }
                        _ => {
                            out.push_str(&format!("[INST] {} [/INST]", m.content));
                        }
                    }
                }
                out
            }
            ChatTemplateStyle::Plain => {
                let mut out = String::new();
                for m in &msgs {
                    let label = match m.role.as_str() {
                        "system" => "System",
                        "assistant" => "Assistant",
                        _ => "User",
                    };
                    out.push_str(&format!("{label}: {}\n", m.content));
                }
                out.push_str("Assistant:");
                out
            }
        }
    }
}
