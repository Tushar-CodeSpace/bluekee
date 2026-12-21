mod bpe;
mod chat_template;

use std::collections::{HashMap, HashSet};

use candle_core::quantized::gguf_file::{self, Value};

use crate::error::{BluekeeError, Result};
use bpe::{build_gpt2_byte_maps, pretokenize_gpt2};
use chat_template::detect_chat_style;

pub use bpe::IncrementalDecoder;
pub use chat_template::{ChatMessage, ChatTemplateStyle};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokModel {
    /// SentencePiece-style unigram/BPE with `▁` space prefix and score-ranked merges.
    SentencePiece,
    /// GPT-2 / tiktoken byte-level BPE with ranked merge pairs.
    Gpt2Bpe,
}

pub struct GgufTokenizer {
    model_kind: TokModel,
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    scores: Vec<f32>,
    /// Ranked pairs for GPT-2 BPE merges: "left\0right" -> rank (lower = merge earlier)
    merges: HashMap<Box<str>, usize>,
    /// Special/control/user-defined tokens (longest first) for literal matching
    special_tokens: Vec<(String, u32)>,
    special_id_set: HashSet<u32>,
    bos_id: Option<u32>,
    eos_ids: HashSet<u32>,
    add_bos: bool,
    gpt2_byte_to_char: [char; 256],
    gpt2_char_to_byte: HashMap<char, u8>,
    pub chat_style: ChatTemplateStyle,
}

impl GgufTokenizer {
    pub fn from_gguf(ct: &gguf_file::Content) -> Result<Self> {
        let get_str = |key: &str| -> Option<String> {
            ct.metadata
                .get(key)
                .and_then(|v| v.to_string().ok())
                .cloned()
        };
        let get_u32 = |key: &str| -> Option<u32> {
            let v = ct.metadata.get(key)?;
            v.to_u32()
                .ok()
                .or_else(|| v.to_u64().ok().map(|x| x as u32))
                .or_else(|| v.to_i32().ok().map(|x| x as u32))
        };
        let get_bool =
            |key: &str| -> Option<bool> { ct.metadata.get(key).and_then(|v| v.to_bool().ok()) };

        let model_name = get_str("tokenizer.ggml.model").unwrap_or_else(|| "llama".into());
        let model_kind = match model_name.as_str() {
            "gpt2" | "bpe" => TokModel::Gpt2Bpe,
            _ => TokModel::SentencePiece,
        };

        let tokens_val = ct
            .metadata
            .get("tokenizer.ggml.tokens")
            .ok_or_else(|| BluekeeError::Inference("GGUF missing tokenizer.ggml.tokens".into()))?;
        let tokens: Vec<String> = match tokens_val {
            Value::Array(arr) => arr
                .iter()
                .map(|v| v.to_string().cloned().unwrap_or_default())
                .collect(),
            _ => {
                return Err(BluekeeError::Inference(
                    "tokenizer.ggml.tokens is not an array".into(),
                ));
            }
        };

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (idx, tok) in tokens.iter().enumerate() {
            token_to_id.entry(tok.clone()).or_insert(idx as u32);
        }

        let scores: Vec<f32> = match ct.metadata.get("tokenizer.ggml.scores") {
            Some(Value::Array(arr)) => arr.iter().map(|v| v.to_f32().unwrap_or(0.0)).collect(),
            _ => vec![0.0; tokens.len()],
        };

        let token_types: Vec<i32> = match ct.metadata.get("tokenizer.ggml.token_type") {
            Some(Value::Array(arr)) => arr
                .iter()
                .map(|v| {
                    v.to_i32()
                        .or_else(|_| v.to_u32().map(|x| x as i32))
                        .unwrap_or(1)
                })
                .collect(),
            _ => vec![1; tokens.len()],
        };

        let mut merges = HashMap::new();
        if let Some(Value::Array(arr)) = ct.metadata.get("tokenizer.ggml.merges") {
            merges.reserve(arr.len());
            for (rank, v) in arr.iter().enumerate() {
                if let Ok(line) = v.to_string()
                    && let Some((a, b)) = line.split_once(' ')
                {
                    let mut key = String::with_capacity(a.len() + 1 + b.len());
                    key.push_str(a);
                    key.push('\0');
                    key.push_str(b);
                    merges.insert(key.into_boxed_str(), rank);
                }
            }
        }

        // Collect special/control/user-defined tokens (type 3 = control, 4 = user-defined)
        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        let mut special_id_set = HashSet::new();
        for (idx, tok) in tokens.iter().enumerate() {
            let ty = token_types.get(idx).copied().unwrap_or(1);
            let is_special = ty == 3 || ty == 4;
            if is_special && !tok.is_empty() {
                special_tokens.push((tok.clone(), idx as u32));
                special_id_set.insert(idx as u32);
            }
        }
        // Sort longest first so greedy literal matching picks the most specific token.
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let bos_id = get_u32("tokenizer.ggml.bos_token_id");
        let eos_id = get_u32("tokenizer.ggml.eos_token_id");
        let add_bos = get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(matches!(model_kind, TokModel::SentencePiece));

        let mut eos_ids = HashSet::new();
        if let Some(id) = eos_id {
            eos_ids.insert(id);
        }
        // Add common chat turn-end / stop tokens when present in the vocab.
        for marker in [
            "<|im_end|>",
            "<|eot_id|>",
            "<|eom_id|>",
            "<|end_of_text|>",
            "<|end|>",
            "<end_of_turn>",
            "<|endoftext|>",
            "</s>",
        ] {
            if let Some(&id) = token_to_id.get(marker) {
                eos_ids.insert(id);
            }
        }

        let (gpt2_byte_to_char, gpt2_char_to_byte) = build_gpt2_byte_maps();

        let chat_template_raw = get_str("tokenizer.chat_template");
        let arch = get_str("general.architecture").unwrap_or_default();
        let chat_style = detect_chat_style(chat_template_raw.as_deref(), &arch, &token_to_id);

        Ok(Self {
            model_kind,
            tokens,
            token_to_id,
            scores,
            merges,
            special_tokens,
            special_id_set,
            bos_id,
            eos_ids,
            add_bos,
            gpt2_byte_to_char,
            gpt2_char_to_byte,
            chat_style,
        })
    }

    pub fn is_eos(&self, token_id: u32) -> bool {
        self.eos_ids.contains(&token_id)
    }

    pub fn decode_lossy(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn encode(&self, text: &str, prepend_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if prepend_bos
            && self.add_bos
            && let Some(bos) = self.bos_id
        {
            out.push(bos);
        }

        // Split around literal special tokens so chat headers map cleanly.
        let mut rest = text;
        let mut at_start = true;
        while !rest.is_empty() {
            if let Some((pos, len, id)) = self.find_earliest_special(rest) {
                if pos > 0 {
                    let chunk = &rest[..pos];
                    self.encode_normal(chunk, at_start, &mut out);
                }
                // Avoid duplicate BOS if prompt already starts with BOS token literal.
                if !(out.last().copied() == Some(id) && self.bos_id == Some(id)) {
                    out.push(id);
                }
                rest = &rest[pos + len..];
                at_start = false;
            } else {
                self.encode_normal(rest, at_start, &mut out);
                break;
            }
        }

        out
    }

    fn find_earliest_special(&self, text: &str) -> Option<(usize, usize, u32)> {
        let mut best: Option<(usize, usize, u32)> = None;
        for (tok, id) in &self.special_tokens {
            if let Some(pos) = text.find(tok.as_str()) {
                let candidate = (pos, tok.len(), *id);
                match best {
                    None => best = Some(candidate),
                    Some((bp, bl, _)) if pos < bp || (pos == bp && tok.len() > bl) => {
                        best = Some(candidate);
                    }
                    _ => {}
                }
            }
        }
        best
    }

    fn encode_normal(&self, text: &str, at_start: bool, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        match self.model_kind {
            TokModel::SentencePiece => self.encode_spm(text, at_start, out),
            TokModel::Gpt2Bpe => self.encode_gpt2(text, out),
        }
    }

    fn encode_spm(&self, text: &str, at_start: bool, out: &mut Vec<u32>) {
        // SentencePiece replaces spaces with '▁' (U+2581) and optionally prefixes start.
        let mut normalized = String::with_capacity(text.len() + 4);
        if at_start && !text.starts_with(' ') {
            normalized.push('▁');
        }
        for ch in text.chars() {
            if ch == ' ' {
                normalized.push('▁');
            } else {
                normalized.push(ch);
            }
        }

        // Start with single UTF-8 characters (falling back to byte tokens if unknown).
        let mut symbols: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();

        // Repeatedly merge the adjacent pair whose merged token has the highest score.
        let mut merged_buf = String::with_capacity(64);
        while symbols.len() >= 2 {
            let mut best_idx: Option<usize> = None;
            let mut best_score = f32::NEG_INFINITY;
            for i in 0..symbols.len() - 1 {
                merged_buf.clear();
                merged_buf.push_str(&symbols[i]);
                merged_buf.push_str(&symbols[i + 1]);
                if let Some(&id) = self.token_to_id.get(merged_buf.as_str()) {
                    let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    if score > best_score {
                        best_score = score;
                        best_idx = Some(i);
                    }
                }
            }
            if let Some(idx) = best_idx {
                let next = symbols.remove(idx + 1);
                symbols[idx].push_str(&next);
            } else {
                break;
            }
        }

        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                for b in sym.bytes() {
                    let byte_tok = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&byte_tok) {
                        out.push(id);
                    }
                }
            }
        }
    }

    fn encode_gpt2(&self, text: &str, out: &mut Vec<u32>) {
        // Simple GPT-2/Llama-3-friendly pre-tokenization keeping leading spaces attached to words.
        for chunk in pretokenize_gpt2(text) {
            let mut symbols: Vec<String> = chunk
                .bytes()
                .map(|b| self.gpt2_byte_to_char[b as usize].to_string())
                .collect();

            if !self.merges.is_empty() {
                let mut pair_buf = String::with_capacity(64);
                while symbols.len() >= 2 {
                    let mut best: Option<(usize, usize)> = None; // (rank, idx)
                    for i in 0..symbols.len() - 1 {
                        pair_buf.clear();
                        pair_buf.push_str(&symbols[i]);
                        pair_buf.push('\0');
                        pair_buf.push_str(&symbols[i + 1]);
                        if let Some(&rank) = self.merges.get(pair_buf.as_str())
                            && best.is_none_or(|(br, _)| rank < br)
                        {
                            best = Some((rank, i));
                        }
                    }
                    if let Some((_, idx)) = best {
                        let next = symbols.remove(idx + 1);
                        symbols[idx].push_str(&next);
                    } else {
                        break;
                    }
                }
            } else {
                // Fallback when merges array is absent: greedy longest vocab match.
                let joined: String = symbols.concat();
                let chars: Vec<char> = joined.chars().collect();
                let mut pos = 0;
                while pos < chars.len() {
                    let mut end = chars.len().min(pos + 64);
                    let mut matched = false;
                    while end > pos {
                        let cand: String = chars[pos..end].iter().collect();
                        if let Some(&id) = self.token_to_id.get(&cand) {
                            out.push(id);
                            pos = end;
                            matched = true;
                            break;
                        }
                        end -= 1;
                    }
                    if !matched {
                        pos += 1;
                    }
                }
                continue;
            }

            for sym in symbols {
                if let Some(&id) = self.token_to_id.get(&sym) {
                    out.push(id);
                } else {
                    for ch in sym.chars() {
                        let s = ch.to_string();
                        if let Some(&id) = self.token_to_id.get(&s) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    pub fn decode_token_bytes(&self, token_id: u32) -> Vec<u8> {
        let Some(tok) = self.tokens.get(token_id as usize) else {
            return Vec::new();
        };
        // Preserve structural reasoning & tool-call markers so streaming splitters
        // and extractors can separate them cleanly even when flagged as special tokens.
        if matches!(
            tok.as_str(),
            "<think>" | "</think>" | "<tool_call>" | "</tool_call>"
        ) {
            return tok.as_bytes().to_vec();
        }
        if self.special_id_set.contains(&token_id) || self.eos_ids.contains(&token_id) {
            return Vec::new();
        }

        match self.model_kind {
            TokModel::SentencePiece => {
                if let Some(hex_str) = tok.strip_prefix("<0x").and_then(|s| s.strip_suffix('>'))
                    && hex_str.len() == 2
                    && let Ok(b) = u8::from_str_radix(hex_str, 16)
                {
                    return vec![b];
                }
                tok.replace('▁', " ").into_bytes()
            }
            TokModel::Gpt2Bpe => {
                let mut bytes = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&b) = self.gpt2_char_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                bytes
            }
        }
    }

    #[cfg(test)]
    pub fn decode(&self, ids: &[u32]) -> String {
        self.decode_lossy(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_and_llama3_formatting() {
        let (b2c, c2b) = build_gpt2_byte_maps();
        let tok = GgufTokenizer {
            model_kind: TokModel::Gpt2Bpe,
            tokens: vec![],
            token_to_id: HashMap::new(),
            scores: vec![],
            merges: HashMap::new(),
            special_tokens: vec![],
            special_id_set: HashSet::new(),
            bos_id: None,
            eos_ids: HashSet::new(),
            add_bos: false,
            gpt2_byte_to_char: b2c,
            gpt2_char_to_byte: c2b,
            chat_style: ChatTemplateStyle::ChatMl,
        };
        let prompt = tok.format_chat(
            &[ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            Some("Be brief."),
        );
        assert_eq!(
            prompt,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(tok.decode(&[]), "");
    }
}
