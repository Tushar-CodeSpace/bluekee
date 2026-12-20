use std::collections::HashMap;

/// Buffers incomplete UTF-8 sequences during token-by-token streaming.
pub struct IncrementalDecoder {
    pending: Vec<u8>,
}

impl IncrementalDecoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(valid) => {
                let out = valid.to_string();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                let out = String::from_utf8_lossy(&self.pending[..valid_up_to]).into_owned();
                if let Some(err_len) = e.error_len() {
                    // Truly invalid byte sequence; emit replacement and skip it.
                    let mut s = out;
                    s.push('\u{FFFD}');
                    self.pending.drain(..valid_up_to + err_len);
                    s
                } else {
                    // Incomplete multi-byte UTF-8 tail; wait for next token.
                    self.pending.drain(..valid_up_to);
                    out
                }
            }
        }
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

pub(crate) fn pretokenize_gpt2(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        let ch = text[i..].chars().next().unwrap();
        if ch == '\n' || ch == '\r' {
            i += ch.len_utf8();
            while i < bytes.len() && matches!(bytes[i], b'\n' | b'\r') {
                i += 1;
            }
            chunks.push(&text[start..i]);
        } else if ch == ' ' {
            i += 1;
            if i < bytes.len() {
                let next = text[i..].chars().next().unwrap();
                if next.is_alphabetic() {
                    while i < bytes.len() {
                        let c = text[i..].chars().next().unwrap();
                        if c.is_alphabetic() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                } else if next.is_ascii_digit() {
                    i += 1;
                } else if next == ' ' {
                    while i < bytes.len() && bytes[i] == b' ' {
                        i += 1;
                    }
                } else if next != '\n' && next != '\r' {
                    i += next.len_utf8();
                }
            }
            chunks.push(&text[start..i]);
        } else if ch.is_alphabetic() {
            while i < bytes.len() {
                let c = text[i..].chars().next().unwrap();
                if c.is_alphabetic() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
        } else if ch.is_ascii_digit() {
            i += 1;
            chunks.push(&text[start..i]);
        } else {
            i += ch.len_utf8();
            while i < bytes.len() {
                let c = text[i..].chars().next().unwrap();
                if !c.is_alphanumeric() && !c.is_whitespace() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
        }
    }
    chunks
}

pub(crate) fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);

    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (b, c_code) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c_code).unwrap();
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_utf8_decoder_buffers_split_emoji() {
        let emoji = "🚀".as_bytes();
        let mut dec = IncrementalDecoder::new();
        assert_eq!(dec.push(&emoji[..2]), "");
        assert_eq!(dec.push(&emoji[2..]), "🚀");
        assert_eq!(dec.flush(), "");
    }

    #[test]
    fn gpt2_byte_map_is_bijective() {
        let (b2c, c2b) = build_gpt2_byte_maps();
        for b in 0u8..=255u8 {
            assert_eq!(c2b.get(&b2c[b as usize]), Some(&b));
        }
        assert_eq!(b2c[b' ' as usize], 'Ġ');
        assert_eq!(b2c[b'\n' as usize], 'Ċ');
    }
}
