use candle_transformers::generation::{LogitsProcessor, Sampling};

use super::GenerationParams;

pub(crate) fn build_logits_processor(params: &GenerationParams) -> LogitsProcessor {
    let seed = params.seed.unwrap_or(299_792_458);
    let temp = params.temperature.unwrap_or(0.8);
    if temp <= 0.0 {
        return LogitsProcessor::from_sampling(seed, Sampling::ArgMax);
    }
    let top_p = params.top_p.filter(|&p| p > 0.0 && p < 1.0);
    let top_k = params.top_k.filter(|&k| k > 0);
    let sampling = match (top_k, top_p) {
        (Some(k), Some(p)) => Sampling::TopKThenTopP {
            k,
            p,
            temperature: temp,
        },
        (Some(k), None) => Sampling::TopK {
            k,
            temperature: temp,
        },
        (None, Some(p)) => Sampling::TopP {
            p,
            temperature: temp,
        },
        (None, None) => Sampling::All { temperature: temp },
    };
    LogitsProcessor::from_sampling(seed, sampling)
}

pub(crate) fn find_stop<'a>(text: &str, stops: &'a [String]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for s in stops {
        if let Some(pos) = text.find(s.as_str())
            && best.is_none_or(|(bp, _)| pos < bp)
        {
            best = Some((pos, s.as_str()));
        }
    }
    best
}

/// Returns the byte length of the longest suffix of `text` that is a proper
/// prefix of any stop string, so non-matching tokens stream immediately.
pub(crate) fn longest_stop_prefix_suffix(text: &str, stops: &[String]) -> usize {
    let tb = text.as_bytes();
    let mut best = 0usize;
    for s in stops {
        let sb = s.as_bytes();
        let max_len = tb.len().min(sb.len().saturating_sub(1));
        for len in (best + 1..=max_len).rev() {
            if tb[tb.len() - len..] == sb[..len] {
                best = len;
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::longest_stop_prefix_suffix;

    #[test]
    fn stop_prefix_suffix_only_holds_matching_tails() {
        let stops = vec!["<|im_end|>".to_string(), "<|im_start|>".to_string()];
        assert_eq!(
            longest_stop_prefix_suffix("Hello! How can I assist you today?", &stops),
            0
        );
        assert_eq!(longest_stop_prefix_suffix("Hello <", &stops), 1);
        assert_eq!(longest_stop_prefix_suffix("Hello <|im_", &stops), 5);
        assert_eq!(longest_stop_prefix_suffix("a < b", &stops), 0);
    }
}
