use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Tensor};
use candle_transformers::models::{
    quantized_gemma3, quantized_llama, quantized_phi3, quantized_qwen2, quantized_qwen3,
    quantized_qwen3_moe,
};

use super::streaming::StreamingModel;
use crate::error::{BluekeeError, Result};

pub(crate) enum ModelBackend {
    Llama(quantized_llama::ModelWeights),
    Qwen2(quantized_qwen2::ModelWeights),
    Qwen3(quantized_qwen3::ModelWeights),
    Qwen3Moe(quantized_qwen3_moe::GGUFQWenMoE),
    Phi3(quantized_phi3::ModelWeights),
    Gemma3(quantized_gemma3::ModelWeights),
    Streaming(Box<StreamingModel>),
}

impl ModelBackend {
    pub(crate) fn from_gguf<R: std::io::Read + std::io::Seek>(
        arch: &str,
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> Result<Self> {
        let map_err = |e: candle_core::Error| {
            BluekeeError::Inference(format!("failed to load '{arch}' weights: {e}"))
        };
        match arch {
            "qwen2" => Ok(Self::Qwen2(
                quantized_qwen2::ModelWeights::from_gguf(ct, reader, device).map_err(map_err)?,
            )),
            "qwen3" => Ok(Self::Qwen3(
                quantized_qwen3::ModelWeights::from_gguf(ct, reader, device).map_err(map_err)?,
            )),
            "qwen3moe" => Ok(Self::Qwen3Moe(
                quantized_qwen3_moe::GGUFQWenMoE::from_gguf(ct, reader, device, DType::F32)
                    .map_err(map_err)?,
            )),
            "phi3" => Ok(Self::Phi3(
                quantized_phi3::ModelWeights::from_gguf(false, ct, reader, device)
                    .map_err(map_err)?,
            )),
            "gemma" | "gemma2" | "gemma3" => Ok(Self::Gemma3(
                quantized_gemma3::ModelWeights::from_gguf(ct, reader, device).map_err(map_err)?,
            )),
            "llama" | "mistral" | "smollm" | "smollm2" | "tinyllama" => Ok(Self::Llama(
                quantized_llama::ModelWeights::from_gguf(ct, reader, device).map_err(map_err)?,
            )),
            other => Err(BluekeeError::Unsupported(format!(
                "GGUF architecture '{other}' is not yet supported (supported: llama, mistral, smollm, qwen2, qwen3, qwen3moe, phi3, gemma/gemma2/gemma3)"
            ))),
        }
    }

    pub(crate) fn clear_kv_cache(&mut self) {
        match self {
            Self::Llama(m) => m.clear_kv_cache(),
            Self::Qwen2(m) => m.clear_kv_cache(),
            Self::Qwen3(m) => m.clear_kv_cache(),
            Self::Streaming(m) => m.clear_kv_cache(),
            // phi3, gemma3, and qwen3moe reset internal KV caches when forward() receives index_pos == 0.
            Self::Phi3(_) | Self::Gemma3(_) | Self::Qwen3Moe(_) => {}
        }
    }

    pub(crate) fn supports_incremental_prefill(&self) -> bool {
        // Candle 0.11.1's quantized_gemma3 hits a mask dtype mismatch (F32 vs U32) on
        // multi-token prefills when index_pos > 0, so always reset and prefill from 0.
        !matches!(self, Self::Gemma3(_))
    }

    pub(crate) fn forward(&mut self, x: &Tensor, index_pos: usize) -> candle_core::Result<Tensor> {
        match self {
            Self::Llama(m) => m.forward(x, index_pos),
            Self::Qwen2(m) => m.forward(x, index_pos),
            Self::Qwen3(m) => m.forward(x, index_pos),
            Self::Qwen3Moe(m) => m.forward(x, index_pos),
            Self::Phi3(m) => m.forward(x, index_pos),
            Self::Gemma3(m) => m.forward(x, index_pos),
            Self::Streaming(m) => m.forward(x, index_pos),
        }
    }

    pub(crate) fn mode_label(&self) -> String {
        match self {
            Self::Streaming(m) if m.is_fully_cached() => {
                format!("full-ram ({} layers, quant-embd)", m.total_layers())
            }
            Self::Streaming(m) => format!(
                "streaming ({}/{} layers cached)",
                m.cached_layers(),
                m.total_layers()
            ),
            Self::Qwen3Moe(_) => "full-ram (MoE)".into(),
            _ => "full-ram".into(),
        }
    }
}
