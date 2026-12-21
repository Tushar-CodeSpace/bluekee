//! Layer-by-layer disk-streaming GGUF transformer engine (AirLLM / FlexGen style).
//!
//! Instead of loading every transformer block into RAM at once, `StreamingModel`
//! pins only the quantized token embedding table (`token_embd.weight`), final
//! RMSNorm, and output head (`QMatMul`). Transformer layers (`blk.0` .. `blk.N-1`)
//! are read directly from the GGUF file on demand into a bounded LRU layer cache
//! (`max_cached_layers`, down to 1 layer!). Per-layer KV caches are kept separately
//! so evicting a layer's weights never drops conversation context.
//!
//! Supports: `llama` (and `mistral`/`smollm`/`smollm2`/`tinyllama`), `qwen2`, and `qwen3`.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use std::sync::Arc;

use candle_core::quantized::{QMatMul, QTensor, gguf_file};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::Module;
use candle_transformers::quantized_nn::RmsNorm;
use candle_transformers::utils::{build_causal_mask, repeat_kv};

use crate::error::{BluekeeError, Result};

const STREAM_READ_BUF: usize = 4 * 1024 * 1024;

struct StreamLayer {
    attn_q: QMatMul,
    attn_k: QMatMul,
    attn_v: QMatMul,
    attn_q_norm: Option<RmsNorm>,
    attn_k_norm: Option<RmsNorm>,
    attn_bq: Option<Tensor>,
    attn_bk: Option<Tensor>,
    attn_bv: Option<Tensor>,
    attn_o: QMatMul,
    attn_norm: RmsNorm,
    ffn_gate: QMatMul,
    ffn_up: QMatMul,
    ffn_down: QMatMul,
    ffn_norm: RmsNorm,
}

impl StreamLayer {
    fn load(
        ct: &gguf_file::Content,
        reader: &mut BufReader<File>,
        layer_idx: usize,
        device: &Device,
        expect_qkv_bias: bool,
        expect_qk_norm: bool,
        eps: f64,
    ) -> Result<Self> {
        let map_e = |e: candle_core::Error| {
            BluekeeError::Inference(format!("streaming load blk.{layer_idx} failed: {e}"))
        };
        let p = format!("blk.{layer_idx}");
        let attn_q = QMatMul::from_qtensor(
            ct.tensor(reader, &format!("{p}.attn_q.weight"), device)
                .map_err(map_e)?,
        )
        .map_err(map_e)?;
        let attn_k = QMatMul::from_qtensor(
            ct.tensor(reader, &format!("{p}.attn_k.weight"), device)
                .map_err(map_e)?,
        )
        .map_err(map_e)?;
        let attn_v = QMatMul::from_qtensor(
            ct.tensor(reader, &format!("{p}.attn_v.weight"), device)
                .map_err(map_e)?,
        )
        .map_err(map_e)?;
        let attn_o = QMatMul::from_qtensor(
            ct.tensor(reader, &format!("{p}.attn_output.weight"), device)
                .map_err(map_e)?,
        )
        .map_err(map_e)?;

        let (attn_bq, attn_bk, attn_bv) = if expect_qkv_bias {
            let bq = ct
                .tensor(reader, &format!("{p}.attn_q.bias"), device)
                .ok()
                .and_then(|t| t.dequantize(device).ok());
            let bk = ct
                .tensor(reader, &format!("{p}.attn_k.bias"), device)
                .ok()
                .and_then(|t| t.dequantize(device).ok());
            let bv = ct
                .tensor(reader, &format!("{p}.attn_v.bias"), device)
                .ok()
                .and_then(|t| t.dequantize(device).ok());
            (bq, bk, bv)
        } else {
            (None, None, None)
        };

        let attn_norm_w = ct
            .tensor(reader, &format!("{p}.attn_norm.weight"), device)
            .map_err(map_e)?;
        let ffn_norm_w = ct
            .tensor(reader, &format!("{p}.ffn_norm.weight"), device)
            .map_err(map_e)?;
        let ffn_gate = QMatMul::from_qtensor(
            ct.tensor(reader, &format!("{p}.ffn_gate.weight"), device)
                .map_err(map_e)?,
        )
        .map_err(map_e)?;
        let ffn_up = QMatMul::from_qtensor(
            ct.tensor(reader, &format!("{p}.ffn_up.weight"), device)
                .map_err(map_e)?,
        )
        .map_err(map_e)?;
        let ffn_down = QMatMul::from_qtensor(
            ct.tensor(reader, &format!("{p}.ffn_down.weight"), device)
                .map_err(map_e)?,
        )
        .map_err(map_e)?;

        let (attn_q_norm, attn_k_norm) = if expect_qk_norm {
            let qn = ct
                .tensor(reader, &format!("{p}.attn_q_norm.weight"), device)
                .map_err(map_e)?;
            let kn = ct
                .tensor(reader, &format!("{p}.attn_k_norm.weight"), device)
                .map_err(map_e)?;
            (
                Some(RmsNorm::from_qtensor(qn, eps).map_err(map_e)?),
                Some(RmsNorm::from_qtensor(kn, eps).map_err(map_e)?),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            attn_q,
            attn_k,
            attn_v,
            attn_q_norm,
            attn_k_norm,
            attn_bq,
            attn_bk,
            attn_bv,
            attn_o,
            attn_norm: RmsNorm::from_qtensor(attn_norm_w, eps).map_err(map_e)?,
            ffn_gate,
            ffn_up,
            ffn_down,
            ffn_norm: RmsNorm::from_qtensor(ffn_norm_w, eps).map_err(map_e)?,
        })
    }
}

pub struct StreamingModel {
    content: gguf_file::Content,
    reader: BufReader<File>,
    prefetch_reader: BufReader<File>,
    device: Device,
    tok_embd: Arc<QTensor>,
    norm: RmsNorm,
    output: QMatMul,
    cos: Tensor,
    sin: Tensor,
    neg_inf: Tensor,
    block_count: usize,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    rms_norm_eps: f64,
    rope_is_neox: bool,
    expect_qkv_bias: bool,
    expect_qk_norm: bool,
    max_cached_layers: usize,
    layer_cache: HashMap<usize, StreamLayer>,
    lru_order: VecDeque<usize>,
    kv_caches: Vec<Option<(Tensor, Tensor)>>,
    masks: HashMap<(usize, usize), Tensor>,
    pub disk_layer_loads: u64,
}

impl StreamingModel {
    pub fn from_gguf(
        path: PathBuf,
        max_cached_layers: usize,
        context_length: usize,
        device: &Device,
    ) -> Result<Self> {
        let file = File::open(&path)?;
        let mut reader = BufReader::with_capacity(STREAM_READ_BUF, file);
        let content = gguf_file::Content::read(&mut reader)
            .map_err(|e| BluekeeError::Inference(format!("streaming GGUF header failed: {e}")))?;

        let map_e = |e: candle_core::Error| BluekeeError::Inference(e.to_string());
        let arch = content
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .map(|s| s.to_lowercase())
            .unwrap_or_else(|| "llama".into());

        let md_u32 = |suffix: &str| -> Result<usize> {
            let key = format!("{arch}.{suffix}");
            let v = content.metadata.get(&key).ok_or_else(|| {
                BluekeeError::Inference(format!("missing GGUF key '{key}' for streaming load"))
            })?;
            v.to_u32()
                .map(|x| x as usize)
                .or_else(|_| v.to_u64().map(|x| x as usize))
                .map_err(map_e)
        };
        let md_f32 = |suffix: &str, default: f32| -> f32 {
            let key = format!("{arch}.{suffix}");
            content
                .metadata
                .get(&key)
                .and_then(|v| v.to_f32().ok())
                .unwrap_or(default)
        };

        let block_count = md_u32("block_count")?;
        let embedding_length = md_u32("embedding_length")?;
        let n_head = md_u32("attention.head_count")?;
        let n_kv_head = md_u32("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = md_u32("attention.key_length").unwrap_or(embedding_length / n_head.max(1));
        let rms_norm_eps = md_f32("attention.layer_norm_rms_epsilon", 1e-5) as f64;
        let rope_freq_base = md_f32("rope.freq_base", 10_000.0);

        let expect_qkv_bias = arch == "qwen2";
        let expect_qk_norm = arch == "qwen3";
        // Qwen2 and Qwen3 use NeoX (split-half) RoPE; Llama/Mistral/SmolLM use interleaved RoPE.
        let rope_is_neox = matches!(arch.as_str(), "qwen2" | "qwen3");

        let tok_embd = Arc::new(
            content
                .tensor(&mut reader, "token_embd.weight", device)
                .map_err(map_e)?,
        );
        let norm_w = content
            .tensor(&mut reader, "output_norm.weight", device)
            .map_err(map_e)?;
        let norm = RmsNorm::from_qtensor(norm_w, rms_norm_eps).map_err(map_e)?;
        let output = match content.tensor(&mut reader, "output.weight", device) {
            Ok(w) => QMatMul::from_qtensor(w).map_err(map_e)?,
            Err(_) => {
                // Tied word embeddings: share the exact same Arc<QTensor> without duplicating RAM.
                QMatMul::from_arc(Arc::clone(&tok_embd)).map_err(map_e)?
            }
        };

        let ctx = context_length.max(128);
        let (cos, sin) =
            precompute_freqs_cis(head_dim, rope_freq_base, ctx, device).map_err(map_e)?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, device).map_err(map_e)?;

        let prefetch_file = File::open(&path)?;
        let prefetch_reader = BufReader::with_capacity(STREAM_READ_BUF, prefetch_file);
        let capped_cache = max_cached_layers.clamp(1, block_count);
        Ok(Self {
            content,
            reader,
            prefetch_reader,
            device: device.clone(),
            tok_embd,
            norm,
            output,
            cos,
            sin,
            neg_inf,
            block_count,
            n_head,
            n_kv_head,
            head_dim,
            rms_norm_eps,
            rope_is_neox,
            expect_qkv_bias,
            expect_qk_norm,
            max_cached_layers: capped_cache,
            layer_cache: HashMap::with_capacity(capped_cache),
            lru_order: VecDeque::with_capacity(capped_cache),
            kv_caches: (0..block_count).map(|_| None).collect(),
            masks: HashMap::new(),
            disk_layer_loads: 0,
        })
    }

    pub fn cached_layers(&self) -> usize {
        self.max_cached_layers
    }

    pub fn total_layers(&self) -> usize {
        self.block_count
    }

    pub fn is_fully_cached(&self) -> bool {
        self.max_cached_layers >= self.block_count
    }

    pub fn clear_kv_cache(&mut self) {
        for slot in &mut self.kv_caches {
            *slot = None;
        }
    }

    fn insert_layer(&mut self, idx: usize, layer: StreamLayer) {
        if self.layer_cache.contains_key(&idx) {
            if !self.is_fully_cached() {
                self.lru_order.retain(|&x| x != idx);
                self.lru_order.push_back(idx);
            }
            return;
        }
        while self.layer_cache.len() >= self.max_cached_layers {
            if let Some(evict) = self.lru_order.pop_front() {
                self.layer_cache.remove(&evict);
            } else {
                break;
            }
        }
        self.layer_cache.insert(idx, layer);
        self.lru_order.push_back(idx);
        self.disk_layer_loads += 1;
    }

    fn ensure_layer_loaded(&mut self, idx: usize) -> Result<()> {
        if self.layer_cache.contains_key(&idx) {
            if !self.is_fully_cached() {
                self.lru_order.retain(|&x| x != idx);
                self.lru_order.push_back(idx);
            }
            return Ok(());
        }

        let layer = StreamLayer::load(
            &self.content,
            &mut self.reader,
            idx,
            &self.device,
            self.expect_qkv_bias,
            self.expect_qk_norm,
            self.rms_norm_eps,
        )?;
        self.insert_layer(idx, layer);
        Ok(())
    }

    fn get_mask(&mut self, seq_len: usize, index_pos: usize) -> candle_core::Result<Tensor> {
        let kv_len = index_pos + seq_len;
        if let Some(m) = self.masks.get(&(seq_len, kv_len)) {
            Ok(m.clone())
        } else {
            let m = build_causal_mask(seq_len, index_pos, &self.device)?;
            self.masks.insert((seq_len, kv_len), m.clone());
            Ok(m)
        }
    }

    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> candle_core::Result<Tensor> {
        let (b_sz, seq_len) = x.dims2()?;
        let mask = if seq_len == 1 {
            None
        } else {
            Some(self.get_mask(seq_len, index_pos)?)
        };

        // Quantized embedding lookup: only dequantizes the active prompt/token rows!
        let mut h = self.tok_embd.embedding(x)?;

        for layer_idx in 0..self.block_count {
            self.ensure_layer_loaded(layer_idx)
                .map_err(|e| candle_core::Error::Msg(e.to_string()))?;

            // Overlap disk read of layer `layer_idx + 1` with CPU compute of `layer_idx`.
            let next_idx = layer_idx + 1;
            let should_prefetch =
                next_idx < self.block_count && !self.layer_cache.contains_key(&next_idx);

            let prefetched: Option<Result<StreamLayer>> = if should_prefetch {
                let content_ref = &self.content;
                let pf_reader = &mut self.prefetch_reader;
                let device_ref = &self.device;
                let layer_ref = &self.layer_cache[&layer_idx];
                let expect_bias = self.expect_qkv_bias;
                let expect_qk_norm = self.expect_qk_norm;
                let eps = self.rms_norm_eps;
                let n_head = self.n_head;
                let n_kv_head = self.n_kv_head;
                let head_dim = self.head_dim;
                let rope_is_neox = self.rope_is_neox;
                let cos_ref = &self.cos;
                let sin_ref = &self.sin;
                let neg_inf_ref = &self.neg_inf;
                let kv_slot = &mut self.kv_caches[layer_idx];
                let mask_ref = mask.as_ref();

                let (compute_res, pf_res) = std::thread::scope(|scope| {
                    let handle = scope.spawn(move || {
                        StreamLayer::load(
                            content_ref,
                            pf_reader,
                            next_idx,
                            device_ref,
                            expect_bias,
                            expect_qk_norm,
                            eps,
                        )
                    });
                    let comp = forward_single_layer(
                        layer_ref,
                        &h,
                        b_sz,
                        seq_len,
                        index_pos,
                        n_head,
                        n_kv_head,
                        head_dim,
                        rope_is_neox,
                        cos_ref,
                        sin_ref,
                        neg_inf_ref,
                        kv_slot,
                        mask_ref,
                    );
                    let pf = handle.join().unwrap_or_else(|_| {
                        Err(BluekeeError::Inference("prefetch thread panicked".into()))
                    });
                    (comp, pf)
                });
                h = compute_res?;
                Some(pf_res)
            } else {
                h = forward_single_layer(
                    &self.layer_cache[&layer_idx],
                    &h,
                    b_sz,
                    seq_len,
                    index_pos,
                    self.n_head,
                    self.n_kv_head,
                    self.head_dim,
                    self.rope_is_neox,
                    &self.cos,
                    &self.sin,
                    &self.neg_inf,
                    &mut self.kv_caches[layer_idx],
                    mask.as_ref(),
                )?;
                None
            };

            if let Some(Ok(next_layer)) = prefetched {
                self.insert_layer(next_idx, next_layer);
            }
        }

        let last = self.norm.forward(&h.i((.., seq_len - 1, ..))?)?;
        self.output.forward(&last)
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_single_layer(
    layer: &StreamLayer,
    h: &Tensor,
    b_sz: usize,
    seq_len: usize,
    index_pos: usize,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    rope_is_neox: bool,
    cos: &Tensor,
    sin: &Tensor,
    neg_inf: &Tensor,
    kv_slot: &mut Option<(Tensor, Tensor)>,
    mask: Option<&Tensor>,
) -> candle_core::Result<Tensor> {
    let residual = h;
    let xn = layer.attn_norm.forward(h)?;
    let q_dim = n_head * head_dim;

    let mut q = layer.attn_q.forward(&xn)?;
    let mut k = layer.attn_k.forward(&xn)?;
    let mut v = layer.attn_v.forward(&xn)?;

    if let Some(bq) = &layer.attn_bq {
        q = q.broadcast_add(bq)?;
    }
    if let Some(bk) = &layer.attn_bk {
        k = k.broadcast_add(bk)?;
    }
    if let Some(bv) = &layer.attn_bv {
        v = v.broadcast_add(bv)?;
    }

    let q = q.reshape((b_sz, seq_len, n_head, head_dim))?;
    let q = if let Some(qn) = &layer.attn_q_norm {
        qn.forward(&q)?
    } else {
        q
    };
    let q = q.transpose(1, 2)?.contiguous()?;

    let k = k.reshape((b_sz, seq_len, n_kv_head, head_dim))?;
    let k = if let Some(kn) = &layer.attn_k_norm {
        kn.forward(&k)?
    } else {
        k
    };
    let k = k.transpose(1, 2)?.contiguous()?;
    let v = v
        .reshape((b_sz, seq_len, n_kv_head, head_dim))?
        .transpose(1, 2)?
        .contiguous()?;

    let cos_slice = cos.narrow(0, index_pos, seq_len)?;
    let sin_slice = sin.narrow(0, index_pos, seq_len)?;
    let (q, k) = if rope_is_neox {
        (
            candle_nn::rotary_emb::rope(&q, &cos_slice, &sin_slice)?,
            candle_nn::rotary_emb::rope(&k, &cos_slice, &sin_slice)?,
        )
    } else {
        (
            candle_nn::rotary_emb::rope_i(&q, &cos_slice, &sin_slice)?,
            candle_nn::rotary_emb::rope_i(&k, &cos_slice, &sin_slice)?,
        )
    };

    let (k, v) = match kv_slot.as_ref() {
        None => (k, v),
        Some((kc, vc)) => {
            if index_pos == 0 {
                (k, v)
            } else {
                (Tensor::cat(&[kc, &k], 2)?, Tensor::cat(&[vc, &v], 2)?)
            }
        }
    };
    *kv_slot = Some((k.clone(), v.clone()));

    let k = repeat_kv(k, n_head / n_kv_head)?;
    let v = repeat_kv(v, n_head / n_kv_head)?;

    let att = (q.matmul(&k.t()?)? / (head_dim as f64).sqrt())?;
    let att = match mask {
        None => att,
        Some(m) => masked_fill(&att, &m.broadcast_as(att.shape())?, neg_inf)?,
    };
    let att = candle_nn::ops::softmax_last_dim(&att)?;
    let y = att
        .matmul(&v.contiguous()?)?
        .transpose(1, 2)?
        .reshape(&[b_sz, seq_len, q_dim])?;
    let attn_out = layer.attn_o.forward(&y)?;
    let h_attn = (attn_out + residual)?;

    // SwiGLU MLP
    let xn2 = layer.ffn_norm.forward(&h_attn)?;
    let gate = layer.ffn_gate.forward(&xn2)?;
    let up = layer.ffn_up.forward(&xn2)?;
    let mlp_out = layer
        .ffn_down
        .forward(&(candle_nn::ops::silu(&gate)? * up)?)?;
    mlp_out + h_attn
}

fn precompute_freqs_cis(
    head_dim: usize,
    freq_base: f32,
    max_seq_len: usize,
    device: &Device,
) -> candle_core::Result<(Tensor, Tensor)> {
    let theta: Vec<f32> = (0..head_dim)
        .step_by(2)
        .map(|i| 1.0 / freq_base.powf(i as f32 / head_dim as f32))
        .collect();
    let theta = Tensor::new(theta.as_slice(), device)?;
    let idx_theta = Tensor::arange(0, max_seq_len as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((max_seq_len, 1))?
        .matmul(&theta.reshape((1, theta.elem_count()))?)?;
    Ok((idx_theta.cos()?, idx_theta.sin()?))
}

fn masked_fill(on_false: &Tensor, mask: &Tensor, on_true: &Tensor) -> candle_core::Result<Tensor> {
    let on_true = on_true.broadcast_as(mask.shape())?;
    mask.where_cond(&on_true, on_false)
}
