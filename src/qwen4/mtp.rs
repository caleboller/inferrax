//! Native Multi-Token Prediction (MTP) self-drafter for Qwen4 checkpoints that
//! retain embedded `mtp.*` tensors (`pre_fc_norm_embedding`, `pre_fc_norm_hidden`,
//! `fc_embedding`, `fc_hidden`, `layers.0..N`, `hyper_connection_mixer`).
//!
//! Reuses Qwen4's exact `Layer`, `routed_span`, and `hyper_connection_mixer`
//! primitives without duplicating attention, MoE, or KV-cache infrastructure.

use super::math::{STREAMS, inject, inject_scaled};
use super::{Layer, LayerMeta, build_final_spec, mixer, mixers, routed_span};
use crate::checkpoint::Checkpoint;
use crate::linear::attention::{CachedFinalBindings, State};
use crate::qwen;
use serde_json::{Value, json};
use std::rc::Rc;

const MAX_AUTOREGRESSIVE_DRAFTS: usize = 3;

pub(crate) struct Qwen4MtpSnap {
    active: bool,
    committed_pos: usize,
    last_target_hc: Option<Vec<f32>>,
    pending_tokens: Vec<u32>,
    pending_hcs: Vec<Vec<f32>>,
    delta_bufs: Option<crate::linear::BufferSnapshot>,
    qk_slots: Vec<u32>,
    cpu_snaps: Vec<Option<qwen::CpuAttentionSnap>>,
}

struct MtpShared {
    prefix: &'static str,
    embed_base: &'static str,
    embed_id: Option<usize>,
    norm_e_name: String,
    norm_e_id: Option<usize>,
    norm_h_name: String,
    norm_h_id: Option<usize>,
    fc_e_name: String,
    fc_h_name: String,
    final_base: String,
    final_ids: [Option<usize>; 3],
    lm_head_id: Option<usize>,
    cached_final: Rc<std::cell::Cell<Option<(u64, u64, bool, CachedFinalBindings)>>>,
    width: usize,
    eps: f32,
    limit: usize,
}

pub(crate) struct Qwen4Mtp {
    shared: Rc<MtpShared>,
    layers: Vec<Layer>,
    pub(crate) active: bool,
    committed_pos: usize,
    last_target_hc: Option<Vec<f32>>,
    pending_tokens: Vec<u32>,
    pending_hcs: Vec<Vec<f32>>,
}

/// Zero-centered global RMSNorm (`1.0 + weight`) matching `Qwen4ExpRMSNorm(group_size=None)`.
fn global_rms_norm_offset(x: &[f32], offset: &[f32], eps: f32) -> Result<Vec<f32>, String> {
    if x.is_empty() || x.len() != offset.len() {
        return Err(format!(
            "invalid Qwen4 MTP RMSNorm dimensions ({} vs {})",
            x.len(),
            offset.len()
        ));
    }
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    if !ms.is_finite() {
        return Err("non-finite Qwen4 MTP RMSNorm mean square".into());
    }
    let inv = (ms + eps).sqrt().recip();
    Ok(x.iter().zip(offset).map(|(v, w)| v * inv * (1.0 + w)).collect())
}

impl Qwen4Mtp {
    pub(crate) fn try_new(
        c: &Checkpoint,
        width: usize,
        eps: f32,
        limit: usize,
        embed_base: &'static str,
        embed_id: Option<usize>,
        lm_head_id: Option<usize>,
    ) -> Result<Option<Self>, String> {
        let Some(prefix) = c.qwen4_mtp_prefix() else {
            return Ok(None);
        };
        let cfg = c.text();
        let mtp_section = cfg.get("mtp").and_then(Value::as_object);
        let declared_layers = mtp_section
            .and_then(|m| m.get("num_hidden_layers"))
            .or_else(|| cfg.get("mtp_num_hidden_layers"))
            .and_then(Value::as_u64)
            .unwrap_or(1) as usize;
        if declared_layers == 0 || declared_layers > 16 {
            return Ok(None);
        }
        let mut mtp_cfg = cfg.clone();
        if let Some(obj) = mtp_cfg.as_object_mut() {
            obj.insert("num_hidden_layers".to_owned(), json!(declared_layers));
            let layer_types = mtp_section
                .and_then(|m| m.get("layer_types"))
                .and_then(Value::as_array)
                .filter(|arr| arr.len() == declared_layers)
                .cloned()
                .unwrap_or_else(|| vec![json!("full_attention"); declared_layers]);
            obj.insert("layer_types".to_owned(), Value::Array(layer_types));
            if let Some(theta) = mtp_section.and_then(|m| m.get("rope_theta")).cloned() {
                obj.insert("rope_theta".to_owned(), theta.clone());
                if let Some(rp) = obj.get_mut("rope_parameters").and_then(Value::as_object_mut) {
                    rp.insert("rope_theta".to_owned(), theta);
                }
            }
        }

        let mut layers = Vec::with_capacity(declared_layers);
        for i in 0..declared_layers {
            let base = format!("{prefix}.layers.{i}");
            if !c.has(&format!("{base}.self_attn.q_proj.weight"))
                && !c.has(&format!("{base}.linear_attn.in_proj_qkv.weight"))
            {
                return Ok(None);
            }
            let mut block = qwen::Layer::new_with_cfg(c, &mtp_cfg, base.clone(), i)?;
            if let Some(st) = block.resident_state() {
                st.set_max_pos(limit);
            }
            let route_names = [
                format!("{base}.attn_hyper_connection.block_inject_weight"),
                format!("{base}.attn_hyper_connection.input_mix_weight_down"),
                format!("{base}.attn_hyper_connection.input_mix_weight_up"),
                format!("{base}.mlp_hyper_connection.block_inject_weight"),
                format!("{base}.mlp_hyper_connection.input_mix_weight_down"),
                format!("{base}.mlp_hyper_connection.input_mix_weight_up"),
                format!("{base}.mlp.gate"),
                format!("{base}.mlp.shared_expert_gate"),
            ];
            let norm_names = [
                format!("{base}.attn_hyper_connection.hc_norm.weight"),
                format!("{base}.mlp_hyper_connection.hc_norm.weight"),
            ];
            let route_ids = route_names.each_ref().map(|n| c.entry_id(&format!("{n}.weight")));
            let norm_ids = norm_names.each_ref().map(|n| c.entry_id(n));
            let meta = Rc::new(LayerMeta {
                route_names,
                route_ids,
                norm_names,
                norm_ids,
                cached_binding: std::cell::RefCell::new(None),
            });
            layers.push(Layer { block, ple: None, meta });
        }

        let norm_e_name = format!("{prefix}.pre_fc_norm_embedding.weight");
        let norm_h_name = format!("{prefix}.pre_fc_norm_hidden.weight");
        let fc_e_name = format!("{prefix}.fc_embedding");
        let fc_h_name = format!("{prefix}.fc_hidden");
        let final_base = format!("{prefix}.hyper_connection_mixer");
        let final_ids = [
            c.entry_id(&format!("{final_base}.input_mix_weight_down.weight")),
            c.entry_id(&format!("{final_base}.input_mix_weight_up.weight")),
            c.entry_id(&format!("{final_base}.hc_norm.weight")),
        ];
        // Support optional dedicated MTP embeddings when `mtp_use_dedicated_embeddings` is true.
        let dedicated = cfg["mtp_use_dedicated_embeddings"].as_bool().unwrap_or(false);
        let (eff_embed_base, eff_embed_id) = if dedicated && c.has(&format!("{prefix}.embed_tokens.weight")) {
            let static_name: &'static str = match prefix {
                "language_model.mtp" => "language_model.mtp.embed_tokens",
                "model.mtp" => "model.mtp.embed_tokens",
                _ => "mtp.embed_tokens",
            };
            (static_name, c.entry_id(&format!("{static_name}.weight")))
        } else {
            (embed_base, embed_id)
        };
        let shared = Rc::new(MtpShared {
            prefix,
            embed_base: eff_embed_base,
            embed_id: eff_embed_id,
            norm_e_id: c.entry_id(&norm_e_name),
            norm_e_name,
            norm_h_id: c.entry_id(&norm_h_name),
            norm_h_name,
            fc_e_name,
            fc_h_name,
            final_base,
            final_ids,
            lm_head_id,
            cached_final: Rc::new(std::cell::Cell::new(None)),
            width,
            eps,
            limit,
        });
        Ok(Some(Self {
            shared,
            layers,
            active: false,
            committed_pos: 0,
            last_target_hc: None,
            pending_tokens: Vec::new(),
            pending_hcs: Vec::new(),
        }))
    }

    pub(crate) fn clone_fresh(&self, c: &Checkpoint) -> Result<Option<Self>, String> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let Some(mut block) = l.block.clone_fresh(c)? else {
                return Ok(None);
            };
            if let Some(st) = block.resident_state() {
                st.set_max_pos(self.shared.limit);
            }
            layers.push(Layer { block, ple: None, meta: l.meta.clone() });
        }
        Ok(Some(Self {
            shared: self.shared.clone(),
            layers,
            active: false,
            committed_pos: 0,
            last_target_hc: None,
            pending_tokens: Vec::new(),
            pending_hcs: Vec::new(),
        }))
    }

    pub(crate) fn set_context_limit(&mut self, limit: usize) {
        for l in &mut self.layers {
            if let Some(st) = l.block.resident_state() {
                st.set_max_pos(limit);
            }
        }
    }

    pub(crate) fn set_rope_delta(&mut self, delta: i32) {
        for l in &mut self.layers {
            if let Some(st) = l.block.resident_state() {
                st.set_rope_delta(delta);
            }
        }
    }

    pub(crate) fn enable(&mut self) {
        self.active = true;
    }

    pub(crate) fn observe(&mut self, tokens: &[u32], pre_mixer_hcs: &[Vec<f32>], keep: usize) {
        if !self.active || keep == 0 || tokens.len() < keep || pre_mixer_hcs.len() < keep {
            return;
        }
        if let Some(prev_hc) = self.last_target_hc.take() {
            self.pending_tokens.push(tokens[0]);
            self.pending_hcs.push(prev_hc);
        }
        for i in 1..keep {
            self.pending_tokens.push(tokens[i]);
            self.pending_hcs.push(pre_mixer_hcs[i - 1].clone());
        }
        self.last_target_hc = Some(pre_mixer_hcs[keep - 1].clone());
    }

    pub(crate) fn observe_slab_flat(&mut self, tokens: &[u32], flat_hcs: &[f32]) {
        if !self.active || tokens.is_empty() {
            return;
        }
        let ch = STREAMS * self.shared.width;
        if flat_hcs.len() != tokens.len() * ch {
            return;
        }
        if let Some(prev_hc) = self.last_target_hc.take() {
            self.pending_tokens.push(tokens[0]);
            self.pending_hcs.push(prev_hc);
        }
        for i in 1..tokens.len() {
            self.pending_tokens.push(tokens[i]);
            self.pending_hcs.push(flat_hcs[(i - 1) * ch..i * ch].to_vec());
        }
        self.last_target_hc = Some(flat_hcs[(tokens.len() - 1) * ch..].to_vec());
    }

    pub(crate) fn snapshot(&mut self, c: &Checkpoint) -> Option<Qwen4MtpSnap> {
        let gpu = c.gpu().ok()?;
        let mut delta_ptrs = Vec::new();
        let mut qk_slots = Vec::new();
        let mut cpu_snaps = Vec::new();
        for l in &mut self.layers {
            if let Some(st) = l.block.resident_state() {
                if !st.is_clean_for_prefill(self.committed_pos, 0) {
                    return None;
                }
                qk_slots.push(st.qk_slot());
                if st.shape_val().conv != 0 {
                    let p = st.memory_ptr();
                    if p.is_null() {
                        return None;
                    }
                    delta_ptrs.push(p);
                }
                cpu_snaps.push(None);
            } else {
                qk_slots.push(0);
                cpu_snaps.push(l.block.snapshot_cpu_state());
            }
        }
        let delta_bufs = if delta_ptrs.is_empty() {
            None
        } else {
            Some(gpu.clone_buffers(&delta_ptrs)?)
        };
        Some(Qwen4MtpSnap {
            active: self.active,
            committed_pos: self.committed_pos,
            last_target_hc: self.last_target_hc.clone(),
            pending_tokens: self.pending_tokens.clone(),
            pending_hcs: self.pending_hcs.clone(),
            delta_bufs,
            qk_slots,
            cpu_snaps,
        })
    }

    pub(crate) fn restore(&mut self, c: &Checkpoint, snap: &Qwen4MtpSnap) -> bool {
        if snap.qk_slots.len() != self.layers.len() {
            return false;
        }
        if let Some(db) = &snap.delta_bufs {
            let Ok(gpu) = c.gpu() else { return false };
            let mut delta_ptrs = Vec::new();
            for l in &mut self.layers {
                let Some(st) = l.block.resident_state() else { return false };
                if st.shape_val().conv != 0 {
                    delta_ptrs.push(st.memory_ptr());
                }
            }
            if !gpu.restore_buffers(db, &delta_ptrs) {
                return false;
            }
        }
        for ((l, &qk), cpu_snap) in self.layers.iter_mut().zip(&snap.qk_slots).zip(&snap.cpu_snaps) {
            if let Some(st) = l.block.resident_state() {
                st.restore_prompt_meta(snap.committed_pos, qk);
            } else if let Some(cs) = cpu_snap {
                if !l.block.restore_cpu_state(cs) {
                    return false;
                }
            }
        }
        self.active = snap.active;
        self.committed_pos = snap.committed_pos;
        self.last_target_hc = snap.last_target_hc.clone();
        self.pending_tokens = snap.pending_tokens.clone();
        self.pending_hcs = snap.pending_hcs.clone();
        true
    }

    pub(crate) fn clone_live(&mut self, c: &Checkpoint) -> Option<Self> {
        if self.committed_pos == 0 {
            let mut cloned = self.clone_fresh(c).ok()??;
            cloned.active = self.active;
            cloned.last_target_hc = self.last_target_hc.clone();
            cloned.pending_tokens = self.pending_tokens.clone();
            cloned.pending_hcs = self.pending_hcs.clone();
            return Some(cloned);
        }
        let gpu = c.gpu().ok()?;
        let mut src_ptrs = Vec::new();
        let mut mask = Vec::with_capacity(self.layers.len());
        for l in &mut self.layers {
            let st = l.block.resident_state()?;
            if !st.is_clean_for_prefill(self.committed_pos, 0) {
                return None;
            }
            let mem = st.memory_ptr();
            if mem.is_null() {
                return None;
            }
            src_ptrs.push(mem);
            let qraw = st.qsa_raw_k_ptr();
            let qblk = st.qsa_block_k_ptr();
            let has_raw = !qraw.is_null();
            let has_blk = !qblk.is_null();
            if has_raw { src_ptrs.push(qraw); }
            if has_blk { src_ptrs.push(qblk); }
            mask.push((has_raw, has_blk));
        }
        let mut cloned = self.clone_fresh(c).ok()??;
        let dst_ptrs = gpu.clone_buffers_raw(&src_ptrs)?;
        let mut di = 0usize;
        for ((dst_l, src_l), &(has_raw, has_blk)) in cloned.layers.iter_mut().zip(self.layers.iter_mut()).zip(&mask) {
            let mem = dst_ptrs[di]; di += 1;
            let qraw = if has_raw { let p = dst_ptrs[di]; di += 1; p } else { std::ptr::null_mut() };
            let qblk = if has_blk { let p = dst_ptrs[di]; di += 1; p } else { std::ptr::null_mut() };
            let src_st = src_l.block.resident_state()?;
            let dst_st = dst_l.block.resident_state()?;
            dst_st.adopt_cloned_state(gpu, src_st, mem, qraw, qblk);
        }
        cloned.active = self.active;
        cloned.committed_pos = self.committed_pos;
        cloned.last_target_hc = self.last_target_hc.clone();
        cloned.pending_tokens = self.pending_tokens.clone();
        cloned.pending_hcs = self.pending_hcs.clone();
        Some(cloned)
    }

    fn fuse_inputs(&self, c: &Checkpoint, tokens: &[u32], hcs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, String> {
        let s = &self.shared;
        let width = s.width;
        let ch = STREAMS * width;
        let norm_e_w = match s.norm_e_id {
            Some(id) => c.cached_values_by_id(id, &s.norm_e_name)?,
            None => c.cached_values(&s.norm_e_name)?,
        };
        let norm_h_w = match s.norm_h_id {
            Some(id) => c.cached_values_by_id(id, &s.norm_h_name)?,
            None => c.cached_values(&s.norm_h_name)?,
        };
        let n = tokens.len();
        let mut e_norms = Vec::with_capacity(n);
        let mut h_norms = Vec::with_capacity(n);
        let mut emb = Vec::with_capacity(width);
        for (&tok, hc) in tokens.iter().zip(hcs) {
            if hc.len() != ch {
                return Err(format!("{}: expected {ch}-wide HC hidden, got {}", s.prefix, hc.len()));
            }
            emb.clear();
            let len = match s.embed_id {
                Some(id) => c.row_into_by_id(id, s.embed_base, tok as usize, &mut emb)?,
                None => c.row_into(s.embed_base, tok as usize, &mut emb)?,
            };
            if len != width {
                return Err(format!("{}: invalid embedding width {len} != {width}", s.prefix));
            }
            e_norms.push(global_rms_norm_offset(&emb, &norm_e_w, s.eps)?);
            h_norms.push(global_rms_norm_offset(hc, &norm_h_w, s.eps)?);
        }
        // Batch all fc_embedding and per-stream fc_hidden projections in ONE submission.
        let mut jobs: Vec<(&str, Option<usize>, &[f32])> = Vec::with_capacity(n * (1 + STREAMS));
        for e in &e_norms {
            jobs.push((s.fc_e_name.as_str(), None, e.as_slice()));
        }
        for h in &h_norms {
            for stream in h.chunks_exact(width) {
                jobs.push((s.fc_h_name.as_str(), None, stream));
            }
        }
        let mut proj = c.project_many(&jobs)?;
        let h_proj = proj.split_off(n);
        let mut out = Vec::with_capacity(n);
        for (pe, ph_streams) in proj.into_iter().zip(h_proj.chunks_exact(STREAMS)) {
            let mut fused = Vec::with_capacity(ch);
            for ph in ph_streams {
                for (&a, &b) in pe.iter().zip(ph) {
                    fused.push(a + b);
                }
            }
            out.push(fused);
        }
        Ok(out)
    }

    /// Run `tokens` + `hcs` through the MTP layer stack starting at `start_pos`.
    /// Returns `(optional_greedy_token_for_last_row, last_row_post_layer_hc)`.
    fn step_batch(
        &mut self,
        c: &Checkpoint,
        head: &str,
        vocab: usize,
        tokens: &[u32],
        hcs: &[Vec<f32>],
        start_pos: usize,
        need_next_tok: bool,
    ) -> Result<(Option<u32>, Vec<f32>), String> {
        let n = tokens.len();
        debug_assert!(n > 0 && n == hcs.len());
        let mut streams = self.fuse_inputs(c, tokens, hcs)?;
        let s = self.shared.clone();
        let count = self.layers.len();

        // Fast GPU-resident routed path when MTP layers are routed & Metal-resident.
        let can_routed = c.supports_resident_projections()
            && self.layers.iter().all(|l| l.block.mlp.is_routed())
            && self.layers.iter_mut().all(|l| l.block.resident_state().is_some());
        if can_routed {
            let mut i = 0usize;
            while i < count {
                let end = count.min(i + State::MAX_DEPTH);
                let final_spec = if end == count && need_next_tok {
                    build_final_spec(
                        c,
                        &s.final_base,
                        s.final_ids,
                        s.lm_head_id,
                        Some(&s.cached_final),
                        Some((head, true)),
                        false,
                        true,
                    )?
                } else {
                    None
                };
                let xs: Vec<&[f32]> = streams.iter().map(Vec::as_slice).collect();
                let mut seq = [(&mut self.layers[i..end], tokens)];
                let (advanced, batch, _, final_out) = routed_span(
                    c,
                    &mut seq,
                    &xs,
                    start_pos,
                    s.eps,
                    i,
                    &[],
                    final_spec,
                    None,
                    None,
                )?;
                if advanced == 0 {
                    // Fall through to standard per-layer path from layer `i`.
                    return self.step_batch_generic(c, head, vocab, streams, start_pos, i, need_next_tok);
                }
                if let Some(err) = batch.iter().find_map(|r| r.failure) {
                    return Err(format!("Qwen4 MTP at positions {start_pos}..{}: {err}", start_pos + n));
                }
                if batch.iter().all(|r| r.complete) {
                    if let Some(mut out) = final_out {
                        let last_hc = out
                            .pre_mixer
                            .pop()
                            .ok_or("missing Qwen4 MTP pre-mixer residual")?;
                        let tok = if let Some(mut toks) = out.tokens {
                            toks.pop()
                        } else if let Some(h) = out.hidden.pop() {
                            Some(
                                c.greedy_head(head, vocab, &[&h])?
                                    .pop()
                                    .ok_or("missing Qwen4 MTP greedy token")?,
                            )
                        } else {
                            None
                        };
                        return Ok((tok, last_hc));
                    }
                    for (dst, row) in streams.iter_mut().zip(batch) {
                        *dst = row.residual;
                    }
                } else {
                    let mlp = &self.layers[i + advanced - 1].block.mlp;
                    let mut rows_mut = batch;
                    for (t_base, chunk) in rows_mut.chunks_mut(super::Qwen4::BATCH_TOKENS).enumerate() {
                        let inputs: Vec<_> = chunk.iter().collect();
                        let outputs = mlp.selected(c, &inputs)?;
                        for (j, (row, x)) in chunk.iter_mut().zip(outputs).enumerate() {
                            if row.selection.is_some() {
                                inject_scaled(&mut row.residual, &x, &row.inject)?;
                            } else {
                                inject(&mut row.residual, &x, &row.inject)?;
                            }
                            streams[t_base * super::Qwen4::BATCH_TOKENS + j] =
                                std::mem::take(&mut row.residual);
                        }
                    }
                }
                i += advanced;
            }
            return self.finish_mtp_head(c, head, vocab, streams, need_next_tok);
        }

        self.step_batch_generic(c, head, vocab, streams, start_pos, 0, need_next_tok)
    }

    fn step_batch_generic(
        &mut self,
        c: &Checkpoint,
        head: &str,
        vocab: usize,
        mut streams: Vec<Vec<f32>>,
        start_pos: usize,
        first_layer: usize,
        need_next_tok: bool,
    ) -> Result<(Option<u32>, Vec<f32>), String> {
        let eps = self.shared.eps;
        for layer in &mut self.layers[first_layer..] {
            let base = layer.block.base.clone();
            let attn_mix = format!("{base}.attn_hyper_connection");
            let mlp_mix = format!("{base}.mlp_hyper_connection");
            let xs_refs: Vec<&[f32]> = streams.iter().map(Vec::as_slice).collect();
            let attn_mixed = mixers(c, &attn_mix, &xs_refs, eps, true)?;
            let attn_in: Vec<&[f32]> = attn_mixed.iter().map(|(x, _)| x.as_slice()).collect();
            let attn_out = layer.block.attend_span(c, &attn_in, start_pos, 1.0)?;
            for ((res, (_, logits)), y) in streams.iter_mut().zip(&attn_mixed).zip(attn_out) {
                let logits = logits.as_deref().ok_or("missing MTP attn injection")?;
                inject(res, &y, logits)?;
            }
            let xs_refs: Vec<&[f32]> = streams.iter().map(Vec::as_slice).collect();
            let mlp_mixed = mixers(c, &mlp_mix, &xs_refs, eps, true)?;
            let mlp_in: Vec<&[f32]> = mlp_mixed.iter().map(|(x, _)| x.as_slice()).collect();
            let mlp_out = layer.block.mlp.forward_batch(c, &mlp_in)?;
            for ((res, (_, logits)), y) in streams.iter_mut().zip(&mlp_mixed).zip(mlp_out) {
                let logits = logits.as_deref().ok_or("missing MTP mlp injection")?;
                inject(res, &y, logits)?;
            }
        }
        self.finish_mtp_head(c, head, vocab, streams, need_next_tok)
    }

    fn finish_mtp_head(
        &self,
        c: &Checkpoint,
        head: &str,
        vocab: usize,
        mut streams: Vec<Vec<f32>>,
        need_next_tok: bool,
    ) -> Result<(Option<u32>, Vec<f32>), String> {
        let last_hc = streams.pop().ok_or("empty MTP batch")?;
        if !need_next_tok {
            return Ok((None, last_hc));
        }
        let (mixed, _) = mixer(c, &self.shared.final_base, &last_hc, self.shared.eps, false)?;
        let tok = c
            .greedy_head(head, vocab, &[&mixed])?
            .pop()
            .ok_or("missing Qwen4 MTP greedy token")?;
        Ok((Some(tok), last_hc))
    }

    pub(crate) fn flush_pending(
        &mut self,
        c: &Checkpoint,
        head: &str,
        vocab: usize,
        keep_tail: usize,
    ) -> Result<(), String> {
        if !self.active || self.pending_tokens.len() <= keep_tail {
            return Ok(());
        }
        let n_flush = self.pending_tokens.len() - keep_tail;
        let toks: Vec<u32> = self.pending_tokens.drain(..n_flush).collect();
        let hcs: Vec<Vec<f32>> = self.pending_hcs.drain(..n_flush).collect();
        for (tc, hc) in toks
            .chunks(super::Qwen4::BATCH_TOKENS)
            .zip(hcs.chunks(super::Qwen4::BATCH_TOKENS))
        {
            let pos = self.committed_pos;
            let _ = self.step_batch(c, head, vocab, tc, hc, pos, false)?;
            self.committed_pos += tc.len();
        }
        Ok(())
    }

    pub(crate) fn propose(
        &mut self,
        c: &Checkpoint,
        head: &str,
        vocab: usize,
        anchor_token: u32,
        max_drafts: usize,
    ) -> Result<Vec<u32>, String> {
        if !self.active || max_drafts == 0 {
            return Ok(Vec::new());
        }
        let Some(prev_hc) = self.last_target_hc.take() else {
            return Ok(Vec::new());
        };
        let cap = max_drafts.min(MAX_AUTOREGRESSIVE_DRAFTS);
        self.pending_tokens.push(anchor_token);
        self.pending_hcs.push(prev_hc);
        let max_tile = super::Qwen4::BATCH_TOKENS;
        if self.pending_tokens.len() > max_tile {
            self.flush_pending(c, head, vocab, max_tile)?;
        }
        let toks = std::mem::take(&mut self.pending_tokens);
        let hcs = std::mem::take(&mut self.pending_hcs);
        let base_pos = self.committed_pos;
        let (d1_opt, mut cur_hc) = self.step_batch(c, head, vocab, &toks, &hcs, base_pos, true)?;
        self.committed_pos += toks.len();
        let d1 = d1_opt.ok_or("missing Qwen4 MTP draft token")?;
        let mut drafts = Vec::with_capacity(cap);
        drafts.push(d1);
        if cap == 1 {
            return Ok(drafts);
        }

        // Save MTP layer state at `committed_pos` before running tentative recursive steps.
        let saved_pos = self.committed_pos;
        let mut has_resident_linear = false;
        let mut cpu_snaps: Vec<Option<qwen::CpuAttentionSnap>> = Vec::with_capacity(self.layers.len());
        for l in &mut self.layers {
            if let Some(st) = l.block.resident_state() {
                if st.shape_val().conv != 0 {
                    has_resident_linear = true;
                }
                cpu_snaps.push(None);
            } else {
                cpu_snaps.push(l.block.snapshot_cpu_state());
            }
        }
        if has_resident_linear {
            let gpu = c.gpu()?;
            if !State::save(
                gpu,
                self.layers.iter_mut().filter_map(|l| l.block.resident_state()),
                saved_pos,
            )? {
                return Ok(drafts);
            }
        }

        let mut cur_tok = d1;
        let mut tent_pos = saved_pos;
        for _step in 1..cap {
            if tent_pos >= self.shared.limit {
                break;
            }
            match self.step_batch(c, head, vocab, &[cur_tok], &[cur_hc], tent_pos, true) {
                Ok((Some(dn), next_hc)) => {
                    drafts.push(dn);
                    cur_tok = dn;
                    cur_hc = next_hc;
                    tent_pos += 1;
                }
                Ok((None, _)) | Err(_) => break,
            }
        }

        // Roll MTP KV/Delta cache back to `saved_pos` so tentative tokens never pollute committed state.
        for (l, cpu_snap) in self.layers.iter_mut().zip(cpu_snaps) {
            if let Some(st) = l.block.resident_state() {
                st.restore(saved_pos);
            } else if let Some(cs) = cpu_snap {
                l.block.restore_cpu_state(&cs);
            }
        }
        Ok(drafts)
    }
}
