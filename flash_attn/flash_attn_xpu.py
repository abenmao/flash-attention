# Copyright (c) 2025, Intel Corporation.
# XPU (Intel GPU) backend for flash attention using PyTorch's scaled_dot_product_attention.
# Reference: bench_attn_fwd_cases.py bench_sdpa function (non-sycl_tla path)

from typing import Optional

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def _get_attn_mask_and_causal(causal, seqlen_q, seqlen_k, window_size_left=-1, window_size_right=-1):
    """Handle causal masking, sliding window, and prefix-causal (seqlen_k > seqlen_q)."""
    has_window = (window_size_left >= 0) or (window_size_right >= 0)

    if not causal and not has_window:
        return None, False

    # Optimization for decode case (seqlen_q=1): when causal=True and seqlen_q=1,
    # the single query at position (seqlen_k-1) can see all keys [0, seqlen_k-1].
    # No masking is needed, so we can skip explicit mask creation.
    if causal and seqlen_q == 1 and not has_window:
        return None, False

    # Build explicit mask when needed: non-square causal, sliding window, or both
    # SDPA's built-in is_causal uses top-left aligned masking, but flash-attn
    # uses bottom-right aligned masking. They only coincide when seqlen_q == seqlen_k.
    if has_window or (causal and seqlen_k != seqlen_q):
        # Row i of query corresponds to key position (i + seqlen_k - seqlen_q) (bottom-right aligned)
        q_idx = torch.arange(seqlen_q)
        k_idx = torch.arange(seqlen_k)
        # Offset so that the last query token aligns with the last key token
        q_pos = q_idx + (seqlen_k - seqlen_q)  # (seqlen_q,)

        mask = torch.ones(seqlen_q, seqlen_k, dtype=torch.bool)

        if causal:
            # query at position q_pos[i] can only attend to keys at position <= q_pos[i]
            mask &= k_idx.unsqueeze(0) <= q_pos.unsqueeze(1)

        if window_size_left >= 0:
            # query at q_pos[i] can only attend to keys >= q_pos[i] - window_size_left
            mask &= k_idx.unsqueeze(0) >= (q_pos.unsqueeze(1) - window_size_left)

        if window_size_right >= 0:
            # query at q_pos[i] can only attend to keys <= q_pos[i] + window_size_right
            mask &= k_idx.unsqueeze(0) <= (q_pos.unsqueeze(1) + window_size_right)

        # Convert bool mask to float mask for SDPA (True=keep -> 0.0, False=mask -> -inf)
        attn_mask = torch.zeros(seqlen_q, seqlen_k, dtype=torch.float32)
        attn_mask.masked_fill_(~mask, float('-inf'))
        return attn_mask, False

    # Simple causal with sq == sk: use SDPA's built-in is_causal
    return None, True


def _apply_rotary_emb(x, cos, sin, interleaved=True):
    """
    Apply rotary embeddings to x.
    x: (..., headdim)
    cos: (seqlen, rotary_dim / 2)
    sin: (seqlen, rotary_dim / 2)
    """
    orig_dtype = x.dtype
    seqlen = x.shape[-2]
    rotary_dim = cos.shape[-1] * 2

    x_rot = x[..., :rotary_dim].float()
    x_pass = x[..., rotary_dim:]

    if interleaved:
        # GPT-J style: pairs (0,1), (2,3), ...
        x1 = x_rot[..., 0::2]
        x2 = x_rot[..., 1::2]
    else:
        # GPT-NeoX style: pairs (0, d/2), (1, d/2+1), ...
        half = rotary_dim // 2
        x1 = x_rot[..., :half]
        x2 = x_rot[..., half:]

    cos = cos[:seqlen].unsqueeze(0).float()  # (1, seqlen, rotary_dim/2)
    sin = sin[:seqlen].unsqueeze(0).float()

    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos

    if interleaved:
        out_rot = torch.stack([o1, o2], dim=-1).flatten(-2)
    else:
        out_rot = torch.cat([o1, o2], dim=-1)

    out_rot = out_rot.to(orig_dtype)
    return torch.cat([out_rot, x_pass], dim=-1) if x_pass.numel() > 0 else out_rot


def _compute_softmax_lse(q_sdpa, k_sdpa, attn_mask, is_causal, softmax_scale, nheads, nheads_k):
    """
    Compute softmax logsumexp: log(sum(exp(Q @ K^T * scale)))
    Required for Tensor Parallelism to merge partial attention outputs across GPUs.
    q_sdpa: (B, nheads, Sq, D)
    k_sdpa: (B, nheads_k, Sk, D)
    attn_mask: (Sq, Sk) float or None
    Returns: (B, nheads, Sq) float32
    """
    # Expand K for GQA
    if nheads != nheads_k:
        k_expanded = k_sdpa.repeat_interleave(nheads // nheads_k, dim=1)
    else:
        k_expanded = k_sdpa

    # Compute scores in float32 for numerical stability: (B, H, Sq, Sk)
    scores = torch.matmul(q_sdpa.float(), k_expanded.float().transpose(-2, -1)) * softmax_scale

    # Apply mask
    if is_causal:
        sq, sk = scores.shape[-2], scores.shape[-1]
        causal_mask = torch.triu(
            torch.ones(sq, sk, dtype=torch.bool, device=scores.device), diagonal=1
        )
        scores.masked_fill_(causal_mask, float('-inf'))
    elif attn_mask is not None:
        scores = scores + attn_mask.to(dtype=scores.dtype, device=scores.device)

    # logsumexp over key dimension
    return torch.logsumexp(scores, dim=-1)  # (B, H, Sq)


def _gather_paged_kv(k_cache, v_cache, block_table, cache_seqlens, nheads_k, headdim):
    """
    Gather KV from paged (block) cache into contiguous tensors per sample.
    k_cache/v_cache: (num_blocks, page_block_size, nheads_k, headdim)
    block_table: (batch_size, max_num_blocks_per_seq), int32
    cache_seqlens: (batch_size,), int32

    Returns list of (ki, vi) tuples, each (1, seqlen_k_i, nheads_k, headdim).
    """
    page_block_size = k_cache.shape[1]
    batch_size = block_table.shape[0]
    results = []

    for i in range(batch_size):
        seqlen = cache_seqlens[i].item()
        num_blocks_needed = (seqlen + page_block_size - 1) // page_block_size
        blocks = block_table[i, :num_blocks_needed]  # (num_blocks_needed,)

        # Gather all full blocks
        ki_blocks = k_cache[blocks]  # (num_blocks_needed, page_block_size, nheads_k, headdim)
        vi_blocks = v_cache[blocks]

        # Reshape to (1, num_blocks * page_block_size, nheads_k, headdim) and truncate
        ki = ki_blocks.reshape(1, -1, nheads_k, headdim)[:, :seqlen]
        vi = vi_blocks.reshape(1, -1, nheads_k, headdim)[:, :seqlen]
        results.append((ki, vi))

    return results


def _manual_sdpa_bwd(q, k, v, dout, attn_mask, is_causal, scale, enable_gqa=False):
    """Manual SDPA backward without nested autograd.

    Computes gradients of scaled_dot_product_attention analytically,
    avoiding torch.enable_grad() + .backward() which doesn't work on XPU
    inside torch.autograd.Function.backward().

    Args:
        q: (B, H, S_q, D)
        k: (B, H_k, S_k, D)
        v: (B, H_k, S_k, D)
        dout: (B, H, S_q, D)
        attn_mask: (S_q, S_k) float mask or None
        is_causal: bool
        scale: float
        enable_gqa: bool (nheads != nheads_k)
    Returns: (dq, dk, dv) with same shapes as (q, k, v)
    """
    H = q.shape[1]
    H_k = k.shape[1]
    S_q, S_k = q.shape[2], k.shape[2]

    # Handle GQA: expand k, v to match q's head count
    if enable_gqa and H != H_k:
        ratio = H // H_k
        k_exp = k.repeat_interleave(ratio, dim=1)
        v_exp = v.repeat_interleave(ratio, dim=1)
    else:
        k_exp = k
        v_exp = v

    # Recompute forward in float32 for numerical stability
    q_f = q.float()
    k_f = k_exp.float()
    v_f = v_exp.float()
    dout_f = dout.float()

    scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale
    if attn_mask is not None:
        scores = scores + attn_mask.float()
    if is_causal:
        causal_mask = torch.triu(
            torch.ones(S_q, S_k, dtype=torch.bool, device=q.device),
            diagonal=1 + S_k - S_q,
        )
        scores.masked_fill_(causal_mask, float('-inf'))
    probs = torch.softmax(scores, dim=-1)
    # Replace NaN with 0 for fully-masked rows (all -inf → softmax = 0/0 = nan)
    probs = probs.nan_to_num(0.0)

    # dV = P^T @ dO,  dP = dO @ V^T
    dv_exp = torch.matmul(probs.transpose(-2, -1), dout_f)
    dp = torch.matmul(dout_f, v_f.transpose(-2, -1))
    # Softmax backward: dS = P * (dP - sum(dP * P))
    ds = probs * (dp - (dp * probs).sum(dim=-1, keepdim=True))
    # dQ = dS @ K * scale,  dK = dS^T @ Q * scale
    dq = torch.matmul(ds, k_f) * scale
    dk_exp = torch.matmul(ds.transpose(-2, -1), q_f) * scale

    # Sum GQA expanded gradients back to H_k heads
    if enable_gqa and H != H_k:
        ratio = H // H_k
        dk = dk_exp.reshape(dk_exp.shape[0], H_k, ratio, S_k, -1).sum(dim=2)
        dv = dv_exp.reshape(dv_exp.shape[0], H_k, ratio, S_k, -1).sum(dim=2)
    else:
        dk = dk_exp
        dv = dv_exp

    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


# Block-sparse attention support
# Block sizes matching the CUDA blocksparse kernel convention
BLOCKSPARSE_Q_BLOCK = 16   # query block size (rows of blockmask)
BLOCKSPARSE_K_BLOCK = 256  # key block size (columns of blockmask)


def _blockmask_to_dense_mask(blockmask, seqlen_q, seqlen_k,
                              q_block_size=BLOCKSPARSE_Q_BLOCK,
                              k_block_size=BLOCKSPARSE_K_BLOCK, causal=False):
    """Convert block-level 0-1 mask to token-level float mask for SDPA.

    blockmask: (nrow_blocks, ncol_blocks) bool/int, 0=masked, nonzero=kept
    Returns: (seqlen_q, seqlen_k) float32 on CPU (0.0=keep, -inf=masked)
    """
    token_mask = blockmask.cpu().bool()
    token_mask = token_mask.repeat_interleave(q_block_size, dim=0)
    token_mask = token_mask.repeat_interleave(k_block_size, dim=1)
    token_mask = token_mask[:seqlen_q, :seqlen_k]

    attn_mask = torch.zeros(seqlen_q, seqlen_k, dtype=torch.float32)
    attn_mask.masked_fill_(~token_mask, float('-inf'))

    if causal:
        causal_mask = torch.triu(
            torch.ones(seqlen_q, seqlen_k, dtype=torch.bool), diagonal=1
        )
        attn_mask.masked_fill_(causal_mask, float('-inf'))

    return attn_mask


def blocksparse_fwd(qkv, cu_seqlens, blockmask, dropout_p, max_s,
                    softmax_scale, causal, return_softmax, gen_):
    """Block-sparse attention forward on XPU.

    qkv: (total, 3, nheads, headdim) packed QKV
    cu_seqlens: (batch+1,) int32
    blockmask: (nrow_blocks, ncol_blocks) 0-1 tensor (original format, NOT converted)
    Returns: (context, softmax_lse, S_dmask)
    """
    total, three, nheads, headdim = qkv.shape
    assert three == 3
    batch_size = cu_seqlens.shape[0] - 1
    if softmax_scale is None:
        softmax_scale = headdim ** (-0.5)

    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # each (total, nheads, headdim)
    cu = cu_seqlens.cpu()

    outputs = []
    lse_parts = []

    for i in range(batch_size):
        start, end = cu[i].item(), cu[i + 1].item()
        seqlen = end - start

        qi = q[start:end].unsqueeze(0).transpose(1, 2)  # (1, nheads, seqlen, headdim)
        ki = k[start:end].unsqueeze(0).transpose(1, 2)
        vi = v[start:end].unsqueeze(0).transpose(1, 2)

        attn_mask = _blockmask_to_dense_mask(blockmask, seqlen, seqlen, causal=causal)
        attn_mask = attn_mask.to(device=qkv.device)

        out_i = F.scaled_dot_product_attention(
            qi, ki, vi,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False,
            scale=softmax_scale,
        )

        needs_lse = q.requires_grad or k.requires_grad or v.requires_grad or return_softmax
        if needs_lse:
            lse_i = _compute_softmax_lse(
                qi, ki, attn_mask, False, softmax_scale, nheads, nheads
            )  # (1, nheads, seqlen)
        else:
            lse_i = torch.empty(
                (1, nheads, seqlen), dtype=torch.float32, device=qkv.device
            )

        outputs.append(out_i.transpose(1, 2).squeeze(0))  # (seqlen, nheads, headdim)
        lse_parts.append(lse_i.squeeze(0))  # (nheads, seqlen)

    context = torch.cat(outputs, dim=0)  # (total, nheads, headdim)
    softmax_lse = torch.cat(lse_parts, dim=1)  # (nheads, total)
    S_dmask = None

    return context, softmax_lse, S_dmask


def blocksparse_bwd(dout, qkv, out, S_dmask, softmax_lse, cu_seqlens,
                    blockmask, dropout_p, softmax_scale, max_s, causal, gen_):
    """Block-sparse attention backward on XPU via manual gradient computation."""
    total, three, nheads, headdim = qkv.shape
    batch_size = cu_seqlens.shape[0] - 1
    if softmax_scale is None:
        softmax_scale = headdim ** (-0.5)

    dqkv = torch.zeros_like(qkv)
    cu = cu_seqlens.cpu()

    for i in range(batch_size):
        start, end = cu[i].item(), cu[i + 1].item()
        seqlen = end - start

        q_sdpa = qkv[start:end, 0].unsqueeze(0).transpose(1, 2)  # (1, H, S, D)
        k_sdpa = qkv[start:end, 1].unsqueeze(0).transpose(1, 2)
        v_sdpa = qkv[start:end, 2].unsqueeze(0).transpose(1, 2)
        do_sdpa = dout[start:end].unsqueeze(0).transpose(1, 2)

        attn_mask = _blockmask_to_dense_mask(blockmask, seqlen, seqlen, causal=causal)
        attn_mask = attn_mask.to(device=qkv.device)

        dq, dk, dv = _manual_sdpa_bwd(
            q_sdpa, k_sdpa, v_sdpa, do_sdpa,
            attn_mask=attn_mask, is_causal=False,
            scale=softmax_scale,
        )

        dqkv[start:end, 0].copy_(dq.transpose(1, 2).squeeze(0))
        dqkv[start:end, 1].copy_(dk.transpose(1, 2).squeeze(0))
        dqkv[start:end, 2].copy_(dv.transpose(1, 2).squeeze(0))

    return dqkv


def fwd(q, k, v, out, alibi_slopes, dropout_p, softmax_scale, causal,
        window_size_left, window_size_right, softcap, return_softmax, gen_):
    """
    Forward pass for flash attention on XPU.
    q: (batch, seqlen_q, nheads, headdim)  — BSHD
    k: (batch, seqlen_k, nheads_k, headdim) — BSHD
    v: (batch, seqlen_k, nheads_k, headdim) — BSHD
    Returns: (out, softmax_lse, S_dmask, rng_state)
    """
    batch_size, seqlen_q, nheads, headdim = q.shape
    seqlen_k = k.shape[1]
    nheads_k = k.shape[2]

    # BSHD -> BHSD for SDPA
    q_sdpa = q.transpose(1, 2)       # [B, nheads, seqlen_q, D]
    k_sdpa = k.transpose(1, 2)       # [B, nheads_k, seqlen_k, D]
    v_sdpa = v.transpose(1, 2)       # [B, nheads_k, seqlen_k, D]

    enable_gqa = (nheads != nheads_k)
    attn_mask, is_causal = _get_attn_mask_and_causal(
        causal, seqlen_q, seqlen_k, window_size_left, window_size_right
    )
    if attn_mask is not None:
        attn_mask = attn_mask.to(device=q.device)

    with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
        out_sdpa = F.scaled_dot_product_attention(
            q_sdpa, k_sdpa, v_sdpa,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=softmax_scale,
            enable_gqa=enable_gqa,
        )

    # Back to flash_attn format BHSD -> BSHD (view, no copy)
    out_result = out_sdpa.transpose(1, 2)

    # _compute_softmax_lse materializes full [B,H,Sq,Sk] score matrix — only
    # compute when actually needed (backward requires it, or return_softmax).
    needs_lse = q.requires_grad or k.requires_grad or v.requires_grad or return_softmax
    if needs_lse:
        softmax_lse = _compute_softmax_lse(
            q_sdpa, k_sdpa, attn_mask, is_causal, softmax_scale, nheads, nheads_k
        )
    else:
        softmax_lse = torch.empty(
            (batch_size, nheads, seqlen_q), dtype=torch.float32, device=q.device
        )
    S_dmask = torch.empty(0, dtype=q.dtype, device=q.device)
    rng_state = torch.empty(2, dtype=torch.int64, device=q.device)

    return out_result, softmax_lse, S_dmask, rng_state


def bwd(dout, q, k, v, out, softmax_lse, dq, dk, dv, alibi_slopes,
        dropout_p, softmax_scale, causal, window_size_left, window_size_right,
        softcap, deterministic, gen_, rng_state):
    """
    Backward pass for flash attention on XPU.
    Uses manual gradient computation to avoid nested autograd issues on XPU.
    """
    batch_size, seqlen_q, nheads, headdim = q.shape
    seqlen_k = k.shape[1]
    nheads_k = k.shape[2]

    q_sdpa = q.transpose(1, 2)   # (B, H, S_q, D)
    k_sdpa = k.transpose(1, 2)   # (B, H_k, S_k, D)
    v_sdpa = v.transpose(1, 2)   # (B, H_k, S_k, D)
    do_sdpa = dout.transpose(1, 2)

    enable_gqa = (nheads != nheads_k)
    attn_mask, is_causal = _get_attn_mask_and_causal(
        causal, seqlen_q, seqlen_k, window_size_left, window_size_right
    )
    if attn_mask is not None:
        attn_mask = attn_mask.to(device=q.device)

    dq_sdpa, dk_sdpa, dv_sdpa = _manual_sdpa_bwd(
        q_sdpa, k_sdpa, v_sdpa, do_sdpa,
        attn_mask=attn_mask, is_causal=is_causal,
        scale=softmax_scale, enable_gqa=enable_gqa,
    )

    dq.copy_(dq_sdpa.transpose(1, 2))
    dk.copy_(dk_sdpa.transpose(1, 2))
    dv.copy_(dv_sdpa.transpose(1, 2))

    softmax_d = torch.empty(batch_size, nheads, seqlen_q, dtype=torch.float32, device=q.device)
    return dq, dk, dv, softmax_d


def varlen_fwd(q, k, v, out, cu_seqlens_q, cu_seqlens_k, seqused_k,
               leftpad_k, block_table, alibi_slopes, max_seqlen_q, max_seqlen_k,
               dropout_p, softmax_scale, zero_tensors, causal,
               window_size_left, window_size_right, softcap, return_softmax, gen_):
    """
    Variable-length forward pass on XPU.
    q: (total_q, nheads, headdim)
    k: (total_k, nheads_k, headdim) or (num_blocks, page_block_size, nheads_k, headdim) if block_table
    v: (total_k, nheads_k, headdim) or (num_blocks, page_block_size, nheads_k, headdim) if block_table
    cu_seqlens_q: (batch_size + 1,)
    cu_seqlens_k: (batch_size + 1,)
    block_table: (batch_size, max_num_blocks_per_seq) or None for paged KV
    """
    total_q, nheads, headdim = q.shape
    batch_size = cu_seqlens_q.shape[0] - 1

    is_paged = block_table is not None and block_table.numel() > 0
    if is_paged:
        nheads_k = k.shape[2]  # k: (num_blocks, page_block_size, nheads_k, headdim)
    else:
        nheads_k = k.shape[1]  # k: (total_k, nheads_k, headdim)

    enable_gqa = (nheads != nheads_k)

    cu_q = cu_seqlens_q.cpu()
    cu_k = cu_seqlens_k.cpu()

    # For paged KV, gather blocks per sample
    if is_paged:
        page_block_size = k.shape[1]

    outputs = []
    lse_parts = []
    for i in range(batch_size):
        q_start, q_end = cu_q[i].item(), cu_q[i + 1].item()
        qi = q[q_start:q_end].unsqueeze(0)  # (1, seqlen_q_i, nheads, headdim)

        seqlen_q_i = qi.shape[1]

        if is_paged:
            k_start, k_end = cu_k[i].item(), cu_k[i + 1].item()
            seqlen_k_i = k_end - k_start
            # Gather from paged cache
            num_blocks_needed = (seqlen_k_i + page_block_size - 1) // page_block_size
            blocks = block_table[i, :num_blocks_needed]
            ki = k[blocks].reshape(1, -1, nheads_k, headdim)[:, :seqlen_k_i]
            vi = v[blocks].reshape(1, -1, nheads_k, headdim)[:, :seqlen_k_i]
        else:
            k_start, k_end = cu_k[i].item(), cu_k[i + 1].item()
            ki = k[k_start:k_end].unsqueeze(0)
            vi = v[k_start:k_end].unsqueeze(0)
            seqlen_k_i = ki.shape[1]

        # Apply leftpad_k if provided
        if leftpad_k is not None and leftpad_k.numel() > 0:
            lp = leftpad_k[i].item()
            if lp > 0:
                ki = ki[:, lp:]
                vi = vi[:, lp:]
                seqlen_k_i -= lp

        q_sdpa = qi.transpose(1, 2)
        k_sdpa = ki.transpose(1, 2)
        v_sdpa = vi.transpose(1, 2)

        attn_mask, is_causal_i = _get_attn_mask_and_causal(
            causal, seqlen_q_i, seqlen_k_i, window_size_left, window_size_right
        )
        if attn_mask is not None:
            attn_mask = attn_mask.to(device=q.device)

        out_i = F.scaled_dot_product_attention(
            q_sdpa, k_sdpa, v_sdpa,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal_i,
            scale=softmax_scale,
            enable_gqa=enable_gqa,
        )
        needs_lse = q.requires_grad or k.requires_grad or v.requires_grad or return_softmax
        if needs_lse:
            lse_i = _compute_softmax_lse(
                q_sdpa, k_sdpa, attn_mask, is_causal_i, softmax_scale, nheads, nheads_k
            )  # (1, nheads, seqlen_q_i)
        else:
            lse_i = torch.empty(
                (1, nheads, seqlen_q_i), dtype=torch.float32, device=q.device
            )
        outputs.append(out_i.transpose(1, 2).squeeze(0))
        lse_parts.append(lse_i.squeeze(0))  # (nheads, seqlen_q_i)

    out_result = torch.cat(outputs, dim=0)
    # varlen softmax_lse shape: (nheads, total_q)
    softmax_lse = torch.cat(lse_parts, dim=1)  # (nheads, total_q)
    S_dmask = torch.empty(0, dtype=q.dtype, device=q.device)
    rng_state = torch.empty(2, dtype=torch.int64, device=q.device)

    return out_result, softmax_lse, S_dmask, rng_state


def varlen_bwd(dout, q, k, v, out, softmax_lse, dq, dk, dv,
               cu_seqlens_q, cu_seqlens_k, alibi_slopes,
               max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale,
               zero_tensors, causal, window_size_left, window_size_right,
               softcap, deterministic, gen_, rng_state):
    """Variable-length backward pass on XPU using manual gradient computation."""
    total_q, nheads, headdim = q.shape
    nheads_k = k.shape[1]
    batch_size = cu_seqlens_q.shape[0] - 1
    enable_gqa = (nheads != nheads_k)

    cu_q = cu_seqlens_q.cpu()
    cu_k = cu_seqlens_k.cpu()

    dq.zero_()
    dk.zero_()
    dv.zero_()

    for i in range(batch_size):
        q_start, q_end = cu_q[i].item(), cu_q[i + 1].item()
        k_start, k_end = cu_k[i].item(), cu_k[i + 1].item()

        qi = q[q_start:q_end].unsqueeze(0)       # (1, S_q, H, D)
        ki = k[k_start:k_end].unsqueeze(0)       # (1, S_k, H_k, D)
        vi = v[k_start:k_end].unsqueeze(0)       # (1, S_k, H_k, D)
        douti = dout[q_start:q_end].unsqueeze(0)  # (1, S_q, H, D)

        seqlen_q_i = qi.shape[1]
        seqlen_k_i = ki.shape[1]

        q_sdpa = qi.transpose(1, 2)   # (1, H, S_q, D)
        k_sdpa = ki.transpose(1, 2)   # (1, H_k, S_k, D)
        v_sdpa = vi.transpose(1, 2)
        do_sdpa = douti.transpose(1, 2)

        attn_mask, is_causal_i = _get_attn_mask_and_causal(
            causal, seqlen_q_i, seqlen_k_i, window_size_left, window_size_right
        )
        if attn_mask is not None:
            attn_mask = attn_mask.to(device=q.device)

        dqi, dki, dvi = _manual_sdpa_bwd(
            q_sdpa, k_sdpa, v_sdpa, do_sdpa,
            attn_mask=attn_mask, is_causal=is_causal_i,
            scale=softmax_scale, enable_gqa=enable_gqa,
        )

        dq[q_start:q_end].copy_(dqi.transpose(1, 2).squeeze(0))
        dk[k_start:k_end].add_(dki.transpose(1, 2).squeeze(0))
        dv[k_start:k_end].add_(dvi.transpose(1, 2).squeeze(0))

    softmax_d = torch.empty(nheads, total_q, dtype=torch.float32, device=q.device)
    return dq, dk, dv, softmax_d


def fwd_kvcache(q, k_cache, v_cache, k, v, cache_seqlens,
                rotary_cos, rotary_sin, cache_batch_idx, cache_leftpad,
                block_table, alibi_slopes, out,
                softmax_scale, causal, window_size_left, window_size_right,
                softcap, rotary_interleaved, num_splits):
    """
    Forward pass with KV cache on XPU.
    q: (batch_size, seqlen_q, nheads, headdim)
    k_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim)  [non-paged, bshd]
             or (batch_size_cache, nheads_k, seqlen_cache, headdim) [non-paged, bhsd]
             or (num_blocks, page_block_size, nheads_k, headdim)  [paged]
    v_cache: same as k_cache
    k [optional]: (batch_size, seqlen_new, nheads_k, headdim)
    v [optional]: (batch_size, seqlen_new, nheads_k, headdim)
    block_table [optional]: (batch_size, max_num_blocks_per_seq) for paged KV

    Layout auto-detection: k_cache dim1 vs dim2 — the smaller one that divides
    nheads is nheads_k (BHSD), otherwise default to BSHD.
    """
    batch_size, seqlen_q, nheads, headdim = q.shape
    dim1, dim2 = k_cache.shape[1], k_cache.shape[2]
    # Auto-detect: if dim1 divides nheads and is strictly smaller than dim2, it's H_kv → BHSD
    bhsd = (dim1 < dim2 and nheads % dim1 == 0) if not (block_table is not None and block_table.numel() > 0) else False
    nheads_k = dim1 if bhsd else dim2

    is_paged = block_table is not None and block_table.numel() > 0

    # Apply rotary embeddings to new k and q if provided
    if rotary_cos is not None and rotary_sin is not None and k is not None:
        seqlen_new = k.shape[1]
        for i in range(batch_size):
            start_pos = cache_seqlens[i].item() if cache_seqlens is not None else 0
            cos_slice = rotary_cos[start_pos:start_pos + seqlen_new]
            sin_slice = rotary_sin[start_pos:start_pos + seqlen_new]
            # k[i]: (seqlen_new, nheads_k, headdim) → transpose to (nheads_k, seqlen_new, headdim)
            # so _apply_rotary_emb sees shape[-2]=seqlen_new
            k_i = k[i].transpose(0, 1).unsqueeze(0)
            k_i = _apply_rotary_emb(k_i, cos_slice, sin_slice, rotary_interleaved)
            k[i] = k_i.squeeze(0).transpose(0, 1)
        # Rotate q
        is_causal_or_local = causal or window_size_left >= 0 or window_size_right >= 0
        for i in range(batch_size):
            start_pos = cache_seqlens[i].item() if cache_seqlens is not None else 0
            if is_causal_or_local:
                cos_slice = rotary_cos[start_pos:start_pos + seqlen_q]
                sin_slice = rotary_sin[start_pos:start_pos + seqlen_q]
            else:
                cos_slice = rotary_cos[start_pos:start_pos + 1].expand(seqlen_q, -1)
                sin_slice = rotary_sin[start_pos:start_pos + 1].expand(seqlen_q, -1)
            q_i = q[i].transpose(0, 1).unsqueeze(0)
            q_i = _apply_rotary_emb(q_i, cos_slice, sin_slice, rotary_interleaved)
            q[i] = q_i.squeeze(0).transpose(0, 1)

    # Update KV cache if new k, v provided (non-paged only; paged update below)
    if k is not None and v is not None:
        seqlen_new = k.shape[1]
        if is_paged:
            # Write new KV into paged blocks
            page_block_size = k_cache.shape[1]
            for i in range(batch_size):
                start = cache_seqlens[i].item() if cache_seqlens is not None else 0
                for j in range(seqlen_new):
                    pos = start + j
                    block_idx = block_table[i, pos // page_block_size]
                    offset = pos % page_block_size
                    k_cache[block_idx, offset].copy_(k[i, j])
                    v_cache[block_idx, offset].copy_(v[i, j])
        elif cache_seqlens is not None:
            for i in range(batch_size):
                cache_idx = cache_batch_idx[i].item() if cache_batch_idx is not None else i
                start = cache_seqlens[i].item()
                k_cache[cache_idx, start:start + seqlen_new].copy_(k[i])
                v_cache[cache_idx, start:start + seqlen_new].copy_(v[i])
        else:
            k_cache[:batch_size, :seqlen_new].copy_(k)
            v_cache[:batch_size, :seqlen_new].copy_(v)

    # Compute attention
    enable_gqa = (nheads != nheads_k)
    results_out = []
    results_lse = []

    # Fast path: non-paged, no leftpad, uniform seqlens
    # → single batched SDPA call instead of per-sample Python loop
    # Check conditions on device to avoid CPU sync overhead
    is_identity_idx = False
    if cache_batch_idx is not None:
        # Check if cache_batch_idx is identity [0,1,...,N-1] without CPU transfer
        expected_idx = torch.arange(batch_size, dtype=cache_batch_idx.dtype, device=cache_batch_idx.device)
        is_identity_idx = torch.equal(cache_batch_idx, expected_idx)

    can_batch = (
        not is_paged
        and cache_leftpad is None
        and (cache_batch_idx is None or is_identity_idx)
    )

    seqlen_k_uniform = None
    if can_batch and cache_seqlens is not None:
        # Only use fast path if all cache_seqlens are truly equal
        if cache_seqlens.numel() > 1 and not torch.all(cache_seqlens == cache_seqlens[0]).item():
            can_batch = False
        else:
            seqlen_k_base = cache_seqlens[0].item()
            if k is not None:
                seqlen_k_base += k.shape[1]
            seqlen_k_uniform = seqlen_k_base
    elif can_batch:
        seqlen_k_uniform = k_cache.shape[2] if bhsd else k_cache.shape[1]

    if can_batch and seqlen_k_uniform is not None:
        if bhsd:
            # BHSD: k_cache is [B, H, S, D] — slice S dim (dim 2), already SDPA layout
            ki = k_cache[:batch_size, :, :seqlen_k_uniform]
            vi = v_cache[:batch_size, :, :seqlen_k_uniform]
        else:
            # BSHD: k_cache is [B, S, H, D] — slice S dim (dim 1), then transpose
            ki_bshd = k_cache[:batch_size, :seqlen_k_uniform]
            vi_bshd = v_cache[:batch_size, :seqlen_k_uniform]
            ki = ki_bshd.transpose(1, 2)    # [B, nheads_k, seqlen_k, headdim]
            vi = vi_bshd.transpose(1, 2)    # [B, nheads_k, seqlen_k, headdim]

        # ki/vi are now [B, nheads_k, seqlen_k, headdim] in both paths

        attn_mask, is_causal_b = _get_attn_mask_and_causal(
            causal, seqlen_q, seqlen_k_uniform, window_size_left, window_size_right
        )

        # General SDPA path
        q_sdpa = q.transpose(1, 2)     # [B, nheads, seqlen_q, headdim]
        if attn_mask is not None:
            attn_mask = attn_mask.to(device=q.device)

        with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
            out_sdpa = F.scaled_dot_product_attention(
                q_sdpa, ki, vi,
                attn_mask=attn_mask,
                is_causal=is_causal_b,
                scale=softmax_scale,
                enable_gqa=enable_gqa,
            )

        out_result = out_sdpa.transpose(1, 2)  # [B, seqlen_q, nheads, headdim]
        softmax_lse = torch.empty(
            (batch_size, nheads, seqlen_q), dtype=torch.float32, device=q.device
        )
        return out_result, softmax_lse

    # Fallback: per-sample loop (paged KV, variable seqlens, leftpad, etc.)
    for i in range(batch_size):
        if cache_seqlens is not None:
            seqlen_k = cache_seqlens[i].item()
            if k is not None:
                seqlen_k += k.shape[1]
        else:
            seqlen_k = k_cache.shape[2] if bhsd else k_cache.shape[1]

        if is_paged:
            # Gather from paged cache
            page_block_size = k_cache.shape[1]
            num_blocks_needed = (seqlen_k + page_block_size - 1) // page_block_size
            blocks = block_table[i, :num_blocks_needed]
            ki = k_cache[blocks].reshape(1, -1, nheads_k, headdim)[:, :seqlen_k]
            vi = v_cache[blocks].reshape(1, -1, nheads_k, headdim)[:, :seqlen_k]
            left = 0
        elif bhsd:
            cache_idx = cache_batch_idx[i].item() if cache_batch_idx is not None else i
            left = cache_leftpad[i].item() if cache_leftpad is not None else 0
            ki = k_cache[cache_idx, :, left:seqlen_k].unsqueeze(0)
            vi = v_cache[cache_idx, :, left:seqlen_k].unsqueeze(0)
        else:
            cache_idx = cache_batch_idx[i].item() if cache_batch_idx is not None else i
            left = cache_leftpad[i].item() if cache_leftpad is not None else 0
            ki = k_cache[cache_idx, left:seqlen_k].unsqueeze(0)
            vi = v_cache[cache_idx, left:seqlen_k].unsqueeze(0)

        qi = q[i:i + 1]
        actual_seqlen_k = seqlen_k - left

        q_sdpa = qi.transpose(1, 2)
        if bhsd:
            k_sdpa = ki                    # already [1, nheads_k, seqlen_k, headdim]
            v_sdpa = vi
        else:
            k_sdpa = ki.transpose(1, 2)
            v_sdpa = vi.transpose(1, 2)

        attn_mask, is_causal_i = _get_attn_mask_and_causal(
            causal, seqlen_q, actual_seqlen_k, window_size_left, window_size_right
        )
        if attn_mask is not None:
            attn_mask = attn_mask.to(device=q.device)

        with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
            out_i = F.scaled_dot_product_attention(
                q_sdpa, k_sdpa, v_sdpa,
                attn_mask=attn_mask,
                is_causal=is_causal_i,
                scale=softmax_scale,
                enable_gqa=enable_gqa,
            )
        lse_i = torch.empty(
            (1, nheads, seqlen_q), dtype=torch.float32, device=q.device
        )
        results_out.append(out_i.transpose(1, 2))
        results_lse.append(lse_i)

    out_result = torch.cat(results_out, dim=0)
    softmax_lse = torch.cat(results_lse, dim=0)  # (batch_size, nheads, seqlen_q)

    return out_result, softmax_lse
