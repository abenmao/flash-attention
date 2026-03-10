# XPU (Intel GPU) inference correctness tests for flash attention.
# Adapted from test_flash_attn.py — all CUDA refs replaced with XPU,
# backward sections removed, unsupported features (alibi, softcap, dropout S_dmask) skipped.

import math
import pytest
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from flash_attn import (
    flash_attn_func,
    flash_attn_kvpacked_func,
    flash_attn_qkvpacked_func,
    flash_attn_varlen_func,
    flash_attn_varlen_kvpacked_func,
    flash_attn_varlen_qkvpacked_func,
    flash_attn_with_kvcache,
)
from flash_attn.bert_padding import pad_input, unpad_input

DEVICE = "xpu"


# ────────────────────────────── helpers ──────────────────────────────

def generate_random_padding_mask(max_seqlen, batch_size, device, mode="random"):
    assert mode in ["full", "random", "third"]
    if mode == "full":
        lengths = torch.full((batch_size, 1), max_seqlen, device=device, dtype=torch.int32)
    elif mode == "random":
        lengths = torch.randint(
            max(1, max_seqlen - 20), max_seqlen + 1, (batch_size, 1), device=device
        )
    elif mode == "third":
        lengths = torch.randint(max_seqlen // 3, max_seqlen + 1, (batch_size, 1), device=device)
    padding_mask = (
        repeat(torch.arange(max_seqlen, device=device), "s -> b s", b=batch_size) < lengths
    )
    return padding_mask


def generate_qkv(
    q, k, v, query_padding_mask=None, key_padding_mask=None, kvpacked=False, qkvpacked=False
):
    assert not (kvpacked and qkvpacked)
    batch_size, seqlen_q, nheads, d = q.shape
    _, seqlen_k, nheads_k, _ = k.shape
    assert k.shape == (batch_size, seqlen_k, nheads_k, d)
    assert v.shape == (batch_size, seqlen_k, nheads_k, d)

    if query_padding_mask is not None:
        q_unpad, indices_q, cu_seqlens_q, max_seqlen_q, _ = unpad_input(q, query_padding_mask)
        output_pad_fn = lambda output_unpad: pad_input(
            output_unpad, indices_q, batch_size, seqlen_q
        )
    else:
        q_unpad = rearrange(q, "b s h d -> (b s) h d")
        cu_seqlens_q = torch.arange(
            0, (batch_size + 1) * seqlen_q, step=seqlen_q, dtype=torch.int32, device=q_unpad.device
        )
        max_seqlen_q = seqlen_q
        output_pad_fn = lambda output_unpad: rearrange(
            output_unpad, "(b s) h d -> b s h d", b=batch_size
        )

    if key_padding_mask is not None:
        k_unpad, indices_k, cu_seqlens_k, max_seqlen_k, _ = unpad_input(k, key_padding_mask)
        v_unpad, _, _, _, _ = unpad_input(v, key_padding_mask)
    else:
        k_unpad = rearrange(k, "b s h d -> (b s) h d")
        v_unpad = rearrange(v, "b s h d -> (b s) h d")
        cu_seqlens_k = torch.arange(
            0, (batch_size + 1) * seqlen_k, step=seqlen_k, dtype=torch.int32, device=k_unpad.device
        )
        max_seqlen_k = seqlen_k

    if qkvpacked:
        assert (query_padding_mask == key_padding_mask).all()
        assert nheads == nheads_k
        qkv_unpad = torch.stack([q_unpad, k_unpad, v_unpad], dim=1)
        qkv = torch.stack([q, k, v], dim=2)
        if query_padding_mask is not None:
            dqkv_pad_fn = lambda dqkv_unpad: pad_input(dqkv_unpad, indices_q, batch_size, seqlen_q)
        else:
            dqkv_pad_fn = lambda dqkv_unpad: rearrange(
                dqkv_unpad, "(b s) t h d -> b s t h d", b=batch_size
            )
        return (
            qkv_unpad.detach(),
            cu_seqlens_q,
            max_seqlen_q,
            qkv.detach(),
            output_pad_fn,
            dqkv_pad_fn,
        )
    elif kvpacked:
        kv_unpad = torch.stack([k_unpad, v_unpad], dim=1)
        kv = torch.stack([k, v], dim=2)
        dq_pad_fn = output_pad_fn
        if key_padding_mask is not None:
            dkv_pad_fn = lambda dkv_unpad: pad_input(dkv_unpad, indices_k, batch_size, seqlen_k)
        else:
            dkv_pad_fn = lambda dkv_unpad: rearrange(
                dkv_unpad, "(b s) t h d -> b s t h d", b=batch_size
            )
        return (
            q_unpad.detach(),
            kv_unpad.detach(),
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            q.detach(),
            kv.detach(),
            output_pad_fn,
            dq_pad_fn,
            dkv_pad_fn,
        )
    else:
        dq_pad_fn = output_pad_fn
        if key_padding_mask is not None:
            dk_pad_fn = lambda dk_unpad: pad_input(dk_unpad, indices_k, batch_size, seqlen_k)
        else:
            dk_pad_fn = lambda dk_unpad: rearrange(dk_unpad, "(b s) h d -> b s h d", b=batch_size)
        return (
            q_unpad.detach(),
            k_unpad.detach(),
            v_unpad.detach(),
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            q.detach(),
            k.detach(),
            v.detach(),
            output_pad_fn,
            dq_pad_fn,
            dk_pad_fn,
        )


def construct_local_mask(
    seqlen_q,
    seqlen_k,
    window_size=(-1, -1),
    query_padding_mask=None,
    key_padding_mask=None,
    device=None,
    key_leftpad=None,
):
    row_idx = rearrange(torch.arange(seqlen_q, device=device, dtype=torch.long), "s -> s 1")
    col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
    if key_leftpad is not None:
        key_leftpad = rearrange(key_leftpad, "b -> b 1 1 1")
        col_idx = repeat(col_idx, "s -> b 1 1 s", b=key_leftpad.shape[0])
        col_idx = torch.where(col_idx >= key_leftpad, col_idx - key_leftpad, 2**32)
    sk = (
        seqlen_k
        if key_padding_mask is None
        else rearrange(key_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    sq = (
        seqlen_q
        if query_padding_mask is None
        else rearrange(query_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    if window_size[0] < 0:
        return col_idx > row_idx + sk - sq + window_size[1]
    else:
        sk = torch.full_like(col_idx, seqlen_k) if key_padding_mask is None else sk
        return torch.logical_or(
            col_idx > torch.minimum(row_idx + sk - sq + window_size[1], sk),
            col_idx < row_idx + sk - sq - window_size[0],
        )


def attention_ref(
    q, k, v,
    query_padding_mask=None, key_padding_mask=None,
    attn_bias=None, dropout_p=0.0, dropout_mask=None,
    causal=False, window_size=(-1, -1), softcap=0.0,
    upcast=True, reorder_ops=False, key_leftpad=None,
):
    if causal:
        window_size = (window_size[0], 0)
    dtype_og = q.dtype
    if upcast:
        q, k, v = q.float(), k.float(), v.float()
    seqlen_q, seqlen_k = q.shape[1], k.shape[1]
    k = repeat(k, "b s h d -> b s (h g) d", g=q.shape[2] // k.shape[2])
    v = repeat(v, "b s h d -> b s (h g) d", g=q.shape[2] // v.shape[2])
    d = q.shape[-1]
    if not reorder_ops:
        scores = torch.einsum("bthd,bshd->bhts", q / math.sqrt(d), k)
    else:
        scores = torch.einsum("bthd,bshd->bhts", q, k / math.sqrt(d))
    if softcap > 0:
        scores = scores / softcap
        scores = scores.tanh()
        scores = scores * softcap
    if key_padding_mask is not None:
        scores.masked_fill_(rearrange(~key_padding_mask, "b s -> b 1 1 s"), float("-inf"))
    if window_size[0] >= 0 or window_size[1] >= 0:
        local_mask = construct_local_mask(
            seqlen_q, seqlen_k, window_size,
            query_padding_mask, key_padding_mask, q.device, key_leftpad=key_leftpad,
        )
        scores.masked_fill_(local_mask, float("-inf"))
    if attn_bias is not None:
        scores = scores + attn_bias
    attention = torch.softmax(scores, dim=-1).to(v.dtype)
    if window_size[0] >= 0 or window_size[1] >= 0:
        attention = attention.masked_fill(torch.all(local_mask, dim=-1, keepdim=True), 0.0)
    if query_padding_mask is not None:
        attention = attention.masked_fill(rearrange(~query_padding_mask, "b s -> b 1 s 1"), 0.0)
    dropout_scaling = 1.0 / (1 - dropout_p)
    if dropout_mask is not None:
        attention_drop = attention.masked_fill(~dropout_mask, 0.0)
    else:
        attention_drop = attention
    output = torch.einsum("bhts,bshd->bthd", attention_drop, v * dropout_scaling)
    if query_padding_mask is not None:
        output.masked_fill_(rearrange(~query_padding_mask, "b s -> b s 1 1"), 0.0)
    return output.to(dtype=dtype_og), attention.to(dtype=dtype_og)


def attention_kvpacked_ref(q, kv, query_padding_mask=None, key_padding_mask=None,
                           attn_bias=None, dropout_p=0.0, dropout_mask=None,
                           causal=False, window_size=(-1, -1), softcap=0.0,
                           upcast=True, reorder_ops=False, key_leftpad=None):
    return attention_ref(
        q, kv[:, :, 0], kv[:, :, 1],
        query_padding_mask, key_padding_mask, attn_bias,
        dropout_p, dropout_mask, upcast=upcast, causal=causal,
        window_size=window_size, softcap=softcap, reorder_ops=reorder_ops,
        key_leftpad=key_leftpad,
    )


def attention_qkvpacked_ref(qkv, key_padding_mask=None, attn_bias=None,
                             dropout_p=0.0, dropout_mask=None, causal=False,
                             window_size=(-1, -1), softcap=0.0, upcast=True,
                             reorder_ops=False):
    return attention_ref(
        qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2],
        key_padding_mask, key_padding_mask, attn_bias,
        dropout_p, dropout_mask, upcast=upcast, causal=causal,
        window_size=window_size, softcap=softcap, reorder_ops=reorder_ops,
    )


def _generate_block_kvcache(seqlen_k, paged_kv_block_size, batch_size, nheads_k, d, device, dtype):
    num_blocks = math.ceil(seqlen_k / paged_kv_block_size) * batch_size * 3
    k_cache_paged = torch.randn(
        num_blocks, paged_kv_block_size, nheads_k, d, device=device, dtype=dtype
    )
    v_cache_paged = torch.randn(
        num_blocks, paged_kv_block_size, nheads_k, d, device=device, dtype=dtype
    )
    block_table = rearrange(
        torch.randperm(num_blocks, dtype=torch.int32, device=device),
        "(b nblocks) -> b nblocks", b=batch_size,
    )
    k_cache = rearrange(
        k_cache_paged[block_table.to(dtype=torch.long).flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...", b=batch_size,
    )[:, :seqlen_k]
    v_cache = rearrange(
        v_cache_paged[block_table.to(dtype=torch.long).flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...", b=batch_size,
    )[:, :seqlen_k]
    return k_cache, v_cache, block_table, k_cache_paged, v_cache_paged, num_blocks


# CPU-based rotary embedding for XPU kvcache tests
# (flash_attn.layers.rotary uses Triton/CUDA which won't work on XPU)
def apply_rotary_emb_cpu(x, cos, sin, seqlen_offsets=0, interleaved=False):
    """Apply rotary embedding on CPU then move back to device.
    x: (batch, seqlen, nheads, headdim)
    cos, sin: (max_seqlen, rotary_dim // 2) on device
    seqlen_offsets: int or (batch,) tensor
    """
    device = x.device
    dtype = x.dtype
    batch, seqlen, nheads, headdim = x.shape
    rotary_dim = cos.shape[-1] * 2

    cos_cpu = cos.float().cpu()
    sin_cpu = sin.float().cpu()
    x_cpu = x.float().cpu()

    if isinstance(seqlen_offsets, torch.Tensor):
        offsets = seqlen_offsets.cpu().tolist()
    else:
        offsets = [int(seqlen_offsets)] * batch

    out = x_cpu.clone()
    for b_idx in range(batch):
        off = offsets[b_idx]
        cos_slice = cos_cpu[off:off + seqlen]  # (seqlen, rotary_dim // 2)
        sin_slice = sin_cpu[off:off + seqlen]

        x_rot = out[b_idx, :, :, :rotary_dim]  # (seqlen, nheads, rotary_dim)

        if interleaved:
            x1 = x_rot[:, :, 0::2]
            x2 = x_rot[:, :, 1::2]
        else:
            half = rotary_dim // 2
            x1 = x_rot[:, :, :half]
            x2 = x_rot[:, :, half:]

        # cos_slice: (seqlen, rotary_dim//2) -> (seqlen, 1, rotary_dim//2)
        c = cos_slice.unsqueeze(1)
        s = sin_slice.unsqueeze(1)

        o1 = x1 * c - x2 * s
        o2 = x1 * s + x2 * c

        if interleaved:
            x_rot_new = torch.stack([o1, o2], dim=-1).flatten(-2)
        else:
            x_rot_new = torch.cat([o1, o2], dim=-1)

        out[b_idx, :, :, :rotary_dim] = x_rot_new

    return out.to(dtype=dtype).to(device=device)


# ──────────────────── 1. QKV-packed forward ────────────────────

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", [32, 64, 96, 128, 256])
@pytest.mark.parametrize("seqlen", [97, 128, 384, 1024, 2048])
def test_flash_attn_qkvpacked_fwd(seqlen, d, causal, local, dtype):
    device = DEVICE
    torch.random.manual_seed(0)
    batch_size = 4
    nheads = 9
    window_size = (-1, -1) if not local else torch.randint(0, seqlen, (2,))
    qkv = torch.randn(batch_size, seqlen, 3, nheads, d, device=device, dtype=dtype)

    out, lse, S_dmask = flash_attn_qkvpacked_func(
        qkv, 0.0, causal=causal, window_size=window_size, return_attn_probs=True,
    )

    out_ref, _ = attention_qkvpacked_ref(
        qkv, None, None, 0.0, None, causal=causal, window_size=window_size,
    )
    out_pt, _ = attention_qkvpacked_ref(
        qkv, None, None, 0.0, None, causal=causal, window_size=window_size,
        upcast=False, reorder_ops=True,
    )

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
    assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item() + 1e-5


# ──────────────────── 2. Standard forward (flash_attn_func) ────────────────────

@pytest.mark.parametrize("kvpacked", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mha_type", ["mha", "mqa", "gqa"])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", [32, 64, 96, 128, 256])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (113, 203),
        (128, 217),
        (256, 512),
        (512, 256),
        (1024, 1024),
        (2048, 2048),
    ],
)
def test_flash_attn_output_fwd(
    seqlen_q, seqlen_k, d, causal, local, mha_type, dtype, kvpacked,
):
    device = DEVICE
    torch.random.manual_seed(0)
    batch_size = 4
    nheads = 6
    nheads_k = nheads if mha_type == "mha" else (1 if mha_type == "mqa" else 2)
    assert nheads % nheads_k == 0
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    if kvpacked:
        kv = torch.randn(batch_size, seqlen_k, 2, nheads_k, d, device=device, dtype=dtype)
    else:
        k = torch.randn(batch_size, seqlen_k, nheads_k, d, device=device, dtype=dtype)
        v = torch.randn(batch_size, seqlen_k, nheads_k, d, device=device, dtype=dtype)

    if kvpacked:
        out, lse, S_dmask = flash_attn_kvpacked_func(
            q, kv, 0.0, causal=causal, window_size=window_size, return_attn_probs=True,
        )
    else:
        out, lse, S_dmask = flash_attn_func(
            q, k, v, 0.0, causal=causal, window_size=window_size, return_attn_probs=True,
        )

    if kvpacked:
        out_ref, _ = attention_kvpacked_ref(
            q, kv, None, None, None, 0.0, None, causal=causal, window_size=window_size,
        )
        out_pt, _ = attention_kvpacked_ref(
            q, kv, None, None, None, 0.0, None, causal=causal, window_size=window_size,
            upcast=False, reorder_ops=True,
        )
    else:
        out_ref, _ = attention_ref(
            q, k, v, None, None, None, 0.0, None, causal=causal, window_size=window_size,
        )
        out_pt, _ = attention_ref(
            q, k, v, None, None, None, 0.0, None, causal=causal, window_size=window_size,
            upcast=False, reorder_ops=True,
        )

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
    assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item() + 1e-5


# ──────────────────── 3. Varlen forward ────────────────────

@pytest.mark.parametrize("kvpacked", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mha_type", ["mha", "mqa", "gqa"])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", [32, 64, 128, 256])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (113, 203),
        (128, 217),
        (256, 512),
        (512, 256),
        (1024, 1024),
    ],
)
def test_flash_attn_varlen_output_fwd(
    seqlen_q, seqlen_k, d, causal, local, mha_type, dtype, kvpacked,
):
    device = DEVICE
    torch.random.manual_seed(0)
    batch_size = 4
    nheads = 6
    nheads_k = nheads if mha_type == "mha" else (1 if mha_type == "mqa" else 2)
    assert nheads % nheads_k == 0
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    if kvpacked:
        kv = torch.randn(batch_size, seqlen_k, 2, nheads_k, d, device=device, dtype=dtype)
    else:
        k = torch.randn(batch_size, seqlen_k, nheads_k, d, device=device, dtype=dtype)
        v = torch.randn(batch_size, seqlen_k, nheads_k, d, device=device, dtype=dtype)

    query_padding_mask = generate_random_padding_mask(seqlen_q, batch_size, device, mode="random")
    key_padding_mask = generate_random_padding_mask(seqlen_k, batch_size, device, mode="random")

    if kvpacked:
        (
            q_unpad, kv_unpad,
            cu_seqlens_q, cu_seqlens_k,
            max_seqlen_q, max_seqlen_k,
            q, kv, output_pad_fn, dq_pad_fn, dkv_pad_fn,
        ) = generate_qkv(q, *kv.unbind(dim=2), query_padding_mask, key_padding_mask, kvpacked=True)
        out_unpad, sm_lse, S_dmask = flash_attn_varlen_kvpacked_func(
            q_unpad, kv_unpad,
            cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            0.0, causal=causal, window_size=window_size, return_attn_probs=True,
        )
    else:
        (
            q_unpad, k_unpad, v_unpad,
            cu_seqlens_q, cu_seqlens_k,
            max_seqlen_q, max_seqlen_k,
            q, k, v, output_pad_fn, dq_pad_fn, dk_pad_fn,
        ) = generate_qkv(q, k, v, query_padding_mask, key_padding_mask, kvpacked=False)
        out_unpad, sm_lse, S_dmask = flash_attn_varlen_func(
            q_unpad, k_unpad, v_unpad,
            cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            0.0, causal=causal, window_size=window_size, return_attn_probs=True,
        )
    out = output_pad_fn(out_unpad)

    if kvpacked:
        out_ref, _ = attention_kvpacked_ref(
            q, kv, query_padding_mask, key_padding_mask, None, 0.0, None,
            causal=causal, window_size=window_size,
        )
        out_pt, _ = attention_kvpacked_ref(
            q, kv, query_padding_mask, key_padding_mask, None, 0.0, None,
            causal=causal, window_size=window_size, upcast=False, reorder_ops=True,
        )
    else:
        out_ref, _ = attention_ref(
            q, k, v, query_padding_mask, key_padding_mask, None, 0.0, None,
            causal=causal, window_size=window_size,
        )
        out_pt, _ = attention_ref(
            q, k, v, query_padding_mask, key_padding_mask, None, 0.0, None,
            causal=causal, window_size=window_size, upcast=False, reorder_ops=True,
        )

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
    assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item() + 1e-5


# ──────────────────── 4. Causal forward ────────────────────

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("d", [32, 64, 96, 128, 256])
@pytest.mark.parametrize("swap_sq_sk", [False, True])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 239),
        (3, 799),
        (127, 512),
        (113, 203),
        (256, 512),
        (1023, 1024),
    ],
)
def test_flash_attn_causal_fwd(seqlen_q, seqlen_k, swap_sq_sk, d, local, dtype):
    if swap_sq_sk:
        seqlen_q, seqlen_k = seqlen_k, seqlen_q
    device = DEVICE
    causal = True
    torch.random.manual_seed(0)
    batch_size = 8
    nheads = 9
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype)
    v = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype)

    out = flash_attn_func(q, k, v, 0.0, causal=causal, window_size=window_size)
    out_ref, _ = attention_ref(
        q, k, v, None, None, None, 0.0, None, causal=causal, window_size=window_size,
    )
    out_pt, _ = attention_ref(
        q, k, v, None, None, None, 0.0, None,
        causal=causal, window_size=window_size, upcast=False, reorder_ops=True,
    )

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
    assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item() + 1e-5


# ──────────────────── 5. Varlen causal forward ────────────────────

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("d", [32, 64, 128, 256])
@pytest.mark.parametrize("swap_sq_sk", [False, True])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 239),
        (3, 799),
        (127, 512),
        (113, 203),
        (256, 512),
        (1023, 1024),
    ],
)
@pytest.mark.parametrize("paged_kv_block_size", [None, 256])
def test_flash_attn_varlen_causal_fwd(
    seqlen_q, seqlen_k, swap_sq_sk, d, local, paged_kv_block_size, dtype,
):
    if swap_sq_sk:
        seqlen_q, seqlen_k = seqlen_k, seqlen_q
    device = DEVICE
    causal = True
    torch.random.manual_seed(0)
    batch_size = 8
    nheads = 9
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)

    if paged_kv_block_size is None:
        k = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype)
        v = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype)
        block_table = None
    else:
        k, v, block_table, k_cache_paged, v_cache_paged, num_blocks = _generate_block_kvcache(
            seqlen_k, paged_kv_block_size, batch_size, nheads, d, device, dtype
        )

    query_padding_mask = generate_random_padding_mask(seqlen_q, batch_size, device, mode="random")
    key_padding_mask = generate_random_padding_mask(seqlen_k, batch_size, device, mode="random")
    (
        q_unpad, k_unpad, v_unpad,
        cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k,
        q, k, v, output_pad_fn, dq_pad_fn, dk_pad_fn,
    ) = generate_qkv(q, k, v, query_padding_mask, key_padding_mask, kvpacked=False)

    out_unpad = flash_attn_varlen_func(
        q_unpad,
        k_unpad if paged_kv_block_size is None else k_cache_paged,
        v_unpad if paged_kv_block_size is None else v_cache_paged,
        cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        0.0, causal=causal, window_size=window_size, block_table=block_table,
    )
    out = output_pad_fn(out_unpad)

    out_ref, _ = attention_ref(
        q, k, v, query_padding_mask, key_padding_mask, None, 0.0, None,
        causal=causal, window_size=window_size,
    )
    out_pt, _ = attention_ref(
        q, k, v, query_padding_mask, key_padding_mask, None, 0.0, None,
        causal=causal, window_size=window_size, upcast=False, reorder_ops=True,
    )

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
    assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item() + 1e-5


# ──────────────────── 6. SplitKV forward ────────────────────

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", [32, 64, 128, 256])
@pytest.mark.parametrize("swap_sq_sk", [False, True])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (3, 1024),
        (1, 339),
        (64, 800),
        (64, 2048),
        (128, 128),
        (256, 256),
    ],
)
def test_flash_attn_splitkv_fwd(
    seqlen_q, seqlen_k, swap_sq_sk, d, causal, local, dtype,
):
    if swap_sq_sk:
        seqlen_q, seqlen_k = seqlen_k, seqlen_q
    device = DEVICE
    torch.random.manual_seed(0)
    batch_size = 1
    nheads = 12
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype)
    v = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype)

    out, lse, _ = flash_attn_func(
        q, k, v, 0.0, causal=causal, window_size=window_size, return_attn_probs=True,
    )
    out_ref, _ = attention_ref(
        q, k, v, None, None, None, 0.0, None, causal=causal, window_size=window_size,
    )
    out_pt, _ = attention_ref(
        q, k, v, None, None, None, 0.0, None,
        causal=causal, window_size=window_size, upcast=False, reorder_ops=True,
    )

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
    assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item() + 1e-5


# ──────────────────── 7. KV-cache forward ────────────────────

@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("num_splits", [1, 0])
@pytest.mark.parametrize("mha_type", ["mha", "mqa", "gqa"])
@pytest.mark.parametrize("new_kv", [False, True])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("seqlen_new_eq_seqlen_q", [True, False])
@pytest.mark.parametrize("rotary_interleaved", [False, True])
@pytest.mark.parametrize("rotary_fraction", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("paged_kv_block_size", [None, 256])
@pytest.mark.parametrize("has_leftpad", [False, True])
@pytest.mark.parametrize("has_batch_idx", [False])
@pytest.mark.parametrize("d", [32, 64, 128])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 128),
        (1, 339),
        (3, 1024),
        (64, 800),
        (64, 256),
        (128, 128),
    ],
)
def test_flash_attn_kvcache_fwd(
    seqlen_q, seqlen_k, d,
    has_batch_idx, has_leftpad, paged_kv_block_size,
    rotary_fraction, rotary_interleaved, seqlen_new_eq_seqlen_q,
    causal, local, new_kv, mha_type, num_splits, dtype,
):
    if seqlen_q > seqlen_k and new_kv:
        pytest.skip()
    if not new_kv and rotary_fraction > 0.0:
        pytest.skip()
    if has_batch_idx and paged_kv_block_size is not None:
        pytest.skip()
    if has_leftpad and paged_kv_block_size is not None:
        pytest.skip()

    device = DEVICE
    torch.random.manual_seed(0)
    batch_size = 2
    batch_size_cache = batch_size if not has_batch_idx else batch_size * 2
    nheads = 6
    rotary_dim = math.floor(int(rotary_fraction * d) / 16) * 16
    nheads_k = nheads if mha_type == "mha" else (1 if mha_type == "mqa" else 3)
    assert nheads % nheads_k == 0
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    seqlen_new = seqlen_q if seqlen_new_eq_seqlen_q else torch.randint(1, seqlen_q + 1, (1,)).item()
    if new_kv:
        k = torch.randn(batch_size, seqlen_new, nheads_k, d, device=device, dtype=dtype)
        v = torch.randn(batch_size, seqlen_new, nheads_k, d, device=device, dtype=dtype)
    else:
        k, v = None, None

    if paged_kv_block_size is None:
        k_cache = torch.randn(batch_size_cache, seqlen_k, nheads_k, d, device=device, dtype=dtype)
        v_cache = torch.randn(batch_size_cache, seqlen_k, nheads_k, d, device=device, dtype=dtype)
        block_table = None
    else:
        (
            k_cache, v_cache, block_table,
            k_cache_paged, v_cache_paged, num_blocks,
        ) = _generate_block_kvcache(
            seqlen_k, paged_kv_block_size, batch_size, nheads_k, d, device, dtype
        )
    cache_seqlens = torch.randint(
        0 if new_kv else 1,
        (
            (seqlen_k - (seqlen_q if (causal or local) and rotary_dim > 1 else seqlen_new) + 1)
            if new_kv
            else (seqlen_k + 1)
        ),
        (batch_size,),
        dtype=torch.int32,
        device=device,
    )
    if has_leftpad:
        cache_leftpad = torch.cat([
            torch.randint(0, cache_seqlens[i].item(), (1,), dtype=torch.int32, device=device)
            if cache_seqlens[i].item() > 0 else torch.zeros(1, dtype=torch.int32, device=device)
            for i in range(batch_size)
        ])
    else:
        cache_leftpad = None

    arange = rearrange(torch.arange(seqlen_k, device=device), "s -> 1 s")
    cache_seqlens_expanded = rearrange(cache_seqlens, "b -> b 1")
    key_padding_mask = arange < cache_seqlens_expanded + (seqlen_new if new_kv else 0)
    if has_leftpad:
        key_padding_mask = torch.logical_and(
            key_padding_mask, arange >= cache_leftpad.unsqueeze(-1).expand(-1, seqlen_k)
        )

    if has_batch_idx:
        cache_batch_idx = torch.randperm(batch_size_cache, dtype=torch.int32, device=device)[:batch_size]
    else:
        cache_batch_idx = None

    if rotary_dim > 0:
        angle = (
            torch.rand(
                seqlen_k if paged_kv_block_size is None else num_blocks * paged_kv_block_size,
                rotary_dim // 2, device=device
            ) * 2 * math.pi
        )
        cos = torch.cos(angle).to(dtype=dtype)
        sin = torch.sin(angle).to(dtype=dtype)
        if causal or local:
            q_ro = apply_rotary_emb_cpu(
                q, cos, sin, seqlen_offsets=cache_seqlens, interleaved=rotary_interleaved
            )
        else:
            q_ro = rearrange(
                apply_rotary_emb_cpu(
                    rearrange(q, "b s h d -> b 1 (s h) d"),
                    cos, sin, seqlen_offsets=cache_seqlens, interleaved=rotary_interleaved,
                ),
                "b 1 (s h) d -> b s h d", s=seqlen_q,
            )
        k_ro = apply_rotary_emb_cpu(
            k, cos, sin, seqlen_offsets=cache_seqlens, interleaved=rotary_interleaved
        )
    else:
        cos, sin = None, None
        q_ro, k_ro = q, k

    k_cache_ref = (
        k_cache if not has_batch_idx else k_cache[cache_batch_idx.to(dtype=torch.long)]
    ).clone()
    v_cache_ref = (
        v_cache if not has_batch_idx else v_cache[cache_batch_idx.to(dtype=torch.long)]
    ).clone()
    if new_kv:
        update_mask = torch.logical_and(
            cache_seqlens_expanded <= arange, arange < cache_seqlens_expanded + seqlen_new
        )
        k_cache_ref[update_mask] = rearrange(k_ro, "b s ... -> (b s) ...")
        v_cache_ref[update_mask] = rearrange(v, "b s ... -> (b s) ...")
    k_cache_rep = repeat(k_cache_ref, "b s h d -> b s (h g) d", g=nheads // nheads_k)
    v_cache_rep = repeat(v_cache_ref, "b s h d -> b s (h g) d", g=nheads // nheads_k)

    out = flash_attn_with_kvcache(
        q,
        k_cache if paged_kv_block_size is None else k_cache_paged,
        v_cache if paged_kv_block_size is None else v_cache_paged,
        k, v,
        rotary_cos=cos,
        rotary_sin=sin,
        cache_seqlens=cache_seqlens,
        cache_batch_idx=cache_batch_idx,
        cache_leftpad=cache_leftpad,
        block_table=block_table,
        causal=causal,
        window_size=window_size,
        rotary_interleaved=rotary_interleaved,
        num_splits=num_splits,
    )

    out_ref, _ = attention_ref(
        q_ro, k_cache_rep, v_cache_rep,
        None, key_padding_mask, None, 0.0, None,
        causal=causal, window_size=window_size, key_leftpad=cache_leftpad,
    )
    out_pt, _ = attention_ref(
        q_ro, k_cache_rep, v_cache_rep,
        None, key_padding_mask, None, 0.0, None,
        causal=causal, window_size=window_size,
        upcast=False, reorder_ops=True, key_leftpad=cache_leftpad,
    )

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
    print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")

    if new_kv:
        if paged_kv_block_size is None:
            k_cache_select = (
                k_cache if not has_batch_idx else k_cache[cache_batch_idx.to(dtype=torch.long)]
            )
            v_cache_select = (
                v_cache if not has_batch_idx else v_cache[cache_batch_idx.to(dtype=torch.long)]
            )
        else:
            k_cache_select = rearrange(
                k_cache_paged[block_table.to(dtype=torch.long).flatten()],
                "(b nblocks) block_size ... -> b (nblocks block_size) ...", b=batch_size,
            )[:, :seqlen_k]
            v_cache_select = rearrange(
                v_cache_paged[block_table.to(dtype=torch.long).flatten()],
                "(b nblocks) block_size ... -> b (nblocks block_size) ...", b=batch_size,
            )[:, :seqlen_k]
        assert torch.allclose(k_cache_select, k_cache_ref, rtol=1e-3, atol=1e-3)
        assert torch.equal(v_cache_select, v_cache_ref)

    mult = 3
    assert (out - out_ref).abs().max().item() <= mult * (out_pt - out_ref).abs().max().item() + 1e-5


# ──────────────────── 8. Deterministic forward ────────────────────

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", [32, 64, 128])
@pytest.mark.parametrize("swap_sq_sk", [False, True])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (113, 203),
        (256, 512),
        (1024, 1024),
    ],
)
def test_flash_attn_deterministic_fwd(seqlen_q, seqlen_k, swap_sq_sk, d, causal, local, dtype):
    """Run forward twice with same seed and check outputs match exactly."""
    if swap_sq_sk:
        seqlen_q, seqlen_k = seqlen_k, seqlen_q
    device = DEVICE
    torch.random.manual_seed(42)
    batch_size = 4
    nheads = 6
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype)
    v = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype)

    out1 = flash_attn_func(q, k, v, 0.0, causal=causal, window_size=window_size, deterministic=True)
    out2 = flash_attn_func(q, k, v, 0.0, causal=causal, window_size=window_size, deterministic=True)

    assert torch.equal(out1, out2), f"Deterministic outputs differ: max diff = {(out1 - out2).abs().max().item()}"


# ──────────────────── 9. Varlen deterministic forward ────────────────────

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", [32, 64, 128])
@pytest.mark.parametrize("swap_sq_sk", [False, True])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (113, 203),
        (256, 512),
        (1024, 1024),
    ],
)
def test_flash_attn_varlen_deterministic_fwd(seqlen_q, seqlen_k, swap_sq_sk, d, causal, local, dtype):
    """Run varlen forward twice with same seed and check outputs match exactly."""
    if swap_sq_sk:
        seqlen_q, seqlen_k = seqlen_k, seqlen_q
    device = DEVICE
    torch.random.manual_seed(42)
    batch_size = 4
    nheads = 6
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype)
    v = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype)

    query_padding_mask = generate_random_padding_mask(seqlen_q, batch_size, device, mode="random")
    key_padding_mask = generate_random_padding_mask(seqlen_k, batch_size, device, mode="random")
    (
        q_unpad, k_unpad, v_unpad,
        cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k,
        q, k, v, output_pad_fn, dq_pad_fn, dk_pad_fn,
    ) = generate_qkv(q, k, v, query_padding_mask, key_padding_mask, kvpacked=False)

    out1 = flash_attn_varlen_func(
        q_unpad, k_unpad, v_unpad,
        cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        0.0, causal=causal, window_size=window_size, deterministic=True,
    )
    out2 = flash_attn_varlen_func(
        q_unpad, k_unpad, v_unpad,
        cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        0.0, causal=causal, window_size=window_size, deterministic=True,
    )

    assert torch.equal(out1, out2), f"Deterministic outputs differ: max diff = {(out1 - out2).abs().max().item()}"
