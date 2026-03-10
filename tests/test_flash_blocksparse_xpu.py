"""
Block-sparse attention tests for XPU (forward only, inference).

Tests flash_blocksparse_attn_func on XPU using PyTorch SDPA backend.
Block sizes: Q_BLOCK=16, K_BLOCK=256 (matching flash_attn_xpu.py convention).
"""
import math

import pytest
import torch
from einops import rearrange, repeat

from flash_attn.flash_blocksparse_attn_interface import flash_blocksparse_attn_func

DEVICE = "xpu"

# Block sizes matching the XPU implementation
Q_BLOCK = 16
K_BLOCK = 256


def attention_blocksparse_ref(qkv, blockmask, attn_mask, dropout_p):
    """
    Reference block-sparse attention (no dropout for inference tests).

    Arguments:
        qkv: (batch_size, seqlen, 3, nheads, head_dim)
        blockmask: (seqlen / Q_BLOCK, seqlen / K_BLOCK) bool/int
        attn_mask: (batch_size, seqlen) bool — padding mask
        dropout_p: float (should be 0.0 for inference)
    Returns:
        output: (batch_size, seqlen, nheads, head_dim)
    """
    q, k, v = qkv.float().unbind(dim=2)
    d = qkv.shape[-1]
    seqlen = qkv.shape[1]
    scores = torch.einsum("bthd,bshd->bhts", q / math.sqrt(d), k)
    # Padding mask
    scores.masked_fill_(rearrange(~attn_mask, "b s -> b 1 1 s"), float("-inf"))
    # Block-sparse mask: expand to token level
    bm = repeat(blockmask.bool(), "r c -> (r rr) (c cc)", rr=Q_BLOCK, cc=K_BLOCK)
    bm = bm[:seqlen, :seqlen]
    scores.masked_fill_(rearrange(~bm, "t s -> 1 1 t s"), float("-inf"))
    attention = torch.softmax(scores, dim=-1)
    # Zero out rows that are fully masked (padding)
    attention = attention.masked_fill(rearrange(~attn_mask, "b s -> b 1 s 1"), 0.0)
    attention = attention.masked_fill_(rearrange(~bm, "t s -> 1 1 t s"), 0.0)
    # Replace NaN from all-masked rows
    attention = attention.nan_to_num(0.0)
    output = torch.einsum("bhts,bshd->bthd", attention, v)
    output.masked_fill_(rearrange(~attn_mask, "b s -> b s 1 1"), 0)
    return output.to(dtype=qkv.dtype)


def generate_random_padding_mask(max_seqlen, batch_size, device):
    """Generate random padding mask with at least 1 valid token per sample."""
    lengths = torch.randint(1, max_seqlen + 1, (batch_size,), device=device)
    arange = torch.arange(max_seqlen, device=device).unsqueeze(0)
    mask = arange < lengths.unsqueeze(1)
    return mask


def pack_qkv_with_padding(qkv, padding_mask):
    """
    Pack batch of padded QKV into varlen format.

    qkv: (batch_size, seqlen, 3, nheads, headdim)
    padding_mask: (batch_size, seqlen) bool

    Returns: (qkv_packed, cu_seqlens, max_seqlen)
        qkv_packed: (total, 3, nheads, headdim)
        cu_seqlens: (batch_size + 1,) int32
    """
    batch_size, seqlen = qkv.shape[:2]
    lengths = padding_mask.sum(dim=1)  # (batch_size,)
    cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device=qkv.device)
    cu_seqlens[1:] = torch.cumsum(lengths, dim=0)
    total = cu_seqlens[-1].item()
    max_s = lengths.max().item()

    packed = torch.zeros(total, 3, qkv.shape[3], qkv.shape[4], dtype=qkv.dtype, device=qkv.device)
    for i in range(batch_size):
        sl = lengths[i].item()
        packed[cu_seqlens[i]:cu_seqlens[i + 1]] = qkv[i, :sl]

    return packed, cu_seqlens, max_s


def generate_blockmask(seqlen, sparsity=0.5, device="cpu"):
    """
    Generate a random block-sparse mask.

    Returns: (nrow_blocks, ncol_blocks) bool tensor
    """
    nrow = (seqlen + Q_BLOCK - 1) // Q_BLOCK
    ncol = (seqlen + K_BLOCK - 1) // K_BLOCK
    # Generate random mask with given sparsity, ensure at least one block per row
    mask = torch.rand(nrow, ncol) > sparsity
    # Ensure every row has at least one True to avoid all-masked query rows
    for r in range(nrow):
        if not mask[r].any():
            mask[r, torch.randint(0, ncol, (1,)).item()] = True
    return mask.to(device=device)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [32, 64, 128])
@pytest.mark.parametrize("nheads", [4, 8])
@pytest.mark.parametrize(
    "seqlen",
    [256, 512, 1024],
)
def test_flash_blocksparse_fwd(seqlen, nheads, d, dtype):
    """Test blocksparse attention forward path against reference."""
    device = DEVICE
    torch.random.manual_seed(42)
    batch_size = 2

    nrow_blocks = (seqlen + Q_BLOCK - 1) // Q_BLOCK
    ncol_blocks = (seqlen + K_BLOCK - 1) // K_BLOCK

    # Generate data
    qkv = torch.randn(batch_size, seqlen, 3, nheads, d, device=device, dtype=dtype)

    # Padding mask: all valid for simplicity (no padding)
    padding_mask = torch.ones(batch_size, seqlen, dtype=torch.bool, device=device)

    # Block-sparse mask
    blockmask = generate_blockmask(seqlen, sparsity=0.3, device=device)

    # Pack into varlen format
    qkv_packed, cu_seqlens, max_s = pack_qkv_with_padding(qkv, padding_mask)

    # Run flash blocksparse attention (XPU uses 0-1 mask directly)
    out_packed = flash_blocksparse_attn_func(
        qkv_packed, cu_seqlens, blockmask,
        dropout_p=0.0,
        max_s=max_s,
        softmax_scale=None,
        causal=False,
        return_attn_probs=False,
    )

    # Unpack output back to (batch, seqlen, nheads, headdim)
    out = torch.zeros(batch_size, seqlen, nheads, d, dtype=dtype, device=device)
    for i in range(batch_size):
        sl = (cu_seqlens[i + 1] - cu_seqlens[i]).item()
        out[i, :sl] = out_packed[cu_seqlens[i]:cu_seqlens[i + 1]]

    # Reference
    out_ref = attention_blocksparse_ref(qkv, blockmask, padding_mask, dropout_p=0.0)

    max_diff = (out - out_ref).abs().max().item()
    print(f"seqlen={seqlen} nheads={nheads} d={d} dtype={dtype} | max_diff={max_diff:.6f}")

    # Tolerance: 2x the reference FP precision error + small epsilon
    assert max_diff <= 0.05, f"Max diff {max_diff} too large"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [32, 64, 128])
@pytest.mark.parametrize(
    "seqlen",
    [256, 512],
)
def test_flash_blocksparse_fwd_with_padding(seqlen, d, dtype):
    """Test blocksparse attention with variable-length padding."""
    device = DEVICE
    torch.random.manual_seed(123)
    batch_size = 3
    nheads = 4

    qkv = torch.randn(batch_size, seqlen, 3, nheads, d, device=device, dtype=dtype)

    # Random padding
    padding_mask = generate_random_padding_mask(seqlen, batch_size, device)

    blockmask = generate_blockmask(seqlen, sparsity=0.4, device=device)

    qkv_packed, cu_seqlens, max_s = pack_qkv_with_padding(qkv, padding_mask)

    out_packed = flash_blocksparse_attn_func(
        qkv_packed, cu_seqlens, blockmask,
        dropout_p=0.0,
        max_s=max_s,
        softmax_scale=None,
        causal=False,
        return_attn_probs=False,
    )

    # Unpack
    out = torch.zeros(batch_size, seqlen, nheads, d, dtype=dtype, device=device)
    lengths = padding_mask.sum(dim=1)
    for i in range(batch_size):
        sl = lengths[i].item()
        out[i, :sl] = out_packed[cu_seqlens[i]:cu_seqlens[i + 1]]

    # Reference: the reference function only sees valid tokens because we
    # constructed padded QKV. But the reference masks padding via attn_mask.
    out_ref = attention_blocksparse_ref(qkv, blockmask, padding_mask, dropout_p=0.0)

    # Compare only valid (non-padding) positions
    for i in range(batch_size):
        sl = lengths[i].item()
        diff_i = (out[i, :sl] - out_ref[i, :sl]).abs().max().item()
        assert diff_i <= 0.05, f"Sample {i}: max diff {diff_i} too large (seqlen={sl})"

    print(f"seqlen={seqlen} d={d} dtype={dtype} | all samples passed")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize(
    "seqlen",
    [256, 512],
)
def test_flash_blocksparse_fwd_full_mask(seqlen, d, dtype):
    """Test blocksparse with all blocks unmasked (should match dense attention)."""
    device = DEVICE
    torch.random.manual_seed(99)
    batch_size = 2
    nheads = 4

    qkv = torch.randn(batch_size, seqlen, 3, nheads, d, device=device, dtype=dtype)
    padding_mask = torch.ones(batch_size, seqlen, dtype=torch.bool, device=device)

    # All-ones blockmask = dense attention
    nrow = (seqlen + Q_BLOCK - 1) // Q_BLOCK
    ncol = (seqlen + K_BLOCK - 1) // K_BLOCK
    blockmask = torch.ones(nrow, ncol, dtype=torch.bool, device=device)

    qkv_packed, cu_seqlens, max_s = pack_qkv_with_padding(qkv, padding_mask)

    out_packed = flash_blocksparse_attn_func(
        qkv_packed, cu_seqlens, blockmask,
        dropout_p=0.0, max_s=max_s, softmax_scale=None,
        causal=False, return_attn_probs=False,
    )

    out = torch.zeros(batch_size, seqlen, nheads, d, dtype=dtype, device=device)
    for i in range(batch_size):
        out[i] = out_packed[cu_seqlens[i]:cu_seqlens[i + 1]]

    # Dense reference (no block mask)
    q, k, v = qkv.float().unbind(dim=2)
    scores = torch.einsum("bthd,bshd->bhts", q / math.sqrt(d), k)
    attn = torch.softmax(scores, dim=-1)
    out_ref = torch.einsum("bhts,bshd->bthd", attn, v).to(dtype)

    max_diff = (out - out_ref).abs().max().item()
    print(f"seqlen={seqlen} d={d} dtype={dtype} | full mask max_diff={max_diff:.6f}")
    assert max_diff <= 0.05, f"Full mask: max diff {max_diff} too large"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize(
    "seqlen",
    [256, 512],
)
def test_flash_blocksparse_fwd_diagonal_mask(seqlen, d, dtype):
    """Test blocksparse with diagonal block mask — each query block attends only to its column."""
    device = DEVICE
    torch.random.manual_seed(77)
    batch_size = 2
    nheads = 4

    qkv = torch.randn(batch_size, seqlen, 3, nheads, d, device=device, dtype=dtype)
    padding_mask = torch.ones(batch_size, seqlen, dtype=torch.bool, device=device)

    nrow = (seqlen + Q_BLOCK - 1) // Q_BLOCK
    ncol = (seqlen + K_BLOCK - 1) // K_BLOCK
    blockmask = torch.zeros(nrow, ncol, dtype=torch.bool, device=device)
    # Diagonal: block (i, j) is 1 only when i maps to j
    for r in range(nrow):
        c = min(r * Q_BLOCK // K_BLOCK, ncol - 1)
        blockmask[r, c] = True

    qkv_packed, cu_seqlens, max_s = pack_qkv_with_padding(qkv, padding_mask)

    out_packed = flash_blocksparse_attn_func(
        qkv_packed, cu_seqlens, blockmask,
        dropout_p=0.0, max_s=max_s, softmax_scale=None,
        causal=False, return_attn_probs=False,
    )

    out = torch.zeros(batch_size, seqlen, nheads, d, dtype=dtype, device=device)
    for i in range(batch_size):
        out[i] = out_packed[cu_seqlens[i]:cu_seqlens[i + 1]]

    out_ref = attention_blocksparse_ref(qkv, blockmask, padding_mask, dropout_p=0.0)

    max_diff = (out - out_ref).abs().max().item()
    print(f"seqlen={seqlen} d={d} dtype={dtype} | diag mask max_diff={max_diff:.6f}")
    assert max_diff <= 0.05, f"Diagonal mask: max diff {max_diff} too large"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [64])
def test_flash_blocksparse_fwd_single_sample(d, dtype):
    """Test blocksparse with batch_size=1, a common inference case."""
    device = DEVICE
    torch.random.manual_seed(55)
    seqlen = 512
    nheads = 8
    batch_size = 1

    qkv = torch.randn(batch_size, seqlen, 3, nheads, d, device=device, dtype=dtype)
    padding_mask = torch.ones(batch_size, seqlen, dtype=torch.bool, device=device)
    blockmask = generate_blockmask(seqlen, sparsity=0.5, device=device)

    qkv_packed, cu_seqlens, max_s = pack_qkv_with_padding(qkv, padding_mask)

    out_packed = flash_blocksparse_attn_func(
        qkv_packed, cu_seqlens, blockmask,
        dropout_p=0.0, max_s=max_s, softmax_scale=None,
        causal=False, return_attn_probs=False,
    )

    out = out_packed[cu_seqlens[0]:cu_seqlens[1]].unsqueeze(0)  # (1, seqlen, nheads, d)
    out_ref = attention_blocksparse_ref(qkv, blockmask, padding_mask, dropout_p=0.0)

    max_diff = (out - out_ref).abs().max().item()
    print(f"single sample d={d} dtype={dtype} | max_diff={max_diff:.6f}")
    assert max_diff <= 0.05, f"Single sample: max diff {max_diff} too large"
