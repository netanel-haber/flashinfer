# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.

"""Triton kernels of the SDSA (Simplified DSA) indexer off SM10x (e.g. Hopper):
BF16, FP8 (E4M3), and NVFP4 (W4A8: keys dequantized to FP8 in registers)
scoring, plus NVFP4 key/query quantization."""

import triton  # type: ignore[import]
import triton.language as tl  # type: ignore[import]

from ._token_sparse_nvfp4 import _e2m1_nibble_to_f32

# E2M1 grid maximum (for NVFP4 block scales amax / 6) and E4M3 finite maximum.
E2M1_MAX = tl.constexpr(6.0)
E4M3_MAX = tl.constexpr(448.0)
# NVFP4 scales: 1 E4M3 scale per 16 values (8 scales per 128-value key).
NVFP4_SCALE_BLOCK = tl.constexpr(16)
NVFP4_SCALES_PER_KEY = tl.constexpr(8)


@triton.jit
def _decode_nvfp4_block(packed, scales, ROWS: tl.constexpr):
    """Dequantize [ROWS, 64] uint8 E2M1 pairs and [ROWS, 8] E4M3 scales into
    [ROWS, 128] float32 values."""
    packed_i32 = packed.to(tl.int32)
    low = _e2m1_nibble_to_f32(packed_i32 & 0xF)
    high = _e2m1_nibble_to_f32((packed_i32 >> 4) & 0xF)
    values = tl.reshape(tl.join(low, high), (ROWS, 128))
    sf = tl.reshape(
        tl.broadcast_to(
            scales.to(tl.float32)[:, :, None],
            (ROWS, NVFP4_SCALES_PER_KEY, NVFP4_SCALE_BLOCK),
        ),
        (ROWS, 128),
    )
    return values * sf


@triton.jit
def sdsa_scorer_kernel(
    query_ptr,
    query_stride,
    query_scales_ptr,
    query_scales_stride,
    key_ptr,
    key_page_stride,
    key_row_stride,
    key_scales_ptr,
    key_scales_page_stride,
    key_scales_row_stride,
    block_table_ptr,
    block_table_stride,
    context_lengths_ptr,
    requests_ptr,
    scores_ptr,
    scores_stride,
    ROWS: tl.constexpr,
    NVFP4: tl.constexpr = False,
):
    """Score one 64-key page of a group's request against the group's ROWS
    BF16, FP8, or NVFP4 (W4A8: dequantized / 6 to FP8 in registers) query rows,
    padded to 16 rows for the MMA."""
    group, page = tl.program_id(0), tl.program_id(1)
    length = tl.load(context_lengths_ptr + group)
    if page * 64 >= length:
        return
    request = tl.load(requests_ptr + group).to(tl.int64)
    block = tl.load(block_table_ptr + request * block_table_stride + page).to(tl.int64)
    row, key = tl.arange(0, 16), tl.arange(0, 64)
    rows = group.to(tl.int64) * ROWS + row
    used = row[:, None] < ROWS
    if NVFP4:
        pdim, sdim = tl.arange(0, 64), tl.arange(0, NVFP4_SCALES_PER_KEY)
        q_packed = tl.load(
            query_ptr + rows[:, None] * query_stride + pdim[None, :], mask=used, other=0
        )
        q_scales = tl.load(
            query_scales_ptr + rows[:, None] * query_scales_stride + sdim[None, :],
            mask=used,
            other=0.0,
        )
        k_packed = tl.load(
            key_ptr
            + block * key_page_stride
            + key[:, None] * key_row_stride
            + pdim[None, :]
        )
        k_scales = tl.load(
            key_scales_ptr
            + block * key_scales_page_stride
            + key[:, None] * key_scales_row_stride
            + sdim[None, :]
        )
        query = (_decode_nvfp4_block(q_packed, q_scales, 16) / E2M1_MAX).to(
            tl.float8e4nv
        )
        keys = (_decode_nvfp4_block(k_packed, k_scales, 64) / E2M1_MAX).to(
            tl.float8e4nv
        )
        scores = tl.dot(query, tl.trans(keys)) * (E2M1_MAX * E2M1_MAX)
    else:
        dim = tl.arange(0, 128)
        query = tl.load(
            query_ptr + rows[:, None] * query_stride + dim[None, :],
            mask=used,
            other=0.0,
        )
        keys = tl.load(
            key_ptr
            + block * key_page_stride
            + key[:, None] * key_row_stride
            + dim[None, :]
        )
        scores = tl.dot(query, tl.trans(keys))
    key = page * 64 + key
    tl.store(
        scores_ptr + rows[:, None] * scores_stride + key[None, :],
        scores,
        mask=used & (key[None, :] < length),
    )


@triton.jit
def _quantize_e2m1_block(values):
    """Quantize [8, 16] float32 values to E2M1 codes (round-to-nearest, ties to
    even) and return packed [8, 8] uint8 bytes and [8] float8e4nv scales."""
    amax = tl.max(tl.abs(values), axis=1)
    scale_fp8 = tl.clamp(amax / E2M1_MAX, 0.0, E4M3_MAX).to(tl.float8e4nv)
    scale_f32 = scale_fp8.to(tl.float32)
    inv_scale = tl.where(scale_f32 > 0.0, 1.0 / scale_f32, 0.0)
    scaled = values * inv_scale[:, None]
    a = tl.abs(scaled)
    # Midpoints of E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}, ties to even code.
    mag = (
        (a > 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a > 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a > 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a > 5.0).to(tl.int32)
    )
    # Preserve sign bit (including -0.0 if present via float32 sign bit).
    sign = (scaled.to(tl.int32, bitcast=True) >> 31) & 1
    codes = mag | (sign << 3)
    pairs = tl.reshape(codes, (NVFP4_SCALES_PER_KEY, NVFP4_SCALE_BLOCK // 2, 2))
    low, high = tl.split(pairs)
    packed = (low | (high << 4)).to(tl.uint8)
    return packed, scale_fp8


@triton.jit
def sdsa_quantize_write_nvfp4_kernel(
    key_ptr,
    key_stride,
    slots_ptr,
    query_ptr,
    query_stride,
    query_rows_ptr,
    key_cache_ptr,
    key_cache_page_stride,
    key_cache_row_stride,
    key_scales_ptr,
    key_scales_page_stride,
    key_scales_row_stride,
    packed_query_ptr,
    packed_query_stride,
    query_scales_ptr,
    query_scales_stride,
    num_keys,
    PAGE: tl.constexpr,
):
    """Quantize key or query row `item` to NVFP4 (one E4M3 scale per 16 values
    and 64 packed E2M1 bytes) off SM10x."""
    item = tl.program_id(0).to(tl.int64)
    is_key = item < num_keys
    if is_key:
        slot = tl.load(slots_ptr + item).to(tl.int64)
        if slot < 0:
            return
        src_ptr = key_ptr + item * key_stride
    else:
        q_idx = item - num_keys
        slot = tl.load(query_rows_ptr + q_idx).to(tl.int64)
        if slot < 0:
            return
        src_ptr = query_ptr + q_idx * query_stride
    blocks = tl.arange(0, NVFP4_SCALES_PER_KEY)[:, None]
    offsets = tl.arange(0, NVFP4_SCALE_BLOCK)[None, :]
    row = tl.load(src_ptr + blocks * NVFP4_SCALE_BLOCK + offsets).to(tl.float32)
    packed, scales = _quantize_e2m1_block(row)
    pdim = tl.arange(0, 64)
    sdim = tl.arange(0, NVFP4_SCALES_PER_KEY)
    packed_flat = tl.reshape(packed, (64,))
    if is_key:
        page = slot // PAGE
        row_in_page = slot % PAGE
        tl.store(
            key_cache_ptr
            + page * key_cache_page_stride
            + row_in_page * key_cache_row_stride
            + pdim,
            packed_flat,
        )
        tl.store(
            key_scales_ptr
            + page * key_scales_page_stride
            + row_in_page * key_scales_row_stride
            + sdim,
            scales,
        )
    else:
        tl.store(packed_query_ptr + slot * packed_query_stride + pdim, packed_flat)
        tl.store(query_scales_ptr + slot * query_scales_stride + sdim, scales)
