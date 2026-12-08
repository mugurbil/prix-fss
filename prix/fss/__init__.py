#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Function Secret Sharing (FSS) protocols for 2-party MPC in PriX.

All PRG trees are evaluated as fused XLA kernels over whole tensors; keys
come from the active dealer (`online`, `offline`, `files`, or `simulated`).
Module map:

Comparisons (`prix.fss.comparisons`, SIGMA, PoPETs 2024):
  - `dpf_gen_jit` / `dpf_eval_lt_jit`: DPF key generation and 1-word-per-level
    prefix comparison `1{z < alpha}` (divergence-bit identity, no per-level
    value correction words).
  - `fss_msb_eval_jit`, `fss_msb_eval_3way_jit`: signed MSB / DReLU and the
    single-key 3-way interval test `(x < 0, |x| < w)` from one opened
    `x_hat = x + r_in`.
  - `reveal_packed_bits`: 64-to-1 bit-packed B2A reveal (0.125 B / element).
  - `fss_ltz`, `fss_relu`, `fss_max_pairwise`, `fss_ltz_and_abs_lt`: 2-round
    comparison protocols; ReLU fuses `b * x` into the B2A round via the
    preprocessed `w = rA * r_in`.
  - `get_fss_nbits`: effective comparison bit-width (`cfg.mpc.fss_bits`, SIGMA
    Sec. 5.4.1).

Truncation (`prix.fss.truncation`):
  - `dcf_gen_arith_jit` / `dcf_eval_arith_jit`: single-path arithmetic DCF.
  - `sigma_tr_trunc`: SIGMA's 1-round faithful Truncate-Reduce (Theorem 4),
    for LUT indexing.
  - `sigma_ars_trunc`: SIGMA's arithmetic right shift with input gap, for
    products.

Vector-payload DCF (`prix.fss.fusefss`, `prix.fss.spline`):
  - `vdcf_gen_jit` / `vdcf_eval_jit`: leaf-folded vector-DCF for
    `beta * 1{x < alpha}` with `p <= VDCF_MAX_PAYLOAD` payloads; supports both
    1D `(M,)` single-query and 2D `(R, N)` batched-query evaluation across
    AES-NI CPU, Metal, and XLA ChaCha12 backends.

Wavelet look-up tables (`prix.fss.wave`, Wave, PoPETs 2025):
  - `grotto_segment_parities_jit`: (J + j)-level Grotto DPF with exact bin
    truncation.
  - `wave_haar_lut`: 2-round Haar (0th-order) LUT, 24 B / element.
  - `wave_bior_lut`: 3-round bior(5,3) (1st-order) LUT, 48 B / element (Wave's
    2 rounds plus a secure final shift), with
    two indexing variants selected by `cfg.encoder.lut_indexing`: "wave"
    (Grotto DPF + DCF) and "sigma" (Truncate-Reduce + J-level DPF, 4 rounds).
    Accepts per-window table stacks `(K, 2, size)` for range-extended
    evaluations.

Simulated dealer key generation: `_sim_dcf_key_jit`, `_sim_wave_key_jit`,
`_sim_sigma_tr_key_jit`; preprocessing bytes are accounted through
`prix.dealer._acct_fss_key`.
"""
# ruff: noqa: F401

import prix.communicator as comm
from prix.communicator.bits import _BIT_SHIFTS_U64
from prix.communicator.bits import _pack_bits_1d_jit
from prix.communicator.bits import _unpack_bits_1d_jit
from prix.communicator.bits import pack_bits
from prix.communicator.bits import reveal_packed_bits
from prix.communicator.bits import unpack_bits
from prix.fss.comparisons import _b2a_combine_jit
from prix.fss.comparisons import _ltz_abs_lt_combine_jit
from prix.fss.comparisons import _radix4_e7_re7_jit
from prix.fss.comparisons import _sim_dcf_key_jit
from prix.fss.comparisons import _sim_radix4_max_key_jit
from prix.fss.comparisons import dpf_cw_levels
from prix.fss.comparisons import dpf_eval_lt_jit
from prix.fss.comparisons import dpf_gen_jit
from prix.fss.comparisons import fss_lt_multi_const
from prix.fss.comparisons import fss_ltz
from prix.fss.comparisons import fss_ltz_and_abs_lt
from prix.fss.comparisons import fss_max_pairwise
from prix.fss.comparisons import fss_max_radix4
from prix.fss.comparisons import fss_msb_eval_3way_jit
from prix.fss.comparisons import fss_msb_eval_jit
from prix.fss.comparisons import fss_msb_eval_multi_jit
from prix.fss.comparisons import fss_relu
from prix.fss.comparisons import get_fss_nbits
from prix.fss.embedding import _sim_dpf_embed_key_jit
from prix.fss.embedding import dpf_one_hot_eval_jit
from prix.fss.embedding import dpf_one_hot_gen_jit
from prix.fss.embedding import embed_dpf_bits
from prix.fss.embedding import fss_embed
from prix.fss.fusefss import VDCF_MAX_PAYLOAD
from prix.fss.fusefss import vdcf_cw_levels
from prix.fss.fusefss import vdcf_gen_jit
from prix.fss.fusefss import vdcf_leaf_bits
from prix.fss.fusefss import vdcf_n_leaves
from prix.fss.primitives import _CHACHA_ROUNDS_OK
from prix.fss.primitives import _FSS_PRG_ALIASES
from prix.fss.primitives import _SEED_MASK
from prix.fss.primitives import _TAU
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _aes128_dcf_eval_arith_jax
from prix.fss.primitives import _aes128_dcf_gen_arith_jax
from prix.fss.primitives import _aes128_dpf_eval_lt_jax
from prix.fss.primitives import _aes128_dpf_gen_jax
from prix.fss.primitives import _aes128_dpf_one_hot_eval_jax
from prix.fss.primitives import _aes128_dpf_one_hot_gen_jax
from prix.fss.primitives import _aes128_grotto_parities_jax
from prix.fss.primitives import _aes128_prg2_jax
from prix.fss.primitives import _aes128_prg4_jax
from prix.fss.primitives import _c_i64
from prix.fss.primitives import _c_u64
from prix.fss.primitives import _cfg_chacha_rounds
from prix.fss.primitives import _chacha_block
from prix.fss.primitives import _chacha_core
from prix.fss.primitives import _chacha_prg4
from prix.fss.primitives import _chacha_rounds
from prix.fss.primitives import _cw_pack
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _fss_prg_name
from prix.fss.primitives import _is_lane0
from prix.fss.primitives import _lane_select
from prix.fss.primitives import _lanes
from prix.fss.primitives import _prg2
from prix.fss.primitives import _prg4
from prix.fss.primitives import _rotl32
from prix.fss.primitives import _smask
from prix.fss.primitives import _u64
from prix.fss.primitives import _use_aes_fss
from prix.fss.primitives import fss_prg_lanes
from prix.fss.primitives import fss_prg_tag
from prix.fss.primitives import resolve_fss_prg_tag
from prix.fss.primitives import seed_from_raw
from prix.fss.spline import vdcf_eval_jit
from prix.fss.truncation import _ARS_GAP_BITS
from prix.fss.truncation import _sigma_ars_eval_jit
from prix.fss.truncation import _sigma_tr_eval_jit
from prix.fss.truncation import _sim_sigma_tr_key_jit
from prix.fss.truncation import dcf_eval_arith_jit
from prix.fss.truncation import dcf_gen_arith_jit
from prix.fss.truncation import sigma_ars_trunc
from prix.fss.truncation import sigma_tr_trunc
from prix.fss.wave import _lut_chunk
from prix.fss.wave import _lut_final_shift
from prix.fss.wave import _map_chunks
from prix.fss.wave import _wave_bior_r1_jit
from prix.fss.wave import _wave_bior_r2_jit
from prix.fss.wave import _wave_bior_tr_r1_jit
from prix.fss.wave import _wave_haar_r1_jit
from prix.fss.wave import _wave_haar_r2_jit
from prix.fss.wave import grotto_segment_parities_jit
from prix.fss.wave import wave_bior_lut
from prix.fss.wave import wave_haar_lut
from prix.fss.wave_full import grotto_window_parities_jit
from prix.fss.wave_full import wave_bior_full_lut
from prix.fss.wave_full import wave_full_gen_jit
from prix.fss.wave_full import wave_full_tuple_rows
from prix.fss.wave_gated import fss_gated_lut
from prix.fss.wave_gated import fss_multi_lut_and_lt
