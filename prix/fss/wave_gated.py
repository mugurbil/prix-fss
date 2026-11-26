#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Coalesced gated and multi-window Wave LUT + comparison protocols."""

import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.communicator.bits import reveal_packed_bits
from prix.config import cfg
from prix.encoder import to_jax
from prix.fss import wave as _wave
from prix.fss.comparisons import _ltz_abs_lt_combine_jit
from prix.fss.comparisons import fss_msb_eval_3way_jit
from prix.fss.comparisons import fss_msb_eval_jit
from prix.fss.comparisons import fss_msb_eval_multi_jit
from prix.fss.comparisons import get_fss_nbits
from prix.fss.primitives import DATATYPE
from prix.fss.wave import _FIRST_ORDER_KINDS
from prix.fss.wave import _bior_coeffs
from prix.fss.wave import _lut_chunk
from prix.fss.wave import _lut_final_shift
from prix.fss.wave import _lut_scale_bits
from prix.fss.wave import _wave_bior_r1_jit
from prix.fss.wave import _wave_bior_r2_jit
from prix.fss.wave import _wave_bior_tr_r1_jit
from prix.fss.wave import _wave_haar_r1_jit
from prix.fss.wave import _wave_haar_r2_jit


def _unpack_gated_wave_key(outs, dcf_mode, j_depths, wave_mode):
    """Unpacks flat tuple returned by generate_gated_wave_key."""
    dcf_s = str(dcf_mode)
    wmode = str(wave_mode)
    dcf_len = 7 if dcf_s in ("relu", "ltz_abs_lt") else 6
    dcf_outs = outs[:dcf_len]
    idx = dcf_len
    win_keys = []
    for jk_int in j_depths:
        jk = int(jk_int)
        if wmode == "haar" or jk == 0:
            win_keys.append((outs[idx], outs[idx + 1], outs[idx + 2]))
            idx += 3
        else:
            win_keys.append(
                (
                    outs[idx],
                    outs[idx + 1],
                    outs[idx + 2],
                    outs[idx + 3],
                    outs[idx + 4],
                    outs[idx + 5],
                    outs[idx + 6],
                    outs[idx + 7],
                )
            )
            idx += 8
    return dcf_outs, win_keys


def fss_gated_lut(x, width, lut, truncation, kind="bior", gate_mode="relu_sub"):
    """Evaluates 3-round tail-safe GeLU / SiLU / sigmoid / tanh / erf / nexp.

    - Round 1 (8 B/elem): open comparison input `x + r_in_cmp` once; the Wave
      LUT input derives from `-x_hat_cmp` (sharing `r_in_wave = -r_in_cmp`).
    - Local evaluation: DPF prefix-comparisons and Wave Grotto segment parities
      are evaluated locally.
    - Round 2 (32.25 B/elem): reveal comparison binary shares `b ^ rB` (0.25 B)
      and Wave Beaver shares `hat_4` (32 B) simultaneously.
    - Local reconstruction: reconstruct `ltz`, `check`, `relu(x)`
      (via `w = rA * r_in`), and `lut`.
    - Round 3 (16 B/elem): one Beaver product.
    Total: 3 rounds, 56.25 B/elem (vs 64.25 B with separate Round 1 masks).
    """
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer
    from prix.fss.comparisons import _b2a_combine_jit
    from prix.fss.comparisons import get_fss_nbits

    f = int(cfg.encoder.precision_bits)
    if x.precision != f:
        if x.precision > f:
            x = x.trunc_pr(62, x.precision - f)
            x.precision = f
        else:
            x = x.clone()
            x.encode_(f)

    dealer = get_dealer()
    nbits = get_fss_nbits()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0
    shape = x.size()
    w_int = int(round(float(width) * (1 << f)))

    lut_jax = to_jax(lut, device=x.device, dtype=DATATYPE)
    size = int(lut_jax.shape[-1])
    J = int(round(np.log2(size)))
    j_depth = int(truncation)
    chunk = _lut_chunk(size)
    n_per = int(x.share.size)
    s_out = _lut_scale_bits(j_depth) if kind in _FIRST_ORDER_KINDS else 0

    if kind in _FIRST_ORDER_KINDS and cfg.encoder.lut_indexing == "sigma":
        if gate_mode != "relu_sub":
            raise ValueError(
                f"fss_gated_lut with lut_indexing='sigma' only supports "
                f"gate_mode='relu_sub', got {gate_mode!r}"
            )
        import prix.fss as _fss

        x_shift = x + float(width)
        x_shift_flat = x_shift.share.reshape(-1)
        x_high_sh = _fss.sigma_tr_trunc(x_shift, j_depth).share.reshape(-1)
        x_lsb_sh = x_shift_flat - (x_high_sh << jnp.int64(j_depth))
        (
            r_sh_lut,
            s_dpf_lut,
            cw_dpf_lut,
            bvr_sh_lut,
        ) = dealer.generate_wave_key(
            shape, J=J, j_depth=0, mode="bior_tr", device=x.device
        )
        (
            r_in_cmp_sh,
            s_init_cmp,
            cw_all_cmp,
            msb_r_cmp_sh,
            rA_cmp_sh,
            rB_cmp_sh,
            w_cmp_sh,
        ) = dealer.generate_dcf_key(
            shape, nbits=nbits, mode="ltz_abs_lt", device=x.device
        )
        h_cmp_r1 = comm.get().all_reduce(
            x.share + r_in_cmp_sh, op="sum", async_op=True
        )
        h_lut_r1 = comm.get().all_reduce(
            r_sh_lut - x_high_sh, op="sum", async_op=True
        )
        x_hat_cmp = h_cmp_r1.wait()
        x_open_lut = h_lut_r1.wait()
        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode

        if is_symbolic_mode():
            h_cmp_r2 = reveal_packed_bits(
                _MetaShare((2,) + shape, np.int64), async_op=True
            )
            h_lut_r2 = comm.get().all_reduce(
                _MetaShare((4, n_per), np.int64), op="sum", async_op=True
            )
            h_cmp_r2.wait()
            h_lut_r2.wait()
            relu_arr = Array.from_shares(
                _MetaShare(shape, np.int64),
                precision=f,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            check_arr = Array.from_shares(
                _MetaShare(shape, np.int64),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            lut_arr = _wave._lut_output(
                _MetaShare((n_per,), np.int64), s_out, shape, x.device
            )
            return relu_arr - lut_arr * check_arr
        b_both = fss_msb_eval_3way_jit(
            x_hat_cmp,
            w_int,
            s_init_cmp,
            cw_all_cmp,
            msb_r_cmp_sh,
            party_id,
            nbits,
        )
        hat_lut_sh = _wave._map_chunks(
            lambda xo, xl, sd, cw, b: _wave_bior_tr_r1_jit(
                xo, xl, sd, cw, lut_jax, b, party_id, J, j_depth, s_out
            ),
            n_per,
            chunk,
            [x_open_lut, x_lsb_sh, s_dpf_lut, cw_dpf_lut, bvr_sh_lut],
        )
        h_cmp_r2 = reveal_packed_bits(b_both ^ rB_cmp_sh, async_op=True)
        h_lut_r2 = comm.get().all_reduce(hat_lut_sh, op="sum", async_op=True)
        z_both = h_cmp_r2.wait()
        hat_lut = h_lut_r2.wait()
        ltz_sh, check_sh, neg_part_sh = _ltz_abs_lt_combine_jit(
            x.share, x_hat_cmp, rA_cmp_sh, w_cmp_sh, z_both, is_rank0
        )
        relu_arr = Array.from_shares(
            x.share - neg_part_sh,
            precision=f,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        check_arr = Array.from_shares(
            check_sh, precision=0, device=x.device, ptype=Ptype.arithmetic
        )
        lut_arr = _lut_final_shift(
            hat_lut, bvr_sh_lut, s_out, is_rank0, shape, x.device
        )
        return relu_arr - lut_arr * check_arr

    # Shared mask path: single Round-1 opening
    if gate_mode == "relu_sub":
        dcf_mode = "ltz_abs_lt"
    elif gate_mode == "lt_mul":
        dcf_mode = "ltz"
    elif gate_mode in ("sym_sigmoid", "sym_signed"):
        dcf_mode = "ltz_abs_lt_b2a"
    else:
        raise ValueError(f"Unsupported gate_mode {gate_mode!r}")

    wave_mode = "bior" if kind in _FIRST_ORDER_KINDS else "haar"
    raw_key = dealer.generate_gated_wave_key(
        shape,
        nbits=nbits,
        dcf_mode=dcf_mode,
        J=J,
        j_depths=(j_depth,),
        wave_mode=wave_mode,
        device=x.device,
    )
    dcf_outs, win_keys = _unpack_gated_wave_key(
        raw_key, dcf_mode, (j_depth,), wave_mode
    )

    r_in_cmp_sh = dcf_outs[0]
    x_hat_cmp = comm.get().all_reduce(x.share + r_in_cmp_sh, op="sum")

    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        cmp_bits_sh = shape if gate_mode == "lt_mul" else (2,) + shape
        lut_rows = 2 if (kind == "haar" or j_depth == 0) else 4
        h_cmp_r2 = reveal_packed_bits(
            _MetaShare(cmp_bits_sh, np.int64), async_op=True
        )
        h_lut_r2 = comm.get().all_reduce(
            _MetaShare((lut_rows, n_per), np.int64), op="sum", async_op=True
        )
        h_cmp_r2.wait()
        h_lut_r2.wait()
        if kind in _FIRST_ORDER_KINDS and j_depth > 0:
            lut_arr = _wave._lut_output(
                _MetaShare((n_per,), np.int64), s_out, shape, x.device
            )
        else:
            lut_arr = Array.from_shares(
                _MetaShare(shape, np.int64),
                precision=f,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
        if gate_mode == "relu_sub":
            relu_arr = Array.from_shares(
                _MetaShare(shape, np.int64),
                precision=f,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            check_arr = Array.from_shares(
                _MetaShare(shape, np.int64),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            return relu_arr - lut_arr * check_arr
        if gate_mode == "lt_mul":
            check_arr = Array.from_shares(
                _MetaShare(shape, np.int64),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            return lut_arr * check_arr
        ltz_arr = Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        check_arr = Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if gate_mode == "sym_sigmoid":
            limit = 1 - ltz_arr
            return limit + (lut_arr - limit) * check_arr
        tail = 1 - 2 * ltz_arr
        return tail + (lut_arr - tail) * check_arr

    if gate_mode == "lt_mul":
        x_open_lut = (-x_hat_cmp).reshape(-1)
        _, s_init_cmp, cw_all_cmp, msb_r_cmp_sh, rA_cmp_sh, rB_cmp_sh = dcf_outs
        b_cmp = fss_msb_eval_jit(
            x_hat_cmp - jnp.int64(w_int),
            s_init_cmp,
            cw_all_cmp,
            msb_r_cmp_sh,
            party_id,
            nbits,
        )
    else:
        x_open_lut = (-x_hat_cmp - jnp.int64(w_int)).reshape(-1)
        (
            s_init_cmp,
            cw_all_cmp,
            msb_r_cmp_sh,
            rA_cmp_sh,
            rB_cmp_sh,
        ) = dcf_outs[1:6]
        b_cmp = fss_msb_eval_3way_jit(
            x_hat_cmp,
            w_int,
            s_init_cmp,
            cw_all_cmp,
            msb_r_cmp_sh,
            party_id,
            nbits,
        )

    wkey = win_keys[0]
    if kind == "haar" or j_depth == 0:
        s_dpf_lut, cw_dpf_lut, bvr_sh_lut = wkey
        if kind in _FIRST_ORDER_KINDS:
            tbl_1d, _ = _bior_coeffs(lut_jax[0], lut_jax[1], 0, s_out, base_j=0)
        else:
            tbl_1d = lut_jax
        hat_lut_sh = _wave._map_chunks(
            lambda xo, s, cw, b: _wave_haar_r1_jit(
                xo, s, cw, tbl_1d, b, party_id, J, j_depth
            ),
            n_per,
            chunk,
            [x_open_lut, s_dpf_lut, cw_dpf_lut, bvr_sh_lut],
        )
    else:
        (
            r_lo_sh_lut,
            s_dpf_lut,
            cw_dpf_lut,
            s_dcf_lut,
            cw_dcf_lut,
            v_cw_dcf_lut,
            g_cw_dcf_lut,
            bvr_sh_lut,
        ) = wkey
        hat_lut_sh = _wave._map_chunks(
            lambda xo, rl, sp, cw, sd, cwd, vd, gd, b: _wave_bior_r1_jit(
                xo,
                rl,
                sp,
                cw,
                sd,
                cwd,
                vd,
                gd,
                lut_jax,
                b,
                party_id,
                J,
                j_depth,
                s_out,
            ),
            n_per,
            chunk,
            [
                x_open_lut,
                r_lo_sh_lut,
                s_dpf_lut,
                cw_dpf_lut,
                s_dcf_lut,
                cw_dcf_lut,
                v_cw_dcf_lut,
                g_cw_dcf_lut,
                bvr_sh_lut,
            ],
        )

    h_cmp_r2 = reveal_packed_bits(b_cmp ^ rB_cmp_sh, async_op=True)
    h_lut_r2 = comm.get().all_reduce(hat_lut_sh, op="sum", async_op=True)
    z_cmp = h_cmp_r2.wait()
    hat_lut = h_lut_r2.wait()

    if kind in _FIRST_ORDER_KINDS and j_depth > 0:
        lut_arr = _lut_final_shift(
            hat_lut, bvr_sh_lut, s_out, is_rank0, shape, x.device
        )
    else:
        y_sh = _wave_haar_r2_jit(hat_lut, bvr_sh_lut, is_rank0)
        lut_arr = Array.from_shares(
            y_sh.reshape(shape),
            precision=f,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    if gate_mode == "relu_sub":
        w_cmp_sh = dcf_outs[6]
        ltz_sh, check_sh, neg_part_sh = _ltz_abs_lt_combine_jit(
            x.share, x_hat_cmp, rA_cmp_sh, w_cmp_sh, z_cmp, is_rank0
        )
        relu_arr = Array.from_shares(
            x.share - neg_part_sh,
            precision=f,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        check_arr = Array.from_shares(
            check_sh, precision=0, device=x.device, ptype=Ptype.arithmetic
        )
        return relu_arr - lut_arr * check_arr

    if gate_mode == "lt_mul":
        check_sh = _b2a_combine_jit(rA_cmp_sh, z_cmp, is_rank0)
        check_arr = Array.from_shares(
            check_sh, precision=0, device=x.device, ptype=Ptype.arithmetic
        )
        return lut_arr * check_arr

    if gate_mode == "sym_sigmoid":
        both_sh = _b2a_combine_jit(rA_cmp_sh, z_cmp, is_rank0)
        ltz_arr = Array.from_shares(
            both_sh[0], precision=0, device=x.device, ptype=Ptype.arithmetic
        )
        check_arr = Array.from_shares(
            both_sh[1], precision=0, device=x.device, ptype=Ptype.arithmetic
        )
        limit = 1 - ltz_arr
        return limit + (lut_arr - limit) * check_arr

    if gate_mode == "sym_signed":
        both_sh = _b2a_combine_jit(rA_cmp_sh, z_cmp, is_rank0)
        ltz_arr = Array.from_shares(
            both_sh[0], precision=0, device=x.device, ptype=Ptype.arithmetic
        )
        check_arr = Array.from_shares(
            both_sh[1], precision=0, device=x.device, ptype=Ptype.arithmetic
        )
        tail = 1 - 2 * ltz_arr
        return tail + (lut_arr - tail) * check_arr


def fss_multi_lut_and_lt(
    x,
    xs,
    tables,
    truncation,
    cmp_thresholds,
    kind="bior",
    j_depths=None,
    all_unshifted: bool = False,
):
    """Coalesces Wave multi-window LUT and multi-threshold comparison."""
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer
    from prix.fss.comparisons import _b2a_combine_jit

    dealer = get_dealer()
    nbits = get_fss_nbits()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0

    thr_i64 = jnp.asarray(
        [int(round(float(t) * (1 << x.precision))) for t in cmp_thresholds],
        dtype=DATATYPE,
    )
    m = int(thr_i64.shape[0])

    if all_unshifted:
        tables_jax = to_jax(tables, device=x.device, dtype=DATATYPE)
        size = int(tables_jax.shape[-1])
        J = int(round(np.log2(size)))
        K = int(tables_jax.shape[0])
        j_depths_t = tuple(int(jk) for jk in j_depths)
        base_j = int(truncation)
        s_out = _lut_scale_bits(base_j) if kind in _FIRST_ORDER_KINDS else 0
        wave_mode = "bior" if kind in _FIRST_ORDER_KINDS else "haar"
        chunk = _lut_chunk(size)
        n_per = int(x.share.size)

        raw_key = dealer.generate_gated_wave_key(
            x.size(),
            nbits=nbits,
            dcf_mode=f"multi_{m}",
            J=J,
            j_depths=j_depths_t,
            wave_mode=wave_mode,
            device=x.device,
        )
        dcf_outs, win_keys = _unpack_gated_wave_key(
            raw_key, f"multi_{m}", j_depths_t, wave_mode
        )
        (
            r_in_cmp_sh,
            s_init_cmp,
            cw_all_cmp,
            msb_r_cmp_sh,
            rA_cmp_sh,
            rB_cmp_sh,
        ) = dcf_outs

        # Round 1: single collective opening
        x_hat_cmp = comm.get().all_reduce(x.share + r_in_cmp_sh, op="sum")

        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode

        if is_symbolic_mode():
            total_hat_elems = sum(
                (2 if (kind == "haar" or jk == 0) else 4) * n_per
                for jk in j_depths_t
            )
            h_cmp_r2 = reveal_packed_bits(
                _MetaShare((m,) + x.size(), np.int64), async_op=True
            )
            h_lut_r2 = comm.get().all_reduce(
                _MetaShare((total_hat_elems,), np.int64),
                op="sum",
                async_op=True,
            )
            h_cmp_r2.wait()
            h_lut_r2.wait()
            lt_arr = Array.from_shares(
                _MetaShare((m,) + x.size(), np.int64),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            y_sh = _MetaShare((K,) + x.size(), np.int64)
            if kind in _FIRST_ORDER_KINDS:
                f = int(cfg.encoder.precision_bits)
                defer = bool(getattr(cfg.encoder, "lut_defer_shift", False))
                ys_arr = Array.from_shares(
                    y_sh,
                    precision=f + s_out if defer else f,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                )
                if s_out > 0 and not defer:
                    ys_arr = ys_arr.trunc_pr(62, int(s_out))
                    ys_arr.precision = f
            else:
                ys_arr = Array.from_shares(
                    y_sh,
                    precision=int(cfg.encoder.precision_bits),
                    device=x.device,
                    ptype=Ptype.arithmetic,
                )
            return ys_arr, lt_arr
        x_open_lut = (-x_hat_cmp).reshape(-1)

        b_all = fss_msb_eval_multi_jit(
            x_hat_cmp,
            thr_i64,
            s_init_cmp,
            cw_all_cmp,
            msb_r_cmp_sh,
            party_id,
            nbits,
        )

        hat_sh_list = []
        for k in range(K):
            jk = j_depths_t[k]
            wkey = win_keys[k]
            if kind == "haar" or jk == 0:
                s_dpf_k, cw_dpf_k, bvr_sh_k = wkey
                if kind in _FIRST_ORDER_KINDS:
                    tbl_k, _ = _bior_coeffs(
                        tables_jax[k, 0],
                        tables_jax[k, 1],
                        0,
                        s_out,
                        base_j=base_j,
                    )
                else:
                    tbl_k = tables_jax[k]
                hat_k_sh = _wave._map_chunks(
                    lambda xo, s, cw, b, t=tbl_k, j_k=jk: _wave_haar_r1_jit(
                        xo, s, cw, t, b, party_id, J, j_k
                    ),
                    n_per,
                    chunk,
                    [x_open_lut, s_dpf_k, cw_dpf_k, bvr_sh_k],
                )
            else:
                (
                    r_lo_k,
                    s_dpf_k,
                    cw_dpf_k,
                    s_dcf_k,
                    cw_dcf_k,
                    v_cw_k,
                    g_cw_k,
                    bvr_sh_k,
                ) = wkey

                def _eval_k(
                    xo,
                    rl,
                    sp,
                    cw,
                    sd,
                    cwd,
                    vd,
                    gd,
                    b,
                    t=tables_jax[k],
                    j_k=jk,
                ):
                    return _wave_bior_r1_jit(
                        xo,
                        rl,
                        sp,
                        cw,
                        sd,
                        cwd,
                        vd,
                        gd,
                        t,
                        b,
                        party_id,
                        J,
                        j_k,
                        s_out,
                        base_j=base_j,
                    )

                hat_k_sh = _wave._map_chunks(
                    _eval_k,
                    n_per,
                    chunk,
                    [
                        x_open_lut,
                        r_lo_k,
                        s_dpf_k,
                        cw_dpf_k,
                        s_dcf_k,
                        cw_dcf_k,
                        v_cw_k,
                        g_cw_k,
                        bvr_sh_k,
                    ],
                )
            hat_sh_list.append(hat_k_sh)

        hat_all_sh = jnp.concatenate(
            [h.reshape(-1) for h in hat_sh_list], axis=0
        )

        h_cmp_r2 = reveal_packed_bits(b_all ^ rB_cmp_sh, async_op=True)
        h_lut_r2 = comm.get().all_reduce(hat_all_sh, op="sum", async_op=True)
        z_all = h_cmp_r2.wait()
        hat_all = h_lut_r2.wait()

        out_cmp_share = _b2a_combine_jit(rA_cmp_sh, z_all, is_rank0)
        lt_arr = Array.from_shares(
            out_cmp_share,
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

        offset = 0
        y_list = []
        for k in range(K):
            jk = j_depths_t[k]
            rows_k = 2 if (kind == "haar" or jk == 0) else 4
            hat_k = hat_all[offset : offset + rows_k * n_per].reshape(
                (rows_k, n_per)
            )
            offset += rows_k * n_per
            if kind == "haar" or jk == 0:
                y_k = _wave_haar_r2_jit(hat_k, win_keys[k][2], is_rank0)
            else:
                y_k = _wave_bior_r2_jit(hat_k, win_keys[k][7], is_rank0)
            y_list.append(y_k)

        y_raw_all = jnp.stack(y_list, axis=0).reshape((K,) + x.size())
        if kind in _FIRST_ORDER_KINDS:
            f = int(cfg.encoder.precision_bits)
            defer = bool(getattr(cfg.encoder, "lut_defer_shift", False))
            ys_arr = Array.from_shares(
                y_raw_all,
                precision=f + s_out if defer else f,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            if s_out > 0 and not defer:
                ys_arr = ys_arr.trunc_pr(62, int(s_out))
                ys_arr.precision = f
        else:
            ys_arr = Array.from_shares(
                y_raw_all,
                precision=int(cfg.encoder.precision_bits),
                device=x.device,
                ptype=Ptype.arithmetic,
            )
        return ys_arr, lt_arr
    (
        r_in_cmp_sh,
        s_init_cmp,
        cw_all_cmp,
        msb_r_cmp_sh,
        rA_cmp_sh,
        rB_cmp_sh,
    ) = dealer.generate_dcf_key(
        x.size(), nbits=nbits, mode=f"multi_{m}", device=x.device
    )

    tables_jax = to_jax(tables, device=xs.device, dtype=DATATYPE)
    size = int(tables_jax.shape[-1])
    J = int(round(np.log2(size)))
    j_depth = int(truncation)
    shape_xs = xs.size()
    K = int(tables_jax.shape[0])
    xs_flat = xs.share.reshape(-1)
    n_per = int(xs_flat.size) // K
    chunk = _lut_chunk(size)
    s_out = _lut_scale_bits(j_depth) if kind in _FIRST_ORDER_KINDS else 0

    if kind in _FIRST_ORDER_KINDS:
        if cfg.encoder.lut_indexing == "sigma":
            import prix.fss as _fss

            x_high_sh = _fss.sigma_tr_trunc(xs, j_depth).share.reshape(-1)
            x_lsb_sh = xs_flat - (x_high_sh << jnp.int64(j_depth))
            (
                r_sh_lut,
                s_dpf_lut,
                cw_dpf_lut,
                bvr_sh_lut,
            ) = dealer.generate_wave_key(
                shape_xs, J=J, j_depth=0, mode="bior_tr", device=xs.device
            )
            wave_r1_input = r_sh_lut - x_high_sh
        else:
            (
                r_sh_lut,
                r_lo_sh_lut,
                s_dpf_lut,
                cw_dpf_lut,
                s_dcf_lut,
                cw_dcf_lut,
                v_cw_dcf_lut,
                g_cw_dcf_lut,
                bvr_sh_lut,
            ) = dealer.generate_wave_key(
                shape_xs, J=J, j_depth=j_depth, mode="bior", device=xs.device
            )
            wave_r1_input = r_sh_lut - xs_flat
    else:
        x_h_flat = xs_flat
        (
            r_sh_lut,
            s_dpf_lut,
            cw_dpf_lut,
            bvr_sh_lut,
        ) = dealer.generate_wave_key(
            shape_xs, J=J, j_depth=j_depth, mode="haar", device=xs.device
        )
        wave_r1_input = r_sh_lut - x_h_flat

    h_cmp_r1 = comm.get().all_reduce(
        x.share + r_in_cmp_sh, op="sum", async_op=True
    )
    h_lut_r1 = comm.get().all_reduce(wave_r1_input, op="sum", async_op=True)
    x_hat_cmp = h_cmp_r1.wait()
    x_open_lut = h_lut_r1.wait()

    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        lut_rows = 4 if kind in _FIRST_ORDER_KINDS else 2
        h_cmp_r2 = reveal_packed_bits(
            _MetaShare((m,) + x.size(), np.int64), async_op=True
        )
        h_lut_r2 = comm.get().all_reduce(
            _MetaShare((lut_rows, int(xs_flat.size)), np.int64),
            op="sum",
            async_op=True,
        )
        h_cmp_r2.wait()
        h_lut_r2.wait()
        lt_arr = Array.from_shares(
            _MetaShare((m,) + x.size(), np.int64),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if kind in _FIRST_ORDER_KINDS:
            ys_arr = _wave._lut_output(
                _MetaShare((int(xs_flat.size),), np.int64),
                s_out,
                shape_xs,
                xs.device,
            )
        else:
            ys_arr = Array.from_shares(
                _MetaShare(shape_xs, np.int64),
                precision=cfg.encoder.precision_bits,
                device=xs.device,
                ptype=Ptype.arithmetic,
            )
        return ys_arr, lt_arr

    b_all = fss_msb_eval_multi_jit(
        x_hat_cmp,
        thr_i64,
        s_init_cmp,
        cw_all_cmp,
        msb_r_cmp_sh,
        party_id,
        nbits,
    )

    def _eval_windows(fn_r1, per_elem):
        if K == 1:
            return _wave._map_chunks(
                lambda *args: fn_r1(*args, tables_jax[0]),
                n_per,
                chunk,
                per_elem,
            )
        if int(xs_flat.size) <= chunk:
            return fn_r1(*per_elem, tables_jax)
        outs = []
        for k in range(K):
            sl = [a[..., k * n_per : (k + 1) * n_per] for a in per_elem]
            outs.append(
                _wave._map_chunks(
                    lambda *args, tbl=tables_jax[k]: fn_r1(*args, tbl),
                    n_per,
                    chunk,
                    sl,
                )
            )
        return jnp.concatenate(outs, axis=-1)

    if kind in _FIRST_ORDER_KINDS:
        if cfg.encoder.lut_indexing == "sigma":
            hat_lut_sh = _eval_windows(
                lambda xo, xl, sd, cw, b, tbl: _wave_bior_tr_r1_jit(
                    xo, xl, sd, cw, tbl, b, party_id, J, j_depth, s_out
                ),
                [x_open_lut, x_lsb_sh, s_dpf_lut, cw_dpf_lut, bvr_sh_lut],
            )
        else:

            def _eval_bior(xo, rl, sp, cw, sd, cwd, vd, gd, b, tbl):
                return _wave_bior_r1_jit(
                    xo,
                    rl,
                    sp,
                    cw,
                    sd,
                    cwd,
                    vd,
                    gd,
                    tbl,
                    b,
                    party_id,
                    J,
                    j_depth,
                    s_out,
                )

            hat_lut_sh = _eval_windows(
                _eval_bior,
                [
                    x_open_lut,
                    r_lo_sh_lut,
                    s_dpf_lut,
                    cw_dpf_lut,
                    s_dcf_lut,
                    cw_dcf_lut,
                    v_cw_dcf_lut,
                    g_cw_dcf_lut,
                    bvr_sh_lut,
                ],
            )
    else:
        hat_lut_sh = _eval_windows(
            lambda xo, s, cw, b, tbl: _wave_haar_r1_jit(
                xo, s, cw, tbl, b, party_id, J, j_depth
            ),
            [x_open_lut, s_dpf_lut, cw_dpf_lut, bvr_sh_lut],
        )

    h_cmp_r2 = reveal_packed_bits(b_all ^ rB_cmp_sh, async_op=True)
    h_lut_r2 = comm.get().all_reduce(hat_lut_sh, op="sum", async_op=True)
    z_all = h_cmp_r2.wait()
    hat_lut = h_lut_r2.wait()

    out_cmp_share = _b2a_combine_jit(rA_cmp_sh, z_all, is_rank0)
    lt_arr = Array.from_shares(
        out_cmp_share,
        precision=0,
        device=x.device,
        ptype=Ptype.arithmetic,
    )
    if kind in _FIRST_ORDER_KINDS:
        ys_arr = _lut_final_shift(
            hat_lut, bvr_sh_lut, s_out, is_rank0, shape_xs, xs.device
        )
    else:
        y_sh = _wave_haar_r2_jit(hat_lut, bvr_sh_lut, is_rank0)
        ys_arr = Array.from_shares(
            y_sh.reshape(shape_xs),
            precision=cfg.encoder.precision_bits,
            device=xs.device,
            ptype=Ptype.arithmetic,
        )
    return ys_arr, lt_arr
