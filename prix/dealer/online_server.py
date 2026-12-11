#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Online dealer helper server (`OnlineDealerServer`)."""

import logging

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.config import cfg
from prix.dealer.base import _check_trig_period
from prix.dealer.base import _seed
from prix.dealer.base import _seed_shape
from prix.dealer.base import check_prg_security
from prix.dealer.base import pop_fusefss_mask_slice
from prix.dealer.base import resolve_wview
from prix.encoder import DATATYPE
from prix.random import PRNGGenerator
from prix.random import fresh_seed
from prix.random import generate_kbit_random_tensor
from prix.random import generate_random_ring_element
from prix.random import seed_to_key
from prix.ring import _eval_ring_op


class OnlineDealerServer:
    """Dedicated online dealer process (`cfg.mpc.dealer = 'online'`)."""

    _ALLOWED_RPC_METHODS = frozenset(
        {
            "additive",
            "square",
            "binary",
            "b2a",
            "one_hot",
            "step",
            "step_sum",
            "prob_trunc",
            "trig_triple",
            "weight_mask",
            "masked_linear",
            "square_and_masked_linear",
            "square_and_mul",
            "dcf_key",
            "radix4_max_key",
            "wave_key",
            "wave_full_key",
            "gated_wave_key",
            "spline_key",
            "grotto_key",
            "fusefss_key",
            "fusefss_mask",
            "fusefss_chunk",
            "sigma_tr_key",
            "dpf_embed_key",
            "custom",
        }
    )

    def __init__(self):
        self.dealer_group = comm.get().dealer_group
        # weight id -> b (the dealer never receives the weights)
        self._weight_masks = {}
        self._pending_fusefss_r = []
        self._local_gen = PRNGGenerator(seed=seed_to_key(fresh_seed()))
        self._setup_generators()
        logging.info("OnlineDealerServer Initialized")

        try:
            while True:
                message = comm.get().recv_obj(0, self.dealer_group)
                if message == "terminate":
                    logging.info("OnlineDealerServer shutting down.")
                    return

                function = message["function"]
                if function not in self._ALLOWED_RPC_METHODS:
                    raise ValueError(
                        f"Disallowed dealer RPC method: {function!r}"
                    )
                args = message["args"]
                kwargs = message["kwargs"]

                result = getattr(self, function)(*args, **kwargs)
                comm.get().send(result, 0)
        except Exception as err:
            logging.error(
                f"Encountered error. OnlineDealerServer shutting down: {err}"
            )
            raise

    def _setup_generators(self):
        ws = comm.get().get_world_size()
        self.generators = []
        for i in range(ws):
            key = seed_to_key(
                fresh_seed()
            )  # 128-bit seed shared only with party i
            comm.get().send(jnp.asarray(key.view(np.int64)), i)
            self.generators.append(PRNGGenerator(seed=key))
        self._prg_handshake(ws)

    def _prg_handshake(self, ws):
        """Adopt parties' resolved PRG tags and refuse insecure PRGs."""
        from prix import random as _rnd
        from prix.fss import resolve_fss_prg_tag

        profiles = [comm.get().recv_obj(i) for i in range(ws)]
        err = None
        ref = profiles[0]
        if any(
            p.get("prng") != ref.get("prng")
            or p.get("fss_prg") != ref.get("fss_prg")
            for p in profiles
        ):
            err = f"parties resolved different PRGs: {profiles}"
        else:
            try:
                for kind, resolve, raw in (
                    (
                        "prng",
                        _rnd.resolve_prng_tag,
                        getattr(cfg.mpc, "prng", "auto"),
                    ),
                    (
                        "fss_prg",
                        resolve_fss_prg_tag,
                        getattr(cfg.mpc, "fss_prg", "auto"),
                    ),
                ):
                    if str(raw).strip().lower() == "auto":
                        _rnd.set_agreed_tag(kind, ref[kind])
                    mine = resolve()
                    if mine != ref[kind]:
                        raise RuntimeError(
                            f"cfg.mpc.{kind}: the dealer resolved {mine!r}, "
                            f"the parties {ref[kind]!r}"
                        )
                check_prg_security()
                from prix.dealer.bundle_replay import config_hash
                from prix.runtime.jit import sync_prng_mode

                sync_prng_mode()

                if ref.get("config_hash") != config_hash():
                    logging.warning(
                        "OnlineDealerServer: the parties' configuration hash "
                        "differs from the dealer's"
                    )
            except (
                Exception
            ) as e:  # report to the parties instead of leaving them blocked
                err = str(e)
        for i in range(ws):
            comm.get().send_obj("ok" if err is None else err, i)
        if err is not None:
            raise RuntimeError(f"OnlineDealerServer: {err}")

    def _get_additive_prss(self, size, remove_rank=False):
        gens = self.generators[1:] if remove_rank else self.generators
        result = None
        for idx, g in enumerate(gens):
            elem = generate_random_ring_element(size, generator=g)
            result = elem if idx == 0 else result + elem
        return result

    def _get_binary_prss(self, size, bitlength=None, remove_rank=False):
        gens = self.generators[1:] if remove_rank else self.generators
        result = None
        for idx, g in enumerate(gens):
            elem = generate_kbit_random_tensor(
                size, bitlength=bitlength, generator=g
            )
            result = elem if idx == 0 else result ^ elem
        return result

    def _draw_kbit(self, size, exp):
        exp_i = int(exp)
        if exp_i <= 0:
            return jnp.zeros(size, dtype=DATATYPE)
        if exp_i >= 64:
            return generate_random_ring_element(size, generator=self._local_gen)
        raw = generate_random_ring_element(size, generator=self._local_gen)
        return (raw.view(jnp.uint64) & jnp.uint64((1 << exp_i) - 1)).astype(
            DATATYPE
        )

    def custom(self, name, args, kwargs):
        """Dispatch a user-registered custom correlation."""
        from prix.dealer.registry import execute_server_custom

        return execute_server_custom(self, name, args, kwargs)

    def additive(self, size0, size1, op, *args, **kwargs):
        """Generate party 0's share of an arithmetic Beaver triple."""
        a = self._get_additive_prss(size0)
        b = self._get_additive_prss(size1)
        c = _eval_ring_op(op, a, b, *args, **kwargs)
        return c - self._get_additive_prss(c.shape, remove_rank=True)

    def square(self, size):
        """Generate party 0's share of a Beaver square tuple."""
        r = self._get_additive_prss(size)
        r2 = r * r
        return r2 - self._get_additive_prss(size, remove_rank=True)

    def square_and_mul(self, size0, size1):
        """Generate party 0's shares `(r^2_0, (r * b)_0)` sharing mask `r`."""
        r = self._get_additive_prss(tuple(size0))
        b = self._get_additive_prss(tuple(size1))
        r2 = r * r
        c = r * b
        return (
            r2 - self._get_additive_prss(r2.shape, remove_rank=True),
            c - self._get_additive_prss(c.shape, remove_rank=True),
        )

    def binary(self, size0, size1):
        """Generate party 0's share of a binary Beaver triple."""
        a = self._get_binary_prss(size0)
        b = self._get_binary_prss(size1)
        c = a & b
        return c ^ self._get_binary_prss(c.shape, remove_rank=True)

    def b2a(self, size):
        """Generate party 0's arithmetic share for B2A conversion."""
        rB = self._get_binary_prss(size, bitlength=1)
        return rB - self._get_additive_prss(size, remove_rank=True)

    def one_hot(self, tensor_size, lut_size):
        """Generate party 0's share of one-hot encoded `r mod lut_size`."""
        import ctypes

        from prix.random import prng_tag
        from prix.random import stream_np
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled

        lut_sz = int(lut_size)
        shape = tuple(tensor_size)
        n_elem = int(np.prod(shape)) if len(shape) > 0 else 1
        if n_elem == 0:
            return jnp.zeros((0, lut_sz), dtype=DATATYPE)
        tag = prng_tag()
        ws = len(self.generators)
        if (
            tag == "aes128-ni"
            and ws >= 2
            and lut_sz >= 1
            and step_c_enabled()
            and (lib := _get_aes_lib())
        ):
            r_gens = [gen.next_offset(n_elem) for gen in self.generators]
            oh_gens = [
                gen.next_offset(n_elem * lut_sz) for gen in self.generators[1:]
            ]
            keys = np.ascontiguousarray(
                np.concatenate([k for k, _ in r_gens]), dtype=np.uint64
            )
            r_offs = np.asarray([int(o) for _, o in r_gens], dtype=np.uint64)
            oh_offs = np.asarray([int(o) for _, o in oh_gens], dtype=np.uint64)
            out = np.empty((n_elem, lut_sz), dtype=np.int64)
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            rc = lib.prix_one_hot_dealer_aes(
                keys.ctypes.data_as(u64_p),
                r_offs.ctypes.data_as(u64_p),
                oh_offs.ctypes.data_as(u64_p),
                ctypes.c_size_t(ws),
                ctypes.c_size_t(n_elem),
                ctypes.c_size_t(lut_sz),
                out.ctypes.data_as(i64_p),
            )
            check_aes_rc(rc, "prix_one_hot_dealer_aes")
            out.setflags(write=False)
            return out

        r = self._get_additive_prss(tensor_size)
        r_np = np.asarray(r, dtype=np.int64).reshape(-1)
        if (lut_sz & (lut_sz - 1)) == 0:
            r_clear = r_np & np.int64(lut_sz - 1)
        else:
            r_clear = np.mod(r_np, np.int64(lut_sz))
        prss_gens = [
            gen.next_offset(n_elem * lut_sz) for gen in self.generators[1:]
        ]
        chunk_rows = max(1, (1 << 22) // max(1, lut_sz))
        out = np.empty((n_elem, lut_sz), dtype=np.int64)
        for row0 in range(0, n_elem, chunk_rows):
            rows = min(chunk_rows, n_elem - row0)
            sub = out[row0 : row0 + rows]
            sub.fill(0)
            word_off = np.uint64(row0 * lut_sz)
            with np.errstate(over="ignore"):
                for key, off0 in prss_gens:
                    sub -= stream_np(
                        tag, key, off0 + word_off, (rows, lut_sz)
                    ).view(np.int64)
                sub[np.arange(rows), r_clear[row0 : row0 + rows]] += 1
        out.setflags(write=False)
        return out

    def step(self, size, kind, nbits, chunk_bits=0, mode="cmp", f2_monos=True):
        """Generate party 0's share of Step comparison / ARS material."""
        from prix.random import aes128_ctr_soa_np
        from prix.random import prng_tag
        from prix.random import stream_np
        from prix.step import kernels as step_kernels

        n = int(size[0])
        lay = step_kernels.resolve_layout(
            kind, int(nbits), int(chunk_bits), f2_monos=bool(f2_monos)
        )
        k_masks, _ = step_kernels.mode_k_and_neg(mode)
        m_shape = (n,) if mode in ("cmp", "relu", "ars") else (k_masks, n)

        r = self._get_additive_prss((n,))
        m = self._get_binary_prss(m_shape)

        width = step_kernels.block_width(lay, mode)
        n_xor = step_kernels.block_xor_words(lay, mode)
        tag = prng_tag()
        prss_gens = [gen.next_offset(n * width) for gen in self.generators[1:]]
        if n == 0:
            return jnp.zeros((width, 0), dtype=DATATYPE)
        chunk_rows = max(1, (1 << 22) // max(1, width))
        out = np.empty((width, n), dtype=np.int64)
        for row0 in range(0, n, chunk_rows):
            rows = min(chunk_rows, n - row0)
            r_sl = r[row0 : row0 + rows]
            m_sl = (
                m[row0 : row0 + rows]
                if m.ndim == 1
                else m[:, row0 : row0 + rows]
            )
            out[:, row0 : row0 + rows] = np.asarray(
                step_kernels.dealer_material(r_sl, m_sl, lay, mode),
                dtype=np.int64,
            )
            with np.errstate(over="ignore"):
                for key, off0 in prss_gens:
                    if tag == "aes128-ni":
                        blk = aes128_ctr_soa_np(
                            key, off0, n, row0, width, rows
                        ).view(np.int64)
                        if n_xor:
                            out[:n_xor, row0 : row0 + rows] ^= blk[:n_xor]
                        if n_xor < width:
                            out[n_xor:, row0 : row0 + rows] -= blk[n_xor:]
                    else:
                        for w in range(width):
                            w_off = off0 + np.uint64(w * n + row0)
                            s_row = stream_np(tag, key, w_off, (rows,)).view(
                                np.int64
                            )
                            if w < n_xor:
                                out[w, row0 : row0 + rows] ^= s_row
                            else:
                                out[w, row0 : row0 + rows] -= s_row
        return jnp.asarray(out)

    def step_sum(self, size, kind, nbits, chunk_bits=0, mode="cmp"):
        """Generate party 0's share of weighted-sum Step correlation blocks."""
        import ctypes

        from prix.random import aes128_ctr_soa_np
        from prix.random import prng_tag
        from prix.random import stream_np
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled
        from prix.step import sum_kernels

        n = int(size[0]) if isinstance(size, (tuple, list)) else int(size)
        lay = sum_kernels.resolve_sum_layout(
            int(nbits), int(chunk_bits), kind=kind, mode=str(mode)
        )
        k_masks, with_neg = sum_kernels.mode_k_and_neg(mode)
        width = sum_kernels.block_width(lay, mode)
        if n == 0:
            return jnp.zeros((width, 0), dtype=DATATYPE)
        tag = prng_tag()
        packed_n = sum_kernels.rho_packed_len(lay, n)
        n_rho = packed_n * k_masks * lay.rho_words
        ws = len(self.generators)
        if (
            tag == "aes128-ni"
            and ws >= 2
            and step_c_enabled()
            and sum_kernels._sum_layout_c_compatible(lay, dealer=True)
            and (lib := _get_aes_lib())
        ):
            r_gens = [gen.next_offset(n) for gen in self.generators]
            rho_gens = [gen.next_offset(n_rho) for gen in self.generators]
            blk_gens = [
                gen.next_offset(n * width) for gen in self.generators[1:]
            ]
            keys = np.ascontiguousarray(
                np.concatenate([k for k, _ in r_gens]), dtype=np.uint64
            )
            r_offs = np.asarray([int(o) for _, o in r_gens], dtype=np.uint64)
            rho_offs = np.asarray(
                [int(o) for _, o in rho_gens], dtype=np.uint64
            )
            blk_offs = np.asarray(
                [int(o) for _, o in blk_gens], dtype=np.uint64
            )
            meta = sum_kernels._sum_layout_meta_np(lay)
            out = np.empty((width, n), dtype=np.int64)
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            rc = lib.prix_step_sum_dealer_aes(
                keys.ctypes.data_as(u64_p),
                r_offs.ctypes.data_as(u64_p),
                rho_offs.ctypes.data_as(u64_p),
                blk_offs.ctypes.data_as(u64_p),
                ctypes.c_size_t(ws),
                ctypes.c_size_t(n),
                ctypes.c_size_t(k_masks),
                ctypes.c_int(int(with_neg)),
                meta.ctypes.data_as(i64_p),
                ctypes.c_size_t(meta.shape[0]),
                out.ctypes.data_as(i64_p),
            )
            check_aes_rc(rc, "prix_step_sum_dealer_aes")
            out.setflags(write=False)
            return out

        r = self._get_additive_prss((n,))
        rho_acc = np.zeros((k_masks, len(lay.l_ks), n), dtype=np.uint64)
        with np.errstate(over="ignore"):
            for gen in self.generators:
                key, off0 = gen.next_offset(n_rho)
                raw = (
                    stream_np(
                        tag, key, off0, (k_masks, lay.rho_words, packed_n)
                    ).view(np.int64)
                    if n_rho > 0
                    else np.zeros((k_masks, lay.rho_words, 0), dtype=np.int64)
                )
                rho_acc += sum_kernels.unpack_rho_np(raw, lay, n=n)
        slot_masks = np.asarray(
            [(1 << lk) - 1 for lk in lay.l_ks], dtype=np.uint64
        )
        rho_slots = rho_acc & slot_masks[None, :, None]
        prss_gens = [gen.next_offset(n * width) for gen in self.generators[1:]]
        chunk_rows = max(1, (1 << 22) // max(1, width))
        out = np.empty((width, n), dtype=np.int64)
        cdf_w = lay.cdf_words
        for row0 in range(0, n, chunk_rows):
            rows = min(chunk_rows, n - row0)
            r_sl = r[row0 : row0 + rows]
            rho_sl_slots = jnp.asarray(rho_slots[:, :, row0 : row0 + rows])
            plane0_j, arith_j = sum_kernels.dealer_material_parts_from_slots(
                r_sl, rho_sl_slots, lay, mode
            )
            plane0_np = np.asarray(plane0_j, dtype=np.uint64)
            arith_part = np.array(arith_j, dtype=np.int64, copy=True)
            cdf_part = np.zeros((cdf_w, rows), dtype=np.uint64)
            for b, off_b in enumerate(lay.block_plane_offsets):
                cdf_part[off_b] = plane0_np[b]
            with np.errstate(over="ignore"):
                for key, off0 in prss_gens:
                    if tag == "aes128-ni":
                        blk = aes128_ctr_soa_np(key, off0, n, row0, width, rows)
                        cdf_blk = blk[:cdf_w]
                        arith_blk = blk[cdf_w:]
                    else:
                        cdf_blk = np.empty((cdf_w, rows), dtype=np.uint64)
                        for w in range(cdf_w):
                            cdf_blk[w] = stream_np(
                                tag,
                                key,
                                off0 + np.uint64(w * n + row0),
                                (rows,),
                            )
                        arith_blk = np.empty(
                            (width - cdf_w, rows), dtype=np.uint64
                        )
                        for w in range(cdf_w, width):
                            arith_blk[w - cdf_w] = stream_np(
                                tag,
                                key,
                                off0 + np.uint64(w * n + row0),
                                (rows,),
                            )
                    cdf_part = sum_kernels.sub_blocks_mod2l_np(
                        cdf_part, cdf_blk, lay
                    )
                    arith_part -= arith_blk.view(np.int64)
            out[:cdf_w, row0 : row0 + rows] = cdf_part.view(np.int64)
            out[cdf_w:, row0 : row0 + rows] = arith_part
        out.setflags(write=False)
        return out

    def prob_trunc(self, size, l_bits, m):
        """Generate party 0's shares `(r_0, rp_0, b_0)` for prob truncation."""
        r = self._draw_kbit(size, int(l_bits) - int(m))
        r_p = self._draw_kbit(size, int(m))
        b = self._draw_kbit(size, 1)
        r0 = r - self._get_additive_prss(size, remove_rank=True)
        rp0 = r_p - self._get_additive_prss(size, remove_rank=True)
        b0 = b - self._get_additive_prss(size, remove_rank=True)
        return (r0, rp0, b0)

    def trig_triple(self, size, period, terms, prec):
        """Generate party 0's shares `(t_0, u_0, v_0)` of trig triple."""
        from prix.dealer.kernels import _trig_harmonics_f32

        scale = 1 << int(prec)
        period_scaled = int(round(float(period) * scale))
        _check_trig_period(period_scaled)
        t = generate_random_ring_element(size, generator=self._local_gen)
        t_mod = (t & jnp.int64(period_scaled - 1)).astype(
            jnp.float32
        ) / jnp.float32(scale)
        theta = t_mod * jnp.float32(2.0 * np.pi / float(period))
        sin_h, cos_h = _trig_harmonics_f32(theta, int(terms))
        u = jnp.round(sin_h * jnp.float32(scale)).astype(DATATYPE)
        v = jnp.round(cos_h * jnp.float32(scale)).astype(DATATYPE)
        uv_shape = (int(terms),) + tuple(size)
        t0 = t - self._get_additive_prss(size, remove_rank=True)
        u0 = u - self._get_additive_prss(uv_shape, remove_rank=True)
        v0 = v - self._get_additive_prss(uv_shape, remove_rank=True)
        return (t0, u0, v0)

    def weight_mask(self, wid, shape):
        """Record the sum of parties' mask shares for static weight `wid`."""
        # Every party draws its share of b from its own stream; the dealer knows
        # their sum.
        self._weight_masks[str(wid)] = self._get_additive_prss(tuple(shape))
        return jnp.zeros((), dtype=DATATYPE)

    def masked_linear(self, size0, op, wid, chain, *args, **kwargs):
        """Generate party 0's share of `op(a, view(b))` for weight `wid`."""
        a = self._get_additive_prss(tuple(size0))
        b = resolve_wview(wid, chain, lambda w: self._weight_masks[str(w)])
        c = _eval_ring_op(op, a, b, *args, **kwargs)
        return c - self._get_additive_prss(c.shape, remove_rank=True)

    def square_and_masked_linear(self, size0, wid, chain):
        """Generate party 0's shares `(r^2_0, (r * view(b))_0)` for mask `r`."""
        r = self._get_additive_prss(tuple(size0))
        b = resolve_wview(wid, chain, lambda w: self._weight_masks[str(w)])
        r2 = r * r
        c = r * b
        return (
            r2 - self._get_additive_prss(r2.shape, remove_rank=True),
            c - self._get_additive_prss(c.shape, remove_rank=True),
        )

    def dcf_key(self, shape, nbits, mode):
        """Generate DPF comparison CWs and party 0/1 key material."""
        from prix.fss import dpf_gen_jit

        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        nbits_i = int(nbits)
        mode_s = str(mode)

        r_in = self._get_additive_prss(shape)
        s0_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[0]
        )
        s1_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[1]
        )
        k0_0 = _seed(s0_raw)
        k1_0 = _seed(s1_raw)

        neg_r_u = jax.lax.bitcast_convert_type(-r_in.reshape(-1), jnp.uint64)
        low_mask = (
            (jnp.uint64(1) << jnp.uint64(nbits_i)) - jnp.uint64(1)
            if nbits_i < 64
            else ~jnp.uint64(0)
        )
        alpha = neg_r_u & low_mask
        msb_r = ((neg_r_u >> jnp.uint64(nbits_i)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        _ = generate_kbit_random_tensor(
            (n,), bitlength=1, generator=self.generators[0]
        )
        msb_1 = generate_kbit_random_tensor(
            (n,), bitlength=1, generator=self.generators[1]
        )
        msb_0 = msb_r ^ msb_1

        cw_all = dpf_gen_jit(alpha, k0_0, k1_0, nbits_i, True)
        cw_i64 = jax.lax.bitcast_convert_type(cw_all, DATATYPE)
        comm.get().send(cw_i64, 1)

        b2a_shape = (
            ((int(mode_s.split("_")[1]),) + shape)
            if mode_s.startswith("multi_")
            else (
                ((2,) + shape)
                if mode_s in ("ltz_abs_lt", "ltz_abs_lt_b2a")
                else shape
            )
        )
        rB = self._get_binary_prss(b2a_shape, bitlength=1)
        rA_0 = rB - self._get_additive_prss(b2a_shape, remove_rank=True)
        if mode_s in ("relu", "ltz_abs_lt"):
            r0 = rB[0] if mode_s == "ltz_abs_lt" else rB
            w_0 = r0 * r_in - self._get_additive_prss(shape, remove_rank=True)
            return (cw_i64, msb_0, rA_0, w_0)
        return (cw_i64, msb_0, rA_0)

    def radix4_max_key(self, shape, nbits):
        """Generate 4-way FSS max keys and one-hot mask tables on the dealer."""
        from prix.fss import _radix4_e7_re7_jit
        from prix.fss import dpf_gen_jit

        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        nbits_i = int(nbits)

        r_in = self._get_additive_prss((3,) + shape).reshape(3, n)
        s0_raw = generate_random_ring_element(
            _seed_shape(6 * n), generator=self.generators[0]
        )
        s1_raw = generate_random_ring_element(
            _seed_shape(6 * n), generator=self.generators[1]
        )
        k0_0 = _seed(s0_raw)
        k1_0 = _seed(s1_raw)

        r6 = jnp.concatenate(
            [
                r_in[0],
                r_in[1],
                r_in[2],
                r_in[0] - r_in[1],
                r_in[0] - r_in[2],
                r_in[1] - r_in[2],
            ],
            axis=0,
        )
        neg_r6_u = jax.lax.bitcast_convert_type(-r6, jnp.uint64)
        low_mask = (
            (jnp.uint64(1) << jnp.uint64(nbits_i)) - jnp.uint64(1)
            if nbits_i < 64
            else ~jnp.uint64(0)
        )
        alpha = neg_r6_u & low_mask
        msb_r = (
            ((neg_r6_u >> jnp.uint64(nbits_i)) & jnp.uint64(1)).astype(DATATYPE)
            if nbits_i < 64
            else jnp.zeros((6 * n,), dtype=DATATYPE)
        )
        _ = generate_kbit_random_tensor(
            (6 * n,), bitlength=1, generator=self.generators[0]
        )
        msb_1 = generate_kbit_random_tensor(
            (6 * n,), bitlength=1, generator=self.generators[1]
        )
        msb_0 = msb_r ^ msb_1

        cw_all = dpf_gen_jit(alpha, k0_0, k1_0, nbits_i, True)
        cw_i64 = jax.lax.bitcast_convert_type(cw_all, DATATYPE)
        comm.get().send(cw_i64, 1)

        rB = self._get_binary_prss((6 * n,), bitlength=1)
        e7_full, re7_full = _radix4_e7_re7_jit(rB, r_in)
        e7_0 = e7_full - self._get_additive_prss((3, 7, n), remove_rank=True)
        re7_0 = re7_full - self._get_additive_prss((3, 7, n), remove_rank=True)
        return (cw_i64, msb_0, e7_0, re7_0)

    def wave_key(self, shape, J, j_depth, mode):
        """Generate Wave DPF/DCF keys and Beaver tuple shares."""
        from prix.fss import dcf_gen_arith_jit
        from prix.fss import dpf_gen_jit

        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        J_i = int(J)
        mode_s = str(mode)
        j_i = 0 if mode_s == "bior_tr" else int(j_depth)

        r_in = self._get_additive_prss((n,))
        r_u = jax.lax.bitcast_convert_type(r_in, jnp.uint64)
        s0_dpf_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[0]
        )
        s1_dpf_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[1]
        )
        k0_dpf = _seed(s0_dpf_raw)
        k1_dpf = _seed(s1_dpf_raw)

        two_J_mask = jnp.uint64((1 << J_i) - 1)
        two_j_mask = jnp.uint64((1 << j_i) - 1) if j_i > 0 else jnp.uint64(0)
        r_J = (r_u >> jnp.uint64(j_i)) & two_J_mask
        if j_i > 0:
            r_lo = r_u & two_j_mask
            alpha_lo = two_j_mask - r_lo
            alpha_full = (r_J << jnp.uint64(j_i)) | alpha_lo
        else:
            r_lo = jnp.zeros_like(r_u)
            alpha_lo = jnp.zeros_like(r_u)
            alpha_full = r_J

        cw_dpf = dpf_gen_jit(alpha_full, k0_dpf, k1_dpf, J_i + j_i)
        cw_dpf_i64 = jax.lax.bitcast_convert_type(cw_dpf, DATATYPE)

        if mode_s in ("haar", "bior_tr"):
            comm.get().send(cw_dpf_i64, 1)
            if mode_s == "haar":
                U = generate_random_ring_element(
                    (n,), generator=self._local_gen
                )
                IP = generate_random_ring_element(
                    (n,), generator=self._local_gen
                )
                C = U * IP
                bvr_plain = jnp.stack([U, IP, C], axis=0)
                bvr_0 = bvr_plain - self._get_additive_prss(
                    (3, n), remove_rank=True
                )
            else:
                U = generate_random_ring_element(
                    (n,), generator=self._local_gen
                )
                A = generate_random_ring_element(
                    (n,), generator=self._local_gen
                )
                B = generate_random_ring_element(
                    (n,), generator=self._local_gen
                )
                X = generate_random_ring_element(
                    (n,), generator=self._local_gen
                )
                AXmB = A * X - B
                UX = U * X
                UA = U * A
                UAXmB = U * AXmB
                bvr_plain = jnp.stack([U, A, B, X, AXmB, UX, UA, UAXmB], axis=0)
                bvr_0 = bvr_plain - self._get_additive_prss(
                    (8, n), remove_rank=True
                )
            return (cw_dpf_i64, bvr_0)

        s0_dcf_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[0]
        )
        s1_dcf_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[1]
        )
        k0_dcf = _seed(s0_dcf_raw)
        k1_dcf = _seed(s1_dcf_raw)
        cw_dcf, v_cw_dcf, g_cw_dcf = dcf_gen_arith_jit(
            alpha_lo, k0_dcf, k1_dcf, j_i
        )
        cw_dcf_i64 = jax.lax.bitcast_convert_type(cw_dcf, DATATYPE)
        comm.get().send((cw_dpf_i64, cw_dcf_i64, v_cw_dcf, g_cw_dcf), 1)
        r_lo_i64 = jax.lax.bitcast_convert_type(r_lo, DATATYPE)
        r_lo_0 = r_lo_i64 - self._get_additive_prss((n,), remove_rank=True)

        U = generate_random_ring_element((n,), generator=self._local_gen)
        A = generate_random_ring_element((n,), generator=self._local_gen)
        B = generate_random_ring_element((n,), generator=self._local_gen)
        X = generate_random_ring_element((n,), generator=self._local_gen)
        AXmB = A * X - B
        UX = U * X
        UA = U * A
        UAXmB = U * AXmB
        bvr_plain = jnp.stack([U, A, B, X, AXmB, UX, UA, UAXmB], axis=0)
        bvr_0 = bvr_plain - self._get_additive_prss((8, n), remove_rank=True)
        return (cw_dpf_i64, r_lo_0, cw_dcf_i64, v_cw_dcf, g_cw_dcf, bvr_0)

    def gated_wave_key(self, shape, nbits, dcf_mode, J, j_depths, wave_mode):
        """Generate comparison and Wave keys sharing one input mask."""
        from prix.fss import dcf_gen_arith_jit
        from prix.fss import dpf_gen_jit

        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        nbits_i = int(nbits)
        dcf_s = str(dcf_mode)
        J_i = int(J)
        j_depths_t = tuple(int(x) for x in j_depths)
        wmode = str(wave_mode)
        is_multi = dcf_s.startswith("multi_")
        m_multi = int(dcf_s.split("_")[1]) if is_multi else 0

        r_in = self._get_additive_prss(shape)
        s0_cmp_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[0]
        )
        s1_cmp_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[1]
        )
        k0_cmp = _seed(s0_cmp_raw)
        k1_cmp = _seed(s1_cmp_raw)

        neg_r_u = jax.lax.bitcast_convert_type(-r_in.reshape(-1), jnp.uint64)
        low_mask = (
            (jnp.uint64(1) << jnp.uint64(nbits_i)) - jnp.uint64(1)
            if nbits_i < 64
            else ~jnp.uint64(0)
        )
        alpha_cmp = neg_r_u & low_mask
        msb_r = ((neg_r_u >> jnp.uint64(nbits_i)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        _ = generate_kbit_random_tensor(
            (n,), bitlength=1, generator=self.generators[0]
        )
        msb_1 = generate_kbit_random_tensor(
            (n,), bitlength=1, generator=self.generators[1]
        )
        msb_0 = msb_r ^ msb_1

        cw_all_cmp = dpf_gen_jit(alpha_cmp, k0_cmp, k1_cmp, nbits_i, True)
        cw_cmp_i64 = jax.lax.bitcast_convert_type(cw_all_cmp, DATATYPE)

        b2a_shape = (
            ((m_multi,) + shape)
            if is_multi
            else (
                ((2,) + shape)
                if dcf_s in ("ltz_abs_lt", "ltz_abs_lt_b2a")
                else shape
            )
        )
        rB = self._get_binary_prss(b2a_shape, bitlength=1)
        rA_0 = rB - self._get_additive_prss(b2a_shape, remove_rank=True)

        p1_cws = [cw_cmp_i64]
        p0_out = [cw_cmp_i64, msb_0, rA_0]

        if dcf_s in ("relu", "ltz_abs_lt"):
            r0 = rB[0] if dcf_s == "ltz_abs_lt" else rB
            w = r0 * r_in
            w_0 = w - self._get_additive_prss(shape, remove_rank=True)
            p0_out.append(w_0)

        r_u = neg_r_u
        two_J_mask = jnp.uint64((1 << J_i) - 1)

        for jk in j_depths_t:
            two_j_mask = jnp.uint64((1 << jk) - 1) if jk > 0 else jnp.uint64(0)
            r_J = (r_u >> jnp.uint64(jk)) & two_J_mask
            s0_dpf_raw = generate_random_ring_element(
                _seed_shape(n), generator=self.generators[0]
            )
            s1_dpf_raw = generate_random_ring_element(
                _seed_shape(n), generator=self.generators[1]
            )
            k0_dpf = _seed(s0_dpf_raw)
            k1_dpf = _seed(s1_dpf_raw)

            if wmode == "haar" or jk == 0:
                if jk > 0:
                    r_lo = r_u & two_j_mask
                    alpha_lo = two_j_mask - r_lo
                    alpha_full = (r_J << jnp.uint64(jk)) | alpha_lo
                else:
                    alpha_full = r_J

                cw_dpf = dpf_gen_jit(alpha_full, k0_dpf, k1_dpf, J_i + jk)
                cw_dpf_i64 = jax.lax.bitcast_convert_type(cw_dpf, DATATYPE)

                U = generate_random_ring_element(
                    (n,), generator=self._local_gen
                )
                IP = generate_random_ring_element(
                    (n,), generator=self._local_gen
                )
                C = U * IP
                bvr_plain = jnp.stack([U, IP, C], axis=0)
                bvr_0 = bvr_plain - self._get_additive_prss(
                    (3, n), remove_rank=True
                )
                p1_cws.append(cw_dpf_i64)
                p0_out.extend([cw_dpf_i64, bvr_0])
            else:  # "bior" and jk > 0
                r_lo = r_u & two_j_mask
                alpha_lo = two_j_mask - r_lo
                alpha_full = (r_J << jnp.uint64(jk)) | alpha_lo

                cw_dpf = dpf_gen_jit(alpha_full, k0_dpf, k1_dpf, J_i + jk)
                cw_dpf_i64 = jax.lax.bitcast_convert_type(cw_dpf, DATATYPE)

                s0_dcf_raw = generate_random_ring_element(
                    _seed_shape(n), generator=self.generators[0]
                )
                s1_dcf_raw = generate_random_ring_element(
                    _seed_shape(n), generator=self.generators[1]
                )
                k0_dcf = _seed(s0_dcf_raw)
                k1_dcf = _seed(s1_dcf_raw)
                cw_dcf, v_cw_dcf, g_cw_dcf = dcf_gen_arith_jit(
                    alpha_lo, k0_dcf, k1_dcf, jk
                )
                cw_dcf_i64 = jax.lax.bitcast_convert_type(cw_dcf, DATATYPE)

                r_lo_i64 = jax.lax.bitcast_convert_type(r_lo, DATATYPE)
                r_lo_0 = r_lo_i64 - self._get_additive_prss(
                    (n,), remove_rank=True
                )

                U = generate_random_ring_element(
                    (n,), generator=self._local_gen
                )
                A = generate_random_ring_element(
                    (n,), generator=self._local_gen
                )
                B = generate_random_ring_element(
                    (n,), generator=self._local_gen
                )
                X = generate_random_ring_element(
                    (n,), generator=self._local_gen
                )
                AXmB = A * X - B
                UX = U * X
                UA = U * A
                UAXmB = U * AXmB
                bvr_plain = jnp.stack([U, A, B, X, AXmB, UX, UA, UAXmB], axis=0)
                bvr_0 = bvr_plain - self._get_additive_prss(
                    (8, n), remove_rank=True
                )
                p1_cws.extend([cw_dpf_i64, cw_dcf_i64, v_cw_dcf, g_cw_dcf])
                p0_out.extend(
                    [
                        r_lo_0,
                        cw_dpf_i64,
                        cw_dcf_i64,
                        v_cw_dcf,
                        g_cw_dcf,
                        bvr_0,
                    ]
                )

        comm.get().send(tuple(p1_cws), 1)
        return tuple(p0_out)

    def spline_key(self, shape, *spec):
        """Generate FuseFSS spline-gate keys for both parties."""
        from prix.fss import spline as fss_spline

        _, _, coeffs, nbits, _ = fss_spline.spec_from_args(*spec)
        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        p = int(coeffs.shape[1])
        r_in = self._get_additive_prss((n,))
        s0_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[0]
        )
        s1_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[1]
        )
        shift, poly_shift, poly_nbits = fss_spline.poly_params_from_args(*spec)
        rho, cw_all, v_cw, g_cw = fss_spline.spline_gen_jit(
            r_in,
            _seed(s0_raw),
            _seed(s1_raw),
            nbits,
            p,
            shift,
            poly_shift,
            poly_nbits,
        )
        cw_i64 = jax.lax.bitcast_convert_type(cw_all, DATATYPE)
        comm.get().send((cw_i64, v_cw, g_cw), 1)
        rho_0 = rho - self._get_additive_prss((n, p), remove_rank=True)
        return (cw_i64, v_cw, g_cw, rho_0)

    def wave_full_key(self, shape, J, j_depth, nbits, linear):
        """Generate full-domain Wave LUT keys for both parties.

        The product masks come from the dealer's private generator.
        """
        from prix.fss import wave_full

        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        k = 2 + wave_full.wave_full_tuple_rows(bool(linear))
        r_in = self._get_additive_prss((n,))
        seeds = []
        for _ in range(2):  # DPF seeds, then DCF seeds
            for g in self.generators[:2]:
                seeds.append(
                    _seed(
                        generate_random_ring_element(
                            _seed_shape(n), generator=g
                        )
                    )
                )
        masks = generate_random_ring_element((5, n), generator=self._local_gen)
        cw_dpf, r_lo, cw_dcf, v_cw, g_cw, rows = wave_full.wave_full_gen_jit(
            r_in,
            seeds[0],
            seeds[1],
            seeds[2],
            seeds[3],
            masks,
            int(nbits),
            int(j_depth),
            bool(linear),
        )
        cw_dpf, cw_dcf = (
            jax.lax.bitcast_convert_type(c, DATATYPE) for c in (cw_dpf, cw_dcf)
        )
        comm.get().send((cw_dpf, cw_dcf, v_cw, g_cw), 1)
        plain = jnp.concatenate([r_lo[None], rows], axis=0)
        t_0 = plain - self._get_additive_prss((k - 1, n), remove_rank=True)
        return (cw_dpf, cw_dcf, v_cw, g_cw, t_0)

    def grotto_key(self, shape, *spec):
        """Generate Grotto-selected spline-gate keys for both parties.

        The product masks `V`, `W` come from the dealer's private generator:
        either party knowing them would learn the selection's sign.
        """
        from prix.fss import grotto
        from prix.fss import spline as fss_spline

        _, _, coeffs, nbits, _ = fss_spline.spec_from_args(*spec)
        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        p = int(coeffs.shape[1])
        r_in = self._get_additive_prss((n,))
        s0_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[0]
        )
        s1_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[1]
        )
        v_mask = generate_random_ring_element((n,), generator=self._local_gen)
        w_mask = generate_random_ring_element((p, n), generator=self._local_gen)
        shift, poly_shift, poly_nbits = fss_spline.poly_params_from_args(*spec)
        cw_all, t_plain = grotto.grotto_gen_jit(
            r_in,
            _seed(s0_raw),
            _seed(s1_raw),
            v_mask,
            w_mask,
            nbits,
            p,
            shift,
            poly_shift,
            poly_nbits,
        )
        cw_i64 = jax.lax.bitcast_convert_type(cw_all, DATATYPE)
        comm.get().send((cw_i64,), 1)
        t_0 = t_plain - self._get_additive_prss(
            (grotto.tuple_words(p), n), remove_rank=True
        )
        return (cw_i64, t_0)

    def fusefss_key(self, shape, *spec):
        """Generate FuseFSS DMPF gate keys for both parties."""
        from prix.fss import fusefss

        starts, origins, coeffs, nbits, _, poly_shift = fusefss.spec_from_args(
            *spec
        )
        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        m_pieces = int(starts.shape[0])
        p = int(coeffs.shape[1])
        r_in = self._get_additive_prss((n,))
        s0_raw = generate_random_ring_element(
            _seed_shape(n * m_pieces), generator=self.generators[0]
        )
        s1_raw = generate_random_ring_element(
            _seed_shape(n * m_pieces), generator=self.generators[1]
        )
        base, cw_all, v_cw, g_cw = fusefss.dmpf_gen_jit(
            r_in,
            _seed(s0_raw),
            _seed(s1_raw),
            jnp.asarray(starts),
            jnp.asarray(origins),
            jnp.asarray(coeffs),
            nbits,
            poly_shift,
        )
        cw_i64 = jax.lax.bitcast_convert_type(cw_all, DATATYPE)
        comm.get().send((cw_i64, v_cw, g_cw), 1)
        base_0 = base - self._get_additive_prss((n, p), remove_rank=True)
        return (cw_i64, v_cw, g_cw, base_0)

    def fusefss_mask(self, n):
        """Draw and stage `n` input masks for a chunked FuseFSS DMPF gate."""
        n_i = int(n)
        r_in = self._get_additive_prss((n_i,))
        self._pending_fusefss_r.append([r_in, 0, n_i])
        return np.zeros((1,), dtype=np.int64)

    def fusefss_chunk(self, off, n, total_n, *spec):
        """Generate one chunk of FuseFSS DMPF gate keys from staged masks."""
        from prix.fss import fusefss

        starts, origins, coeffs, nbits, _, poly_shift = fusefss.spec_from_args(
            *spec
        )
        n_i = int(n)
        m_pieces = int(starts.shape[0])
        p = int(coeffs.shape[1])
        r_in = pop_fusefss_mask_slice(
            self._pending_fusefss_r, off, n_i, total_n
        )
        s0_raw = generate_random_ring_element(
            _seed_shape(n_i * m_pieces), generator=self.generators[0]
        )
        s1_raw = generate_random_ring_element(
            _seed_shape(n_i * m_pieces), generator=self.generators[1]
        )
        base, cw_all, v_cw, g_cw = fusefss.dmpf_gen_jit(
            r_in,
            _seed(s0_raw),
            _seed(s1_raw),
            jnp.asarray(starts),
            jnp.asarray(origins),
            jnp.asarray(coeffs),
            nbits,
            poly_shift,
        )
        cw_i64 = jax.lax.bitcast_convert_type(cw_all, DATATYPE)
        comm.get().send((cw_i64, v_cw, g_cw), 1)
        base_0 = base - self._get_additive_prss((n_i, p), remove_rank=True)
        return (cw_i64, v_cw, g_cw, base_0)

    def sigma_tr_key(self, shape, j_depth, with_msb=False):
        """Generate SIGMA Truncate-Reduce DCF keys on the dealer side."""
        from prix.fss import dcf_gen_arith_jit

        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        j_i = int(j_depth)
        r_in = self._get_additive_prss((n,))
        r_u = jax.lax.bitcast_convert_type(r_in, jnp.uint64)
        s0_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[0]
        )
        s1_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[1]
        )
        k0 = _seed(s0_raw)
        k1 = _seed(s1_raw)
        two_j_mask = jnp.uint64((1 << j_i) - 1)
        r_lo = r_u & two_j_mask
        r_hi_i64 = jax.lax.bitcast_convert_type(
            r_u >> jnp.uint64(j_i), DATATYPE
        )
        cw_dcf, v_cw_dcf, g_cw_dcf = dcf_gen_arith_jit(r_lo, k0, k1, j_i)
        cw_dcf_i64 = jax.lax.bitcast_convert_type(cw_dcf, DATATYPE)
        comm.get().send((cw_dcf_i64, v_cw_dcf, g_cw_dcf), 1)
        r_hi_0 = r_hi_i64 - self._get_additive_prss((n,), remove_rank=True)
        # Party 1 draws its msb share from its dealer generator after r_hi
        # (same order as the client).
        if with_msb:
            msb_i64 = jax.lax.bitcast_convert_type(
                r_u >> jnp.uint64(63), DATATYPE
            )
            msb_0 = msb_i64 - self._get_additive_prss((n,), remove_rank=True)
            return (cw_dcf_i64, v_cw_dcf, g_cw_dcf, r_hi_0, msb_0)
        return (cw_dcf_i64, v_cw_dcf, g_cw_dcf, r_hi_0)

    def dpf_embed_key(self, shape, J):
        """Generate `J`-level arithmetic DPF embedding keys on the dealer."""
        from prix.fss import dpf_one_hot_gen_jit

        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        j_i = int(J)
        r_in = self._get_additive_prss((n,))
        r_u = jax.lax.bitcast_convert_type(r_in, jnp.uint64)
        s0_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[0]
        )
        s1_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[1]
        )
        k0 = _seed(s0_raw)
        k1 = _seed(s1_raw)
        alpha = r_u & jnp.uint64((1 << j_i) - 1)
        cw_dpf, g_cw = dpf_one_hot_gen_jit(alpha, k0, k1, j_i)
        cw_dpf_i64 = jax.lax.bitcast_convert_type(cw_dpf, DATATYPE)
        comm.get().send((cw_dpf_i64, g_cw), 1)
        return (cw_dpf_i64, g_cw)
