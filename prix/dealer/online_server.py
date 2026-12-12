#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Online dealer helper server (`OnlineDealerServer`)."""

import ctypes
import functools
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
from prix.encoder import to_jax
from prix.random import PRNGGenerator
from prix.random import fresh_seed
from prix.random import generate_kbit_random_tensor
from prix.random import generate_random_ring_element
from prix.random import generate_random_ring_element_np
from prix.random import seed_to_key
from prix.ring import _eval_ring_op


def _c_dealer_prg_id(tag: str) -> int | None:
    """Return C stream PRG ID (0=AES-NI, 1=ChaCha12) or None."""
    if tag == "aes128-ni":
        return 0
    if tag == "chacha12":
        return 1
    return None


@functools.partial(
    jax.jit,
    static_argnames=("d_shifts", "w_los", "c_nb", "sat", "lay_cmp"),
)
def _y0_multi_arith_part_jit(
    r_u_j,
    u_mask,
    rho_slots,
    d_shifts: tuple[int, ...],
    w_los: tuple[int, ...],
    c_nb: int,
    sat: bool,
    lay_cmp,
):
    """Build CDF plane-0 and arithmetic share rows for `step_y0_multi_gate`."""
    from prix.step import sum_kernels

    n_i = int(r_u_j.shape[0])
    k_wins = len(w_los)
    plane0 = sum_kernels._build_plane0_words(r_u_j, lay_cmp)
    q = ((r_u_j >> jnp.uint64(c_nb - 1)) & jnp.uint64(1)).astype(DATATYPE)
    sign_q = 1 - 2 * q
    ua = jnp.asarray(u_mask[:, 0, :], dtype=DATATYPE)
    ub = jnp.asarray(u_mask[:, 1, :], dtype=DATATYPE)
    r_lo = []
    for k in range(k_wins):
        if w_los[k] == 0:
            rl = jnp.zeros((n_i,), dtype=DATATYPE)
        else:
            rl = jax.lax.bitcast_convert_type(
                (r_u_j >> jnp.uint64(d_shifts[k]))
                & jnp.uint64((1 << w_los[k]) - 1),
                DATATYPE,
            )
        r_lo.append(rl)
    u_vals = [ua[k] - ub[k] * r_lo[k] for k in range(k_wins)]
    v_list = [u_vals[t + 1] - u_vals[t] for t in range(k_wins - 1)]
    if sat:
        v_list.extend([u_vals[0], -u_vals[k_wins - 1]])

    sc_rows = [q]
    for rl in r_lo:
        sc_rows.extend([rl, rl * q])
    for vt in v_list:
        sc_rows.extend([vt, vt * q])
    if not sat:
        sc_rows.append(ub[0] * r_lo[0])

    rows = [row[None, :] for row in sc_rows]
    lut_scales = []
    for t in range(k_wins - 1):
        lut_scales.append(
            (
                sign_q,
                r_lo[t + 1] * sign_q,
                r_lo[t] * sign_q,
                v_list[t] * sign_q,
            )
        )
    if sat:
        lut_scales.append(
            (sign_q, r_lo[0] * sign_q, v_list[k_wins - 1] * sign_q)
        )
        lut_scales.append(
            (sign_q, r_lo[k_wins - 1] * sign_q, v_list[k_wins] * sign_q)
        )
    for t, sc_tuple in enumerate(lut_scales):
        for sc in sc_tuple:
            for kb, (lk, theta_k) in enumerate(
                zip(lay_cmp.l_ks, lay_cmp.theta_ks, strict=True)
            ):
                rows.append(
                    sum_kernels._build_lut_rows(
                        rho_slots[t, kb], lk, theta_k, False, scale=sc
                    )
                )
    return plane0, jnp.concatenate(rows, axis=0)


class OnlineDealerServer:
    """Dedicated online dealer process (`cfg.mpc.dealer = 'online'`)."""

    _ALLOWED_RPC_METHODS = frozenset(
        {
            "additive",
            "square",
            "bit_mul",
            "binary",
            "b2a",
            "one_hot",
            "step",
            "step_sum",
            "step_tele",
            "step_bior2r",
            "step_y0_gate",
            "step_y0_multi_gate",
            "step_spline_f2",
            "step_spline_2r",
            "step_radix4_max",
            "step_radix8_max",
            "prob_trunc",
            "trig_triple",
            "weight_mask",
            "weight_xor_mask",
            "masked_linear",
            "square_and_masked_linear",
            "square_and_mul",
            "f2_embed_public",
            "f2_embed_private",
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
        self._weight_view_cache = {}
        self._weight_xor_masks = {}
        self._weight_xor_view_cache = {}
        self._pending_fusefss_r = []
        self._out_pool = {}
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

    def _get_additive_prss_np(self, size, remove_rank=False):
        gens = self.generators[1:] if remove_rank else self.generators
        with np.errstate(over="ignore"):
            result = generate_random_ring_element_np(size, generator=gens[0])
            for g in gens[1:]:
                result = result + generate_random_ring_element_np(
                    size, generator=g
                )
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

    def _get_binary_prss_np(self, size, bitlength=None, remove_rank=False):
        from prix.random import generate_kbit_random_tensor_np

        gens = self.generators[1:] if remove_rank else self.generators
        result = generate_kbit_random_tensor_np(
            size, bitlength=bitlength, generator=gens[0]
        )
        for g in gens[1:]:
            result = result ^ generate_kbit_random_tensor_np(
                size, bitlength=bitlength, generator=g
            )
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

    def _alloc_out(self, slot_key, shape, dtype=np.int64):
        pooled = (
            comm.is_initialized()
            and getattr(comm.get(), "_dealer_shm", None) is not None
        )
        dt = np.dtype(dtype)
        nbytes = int(dt.itemsize)
        for dim in shape:
            nbytes *= int(dim)
        if not pooled or nbytes == 0:
            return np.empty(shape, dtype=dt), False
        pool = getattr(self, "_out_pool", None)
        if pool is None:
            pool = self._out_pool = {}
        buf = pool.get(slot_key)
        if buf is None or buf.nbytes < nbytes:
            buf = np.empty(nbytes, dtype=np.uint8)
            pool[slot_key] = buf
        return buf[:nbytes].view(dt).reshape(shape), True

    def custom(self, name, args, kwargs):
        """Dispatch a user-registered custom correlation."""
        from prix.dealer.registry import execute_server_custom

        return execute_server_custom(self, name, args, kwargs)

    def additive(self, size0, size1, op, *args, **kwargs):
        """Generate party 0's share of an arithmetic Beaver triple."""
        from prix.random import prng_tag
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled

        s0 = tuple(size0)
        s1 = tuple(size1)
        if (
            op == "mul"
            and not args
            and not kwargs
            and s0 == s1
            and (prg_id := _c_dealer_prg_id(prng_tag())) is not None
            and len(self.generators) >= 2
            and step_c_enabled()
            and (lib := _get_aes_lib())
        ):
            n = int(np.prod(s0)) if len(s0) > 0 else 1
            if n == 0:
                return np.zeros(s0, dtype=np.int64)
            ws = len(self.generators)
            keys = np.ascontiguousarray(
                np.concatenate([g.key for g in self.generators]),
                dtype=np.uint64,
            )
            a_offs = np.asarray(
                [int(g.next_offset(n)[1]) for g in self.generators],
                dtype=np.uint64,
            )
            b_offs = np.asarray(
                [int(g.next_offset(n)[1]) for g in self.generators],
                dtype=np.uint64,
            )
            c_offs = np.asarray(
                [int(g.next_offset(n)[1]) for g in self.generators[1:]],
                dtype=np.uint64,
            )
            out0, p0 = self._alloc_out("additive_out0", s0, np.int64)
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            rc = lib.prix_beaver_elemwise_dealer_prg(
                ctypes.c_int(1),
                keys.ctypes.data_as(u64_p),
                a_offs.ctypes.data_as(u64_p),
                b_offs.ctypes.data_as(u64_p),
                c_offs.ctypes.data_as(u64_p),
                None,
                ctypes.c_size_t(ws),
                ctypes.c_size_t(n),
                out0.ctypes.data_as(i64_p),
                None,
                ctypes.c_int(prg_id),
            )
            check_aes_rc(rc, "prix_beaver_elemwise_dealer_prg")
            if not p0:
                out0.setflags(write=False)
            return out0

        a = self._get_additive_prss(size0)
        b = self._get_additive_prss(size1)
        c = _eval_ring_op(op, a, b, *args, **kwargs)
        return c - self._get_additive_prss(c.shape, remove_rank=True)

    def square(self, size):
        """Generate party 0's share of a Beaver square tuple."""
        from prix.random import prng_tag
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled

        shape = tuple(size)
        if (
            (prg_id := _c_dealer_prg_id(prng_tag())) is not None
            and len(self.generators) >= 2
            and step_c_enabled()
            and (lib := _get_aes_lib())
        ):
            n = int(np.prod(shape)) if len(shape) > 0 else 1
            if n == 0:
                return np.zeros(shape, dtype=np.int64)
            ws = len(self.generators)
            keys = np.ascontiguousarray(
                np.concatenate([g.key for g in self.generators]),
                dtype=np.uint64,
            )
            r_offs = np.asarray(
                [int(g.next_offset(n)[1]) for g in self.generators],
                dtype=np.uint64,
            )
            r2_offs = np.asarray(
                [int(g.next_offset(n)[1]) for g in self.generators[1:]],
                dtype=np.uint64,
            )
            out0, p0 = self._alloc_out("square_out0", shape, np.int64)
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            rc = lib.prix_beaver_elemwise_dealer_prg(
                ctypes.c_int(0),
                keys.ctypes.data_as(u64_p),
                r_offs.ctypes.data_as(u64_p),
                None,
                r2_offs.ctypes.data_as(u64_p),
                None,
                ctypes.c_size_t(ws),
                ctypes.c_size_t(n),
                out0.ctypes.data_as(i64_p),
                None,
                ctypes.c_int(prg_id),
            )
            check_aes_rc(rc, "prix_beaver_elemwise_dealer_prg")
            if not p0:
                out0.setflags(write=False)
            return out0

        r = self._get_additive_prss(size)
        r2 = r * r
        return r2 - self._get_additive_prss(size, remove_rank=True)

    def square_and_mul(self, size0, size1):
        """Generate party 0's shares `(r^2_0, (r * b)_0)` sharing mask `r`."""
        from prix.random import prng_tag
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled

        s0 = tuple(size0)
        s1 = tuple(size1)
        if (
            s0 == s1
            and (prg_id := _c_dealer_prg_id(prng_tag())) is not None
            and len(self.generators) >= 2
            and step_c_enabled()
            and (lib := _get_aes_lib())
        ):
            n = int(np.prod(s0)) if len(s0) > 0 else 1
            if n == 0:
                z = np.zeros(s0, dtype=np.int64)
                return z, z
            ws = len(self.generators)
            keys = np.ascontiguousarray(
                np.concatenate([g.key for g in self.generators]),
                dtype=np.uint64,
            )
            r_offs = np.asarray(
                [int(g.next_offset(n)[1]) for g in self.generators],
                dtype=np.uint64,
            )
            b_offs = np.asarray(
                [int(g.next_offset(n)[1]) for g in self.generators],
                dtype=np.uint64,
            )
            o0_offs = np.asarray(
                [int(g.next_offset(n)[1]) for g in self.generators[1:]],
                dtype=np.uint64,
            )
            o1_offs = np.asarray(
                [int(g.next_offset(n)[1]) for g in self.generators[1:]],
                dtype=np.uint64,
            )
            out0, p0 = self._alloc_out("sqm_out0", s0, np.int64)
            out1, p1 = self._alloc_out("sqm_out1", s0, np.int64)
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            rc = lib.prix_beaver_elemwise_dealer_prg(
                ctypes.c_int(2),
                keys.ctypes.data_as(u64_p),
                r_offs.ctypes.data_as(u64_p),
                b_offs.ctypes.data_as(u64_p),
                o0_offs.ctypes.data_as(u64_p),
                o1_offs.ctypes.data_as(u64_p),
                ctypes.c_size_t(ws),
                ctypes.c_size_t(n),
                out0.ctypes.data_as(i64_p),
                out1.ctypes.data_as(i64_p),
                ctypes.c_int(prg_id),
            )
            check_aes_rc(rc, "prix_beaver_elemwise_dealer_prg")
            if not p0:
                out0.setflags(write=False)
            if not p1:
                out1.setflags(write=False)
            return out0, out1

        r = self._get_additive_prss(tuple(size0))
        b = self._get_additive_prss(tuple(size1))
        r2 = r * r
        c = r * b
        return (
            r2 - self._get_additive_prss(r2.shape, remove_rank=True),
            c - self._get_additive_prss(c.shape, remove_rank=True),
        )

    def bit_mul(self, size):
        """Generate party 0's shares `(r_b_0, (r_b * r_x)_0)` for bit-mul."""
        from prix.random import prng_tag
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled

        shape = tuple(size)
        if (
            (prg_id := _c_dealer_prg_id(prng_tag())) is not None
            and len(self.generators) >= 2
            and step_c_enabled()
            and (lib := _get_aes_lib())
        ):
            n = int(np.prod(shape)) if len(shape) > 0 else 1
            if n == 0:
                z = np.zeros(shape, dtype=np.int64)
                return z, z
            ws = len(self.generators)
            m_key, m_off = self._local_gen.next_offset(n)
            m_key_np = np.ascontiguousarray(m_key, dtype=np.uint64)
            keys = np.ascontiguousarray(
                np.concatenate([g.key for g in self.generators]),
                dtype=np.uint64,
            )
            rx_offs = np.asarray(
                [int(g.next_offset(n)[1]) for g in self.generators],
                dtype=np.uint64,
            )
            rb0_offs = np.asarray(
                [int(g.next_offset(n)[1]) for g in self.generators[1:]],
                dtype=np.uint64,
            )
            w0_offs = np.asarray(
                [int(g.next_offset(n)[1]) for g in self.generators[1:]],
                dtype=np.uint64,
            )
            rb0_out, p_rb = self._alloc_out("bitmul_rb", shape, np.int64)
            w0_out, p_w = self._alloc_out("bitmul_w", shape, np.int64)
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            rc = lib.prix_bit_mul_dealer_prg(
                m_key_np.ctypes.data_as(u64_p),
                ctypes.c_uint64(int(m_off)),
                keys.ctypes.data_as(u64_p),
                rx_offs.ctypes.data_as(u64_p),
                rb0_offs.ctypes.data_as(u64_p),
                w0_offs.ctypes.data_as(u64_p),
                ctypes.c_size_t(ws),
                ctypes.c_size_t(n),
                rb0_out.ctypes.data_as(i64_p),
                w0_out.ctypes.data_as(i64_p),
                ctypes.c_int(prg_id),
            )
            check_aes_rc(rc, "prix_bit_mul_dealer_prg")
            if not p_rb:
                rb0_out.setflags(write=False)
            if not p_w:
                w0_out.setflags(write=False)
            return rb0_out, w0_out

        shape = tuple(size)
        r_b = self._draw_kbit(shape, 1)
        r_x = self._get_additive_prss(shape)
        w = r_b * r_x
        return (
            r_b - self._get_additive_prss(shape, remove_rank=True),
            w - self._get_additive_prss(shape, remove_rank=True),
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
            (prg_id := _c_dealer_prg_id(tag)) is not None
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
            rc = lib.prix_one_hot_dealer_prg(
                keys.ctypes.data_as(u64_p),
                r_offs.ctypes.data_as(u64_p),
                oh_offs.ctypes.data_as(u64_p),
                ctypes.c_size_t(ws),
                ctypes.c_size_t(n_elem),
                ctypes.c_size_t(lut_sz),
                out.ctypes.data_as(i64_p),
                ctypes.c_int(prg_id),
            )
            check_aes_rc(rc, "prix_one_hot_dealer_prg")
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

    def f2_embed_public(
        self, n_tokens, vocab_size, embed_dim, k_bits, use_lift
    ):
        """Generate party 0's F_2 embedding correlation (public table)."""
        from prix.random import generate_kbit_random_tensor_np
        from prix.step.embedding import b2a_slot_layout
        from prix.step.embedding import embed_pad_bits
        from prix.step.embedding import pack_b2a_lanes_np

        n = int(n_tokens)
        v = int(vocab_size)
        d = int(embed_dim)
        k = int(k_bits)
        lift = bool(use_lift)
        _, v_pad = embed_pad_bits(v)
        w_v = max(1, v_pad >> 6)
        oh_bl = v_pad if v_pad < 64 else 64
        m = (k + 1) if lift else 64
        n_words, _ = b2a_slot_layout(k, m)
        n_out = n * d

        # Draw order must stay in strict per-party lockstep with OnlineDealer.
        r_sum = self._get_additive_prss_np((n,))
        r_bit_xor = self._get_binary_prss_np((n_out,), bitlength=k)
        oh_others = np.zeros((n, w_v), dtype=np.uint64)
        b2a_others = []
        r_lift_others = np.zeros((n_out,), dtype=np.uint64)
        r_lift_msb_others = np.zeros((n_out,), dtype=np.uint64)
        with np.errstate(over="ignore", under="ignore"):
            for g in self.generators[1:]:
                oh_i = generate_kbit_random_tensor_np(
                    (n, w_v), bitlength=oh_bl, generator=g
                ).view(np.uint64)
                oh_others ^= oh_i
                b2a_i = generate_kbit_random_tensor_np(
                    (n_words, n_out), bitlength=64, generator=g
                ).view(np.uint64)
                b2a_others.append(b2a_i)
                if lift:
                    r_lift_others += generate_random_ring_element_np(
                        (n_out,), generator=g
                    ).view(np.uint64)
                    r_lift_msb_others += generate_random_ring_element_np(
                        (n_out,), generator=g
                    ).view(np.uint64)

        oh_0 = oh_others.copy()
        if n > 0:
            rb = r_sum.view(np.uint64) & np.uint64(v_pad - 1)
            rows = np.arange(n, dtype=np.intp)
            oh_0[rows, (rb >> np.uint64(6)).astype(np.intp)] ^= np.uint64(
                1
            ) << (rb & np.uint64(63))
        b2a_0 = pack_b2a_lanes_np(r_bit_xor.view(np.uint64), b2a_others, k, m)
        if not lift:
            return (np.ascontiguousarray(oh_0.view(np.int64)), b2a_0)
        with np.errstate(over="ignore", under="ignore"):
            r_y = self._local_gen.next_uint64((n_out,)) & np.uint64(
                (1 << m) - 1
            )
            r_msb = (r_y >> np.uint64(m - 1)) & np.uint64(1)
            r_lift_0 = (r_y - r_lift_others).view(np.int64)
            r_lift_msb_0 = (r_msb - r_lift_msb_others).view(np.int64)
        return (
            np.ascontiguousarray(oh_0.view(np.int64)),
            b2a_0,
            np.ascontiguousarray(r_lift_0),
            np.ascontiguousarray(r_lift_msb_0),
        )

    def f2_embed_private(
        self, n_tokens, vocab_size, embed_dim, k_bits, use_lift, wid, chain
    ):
        """Generate party 0's F_2 embedding correlation (static private)."""
        from prix.random import generate_kbit_random_tensor_np
        from prix.step.embedding import b2a_slot_layout
        from prix.step.embedding import embed_pad_bits
        from prix.step.embedding import f2_xor_dot_np
        from prix.step.embedding import pack_b2a_lanes_np

        n = int(n_tokens)
        v = int(vocab_size)
        d = int(embed_dim)
        k = int(k_bits)
        lift = bool(use_lift)
        _, v_pad = embed_pad_bits(v)
        w_v = max(1, v_pad >> 6)
        w_v_act = (v + 63) // 64
        oh_bl = v_pad if v_pad < 64 else 64
        m = (k + 1) if lift else 64
        n_words, _ = b2a_slot_layout(k, m)
        n_out = n * d
        c_dt = np.uint32 if k <= 32 else np.uint64

        # Draw order must stay in strict per-party lockstep with OnlineDealer.
        r_sum = self._get_additive_prss_np((n,))
        a_xor = self._get_binary_prss_np((n, w_v_act), bitlength=64).view(
            np.uint64
        )
        tail_bits = v & 63
        if tail_bits and w_v_act > 0 and n > 0:
            a_xor[:, -1] &= np.uint64((1 << tail_bits) - 1)

        oh_others = np.zeros((n, w_v), dtype=np.uint64)
        c_others = np.zeros((n, d), dtype=c_dt)
        b2a_others = []
        r_lift_others = np.zeros((n_out,), dtype=np.uint64)
        r_lift_msb_others = np.zeros((n_out,), dtype=np.uint64)
        with np.errstate(over="ignore", under="ignore"):
            for g in self.generators[1:]:
                oh_i = generate_kbit_random_tensor_np(
                    (n, w_v), bitlength=oh_bl, generator=g
                ).view(np.uint64)
                oh_others ^= oh_i
                c_i = (
                    generate_kbit_random_tensor_np(
                        (n, d), bitlength=k, generator=g
                    )
                    .view(np.uint64)
                    .astype(c_dt)
                )
                c_others ^= c_i
                b2a_i = generate_kbit_random_tensor_np(
                    (n_words, n_out), bitlength=64, generator=g
                ).view(np.uint64)
                b2a_others.append(b2a_i)
                if lift:
                    r_lift_others += generate_random_ring_element_np(
                        (n_out,), generator=g
                    ).view(np.uint64)
                    r_lift_msb_others += generate_random_ring_element_np(
                        (n_out,), generator=g
                    ).view(np.uint64)

        r_bit = self._local_gen.next_uint64((n_out,))
        if k < 64:
            r_bit = r_bit & np.uint64((1 << k) - 1)
        b_xor = self._resolve_weight_xor_view(wid, chain, k)
        c_b = f2_xor_dot_np(a_xor.view(np.int64), b_xor, v, k)
        c_xor_rbit_0 = c_b ^ r_bit.astype(c_dt).reshape(n, d) ^ c_others

        oh_0 = oh_others.copy()
        if n > 0:
            rb = r_sum.view(np.uint64) & np.uint64(v_pad - 1)
            rows = np.arange(n, dtype=np.intp)
            oh_0[rows, (rb >> np.uint64(6)).astype(np.intp)] ^= np.uint64(
                1
            ) << (rb & np.uint64(63))
        b2a_0 = pack_b2a_lanes_np(r_bit, b2a_others, k, m)
        if not lift:
            return (
                np.ascontiguousarray(oh_0.view(np.int64)),
                np.ascontiguousarray(c_xor_rbit_0),
                b2a_0,
            )
        with np.errstate(over="ignore", under="ignore"):
            r_y = self._local_gen.next_uint64((n_out,)) & np.uint64(
                (1 << m) - 1
            )
            r_msb = (r_y >> np.uint64(m - 1)) & np.uint64(1)
            r_lift_0 = (r_y - r_lift_others).view(np.int64)
            r_lift_msb_0 = (r_msb - r_lift_msb_others).view(np.int64)
        return (
            np.ascontiguousarray(oh_0.view(np.int64)),
            np.ascontiguousarray(c_xor_rbit_0),
            b2a_0,
            np.ascontiguousarray(r_lift_0),
            np.ascontiguousarray(r_lift_msb_0),
        )

    def step(self, size, kind, nbits, chunk_bits=0, mode="cmp", f2_monos=True):
        """Generate party 0's share of Step comparison / ARS material."""
        from prix.random import prng_tag
        from prix.random import stream_np
        from prix.random import stream_soa_np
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
                    if tag in ("aes128-ni", "chacha12"):
                        blk = stream_soa_np(
                            tag, key, off0, n, row0, width, rows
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

        from prix.random import prng_tag
        from prix.random import stream_np
        from prix.random import stream_soa_np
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
            (prg_id := _c_dealer_prg_id(tag)) is not None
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
            out, p_out = self._alloc_out("step_sum_out", (width, n), np.int64)
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            rc = lib.prix_step_sum_dealer_prg(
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
                ctypes.c_int(prg_id),
            )
            check_aes_rc(rc, "prix_step_sum_dealer_prg")
            if not p_out:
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
                    if tag in ("aes128-ni", "chacha12"):
                        blk = stream_soa_np(
                            tag, key, off0, n, row0, width, rows
                        )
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

    def step_tele(self, size, shift, max_chunks=16):
        """Generate party 0's share of Telescoping-Step table blocks."""
        import ctypes

        from prix.random import prng_tag
        from prix.random import stream_np
        from prix.random import stream_soa_np
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled
        from prix.step import tele_kernels

        n = int(size[0]) if isinstance(size, (tuple, list)) else int(size)
        lay = tele_kernels.resolve_tele_layout(
            int(shift), max_chunks=int(max_chunks)
        )
        width = lay.width
        if n == 0:
            return jnp.zeros((width, 0), dtype=DATATYPE)
        tag = prng_tag()
        ws = len(self.generators)
        if (
            (prg_id := _c_dealer_prg_id(tag)) is not None
            and ws >= 2
            and step_c_enabled()
            and tele_kernels._tele_c_compatible(lay)
            and (lib := _get_aes_lib())
        ):
            r_gens = [gen.next_offset(n) for gen in self.generators]
            blk_gens = [
                gen.next_offset(n * width) for gen in self.generators[1:]
            ]
            u_key, u_off = self._local_gen.next_offset(lay.n_u_words * n)
            keys = np.ascontiguousarray(
                np.concatenate([k for k, _ in r_gens]), dtype=np.uint64
            )
            r_offs = np.asarray([int(o) for _, o in r_gens], dtype=np.uint64)
            blk_offs = np.asarray(
                [int(o) for _, o in blk_gens], dtype=np.uint64
            )
            u_key_np = np.ascontiguousarray(u_key, dtype=np.uint64)
            meta = tele_kernels._tele_layout_meta_np(lay)
            out, p_out = self._alloc_out("step_tele_out", (width, n), np.int64)
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            rc = lib.prix_step_tele_dealer_prg(
                keys.ctypes.data_as(u64_p),
                r_offs.ctypes.data_as(u64_p),
                blk_offs.ctypes.data_as(u64_p),
                u_key_np.ctypes.data_as(u64_p),
                ctypes.c_uint64(int(u_off)),
                ctypes.c_size_t(ws),
                ctypes.c_size_t(n),
                meta.ctypes.data_as(i64_p),
                ctypes.c_size_t(meta.shape[0]),
                out.ctypes.data_as(i64_p),
                ctypes.c_int(prg_id),
            )
            check_aes_rc(rc, "prix_step_tele_dealer_prg")
            if not p_out:
                out.setflags(write=False)
            return out

        r = self._get_additive_prss((n,))
        u_key, u_off = self._local_gen.next_offset(lay.n_u_words * n)
        if lay.n_u_words > 0:
            u_words = stream_np(tag, u_key, u_off, (lay.n_u_words, n)).view(
                np.int64
            )
        else:
            u_words = np.zeros((0, n), dtype=np.int64)
        prss_gens = [gen.next_offset(n * width) for gen in self.generators[1:]]
        chunk_rows = max(1, (1 << 22) // max(1, width))
        out = np.empty((width, n), dtype=np.int64)
        for row0 in range(0, n, chunk_rows):
            rows = min(chunk_rows, n - row0)
            blk_part = np.array(
                tele_kernels.dealer_material_np(
                    r[row0 : row0 + rows],
                    u_words[:, row0 : row0 + rows],
                    lay,
                ),
                dtype=np.int64,
                copy=True,
            )
            with np.errstate(over="ignore"):
                for key, off0 in prss_gens:
                    if tag in ("aes128-ni", "chacha12"):
                        sub = stream_soa_np(
                            tag, key, off0, n, row0, width, rows
                        ).view(np.int64)
                    else:
                        sub = np.empty((width, rows), dtype=np.int64)
                        for rw in range(width):
                            sub[rw] = stream_np(
                                tag,
                                key,
                                off0 + np.uint64(rw * n + row0),
                                (rows,),
                            ).view(np.int64)
                    blk_part -= sub
            out[:, row0 : row0 + rows] = blk_part
        out.setflags(write=False)
        return out

    def step_radix4_max(self, shape, nbits, chunk_bits=0):
        """Generate party 0's shares for 3-round Step F2 radix-4 max."""
        import ctypes

        from prix.fss.comparisons import _radix4_e7_re7_jit
        from prix.random import prng_tag
        from prix.random import stream_np
        from prix.random import stream_soa_np
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled
        from prix.step import sum_kernels

        shape_t = tuple(shape)
        n = int(np.prod(shape_t)) if len(shape_t) > 0 else 1
        lay = sum_kernels.resolve_sum_f2_layout(int(nbits), int(chunk_bits))
        f2_w = sum_kernels.f2_lut_words(lay)
        if n == 0:
            return (
                jnp.zeros((lay.cdf_words, 0), dtype=DATATYPE),
                jnp.zeros((6, f2_w, 0), dtype=DATATYPE),
                jnp.zeros((3, 7, 0), dtype=DATATYPE),
                jnp.zeros((3, 7, 0), dtype=DATATYPE),
            )
        n6 = 6 * n
        packed_6n = sum_kernels.rho_packed_len(lay, n6)
        n_rho = lay.rho_words * packed_6n
        tag = prng_tag()
        ws = len(self.generators)
        if (
            (prg_id := _c_dealer_prg_id(tag)) is not None
            and ws >= 2
            and step_c_enabled()
            and f2_w <= 4
            and sum_kernels._sum_layout_c_compatible(lay, dealer=True)
            and (lib := _get_aes_lib())
        ):
            r_gens = [gen.next_offset(3 * n) for gen in self.generators]
            rho_gens = [gen.next_offset(n_rho) for gen in self.generators]
            m_key, m_off = self._local_gen.next_offset(n6)
            cdf_gens = [
                gen.next_offset(lay.cdf_words * n6)
                for gen in self.generators[1:]
            ]
            f2_gens = [
                gen.next_offset(6 * f2_w * n) for gen in self.generators[1:]
            ]
            e7_gens = [gen.next_offset(21 * n) for gen in self.generators[1:]]
            re7_gens = [gen.next_offset(21 * n) for gen in self.generators[1:]]

            keys = np.ascontiguousarray(
                np.concatenate([k for k, _ in r_gens]), dtype=np.uint64
            )
            r_offs = np.asarray([int(o) for _, o in r_gens], dtype=np.uint64)
            rho_offs = np.asarray(
                [int(o) for _, o in rho_gens], dtype=np.uint64
            )
            m_key_np = np.ascontiguousarray(m_key, dtype=np.uint64)
            cdf_offs = np.asarray(
                [int(o) for _, o in cdf_gens], dtype=np.uint64
            )
            f2_offs = np.asarray([int(o) for _, o in f2_gens], dtype=np.uint64)
            e7_offs = np.asarray([int(o) for _, o in e7_gens], dtype=np.uint64)
            re7_offs = np.asarray(
                [int(o) for _, o in re7_gens], dtype=np.uint64
            )
            meta = sum_kernels._sum_layout_meta_np(lay)

            cdf_out, p_cdf = self._alloc_out(
                "r4_cdf", (lay.cdf_words, n6), np.int64
            )
            f2_out, p_f2 = self._alloc_out("r4_f2", (6, f2_w, n), np.int64)
            e7_out, p_e7 = self._alloc_out("r4_e7", (3, 7, n), np.int64)
            re7_out, p_re7 = self._alloc_out("r4_re7", (3, 7, n), np.int64)

            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            rc = lib.prix_step_radix4_dealer_prg(
                keys.ctypes.data_as(u64_p),
                r_offs.ctypes.data_as(u64_p),
                rho_offs.ctypes.data_as(u64_p),
                m_key_np.ctypes.data_as(u64_p),
                ctypes.c_uint64(int(m_off)),
                cdf_offs.ctypes.data_as(u64_p),
                f2_offs.ctypes.data_as(u64_p),
                e7_offs.ctypes.data_as(u64_p),
                re7_offs.ctypes.data_as(u64_p),
                ctypes.c_size_t(ws),
                ctypes.c_size_t(n),
                ctypes.c_size_t(f2_w),
                meta.ctypes.data_as(i64_p),
                ctypes.c_size_t(meta.shape[0]),
                cdf_out.ctypes.data_as(i64_p),
                f2_out.ctypes.data_as(i64_p),
                e7_out.ctypes.data_as(i64_p),
                re7_out.ctypes.data_as(i64_p),
                ctypes.c_int(prg_id),
            )
            check_aes_rc(rc, "prix_step_radix4_dealer_prg")
            for arr, p in (
                (cdf_out, p_cdf),
                (f2_out, p_f2),
                (e7_out, p_e7),
                (re7_out, p_re7),
            ):
                if not p:
                    arr.setflags(write=False)
            return cdf_out, f2_out, e7_out, re7_out

        r_in = self._get_additive_prss((3, n))
        rho_acc = np.zeros((1, len(lay.l_ks), n6), dtype=np.uint64)
        with np.errstate(over="ignore"):
            for gen in self.generators:
                key, off0 = gen.next_offset(n_rho)
                raw = stream_np(
                    tag, key, off0, (1, lay.rho_words, packed_6n)
                ).view(np.int64)
                rho_acc += sum_kernels.unpack_rho_np(raw, lay, n=n6)
        slot_masks = np.asarray(
            [(1 << lk) - 1 for lk in lay.l_ks], dtype=np.uint64
        )
        rho_slots = rho_acc & slot_masks[None, :, None]
        m6 = self._draw_kbit((6, n), 1)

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
        r6_u = jax.lax.bitcast_convert_type(r6, jnp.uint64)
        plane0_np = np.asarray(
            sum_kernels._build_plane0_words(r6_u, lay), dtype=np.uint64
        )
        cdf_part = np.zeros((lay.cdf_words, n6), dtype=np.uint64)
        for b, off_b in enumerate(lay.block_plane_offsets):
            cdf_part[off_b] = plane0_np[b]

        m6_u64 = jnp.asarray(m6.reshape(n6), dtype=jnp.uint64) & jnp.uint64(1)
        f2_full = np.array(
            sum_kernels.dealer_f2_lut_words_from_slots(
                r6_u, m6_u64, jnp.asarray(rho_slots[0]), lay
            )
            .reshape(f2_w, 6, n)
            .swapaxes(0, 1),
            dtype=np.uint64,
            copy=True,
        )
        e7_j, re7_j = _radix4_e7_re7_jit(m6, r_in)
        e7_part = np.array(e7_j, dtype=np.int64, copy=True)
        re7_part = np.array(re7_j, dtype=np.int64, copy=True)

        cdf_gens = [
            gen.next_offset(lay.cdf_words * n6) for gen in self.generators[1:]
        ]
        f2_gens = [gen.next_offset(6 * f2_w * n) for gen in self.generators[1:]]
        e7_gens = [gen.next_offset(21 * n) for gen in self.generators[1:]]
        re7_gens = [gen.next_offset(21 * n) for gen in self.generators[1:]]

        with np.errstate(over="ignore"):
            for (k_c, o_c), (k_f, o_f), (k_e, o_e), (k_r, o_r) in zip(
                cdf_gens, f2_gens, e7_gens, re7_gens, strict=True
            ):
                if tag in ("aes128-ni", "chacha12"):
                    cdf_blk = stream_soa_np(
                        tag, k_c, o_c, n6, 0, lay.cdf_words, n6
                    )
                else:
                    cdf_blk = stream_np(tag, k_c, o_c, (lay.cdf_words, n6))
                cdf_part = sum_kernels.sub_blocks_mod2l_np(
                    cdf_part, cdf_blk, lay
                )
                f2_full ^= stream_np(tag, k_f, o_f, (6, f2_w, n))
                e7_part -= stream_np(tag, k_e, o_e, (3, 7, n)).view(np.int64)
                re7_part -= stream_np(tag, k_r, o_r, (3, 7, n)).view(np.int64)

        cdf_out = cdf_part.view(np.int64)
        f2_out = f2_full.view(np.int64)
        for arr in (cdf_out, f2_out, e7_part, re7_part):
            arr.setflags(write=False)
        return cdf_out, f2_out, e7_part, re7_part

    def step_radix8_max(self, shape, nbits, chunk_bits=0):
        """Generate party 0's shares for 3-round Step F2 radix-8 max."""
        from prix.random import prng_tag
        from prix.random import stream_np
        from prix.random import stream_soa_np
        from prix.step import comparisons as step_comparisons
        from prix.step import sum_kernels

        shape_t = tuple(shape)
        n = int(np.prod(shape_t)) if len(shape_t) > 0 else 1
        lay = sum_kernels.resolve_sum_f2_layout(int(nbits), int(chunk_bits))
        f2_w = sum_kernels.f2_lut_words(lay)
        if n == 0:
            return (
                jnp.zeros((lay.cdf_words, 0), dtype=DATATYPE),
                jnp.zeros((28, f2_w, 0), dtype=DATATYPE),
                jnp.zeros((7, 127, 0), dtype=DATATYPE),
                jnp.zeros((7, 127, 0), dtype=DATATYPE),
            )
        n28 = 28 * n
        packed_28n = sum_kernels.rho_packed_len(lay, n28)
        n_rho = lay.rho_words * packed_28n
        tag = prng_tag()
        ws = len(self.generators)
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled

        if (
            (prg_id := _c_dealer_prg_id(tag)) is not None
            and ws >= 2
            and 1 <= f2_w <= 4
            and step_c_enabled()
            and sum_kernels._sum_layout_c_compatible(lay, dealer=True)
            and (lib := _get_aes_lib())
        ):
            r_gens = [gen.next_offset(7 * n) for gen in self.generators]
            rho_gens = [gen.next_offset(n_rho) for gen in self.generators]
            m_key, m_off = self._local_gen.next_offset(n28)
            cdf_gens = [
                gen.next_offset(lay.cdf_words * n28)
                for gen in self.generators[1:]
            ]
            f2_gens = [
                gen.next_offset(28 * f2_w * n) for gen in self.generators[1:]
            ]
            e127_gens = [
                gen.next_offset(889 * n) for gen in self.generators[1:]
            ]
            re127_gens = [
                gen.next_offset(889 * n) for gen in self.generators[1:]
            ]

            keys = np.ascontiguousarray(
                np.concatenate([k for k, _ in r_gens]), dtype=np.uint64
            )
            m_key_np = np.ascontiguousarray(m_key, dtype=np.uint64)
            r_offs = np.asarray([int(o) for _, o in r_gens], dtype=np.uint64)
            rho_offs = np.asarray(
                [int(o) for _, o in rho_gens], dtype=np.uint64
            )
            cdf_offs = np.asarray(
                [int(o) for _, o in cdf_gens], dtype=np.uint64
            )
            f2_offs = np.asarray([int(o) for _, o in f2_gens], dtype=np.uint64)
            e127_offs = np.asarray(
                [int(o) for _, o in e127_gens], dtype=np.uint64
            )
            re127_offs = np.asarray(
                [int(o) for _, o in re127_gens], dtype=np.uint64
            )
            meta = sum_kernels._sum_layout_meta_np(lay)

            cdf_out, p_cdf = self._alloc_out(
                "r8_cdf", (lay.cdf_words, n28), np.int64
            )
            f2_out, p_f2 = self._alloc_out("r8_f2", (28, f2_w, n), np.int64)
            e127_out, p_e127 = self._alloc_out("r8_e127", (7, 127, n), np.int64)
            re127_out, p_re127 = self._alloc_out(
                "r8_re127", (7, 127, n), np.int64
            )

            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            rc = lib.prix_step_radix8_dealer_prg(
                keys.ctypes.data_as(u64_p),
                r_offs.ctypes.data_as(u64_p),
                rho_offs.ctypes.data_as(u64_p),
                m_key_np.ctypes.data_as(u64_p),
                ctypes.c_uint64(int(m_off)),
                cdf_offs.ctypes.data_as(u64_p),
                f2_offs.ctypes.data_as(u64_p),
                e127_offs.ctypes.data_as(u64_p),
                re127_offs.ctypes.data_as(u64_p),
                ctypes.c_size_t(ws),
                ctypes.c_size_t(n),
                ctypes.c_size_t(f2_w),
                meta.ctypes.data_as(i64_p),
                ctypes.c_size_t(meta.shape[0]),
                cdf_out.ctypes.data_as(i64_p),
                f2_out.ctypes.data_as(i64_p),
                e127_out.ctypes.data_as(i64_p),
                re127_out.ctypes.data_as(i64_p),
                ctypes.c_int(prg_id),
            )
            check_aes_rc(rc, "prix_step_radix8_dealer_prg")
            for arr, p in (
                (cdf_out, p_cdf),
                (f2_out, p_f2),
                (e127_out, p_e127),
                (re127_out, p_re127),
            ):
                if not p:
                    arr.setflags(write=False)
            return cdf_out, f2_out, e127_out, re127_out

        r_in = self._get_additive_prss((7, n))
        rho_acc = np.zeros((1, len(lay.l_ks), n28), dtype=np.uint64)
        with np.errstate(over="ignore"):
            for gen in self.generators:
                key, off0 = gen.next_offset(n_rho)
                raw = stream_np(
                    tag, key, off0, (1, lay.rho_words, packed_28n)
                ).view(np.int64)
                rho_acc += sum_kernels.unpack_rho_np(raw, lay, n=n28)
        slot_masks = np.asarray(
            [(1 << lk) - 1 for lk in lay.l_ks], dtype=np.uint64
        )
        rho_slots = rho_acc & slot_masks[None, :, None]
        m28 = self._draw_kbit((28, n), 1)

        r_segs = [-r_in[b - 1] for b in range(1, 8)]
        for a in range(1, 8):
            for b in range(a + 1, 8):
                r_segs.append(r_in[a - 1] - r_in[b - 1])
        r28 = jnp.concatenate(r_segs, axis=0)
        r28_u = jax.lax.bitcast_convert_type(r28, jnp.uint64)
        plane0_np = np.asarray(
            sum_kernels._build_plane0_words(r28_u, lay), dtype=np.uint64
        )
        cdf_part = np.zeros((lay.cdf_words, n28), dtype=np.uint64)
        for b, off_b in enumerate(lay.block_plane_offsets):
            cdf_part[off_b] = plane0_np[b]

        m28_u64 = jnp.asarray(m28.reshape(n28), dtype=jnp.uint64) & jnp.uint64(
            1
        )
        f2_full = np.array(
            sum_kernels.dealer_f2_lut_words_from_slots(
                r28_u, m28_u64, jnp.asarray(rho_slots[0]), lay
            )
            .reshape(f2_w, 28, n)
            .swapaxes(0, 1),
            dtype=np.uint64,
            copy=True,
        )
        priv_idx = np.asarray(
            step_comparisons._radix8_priv_idx_jit(
                jnp.asarray(m28, dtype=DATATYPE)
            ),
            dtype=np.int64,
        )
        r_in_np = np.asarray(r_in, dtype=np.int64)
        e127_part = np.zeros((7, 127, n), dtype=np.int64)
        re127_part = np.zeros((7, 127, n), dtype=np.int64)
        ar_n = np.arange(n)
        for i in range(7):
            mask_i = priv_idx[i] < 127
            e127_part[i, priv_idx[i, mask_i], ar_n[mask_i]] = 1
            re127_part[i, priv_idx[i, mask_i], ar_n[mask_i]] = r_in_np[
                i, mask_i
            ]

        cdf_gens = [
            gen.next_offset(lay.cdf_words * n28) for gen in self.generators[1:]
        ]
        f2_gens = [
            gen.next_offset(28 * f2_w * n) for gen in self.generators[1:]
        ]
        e127_gens = [gen.next_offset(889 * n) for gen in self.generators[1:]]
        re127_gens = [gen.next_offset(889 * n) for gen in self.generators[1:]]

        with np.errstate(over="ignore"):
            for (k_c, o_c), (k_f, o_f), (k_e, o_e), (k_r, o_r) in zip(
                cdf_gens, f2_gens, e127_gens, re127_gens, strict=True
            ):
                if tag in ("aes128-ni", "chacha12"):
                    cdf_blk = stream_soa_np(
                        tag, k_c, o_c, n28, 0, lay.cdf_words, n28
                    )
                else:
                    cdf_blk = stream_np(tag, k_c, o_c, (lay.cdf_words, n28))
                cdf_part = sum_kernels.sub_blocks_mod2l_np(
                    cdf_part, cdf_blk, lay
                )
                f2_full ^= stream_np(tag, k_f, o_f, (28, f2_w, n))
                e127_part -= stream_np(tag, k_e, o_e, (7, 127, n)).view(
                    np.int64
                )
                re127_part -= stream_np(tag, k_r, o_r, (7, 127, n)).view(
                    np.int64
                )

        cdf_out = cdf_part.view(np.int64)
        f2_out = f2_full.view(np.int64)
        for arr in (cdf_out, f2_out, e127_part, re127_part):
            arr.setflags(write=False)
        return cdf_out, f2_out, e127_part, re127_part

    def step_bior2r(
        self,
        n,
        j_depths,
        lut_size,
        cmp_nbits=0,
        k_cmp=0,
        chunk_bits=0,
        rem_shift=0,
    ):
        """Generate party 0's shares for 2-round NO-F Step bior LUT."""
        import ctypes

        from prix.random import prng_tag
        from prix.random import stream_np
        from prix.random import stream_soa_np
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled
        from prix.step import sum_kernels
        from prix.step import tele_kernels

        n_i = int(n)
        jd = tuple(int(j) for j in j_depths)
        k_wins = len(jd)
        s_sz = int(lut_size)
        c_nb = int(cmp_nbits)
        k_c = int(k_cmp)
        cb = int(chunk_bits)
        rs_i = int(rem_shift)
        k_lut_b = 4 if rs_i > 0 else 3
        base_w_b = 7 if rs_i > 0 else 6
        act_j = [j for j in jd if j > 0]
        n_act = len(act_j)

        lays_b = [
            sum_kernels.resolve_sum_layout_custom(
                j_k,
                "ars",
                k_masks=1,
                k_lut=k_lut_b,
                base_words=base_w_b,
                chunk_bits=cb,
            )
            for j_k in act_j
        ]
        lay_cmp = (
            sum_kernels.resolve_sum_layout(
                c_nb, cb, kind="ltz", mode=f"multi_{k_c}"
            )
            if k_c > 0
            else None
        )
        cmp_mode = f"multi_{k_c}" if k_c > 0 else ""

        if n_i == 0:
            e_empty = jnp.zeros((k_wins, 0, s_sz), dtype=DATATYPE)
            bb_list = tuple(
                jnp.zeros(
                    (lay.cdf_words + k_lut_b * lay.lut_words + 3, 0),
                    dtype=DATATYPE,
                )
                for lay in lays_b
            )
            cmp_empty = (
                jnp.zeros(
                    (sum_kernels.block_width(lay_cmp, cmp_mode), 0),
                    dtype=DATATYPE,
                )
                if lay_cmp is not None
                else None
            )
            if rs_i > 0:
                return (
                    e_empty,
                    bb_list,
                    cmp_empty,
                    jnp.zeros((rs_i + 1, 0), dtype=DATATYPE),
                )
            return e_empty, bb_list, cmp_empty

        tag = prng_tag()
        ws = len(self.generators)
        use_c = (
            rs_i == 0
            and (prg_id := _c_dealer_prg_id(tag)) is not None
            and ws >= 2
            and step_c_enabled()
            and all(
                sum_kernels._sum_layout_c_compatible(lb, dealer=True)
                for lb in lays_b
            )
            and (
                lay_cmp is None
                or sum_kernels._sum_layout_c_compatible(lay_cmp, dealer=True)
            )
            and (lib := _get_aes_lib())
        )

        if use_c:
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            r_gens = [gen.next_offset(n_i) for gen in self.generators]
            e_gens = [
                gen.next_offset(k_wins * n_i * s_sz)
                for gen in self.generators[1:]
            ]
            keys = np.ascontiguousarray(
                np.concatenate([k for k, _ in r_gens]), dtype=np.uint64
            )
            r_offs = np.asarray([int(o) for _, o in r_gens], dtype=np.uint64)
            e_out, p_e = self._alloc_out(
                "bior_e", (k_wins, n_i, s_sz), np.int64
            )
            for k_idx, j_k in enumerate(jd):
                e_offs_k = np.asarray(
                    [int(o) + k_idx * n_i * s_sz for _, o in e_gens],
                    dtype=np.uint64,
                )
                rc = lib.prix_one_hot_shifted_dealer_prg(
                    keys.ctypes.data_as(u64_p),
                    r_offs.ctypes.data_as(u64_p),
                    e_offs_k.ctypes.data_as(u64_p),
                    ctypes.c_size_t(ws),
                    ctypes.c_size_t(n_i),
                    ctypes.c_size_t(s_sz),
                    ctypes.c_uint32(j_k),
                    e_out[k_idx].ctypes.data_as(i64_p),
                    ctypes.c_int(prg_id),
                )
                check_aes_rc(rc, "prix_one_hot_shifted_dealer_prg")
            if not p_e:
                e_out.setflags(write=False)

            bb_list = []
            if n_act > 0:
                u_gens = [
                    gen.next_offset(n_act * 3 * n_i) for gen in self.generators
                ]
                for idx, (j_k, lay_b) in enumerate(
                    zip(act_j, lays_b, strict=True)
                ):
                    width_b = lay_b.cdf_words + 3 * lay_b.lut_words + 3
                    packed_n = sum_kernels.rho_packed_len(lay_b, n_i)
                    n_rho_b = lay_b.rho_words * packed_n
                    rho_gens = [
                        gen.next_offset(n_rho_b) for gen in self.generators
                    ]
                    blk_gens = [
                        gen.next_offset(width_b * n_i)
                        for gen in self.generators[1:]
                    ]
                    u_offs = np.asarray(
                        [int(o) + idx * 3 * n_i for _, o in u_gens],
                        dtype=np.uint64,
                    )
                    rho_offs = np.asarray(
                        [int(o) for _, o in rho_gens], dtype=np.uint64
                    )
                    blk_offs = np.asarray(
                        [int(o) for _, o in blk_gens], dtype=np.uint64
                    )
                    meta_b = sum_kernels._sum_layout_meta_np(lay_b)
                    bb_out, p_bb = self._alloc_out(
                        f"bior_bb_{idx}", (width_b, n_i), np.int64
                    )
                    rc = lib.prix_step_bior2r_borrow_dealer_prg(
                        keys.ctypes.data_as(u64_p),
                        r_offs.ctypes.data_as(u64_p),
                        u_offs.ctypes.data_as(u64_p),
                        rho_offs.ctypes.data_as(u64_p),
                        blk_offs.ctypes.data_as(u64_p),
                        ctypes.c_size_t(ws),
                        ctypes.c_size_t(n_i),
                        ctypes.c_uint32(j_k),
                        meta_b.ctypes.data_as(i64_p),
                        ctypes.c_size_t(meta_b.shape[0]),
                        bb_out.ctypes.data_as(i64_p),
                        ctypes.c_int(prg_id),
                    )
                    check_aes_rc(rc, "prix_step_bior2r_borrow_dealer_prg")
                    if not p_bb:
                        bb_out.setflags(write=False)
                    bb_list.append(bb_out)

            cmp_out = None
            if lay_cmp is not None:
                width_c = sum_kernels.block_width(lay_cmp, cmp_mode)
                packed_nc = sum_kernels.rho_packed_len(lay_cmp, n_i)
                n_rho_c = k_c * lay_cmp.rho_words * packed_nc
                rho_c_gens = [
                    gen.next_offset(n_rho_c) for gen in self.generators
                ]
                blk_c_gens = [
                    gen.next_offset(width_c * n_i)
                    for gen in self.generators[1:]
                ]
                rho_c_offs = np.asarray(
                    [int(o) for _, o in rho_c_gens], dtype=np.uint64
                )
                blk_c_offs = np.asarray(
                    [int(o) for _, o in blk_c_gens], dtype=np.uint64
                )
                meta_c = sum_kernels._sum_layout_meta_np(lay_cmp)
                cmp_out, p_cmp = self._alloc_out(
                    "bior_cmp", (width_c, n_i), np.int64
                )
                rc = lib.prix_step_sum_dealer_prg(
                    keys.ctypes.data_as(u64_p),
                    r_offs.ctypes.data_as(u64_p),
                    rho_c_offs.ctypes.data_as(u64_p),
                    blk_c_offs.ctypes.data_as(u64_p),
                    ctypes.c_size_t(ws),
                    ctypes.c_size_t(n_i),
                    ctypes.c_size_t(k_c),
                    ctypes.c_int(0),
                    meta_c.ctypes.data_as(i64_p),
                    ctypes.c_size_t(meta_c.shape[0]),
                    cmp_out.ctypes.data_as(i64_p),
                    ctypes.c_int(prg_id),
                )
                check_aes_rc(rc, "prix_step_sum_dealer_prg")
                if not p_cmp:
                    cmp_out.setflags(write=False)

            return e_out, tuple(bb_list), cmp_out

        # Portable Python/NumPy fallback with identical PRG offset order.
        r = self._get_additive_prss((n_i,))
        r_u = np.asarray(r, dtype=np.int64).view(np.uint64)
        e_gens = [
            gen.next_offset(k_wins * n_i * s_sz) for gen in self.generators[1:]
        ]
        e_out = np.zeros((k_wins, n_i, s_sz), dtype=np.uint64)
        with np.errstate(over="ignore"):
            for k_idx, j_k in enumerate(jd):
                r_hi = (
                    (r_u >> np.uint64(j_k)) if j_k < 64 else np.zeros_like(r_u)
                )
                if (s_sz & (s_sz - 1)) == 0:
                    rc = (np.uint64(0) - r_hi) & np.uint64(s_sz - 1)
                else:
                    rem = r_hi % np.uint64(s_sz)
                    rc = np.where(rem == 0, np.uint64(0), np.uint64(s_sz) - rem)
                e_out[k_idx, np.arange(n_i), rc] = np.uint64(1)
            for key_e, off_e in e_gens:
                e_out -= stream_np(tag, key_e, off_e, (k_wins, n_i, s_sz))
        e_out_i64 = e_out.view(np.int64)
        e_out_i64.setflags(write=False)

        u_t_np = None
        u_tele_words = None
        lay_t = None
        if rs_i > 0:
            lay_t = tele_kernels.resolve_tele_layout(rs_i, max_chunks=0)
            uk_t, uo_t = self._local_gen.next_offset(n_i)
            u_t_np = stream_np(tag, uk_t, uo_t, (n_i,)).view(np.int64)
            if lay_t.n_u_words > 0:
                uk_w, uo_w = self._local_gen.next_offset(lay_t.n_u_words * n_i)
                u_tele_words = stream_np(
                    tag, uk_w, uo_w, (lay_t.n_u_words, n_i)
                ).view(np.int64)
            else:
                u_tele_words = np.zeros((0, n_i), dtype=np.int64)

        bb_list = []
        if n_act > 0:
            u_all = self._get_additive_prss((n_act, 3, n_i))
            u_all_np = np.asarray(u_all, dtype=np.int64).view(np.uint64)
            for idx, (j_k, lay_b) in enumerate(zip(act_j, lays_b, strict=True)):
                width_b = lay_b.cdf_words + k_lut_b * lay_b.lut_words + 3
                packed_n = sum_kernels.rho_packed_len(lay_b, n_i)
                n_rho_b = lay_b.rho_words * packed_n
                rho_acc = np.zeros((1, len(lay_b.l_ks), n_i), dtype=np.uint64)
                with np.errstate(over="ignore"):
                    for gen in self.generators:
                        key, off0 = gen.next_offset(n_rho_b)
                        raw = stream_np(
                            tag, key, off0, (1, lay_b.rho_words, packed_n)
                        ).view(np.int64)
                        rho_acc += sum_kernels.unpack_rho_np(raw, lay_b, n=n_i)
                slot_masks = np.asarray(
                    [(1 << lk) - 1 for lk in lay_b.l_ks], dtype=np.uint64
                )
                rho_slots = jnp.asarray(
                    rho_acc & slot_masks[None, :, None], dtype=jnp.uint64
                )
                plane0_j = sum_kernels._build_plane0_words(
                    jnp.asarray(r_u), lay_b
                )
                plane0_np = np.asarray(plane0_j, dtype=np.uint64)
                cdf_part = np.zeros((lay_b.cdf_words, n_i), dtype=np.uint64)
                for b, off_b in enumerate(lay_b.block_plane_offsets):
                    cdf_part[off_b] = plane0_np[b]

                if rs_i > 0:
                    with np.errstate(over="ignore"):
                        r_eff_np = (
                            (r_u & np.uint64((1 << j_k) - 1)) >> np.uint64(rs_i)
                        ).view(np.int64) + u_t_np
                    r_eff_j = jnp.asarray(r_eff_np, dtype=DATATYPE)
                else:
                    r_eff_j = jnp.asarray(
                        r_u & np.uint64((1 << j_k) - 1), dtype=DATATYPE
                    )
                up = jnp.asarray(u_all_np[idx, 0], dtype=DATATYPE)
                uq = jnp.asarray(u_all_np[idx, 1], dtype=DATATYPE)
                ur = jnp.asarray(u_all_np[idx, 2], dtype=DATATYPE)
                v = uq - ur * r_eff_j
                u_pr = up * r_eff_j

                t0_rows = []
                t1_rows = []
                t2_rows = []
                t3_rows = []
                for k_b, (lk, theta_k) in enumerate(
                    zip(lay_b.l_ks, lay_b.theta_ks, strict=True)
                ):
                    t0_rows.append(
                        sum_kernels._build_lut_rows(
                            rho_slots[0, k_b], lk, theta_k, False
                        )
                    )
                    t1_rows.append(
                        sum_kernels._build_lut_rows(
                            rho_slots[0, k_b], lk, theta_k, False, scale=r_eff_j
                        )
                    )
                    t2_rows.append(
                        sum_kernels._build_lut_rows(
                            rho_slots[0, k_b], lk, theta_k, False, scale=v
                        )
                    )
                    if rs_i > 0:
                        t3_rows.append(
                            sum_kernels._build_lut_rows(
                                rho_slots[0, k_b],
                                lk,
                                theta_k,
                                False,
                                scale=ur,
                            )
                        )
                arith_j = jnp.concatenate(
                    t0_rows
                    + t1_rows
                    + t2_rows
                    + t3_rows
                    + [r_eff_j[None, :], v[None, :], u_pr[None, :]],
                    axis=0,
                )
                arith_part = np.array(arith_j, dtype=np.int64, copy=True)
                bb_gens = [
                    gen.next_offset(width_b * n_i)
                    for gen in self.generators[1:]
                ]
                with np.errstate(over="ignore"):
                    for k_b, o_b in bb_gens:
                        if tag in ("aes128-ni", "chacha12"):
                            blk = stream_soa_np(
                                tag, k_b, o_b, n_i, 0, width_b, n_i
                            )
                            cdf_blk = blk[: lay_b.cdf_words]
                            arith_blk = blk[lay_b.cdf_words :]
                        else:
                            blk = stream_np(tag, k_b, o_b, (width_b, n_i))
                            cdf_blk = blk[: lay_b.cdf_words]
                            arith_blk = blk[lay_b.cdf_words :]
                        cdf_part = sum_kernels.sub_blocks_mod2l_np(
                            cdf_part, cdf_blk, lay_b
                        )
                        arith_part -= arith_blk.view(np.int64)
                bb_out = np.empty((width_b, n_i), dtype=np.int64)
                bb_out[: lay_b.cdf_words] = cdf_part.view(np.int64)
                bb_out[lay_b.cdf_words :] = arith_part
                bb_out.setflags(write=False)
                bb_list.append(bb_out)

        cmp_out = None
        if lay_cmp is not None:
            width_c = sum_kernels.block_width(lay_cmp, cmp_mode)
            packed_nc = sum_kernels.rho_packed_len(lay_cmp, n_i)
            n_rho_c = k_c * lay_cmp.rho_words * packed_nc
            rho_acc = np.zeros((k_c, len(lay_cmp.l_ks), n_i), dtype=np.uint64)
            with np.errstate(over="ignore"):
                for gen in self.generators:
                    key, off0 = gen.next_offset(n_rho_c)
                    raw = stream_np(
                        tag, key, off0, (k_c, lay_cmp.rho_words, packed_nc)
                    ).view(np.int64)
                    rho_acc += sum_kernels.unpack_rho_np(raw, lay_cmp, n=n_i)
            slot_masks_c = np.asarray(
                [(1 << lk) - 1 for lk in lay_cmp.l_ks], dtype=np.uint64
            )
            rho_slots_c = jnp.asarray(
                rho_acc & slot_masks_c[None, :, None], dtype=jnp.uint64
            )
            plane0_c, arith_c = sum_kernels.dealer_material_parts_from_slots(
                r, rho_slots_c, lay_cmp, cmp_mode
            )
            plane0_c_np = np.asarray(plane0_c, dtype=np.uint64)
            arith_c_part = np.array(arith_c, dtype=np.int64, copy=True)
            cdf_c_part = np.zeros((lay_cmp.cdf_words, n_i), dtype=np.uint64)
            for b, off_b in enumerate(lay_cmp.block_plane_offsets):
                cdf_c_part[off_b] = plane0_c_np[b]
            prss_c_gens = [
                gen.next_offset(width_c * n_i) for gen in self.generators[1:]
            ]
            with np.errstate(over="ignore"):
                for key_c, off_c in prss_c_gens:
                    if tag in ("aes128-ni", "chacha12"):
                        blk = stream_soa_np(
                            tag, key_c, off_c, n_i, 0, width_c, n_i
                        )
                    else:
                        blk = stream_np(tag, key_c, off_c, (width_c, n_i))
                    cdf_c_part = sum_kernels.sub_blocks_mod2l_np(
                        cdf_c_part, blk[: lay_cmp.cdf_words], lay_cmp
                    )
                    arith_c_part -= blk[lay_cmp.cdf_words :].view(np.int64)
            cmp_out = np.empty((width_c, n_i), dtype=np.int64)
            cmp_out[: lay_cmp.cdf_words] = cdf_c_part.view(np.int64)
            cmp_out[lay_cmp.cdf_words :] = arith_c_part
            cmp_out.setflags(write=False)

        if rs_i > 0:
            blk_t = np.array(
                tele_kernels.dealer_material_np(r, u_tele_words, lay_t),
                dtype=np.int64,
                copy=True,
            )
            r_hi_np = (r_u >> np.uint64(rs_i)).view(np.int64)
            tele_out = np.empty((rs_i + 1, n_i), dtype=np.int64)
            with np.errstate(over="ignore"):
                tele_out[0] = blk_t[0] - r_hi_np - u_t_np
                tele_out[1:] = blk_t[2:]
                t_gens = [
                    gen.next_offset((rs_i + 1) * n_i)
                    for gen in self.generators[1:]
                ]
                for key_t, off_t in t_gens:
                    tele_out -= stream_np(
                        tag, key_t, off_t, (rs_i + 1, n_i)
                    ).view(np.int64)
            tele_out.setflags(write=False)
            return e_out_i64, tuple(bb_list), cmp_out, tele_out
        return e_out_i64, tuple(bb_list), cmp_out

    def step_y0_gate(
        self,
        n,
        lut_size,
        j_bits,
        cmp_nbits,
        k_cmp,
        s_in=0,
        with_x_mask=False,
        chunk_bits=0,
    ):
        """Generate party 0's shares for 2-round step_prob Y0 gate."""
        import ctypes

        from prix.random import prng_tag
        from prix.random import stream_np
        from prix.random import stream_soa_np
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled
        from prix.step import sum_kernels

        n_i = int(n)
        s_sz = int(lut_size)
        j_i = int(j_bits)
        c_nb = int(cmp_nbits)
        k_c = int(k_cmp)
        s_in_i = int(s_in)
        wx = bool(with_x_mask)
        cb = int(chunk_bits)
        n_sc = 7 if wx else 5
        base_words = 9 if wx else 7
        lay_cmp = sum_kernels.resolve_sum_layout_custom(
            c_nb,
            "ltz",
            k_masks=k_c,
            k_lut=3 * k_c,
            base_words=base_words,
            chunk_bits=cb,
        )
        width_c = lay_cmp.cdf_words + n_sc + 3 * k_c * lay_cmp.lut_words

        if n_i == 0:
            e_z = jnp.zeros((0, s_sz), dtype=DATATYPE)
            blk_z = jnp.zeros((width_c, 0), dtype=DATATYPE)
            if s_in_i > 0:
                z = jnp.zeros((0,), dtype=DATATYPE)
                return e_z, blk_z, z, z, z
            return e_z, blk_z

        tag = prng_tag()
        ws = len(self.generators)
        n_u = 3 if wx else 2
        packed_n = sum_kernels.rho_packed_len(lay_cmp, n_i)
        n_rho = k_c * lay_cmp.rho_words * packed_n
        use_c = (
            (prg_id := _c_dealer_prg_id(tag)) is not None
            and ws >= 2
            and step_c_enabled()
            and sum_kernels._sum_layout_c_compatible(lay_cmp, dealer=True)
            and (lib := _get_aes_lib())
        )
        if use_c:
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            u_gens = [gen.next_offset(n_u * n_i) for gen in self.generators]
            rho_gens = [gen.next_offset(n_rho) for gen in self.generators]
            keys = np.ascontiguousarray(
                np.concatenate([k for k, _ in u_gens]), dtype=np.uint64
            )
            u_offs = np.asarray([int(o) for _, o in u_gens], dtype=np.uint64)
            rho_offs = np.asarray(
                [int(o) for _, o in rho_gens], dtype=np.uint64
            )

            if s_in_i == 0:
                r_gens = [gen.next_offset(n_i) for gen in self.generators]
                r_offs = np.asarray(
                    [int(o) for _, o in r_gens], dtype=np.uint64
                )
                r_offs_p = r_offs.ctypes.data_as(u64_p)
                m_key_np = np.zeros((2,), dtype=np.uint64)
                m_key_p = ctypes.POINTER(ctypes.c_uint64)()
                m_off = 0
            else:
                r_offs_p = ctypes.POINTER(ctypes.c_uint64)()
                m_key, m_off = self._local_gen.next_offset(3 * n_i)
                m_key_np = np.ascontiguousarray(m_key, dtype=np.uint64)
                m_key_p = m_key_np.ctypes.data_as(u64_p)

            e_gens = [
                gen.next_offset(n_i * s_sz) for gen in self.generators[1:]
            ]
            blk_gens = [
                gen.next_offset(width_c * n_i) for gen in self.generators[1:]
            ]
            e_offs = np.asarray([int(o) for _, o in e_gens], dtype=np.uint64)
            blk_offs = np.asarray(
                [int(o) for _, o in blk_gens], dtype=np.uint64
            )
            e_out, p_e = self._alloc_out("y0_e", (n_i, s_sz), np.int64)
            blk_out, p_blk = self._alloc_out("y0_blk", (width_c, n_i), np.int64)

            if s_in_i > 0:
                r_out_gens = [
                    gen.next_offset(n_i) for gen in self.generators[1:]
                ]
                rmask_gens = [
                    gen.next_offset(n_i) for gen in self.generators[1:]
                ]
                bwrap_gens = [
                    gen.next_offset(n_i) for gen in self.generators[1:]
                ]
                r_out_offs = np.asarray(
                    [int(o) for _, o in r_out_gens], dtype=np.uint64
                )
                rmask_offs = np.asarray(
                    [int(o) for _, o in rmask_gens], dtype=np.uint64
                )
                bwrap_offs = np.asarray(
                    [int(o) for _, o in bwrap_gens], dtype=np.uint64
                )
                r_out, p_ro = self._alloc_out("y0_ro", (n_i,), np.int64)
                rmask_out, p_rm = self._alloc_out("y0_rm", (n_i,), np.int64)
                bwrap_out, p_bw = self._alloc_out("y0_bw", (n_i,), np.int64)
                ro_offs_p = r_out_offs.ctypes.data_as(u64_p)
                rm_offs_p = rmask_offs.ctypes.data_as(u64_p)
                bw_offs_p = bwrap_offs.ctypes.data_as(u64_p)
                ro_p = r_out.ctypes.data_as(i64_p)
                rm_p = rmask_out.ctypes.data_as(i64_p)
                bw_p = bwrap_out.ctypes.data_as(i64_p)
            else:
                ro_offs_p = ctypes.POINTER(ctypes.c_uint64)()
                rm_offs_p = ctypes.POINTER(ctypes.c_uint64)()
                bw_offs_p = ctypes.POINTER(ctypes.c_uint64)()
                ro_p = ctypes.POINTER(ctypes.c_int64)()
                rm_p = ctypes.POINTER(ctypes.c_int64)()
                bw_p = ctypes.POINTER(ctypes.c_int64)()

            meta_c = sum_kernels._sum_layout_meta_np(lay_cmp)
            rc = lib.prix_step_y0_gate_dealer_prg(
                keys.ctypes.data_as(u64_p),
                u_offs.ctypes.data_as(u64_p),
                rho_offs.ctypes.data_as(u64_p),
                r_offs_p,
                m_key_p,
                ctypes.c_uint64(int(m_off)),
                e_offs.ctypes.data_as(u64_p),
                blk_offs.ctypes.data_as(u64_p),
                ro_offs_p,
                rm_offs_p,
                bw_offs_p,
                ctypes.c_size_t(ws),
                ctypes.c_size_t(n_i),
                ctypes.c_size_t(s_sz),
                ctypes.c_uint32(j_i),
                ctypes.c_size_t(k_c),
                ctypes.c_uint32(s_in_i),
                ctypes.c_int(int(wx)),
                meta_c.ctypes.data_as(i64_p),
                ctypes.c_size_t(meta_c.shape[0]),
                e_out.ctypes.data_as(i64_p),
                blk_out.ctypes.data_as(i64_p),
                ro_p,
                rm_p,
                bw_p,
                ctypes.c_int(prg_id),
            )
            check_aes_rc(rc, "prix_step_y0_gate_dealer_prg")
            if not p_e:
                e_out.setflags(write=False)
            if not p_blk:
                blk_out.setflags(write=False)
            if s_in_i > 0:
                for arr, p in (
                    (r_out, p_ro),
                    (rmask_out, p_rm),
                    (bwrap_out, p_bw),
                ):
                    if not p:
                        arr.setflags(write=False)
                return e_out, blk_out, r_out, rmask_out, bwrap_out
            return e_out, blk_out

        # Portable Python/NumPy fallback matching exact PRG offset order.
        u_mask = self._get_additive_prss((n_u, n_i))
        rho_acc = np.zeros((k_c, len(lay_cmp.l_ks), n_i), dtype=np.uint64)
        with np.errstate(over="ignore"):
            for gen in self.generators:
                key, off0 = gen.next_offset(n_rho)
                raw = stream_np(
                    tag, key, off0, (k_c, lay_cmp.rho_words, packed_n)
                ).view(np.int64)
                rho_acc += sum_kernels.unpack_rho_np(raw, lay_cmp, n=n_i)
        slot_masks = np.asarray(
            [(1 << lk) - 1 for lk in lay_cmp.l_ks], dtype=np.uint64
        )
        rho_slots = jnp.asarray(
            rho_acc & slot_masks[None, :, None], dtype=jnp.uint64
        )
        if s_in_i == 0:
            r = self._get_additive_prss((n_i,))
            r_u = np.asarray(r, dtype=np.int64).view(np.uint64)
            r_j = jnp.asarray(r, dtype=DATATYPE)
        else:
            raw_m = np.asarray(
                generate_random_ring_element(
                    (3, n_i), generator=self._local_gen
                ),
                dtype=np.int64,
            ).view(np.uint64)
            r_u = raw_m[0] & np.uint64((1 << (62 - s_in_i)) - 1)
            b_wrap = raw_m[1] & np.uint64(1)
            r_lo_in = raw_m[2] & np.uint64((1 << s_in_i) - 1)
            r_mask_u = (
                (b_wrap << np.uint64(62)) + (r_u << np.uint64(s_in_i)) + r_lo_in
            )
            r_j = jnp.asarray(r_u.view(np.int64), dtype=DATATYPE)

        e_gens = [gen.next_offset(n_i * s_sz) for gen in self.generators[1:]]
        blk_gens = [
            gen.next_offset(width_c * n_i) for gen in self.generators[1:]
        ]
        e_out = np.zeros((n_i, s_sz), dtype=np.uint64)
        with np.errstate(over="ignore"):
            r_hi = (r_u >> np.uint64(j_i)) if j_i < 64 else np.zeros_like(r_u)
            if (s_sz & (s_sz - 1)) == 0:
                rc = (np.uint64(0) - r_hi) & np.uint64(s_sz - 1)
            else:
                rem = r_hi % np.uint64(s_sz)
                rc = np.where(rem == 0, np.uint64(0), np.uint64(s_sz) - rem)
            e_out[np.arange(n_i), rc] = np.uint64(1)
            for key_e, off_e in e_gens:
                e_out -= stream_np(tag, key_e, off_e, (n_i, s_sz))
        e_out_i64 = e_out.view(np.int64)

        r_u_j = jax.lax.bitcast_convert_type(r_j, jnp.uint64)
        plane0_np = np.asarray(
            sum_kernels._build_plane0_words(r_u_j, lay_cmp), dtype=np.uint64
        )
        cdf_part = np.zeros((lay_cmp.cdf_words, n_i), dtype=np.uint64)
        for b, off_b in enumerate(lay_cmp.block_plane_offsets):
            cdf_part[off_b] = plane0_np[b]

        q = ((r_u_j >> jnp.uint64(c_nb - 1)) & jnp.uint64(1)).astype(DATATYPE)
        sign_q = 1 - 2 * q
        r_lo = jax.lax.bitcast_convert_type(
            r_u_j & jnp.uint64((1 << j_i) - 1), DATATYPE
        )
        ua = jnp.asarray(u_mask[0], dtype=DATATYPE)
        ub = jnp.asarray(u_mask[1], dtype=DATATYPE)
        v0 = ua - ub * r_lo
        sc_rows = [q, r_lo, r_lo * q, v0, v0 * q]
        if wx:
            ux = jnp.asarray(u_mask[2], dtype=DATATYPE)
            v1 = v0 - ux
            sc_rows.extend([v1, v1 * q])
        rows = [row[None, :] for row in sc_rows]
        for t in range(k_c):
            vt = v1 if (wx and t == 1) else v0
            for sc in (sign_q, r_lo * sign_q, vt * sign_q):
                for kb, (lk, theta_k) in enumerate(
                    zip(lay_cmp.l_ks, lay_cmp.theta_ks, strict=True)
                ):
                    rows.append(
                        sum_kernels._build_lut_rows(
                            rho_slots[t, kb], lk, theta_k, False, scale=sc
                        )
                    )
        arith_part = np.array(
            jnp.concatenate(rows, axis=0), dtype=np.int64, copy=True
        )
        with np.errstate(over="ignore"):
            for key_b, off_b in blk_gens:
                if tag in ("aes128-ni", "chacha12"):
                    blk = stream_soa_np(tag, key_b, off_b, n_i, 0, width_c, n_i)
                else:
                    blk = stream_np(tag, key_b, off_b, (width_c, n_i))
                cdf_part = sum_kernels.sub_blocks_mod2l_np(
                    cdf_part, blk[: lay_cmp.cdf_words], lay_cmp
                )
                arith_part -= blk[lay_cmp.cdf_words :].view(np.int64)
        blk_out = np.empty((width_c, n_i), dtype=np.int64)
        blk_out[: lay_cmp.cdf_words] = cdf_part.view(np.int64)
        blk_out[lay_cmp.cdf_words :] = arith_part
        e_out_i64.setflags(write=False)
        blk_out.setflags(write=False)

        if s_in_i > 0:
            r_out = np.array(r_u.view(np.int64), dtype=np.int64, copy=True)
            rmask_out = np.array(
                r_mask_u.view(np.int64), dtype=np.int64, copy=True
            )
            bwrap_out = np.array(
                b_wrap.view(np.int64), dtype=np.int64, copy=True
            )
            with np.errstate(over="ignore"):
                r_out -= np.asarray(
                    self._get_additive_prss((n_i,), remove_rank=True),
                    dtype=np.int64,
                )
                rmask_out -= np.asarray(
                    self._get_additive_prss((n_i,), remove_rank=True),
                    dtype=np.int64,
                )
                bwrap_out -= np.asarray(
                    self._get_additive_prss((n_i,), remove_rank=True),
                    dtype=np.int64,
                )
            for arr in (r_out, rmask_out, bwrap_out):
                arr.setflags(write=False)
            return e_out_i64, blk_out, r_out, rmask_out, bwrap_out

        return e_out_i64, blk_out

    def step_y0_multi_gate(
        self,
        n,
        lut_size,
        j_depths,
        cmp_nbits,
        k_cmp,
        saturate,
        s_in=0,
        chunk_bits=0,
    ):
        """Generate party 0's shares for multi-window 2r step_prob Y0 gate."""
        from prix.random import prng_tag
        from prix.random import stream_np
        from prix.random import stream_soa_np
        from prix.step import sum_kernels

        n_i = int(n)
        s_sz = int(lut_size)
        jd_t = tuple(int(j) for j in j_depths)
        k_wins = len(jd_t)
        d_shifts = tuple(max(0, j - 12) for j in jd_t)
        w_los = tuple(j - d for j, d in zip(jd_t, d_shifts, strict=True))
        c_nb = int(cmp_nbits)
        k_c = int(k_cmp)
        sat = bool(saturate)
        s_in_i = int(s_in)
        cb = int(chunk_bits)
        n_lut_blocks = 4 * (k_wins - 1) + (6 if sat else 0)
        n_sc = 1 + 2 * k_wins + 2 * k_c + (0 if sat else 1)
        base_words = 2 + n_sc
        lay_cmp = sum_kernels.resolve_sum_layout_custom(
            c_nb,
            "ltz",
            k_masks=k_c,
            k_lut=n_lut_blocks,
            base_words=base_words,
            chunk_bits=cb,
        )
        width_c = lay_cmp.cdf_words + n_sc + n_lut_blocks * lay_cmp.lut_words

        if n_i == 0:
            e_z = jnp.zeros((k_wins, 0, s_sz), dtype=DATATYPE)
            blk_z = jnp.zeros((width_c, 0), dtype=DATATYPE)
            if s_in_i > 0:
                return e_z, blk_z, jnp.zeros((0,), dtype=DATATYPE)
            return e_z, blk_z

        tag = prng_tag()
        ws = len(self.generators)
        packed_n = sum_kernels.rho_packed_len(lay_cmp, n_i)
        n_rho = k_c * lay_cmp.rho_words * packed_n
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled

        exp_kc = (k_wins - 1) + (2 if sat else 0)
        if (
            (prg_id := _c_dealer_prg_id(tag)) is not None
            and ws >= 2
            and s_sz >= 1
            and 1 <= k_wins <= 16
            and 1 <= k_c <= 16
            and k_c == exp_kc
            and (s_in_i == 0 or s_in_i < 62)
            and step_c_enabled()
            and sum_kernels._sum_layout_c_compatible(lay_cmp, dealer=True)
            and (lib := _get_aes_lib())
        ):
            u_gens = [
                gen.next_offset(k_wins * 2 * n_i) for gen in self.generators
            ]
            rho_gens = [gen.next_offset(n_rho) for gen in self.generators]
            if s_in_i == 0:
                r_gens = [gen.next_offset(n_i) for gen in self.generators]
                m_key = m_off = None
            else:
                r_gens = None
                m_key, m_off = self._local_gen.next_offset(2 * n_i)
            e_gens = [
                gen.next_offset(k_wins * n_i * s_sz)
                for gen in self.generators[1:]
            ]
            blk_gens = [
                gen.next_offset(width_c * n_i) for gen in self.generators[1:]
            ]
            rmask_gens = (
                [gen.next_offset(n_i) for gen in self.generators[1:]]
                if s_in_i > 0
                else None
            )

            keys = np.ascontiguousarray(
                np.concatenate([k for k, _ in u_gens]), dtype=np.uint64
            )
            u_offs = np.asarray([int(o) for _, o in u_gens], dtype=np.uint64)
            rho_offs = np.asarray(
                [int(o) for _, o in rho_gens], dtype=np.uint64
            )
            e_offs = np.asarray([int(o) for _, o in e_gens], dtype=np.uint64)
            blk_offs = np.asarray(
                [int(o) for _, o in blk_gens], dtype=np.uint64
            )
            jd_u32 = np.asarray(jd_t, dtype=np.uint32)
            ds_u32 = np.asarray(d_shifts, dtype=np.uint32)
            wl_u32 = np.asarray(w_los, dtype=np.uint32)
            meta_c = sum_kernels._sum_layout_meta_np(lay_cmp)

            e_out, p_e = self._alloc_out("y0m_e", (k_wins, n_i, s_sz), np.int64)
            blk_out, p_blk = self._alloc_out(
                "y0m_blk", (width_c, n_i), np.int64
            )

            u64_p = ctypes.POINTER(ctypes.c_uint64)
            u32_p = ctypes.POINTER(ctypes.c_uint32)
            i64_p = ctypes.POINTER(ctypes.c_int64)

            if s_in_i == 0:
                r_offs = np.asarray(
                    [int(o) for _, o in r_gens], dtype=np.uint64
                )
                r_offs_p = r_offs.ctypes.data_as(u64_p)
                m_key_p = None
                m_off_u = 0
                rm_offs_p = None
                rm_out_p = None
                rmask_out = None
                p_rm = True
            else:
                r_offs_p = None
                m_key_np = np.ascontiguousarray(m_key, dtype=np.uint64)
                m_key_p = m_key_np.ctypes.data_as(u64_p)
                m_off_u = int(m_off)
                rm_offs = np.asarray(
                    [int(o) for _, o in rmask_gens], dtype=np.uint64
                )
                rm_offs_p = rm_offs.ctypes.data_as(u64_p)
                rmask_out, p_rm = self._alloc_out("y0m_rm", (n_i,), np.int64)
                rm_out_p = rmask_out.ctypes.data_as(i64_p)

            rc = lib.prix_step_y0_multi_gate_dealer_prg(
                keys.ctypes.data_as(u64_p),
                u_offs.ctypes.data_as(u64_p),
                rho_offs.ctypes.data_as(u64_p),
                r_offs_p,
                m_key_p,
                ctypes.c_uint64(m_off_u),
                e_offs.ctypes.data_as(u64_p),
                blk_offs.ctypes.data_as(u64_p),
                rm_offs_p,
                ctypes.c_size_t(ws),
                ctypes.c_size_t(n_i),
                ctypes.c_size_t(k_wins),
                ctypes.c_size_t(s_sz),
                jd_u32.ctypes.data_as(u32_p),
                ds_u32.ctypes.data_as(u32_p),
                wl_u32.ctypes.data_as(u32_p),
                ctypes.c_size_t(k_c),
                ctypes.c_int(1 if sat else 0),
                ctypes.c_uint32(s_in_i),
                meta_c.ctypes.data_as(i64_p),
                ctypes.c_size_t(meta_c.shape[0]),
                e_out.ctypes.data_as(i64_p),
                blk_out.ctypes.data_as(i64_p),
                rm_out_p,
                ctypes.c_int(prg_id),
            )
            check_aes_rc(rc, "prix_step_y0_multi_gate_dealer_prg")
            if not p_e:
                e_out.setflags(write=False)
            if not p_blk:
                blk_out.setflags(write=False)
            if s_in_i > 0:
                if not p_rm:
                    rmask_out.setflags(write=False)
                return e_out, blk_out, rmask_out
            return e_out, blk_out

        u_mask = self._get_additive_prss((k_wins, 2, n_i))
        rho_acc = np.zeros((k_c, len(lay_cmp.l_ks), n_i), dtype=np.uint64)
        with np.errstate(over="ignore"):
            for gen in self.generators:
                key, off0 = gen.next_offset(n_rho)
                raw = stream_np(
                    tag, key, off0, (k_c, lay_cmp.rho_words, packed_n)
                ).view(np.int64)
                rho_acc += sum_kernels.unpack_rho_np(raw, lay_cmp, n=n_i)
        slot_masks = np.asarray(
            [(1 << lk) - 1 for lk in lay_cmp.l_ks], dtype=np.uint64
        )
        rho_slots = jnp.asarray(
            rho_acc & slot_masks[None, :, None], dtype=jnp.uint64
        )
        if s_in_i == 0:
            r = self._get_additive_prss((n_i,))
            r_u = np.asarray(r, dtype=np.int64).view(np.uint64)
            r_j = jnp.asarray(r, dtype=DATATYPE)
        else:
            raw_m = np.asarray(
                generate_random_ring_element(
                    (2, n_i), generator=self._local_gen
                ),
                dtype=np.int64,
            ).view(np.uint64)
            r_u = raw_m[0] & np.uint64((1 << (62 - s_in_i)) - 1)
            r_lo_in = raw_m[1] & np.uint64((1 << s_in_i) - 1)
            r_mask_u = (r_u << np.uint64(s_in_i)) + r_lo_in
            r_j = jnp.asarray(r_u.view(np.int64), dtype=DATATYPE)

        e_gens = [
            gen.next_offset(k_wins * n_i * s_sz) for gen in self.generators[1:]
        ]
        blk_gens = [
            gen.next_offset(width_c * n_i) for gen in self.generators[1:]
        ]
        e_out = np.zeros((k_wins, n_i, s_sz), dtype=np.uint64)
        with np.errstate(over="ignore"):
            ar_n = np.arange(n_i)
            for k in range(k_wins):
                j_k = int(jd_t[k])
                r_hi = (
                    (r_u >> np.uint64(j_k)) if j_k < 64 else np.zeros_like(r_u)
                )
                if (s_sz & (s_sz - 1)) == 0:
                    rc = (np.uint64(0) - r_hi) & np.uint64(s_sz - 1)
                else:
                    rem = r_hi % np.uint64(s_sz)
                    rc = np.where(rem == 0, np.uint64(0), np.uint64(s_sz) - rem)
                e_out[k, ar_n, rc] = np.uint64(1)
            for key_e, off_e in e_gens:
                e_out -= stream_np(tag, key_e, off_e, (k_wins, n_i, s_sz))
        e_out_i64 = e_out.view(np.int64)

        r_u_j = jax.lax.bitcast_convert_type(r_j, jnp.uint64)
        plane0_j, arith_j = _y0_multi_arith_part_jit(
            r_u_j, u_mask, rho_slots, d_shifts, w_los, c_nb, sat, lay_cmp
        )
        plane0_np = np.asarray(plane0_j, dtype=np.uint64)
        cdf_part = np.zeros((lay_cmp.cdf_words, n_i), dtype=np.uint64)
        for b, off_b in enumerate(lay_cmp.block_plane_offsets):
            cdf_part[off_b] = plane0_np[b]
        arith_part = np.array(arith_j, dtype=np.int64, copy=True)
        with np.errstate(over="ignore"):
            for key_b, off_b in blk_gens:
                if tag in ("aes128-ni", "chacha12"):
                    blk = stream_soa_np(tag, key_b, off_b, n_i, 0, width_c, n_i)
                else:
                    blk = stream_np(tag, key_b, off_b, (width_c, n_i))
                cdf_part = sum_kernels.sub_blocks_mod2l_np(
                    cdf_part, blk[: lay_cmp.cdf_words], lay_cmp
                )
                arith_part -= blk[lay_cmp.cdf_words :].view(np.int64)
        blk_out = np.empty((width_c, n_i), dtype=np.int64)
        blk_out[: lay_cmp.cdf_words] = cdf_part.view(np.int64)
        blk_out[lay_cmp.cdf_words :] = arith_part
        e_out_i64.setflags(write=False)
        blk_out.setflags(write=False)

        if s_in_i > 0:
            rmask_out = np.array(
                r_mask_u.view(np.int64), dtype=np.int64, copy=True
            )
            with np.errstate(over="ignore"):
                rmask_out -= np.asarray(
                    self._get_additive_prss((n_i,), remove_rank=True),
                    dtype=np.int64,
                )
            rmask_out.setflags(write=False)
            return e_out_i64, blk_out, rmask_out

        return e_out_i64, blk_out

    def step_spline_f2(self, n, cmp_nbits, k_thresh, max_chunk_bits=0):
        """Generate party 0's shares for 3r exact F2-Step Spline Gate."""
        from prix.random import prng_tag
        from prix.random import stream_np
        from prix.random import stream_soa_np
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled
        from prix.step import spline as step_spline
        from prix.step import sum_kernels

        n_i = int(n)
        c_nb = int(cmp_nbits)
        k_t = int(k_thresh)
        mcb = int(max_chunk_bits)
        lay = step_spline.resolve_step_spline_f2_layout(c_nb, mcb)
        f2_b, f2_w1, per_w, n_f2w = step_spline.f2_spline_lut_packing(lay, k_t)
        if n_i == 0:
            return (
                jnp.zeros((lay.cdf_words, 0), dtype=DATATYPE),
                jnp.zeros((n_f2w, 0), dtype=DATATYPE),
                jnp.zeros((k_t, 0), dtype=DATATYPE),
                jnp.zeros((k_t, 0), dtype=DATATYPE),
            )

        tag = prng_tag()
        ws = len(self.generators)
        packed_n = sum_kernels.rho_packed_len(lay, n_i)
        n_rho = k_t * lay.rho_words * packed_n
        use_c = (
            (prg_id := _c_dealer_prg_id(tag)) is not None
            and ws >= 2
            and k_t > 0
            and step_c_enabled()
            and sum_kernels._sum_layout_c_compatible(lay, dealer=True)
            and (lib := _get_aes_lib())
        )
        if use_c:
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            r_gens = [gen.next_offset(n_i) for gen in self.generators]
            rho_gens = [gen.next_offset(n_rho) for gen in self.generators]
            m_key, m_off = self._local_gen.next_offset(k_t * n_i)
            cdf_gens = [
                gen.next_offset(lay.cdf_words * n_i)
                for gen in self.generators[1:]
            ]
            f2_gens = [
                gen.next_offset(n_f2w * n_i) for gen in self.generators[1:]
            ]
            m_out_gens = [
                gen.next_offset(k_t * n_i) for gen in self.generators[1:]
            ]
            rm_out_gens = [
                gen.next_offset(k_t * n_i) for gen in self.generators[1:]
            ]
            keys = np.ascontiguousarray(
                np.concatenate([k for k, _ in r_gens]), dtype=np.uint64
            )
            r_offs = np.asarray([int(o) for _, o in r_gens], dtype=np.uint64)
            rho_offs = np.asarray(
                [int(o) for _, o in rho_gens], dtype=np.uint64
            )
            m_key_np = np.ascontiguousarray(m_key, dtype=np.uint64)
            cdf_offs = np.asarray(
                [int(o) for _, o in cdf_gens], dtype=np.uint64
            )
            f2_offs = np.asarray([int(o) for _, o in f2_gens], dtype=np.uint64)
            m_out_offs = np.asarray(
                [int(o) for _, o in m_out_gens], dtype=np.uint64
            )
            rm_out_offs = np.asarray(
                [int(o) for _, o in rm_out_gens], dtype=np.uint64
            )
            cdf_out, p_cdf = self._alloc_out(
                "sp_f2_cdf", (lay.cdf_words, n_i), np.int64
            )
            f2_out, p_f2 = self._alloc_out("sp_f2_lut", (n_f2w, n_i), np.int64)
            m_part, p_m = self._alloc_out("sp_f2_m", (k_t, n_i), np.int64)
            rm_part, p_rm = self._alloc_out("sp_f2_rm", (k_t, n_i), np.int64)
            meta_c = sum_kernels._sum_layout_meta_np(lay)
            rc = lib.prix_step_spline_f2_dealer_prg(
                keys.ctypes.data_as(u64_p),
                r_offs.ctypes.data_as(u64_p),
                rho_offs.ctypes.data_as(u64_p),
                m_key_np.ctypes.data_as(u64_p),
                ctypes.c_uint64(int(m_off)),
                cdf_offs.ctypes.data_as(u64_p),
                f2_offs.ctypes.data_as(u64_p),
                m_out_offs.ctypes.data_as(u64_p),
                rm_out_offs.ctypes.data_as(u64_p),
                ctypes.c_size_t(ws),
                ctypes.c_size_t(n_i),
                ctypes.c_size_t(k_t),
                ctypes.c_uint32(f2_b),
                ctypes.c_uint32(f2_w1),
                ctypes.c_uint32(per_w),
                ctypes.c_size_t(n_f2w),
                meta_c.ctypes.data_as(i64_p),
                ctypes.c_size_t(meta_c.shape[0]),
                cdf_out.ctypes.data_as(i64_p),
                f2_out.ctypes.data_as(i64_p),
                m_part.ctypes.data_as(i64_p),
                rm_part.ctypes.data_as(i64_p),
                ctypes.c_int(prg_id),
            )
            check_aes_rc(rc, "prix_step_spline_f2_dealer_prg")
            for arr, pooled in (
                (cdf_out, p_cdf),
                (f2_out, p_f2),
                (m_part, p_m),
                (rm_part, p_rm),
            ):
                if not pooled:
                    arr.setflags(write=False)
            return cdf_out, f2_out, m_part, rm_part

        r_np = np.asarray(self._get_additive_prss((n_i,)), dtype=np.int64)
        r_j = jnp.asarray(r_np, dtype=DATATYPE)
        r_u_j = jax.lax.bitcast_convert_type(r_j, jnp.uint64)

        rho_acc = np.zeros((k_t, len(lay.l_ks), n_i), dtype=np.uint64)
        with np.errstate(over="ignore"):
            for gen in self.generators:
                key, off0 = gen.next_offset(n_rho)
                raw = stream_np(
                    tag, key, off0, (k_t, lay.rho_words, packed_n)
                ).view(np.int64)
                rho_acc += sum_kernels.unpack_rho_np(raw, lay, n=n_i)
        slot_masks = np.asarray(
            [(1 << lk) - 1 for lk in lay.l_ks], dtype=np.uint64
        )
        rho_slots = jnp.asarray(
            rho_acc & slot_masks[None, :, None], dtype=jnp.uint64
        )
        m_full = np.asarray(self._draw_kbit((k_t, n_i), 1), dtype=np.int64)

        plane0_np = np.asarray(
            sum_kernels._build_plane0_words(r_u_j, lay), dtype=np.uint64
        )
        cdf_part = np.zeros((lay.cdf_words, n_i), dtype=np.uint64)
        for b, off_b in enumerate(lay.block_plane_offsets):
            cdf_part[off_b] = plane0_np[b]

        ru_rep = jnp.broadcast_to(r_u_j[None, :], (k_t, n_i)).reshape(-1)
        m_u64 = jnp.asarray(m_full, dtype=jnp.uint64).reshape(-1) & jnp.uint64(
            1
        )
        rs_flat = rho_slots.swapaxes(0, 1).reshape(len(lay.l_ks), k_t * n_i)
        f2_raw = (
            sum_kernels.dealer_f2_lut_words_from_slots(
                ru_rep, m_u64, rs_flat, lay
            )
            .reshape(f2_w1, k_t, n_i)
            .swapaxes(0, 1)
        )
        f2_full = step_spline.pack_f2_spline_luts_np(
            np.asarray(f2_raw, dtype=np.uint64), f2_b, per_w, n_f2w
        )
        with np.errstate(over="ignore"):
            rm_part = np.array(
                -r_np[None, :] * m_full, dtype=np.int64, copy=True
            )

        cdf_gens = [
            gen.next_offset(lay.cdf_words * n_i) for gen in self.generators[1:]
        ]
        f2_gens = [gen.next_offset(n_f2w * n_i) for gen in self.generators[1:]]
        with np.errstate(over="ignore"):
            for (k_c, o_c), (k_f, o_f) in zip(cdf_gens, f2_gens, strict=True):
                if tag in ("aes128-ni", "chacha12"):
                    cdf_blk = stream_soa_np(
                        tag, k_c, o_c, n_i, 0, lay.cdf_words, n_i
                    )
                else:
                    cdf_blk = stream_np(tag, k_c, o_c, (lay.cdf_words, n_i))
                cdf_part = sum_kernels.sub_blocks_mod2l_np(
                    cdf_part, cdf_blk, lay
                )
                f2_full ^= stream_np(tag, k_f, o_f, (n_f2w, n_i))
            m_part = np.array(
                m_full
                - np.asarray(
                    self._get_additive_prss((k_t, n_i), remove_rank=True),
                    dtype=np.int64,
                ),
                dtype=np.int64,
                copy=True,
            )
            rm_part -= np.asarray(
                self._get_additive_prss((k_t, n_i), remove_rank=True),
                dtype=np.int64,
            )

        cdf_out = cdf_part.view(np.int64)
        f2_out = f2_full.view(np.int64)
        for arr in (cdf_out, f2_out, m_part, rm_part):
            arr.setflags(write=False)
        return cdf_out, f2_out, m_part, rm_part

    def step_spline_2r(
        self, n, cmp_nbits, shift_idx, k_thresh, s_in=0, max_chunk_bits=0
    ):
        """Generate party 0's shares for 2r prob Ring Step Spline Gate."""
        from prix.random import generate_random_ring_element
        from prix.random import prng_tag
        from prix.random import stream_np
        from prix.random import stream_soa_np
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled
        from prix.step import spline as step_spline
        from prix.step import sum_kernels

        n_i = int(n)
        c_nb = int(cmp_nbits)
        sh_i = int(shift_idx)
        k_t = int(k_thresh)
        s_in_i = int(s_in)
        mcb = int(max_chunk_bits)
        k_scales = 3 if s_in_i > 0 else 2
        lay = step_spline.resolve_step_spline_2r_layout(
            c_nb, k_t, k_scales, mcb
        )
        width_c = lay.cdf_words + k_scales + k_t * k_scales * lay.lut_words
        if n_i == 0:
            blk_z = jnp.zeros((width_c, 0), dtype=DATATYPE)
            if s_in_i > 0:
                z = jnp.zeros((0,), dtype=DATATYPE)
                return blk_z, z, z, z
            return blk_z

        tag = prng_tag()
        ws = len(self.generators)
        packed_n = sum_kernels.rho_packed_len(lay, n_i)
        n_rho = k_t * lay.rho_words * packed_n
        use_c = (
            (prg_id := _c_dealer_prg_id(tag)) is not None
            and ws >= 2
            and k_t > 0
            and lay.nbits <= 62
            and sh_i + lay.nbits <= 64
            and s_in_i < 62
            and step_c_enabled()
            and sum_kernels._sum_layout_c_compatible(lay, dealer=True)
            and (lib := _get_aes_lib())
        )
        if use_c:
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            rho_gens = [gen.next_offset(n_rho) for gen in self.generators]
            keys = np.ascontiguousarray(
                np.concatenate([k for k, _ in rho_gens]), dtype=np.uint64
            )
            rho_offs = np.asarray(
                [int(o) for _, o in rho_gens], dtype=np.uint64
            )
            if s_in_i == 0:
                r_gens = [gen.next_offset(n_i) for gen in self.generators]
                r_offs = np.asarray(
                    [int(o) for _, o in r_gens], dtype=np.uint64
                )
                r_offs_p = r_offs.ctypes.data_as(u64_p)
                m_key_np = np.zeros((2,), dtype=np.uint64)
                m_key_p = ctypes.POINTER(ctypes.c_uint64)()
                m_off = 0
            else:
                r_offs_p = ctypes.POINTER(ctypes.c_uint64)()
                m_key, m_off = self._local_gen.next_offset(3 * n_i)
                m_key_np = np.ascontiguousarray(m_key, dtype=np.uint64)
                m_key_p = m_key_np.ctypes.data_as(u64_p)
            blk_gens = [
                gen.next_offset(width_c * n_i) for gen in self.generators[1:]
            ]
            blk_offs = np.asarray(
                [int(o) for _, o in blk_gens], dtype=np.uint64
            )
            blk_out, p_blk = self._alloc_out(
                "sp2r_blk", (width_c, n_i), np.int64
            )
            if s_in_i > 0:
                r_out_gens = [
                    gen.next_offset(n_i) for gen in self.generators[1:]
                ]
                rmask_gens = [
                    gen.next_offset(n_i) for gen in self.generators[1:]
                ]
                bwrap_gens = [
                    gen.next_offset(n_i) for gen in self.generators[1:]
                ]
                r_out_offs = np.asarray(
                    [int(o) for _, o in r_out_gens], dtype=np.uint64
                )
                rmask_offs = np.asarray(
                    [int(o) for _, o in rmask_gens], dtype=np.uint64
                )
                bwrap_offs = np.asarray(
                    [int(o) for _, o in bwrap_gens], dtype=np.uint64
                )
                r_out, p_ro = self._alloc_out("sp2r_ro", (n_i,), np.int64)
                rmask_out, p_rm = self._alloc_out("sp2r_rm", (n_i,), np.int64)
                bwrap_out, p_bw = self._alloc_out("sp2r_bw", (n_i,), np.int64)
                ro_offs_p = r_out_offs.ctypes.data_as(u64_p)
                rm_offs_p = rmask_offs.ctypes.data_as(u64_p)
                bw_offs_p = bwrap_offs.ctypes.data_as(u64_p)
                ro_p = r_out.ctypes.data_as(i64_p)
                rm_p = rmask_out.ctypes.data_as(i64_p)
                bw_p = bwrap_out.ctypes.data_as(i64_p)
            else:
                ro_offs_p = ctypes.POINTER(ctypes.c_uint64)()
                rm_offs_p = ctypes.POINTER(ctypes.c_uint64)()
                bw_offs_p = ctypes.POINTER(ctypes.c_uint64)()
                ro_p = ctypes.POINTER(ctypes.c_int64)()
                rm_p = ctypes.POINTER(ctypes.c_int64)()
                bw_p = ctypes.POINTER(ctypes.c_int64)()
            meta_c = sum_kernels._sum_layout_meta_np(lay)
            rc = lib.prix_step_spline_2r_dealer_prg(
                keys.ctypes.data_as(u64_p),
                rho_offs.ctypes.data_as(u64_p),
                r_offs_p,
                m_key_p,
                ctypes.c_uint64(int(m_off)),
                blk_offs.ctypes.data_as(u64_p),
                ro_offs_p,
                rm_offs_p,
                bw_offs_p,
                ctypes.c_size_t(ws),
                ctypes.c_size_t(n_i),
                ctypes.c_uint32(sh_i),
                ctypes.c_size_t(k_t),
                ctypes.c_uint32(s_in_i),
                meta_c.ctypes.data_as(i64_p),
                ctypes.c_size_t(meta_c.shape[0]),
                blk_out.ctypes.data_as(i64_p),
                ro_p,
                rm_p,
                bw_p,
                ctypes.c_int(prg_id),
            )
            check_aes_rc(rc, "prix_step_spline_2r_dealer_prg")
            if not p_blk:
                blk_out.setflags(write=False)
            if s_in_i > 0:
                for arr, pooled in (
                    (r_out, p_ro),
                    (rmask_out, p_rm),
                    (bwrap_out, p_bw),
                ):
                    if not pooled:
                        arr.setflags(write=False)
                return blk_out, r_out, rmask_out, bwrap_out
            return blk_out

        rho_acc = np.zeros((k_t, len(lay.l_ks), n_i), dtype=np.uint64)
        with np.errstate(over="ignore"):
            for gen in self.generators:
                key, off0 = gen.next_offset(n_rho)
                raw = stream_np(
                    tag, key, off0, (k_t, lay.rho_words, packed_n)
                ).view(np.int64)
                rho_acc += sum_kernels.unpack_rho_np(raw, lay, n=n_i)
        slot_masks = np.asarray(
            [(1 << lk) - 1 for lk in lay.l_ks], dtype=np.uint64
        )
        rho_slots = jnp.asarray(
            rho_acc & slot_masks[None, :, None], dtype=jnp.uint64
        )
        if s_in_i == 0:
            r = self._get_additive_prss((n_i,))
            r_u = np.asarray(r, dtype=np.int64).view(np.uint64)
            r_j = jnp.asarray(r, dtype=DATATYPE)
            b_wrap = None
            r_mask_u = None
        else:
            raw_m = np.asarray(
                generate_random_ring_element(
                    (3, n_i), generator=self._local_gen
                ),
                dtype=np.int64,
            ).view(np.uint64)
            r_u = raw_m[0] & np.uint64((1 << (62 - s_in_i)) - 1)
            b_wrap = raw_m[1] & np.uint64(1)
            r_lo_in = raw_m[2] & np.uint64((1 << s_in_i) - 1)
            r_mask_u = (
                (b_wrap << np.uint64(62)) + (r_u << np.uint64(s_in_i)) + r_lo_in
            )
            r_j = jnp.asarray(r_u.view(np.int64), dtype=DATATYPE)

        r_u_j = jax.lax.bitcast_convert_type(r_j, jnp.uint64)
        r_idx_j = (r_u_j >> jnp.uint64(sh_i)) & jnp.uint64((1 << c_nb) - 1)
        plane0_np = np.asarray(
            sum_kernels._build_plane0_words(r_idx_j, lay), dtype=np.uint64
        )
        cdf_part = np.zeros((lay.cdf_words, n_i), dtype=np.uint64)
        for b, off_b in enumerate(lay.block_plane_offsets):
            cdf_part[off_b] = plane0_np[b]

        q = ((r_idx_j >> jnp.uint64(c_nb - 1)) & jnp.uint64(1)).astype(DATATYPE)
        sign_q = 1 - 2 * q
        neg_r = -r_j
        if s_in_i > 0:
            bw_v = jnp.asarray(
                b_wrap.view(np.int64), dtype=DATATYPE
            ) << jnp.int64(62 - s_in_i)
            sc_list = (jnp.ones_like(q), neg_r, bw_v)
            sc_rows = [q, neg_r * q, bw_v * q]
        else:
            sc_list = (jnp.ones_like(q), neg_r)
            sc_rows = [q, neg_r * q]
        rows = [row[None, :] for row in sc_rows]
        for t in range(k_t):
            for sc in sc_list:
                sc_eff = sc * sign_q
                for kb, (lk, theta_k) in enumerate(
                    zip(lay.l_ks, lay.theta_ks, strict=True)
                ):
                    rows.append(
                        sum_kernels._build_lut_rows(
                            rho_slots[t, kb], lk, theta_k, False, scale=sc_eff
                        )
                    )
        arith_part = np.array(
            jnp.concatenate(rows, axis=0), dtype=np.int64, copy=True
        )
        blk_gens = [
            gen.next_offset(width_c * n_i) for gen in self.generators[1:]
        ]
        with np.errstate(over="ignore"):
            for key_b, off_b in blk_gens:
                if tag in ("aes128-ni", "chacha12"):
                    blk = stream_soa_np(tag, key_b, off_b, n_i, 0, width_c, n_i)
                else:
                    blk = stream_np(tag, key_b, off_b, (width_c, n_i))
                cdf_part = sum_kernels.sub_blocks_mod2l_np(
                    cdf_part, blk[: lay.cdf_words], lay
                )
                arith_part -= blk[lay.cdf_words :].view(np.int64)
        blk_out = np.empty((width_c, n_i), dtype=np.int64)
        blk_out[: lay.cdf_words] = cdf_part.view(np.int64)
        blk_out[lay.cdf_words :] = arith_part
        blk_out.setflags(write=False)

        if s_in_i > 0:
            r_out = np.array(r_u.view(np.int64), dtype=np.int64, copy=True)
            rmask_out = np.array(
                r_mask_u.view(np.int64), dtype=np.int64, copy=True
            )
            bwrap_out = np.array(
                b_wrap.view(np.int64), dtype=np.int64, copy=True
            )
            with np.errstate(over="ignore"):
                r_out -= np.asarray(
                    self._get_additive_prss((n_i,), remove_rank=True),
                    dtype=np.int64,
                )
                rmask_out -= np.asarray(
                    self._get_additive_prss((n_i,), remove_rank=True),
                    dtype=np.int64,
                )
                bwrap_out -= np.asarray(
                    self._get_additive_prss((n_i,), remove_rank=True),
                    dtype=np.int64,
                )
            for arr in (r_out, rmask_out, bwrap_out):
                arr.setflags(write=False)
            return blk_out, r_out, rmask_out, bwrap_out

        return blk_out

    def prob_trunc(self, size, l_bits, m):
        """Generate party 0's shares `(r_0, rp_0, b_0)` for prob truncation."""
        from prix.random import prng_tag
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled

        shape = tuple(size)
        l_i = int(l_bits)
        m_i = int(m)
        l_minus_m = l_i - m_i
        if (
            (prg_id := _c_dealer_prg_id(prng_tag())) is not None
            and len(self.generators) >= 2
            and step_c_enabled()
            and (lib := _get_aes_lib())
        ):
            n = int(np.prod(shape)) if len(shape) > 0 else 1
            if n == 0:
                z = np.zeros(shape, dtype=np.int64)
                return (z, z, z)
            ws = len(self.generators)
            if l_minus_m > 0:
                m_key, m_off_r = self._local_gen.next_offset(n)
            else:
                m_key, m_off_r = self._local_gen.key, 0
            if m_i > 0:
                m_key, m_off_rp = self._local_gen.next_offset(n)
            else:
                m_off_rp = 0
            m_key, m_off_b = self._local_gen.next_offset(n)
            m_key_np = np.ascontiguousarray(m_key, dtype=np.uint64)
            rem_gens = self.generators[1:]
            keys_rem = np.ascontiguousarray(
                np.concatenate([g.key for g in rem_gens]), dtype=np.uint64
            )
            r0_offs = np.asarray(
                [int(g.next_offset(n)[1]) for g in rem_gens], dtype=np.uint64
            )
            rp0_offs = np.asarray(
                [int(g.next_offset(n)[1]) for g in rem_gens], dtype=np.uint64
            )
            b0_offs = np.asarray(
                [int(g.next_offset(n)[1]) for g in rem_gens], dtype=np.uint64
            )
            r0, p_r = self._alloc_out("ptr_r0", shape, np.int64)
            rp0, p_rp = self._alloc_out("ptr_rp0", shape, np.int64)
            b0, p_b = self._alloc_out("ptr_b0", shape, np.int64)
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            rc = lib.prix_prob_trunc_dealer_prg(
                m_key_np.ctypes.data_as(u64_p),
                ctypes.c_uint64(int(m_off_r)),
                ctypes.c_uint64(int(m_off_rp)),
                ctypes.c_uint64(int(m_off_b)),
                keys_rem.ctypes.data_as(u64_p),
                r0_offs.ctypes.data_as(u64_p),
                rp0_offs.ctypes.data_as(u64_p),
                b0_offs.ctypes.data_as(u64_p),
                ctypes.c_size_t(ws),
                ctypes.c_size_t(n),
                ctypes.c_int(l_minus_m),
                ctypes.c_int(m_i),
                r0.ctypes.data_as(i64_p),
                rp0.ctypes.data_as(i64_p),
                b0.ctypes.data_as(i64_p),
                ctypes.c_int(prg_id),
            )
            check_aes_rc(rc, "prix_prob_trunc_dealer_prg")
            for arr, p in ((r0, p_r), (rp0, p_rp), (b0, p_b)):
                if not p:
                    arr.setflags(write=False)
            return (r0, rp0, b0)

        r = self._draw_kbit(size, l_minus_m)
        r_p = self._draw_kbit(size, m_i)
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

    @staticmethod
    def _freeze_chain(obj):
        if isinstance(obj, list):
            return tuple(OnlineDealerServer._freeze_chain(item) for item in obj)
        if isinstance(obj, tuple):
            return tuple(OnlineDealerServer._freeze_chain(item) for item in obj)
        return obj

    def _resolve_weight_view(self, wid, chain):
        frozen_chain = self._freeze_chain(chain)
        key = (str(wid), frozen_chain)
        try:
            cached = self._weight_view_cache.get(key)
        except TypeError:
            cached = None
        if cached is None:
            w_jax = resolve_wview(
                wid, frozen_chain, lambda w: self._weight_masks[str(w)]
            )
            w_np = (
                np.asarray(w_jax, dtype=np.int64)
                if jax.default_backend() == "cpu"
                else None
            )
            cached = (w_jax, w_np)
            try:
                self._weight_view_cache[key] = cached
            except TypeError:
                pass
        return cached

    @staticmethod
    def _wview_contains_wid(wid, chain, swid: str) -> bool:
        if str(wid) == swid:
            return True
        if str(wid) == "__cat__" and chain:
            _, subviews = chain[0][1]
            return any(
                OnlineDealerServer._wview_contains_wid(sv_w, sv_c, swid)
                for sv_w, sv_c in subviews
            )
        return False

    def weight_mask(self, wid, shape):
        """Record the sum of parties' mask shares for static weight `wid`."""
        # Every party draws its share of b from its own stream; the dealer knows
        # their sum.
        swid = str(wid)
        self._weight_masks[swid] = self._get_additive_prss(tuple(shape))
        self._weight_view_cache = {
            k: v
            for k, v in self._weight_view_cache.items()
            if not self._wview_contains_wid(k[0], k[1], swid)
        }
        return jnp.zeros((), dtype=DATATYPE)

    def _resolve_weight_xor_view(self, wid, chain, k_bits):
        k_i = int(k_bits)
        frozen_chain = self._freeze_chain(chain)
        key = (str(wid), frozen_chain, k_i)
        try:
            cached = self._weight_xor_view_cache.get(key)
        except TypeError:
            cached = None
        if cached is None:
            w_jax = resolve_wview(
                wid,
                frozen_chain,
                lambda w: self._weight_xor_masks[(str(w), k_i)],
            )
            out_dt = np.uint32 if k_i <= 32 else np.uint64
            cached = np.ascontiguousarray(np.asarray(w_jax, dtype=out_dt))
            try:
                self._weight_xor_view_cache[key] = cached
            except TypeError:
                pass
        return cached

    def weight_xor_mask(self, wid, shape, k_bits):
        """Record the XOR sum of parties' F_2 mask shares for weight `wid`."""
        swid = str(wid)
        k_i = int(k_bits)
        b_xor = self._get_binary_prss_np(tuple(shape), bitlength=k_i).view(
            np.uint64
        )
        out_dt = jnp.uint32 if k_i <= 32 else jnp.uint64
        self._weight_xor_masks[(swid, k_i)] = jnp.asarray(b_xor, dtype=out_dt)
        self._weight_xor_view_cache = {
            key: val
            for key, val in self._weight_xor_view_cache.items()
            if not (
                key[2] == k_i and self._wview_contains_wid(key[0], key[1], swid)
            )
        }
        return jnp.zeros((), dtype=DATATYPE)

    def masked_linear(self, size0, op, wid, chain, *args, **kwargs):
        """Generate party 0's share of `op(a, view(b))` for weight `wid`."""
        b, _ = self._resolve_weight_view(wid, chain)
        if jax.default_backend() == "cpu":
            a_np = self._get_additive_prss_np(tuple(size0))
            c = _eval_ring_op(
                op, to_jax(a_np, dtype=DATATYPE), b, *args, **kwargs
            )
            out = np.array(c, dtype=np.int64, copy=True)
            with np.errstate(over="ignore"):
                out -= self._get_additive_prss_np(out.shape, remove_rank=True)
            out.setflags(write=False)
            return out
        a = self._get_additive_prss(tuple(size0))
        c = _eval_ring_op(op, a, b, *args, **kwargs)
        return c - self._get_additive_prss(c.shape, remove_rank=True)

    def square_and_masked_linear(self, size0, wid, chain):
        """Generate party 0's shares `(r^2_0, (r * view(b))_0)` for mask `r`."""
        s0 = tuple(size0)
        b, b_np = self._resolve_weight_view(wid, chain)
        if jax.default_backend() == "cpu" and b_np is not None:
            r_np = self._get_additive_prss_np(s0)
            with np.errstate(over="ignore"):
                r2_np = r_np * r_np
                c_np = r_np * b_np
                r2_np -= self._get_additive_prss_np(
                    r2_np.shape, remove_rank=True
                )
                c_np -= self._get_additive_prss_np(c_np.shape, remove_rank=True)
            r2_np.setflags(write=False)
            c_np.setflags(write=False)
            return (r2_np, c_np)
        r = self._get_additive_prss(s0)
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
