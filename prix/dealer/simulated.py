#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Simulated dealer (parties derive dealer randomness from shared seeds)."""

import jax
import jax.numpy as jnp
import numpy as np

from prix.config import cfg
from prix.dealer.base import Dealer
from prix.dealer.base import _acct_fss_key
from prix.dealer.base import _acct_preproc
from prix.dealer.base import _check_trig_period
from prix.dealer.base import _get_prng_offsets
from prix.dealer.base import _place_tuple
from prix.dealer.base import _share_batch
from prix.dealer.base import _share_batch_np
from prix.dealer.base import _wrap_shares
from prix.dealer.base import pop_fusefss_mask_slice
import prix.dealer.kernels as _dkernels
from prix.dealer.kernels import _ORIG_PRG_RAW
from prix.dealer.kernels import _sim_b2a_rng_jit
from prix.dealer.kernels import _sim_binary_triple_jit
from prix.dealer.kernels import _sim_bit_mul_triple_jit
from prix.dealer.kernels import _sim_fusefss_chunk_jit
from prix.dealer.kernels import _sim_fusefss_key_jit
from prix.dealer.kernels import _sim_fusefss_mask_jit
from prix.dealer.kernels import _sim_grotto_key_jit
from prix.dealer.kernels import _sim_linear_matmul_jit
from prix.dealer.kernels import _sim_linear_mul_jit
from prix.dealer.kernels import _sim_ltz_rng_and_pre_jit
from prix.dealer.kernels import _sim_matmul_triple_jit
from prix.dealer.kernels import _sim_mul_triple_and_pre_jit
from prix.dealer.kernels import _sim_mul_triple_jit
from prix.dealer.kernels import _sim_one_hot_ffi_jit
from prix.dealer.kernels import _sim_one_hot_jit
from prix.dealer.kernels import _sim_prob_trunc_rng_and_pre_jit
from prix.dealer.kernels import _sim_prob_trunc_rng_jit
from prix.dealer.kernels import _sim_spk_triples_jit
from prix.dealer.kernels import _sim_spline_key_jit
from prix.dealer.kernels import _sim_square_and_linear_mul_jit
from prix.dealer.kernels import _sim_square_and_mul_jit
from prix.dealer.kernels import _sim_square_and_pre_jit
from prix.dealer.kernels import _sim_square_jit
from prix.dealer.kernels import _sim_step_bior2r_ffi_jit
from prix.dealer.kernels import _sim_step_bior2r_jit
from prix.dealer.kernels import _sim_step_jit
from prix.dealer.kernels import _sim_step_radix4_max_ffi_jit
from prix.dealer.kernels import _sim_step_radix4_max_jit
from prix.dealer.kernels import _sim_step_radix8_max_jit
from prix.dealer.kernels import _sim_step_spline_2r_ffi_jit
from prix.dealer.kernels import _sim_step_spline_2r_jit
from prix.dealer.kernels import _sim_step_spline_f2_ffi_jit
from prix.dealer.kernels import _sim_step_spline_f2_jit
from prix.dealer.kernels import _sim_step_sum_ffi_jit
from prix.dealer.kernels import _sim_step_sum_jit
from prix.dealer.kernels import _sim_step_tele_ffi_jit
from prix.dealer.kernels import _sim_step_tele_jit
from prix.dealer.kernels import _sim_step_y0_gate_ffi_jit
from prix.dealer.kernels import _sim_step_y0_gate_jit
from prix.dealer.kernels import _sim_step_y0_multi_gate_jit
from prix.dealer.kernels import _sim_trig_triple_jit
from prix.dealer.kernels import _sim_wave_full_key_jit
from prix.encoder import DATATYPE
from prix.encoder import replicated_device
from prix.encoder import to_jax
from prix.encoder import use_fused_kernels
from prix.random import _host_aes_preferred
from prix.random import generate_kbit_random_tensor_np
from prix.random import generate_random_ring_element
from prix.random import generate_random_ring_element_np
from prix.random import prng_tag
from prix.ring import _eval_ring_op
from prix.runtime.csrc_loader import ensure_aes_ctr_ffi
from prix.runtime.csrc_loader import ensure_chacha12_ctr_ffi
from prix.runtime.csrc_loader import ensure_step_sum_prg_ffi
from prix.runtime.csrc_loader import step_c_enabled


def _c_sim_prg_id():
    """Return C PRG id (`0`=aes128-ni, `1`=chacha12) if CPU FFI applies."""
    if (
        jax.default_backend() != "cpu"
        or _dkernels._prg_raw is not _ORIG_PRG_RAW
        or not step_c_enabled()
    ):
        return None
    tag = prng_tag()
    if tag == "aes128-ni":
        return 0 if _host_aes_preferred() else None
    if tag == "chacha12":
        return 1
    return None


class SimulatedDealer(Dealer):
    """Insecure simulated dealer deriving randomness from shared seeds."""

    NAME = "simulated"

    def generate_additive_triple(
        self, size0, size1, op="mul", device=None, *args, **kwargs
    ):
        """Generate an arithmetic Beaver triple `(a, b, c = op(a, b))`."""
        if device is None:
            device = self.device
        s0, s1 = tuple(size0), tuple(size1)
        is_rank0 = self.rank == 0
        if op == "mul":
            c_shape = jnp.broadcast_shapes(s0, s1)
            _acct_preproc(
                64
                * (int(np.prod(s0)) + int(np.prod(s1)) + int(np.prod(c_shape)))
            )
            if use_fused_kernels():
                n0 = int(np.prod(s0)) if len(s0) > 0 else 1
                n1 = int(np.prod(s1)) if len(s1) > 0 else 1
                n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
                c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                    n0 + n1 + n2, n0 + n1 if is_rank0 else 0
                )
                shares = _sim_mul_triple_jit(
                    c_loc, c0, c1, s_loc, sd0, sd1, s0, s1, c_shape, is_rank0
                )
                return _wrap_shares(
                    shares,
                    ("arithmetic", "arithmetic", "arithmetic"),
                    device=device,
                )
            if is_rank0:
                a_np = generate_random_ring_element_np(s0, device=device)
                b_np = generate_random_ring_element_np(s1, device=device)
                c_np = a_np * b_np
                tensors = [a_np, b_np, c_np]
            else:
                tensors = [None, None, None]
            return tuple(
                _share_batch_np(
                    tensors,
                    (s0, s1, c_shape),
                    ("arithmetic", "arithmetic", "arithmetic"),
                    device=device,
                )
            )

        if op == "matmul" and len(s0) >= 2 and len(s1) >= 2:
            c_shape = jnp.broadcast_shapes(s0[:-2], s1[:-2]) + (s0[-2], s1[-1])
            n0 = int(np.prod(s0)) if len(s0) > 0 else 1
            n1 = int(np.prod(s1)) if len(s1) > 0 else 1
            n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
            _acct_preproc(64 * (n0 + n1 + n2))
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                n0 + n1 + n2, n0 + n1 if is_rank0 else 0
            )
            shares = _sim_matmul_triple_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, s0, s1, c_shape, is_rank0
            )
            return _wrap_shares(
                shares,
                ("arithmetic", "arithmetic", "arithmetic"),
                device=device,
            )

        if is_rank0:
            dev_a = device[0] if isinstance(device, (tuple, list)) else device
            dev_b = device[1] if isinstance(device, (tuple, list)) else device
            a = generate_random_ring_element(s0, device=dev_a)
            b = generate_random_ring_element(s1, device=dev_b)
            c = _eval_ring_op(op, a, b, *args, **kwargs)
            tensors = [a, b, c]
            c_shape = c.shape
        else:
            tensors = [None, None, None]
            c_shape = jax.eval_shape(
                lambda a_s, b_s: _eval_ring_op(op, a_s, b_s, *args, **kwargs),
                jax.ShapeDtypeStruct(s0, DATATYPE),
                jax.ShapeDtypeStruct(s1, DATATYPE),
            ).shape
        shapes = (s0, s1, c_shape)
        _acct_preproc(64 * sum(int(np.prod(s)) for s in shapes))
        return tuple(
            _share_batch(
                tensors,
                shapes,
                ("arithmetic", "arithmetic", "arithmetic"),
                device=device,
            )
        )

    def square(self, size, device=None):
        """Generate a Beaver square tuple `(r, r^2)`."""
        if device is None:
            device = self.device
        shape = tuple(size)
        is_rank0 = self.rank == 0
        _acct_preproc(64 * 2 * int(np.prod(shape)))
        if use_fused_kernels():
            n = int(np.prod(shape)) if len(shape) > 0 else 1
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                2 * n, n if is_rank0 else 0
            )
            shares = _sim_square_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, shape, is_rank0
            )
            return _wrap_shares(
                shares, ("arithmetic", "arithmetic"), device=device
            )
        if is_rank0:
            r_np = generate_random_ring_element_np(shape, device=device)
            r2_np = r_np * r_np
            tensors = [r_np, r2_np]
        else:
            tensors = [None, None]
        return tuple(
            _share_batch_np(
                tensors,
                (shape, shape),
                ("arithmetic", "arithmetic"),
                device=device,
            )
        )

    def generate_binary_triple(self, size0, size1, device=None):
        """Generate a binary Beaver triple `(a, b, a & b)`."""
        if device is None:
            device = self.device
        s0, s1 = tuple(size0), tuple(size1)
        c_shape = jnp.broadcast_shapes(s0, s1)
        is_rank0 = self.rank == 0
        _acct_preproc(
            64 * (int(np.prod(s0)) + int(np.prod(s1)) + int(np.prod(c_shape)))
        )
        if use_fused_kernels():
            n0 = int(np.prod(s0)) if len(s0) > 0 else 1
            n1 = int(np.prod(s1)) if len(s1) > 0 else 1
            n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                n0 + n1 + n2, n0 + n1 if is_rank0 else 0
            )
            shares = _sim_binary_triple_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, s0, s1, c_shape, is_rank0
            )
            return _wrap_shares(
                shares, ("binary", "binary", "binary"), device=device
            )
        if is_rank0:
            a_np = generate_kbit_random_tensor_np(s0, device=device)
            b_np = generate_kbit_random_tensor_np(s1, device=device)
            c_np = a_np & b_np
            tensors = [a_np, b_np, c_np]
        else:
            tensors = [None, None, None]
        return tuple(
            _share_batch_np(
                tensors,
                (s0, s1, c_shape),
                ("binary", "binary", "binary"),
                device=device,
            )
        )

    def generate_spk_triples(self, shape, k_rounds=6, device=None):
        """Generate batched binary triples for SPK prefix-AND evaluation."""
        if device is None:
            device = self.device
        s = tuple(shape)
        is_rank0 = self.rank == 0
        n = int(np.prod(s)) if len(s) > 0 else 1
        n_a = k_rounds * n
        n_b = k_rounds * 2 * n
        for _ in range(k_rounds):  # one binary triple per round, as online
            _acct_preproc(64 * 5 * n)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            n_a + 2 * n_b, (n_a + n_b) if is_rank0 else 0
        )
        a_sh, b_sh, c_sh = _sim_spk_triples_jit(
            c_loc, c0, c1, s_loc, sd0, sd1, s, k_rounds, is_rank0
        )
        return (
            to_jax(a_sh, device=device, dtype=DATATYPE),
            to_jax(b_sh, device=device, dtype=DATATYPE),
            to_jax(c_sh, device=device, dtype=DATATYPE),
        )

    def generate_ltz_rng_and_pre(self, x_share, k_rounds=6):
        """Generate LTZ preprocessing and precompute the masked input."""
        s = tuple(x_share.shape)
        is_rank0 = self.rank == 0
        n = int(np.prod(s)) if len(s) > 0 else 1
        n_a = k_rounds * n
        n_b = k_rounds * 2 * n
        tot_przs = 5 * n + n_a + 2 * n_b
        tot_loc = (3 * n + n_a + n_b) if is_rank0 else 0
        # Count as the online dealer's unfused calls: the A2B AND triple,
        # one SPK triple per round, and a B2A pair (1 ring + 1 binary bit).
        _acct_preproc(64 * 3 * n)
        for _ in range(k_rounds):
            _acct_preproc(64 * 5 * n)
        _acct_preproc(65 * n)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(tot_przs, tot_loc)
        return _sim_ltz_rng_and_pre_jit(
            x_share, c_loc, c0, c1, s_loc, sd0, sd1, s, k_rounds, is_rank0
        )

    def generate_mul_triple_and_pre(self, x_share, y_share):
        """Generate a multiplication triple and precompute `(x - a, y - b)`."""
        shape = tuple(x_share.shape)
        is_rank0 = self.rank == 0
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        _acct_preproc(64 * 3 * n)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            3 * n, 2 * n if is_rank0 else 0
        )
        return _sim_mul_triple_and_pre_jit(
            x_share, y_share, c_loc, c0, c1, s_loc, sd0, sd1, shape, is_rank0
        )

    def square_and_pre(self, x_share):
        """Generate a square tuple and precompute `x - r`."""
        shape = tuple(x_share.shape)
        is_rank0 = self.rank == 0
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        _acct_preproc(64 * 2 * n)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            2 * n, n if is_rank0 else 0
        )
        return _sim_square_and_pre_jit(
            x_share, c_loc, c0, c1, s_loc, sd0, sd1, shape, is_rank0
        )

    def prob_trunc_rng_and_pre(self, x_share, l_bits, m):
        """Generate prob truncation masks and precompute the masked input."""
        shape = tuple(x_share.shape)
        is_rank0 = self.rank == 0
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        # r (l_bits - m bits), r' (m bits), b (1 bit)
        _acct_preproc((int(l_bits) + 1) * n)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            3 * n, 3 * n if is_rank0 else 0
        )
        return _sim_prob_trunc_rng_and_pre_jit(
            x_share,
            c_loc,
            c0,
            c1,
            s_loc,
            sd0,
            sd1,
            shape,
            int(l_bits),
            int(m),
            is_rank0,
        )

    def B2A_rng(self, size, device=None):  # noqa: N802
        """Generate correlated arithmetic and binary shares of a random bit."""
        if device is None:
            device = self.device
        shape = tuple(size)
        is_rank0 = self.rank == 0
        _acct_preproc(65 * int(np.prod(shape)))  # 1 ring share + 1 binary share
        if use_fused_kernels():
            n = int(np.prod(shape)) if len(shape) > 0 else 1
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                2 * n, n if is_rank0 else 0
            )
            shares = _sim_b2a_rng_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, shape, is_rank0
            )
            return _wrap_shares(shares, ("arithmetic", "binary"), device=device)
        if is_rank0:
            r_np = generate_kbit_random_tensor_np(
                shape, bitlength=1, device=device
            )
            tensors = [r_np, r_np]
        else:
            tensors = [None, None]
        return tuple(
            _share_batch_np(
                tensors, (shape, shape), ("arithmetic", "binary"), device=device
            )
        )

    def generate_bit_mul_triple(self, size, device=None):
        """Generate `(r_b in {0,1}, r_x, r_b * r_x)` arithmetic shares."""
        if device is None:
            device = self.device
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        is_rank0 = self.rank == 0
        _acct_preproc(64 * 3 * n)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            3 * n, 2 * n if is_rank0 else 0
        )
        shares = _sim_bit_mul_triple_jit(
            c_loc, c0, c1, s_loc, sd0, sd1, shape, is_rank0
        )
        return _wrap_shares(
            shares,
            ("arithmetic", "arithmetic", "arithmetic"),
            device=device,
        )

    def generate_one_hot(self, tensor_size, lut_size, device=None):
        """Generate a random mask `r` and one-hot shares of `r mod lut_size`."""
        if device is None:
            device = self.device
        t_shape = tuple(tensor_size)
        n_elem = int(np.prod(t_shape)) if len(t_shape) > 0 else 1
        lut_sz = int(lut_size)
        is_rank0 = self.rank == 0
        _acct_preproc(64 * (n_elem + n_elem * lut_sz))
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            n_elem + n_elem * lut_sz, n_elem if is_rank0 else 0
        )
        prg_id = _c_sim_prg_id()
        if (
            prg_id is not None
            and n_elem > 0
            and lut_sz >= 1
            and ensure_step_sum_prg_ffi()
        ):
            r_sh, oh_sh = _sim_one_hot_ffi_jit(
                c_loc,
                c0,
                c1,
                s_loc,
                sd0,
                sd1,
                t_shape,
                lut_sz,
                is_rank0,
                prg_id=prg_id,
            )
        else:
            r_sh, oh_sh = _sim_one_hot_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, t_shape, lut_sz, is_rank0
            )
        return _wrap_shares(
            (r_sh, oh_sh),
            ("arithmetic", "arithmetic"),
            device=(device, replicated_device(device)),
        )

    def generate_f2_embed_public(
        self,
        n_tokens,
        vocab_size,
        embed_dim,
        k_bits,
        use_lift=True,
        device=None,
    ):
        """Generate public F_2 embedding correlation via simulated dealer."""
        import prix
        from prix.step.embedding import b2a_slot_layout
        from prix.step.embedding import embed_pad_bits
        from prix.step.embedding import f2_embed_preproc_bits
        from prix.step.embedding import sim_b2a_lanes_np

        if device is None:
            device = self.device
        dev = replicated_device(device)
        n = int(n_tokens)
        v = int(vocab_size)
        d = int(embed_dim)
        k = int(k_bits)
        lift = bool(use_lift)
        _, v_pad = embed_pad_bits(v)
        w_v = max(1, v_pad >> 6)
        m = (k + 1) if lift else 64
        n_words, _ = b2a_slot_layout(k, m)
        n_out = n * d
        r_dt = jnp.uint32 if k <= 32 else jnp.uint64
        _acct_preproc(
            f2_embed_preproc_bits(n, v, d, k, private=False, use_lift=lift)
        )

        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        g_loc = prix.generators.get("local")
        is_holder = self.rank == 0

        mask_k = (
            np.uint64((1 << k) - 1) if k < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)
        )
        if is_holder:
            r_loc = g_loc.next_uint64((n,))
            r_bit_loc = g_loc.next_uint64((n_out,)) & mask_k
            r_y_loc = (
                g_loc.next_uint64((n_out,)) & np.uint64((1 << m) - 1)
                if lift
                else None
            )
        else:
            r_loc = r_bit_loc = r_y_loc = None

        u0_r, u1_r = g0.next_uint64((n,)), g1.next_uint64((n,))
        u0_oh, u1_oh = g0.next_uint64((n, w_v)), g1.next_uint64((n, w_v))
        u0_rb, u1_rb = g0.next_uint64((n_out,)), g1.next_uint64((n_out,))
        u0_b2a = g0.next_uint64((n_words, n_out))
        u1_b2a = g1.next_uint64((n_words, n_out))
        if lift:
            u0_rl, u1_rl = g0.next_uint64((n_out,)), g1.next_uint64((n_out,))
            u0_rm, u1_rm = g0.next_uint64((n_out,)), g1.next_uint64((n_out,))

        with np.errstate(over="ignore", under="ignore"):
            r_np = (u0_r - u1_r + (r_loc if is_holder else 0)).view(np.int64)
            oh_np = u0_oh ^ u1_oh
            if v_pad < 64:
                oh_np &= np.uint64((1 << v_pad) - 1)
            if is_holder and n > 0:
                rb = r_loc & np.uint64(v_pad - 1)
                rows = np.arange(n, dtype=np.intp)
                oh_np[rows, (rb >> np.uint64(6)).astype(np.intp)] ^= np.uint64(
                    1
                ) << (rb & np.uint64(63))
            r_bit_u = ((u0_rb ^ u1_rb) & mask_k) ^ (
                r_bit_loc if is_holder else np.uint64(0)
            )
            r_bit_np = r_bit_u.astype(np.uint32) if k <= 32 else r_bit_u
            b2a_np = sim_b2a_lanes_np(
                r_bit_loc, u0_b2a, u1_b2a, k, m, is_holder
            )
            if lift:
                r_msb_loc = (
                    (r_y_loc >> np.uint64(m - 1)) & np.uint64(1)
                    if is_holder
                    else np.uint64(0)
                )
                rl_np = (u0_rl - u1_rl + (r_y_loc if is_holder else 0)).view(
                    np.int64
                )
                rm_np = (u0_rm - u1_rm + r_msb_loc).view(np.int64)

        return (
            to_jax(r_np, device=dev, dtype=DATATYPE),
            to_jax(oh_np.view(np.int64), device=dev, dtype=DATATYPE),
            to_jax(r_bit_np, device=dev, dtype=r_dt),
            to_jax(b2a_np, device=dev, dtype=DATATYPE),
            to_jax(rl_np, device=dev, dtype=DATATYPE) if lift else None,
            to_jax(rm_np, device=dev, dtype=DATATYPE) if lift else None,
        )

    def generate_f2_embed_private(
        self,
        n_tokens,
        vocab_size,
        embed_dim,
        k_bits,
        use_lift=True,
        device=None,
        _w_plain=None,
        _wview=None,
        _w_src=0,
    ):
        """Generate private F_2 embedding correlation via simulated dealer."""
        import prix
        from prix.step.embedding import b2a_slot_layout
        from prix.step.embedding import embed_pad_bits
        from prix.step.embedding import encode_embed_kbits
        from prix.step.embedding import encode_embed_kbits_np
        from prix.step.embedding import f2_embed_preproc_bits
        from prix.step.embedding import f2_xor_dot_np
        from prix.step.embedding import sim_b2a_lanes_np

        if device is None:
            device = self.device
        dev = replicated_device(device)
        n = int(n_tokens)
        v = int(vocab_size)
        d = int(embed_dim)
        k = int(k_bits)
        lift = bool(use_lift)
        _, v_pad = embed_pad_bits(v)
        w_v = max(1, v_pad >> 6)
        w_v_act = (v + 63) // 64
        m = (k + 1) if lift else 64
        n_words, _ = b2a_slot_layout(k, m)
        n_out = n * d
        c_dt = np.uint32 if k <= 32 else np.uint64
        j_dt = jnp.uint32 if k <= 32 else jnp.uint64
        tail_bits = v & 63
        tail_mask = np.uint64((1 << tail_bits) - 1) if tail_bits else None
        _acct_preproc(
            f2_embed_preproc_bits(n, v, d, k, private=True, use_lift=lift)
        )

        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        g_loc = prix.generators.get("local")
        is_holder = self.rank == int(_w_src or 0)

        mask_k = (
            np.uint64((1 << k) - 1) if k < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)
        )
        if is_holder:
            r_loc = g_loc.next_uint64((n,))
            a_loc = g_loc.next_uint64((n, w_v_act))
            if tail_mask is not None and w_v_act > 0 and n > 0:
                a_loc[:, -1] &= tail_mask
            r_bit_loc = g_loc.next_uint64((n_out,)) & mask_k
            r_y_loc = (
                g_loc.next_uint64((n_out,)) & np.uint64((1 << m) - 1)
                if lift
                else None
            )
            if _w_plain is None:
                w_k_np = np.zeros((v, d), dtype=c_dt)
            elif getattr(_w_plain, "dtype", None) in (
                np.uint32,
                np.uint64,
                jnp.uint32,
                jnp.uint64,
            ):
                w_k_np = np.asarray(_w_plain, dtype=c_dt)
            elif isinstance(_w_plain, jax.Array):
                w_k_np = np.asarray(encode_embed_kbits(_w_plain, k), dtype=c_dt)
            else:
                w_k_np = encode_embed_kbits_np(np.asarray(_w_plain), k)
            c_b_loc = f2_xor_dot_np(a_loc.view(np.int64), w_k_np, v, k)
            c_loc = c_b_loc ^ r_bit_loc.astype(c_dt).reshape(n, d)
        else:
            r_loc = a_loc = r_bit_loc = r_y_loc = c_loc = None

        u0_r, u1_r = g0.next_uint64((n,)), g1.next_uint64((n,))
        u0_oh, u1_oh = g0.next_uint64((n, w_v)), g1.next_uint64((n, w_v))
        u0_a, u1_a = g0.next_uint64((n, w_v_act)), g1.next_uint64((n, w_v_act))
        u0_c, u1_c = g0.next_uint64((n, d)), g1.next_uint64((n, d))
        u0_b2a = g0.next_uint64((n_words, n_out))
        u1_b2a = g1.next_uint64((n_words, n_out))
        if lift:
            u0_rl, u1_rl = g0.next_uint64((n_out,)), g1.next_uint64((n_out,))
            u0_rm, u1_rm = g0.next_uint64((n_out,)), g1.next_uint64((n_out,))

        with np.errstate(over="ignore", under="ignore"):
            r_np = (u0_r - u1_r + (r_loc if is_holder else 0)).view(np.int64)
            oh_np = u0_oh ^ u1_oh
            if v_pad < 64:
                oh_np &= np.uint64((1 << v_pad) - 1)
            if is_holder and n > 0:
                rb = r_loc & np.uint64(v_pad - 1)
                rows = np.arange(n, dtype=np.intp)
                oh_np[rows, (rb >> np.uint64(6)).astype(np.intp)] ^= np.uint64(
                    1
                ) << (rb & np.uint64(63))
            a_np = (u0_a ^ u1_a) ^ (a_loc if is_holder else np.uint64(0))
            if tail_mask is not None and w_v_act > 0 and n > 0:
                a_np[:, -1] &= tail_mask
            c_u = ((u0_c ^ u1_c) & mask_k).astype(c_dt)
            if is_holder:
                c_u ^= c_loc
            b2a_np = sim_b2a_lanes_np(
                r_bit_loc, u0_b2a, u1_b2a, k, m, is_holder
            )
            if lift:
                r_msb_loc = (
                    (r_y_loc >> np.uint64(m - 1)) & np.uint64(1)
                    if is_holder
                    else np.uint64(0)
                )
                rl_np = (u0_rl - u1_rl + (r_y_loc if is_holder else 0)).view(
                    np.int64
                )
                rm_np = (u0_rm - u1_rm + r_msb_loc).view(np.int64)

        return (
            to_jax(r_np, device=dev, dtype=DATATYPE),
            to_jax(oh_np.view(np.int64), device=dev, dtype=DATATYPE),
            to_jax(a_np.view(np.int64), device=dev, dtype=DATATYPE),
            to_jax(c_u, device=dev, dtype=j_dt),
            to_jax(b2a_np, device=dev, dtype=DATATYPE),
            to_jax(rl_np, device=dev, dtype=DATATYPE) if lift else None,
            to_jax(rm_np, device=dev, dtype=DATATYPE) if lift else None,
        )

    def generate_step(
        self,
        n,
        kind,
        nbits,
        chunk_bits=0,
        mode="cmp",
        f2_monos=True,
        device=None,
    ):
        """Generate Step comparison / ARS material for `n` elements."""
        from prix.step import kernels as step_kernels

        if device is None:
            device = self.device
        n = int(n)
        lay = step_kernels.resolve_layout(
            kind, int(nbits), int(chunk_bits), f2_monos=bool(f2_monos)
        )
        k_masks, _ = step_kernels.mode_k_and_neg(mode)
        width = step_kernels.block_width(lay, mode)
        bits = step_kernels.preproc_bits(lay, n, mode)
        is_rank0 = self.rank == 0
        _acct_preproc(bits)
        tot = n * (1 + k_masks + width)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            tot, n * (1 + k_masks) if is_rank0 else 0
        )
        shares = _sim_step_jit(
            c_loc, c0, c1, s_loc, sd0, sd1, n, lay, str(mode), is_rank0
        )
        return _wrap_shares(
            shares, ("arithmetic", "binary", "arithmetic"), device=device
        )

    def generate_step_sum(
        self,
        size,
        kind,
        nbits,
        chunk_bits=0,
        mode="cmp",
        device=None,
    ):
        """Generate weighted-sum Step comparison / ARS material."""
        from prix.step import sum_kernels

        if device is None:
            device = self.device
        n = int(size[0]) if isinstance(size, (tuple, list)) else int(size)
        lay = sum_kernels.resolve_sum_layout(
            int(nbits), int(chunk_bits), kind=kind, mode=str(mode)
        )
        k_masks, _ = sum_kernels.mode_k_and_neg(mode)
        width = sum_kernels.block_width(lay, mode)
        bits = sum_kernels.preproc_bits(lay, n, mode)
        is_rank0 = self.rank == 0
        _acct_preproc(bits)
        packed_n = sum_kernels.rho_packed_len(lay, n)
        n_rho = k_masks * lay.rho_words * packed_n
        tot = n + n_rho + n * width
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            tot, (n + n_rho) if is_rank0 else 0
        )
        prg_id = _c_sim_prg_id()
        if (
            prg_id is not None
            and n > 0
            and sum_kernels._sum_layout_c_compatible(lay, dealer=True)
            and ensure_step_sum_prg_ffi()
        ):
            shares = _sim_step_sum_ffi_jit(
                c_loc,
                c0,
                c1,
                s_loc,
                sd0,
                sd1,
                n,
                lay,
                str(mode),
                is_rank0,
                prg_id=prg_id,
            )
        else:
            shares = _sim_step_sum_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, n, lay, str(mode), is_rank0
            )
        return _wrap_shares(
            shares, ("arithmetic", "arithmetic", "arithmetic"), device=device
        )

    def generate_step_tele(self, size, shift, max_chunks=16, device=None):
        """Generate 1-round Telescoping-Step truncation material."""
        from prix.step import tele_kernels

        if device is None:
            device = self.device
        n = int(size[0]) if isinstance(size, (tuple, list)) else int(size)
        lay = tele_kernels.resolve_tele_layout(
            int(shift), max_chunks=int(max_chunks)
        )
        width = lay.width
        is_rank0 = self.rank == 0
        _acct_preproc(tele_kernels.preproc_bits(lay, n))
        tot = n * (1 + width)
        tot_loc = n * (1 + lay.n_u_words) if is_rank0 else 0
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(tot, tot_loc)
        prg_id = _c_sim_prg_id()
        if (
            prg_id is not None
            and n > 0
            and tele_kernels._tele_c_compatible(lay)
            and ensure_step_sum_prg_ffi()
        ):
            shares = _sim_step_tele_ffi_jit(
                c_loc,
                c0,
                c1,
                s_loc,
                sd0,
                sd1,
                n,
                lay,
                is_rank0,
                prg_id=prg_id,
            )
        else:
            shares = _sim_step_tele_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, n, lay, is_rank0
            )
        return _wrap_shares(shares, ("arithmetic", "arithmetic"), device=device)

    def generate_step_radix4_max(self, shape, nbits, chunk_bits=0, device=None):
        """Generate 3-round Step F2 radix-4 max correlation material."""
        from prix.step import sum_kernels

        if device is None:
            device = self.device
        shape_t = tuple(shape)
        n = int(np.prod(shape_t)) if len(shape_t) > 0 else 1
        lay = sum_kernels.resolve_sum_f2_layout(int(nbits), int(chunk_bits))
        f2_w = sum_kernels.f2_lut_words(lay)
        n6 = 6 * n
        packed_6n = sum_kernels.rho_packed_len(lay, n6)
        n_rho = lay.rho_words * packed_6n
        is_rank0 = self.rank == 0
        _acct_preproc(
            n * (64 * (45 + 6 * (lay.cdf_words + f2_w)) + 6 * lay.r2_bits)
        )
        tot = (3 + 21 + 21) * n + n_rho + lay.cdf_words * n6 + 6 * f2_w * n
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            tot, (3 * n + n_rho + n6) if is_rank0 else 0
        )
        prg_id = _c_sim_prg_id()
        if (
            prg_id is not None
            and n > 0
            and 1 <= f2_w <= 4
            and sum_kernels._sum_layout_c_compatible(lay, dealer=True)
            and ensure_step_sum_prg_ffi()
        ):
            shares = _sim_step_radix4_max_ffi_jit(
                c_loc,
                c0,
                c1,
                s_loc,
                sd0,
                sd1,
                shape_t,
                int(nbits),
                int(chunk_bits),
                is_rank0,
                prg_id=prg_id,
            )
        else:
            shares = _sim_step_radix4_max_jit(
                c_loc,
                c0,
                c1,
                s_loc,
                sd0,
                sd1,
                shape_t,
                int(nbits),
                int(chunk_bits),
                is_rank0,
            )
        return _wrap_shares(
            shares,
            (
                "arithmetic",
                "arithmetic",
                "arithmetic",
                "binary",
                "arithmetic",
                "arithmetic",
            ),
            device=device,
        )

    def generate_step_radix8_max(self, shape, nbits, chunk_bits=0, device=None):
        """Generate 3-round Step F2 radix-8 max correlation material."""
        from prix.step import sum_kernels

        if device is None:
            device = self.device
        shape_t = tuple(shape)
        n = int(np.prod(shape_t)) if len(shape_t) > 0 else 1
        lay = sum_kernels.resolve_sum_f2_layout(int(nbits), int(chunk_bits))
        f2_w = sum_kernels.f2_lut_words(lay)
        n28 = 28 * n
        packed_28n = sum_kernels.rho_packed_len(lay, n28)
        n_rho = lay.rho_words * packed_28n
        is_rank0 = self.rank == 0
        _acct_preproc(
            n * (64 * (1785 + 28 * (lay.cdf_words + f2_w)) + 28 * lay.r2_bits)
        )
        tot = (
            (7 + 7 * 127 + 7 * 127) * n
            + n_rho
            + lay.cdf_words * n28
            + 28 * f2_w * n
        )
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            tot, (7 * n + n_rho + n28) if is_rank0 else 0
        )
        shares = _sim_step_radix8_max_jit(
            c_loc,
            c0,
            c1,
            s_loc,
            sd0,
            sd1,
            shape_t,
            int(nbits),
            int(chunk_bits),
            is_rank0,
        )
        return _wrap_shares(
            shares,
            (
                "arithmetic",
                "arithmetic",
                "arithmetic",
                "binary",
                "arithmetic",
                "arithmetic",
            ),
            device=device,
        )

    def generate_step_bior2r(
        self,
        n,
        j_depths,
        lut_size,
        cmp_nbits=0,
        k_cmp=0,
        chunk_bits=0,
        device=None,
        rem_shift=0,
    ):
        """Generate 2-round NO-F Step bior LUT material in SimulatedDealer."""
        from prix.array import Array
        from prix.array import Ptype
        from prix.step import sum_kernels
        from prix.step import tele_kernels

        if device is None:
            device = self.device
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

        preproc_bits = 64 * n_i * (1 + k_wins * s_sz + 3 * n_act)
        tot = n_i + k_wins * n_i * s_sz + n_act * 3 * n_i
        loc_tot = n_i + n_act * 3 * n_i
        if rs_i > 0:
            lay_t = tele_kernels.resolve_tele_layout(rs_i, max_chunks=0)
            preproc_bits += 64 * n_i * (rs_i + 1)
            tot += (rs_i + 1) * n_i
            loc_tot += (1 + lay_t.n_u_words) * n_i
        for lay_b in lays_b:
            width_b = lay_b.cdf_words + k_lut_b * lay_b.lut_words + 3
            packed_n = sum_kernels.rho_packed_len(lay_b, n_i)
            n_rho_b = lay_b.rho_words * packed_n
            preproc_bits += n_i * (64 * width_b + lay_b.r2_bits)
            tot += n_rho_b + width_b * n_i
            loc_tot += n_rho_b
        if lay_cmp is not None:
            width_c = sum_kernels.block_width(lay_cmp, cmp_mode)
            packed_nc = sum_kernels.rho_packed_len(lay_cmp, n_i)
            n_rho_c = k_c * lay_cmp.rho_words * packed_nc
            preproc_bits += n_i * (64 * width_c + k_c * lay_cmp.r2_bits)
            tot += n_rho_c + width_c * n_i
            loc_tot += n_rho_c

        is_rank0 = self.rank == 0
        _acct_preproc(preproc_bits)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            tot, loc_tot if is_rank0 else 0
        )

        prg_id = _c_sim_prg_id()
        ctr_ok = (
            False
            if prg_id is None
            else (
                ensure_chacha12_ctr_ffi()
                if prg_id == 1
                else ensure_aes_ctr_ffi()
            )
        )
        use_ffi = (
            rs_i == 0
            and prg_id is not None
            and n_i > 0
            and all(
                sum_kernels._sum_layout_c_compatible(lb, dealer=True)
                for lb in lays_b
            )
            and (
                lay_cmp is None
                or sum_kernels._sum_layout_c_compatible(lay_cmp, dealer=True)
            )
            and ctr_ok
            and ensure_step_sum_prg_ffi()
        )
        if use_ffi:
            r_sh, e_sh, u_sh, rb_shs, bb_shs, cr_sh, cb_sh = (
                _sim_step_bior2r_ffi_jit(
                    c_loc,
                    c0,
                    c1,
                    s_loc,
                    sd0,
                    sd1,
                    n_i,
                    jd,
                    s_sz,
                    c_nb,
                    k_c,
                    cb,
                    is_rank0,
                    prg_id=prg_id,
                )
            )
            tele_sh = None
        else:
            sim_out = _sim_step_bior2r_jit(
                c_loc,
                c0,
                c1,
                s_loc,
                sd0,
                sd1,
                n_i,
                jd,
                s_sz,
                c_nb,
                k_c,
                cb,
                is_rank0,
                rem_shift=rs_i,
            )
            if rs_i > 0:
                r_sh, e_sh, u_sh, rb_shs, bb_shs, cr_sh, cb_sh, tele_sh = (
                    sim_out
                )
            else:
                r_sh, e_sh, u_sh, rb_shs, bb_shs, cr_sh, cb_sh = sim_out
                tele_sh = None

        def _wrap_arr(sh):
            return Array.from_shares(
                to_jax(sh, device=device, dtype=DATATYPE),
                precision=0,
                device=device,
                ptype=Ptype.arithmetic,
            )

        out = (
            _wrap_arr(r_sh),
            _wrap_arr(e_sh),
            _wrap_arr(u_sh),
            tuple(_wrap_arr(x) for x in rb_shs),
            tuple(_wrap_arr(x) for x in bb_shs),
            _wrap_arr(cr_sh) if cr_sh is not None else None,
            _wrap_arr(cb_sh) if cb_sh is not None else None,
        )
        if rs_i > 0:
            return (*out, _wrap_arr(tele_sh))
        return out

    def generate_step_y0_gate(
        self,
        n,
        lut_size,
        j_bits,
        cmp_nbits,
        k_cmp,
        s_in=0,
        with_x_mask=False,
        chunk_bits=0,
        device=None,
    ):
        """Generate 2-round step_prob Y0 gate correlation in SimulatedDealer."""
        from prix.array import Array
        from prix.array import Ptype
        from prix.step import sum_kernels

        if device is None:
            device = self.device
        n_i = int(n)
        s_sz = int(lut_size)
        j_i = int(j_bits)
        c_nb = int(cmp_nbits)
        k_c = int(k_cmp)
        s_in_i = int(s_in)
        wx = bool(with_x_mask)
        cb = int(chunk_bits)
        n_u = 3 if wx else 2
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
        packed_n = sum_kernels.rho_packed_len(lay_cmp, n_i)
        n_rho = k_c * lay_cmp.rho_words * packed_n
        extra_w = 2 if s_in_i > 0 else 0
        _acct_preproc(
            n_i
            * (
                64 * (1 + s_sz + n_u + width_c + extra_w)
                + k_c * lay_cmp.r2_bits
            )
        )
        tot = (
            n_i + n_i * s_sz + n_u * n_i + n_rho + width_c * n_i + extra_w * n_i
        )
        loc_tot = n_i + n_u * n_i + n_rho + extra_w * n_i
        is_rank0 = self.rank == 0
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            tot, loc_tot if is_rank0 else 0
        )

        prg_id = _c_sim_prg_id()
        use_ffi = (
            prg_id is not None
            and n_i > 0
            and sum_kernels._sum_layout_c_compatible(lay_cmp, dealer=True)
            and ensure_step_sum_prg_ffi()
        )
        if use_ffi:
            outs = _sim_step_y0_gate_ffi_jit(
                c_loc,
                c0,
                c1,
                s_loc,
                sd0,
                sd1,
                n_i,
                s_sz,
                j_i,
                c_nb,
                k_c,
                s_in_i,
                wx,
                cb,
                is_rank0,
                prg_id=prg_id,
            )
        else:
            outs = _sim_step_y0_gate_jit(
                c_loc,
                c0,
                c1,
                s_loc,
                sd0,
                sd1,
                n_i,
                s_sz,
                j_i,
                c_nb,
                k_c,
                s_in_i,
                wx,
                cb,
                is_rank0,
            )

        def _wrap_a(sh):
            return (
                Array.from_shares(
                    to_jax(sh, device=device, dtype=DATATYPE),
                    precision=0,
                    device=device,
                    ptype=Ptype.arithmetic,
                )
                if sh is not None
                else None
            )

        return tuple(_wrap_a(s) for s in outs)

    def generate_step_y0_multi_gate(
        self,
        n,
        lut_size,
        j_depths,
        cmp_nbits,
        k_cmp,
        saturate,
        s_in=0,
        chunk_bits=0,
        device=None,
    ):
        """Generate multi-window 2-round Y0 gate shares in SimulatedDealer."""
        from prix.array import Array
        from prix.array import Ptype
        from prix.step import sum_kernels

        if device is None:
            device = self.device
        n_i = int(n)
        s_sz = int(lut_size)
        jd_t = tuple(int(j) for j in j_depths)
        ds_t = tuple(max(0, j - 12) for j in jd_t)
        wl_t = tuple(j - d for j, d in zip(jd_t, ds_t, strict=True))
        k_wins = len(jd_t)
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
        packed_n = sum_kernels.rho_packed_len(lay_cmp, n_i)
        n_rho = k_c * lay_cmp.rho_words * packed_n
        _acct_preproc(
            n_i
            * (64 * (1 + k_wins * (s_sz + 2) + width_c) + k_c * lay_cmp.r2_bits)
        )
        tot = (
            n_i + k_wins * n_i * s_sz + 2 * k_wins * n_i + n_rho + width_c * n_i
        )
        n_r_loc = 2 * n_i if s_in_i > 0 else n_i
        loc_tot = n_r_loc + 2 * k_wins * n_i + n_rho
        is_rank0 = self.rank == 0
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            tot, loc_tot if is_rank0 else 0
        )
        outs = _sim_step_y0_multi_gate_jit(
            c_loc,
            c0,
            c1,
            s_loc,
            sd0,
            sd1,
            n_i,
            s_sz,
            jd_t,
            ds_t,
            wl_t,
            c_nb,
            k_c,
            sat,
            s_in_i,
            cb,
            is_rank0,
        )

        def _wrap_a(sh):
            return (
                Array.from_shares(
                    to_jax(sh, device=device, dtype=DATATYPE),
                    precision=0,
                    device=device,
                    ptype=Ptype.arithmetic,
                )
                if sh is not None
                else None
            )

        return tuple(_wrap_a(s) for s in outs)

    def generate_step_spline_f2(
        self, n, cmp_nbits, k_thresh, max_chunk_bits=0, device=None
    ):
        """Generate 3r exact F2-Step Spline material in SimulatedDealer."""
        from prix.array import Array
        from prix.array import Ptype
        from prix.step import spline as step_spline
        from prix.step import sum_kernels

        if device is None:
            device = self.device
        n_i = int(n)
        c_nb = int(cmp_nbits)
        k_t = int(k_thresh)
        mcb = int(max_chunk_bits)
        lay = step_spline.resolve_step_spline_f2_layout(c_nb, mcb)
        _, _, _, n_f2w = step_spline.f2_spline_lut_packing(lay, k_t)
        packed_n = sum_kernels.rho_packed_len(lay, n_i)
        n_rho = k_t * lay.rho_words * packed_n
        _acct_preproc(
            n_i
            * (64 * (1 + lay.cdf_words + n_f2w + 2 * k_t) + k_t * lay.r2_bits)
        )
        tot = n_i + n_rho + (lay.cdf_words + n_f2w + 2 * k_t) * n_i
        loc_tot = n_i + n_rho + k_t * n_i
        is_rank0 = self.rank == 0
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            tot, loc_tot if is_rank0 else 0
        )
        prg_id = _c_sim_prg_id()
        use_ffi = (
            prg_id is not None
            and n_i > 0
            and k_t > 0
            and sum_kernels._sum_layout_c_compatible(lay, dealer=True)
            and ensure_step_sum_prg_ffi()
        )
        if use_ffi:
            r_sh, cdf_sh, rho_sh, f2_lut_sh, m_sh, rm_sh = (
                _sim_step_spline_f2_ffi_jit(
                    c_loc,
                    c0,
                    c1,
                    s_loc,
                    sd0,
                    sd1,
                    n_i,
                    c_nb,
                    k_t,
                    mcb,
                    is_rank0,
                    prg_id=prg_id,
                )
            )
        else:
            r_sh, cdf_sh, rho_sh, f2_lut_sh, m_sh, rm_sh = (
                _sim_step_spline_f2_jit(
                    c_loc,
                    c0,
                    c1,
                    s_loc,
                    sd0,
                    sd1,
                    n_i,
                    c_nb,
                    k_t,
                    mcb,
                    is_rank0,
                )
            )

        def _wrap(sh, ptype=Ptype.arithmetic):
            return Array.from_shares(
                to_jax(sh, device=device, dtype=DATATYPE),
                precision=0,
                device=device,
                ptype=ptype,
            )

        return (
            _wrap(r_sh),
            _wrap(cdf_sh),
            _wrap(rho_sh),
            _wrap(f2_lut_sh, Ptype.binary),
            _wrap(m_sh),
            _wrap(rm_sh),
        )

    def generate_step_spline_2r(
        self,
        n,
        cmp_nbits,
        shift_idx,
        k_thresh,
        s_in=0,
        max_chunk_bits=0,
        device=None,
    ):
        """Generate 2r prob Ring Step Spline material in SimulatedDealer."""
        from prix.array import Array
        from prix.array import Ptype
        from prix.step import spline as step_spline
        from prix.step import sum_kernels

        if device is None:
            device = self.device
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
        packed_n = sum_kernels.rho_packed_len(lay, n_i)
        n_rho = k_t * lay.rho_words * packed_n
        extra_w = 2 if s_in_i > 0 else 0
        _acct_preproc(n_i * (64 * (1 + width_c + extra_w) + k_t * lay.r2_bits))
        tot = n_i + n_rho + (width_c + extra_w) * n_i
        loc_tot = n_i + n_rho + extra_w * n_i
        is_rank0 = self.rank == 0
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            tot, loc_tot if is_rank0 else 0
        )
        prg_id = _c_sim_prg_id()
        use_ffi = (
            prg_id is not None
            and n_i > 0
            and k_t > 0
            and lay.nbits <= 62
            and sh_i + lay.nbits <= 64
            and s_in_i < 62
            and sum_kernels._sum_layout_c_compatible(lay, dealer=True)
            and ensure_step_sum_prg_ffi()
        )
        if use_ffi:
            outs = _sim_step_spline_2r_ffi_jit(
                c_loc,
                c0,
                c1,
                s_loc,
                sd0,
                sd1,
                n_i,
                c_nb,
                sh_i,
                k_t,
                s_in_i,
                mcb,
                is_rank0,
                prg_id=prg_id,
            )
        else:
            outs = _sim_step_spline_2r_jit(
                c_loc,
                c0,
                c1,
                s_loc,
                sd0,
                sd1,
                n_i,
                c_nb,
                sh_i,
                k_t,
                s_in_i,
                mcb,
                is_rank0,
            )

        def _wrap_a(sh):
            return (
                Array.from_shares(
                    to_jax(sh, device=device, dtype=DATATYPE),
                    precision=0,
                    device=device,
                    ptype=Ptype.arithmetic,
                )
                if sh is not None
                else None
            )

        return tuple(_wrap_a(s) for s in outs)

    def prob_trunc_rng(self, size, l_bits, m, device=None):
        """Generate probabilistic truncation masks `(r, r_prime, b)`."""
        if device is None:
            device = self.device
        shape = tuple(size)
        is_rank0 = self.rank == 0
        # r (l_bits - m bits), r' (m bits), b (1 bit)
        _acct_preproc((int(l_bits) + 1) * int(np.prod(shape)))
        if use_fused_kernels():
            n = int(np.prod(shape)) if len(shape) > 0 else 1
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                3 * n, 3 * n if is_rank0 else 0
            )
            shares = _sim_prob_trunc_rng_jit(
                c_loc,
                c0,
                c1,
                s_loc,
                sd0,
                sd1,
                shape,
                int(l_bits - m),
                int(m),
                is_rank0,
            )
            return _wrap_shares(
                shares,
                ("arithmetic", "arithmetic", "arithmetic"),
                device=device,
            )
        if is_rank0:
            r_np = generate_kbit_random_tensor_np(
                shape, bitlength=l_bits - m, device=device
            )
            rp_np = generate_kbit_random_tensor_np(
                shape, bitlength=m, device=device
            )
            b_np = generate_kbit_random_tensor_np(
                shape, bitlength=1, device=device
            )
            tensors = [r_np, rp_np, b_np]
        else:
            tensors = [None, None, None]
        return tuple(
            _share_batch_np(
                tensors,
                (shape, shape, shape),
                ("arithmetic", "arithmetic", "arithmetic"),
                device=device,
            )
        )

    def generate_trig_triple(self, size, period, terms, device=None):
        """Generate trigonometric triple `(t, sin(k*t), cos(k*t))`."""
        if device is None:
            device = self.device
        shape = tuple(size)
        n0 = int(np.prod(shape)) if len(shape) > 0 else 1
        terms_int = int(terms)
        n_uv = terms_int * n0
        prec = int(cfg.encoder.precision_bits)
        scale = 1 << prec
        period_f = float(period)
        period_scaled = int(round(period_f * scale))
        _check_trig_period(period_scaled)
        is_rank0 = self.rank == 0
        _acct_preproc(64 * (n0 + 2 * n_uv))
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            n0 + 2 * n_uv, n0 if is_rank0 else 0
        )
        shares = _sim_trig_triple_jit(
            c_loc,
            c0,
            c1,
            s_loc,
            sd0,
            sd1,
            shape,
            period_scaled,
            period_f,
            terms_int,
            scale,
            is_rank0,
        )
        return _wrap_shares(
            shares,
            ("arithmetic", "arithmetic", "arithmetic"),
            device=device,
            precision=prec,
        )

    def generate_linear_triple(
        self,
        size0,
        size1,
        op="matmul",
        device=None,
        _w_plain=None,
        _wview=None,
        _dev_b=None,
        *args,
        _w_src=0,
        **kwargs,
    ):
        """Generate a static-weight linear correlation `(a, c = op(a, W))`.

        `W` is a model weight parameter of shape `size1`. Only `a` and `c` are
        shared; in the online phase, only `x - a` is opened (0 online bytes for
        W).

        The simulated dealer's role is played by the party that holds W in
        plaintext, rank `_w_src` (the public `src` of
        `.make_private(src=...)`); it draws `a` locally and adds a.W to its
        share of `c`. Every party must pass the same `_w_src`.
        """
        if device is None:
            device = self.device
        s0, s1 = tuple(size0), tuple(size1)
        # "is_rank0" below means "plays the dealer for this weight"
        # (the plaintext holder).
        is_rank0 = self.rank == int(_w_src or 0)
        dev_a = device[0] if isinstance(device, (tuple, list)) else device
        dev_b = _dev_b if _dev_b is not None else dev_a
        if op == "matmul" and len(s0) >= 2 and len(s1) >= 2:
            c_shape = jnp.broadcast_shapes(s0[:-2], s1[:-2]) + (s0[-2], s1[-1])
            n0 = int(np.prod(s0)) if len(s0) > 0 else 1
            n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
            _acct_preproc(64 * (n0 + n2))
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                n0 + n2, n0 if is_rank0 else 0
            )
            w_arg = (
                (
                    _w_plain
                    if _w_plain is not None
                    else to_jax(
                        jnp.zeros(s1, dtype=DATATYPE),
                        device=dev_b,
                        dtype=DATATYPE,
                    )
                )
                if is_rank0
                else jnp.zeros((1,), dtype=DATATYPE)
            )
            shares = _sim_linear_matmul_jit(
                w_arg, c_loc, c0, c1, s_loc, sd0, sd1, s0, c_shape, is_rank0
            )
            return _wrap_shares(
                shares, ("arithmetic", "arithmetic"), device=device
            )

        if op == "mul":
            c_shape = jnp.broadcast_shapes(s0, s1)
            n0 = int(np.prod(s0)) if len(s0) > 0 else 1
            n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
            _acct_preproc(64 * (n0 + n2))
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                n0 + n2, n0 if is_rank0 else 0
            )
            w_arg = (
                (
                    _w_plain
                    if _w_plain is not None
                    else to_jax(
                        jnp.zeros(s1, dtype=DATATYPE),
                        device=dev_b,
                        dtype=DATATYPE,
                    )
                )
                if is_rank0
                else jnp.zeros((1,), dtype=DATATYPE)
            )
            shares = _sim_linear_mul_jit(
                w_arg, c_loc, c0, c1, s_loc, sd0, sd1, s0, c_shape, is_rank0
            )
            return _wrap_shares(
                shares, ("arithmetic", "arithmetic"), device=device
            )

        if is_rank0:
            a = generate_random_ring_element(s0, device=dev_a)
            w_arg = (
                _w_plain
                if _w_plain is not None
                else to_jax(
                    jnp.zeros(s1, dtype=DATATYPE), device=dev_b, dtype=DATATYPE
                )
            )
            c = _eval_ring_op(op, a, w_arg, *args, **kwargs)
            tensors = [a, c]
            c_shape = c.shape
        else:
            tensors = [None, None]
            c_shape = jax.eval_shape(
                lambda a_s, b_s: _eval_ring_op(op, a_s, b_s, *args, **kwargs),
                jax.ShapeDtypeStruct(s0, DATATYPE),
                jax.ShapeDtypeStruct(s1, DATATYPE),
            ).shape
        _acct_preproc(64 * (int(np.prod(s0)) + int(np.prod(c_shape))))
        return tuple(
            _share_batch(
                tensors,
                (s0, c_shape),
                ("arithmetic", "arithmetic"),
                device=device,
                src=int(_w_src or 0),
            )
        )

    def generate_square_and_linear_mul(
        self,
        size0,
        size1,
        device=None,
        _w_plain=None,
        _wview=None,
        _dev_b=None,
        _w_src=0,
    ):
        """Generate `(r, r^2, r * W)` sharing mask `r` for static `W`."""
        if device is None:
            device = self.device
        s0, s1 = tuple(size0), tuple(size1)
        c_shape = jnp.broadcast_shapes(s0, s1)
        n0 = int(np.prod(s0)) if len(s0) > 0 else 1
        n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
        _acct_preproc(64 * (2 * n0 + n2))
        is_rank0 = self.rank == int(_w_src or 0)
        dev_a = device[0] if isinstance(device, (tuple, list)) else device
        dev_b = _dev_b if _dev_b is not None else dev_a
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            2 * n0 + n2, n0 if is_rank0 else 0
        )
        w_arg = (
            (
                _w_plain
                if _w_plain is not None
                else to_jax(
                    jnp.zeros(s1, dtype=DATATYPE), device=dev_b, dtype=DATATYPE
                )
            )
            if is_rank0
            else jnp.zeros((1,), dtype=DATATYPE)
        )
        shares = _sim_square_and_linear_mul_jit(
            w_arg, c_loc, c0, c1, s_loc, sd0, sd1, s0, c_shape, is_rank0
        )
        dev_out = (
            (dev_a, dev_a, device[1] if len(device) > 1 else dev_a)
            if isinstance(device, (tuple, list))
            else device
        )
        return _wrap_shares(
            shares, ("arithmetic", "arithmetic", "arithmetic"), device=dev_out
        )

    def generate_square_and_mul(self, size0, size1, device=None):
        """Generate `(r, r^2, b, r * b)` sharing mask `r` for private `w`."""
        if device is None:
            device = self.device
        s0, s1 = tuple(size0), tuple(size1)
        c_shape = jnp.broadcast_shapes(s0, s1)
        n0 = int(np.prod(s0)) if len(s0) > 0 else 1
        n1 = int(np.prod(s1)) if len(s1) > 0 else 1
        n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
        _acct_preproc(64 * (2 * n0 + n1 + n2))
        is_rank0 = self.rank == 0
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            2 * n0 + n1 + n2, n0 + n1 if is_rank0 else 0
        )
        shares = _sim_square_and_mul_jit(
            c_loc, c0, c1, s_loc, sd0, sd1, s0, s1, c_shape, is_rank0
        )
        if isinstance(device, (tuple, list)):
            dev_a = device[0] if len(device) > 0 else None
            dev_b = device[1] if len(device) > 1 else dev_a
            dev_c = device[2] if len(device) > 2 else dev_a
            dev_out = (dev_a, dev_a, dev_b, dev_c)
        else:
            dev_out = device
        return _wrap_shares(
            shares,
            ("arithmetic", "arithmetic", "arithmetic", "arithmetic"),
            device=dev_out,
        )

    def generate_dcf_key(self, size, nbits=63, mode="ltz", device=None):
        """Generate correlated FSS/DCF comparison keys and masks.

        Supports `mode` in ('ltz', 'relu', 'ltz_abs_lt', 'multi_<M>').
        """
        import prix
        from prix.fss import _sim_dcf_key_jit
        from prix.fss import dpf_cw_levels
        from prix.fss import fss_prg_lanes

        if device is None:
            device = self.device
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        is_rank0 = self.rank == 0
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        lanes = fss_prg_lanes()
        dpf_lvls = dpf_cw_levels(int(nbits), True)
        if mode.startswith("multi_"):
            m_multi = int(mode.split("_")[1])
            s_glob, c_glob = g_glob.next_offset(
                (3 + m_multi + 2 * (lanes - 1)) * n
            )
            k_przs = 2 + 2 * m_multi
            _acct_fss_key(
                n,
                dpf_levels=dpf_lvls,
                ring_elems=1 + m_multi,
                bit_elems=1 + m_multi,
            )
        elif mode == "ltz":
            s_glob, c_glob = g_glob.next_offset((4 + 2 * (lanes - 1)) * n)
            k_przs = 4
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=2, bit_elems=2)
        elif mode == "relu":
            s_glob, c_glob = g_glob.next_offset((4 + 2 * (lanes - 1)) * n)
            k_przs = 5
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=3, bit_elems=2)
        elif mode == "ltz_abs_lt_b2a":
            s_glob, c_glob = g_glob.next_offset((4 + 2 * (lanes - 1)) * n)
            k_przs = 6
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=3, bit_elems=3)
        else:
            s_glob, c_glob = g_glob.next_offset((4 + 2 * (lanes - 1)) * n)
            k_przs = 7
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=4, bit_elems=3)

        s0, c0 = g0.next_offset(k_przs * n)
        s1, c1 = g1.next_offset(k_przs * n)
        outs = _sim_dcf_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(nbits),
            str(mode),
            is_rank0,
            lanes,
        )
        return _place_tuple(outs, shape, device=device)

    def generate_radix4_max_key(self, size, nbits=63, device=None):
        """Generate correlated 4-way FSS max keys and one-hot mask tables."""
        import prix
        from prix.fss import _sim_radix4_max_key_jit
        from prix.fss import dpf_cw_levels
        from prix.fss import fss_prg_lanes

        if device is None:
            device = self.device
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        nbits_i = int(nbits)
        is_rank0 = self.rank == 0
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        lanes = fss_prg_lanes()
        dpf_lvls = dpf_cw_levels(nbits_i, True)
        _acct_fss_key(n, dpf_levels=6 * dpf_lvls, ring_elems=45, bit_elems=12)
        s_glob, c_glob = g_glob.next_offset((9 + 12 * lanes) * n)
        s0, c0 = g0.next_offset(57 * n)
        s1, c1 = g1.next_offset(57 * n)
        outs = _sim_radix4_max_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            nbits_i,
            is_rank0,
            lanes,
        )
        return _place_tuple(outs, shape, device=device)

    def generate_sigma_tr_key(self, size, j_depth, device=None, with_msb=False):
        """Generate the key for SIGMA's 1-round faithful Truncate-Reduce.

        Includes shares of the mask `r` and of `r >> j_depth`, plus a
        single-path `j_depth`-level arithmetic DCF key for the carry
        `1{x_hat_lo < r_lo}`; with `with_msb`, also shares of MSB(r) for
        SIGMA's arithmetic right shift with input gap (`fss.sigma_ars_trunc`).
        """
        import prix
        from prix.fss import _sim_sigma_tr_key_jit

        if device is None:
            device = self.device
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        is_rank0 = self.rank == 0
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        s_glob, c_glob = g_glob.next_offset(5 * n)
        k = 3 if with_msb else 2
        s0, c0 = g0.next_offset(k * n)
        s1, c1 = g1.next_offset(k * n)
        _acct_fss_key(
            n, dcf_levels=int(j_depth), ring_elems=k
        )  # j-level arithmetic DCF + (r, r_hi[, msb_r]) shares
        outs = _sim_sigma_tr_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(j_depth),
            is_rank0,
            2,
            bool(with_msb),
        )
        return _place_tuple(outs, shape, device=device)

    def generate_spline_key(self, size, *spec, device=None):
        """Generate a FuseFSS spline-gate key (`prix.fss.spline`).

        `spec` is `prix.fss.spline.spec_args(...)`. Returns `(r_sh, rho_sh,
        s_init, cw_all, v_cw_all, g_cw)`: the input-mask share, the share of
        `rho = (1, -r, r^2, ...)`, this party's `n` vector-DCF root seeds and
        the correction words.
        """
        import prix
        from prix.fss import spline as fss_spline

        if device is None:
            device = self.device
        _, _, coeffs, nbits, _ = fss_spline.spec_from_args(*spec)
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        p = int(coeffs.shape[1])
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        s_glob, c_glob = g_glob.next_offset(5 * n)
        s0, c0 = g0.next_offset((1 + p) * n)
        s1, c1 = g1.next_offset((1 + p) * n)
        shift, poly_shift, poly_nbits = fss_spline.poly_params_from_args(*spec)
        r_sh, rho_sh, s_init, cw_all, v_cw_all, g_cw = _sim_spline_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            n,
            p,
            nbits,
            shift,
            poly_shift,
            poly_nbits,
            self.rank == 0,
        )
        bits = fss_spline.spline_key_bits(n, p, nbits)
        _acct_preproc(bits, bits)
        return _place_tuple(
            (r_sh.reshape(shape), rho_sh, s_init, cw_all, v_cw_all, g_cw),
            shape,
            device=device,
        )

    def generate_grotto_key(self, size, *spec, device=None):
        """Generate a Grotto-selected spline-gate key (`prix.fss.grotto`).

        `spec` is `prix.fss.spline.spec_args(...)`. Returns `(r_sh, s_init,
        cw_all, t_sh)`: the input-mask share, this party's DPF root seeds,
        the DPF correction words and the product-correlation shares.
        """
        import prix
        from prix.fss import grotto
        from prix.fss import spline as fss_spline

        if device is None:
            device = self.device
        _, _, coeffs, nbits, _ = fss_spline.spec_from_args(*spec)
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        p = int(coeffs.shape[1])
        t_n = grotto.tuple_words(p)
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        s_glob, c_glob = g_glob.next_offset((6 + p) * n)
        s0, c0 = g0.next_offset((1 + t_n) * n)
        s1, c1 = g1.next_offset((1 + t_n) * n)
        shift, poly_shift, poly_nbits = fss_spline.poly_params_from_args(*spec)
        r_sh, s_init, cw_all, t_sh = _sim_grotto_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            n,
            p,
            nbits,
            shift,
            poly_shift,
            poly_nbits,
            self.rank == 0,
        )
        bits = grotto.grotto_key_bits(n, p, nbits)
        _acct_preproc(bits, bits)
        return _place_tuple(
            (r_sh.reshape(shape), s_init, cw_all, t_sh), shape, device=device
        )

    def generate_fusefss_key(self, size, *spec, step=None, device=None):
        """Generate a FuseFSS DMPF gate key (`prix.fss.fusefss`).

        `spec` is `prix.fss.fusefss.spec_args(...)`. Returns `(r_sh, base_sh,
        s_init, cw_all, v_cw_all, g_cw)` when `step is None`, `r_sh` when
        `step == 'mask'`, or `(base_sh, s_init, cw_all, v_cw_all, g_cw)` when
        `step == ('chunk', off, total_n)`.
        """
        import prix
        from prix.fss import fusefss

        if device is None:
            device = self.device
        starts, origins, coeffs, nbits, _, poly_shift = fusefss.spec_from_args(
            *spec
        )
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        m_pieces = int(starts.shape[0])
        p = int(coeffs.shape[1])
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        pending = getattr(self, "_pending_fusefss_r", None)
        if pending is None:
            pending = self._pending_fusefss_r = []

        if step == "mask":
            s_glob, c_glob = g_glob.next_offset(n)
            s0, c0 = g0.next_offset(n)
            s1, c1 = g1.next_offset(n)
            r, r_sh = _sim_fusefss_mask_jit(
                c_glob, c0, c1, s_glob, s0, s1, n, self.rank == 0
            )
            pending.append([r, 0, n])
            _acct_preproc(n * 64, n * 64)
            return _place_tuple((r_sh.reshape(shape),), shape, device=device)[0]

        if isinstance(step, (tuple, list)) and step and step[0] == "chunk":
            _, off, total_n = step
            r_sl = pop_fusefss_mask_slice(pending, off, n, total_n)
            s_glob, c_glob = g_glob.next_offset(4 * m_pieces * n)
            s0, c0 = g0.next_offset(p * n)
            s1, c1 = g1.next_offset(p * n)
            base_sh, s_init, cw_all, v_cw_all, g_cw = _sim_fusefss_chunk_jit(
                r_sl,
                c_glob,
                c0,
                c1,
                s_glob,
                s0,
                s1,
                jnp.asarray(starts),
                jnp.asarray(origins),
                jnp.asarray(coeffs),
                n,
                m_pieces,
                p,
                nbits,
                poly_shift,
                self.rank == 0,
            )
            bits = fusefss.fusefss_key_bits(n, m_pieces, p, nbits) - n * 64
            _acct_preproc(bits, bits)
            return _place_tuple(
                (base_sh, s_init, cw_all, v_cw_all, g_cw),
                shape,
                device=device,
            )

        s_glob, c_glob = g_glob.next_offset((1 + 4 * m_pieces) * n)
        s0, c0 = g0.next_offset((1 + p) * n)
        s1, c1 = g1.next_offset((1 + p) * n)
        r_sh, base_sh, s_init, cw_all, v_cw_all, g_cw = _sim_fusefss_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            jnp.asarray(starts),
            jnp.asarray(origins),
            jnp.asarray(coeffs),
            n,
            m_pieces,
            p,
            nbits,
            poly_shift,
            self.rank == 0,
        )
        bits = fusefss.fusefss_key_bits(n, m_pieces, p, nbits)
        _acct_preproc(bits, bits)
        return _place_tuple(
            (r_sh.reshape(shape), base_sh, s_init, cw_all, v_cw_all, g_cw),
            shape,
            device=device,
        )

    def generate_wave_key(
        self, size, J=5, j_depth=14, mode="bior", device=None
    ):
        """Generate correlated Wave FSS keys (`mode` in ('haar', 'bior')).

        - 'haar': (J + j_depth)-level DPF key + Beaver multiplication triple
          (U, IP, U*IP).
        - 'bior': (J + j_depth)-level DPF key + j_depth-level arithmetic DCF
          key + Generalized Beaver 8-tuple (U, A, B, X, A*X - B, U*X, U*A,
          U*(A*X - B)).
        """
        import prix
        from prix.dealer.fss_kernels import _sim_wave_key_jit

        if device is None:
            device = self.device
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        is_rank0 = self.rank == 0
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        mode_s = str(mode)
        k_glob = 7 if mode_s == "haar" else (9 if mode_s == "bior_tr" else 13)
        k_przs = 4 if mode_s == "haar" else (9 if mode_s == "bior_tr" else 10)
        s_glob, c_glob = g_glob.next_offset(k_glob * n)
        s0, c0 = g0.next_offset(k_przs * n)
        s1, c1 = g1.next_offset(k_przs * n)
        # Key: DPF CWs (+ DCF CWs for 'bior') + mask share(s) + Beaver tuple
        # shares.
        if mode_s == "haar":
            _acct_fss_key(n, dpf_levels=int(J) + int(j_depth), ring_elems=4)
        elif mode_s == "bior_tr":
            _acct_fss_key(n, dpf_levels=int(J), ring_elems=9)
        else:
            _acct_fss_key(
                n,
                dpf_levels=int(J) + int(j_depth),
                dcf_levels=int(j_depth),
                ring_elems=10,
            )
        outs = _sim_wave_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(J),
            int(j_depth),
            mode_s,
            is_rank0,
            2,
        )
        return _place_tuple(outs, shape, device=device)

    def generate_wave_full_key(
        self, size, J, j_depth, nbits=64, linear=False, device=None
    ):
        """Generate a full-domain Wave LUT key (`prix.fss.wave`, Section 6.2).

        Returns `(r_sh, r_lo_sh, s_dpf, cw_dpf, s_dcf, cw_dcf, v_cw_dcf,
        g_cw_dcf, t_sh)`: the `nbits`-level DPF for the mask, the `j_depth`
        DCF of Wave's `bior` mode and the product-correlation shares.
        """
        import prix
        from prix.fss import wave_full

        if device is None:
            device = self.device
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        k = 2 + wave_full.wave_full_tuple_rows(bool(linear))
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        s_glob, c_glob = g_glob.next_offset(14 * n)
        s0, c0 = g0.next_offset(k * n)
        s1, c1 = g1.next_offset(k * n)
        _acct_fss_key(
            n, dpf_levels=int(nbits), dcf_levels=int(j_depth), ring_elems=k
        )
        outs = _sim_wave_full_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            n,
            int(nbits),
            int(j_depth),
            bool(linear),
            self.rank == 0,
        )
        return _place_tuple(
            (outs[0].reshape(shape),) + tuple(outs[1:]), shape, device=device
        )

    def generate_gated_wave_key(
        self,
        size,
        nbits=63,
        dcf_mode="ltz_abs_lt",
        J=5,
        j_depths=(14,),
        wave_mode="bior",
        device=None,
    ):
        """Generate correlated comparison and Wave FSS keys sharing one mask."""
        import prix
        from prix.dealer.fss_kernels import _sim_gated_wave_key_jit
        from prix.fss import dpf_cw_levels
        from prix.fss import fss_prg_lanes

        if device is None:
            device = self.device
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        is_rank0 = self.rank == 0
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        lanes = fss_prg_lanes()
        dpf_lvls = dpf_cw_levels(int(nbits), True)
        dcf_s = str(dcf_mode)
        wmode = str(wave_mode)
        is_multi = dcf_s.startswith("multi_")
        m_multi = int(dcf_s.split("_")[1]) if is_multi else 0

        dcf_glob = (
            (3 + m_multi + 2 * (lanes - 1))
            if is_multi
            else (4 + 2 * (lanes - 1))
        )
        if is_multi:
            dcf_przs = 2 + 2 * m_multi
            ring_elems = 1 + m_multi
            bit_elems = 1 + m_multi
        elif dcf_s == "ltz":
            dcf_przs = 4
            ring_elems = 2
            bit_elems = 2
        elif dcf_s == "relu":
            dcf_przs = 5
            ring_elems = 3
            bit_elems = 2
        elif dcf_s == "ltz_abs_lt_b2a":
            dcf_przs = 6
            ring_elems = 3
            bit_elems = 3
        else:  # "ltz_abs_lt"
            dcf_przs = 7
            ring_elems = 4
            bit_elems = 3

        _acct_fss_key(
            n, dpf_levels=dpf_lvls, ring_elems=ring_elems, bit_elems=bit_elems
        )

        total_glob = dcf_glob
        total_przs = dcf_przs
        for jk_int in j_depths:
            jk = int(jk_int)
            if wmode == "haar" or jk == 0:
                total_glob += 6
                total_przs += 3
                _acct_fss_key(n, dpf_levels=int(J) + jk, ring_elems=3)
            else:
                total_glob += 12
                total_przs += 9
                _acct_fss_key(
                    n,
                    dpf_levels=int(J) + jk,
                    dcf_levels=jk,
                    ring_elems=9,
                )

        s_glob, c_glob = g_glob.next_offset(total_glob * n)
        s0, c0 = g0.next_offset(total_przs * n)
        s1, c1 = g1.next_offset(total_przs * n)

        outs = _sim_gated_wave_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(nbits),
            dcf_s,
            int(J),
            tuple(int(x) for x in j_depths),
            wmode,
            is_rank0,
            lanes,
        )
        return _place_tuple(outs, shape, device=device)

    def generate_dpf_embed_key(self, size, J, device=None):
        """Generate arithmetic DPF embedding keys in SimulatedDealer."""
        import prix
        from prix.fss import _sim_dpf_embed_key_jit

        if device is None:
            device = self.device
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        j_i = int(J)
        is_rank0 = self.rank == 0
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        s_glob, c_glob = g_glob.next_offset(5 * n)
        s0, c0 = g0.next_offset(n)
        s1, c1 = g1.next_offset(n)
        _acct_fss_key(n, dpf_levels=j_i, ring_elems=2)
        outs = _sim_dpf_embed_key_jit(
            c_glob, c0, c1, s_glob, s0, s1, shape, j_i, is_rank0
        )
        return _place_tuple(outs, shape, device=device)
