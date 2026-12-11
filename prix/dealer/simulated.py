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
from prix.dealer.kernels import _sim_step_jit
from prix.dealer.kernels import _sim_step_sum_ffi_jit
from prix.dealer.kernels import _sim_step_sum_jit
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
from prix.runtime.csrc_loader import ensure_step_sum_aes_ffi
from prix.runtime.csrc_loader import step_c_enabled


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
        if (
            jax.default_backend() == "cpu"
            and prng_tag() == "aes128-ni"
            and _host_aes_preferred()
            and _dkernels._prg_raw is _ORIG_PRG_RAW
            and step_c_enabled()
            and n_elem > 0
            and lut_sz >= 1
            and ensure_step_sum_aes_ffi()
        ):
            r_sh, oh_sh = _sim_one_hot_ffi_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, t_shape, lut_sz, is_rank0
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
        if (
            jax.default_backend() == "cpu"
            and prng_tag() == "aes128-ni"
            and _host_aes_preferred()
            and _dkernels._prg_raw is _ORIG_PRG_RAW
            and step_c_enabled()
            and n > 0
            and sum_kernels._sum_layout_c_compatible(lay, dealer=True)
            and ensure_step_sum_aes_ffi()
        ):
            shares = _sim_step_sum_ffi_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, n, lay, str(mode), is_rank0
            )
        else:
            shares = _sim_step_sum_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, n, lay, str(mode), is_rank0
            )
        return _wrap_shares(
            shares, ("arithmetic", "arithmetic", "arithmetic"), device=device
        )

    def generate_step_radix4_max(self, shape, nbits, chunk_bits=0, device=None):
        """Generate 3-round Step F2 radix-4 max correlation material."""
        from prix.dealer.kernels import _sim_step_radix4_max_jit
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

    def generate_step_bior2r(
        self,
        n,
        j_depths,
        lut_size,
        cmp_nbits=0,
        k_cmp=0,
        chunk_bits=0,
        device=None,
    ):
        """Generate 2-round NO-F Step bior LUT material in SimulatedDealer."""
        import ctypes

        from prix.array import Array
        from prix.array import Ptype
        import prix.dealer.kernels as _dkernels
        from prix.dealer.kernels import _ORIG_PRG_RAW
        from prix.dealer.kernels import _sim_step_bior2r_jit
        from prix.encoder import to_jax
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled
        from prix.step import sum_kernels

        if device is None:
            device = self.device
        n_i = int(n)
        jd = tuple(int(j) for j in j_depths)
        k_wins = len(jd)
        s_sz = int(lut_size)
        c_nb = int(cmp_nbits)
        k_c = int(k_cmp)
        cb = int(chunk_bits)
        act_j = [j for j in jd if j > 0]
        n_act = len(act_j)
        lays_b = [
            sum_kernels.resolve_sum_layout_custom(
                j_k, "ars", k_masks=1, k_lut=3, base_words=6, chunk_bits=cb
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
        for lay_b in lays_b:
            width_b = lay_b.cdf_words + 3 * lay_b.lut_words + 3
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

        use_c = (
            jax.default_backend() == "cpu"
            and prng_tag() == "aes128-ni"
            and _host_aes_preferred()
            and _dkernels._prg_raw is _ORIG_PRG_RAW
            and step_c_enabled()
            and n_i > 0
            and all(
                sum_kernels._sum_layout_c_compatible(lb, dealer=True)
                for lb in lays_b
            )
            and (
                lay_cmp is None
                or sum_kernels._sum_layout_c_compatible(lay_cmp, dealer=True)
            )
            and (lib := _get_aes_lib()) is not None
        )
        if use_c:
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            s_loc_np = np.ascontiguousarray(s_loc, dtype=np.uint64)
            s0_np = np.ascontiguousarray(sd0, dtype=np.uint64)
            s1_np = np.ascontiguousarray(sd1, dtype=np.uint64)
            slp = s_loc_np.ctypes.data_as(u64_p)
            s0p = s0_np.ctypes.data_as(u64_p)
            s1p = s1_np.ctypes.data_as(u64_p)
            c0_b = int(c0)
            c1_b = int(c1)
            cl_b = int(c_loc)

            r_np = np.empty((n_i,), dtype=np.int64)
            lib.prix_aes128_prg4(
                slp,
                ctypes.c_uint64(cl_b),
                ctypes.c_uint64(c0_b),
                ctypes.c_uint64(c1_b),
                s0p,
                s1p,
                r_np.ctypes.data_as(i64_p),
                ctypes.c_size_t(n_i),
            ) if False else None  # use existing PRG + one_hot helpers below
            # Draw r cleanly via _dkernels._key_jax -> aes128_ctr_u64
            u0_r = np.empty((n_i,), dtype=np.uint64)
            u1_r = np.empty((n_i,), dtype=np.uint64)
            lib.prix_aes128_ctr_u64(
                ctypes.c_uint64(s0_np[0]),
                ctypes.c_uint64(s0_np[1]),
                ctypes.c_uint64(c0_b),
                u0_r.ctypes.data_as(u64_p),
                ctypes.c_size_t(n_i),
            )
            lib.prix_aes128_ctr_u64(
                ctypes.c_uint64(s1_np[0]),
                ctypes.c_uint64(s1_np[1]),
                ctypes.c_uint64(c1_b),
                u1_r.ctypes.data_as(u64_p),
                ctypes.c_size_t(n_i),
            )
            if is_rank0:
                uloc_r = np.empty((n_i,), dtype=np.uint64)
                lib.prix_aes128_ctr_u64(
                    ctypes.c_uint64(s_loc_np[0]),
                    ctypes.c_uint64(s_loc_np[1]),
                    ctypes.c_uint64(cl_b),
                    uloc_r.ctypes.data_as(u64_p),
                    ctypes.c_size_t(n_i),
                )
                r_np = ((u0_r - u1_r) + uloc_r).view(np.int64)
            else:
                r_np = (u0_r - u1_r).view(np.int64)

            off = n_i
            loc_off = n_i
            e_np = np.empty((k_wins, n_i, s_sz), dtype=np.int64)
            for k_idx, j_k in enumerate(jd):
                ek_off = off + k_idx * n_i * s_sz
                rc = lib.prix_one_hot_shifted_sim_aes(
                    slp,
                    ctypes.c_uint64(cl_b),
                    s0p,
                    ctypes.c_uint64(c0_b + ek_off),
                    s1p,
                    ctypes.c_uint64(c1_b + ek_off),
                    ctypes.c_int(int(is_rank0)),
                    ctypes.c_size_t(n_i),
                    ctypes.c_size_t(s_sz),
                    ctypes.c_uint32(j_k),
                    e_np[k_idx].ctypes.data_as(i64_p),
                )
                check_aes_rc(rc, "prix_one_hot_shifted_sim_aes")
            off += k_wins * n_i * s_sz

            if n_act > 0:
                n_u = n_act * 3 * n_i
                u0_u = np.empty((n_u,), dtype=np.uint64)
                u1_u = np.empty((n_u,), dtype=np.uint64)
                lib.prix_aes128_ctr_u64(
                    ctypes.c_uint64(s0_np[0]),
                    ctypes.c_uint64(s0_np[1]),
                    ctypes.c_uint64(c0_b + off),
                    u0_u.ctypes.data_as(u64_p),
                    ctypes.c_size_t(n_u),
                )
                lib.prix_aes128_ctr_u64(
                    ctypes.c_uint64(s1_np[0]),
                    ctypes.c_uint64(s1_np[1]),
                    ctypes.c_uint64(c1_b + off),
                    u1_u.ctypes.data_as(u64_p),
                    ctypes.c_size_t(n_u),
                )
                if is_rank0:
                    uloc_u = np.empty((n_u,), dtype=np.uint64)
                    lib.prix_aes128_ctr_u64(
                        ctypes.c_uint64(s_loc_np[0]),
                        ctypes.c_uint64(s_loc_np[1]),
                        ctypes.c_uint64(cl_b + loc_off),
                        uloc_u.ctypes.data_as(u64_p),
                        ctypes.c_size_t(n_u),
                    )
                    u_np = (
                        ((u0_u - u1_u) + uloc_u)
                        .view(np.int64)
                        .reshape(n_act, 3, n_i)
                    )
                else:
                    u_np = (u0_u - u1_u).view(np.int64).reshape(n_act, 3, n_i)
                u_loc_base = loc_off
                off += n_u
                loc_off += n_u
            else:
                u_np = np.zeros((0, 3, n_i), dtype=np.int64)
                u_loc_base = loc_off

            rho_b_nps = []
            bb_nps = []
            for idx, (j_k, lay_b) in enumerate(zip(act_j, lays_b, strict=True)):
                width_b = lay_b.cdf_words + 3 * lay_b.lut_words + 3
                packed_n = sum_kernels.rho_packed_len(lay_b, n_i)
                n_rho_b = lay_b.rho_words * packed_n
                rho_np = np.empty(
                    (1, lay_b.rho_words, packed_n), dtype=np.int64
                )
                bb_np = np.empty((width_b, n_i), dtype=np.int64)
                meta_b = sum_kernels._sum_layout_meta_np(lay_b)
                rc = lib.prix_step_bior2r_borrow_sim_aes(
                    slp,
                    ctypes.c_uint64(cl_b),
                    ctypes.c_uint64(cl_b + u_loc_base + idx * 3 * n_i),
                    ctypes.c_uint64(cl_b + loc_off),
                    s0p,
                    ctypes.c_uint64(c0_b + off),
                    ctypes.c_uint64(c0_b + off + n_rho_b),
                    s1p,
                    ctypes.c_uint64(c1_b + off),
                    ctypes.c_uint64(c1_b + off + n_rho_b),
                    ctypes.c_int(int(is_rank0)),
                    ctypes.c_size_t(n_i),
                    ctypes.c_uint32(j_k),
                    meta_b.ctypes.data_as(i64_p),
                    ctypes.c_size_t(meta_b.shape[0]),
                    rho_np.ctypes.data_as(i64_p),
                    bb_np.ctypes.data_as(i64_p),
                )
                check_aes_rc(rc, "prix_step_bior2r_borrow_sim_aes")
                off += n_rho_b + width_b * n_i
                loc_off += n_rho_b
                rho_b_nps.append(rho_np)
                bb_nps.append(bb_np)

            cmp_rho_np = None
            cmp_blk_np = None
            if lay_cmp is not None:
                width_c = sum_kernels.block_width(lay_cmp, cmp_mode)
                packed_nc = sum_kernels.rho_packed_len(lay_cmp, n_i)
                n_rho_c = k_c * lay_cmp.rho_words * packed_nc
                cmp_rho_np = np.empty(
                    (k_c, lay_cmp.rho_words, packed_nc), dtype=np.int64
                )
                cmp_blk_np = np.empty((width_c, n_i), dtype=np.int64)
                meta_c = sum_kernels._sum_layout_meta_np(lay_cmp)
                rc = lib.prix_step_sum_split_sim_aes(
                    slp,
                    ctypes.c_uint64(cl_b),
                    ctypes.c_uint64(cl_b + loc_off),
                    s0p,
                    ctypes.c_uint64(c0_b + off),
                    ctypes.c_uint64(c0_b + off + n_rho_c),
                    s1p,
                    ctypes.c_uint64(c1_b + off),
                    ctypes.c_uint64(c1_b + off + n_rho_c),
                    ctypes.c_int(int(is_rank0)),
                    ctypes.c_size_t(n_i),
                    ctypes.c_size_t(k_c),
                    ctypes.c_int(0),
                    meta_c.ctypes.data_as(i64_p),
                    ctypes.c_size_t(meta_c.shape[0]),
                    cmp_rho_np.ctypes.data_as(i64_p),
                    cmp_blk_np.ctypes.data_as(i64_p),
                )
                check_aes_rc(rc, "prix_step_sum_split_sim_aes")

            def _wrap_j(arr):
                return Array.from_shares(
                    to_jax(arr, device=device, dtype=DATATYPE),
                    precision=0,
                    device=device,
                    ptype=Ptype.arithmetic,
                )

            return (
                _wrap_j(r_np),
                _wrap_j(e_np),
                _wrap_j(u_np),
                tuple(_wrap_j(x) for x in rho_b_nps),
                tuple(_wrap_j(x) for x in bb_nps),
                _wrap_j(cmp_rho_np) if cmp_rho_np is not None else None,
                _wrap_j(cmp_blk_np) if cmp_blk_np is not None else None,
            )

        r_sh, e_sh, u_sh, rb_shs, bb_shs, cr_sh, cb_sh = _sim_step_bior2r_jit(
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
        )

        def _wrap_arr(sh):
            return Array.from_shares(
                to_jax(sh, device=device, dtype=DATATYPE),
                precision=0,
                device=device,
                ptype=Ptype.arithmetic,
            )

        return (
            _wrap_arr(r_sh),
            _wrap_arr(e_sh),
            _wrap_arr(u_sh),
            tuple(_wrap_arr(x) for x in rb_shs),
            tuple(_wrap_arr(x) for x in bb_shs),
            _wrap_arr(cr_sh) if cr_sh is not None else None,
            _wrap_arr(cb_sh) if cb_sh is not None else None,
        )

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
        import ctypes

        from prix.array import Array
        from prix.array import Ptype
        import prix.dealer.kernels as _dkernels
        from prix.dealer.kernels import _ORIG_PRG_RAW
        from prix.dealer.kernels import _sim_step_y0_gate_jit
        from prix.encoder import to_jax
        from prix.runtime.csrc_loader import _get_aes_lib
        from prix.runtime.csrc_loader import check_aes_rc
        from prix.runtime.csrc_loader import step_c_enabled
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

        use_c = (
            jax.default_backend() == "cpu"
            and prng_tag() == "aes128-ni"
            and _host_aes_preferred()
            and _dkernels._prg_raw is _ORIG_PRG_RAW
            and step_c_enabled()
            and n_i > 0
            and sum_kernels._sum_layout_c_compatible(lay_cmp, dealer=True)
            and (lib := _get_aes_lib()) is not None
        )
        if use_c:
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            s_loc_np = np.ascontiguousarray(s_loc, dtype=np.uint64)
            s0_np = np.ascontiguousarray(sd0, dtype=np.uint64)
            s1_np = np.ascontiguousarray(sd1, dtype=np.uint64)
            r_np = np.empty((n_i,), dtype=np.int64)
            e_np = np.empty((n_i, s_sz), dtype=np.int64)
            u_np = np.empty((n_u, n_i), dtype=np.int64)
            rho_np = np.empty(
                (k_c, lay_cmp.rho_words, packed_n), dtype=np.int64
            )
            blk_np = np.empty((width_c, n_i), dtype=np.int64)
            if s_in_i > 0:
                rm_np = np.empty((n_i,), dtype=np.int64)
                bw_np = np.empty((n_i,), dtype=np.int64)
                rm_p = rm_np.ctypes.data_as(i64_p)
                bw_p = bw_np.ctypes.data_as(i64_p)
            else:
                rm_np = None
                bw_np = None
                rm_p = ctypes.POINTER(ctypes.c_int64)()
                bw_p = ctypes.POINTER(ctypes.c_int64)()

            meta_c = sum_kernels._sum_layout_meta_np(lay_cmp)
            rc = lib.prix_step_y0_gate_sim_aes(
                s_loc_np.ctypes.data_as(u64_p),
                ctypes.c_uint64(int(c_loc)),
                s0_np.ctypes.data_as(u64_p),
                ctypes.c_uint64(int(c0)),
                s1_np.ctypes.data_as(u64_p),
                ctypes.c_uint64(int(c1)),
                ctypes.c_int(int(is_rank0)),
                ctypes.c_size_t(n_i),
                ctypes.c_size_t(s_sz),
                ctypes.c_uint32(j_i),
                ctypes.c_size_t(k_c),
                ctypes.c_uint32(s_in_i),
                ctypes.c_int(int(wx)),
                meta_c.ctypes.data_as(i64_p),
                ctypes.c_size_t(meta_c.shape[0]),
                r_np.ctypes.data_as(i64_p),
                e_np.ctypes.data_as(i64_p),
                u_np.ctypes.data_as(i64_p),
                rho_np.ctypes.data_as(i64_p),
                blk_np.ctypes.data_as(i64_p),
                rm_p,
                bw_p,
            )
            check_aes_rc(rc, "prix_step_y0_gate_sim_aes")

            def _wrap_j(arr):
                return Array.from_shares(
                    to_jax(arr, device=device, dtype=DATATYPE),
                    precision=0,
                    device=device,
                    ptype=Ptype.arithmetic,
                )

            return (
                _wrap_j(r_np),
                _wrap_j(e_np),
                _wrap_j(u_np),
                _wrap_j(rho_np),
                _wrap_j(blk_np),
                _wrap_j(rm_np) if rm_np is not None else None,
                _wrap_j(bw_np) if bw_np is not None else None,
            )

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
