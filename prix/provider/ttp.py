#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Trusted Third Party (TTP) provider, client, and dealer server."""

import collections
import logging

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.config import cfg
from prix.encoder import DATATYPE
from prix.encoder import adapt_sharding
from prix.encoder import resolve_device
from prix.encoder import to_jax
from prix.provider.base import TupleProvider
from prix.provider.base import _check_trig_period
from prix.provider.base import _seed
from prix.provider.base import _seed_shape
from prix.provider.base import _weight_entry
from prix.provider.base import check_prg_security
from prix.provider.base import prg_handshake_profile
from prix.provider.base import resolve_wview
from prix.provider.ring import _eval_ring_op
from prix.random import PRNGGenerator
from prix.random import count_wraps
from prix.random import fresh_seed
from prix.random import generate_kbit_random_tensor
from prix.random import generate_permutation
from prix.random import generate_random_ring_element
from prix.random import seed_to_key


class TrustedThirdParty(TupleProvider):
    """Trusted Third Party provider backed by a dedicated TTPServer process."""

    NAME = "TTP"
    # Static-weight triples use masked weights (the dealer never sees W).
    MASKED_WEIGHTS = True

    def __init__(self, device=None):
        super().__init__(device=device)

    def generate_additive_triple(
        self, size0, size1, op="mul", device=None, *args, **kwargs
    ):
        """Generate an arithmetic Beaver triple via the TTP."""
        from prix.array import Array

        if device is None:
            device = self.device
        if isinstance(device, (tuple, list)):
            dev_a = device[0] if len(device) > 0 else None
            dev_b = device[1] if len(device) > 1 else dev_a
            dev_c = device[2] if len(device) > 2 else dev_a
        else:
            dev_a = dev_b = dev_c = device

        generator = TTPClient.get().get_generator(device=dev_a)

        a = generate_random_ring_element(
            size0, generator=generator, device=dev_a
        )
        b = generate_random_ring_element(
            size1, generator=generator, device=dev_b
        )
        if comm.get().get_rank() == 0:
            c = TTPClient.get().ttp_request(
                "additive", dev_c, size0, size1, op, *args, **kwargs
            )
        else:
            c_shape = _eval_ring_op(op, a, b, *args, **kwargs).shape
            generator_c = (
                TTPClient.get().get_generator(device=dev_c)
                if dev_c != dev_a
                else generator
            )
            c = generate_random_ring_element(
                c_shape, generator=generator_c, device=dev_c
            )

        a = Array.from_shares(a, precision=0, device=dev_a)
        b = Array.from_shares(b, precision=0, device=dev_b)
        c = Array.from_shares(c, precision=0, device=dev_c)
        return a, b, c

    def square(self, size, device=None):
        """Generate a Beaver square tuple `(r, r^2)` via the TTP."""
        from prix.array import Array

        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)

        r = generate_random_ring_element(
            size, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            r2 = TTPClient.get().ttp_request("square", device, size)
        else:
            r2 = generate_random_ring_element(
                size, generator=generator, device=device
            )

        r = Array.from_shares(r, precision=0, device=device)
        r2 = Array.from_shares(r2, precision=0, device=device)
        return r, r2

    def generate_binary_triple(self, size0, size1, device=None):
        """Generate a binary Beaver triple `(a, b, a & b)` via the TTP."""
        from prix.array import Array

        if device is None:
            device = self.device
        if isinstance(device, (tuple, list)):
            dev_a = device[0] if len(device) > 0 else None
            dev_b = device[1] if len(device) > 1 else dev_a
            dev_c = device[2] if len(device) > 2 else dev_a
        else:
            dev_a = dev_b = dev_c = device

        generator = TTPClient.get().get_generator(device=dev_a)

        a = generate_kbit_random_tensor(
            size0, generator=generator, device=dev_a
        )
        b = generate_kbit_random_tensor(
            size1, generator=generator, device=dev_b
        )

        if comm.get().get_rank() == 0:
            c = TTPClient.get().ttp_request("binary", dev_c, size0, size1)
        else:
            size2 = jnp.broadcast_shapes(tuple(size0), tuple(size1))
            generator_c = (
                TTPClient.get().get_generator(device=dev_c)
                if dev_c != dev_a
                else generator
            )
            c = generate_kbit_random_tensor(
                size2, generator=generator_c, device=dev_c
            )

        a = Array.from_shares(a, precision=0, device=dev_a, ptype="binary")
        b = Array.from_shares(b, precision=0, device=dev_b, ptype="binary")
        c = Array.from_shares(c, precision=0, device=dev_c, ptype="binary")
        return a, b, c

    def wrap_rng(self, size, device=None):
        """Generate a random ring element `r` and its wrap count `theta_r`."""
        from prix.array import Array

        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)

        r = generate_random_ring_element(
            size, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            theta_r = TTPClient.get().ttp_request("wraps", device, size)
        else:
            theta_r = generate_random_ring_element(
                size, generator=generator, device=device
            )

        r = Array.from_shares(r, precision=0, device=device)
        theta_r = Array.from_shares(theta_r, precision=0, device=device)
        return r, theta_r

    def B2A_rng(self, size, device=None):  # noqa: N802
        """Generate correlated arithmetic and binary bit shares via the TTP."""
        from prix.array import Array

        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)

        rB = generate_kbit_random_tensor(
            size, bitlength=1, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            rA = TTPClient.get().ttp_request("b2a", device, size)
        else:
            rA = generate_random_ring_element(
                size, generator=generator, device=device
            )

        rA = Array.from_shares(
            rA, precision=0, device=device, ptype="arithmetic"
        )
        rB = Array.from_shares(rB, precision=0, device=device, ptype="binary")
        return rA, rB

    def generate_one_hot(self, tensor_size, lut_size, device=None):
        """Generate a random mask `r` and one-hot shares via the TTP."""
        from prix.array import Array

        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)

        r = generate_random_ring_element(
            tensor_size, generator=generator, device=device
        )
        n_elem = int(np.prod(tensor_size)) if len(tensor_size) > 0 else 1
        if comm.get().get_rank() == 0:
            one_hot_r = TTPClient.get().ttp_request(
                "generate_one_hot", device, tensor_size, lut_size
            )
        else:
            one_hot_r = generate_random_ring_element(
                (n_elem, int(lut_size)), generator=generator, device=device
            )

        r = Array.from_shares(r, precision=0, device=device)
        one_hot_r = Array.from_shares(one_hot_r, precision=0, device=device)
        return r, one_hot_r

    def generate_onehot_cmp(
        self, n, kind, nbits, chunk_bits=0, mode="cmp", device=None
    ):
        """Generate one-hot comparison material via the TTP."""
        from prix import onehot_cmp
        from prix.array import Array

        if device is None:
            device = self.device
        n = int(n)
        lay = onehot_cmp.resolve_v2_layout(kind, int(nbits), int(chunk_bits))
        k_masks = 1
        if mode in ("ltz_abs_lt", "ltz_abs_lt_neg"):
            k_masks = 3
        elif str(mode).startswith("multi_"):
            k_masks = int(str(mode)[6:])
        m_shape = (n,) if mode in ("cmp", "relu") else (n, k_masks)

        if mode == "cmp":
            width = onehot_cmp.v2_material_width(lay, include_fused_relu=False)
        elif mode == "relu":
            width = onehot_cmp.v2_material_width(lay, include_fused_relu=True)
        elif mode == "ltz_abs_lt":
            width = onehot_cmp.v2_ltz_abs_lt_width(lay, with_neg=False)
        elif mode == "ltz_abs_lt_neg":
            width = onehot_cmp.v2_ltz_abs_lt_width(lay, with_neg=True)
        elif str(mode).startswith("multi_"):
            width = lay.total_words + k_masks * len(lay.monos)
        else:
            raise ValueError(f"Unknown onehot_cmp mode: {mode}")

        generator = TTPClient.get().get_generator(device=device)
        r = generate_random_ring_element(
            (n,), generator=generator, device=device
        )
        m = generate_kbit_random_tensor(
            m_shape, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            blk = TTPClient.get().ttp_request(
                "onehot_cmp",
                device,
                (n,),
                kind,
                int(nbits),
                int(chunk_bits),
                str(mode),
            )
        else:
            blk = generate_random_ring_element(
                (n, width),
                generator=generator,
                device=device,
            )
        return (
            Array.from_shares(r, precision=0, device=device),
            Array.from_shares(m, precision=0, device=device, ptype="binary"),
            Array.from_shares(blk, precision=0, device=device),
        )

    def generate_permutation(self, tensor_size, device=None):
        """Generate a random permutation shared by all MPC parties."""
        # Shared by all MPC parties (via the jointly-seeded "global" generator)
        # but unknown to the TTP / Fission evaluators; fresh on every call.
        import prix

        if device is None:
            device = self.device
        gen = prix.generators.get("global")
        if gen is None:
            raise RuntimeError(
                "prix.init() must be called before generating permutations"
            )
        return generate_permutation(tensor_size, generator=gen, device=device)

    def egk_trunc_pr_rng(self, size, l_bits, m, device=None):
        """Generate EGK probabilistic truncation masks via the TTP."""
        from prix.array import Array

        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)

        _ = generate_random_ring_element(
            size, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            r = TTPClient.get().ttp_request(
                "egk_trunc_pr_rng", device, size, l_bits - m
            )
        else:
            r = generate_random_ring_element(
                size, generator=generator, device=device
            )

        _ = generate_random_ring_element(
            size, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            r_p = TTPClient.get().ttp_request(
                "egk_trunc_pr_rng", device, size, m
            )
        else:
            r_p = generate_random_ring_element(
                size, generator=generator, device=device
            )

        _ = generate_random_ring_element(
            size, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            b = TTPClient.get().ttp_request("egk_trunc_pr_rng", device, size, 1)
        else:
            b = generate_random_ring_element(
                size, generator=generator, device=device
            )

        r = Array.from_shares(r, precision=0, device=device)
        r_p = Array.from_shares(r_p, precision=0, device=device)
        b = Array.from_shares(b, precision=0, device=device)
        return r, r_p, b

    def generate_trig_triple(self, size, period, terms, device=None):
        """Generate trigonometric triple `(t, sin(k*t), cos(k*t))` via TTP."""
        from prix.array import Array

        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)
        prec = int(cfg.encoder.precision_bits)
        shape = tuple(size)
        uv_shape = (int(terms),) + shape

        _ = generate_random_ring_element(
            shape, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            t = TTPClient.get().ttp_request(
                "trig_triple_t", device, shape, float(period), int(terms), prec
            )
            u = TTPClient.get().ttp_request(
                "trig_triple_u", device, shape, float(period), int(terms), prec
            )
            v = TTPClient.get().ttp_request(
                "trig_triple_v", device, shape, float(period), int(terms), prec
            )
        else:
            t = generate_random_ring_element(
                shape, generator=generator, device=device
            )
            u = generate_random_ring_element(
                uv_shape, generator=generator, device=device
            )
            v = generate_random_ring_element(
                uv_shape, generator=generator, device=device
            )

        return (
            Array.from_shares(t, precision=prec, device=device),
            Array.from_shares(u, precision=prec, device=device),
            Array.from_shares(v, precision=prec, device=device),
        )

    def _weight_delta(self, wid, device):
        """Return `Delta = W - b` for static weight `wid`."""
        ent = _weight_entry(wid)
        if ent["delta"] is None:
            base = ent["base"]
            w_dev = (
                device
                if (
                    device is not None and not isinstance(device, (tuple, list))
                )
                else getattr(base, "device", None)
            )
            generator = TTPClient.get().get_generator(device=w_dev)
            b = generate_random_ring_element(
                tuple(base.share.shape), generator=generator, device=w_dev
            )
            if comm.get().get_rank() == 0:
                # The reply is a scalar acknowledgement: never place it on the
                # weight's (sharded) device.
                TTPClient.get().ttp_request(
                    "weight_mask", None, wid, tuple(base.share.shape)
                )
            ent["delta"] = comm.get().all_reduce(base.share - b, op="sum")
            ent["share"] = base.share
        return ent["delta"]

    def generate_linear_triple(
        self,
        size0,
        size1,
        op="matmul",
        device=None,
        _w_plain=None,
        _wview=None,
        *args,
        **kwargs,
    ):
        """Generate a masked static-weight linear triple via the TTP."""
        # Masked static weights: the dealer never sees W (see the comment above
        # register_weight).
        from prix.array import Array

        if _wview is None:
            raise RuntimeError(
                "TTP static-weight triples need a weight view (_wview); "
                "use a Beaver triple"
            )
        if device is None:
            device = self.device
        dev_b = kwargs.pop("_dev_b", None)
        kwargs.pop(
            "_w_src", None
        )  # the TTP never sees W; who holds it does not matter here
        if isinstance(device, (tuple, list)):
            dev_a = device[0] if len(device) > 0 else None
            dev_c = device[1] if len(device) > 1 else dev_a
        else:
            dev_a = dev_c = device
        wid, chain = _wview
        delta_view = resolve_wview(
            wid, chain, lambda w: self._weight_delta(w, dev_b)
        )
        generator_a = TTPClient.get().get_generator(device=dev_a)
        s0 = tuple(size0)
        a = generate_random_ring_element(
            s0, generator=generator_a, device=dev_a
        )
        if comm.get().get_rank() == 0:
            c = TTPClient.get().ttp_request(
                "masked_linear", dev_c, s0, op, wid, chain, *args, **kwargs
            )
        else:
            generator_c = (
                TTPClient.get().get_generator(device=dev_c)
                if dev_c != dev_a
                else generator_a
            )
            c_shape = _eval_ring_op(
                op,
                a,
                jnp.zeros(delta_view.shape, dtype=DATATYPE),
                *args,
                **kwargs,
            ).shape
            c = generate_random_ring_element(
                c_shape, generator=generator_c, device=dev_c
            )
        c = c + _eval_ring_op(op, a, delta_view, *args, **kwargs)
        return (
            Array.from_shares(a, precision=0, device=dev_a),
            Array.from_shares(c, precision=0, device=dev_c),
        )

    def generate_dcf_key(self, size, nbits=63, mode="ltz", device=None):
        """Generate correlated FSS/DCF comparison keys and masks via the TTP."""
        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        nbits_i = int(nbits)
        mode_s = str(mode)

        r_in_sh = generate_random_ring_element(
            shape, generator=generator, device=device
        )
        s_raw = generate_random_ring_element(
            _seed_shape(n), generator=generator, device=device
        )
        s_init = _seed(s_raw)
        msb_raw = generate_kbit_random_tensor(
            (n,), bitlength=1, generator=generator, device=device
        )
        msb_r_sh = jax.lax.bitcast_convert_type(msb_raw, jnp.uint64)
        b2a_shape = (
            ((int(mode_s.split("_")[1]),) + shape)
            if mode_s.startswith("multi_")
            else (
                ((2,) + shape)
                if mode_s in ("ltz_abs_lt", "ltz_abs_lt_b2a")
                else shape
            )
        )
        rB_sh = generate_kbit_random_tensor(
            b2a_shape, bitlength=1, generator=generator, device=device
        )

        if comm.get().get_rank() == 0:
            cw_i64 = TTPClient.get().ttp_request(
                "dcf_cw", device, shape, nbits_i, mode_s
            )
            cw_all = jax.lax.bitcast_convert_type(cw_i64, jnp.uint64)
            msb_0_i64 = TTPClient.get().ttp_request("dcf_msb", device)
            msb_r_sh = jax.lax.bitcast_convert_type(msb_0_i64, jnp.uint64)
            rA_sh = TTPClient.get().ttp_request("dcf_ra", device)
            if mode_s in ("relu", "ltz_abs_lt"):
                w_sh = TTPClient.get().ttp_request("dcf_w", device)
        else:
            ttp_rank = comm.get().get_ttp_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                cw_i64 = comm.get().recv(src=ttp_rank)
            finally:
                comm.get().set_verbosity(old_v)
            cw_all = jax.lax.bitcast_convert_type(
                to_jax(cw_i64, device=device, dtype=DATATYPE), jnp.uint64
            )
            rA_sh = generate_random_ring_element(
                b2a_shape, generator=generator, device=device
            )
            if mode_s in ("relu", "ltz_abs_lt"):
                w_sh = generate_random_ring_element(
                    shape, generator=generator, device=device
                )

        if mode_s in ("ltz", "ltz_abs_lt_b2a") or mode_s.startswith("multi_"):
            return r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh
        return r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh, w_sh

    def generate_wave_key(
        self, size, J=5, j_depth=14, mode="bior", device=None
    ):
        """Generate correlated Wave FSS keys via the TTP."""
        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        J_i = int(J)
        j_i = int(j_depth)
        mode_s = str(mode)

        r_sh = generate_random_ring_element(
            (n,), generator=generator, device=device
        )
        s_dpf_raw = generate_random_ring_element(
            _seed_shape(n), generator=generator, device=device
        )
        s_dpf = _seed(s_dpf_raw)

        if mode_s in ("haar", "bior_prob"):
            bvr_rows = 3 if mode_s == "haar" else 8
            if comm.get().get_rank() == 0:
                cw_dpf_i64 = TTPClient.get().ttp_request(
                    "wave_cw", device, shape, J_i, j_i, mode_s
                )
                cw_dpf = jax.lax.bitcast_convert_type(cw_dpf_i64, jnp.uint64)
                bvr_sh = TTPClient.get().ttp_request("wave_bvr", device)
            else:
                ttp_rank = comm.get().get_ttp_rank()
                old_v = comm.get().is_verbose()
                comm.get().set_verbosity(False)
                try:
                    cw_dpf_i64 = comm.get().recv(src=ttp_rank)
                finally:
                    comm.get().set_verbosity(old_v)
                cw_dpf = jax.lax.bitcast_convert_type(
                    to_jax(cw_dpf_i64, device=device, dtype=DATATYPE),
                    jnp.uint64,
                )
                bvr_sh = generate_random_ring_element(
                    (bvr_rows, n), generator=generator, device=device
                )
            return r_sh, s_dpf, cw_dpf, bvr_sh
        else:
            s_dcf_raw = generate_random_ring_element(
                _seed_shape(n), generator=generator, device=device
            )
            s_dcf = _seed(s_dcf_raw)
            if comm.get().get_rank() == 0:
                cw_dpf_i64 = TTPClient.get().ttp_request(
                    "wave_cw", device, shape, J_i, j_i, mode_s
                )
                cw_dpf = jax.lax.bitcast_convert_type(cw_dpf_i64, jnp.uint64)
                r_lo_sh = TTPClient.get().ttp_request("wave_r_lo", device)
                cw_dcf_i64 = TTPClient.get().ttp_request("wave_dcf_cw", device)
                cw_dcf = jax.lax.bitcast_convert_type(cw_dcf_i64, jnp.uint64)
                v_cw_dcf = TTPClient.get().ttp_request("wave_dcf_v", device)
                g_cw_dcf = TTPClient.get().ttp_request("wave_dcf_g", device)
                bvr_sh = TTPClient.get().ttp_request("wave_bvr", device)
            else:
                ttp_rank = comm.get().get_ttp_rank()
                old_v = comm.get().is_verbose()
                comm.get().set_verbosity(False)
                try:
                    cw_dpf_i64 = comm.get().recv(src=ttp_rank)
                    cw_dcf_i64 = comm.get().recv(src=ttp_rank)
                    v_cw_dcf_np = comm.get().recv(src=ttp_rank)
                    g_cw_dcf_np = comm.get().recv(src=ttp_rank)
                finally:
                    comm.get().set_verbosity(old_v)
                cw_dpf = jax.lax.bitcast_convert_type(
                    to_jax(cw_dpf_i64, device=device, dtype=DATATYPE),
                    jnp.uint64,
                )
                cw_dcf = jax.lax.bitcast_convert_type(
                    to_jax(cw_dcf_i64, device=device, dtype=DATATYPE),
                    jnp.uint64,
                )
                v_cw_dcf = to_jax(v_cw_dcf_np, device=device, dtype=DATATYPE)
                g_cw_dcf = to_jax(g_cw_dcf_np, device=device, dtype=DATATYPE)
                r_lo_sh = generate_random_ring_element(
                    (n,), generator=generator, device=device
                )
                bvr_sh = generate_random_ring_element(
                    (8, n), generator=generator, device=device
                )
            return (
                r_sh,
                r_lo_sh,
                s_dpf,
                cw_dpf,
                s_dcf,
                cw_dcf,
                v_cw_dcf,
                g_cw_dcf,
                bvr_sh,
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
        """Generate correlated comparison and Wave keys via TTP."""
        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        nbits_i = int(nbits)
        dcf_s = str(dcf_mode)
        J_i = int(J)
        j_depths_t = tuple(int(x) for x in j_depths)
        wmode = str(wave_mode)
        is_multi = dcf_s.startswith("multi_")
        m_multi = int(dcf_s.split("_")[1]) if is_multi else 0

        r_in_sh = generate_random_ring_element(
            shape, generator=generator, device=device
        )
        s_cmp_raw = generate_random_ring_element(
            _seed_shape(n), generator=generator, device=device
        )
        s_init_cmp = _seed(s_cmp_raw)
        msb_raw = generate_kbit_random_tensor(
            (n,), bitlength=1, generator=generator, device=device
        )
        msb_r_sh = jax.lax.bitcast_convert_type(msb_raw, jnp.uint64)
        b2a_shape = (
            ((m_multi,) + shape)
            if is_multi
            else (
                ((2,) + shape)
                if dcf_s in ("ltz_abs_lt", "ltz_abs_lt_b2a")
                else shape
            )
        )
        rB_sh = generate_kbit_random_tensor(
            b2a_shape, bitlength=1, generator=generator, device=device
        )

        if comm.get().get_rank() == 0:
            cw_cmp_i64 = TTPClient.get().ttp_request(
                "gated_wave_cw",
                device,
                shape,
                nbits_i,
                dcf_s,
                J_i,
                j_depths_t,
                wmode,
            )
            cw_all_cmp = jax.lax.bitcast_convert_type(cw_cmp_i64, jnp.uint64)
            msb_0_i64 = TTPClient.get().ttp_request("gated_wave_next", device)
            msb_r_sh = jax.lax.bitcast_convert_type(msb_0_i64, jnp.uint64)
            rA_sh = TTPClient.get().ttp_request("gated_wave_next", device)
            if dcf_s in ("relu", "ltz_abs_lt"):
                w_sh = TTPClient.get().ttp_request("gated_wave_next", device)
        else:
            ttp_rank = comm.get().get_ttp_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                cw_cmp_i64 = comm.get().recv(src=ttp_rank)
            finally:
                comm.get().set_verbosity(old_v)
            cw_all_cmp = jax.lax.bitcast_convert_type(
                to_jax(cw_cmp_i64, device=device, dtype=DATATYPE), jnp.uint64
            )
            rA_sh = generate_random_ring_element(
                b2a_shape, generator=generator, device=device
            )
            if dcf_s in ("relu", "ltz_abs_lt"):
                w_sh = generate_random_ring_element(
                    shape, generator=generator, device=device
                )

        if dcf_s in ("relu", "ltz_abs_lt"):
            dcf_outs = [
                r_in_sh,
                s_init_cmp,
                cw_all_cmp,
                msb_r_sh,
                rA_sh,
                rB_sh,
                w_sh,
            ]
        else:
            dcf_outs = [r_in_sh, s_init_cmp, cw_all_cmp, msb_r_sh, rA_sh, rB_sh]

        outs = list(dcf_outs)
        for jk in j_depths_t:
            s_dpf_raw = generate_random_ring_element(
                _seed_shape(n), generator=generator, device=device
            )
            s_dpf = _seed(s_dpf_raw)
            if wmode == "haar" or jk == 0:
                if comm.get().get_rank() == 0:
                    cw_dpf_i64 = TTPClient.get().ttp_request(
                        "gated_wave_next", device
                    )
                    cw_dpf = jax.lax.bitcast_convert_type(
                        cw_dpf_i64, jnp.uint64
                    )
                    bvr_sh = TTPClient.get().ttp_request(
                        "gated_wave_next", device
                    )
                else:
                    ttp_rank = comm.get().get_ttp_rank()
                    old_v = comm.get().is_verbose()
                    comm.get().set_verbosity(False)
                    try:
                        cw_dpf_i64 = comm.get().recv(src=ttp_rank)
                    finally:
                        comm.get().set_verbosity(old_v)
                    cw_dpf = jax.lax.bitcast_convert_type(
                        to_jax(cw_dpf_i64, device=device, dtype=DATATYPE),
                        jnp.uint64,
                    )
                    bvr_sh = generate_random_ring_element(
                        (3, n), generator=generator, device=device
                    )
                outs.extend([s_dpf, cw_dpf, bvr_sh])
            else:
                s_dcf_raw = generate_random_ring_element(
                    _seed_shape(n), generator=generator, device=device
                )
                s_dcf = _seed(s_dcf_raw)
                if comm.get().get_rank() == 0:
                    r_lo_sh = TTPClient.get().ttp_request(
                        "gated_wave_next", device
                    )
                    cw_dpf_i64 = TTPClient.get().ttp_request(
                        "gated_wave_next", device
                    )
                    cw_dpf = jax.lax.bitcast_convert_type(
                        cw_dpf_i64, jnp.uint64
                    )
                    cw_dcf_i64 = TTPClient.get().ttp_request(
                        "gated_wave_next", device
                    )
                    cw_dcf = jax.lax.bitcast_convert_type(
                        cw_dcf_i64, jnp.uint64
                    )
                    v_cw_dcf = TTPClient.get().ttp_request(
                        "gated_wave_next", device
                    )
                    g_cw_dcf = TTPClient.get().ttp_request(
                        "gated_wave_next", device
                    )
                    bvr_sh = TTPClient.get().ttp_request(
                        "gated_wave_next", device
                    )
                else:
                    ttp_rank = comm.get().get_ttp_rank()
                    old_v = comm.get().is_verbose()
                    comm.get().set_verbosity(False)
                    try:
                        cw_dpf_i64 = comm.get().recv(src=ttp_rank)
                        cw_dcf_i64 = comm.get().recv(src=ttp_rank)
                        v_cw_dcf_np = comm.get().recv(src=ttp_rank)
                        g_cw_dcf_np = comm.get().recv(src=ttp_rank)
                    finally:
                        comm.get().set_verbosity(old_v)
                    cw_dpf = jax.lax.bitcast_convert_type(
                        to_jax(cw_dpf_i64, device=device, dtype=DATATYPE),
                        jnp.uint64,
                    )
                    cw_dcf = jax.lax.bitcast_convert_type(
                        to_jax(cw_dcf_i64, device=device, dtype=DATATYPE),
                        jnp.uint64,
                    )
                    v_cw_dcf = to_jax(
                        v_cw_dcf_np, device=device, dtype=DATATYPE
                    )
                    g_cw_dcf = to_jax(
                        g_cw_dcf_np, device=device, dtype=DATATYPE
                    )
                    r_lo_sh = generate_random_ring_element(
                        (n,), generator=generator, device=device
                    )
                    bvr_sh = generate_random_ring_element(
                        (8, n), generator=generator, device=device
                    )
                outs.extend(
                    [
                        r_lo_sh,
                        s_dpf,
                        cw_dpf,
                        s_dcf,
                        cw_dcf,
                        v_cw_dcf,
                        g_cw_dcf,
                        bvr_sh,
                    ]
                )
        return tuple(outs)

    def generate_spline_key(self, size, *spec, device=None):
        """Generate a FuseFSS spline-gate key (`prix.fss.spline`) via the TTP.

        The dealer derives the input mask and both parties' root seeds from
        the generators it shares with each party; party 0 receives its share
        of `rho = (1, -r, r^2, ...)`, and both parties receive the correction
        words of the gate's one vector DCF.
        """
        from prix.fss import spline as fss_spline

        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)
        _, _, coeffs, _, _ = fss_spline.spec_from_args(*spec)
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        p = int(coeffs.shape[1])

        r_sh = generate_random_ring_element(
            (n,), generator=generator, device=device
        )
        s_raw = generate_random_ring_element(
            _seed_shape(n), generator=generator, device=device
        )
        s_init = _seed(s_raw)
        if comm.get().get_rank() == 0:
            client = TTPClient.get()
            cw_i64 = client.ttp_request("spline_cw", device, shape, *spec)
            v_cw = client.ttp_request("spline_v", device)
            g_cw = client.ttp_request("spline_g", device)
            rho_sh = client.ttp_request("spline_rho", device)
        else:
            ttp_rank = comm.get().get_ttp_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                cw_i64 = comm.get().recv(src=ttp_rank)
                v_np = comm.get().recv(src=ttp_rank)
                g_np = comm.get().recv(src=ttp_rank)
            finally:
                comm.get().set_verbosity(old_v)
            cw_i64 = to_jax(cw_i64, device=device, dtype=DATATYPE)
            v_cw = to_jax(v_np, device=device, dtype=DATATYPE)
            g_cw = to_jax(g_np, device=device, dtype=DATATYPE)
            rho_sh = generate_random_ring_element(
                (n, p), generator=generator, device=device
            )
        cw_all = jax.lax.bitcast_convert_type(cw_i64, jnp.uint64)
        return r_sh.reshape(shape), rho_sh, s_init, cw_all, v_cw, g_cw

    def generate_sigma_tr_key(self, size, j_depth, device=None, with_msb=False):
        """Generate SIGMA faithful Truncate-Reduce key via the TTP."""
        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        j_i = int(j_depth)

        r_sh = generate_random_ring_element(
            (n,), generator=generator, device=device
        )
        s_dcf_raw = generate_random_ring_element(
            _seed_shape(n), generator=generator, device=device
        )
        s_dcf = _seed(s_dcf_raw)
        if comm.get().get_rank() == 0:
            cw_dcf_i64 = TTPClient.get().ttp_request(
                "sigma_tr_cw", device, shape, j_i, bool(with_msb)
            )
            cw_dcf = jax.lax.bitcast_convert_type(cw_dcf_i64, jnp.uint64)
            v_cw_dcf = TTPClient.get().ttp_request("sigma_tr_dcf_v", device)
            g_cw_dcf = TTPClient.get().ttp_request("sigma_tr_dcf_g", device)
            r_hi_sh = TTPClient.get().ttp_request("sigma_tr_r_hi", device)
            if with_msb:
                msb_sh = TTPClient.get().ttp_request("sigma_tr_msb", device)
        else:
            ttp_rank = comm.get().get_ttp_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                cw_dcf_i64 = comm.get().recv(src=ttp_rank)
                v_cw_dcf_np = comm.get().recv(src=ttp_rank)
                g_cw_dcf_np = comm.get().recv(src=ttp_rank)
            finally:
                comm.get().set_verbosity(old_v)
            cw_dcf = jax.lax.bitcast_convert_type(
                to_jax(cw_dcf_i64, device=device, dtype=DATATYPE), jnp.uint64
            )
            v_cw_dcf = to_jax(v_cw_dcf_np, device=device, dtype=DATATYPE)
            g_cw_dcf = to_jax(g_cw_dcf_np, device=device, dtype=DATATYPE)
            r_hi_sh = generate_random_ring_element(
                (n,), generator=generator, device=device
            )
            if with_msb:
                msb_sh = generate_random_ring_element(
                    (n,), generator=generator, device=device
                )
        if with_msb:
            return r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, msb_sh
        return r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf

    @staticmethod
    def _init(device=None):
        TTPClient._init(device)

    @staticmethod
    def uninit():
        """Shut down the TTP client and terminate the TTP server."""
        TTPClient.uninit()


class TTPClient:
    """Client on each MPC party that communicates with TTPServer."""

    __instance = None

    class _TTPClient:
        def __init__(self, device=None):
            self.ttp_group = comm.get().ttp_group
            self.comm_group = comm.get().ttp_comm_group
            self.device = device
            self._setup_generators(device)

        def _setup_generators(self, device=None):
            ttp_rank = comm.get().get_ttp_rank()
            seed = np.asarray(comm.get().recv(src=ttp_rank))
            self.generator = PRNGGenerator(
                seed=seed_to_key(seed), device=device
            )
            # Cross-check the resolved PRGs (and configuration) with the dealer:
            # it must expand exactly the streams this party expands.
            comm.get().send_obj(prg_handshake_profile(), ttp_rank)
            ack = comm.get().recv_obj(ttp_rank)
            if ack != "ok":
                raise RuntimeError(f"TTP dealer rejected this session: {ack}")

        def get_generator(self, device=None):
            return self.generator

        def get_permutation_generator(self, device=None):
            import prix

            gen = prix.generators.get("global")
            if gen is None:
                raise RuntimeError(
                    "prix.init() must be called before generating permutations"
                )
            return gen

        def ttp_request(self, func_name, device, *args, **kwargs):
            assert comm.get().get_rank() == 0, (
                "Only party 0 communicates with the TTPServer"
            )
            if func_name not in TTPServer._ALLOWED_RPC_METHODS:
                raise ValueError(f"Disallowed TTP RPC method: {func_name!r}")
            message = {
                "function": func_name,
                "device": str(device) if device is not None else None,
                "args": args,
                "kwargs": kwargs,
            }
            ttp_rank = comm.get().get_ttp_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                comm.get().send_obj(message, ttp_rank, self.ttp_group)
                result = comm.get().recv(src=ttp_rank)
            finally:
                comm.get().set_verbosity(old_v)
            req_dev = (
                device[0]
                if isinstance(device, (tuple, list)) and len(device) > 0
                else device
            )
            dev = resolve_device(req_dev)
            if dev is not None:
                # Replies (keys, correction words, acks) need not have the
                # request's rank: adapt a NamedSharding to each array's shape.
                result = jax.tree_util.tree_map(
                    lambda a: (
                        jax.device_put(a, adapt_sharding(dev, np.shape(a)))
                        if hasattr(a, "shape")
                        else a
                    ),
                    result,
                )
            return result

    @staticmethod
    def _init(device=None):
        if TTPClient.__instance is None:
            TTPClient.__instance = TTPClient._TTPClient(device)

    @staticmethod
    def uninit():
        """Terminate the singleton TTP client and notify the TTP server."""
        if TTPClient.__instance is not None and comm.is_initialized():
            if comm.get().get_rank() == 0:
                try:
                    comm.get().send_obj("terminate", comm.get().get_ttp_rank())
                except Exception:
                    pass
        TTPClient.__instance = None

    @staticmethod
    def get():
        """Return the active singleton `_TTPClient` instance."""
        if TTPClient.__instance is None:
            raise RuntimeError("TTPClient is not initialized")
        return TTPClient.__instance


class TTPServer:
    """Trusted Third Party server process."""

    _ALLOWED_RPC_METHODS = frozenset(
        {
            "additive",
            "weight_mask",
            "masked_linear",
            "dcf_cw",
            "dcf_msb",
            "dcf_ra",
            "dcf_w",
            "wave_cw",
            "wave_r_lo",
            "wave_dcf_cw",
            "wave_dcf_v",
            "wave_dcf_g",
            "wave_bvr",
            "gated_wave_cw",
            "gated_wave_next",
            "spline_cw",
            "spline_v",
            "spline_g",
            "spline_rho",
            "sigma_tr_cw",
            "sigma_tr_dcf_v",
            "sigma_tr_dcf_g",
            "sigma_tr_r_hi",
            "sigma_tr_msb",
            "square",
            "binary",
            "wraps",
            "b2a",
            "generate_one_hot",
            "onehot_cmp",
            "egk_trunc_pr_rng",
            "trig_triple_t",
            "trig_triple_u",
            "trig_triple_v",
        }
    )

    def __init__(self):
        self.ttp_group = comm.get().ttp_group
        self.comm_group = comm.get().ttp_comm_group
        self.device = "cpu"
        self._pending_trig_u = None
        self._pending_trig_v = None
        self._pending_gated_p0 = collections.deque()
        # weight id -> b (the dealer never receives the weights)
        self._weight_masks = {}
        self._setup_generators()
        logging.info("TTPServer Initialized")

        try:
            while True:
                message = comm.get().recv_obj(0, self.ttp_group)
                if message == "terminate":
                    logging.info("TTPServer shutting down.")
                    return

                function = message["function"]
                if function not in self._ALLOWED_RPC_METHODS:
                    raise ValueError(f"Disallowed TTP RPC method: {function!r}")
                args = message["args"]
                kwargs = message["kwargs"]

                result = getattr(self, function)(*args, **kwargs)
                comm.get().send(result, 0)
        except Exception as err:
            logging.error(f"Encountered error. TTPServer shutting down: {err}")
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
                _rnd.sync_prng_mode()
                from prix.dealer import config_hash

                if ref.get("config_hash") != config_hash():
                    logging.warning(
                        "TTPServer: the parties' configuration hash differs "
                        "from the dealer's"
                    )
            except (
                Exception
            ) as e:  # report to the parties instead of leaving them blocked
                err = str(e)
        for i in range(ws):
            comm.get().send_obj("ok" if err is None else err, i)
        if err is not None:
            raise RuntimeError(f"TTPServer: {err}")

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

    def additive(self, size0, size1, op, *args, **kwargs):
        """Generate party 0's share of an arithmetic Beaver triple."""
        a = self._get_additive_prss(size0)
        b = self._get_additive_prss(size1)
        c = _eval_ring_op(op, a, b, *args, **kwargs)
        c0 = c - self._get_additive_prss(c.shape, remove_rank=True)
        return c0

    def square(self, size):
        """Generate party 0's share of a Beaver square tuple."""
        r = self._get_additive_prss(size)
        r2 = r * r
        return r2 - self._get_additive_prss(size, remove_rank=True)

    def binary(self, size0, size1):
        """Generate party 0's share of a binary Beaver triple."""
        a = self._get_binary_prss(size0)
        b = self._get_binary_prss(size1)
        c = a & b
        return c ^ self._get_binary_prss(c.shape, remove_rank=True)

    def wraps(self, size):
        """Generate party 0's share of the wrap count `theta_r`."""
        r = [
            generate_random_ring_element(size, generator=g)
            for g in self.generators
        ]
        theta_r = count_wraps(r)
        return theta_r - self._get_additive_prss(size, remove_rank=True)

    def b2a(self, size):
        """Generate party 0's arithmetic share for B2A conversion."""
        rB = self._get_binary_prss(size, bitlength=1)
        return rB - self._get_additive_prss(size, remove_rank=True)

    def generate_one_hot(self, tensor_size, lut_size):
        """Generate party 0's share of one-hot encoded `r mod lut_size`."""
        r = self._get_additive_prss(tensor_size)
        r_clear = r % int(lut_size)
        classes = jnp.arange(int(lut_size), dtype=DATATYPE)
        one_hot = (r_clear.reshape(-1, 1) == classes[None, :]).astype(DATATYPE)
        return one_hot - self._get_additive_prss(
            one_hot.shape, remove_rank=True
        )

    def onehot_cmp(self, size, kind, nbits, chunk_bits=0, mode="cmp"):
        """Generate party 0's share of the one-hot comparison material."""
        from prix import onehot_cmp

        n = int(size[0])
        lay = onehot_cmp.resolve_v2_layout(kind, int(nbits), int(chunk_bits))
        k_masks = 1
        if mode in ("ltz_abs_lt", "ltz_abs_lt_neg"):
            k_masks = 3
        elif str(mode).startswith("multi_"):
            k_masks = int(str(mode)[6:])
        m_shape = (n,) if mode in ("cmp", "relu") else (n, k_masks)

        r = self._get_additive_prss((n,))
        m = self._get_binary_prss(m_shape)

        if mode == "cmp":
            val = onehot_cmp.cdf_dealer_material(
                r, m, lay, include_fused_relu=False
            )
        elif mode == "relu":
            val = onehot_cmp.cdf_dealer_material(
                r, m, lay, include_fused_relu=True
            )
        elif mode == "ltz_abs_lt":
            val = onehot_cmp.cdf_ltz_abs_lt_dealer_material(
                r, m, lay, with_neg=False
            )
        elif mode == "ltz_abs_lt_neg":
            val = onehot_cmp.cdf_ltz_abs_lt_dealer_material(
                r, m, lay, with_neg=True
            )
        elif str(mode).startswith("multi_"):
            val = onehot_cmp.cdf_multi_dealer_material(r, m, lay)
        else:
            raise ValueError(f"Unknown onehot_cmp mode: {mode}")

        tw = lay.total_words
        cdf, rest = val[:, :tw], val[:, tw:]
        for gen in self.generators[1:]:
            blk = generate_random_ring_element(val.shape, generator=gen)
            cdf = cdf ^ blk[:, :tw]
            rest = rest - blk[:, tw:]
        return jnp.concatenate([cdf, rest], axis=1)

    def egk_trunc_pr_rng(self, size, exp):
        """Generate party 0's share of an `exp`-bit EGK truncation mask."""
        raw = self._get_additive_prss(size)
        if exp <= 0:
            r = jnp.zeros_like(raw)
        elif exp >= 64:
            r = raw
        else:
            r = (raw.view(jnp.uint64) & jnp.uint64((1 << int(exp)) - 1)).astype(
                DATATYPE
            )
        return r - self._get_additive_prss(size, remove_rank=True)

    def trig_triple_t(self, size, period, terms, prec):
        """Generate party 0's share of `t` and cache `u` and `v` shares."""
        scale = 1 << int(prec)
        period_scaled = int(round(float(period) * scale))
        _check_trig_period(period_scaled)
        # Uniform over the whole ring: the opened x - t is uniform (see
        # _tfp_trig_triple_jit).
        t = self._get_additive_prss(size)
        t_mod = jnp.mod(t, jnp.int64(period_scaled)).astype(
            jnp.float32
        ) / jnp.float32(scale)
        ks = jnp.arange(1, int(terms) + 1, dtype=jnp.float32) * jnp.float32(
            2.0 * np.pi / float(period)
        )
        angles = jnp.tensordot(ks, t_mod, axes=0)
        self._pending_trig_u = jnp.round(
            jnp.sin(angles) * jnp.float32(scale)
        ).astype(DATATYPE)
        self._pending_trig_v = jnp.round(
            jnp.cos(angles) * jnp.float32(scale)
        ).astype(DATATYPE)
        return t - self._get_additive_prss(size, remove_rank=True)

    def trig_triple_u(self, size, period, terms, prec):
        """Return party 0's share of cached trigonometric `u`."""
        u = self._pending_trig_u
        self._pending_trig_u = None
        uv_shape = (int(terms),) + tuple(size)
        return u - self._get_additive_prss(uv_shape, remove_rank=True)

    def trig_triple_v(self, size, period, terms, prec):
        """Return party 0's share of cached trigonometric `v`."""
        v = self._pending_trig_v
        self._pending_trig_v = None
        uv_shape = (int(terms),) + tuple(size)
        return v - self._get_additive_prss(uv_shape, remove_rank=True)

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

    def dcf_cw(self, shape, nbits, mode):
        """Generate DPF correction words and cache auxiliary DCF shares."""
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
        self._pending_dcf_msb = msb_r ^ msb_1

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
        self._pending_dcf_rA = rB - self._get_additive_prss(
            b2a_shape, remove_rank=True
        )
        if mode_s in ("relu", "ltz_abs_lt"):
            r0 = rB[0] if mode_s == "ltz_abs_lt" else rB
            w = r0 * r_in
            self._pending_dcf_w = w - self._get_additive_prss(
                shape, remove_rank=True
            )
        return cw_i64

    def dcf_msb(self):
        """Return and clear party 0's pending DCF `msb(r)` share."""
        res = self._pending_dcf_msb
        self._pending_dcf_msb = None
        return res

    def dcf_ra(self):
        """Return and clear party 0's pending DCF B2A arithmetic share."""
        res = self._pending_dcf_rA
        self._pending_dcf_rA = None
        return res

    def dcf_w(self):
        """Return and clear party 0's pending DCF `rA * r_in` share."""
        res = self._pending_dcf_w
        self._pending_dcf_w = None
        return res

    def wave_cw(self, shape, J, j_depth, mode):
        """Generate Wave DPF/DCF keys and cache Beaver tuple shares."""
        from prix.fss import dcf_gen_arith_jit
        from prix.fss import dpf_gen_jit

        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        J_i = int(J)
        j_i = int(j_depth)
        mode_s = str(mode)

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
        comm.get().send(cw_dpf_i64, 1)

        if mode_s == "haar":
            U = generate_random_ring_element((n,))
            IP = generate_random_ring_element((n,))
            C = U * IP
            bvr_plain = jnp.stack([U, IP, C], axis=0)
            self._pending_wave_bvr = bvr_plain - self._get_additive_prss(
                (3, n), remove_rank=True
            )
        elif mode_s == "bior_prob":
            U = generate_random_ring_element((n,))
            A = generate_random_ring_element((n,))
            B = generate_random_ring_element((n,))
            X = generate_random_ring_element((n,))
            AXmB = A * X - B
            UX = U * X
            UA = U * A
            UAXmB = U * AXmB
            bvr_plain = jnp.stack([U, A, B, X, AXmB, UX, UA, UAXmB], axis=0)
            self._pending_wave_bvr = bvr_plain - self._get_additive_prss(
                (8, n), remove_rank=True
            )
        else:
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
            comm.get().send(cw_dcf_i64, 1)
            comm.get().send(v_cw_dcf, 1)
            comm.get().send(g_cw_dcf, 1)
            self._pending_wave_dcf_cw = cw_dcf_i64
            self._pending_wave_dcf_v = v_cw_dcf
            self._pending_wave_dcf_g = g_cw_dcf
            r_lo_i64 = jax.lax.bitcast_convert_type(r_lo, DATATYPE)
            self._pending_wave_r_lo = r_lo_i64 - self._get_additive_prss(
                (n,), remove_rank=True
            )

            U = generate_random_ring_element((n,))
            A = generate_random_ring_element((n,))
            B = generate_random_ring_element((n,))
            X = generate_random_ring_element((n,))
            AXmB = A * X - B
            UX = U * X
            UA = U * A
            UAXmB = U * AXmB
            bvr_plain = jnp.stack([U, A, B, X, AXmB, UX, UA, UAXmB], axis=0)
            self._pending_wave_bvr = bvr_plain - self._get_additive_prss(
                (8, n), remove_rank=True
            )
        return cw_dpf_i64

    def gated_wave_cw(self, shape, nbits, dcf_mode, J, j_depths, wave_mode):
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

        # DCF portion:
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
        comm.get().send(cw_cmp_i64, 1)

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

        pending = collections.deque()
        pending.append(msb_0)
        pending.append(rA_0)

        if dcf_s in ("relu", "ltz_abs_lt"):
            r0 = rB[0] if dcf_s == "ltz_abs_lt" else rB
            w = r0 * r_in
            w_0 = w - self._get_additive_prss(shape, remove_rank=True)
            pending.append(w_0)

        # Wave portions:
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
                comm.get().send(cw_dpf_i64, 1)

                U = generate_random_ring_element((n,))
                IP = generate_random_ring_element((n,))
                C = U * IP
                bvr_plain = jnp.stack([U, IP, C], axis=0)
                bvr_0 = bvr_plain - self._get_additive_prss(
                    (3, n), remove_rank=True
                )
                pending.append(cw_dpf_i64)
                pending.append(bvr_0)
            else:  # "bior" and jk > 0
                r_lo = r_u & two_j_mask
                alpha_lo = two_j_mask - r_lo
                alpha_full = (r_J << jnp.uint64(jk)) | alpha_lo

                cw_dpf = dpf_gen_jit(alpha_full, k0_dpf, k1_dpf, J_i + jk)
                cw_dpf_i64 = jax.lax.bitcast_convert_type(cw_dpf, DATATYPE)
                comm.get().send(cw_dpf_i64, 1)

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
                comm.get().send(cw_dcf_i64, 1)
                comm.get().send(v_cw_dcf, 1)
                comm.get().send(g_cw_dcf, 1)

                r_lo_i64 = jax.lax.bitcast_convert_type(r_lo, DATATYPE)
                r_lo_0 = r_lo_i64 - self._get_additive_prss(
                    (n,), remove_rank=True
                )

                U = generate_random_ring_element((n,))
                A = generate_random_ring_element((n,))
                B = generate_random_ring_element((n,))
                X = generate_random_ring_element((n,))
                AXmB = A * X - B
                UX = U * X
                UA = U * A
                UAXmB = U * AXmB
                bvr_plain = jnp.stack([U, A, B, X, AXmB, UX, UA, UAXmB], axis=0)
                bvr_0 = bvr_plain - self._get_additive_prss(
                    (8, n), remove_rank=True
                )
                pending.extend(
                    [
                        r_lo_0,
                        cw_dpf_i64,
                        cw_dcf_i64,
                        v_cw_dcf,
                        g_cw_dcf,
                        bvr_0,
                    ]
                )

        self._pending_gated_p0 = pending
        return cw_cmp_i64

    def gated_wave_next(self):
        """Return next pending tensor for party 0 from gated wave generation."""
        return self._pending_gated_p0.popleft()

    def spline_cw(self, shape, *spec):
        """Generate FuseFSS spline-gate keys; party 1 gets its CWs directly."""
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
        comm.get().send(cw_i64, 1)
        comm.get().send(v_cw, 1)
        comm.get().send(g_cw, 1)
        self._pending_spline = (
            v_cw,
            g_cw,
            rho - self._get_additive_prss((n, p), remove_rank=True),
        )
        return cw_i64

    def spline_v(self):
        """Return party 0's pending spline value CWs."""
        return self._pending_spline[0]

    def spline_g(self):
        """Return party 0's pending spline final CWs."""
        return self._pending_spline[1]

    def spline_rho(self):
        """Return and clear party 0's pending share of `rho`."""
        res = self._pending_spline[2]
        self._pending_spline = None
        return res

    def sigma_tr_cw(self, shape, j_depth, with_msb=False):
        """Generate SIGMA Truncate-Reduce DCF keys on the dealer side."""
        from prix.fss import dcf_gen_arith_jit

        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        j_i = int(j_depth)
        r_in = self._get_additive_prss(
            (n,)
        )  # parties hold r_sh from their TTP generators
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
        comm.get().send(cw_dcf_i64, 1)
        comm.get().send(v_cw_dcf, 1)
        comm.get().send(g_cw_dcf, 1)
        self._pending_sigma_tr_dcf_v = v_cw_dcf
        self._pending_sigma_tr_dcf_g = g_cw_dcf
        self._pending_sigma_tr_r_hi = r_hi_i64 - self._get_additive_prss(
            (n,), remove_rank=True
        )
        # Party 1 draws its msb share from its TTP generator after r_hi
        # (same order as the client).
        if with_msb:
            msb_i64 = jax.lax.bitcast_convert_type(
                r_u >> jnp.uint64(63), DATATYPE
            )
            self._pending_sigma_tr_msb = msb_i64 - self._get_additive_prss(
                (n,), remove_rank=True
            )
        return cw_dcf_i64

    def sigma_tr_dcf_v(self):
        """Return and clear pending SIGMA Truncate-Reduce `v` CW."""
        res = self._pending_sigma_tr_dcf_v
        self._pending_sigma_tr_dcf_v = None
        return res

    def sigma_tr_dcf_g(self):
        """Return and clear pending SIGMA Truncate-Reduce `g` CW."""
        res = self._pending_sigma_tr_dcf_g
        self._pending_sigma_tr_dcf_g = None
        return res

    def sigma_tr_msb(self):
        """Return and clear party 0's pending SIGMA `msb(r)` share."""
        res = self._pending_sigma_tr_msb
        self._pending_sigma_tr_msb = None
        return res

    def sigma_tr_r_hi(self):
        """Return and clear party 0's pending SIGMA `r_hi` share."""
        res = self._pending_sigma_tr_r_hi
        self._pending_sigma_tr_r_hi = None
        return res

    def wave_r_lo(self):
        """Return and clear party 0's pending Wave `r_lo` share."""
        res = self._pending_wave_r_lo
        self._pending_wave_r_lo = None
        return res

    def wave_dcf_cw(self):
        """Return and clear pending Wave arithmetic DCF CWs."""
        res = self._pending_wave_dcf_cw
        self._pending_wave_dcf_cw = None
        return res

    def wave_dcf_v(self):
        """Return and clear pending Wave arithmetic DCF `v` CW."""
        res = self._pending_wave_dcf_v
        self._pending_wave_dcf_v = None
        return res

    def wave_dcf_g(self):
        """Return and clear pending Wave arithmetic DCF `g` CW."""
        res = self._pending_wave_dcf_g
        self._pending_wave_dcf_g = None
        return res

    def wave_bvr(self):
        """Return and clear party 0's pending Wave Beaver tuple share."""
        res = self._pending_wave_bvr
        self._pending_wave_bvr = None
        return res
