#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Online dealer (`cfg.mpc.dealer = 'online'`), client, and server."""

import logging

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.config import cfg
from prix.dealer.base import Dealer
from prix.dealer.base import _acct_fss_key
from prix.dealer.base import _acct_preproc
from prix.dealer.base import _check_trig_period
from prix.dealer.base import _place_tuple
from prix.dealer.base import _seed
from prix.dealer.base import _seed_shape
from prix.dealer.base import _weight_entry
from prix.dealer.base import check_prg_security
from prix.dealer.base import pop_fusefss_mask_slice
from prix.dealer.base import prg_handshake_profile
from prix.dealer.base import resolve_wview
from prix.encoder import DATATYPE
from prix.encoder import adapt_sharding
from prix.encoder import replicated_device
from prix.encoder import resolve_device
from prix.encoder import to_jax
from prix.random import PRNGGenerator
from prix.random import fresh_seed
from prix.random import generate_kbit_random_tensor
from prix.random import generate_random_ring_element
from prix.random import seed_to_key
from prix.ring import _eval_ring_op


class OnlineDealer(Dealer):
    """Correlated-randomness dealer backed by an `OnlineDealerServer`."""

    NAME = "online"
    # Static-weight triples use masked weights (the dealer never sees W).
    MASKED_WEIGHTS = True

    def generate_additive_triple(
        self, size0, size1, op="mul", device=None, *args, **kwargs
    ):
        """Generate an arithmetic Beaver triple via the online dealer."""
        from prix.array import Array

        if device is None:
            device = self.device
        if isinstance(device, (tuple, list)):
            dev_a = device[0] if len(device) > 0 else None
            dev_b = device[1] if len(device) > 1 else dev_a
            dev_c = device[2] if len(device) > 2 else dev_a
        else:
            dev_a = dev_b = dev_c = device

        generator = OnlineDealerClient.get().get_generator(device=dev_a)

        a = generate_random_ring_element(
            size0, generator=generator, device=dev_a
        )
        b = generate_random_ring_element(
            size1, generator=generator, device=dev_b
        )
        if comm.get().get_rank() == 0:
            c = OnlineDealerClient.get().request(
                "additive", dev_c, size0, size1, op, *args, **kwargs
            )
        else:
            c_shape = _eval_ring_op(op, a, b, *args, **kwargs).shape
            generator_c = (
                OnlineDealerClient.get().get_generator(device=dev_c)
                if dev_c != dev_a
                else generator
            )
            c = generate_random_ring_element(
                c_shape, generator=generator_c, device=dev_c
            )

        _acct_preproc(
            64
            * (
                int(np.prod(size0))
                + int(np.prod(size1))
                + int(np.prod(c.shape))
            )
        )
        a = Array.from_shares(a, precision=0, device=dev_a)
        b = Array.from_shares(b, precision=0, device=dev_b)
        c = Array.from_shares(c, precision=0, device=dev_c)
        return a, b, c

    def square(self, size, device=None):
        """Generate a Beaver square tuple `(r, r^2)` via the online dealer."""
        from prix.array import Array

        if device is None:
            device = self.device
        shape = tuple(size)
        generator = OnlineDealerClient.get().get_generator(device=device)

        r = generate_random_ring_element(
            shape, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            r2 = OnlineDealerClient.get().request("square", device, shape)
        else:
            r2 = generate_random_ring_element(
                shape, generator=generator, device=device
            )

        _acct_preproc(64 * 2 * int(np.prod(shape)))
        r = Array.from_shares(r, precision=0, device=device)
        r2 = Array.from_shares(r2, precision=0, device=device)
        return r, r2

    def generate_binary_triple(self, size0, size1, device=None):
        """Generate a binary Beaver triple `(a, b, a & b)` via dealer."""
        from prix.array import Array

        if device is None:
            device = self.device
        if isinstance(device, (tuple, list)):
            dev_a = device[0] if len(device) > 0 else None
            dev_b = device[1] if len(device) > 1 else dev_a
            dev_c = device[2] if len(device) > 2 else dev_a
        else:
            dev_a = dev_b = dev_c = device

        generator = OnlineDealerClient.get().get_generator(device=dev_a)

        a = generate_kbit_random_tensor(
            size0, generator=generator, device=dev_a
        )
        b = generate_kbit_random_tensor(
            size1, generator=generator, device=dev_b
        )

        if comm.get().get_rank() == 0:
            c = OnlineDealerClient.get().request("binary", dev_c, size0, size1)
        else:
            size2 = jnp.broadcast_shapes(tuple(size0), tuple(size1))
            generator_c = (
                OnlineDealerClient.get().get_generator(device=dev_c)
                if dev_c != dev_a
                else generator
            )
            c = generate_kbit_random_tensor(
                size2, generator=generator_c, device=dev_c
            )

        _acct_preproc(
            64
            * (
                int(np.prod(size0))
                + int(np.prod(size1))
                + int(np.prod(c.shape))
            )
        )
        a = Array.from_shares(a, precision=0, device=dev_a, ptype="binary")
        b = Array.from_shares(b, precision=0, device=dev_b, ptype="binary")
        c = Array.from_shares(c, precision=0, device=dev_c, ptype="binary")
        return a, b, c

    def B2A_rng(self, size, device=None):  # noqa: N802
        """Generate correlated arithmetic and binary bit shares."""
        from prix.array import Array

        if device is None:
            device = self.device
        shape = tuple(size)
        generator = OnlineDealerClient.get().get_generator(device=device)

        rB = generate_kbit_random_tensor(
            shape, bitlength=1, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            rA = OnlineDealerClient.get().request("b2a", device, shape)
        else:
            rA = generate_random_ring_element(
                shape, generator=generator, device=device
            )

        _acct_preproc(65 * int(np.prod(shape)))
        rA = Array.from_shares(
            rA, precision=0, device=device, ptype="arithmetic"
        )
        rB = Array.from_shares(rB, precision=0, device=device, ptype="binary")
        return rA, rB

    def generate_one_hot(self, tensor_size, lut_size, device=None):
        """Generate a random mask `r` and one-hot shares of `r mod lut_size`."""
        from prix.array import Array

        if device is None:
            device = self.device
        t_shape = tuple(tensor_size)
        n_elem = int(np.prod(t_shape)) if len(t_shape) > 0 else 1
        lut_sz = int(lut_size)
        dev_oh = replicated_device(device)
        generator = OnlineDealerClient.get().get_generator(device=device)

        r = generate_random_ring_element(
            t_shape, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            one_hot_r = OnlineDealerClient.get().request(
                "one_hot", dev_oh, t_shape, lut_sz
            )
        else:
            one_hot_r = generate_random_ring_element(
                (n_elem, lut_sz), generator=generator, device=dev_oh
            )

        _acct_preproc(64 * (n_elem + n_elem * lut_sz))
        r = Array.from_shares(r, precision=0, device=device)
        one_hot_r = Array.from_shares(one_hot_r, precision=0, device=dev_oh)
        return r, one_hot_r

    def egk_trunc_pr_rng(self, size, l_bits, m, device=None):
        """Generate EGK probabilistic truncation masks via the online dealer."""
        from prix.array import Array

        if device is None:
            device = self.device
        shape = tuple(size)
        _acct_preproc((int(l_bits) + 1) * int(np.prod(shape)))
        generator = OnlineDealerClient.get().get_generator(device=device)

        if comm.get().get_rank() == 0:
            r, r_p, b = OnlineDealerClient.get().request(
                "egk_trunc_pr", device, shape, int(l_bits), int(m)
            )
        else:
            r = generate_random_ring_element(
                shape, generator=generator, device=device
            )
            r_p = generate_random_ring_element(
                shape, generator=generator, device=device
            )
            b = generate_random_ring_element(
                shape, generator=generator, device=device
            )

        return (
            Array.from_shares(r, precision=0, device=device),
            Array.from_shares(r_p, precision=0, device=device),
            Array.from_shares(b, precision=0, device=device),
        )

    def generate_trig_triple(self, size, period, terms, device=None):
        """Generate trigonometric triple `(t, sin(k*t), cos(k*t))`."""
        from prix.array import Array

        if device is None:
            device = self.device
        generator = OnlineDealerClient.get().get_generator(device=device)
        prec = int(cfg.encoder.precision_bits)
        shape = tuple(size)
        terms_int = int(terms)
        uv_shape = (terms_int,) + shape
        n0 = int(np.prod(shape)) if len(shape) > 0 else 1
        _acct_preproc(64 * (n0 + 2 * terms_int * n0))

        if comm.get().get_rank() == 0:
            t, u, v = OnlineDealerClient.get().request(
                "trig_triple", None, shape, float(period), terms_int, prec
            )
        else:
            t = generate_random_ring_element(
                shape, generator=generator, device=None
            )
            u = generate_random_ring_element(
                uv_shape, generator=generator, device=None
            )
            v = generate_random_ring_element(
                uv_shape, generator=generator, device=None
            )
        t, u, v = _place_tuple(
            (
                to_jax(t, dtype=DATATYPE),
                to_jax(u, dtype=DATATYPE),
                to_jax(v, dtype=DATATYPE),
            ),
            shape,
            device=device,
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
            generator = OnlineDealerClient.get().get_generator(device=w_dev)
            b = generate_random_ring_element(
                tuple(base.share.shape), generator=generator, device=w_dev
            )
            if comm.get().get_rank() == 0:
                # The reply is a scalar acknowledgement: never place it on the
                # weight's (sharded) device.
                OnlineDealerClient.get().request(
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
        """Generate a masked static-weight linear triple via online dealer."""
        # Masked static weights: the dealer never sees W (see the comment above
        # register_weight).
        from prix.array import Array

        if _wview is None:
            raise RuntimeError(
                "online dealer static-weight triples need a weight view "
                "(_wview); use a Beaver triple"
            )
        if device is None:
            device = self.device
        dev_b = kwargs.pop("_dev_b", None)
        kwargs.pop(
            "_w_src", None
        )  # the dealer never sees W; who holds it does not matter here
        if isinstance(device, (tuple, list)):
            dev_a = device[0] if len(device) > 0 else None
            dev_c = device[1] if len(device) > 1 else dev_a
        else:
            dev_a = dev_c = device
        wid, chain = _wview
        delta_view = resolve_wview(
            wid, chain, lambda w: self._weight_delta(w, dev_b)
        )
        generator_a = OnlineDealerClient.get().get_generator(device=dev_a)
        s0 = tuple(size0)
        a = generate_random_ring_element(
            s0, generator=generator_a, device=dev_a
        )
        if comm.get().get_rank() == 0:
            c = OnlineDealerClient.get().request(
                "masked_linear", dev_c, s0, op, wid, chain, *args, **kwargs
            )
        else:
            generator_c = (
                OnlineDealerClient.get().get_generator(device=dev_c)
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
        _acct_preproc(64 * (int(np.prod(s0)) + int(np.prod(c.shape))))
        c = c + _eval_ring_op(op, a, delta_view, *args, **kwargs)
        return (
            Array.from_shares(a, precision=0, device=dev_a),
            Array.from_shares(c, precision=0, device=dev_c),
        )

    def generate_dcf_key(self, size, nbits=63, mode="ltz", device=None):
        """Generate correlated FSS/DCF comparison keys via online dealer."""
        from prix.fss import dpf_cw_levels

        if device is None:
            device = self.device
        generator = OnlineDealerClient.get().get_generator()
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        nbits_i = int(nbits)
        mode_s = str(mode)
        dpf_lvls = dpf_cw_levels(nbits_i, True)
        if mode_s.startswith("multi_"):
            m_multi = int(mode_s.split("_")[1])
            _acct_fss_key(
                n,
                dpf_levels=dpf_lvls,
                ring_elems=1 + m_multi,
                bit_elems=1 + m_multi,
            )
        elif mode_s == "ltz":
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=2, bit_elems=2)
        elif mode_s == "relu":
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=3, bit_elems=2)
        elif mode_s == "ltz_abs_lt_b2a":
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=3, bit_elems=3)
        else:
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=4, bit_elems=3)

        r_in_sh = generate_random_ring_element(shape, generator=generator)
        s_raw = generate_random_ring_element(
            _seed_shape(n), generator=generator
        )
        s_init = _seed(s_raw)
        msb_raw = generate_kbit_random_tensor(
            (n,), bitlength=1, generator=generator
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
            b2a_shape, bitlength=1, generator=generator
        )

        if comm.get().get_rank() == 0:
            res = OnlineDealerClient.get().request(
                "dcf_key", None, shape, nbits_i, mode_s
            )
            cw_all = jax.lax.bitcast_convert_type(
                to_jax(res[0], dtype=DATATYPE), jnp.uint64
            )
            msb_r_sh = jax.lax.bitcast_convert_type(
                to_jax(res[1], dtype=DATATYPE), jnp.uint64
            )
            rA_sh = to_jax(res[2], dtype=DATATYPE)
            if mode_s in ("relu", "ltz_abs_lt"):
                w_sh = to_jax(res[3], dtype=DATATYPE)
        else:
            dealer_rank = comm.get().get_dealer_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                cw_i64 = comm.get().recv(src=dealer_rank)
            finally:
                comm.get().set_verbosity(old_v)
            cw_all = jax.lax.bitcast_convert_type(
                to_jax(cw_i64, dtype=DATATYPE), jnp.uint64
            )
            rA_sh = generate_random_ring_element(b2a_shape, generator=generator)
            if mode_s in ("relu", "ltz_abs_lt"):
                w_sh = generate_random_ring_element(shape, generator=generator)

        if mode_s in ("ltz", "ltz_abs_lt_b2a") or mode_s.startswith("multi_"):
            outs = (r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh)
        else:
            outs = (r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh, w_sh)
        return _place_tuple(outs, shape, device=device)

    def generate_radix4_max_key(self, size, nbits=63, device=None):
        """Generate correlated 4-way FSS max keys via the online dealer."""
        from prix.fss import dpf_cw_levels

        if device is None:
            device = self.device
        generator = OnlineDealerClient.get().get_generator()
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        nbits_i = int(nbits)
        dpf_lvls = dpf_cw_levels(nbits_i, True)
        _acct_fss_key(n, dpf_levels=6 * dpf_lvls, ring_elems=45, bit_elems=12)

        r_in_sh = generate_random_ring_element(
            (3,) + shape, generator=generator
        )
        s_raw = generate_random_ring_element(
            _seed_shape(6 * n), generator=generator
        )
        s_init = _seed(s_raw)
        msb_raw = generate_kbit_random_tensor(
            (6 * n,), bitlength=1, generator=generator
        )
        msb_r_sh = jax.lax.bitcast_convert_type(msb_raw, jnp.uint64)
        rB_sh = generate_kbit_random_tensor(
            (6 * n,), bitlength=1, generator=generator
        )

        if comm.get().get_rank() == 0:
            res = OnlineDealerClient.get().request(
                "radix4_max_key", None, shape, nbits_i
            )
            cw_all = jax.lax.bitcast_convert_type(
                to_jax(res[0], dtype=DATATYPE), jnp.uint64
            )
            msb_r_sh = jax.lax.bitcast_convert_type(
                to_jax(res[1], dtype=DATATYPE), jnp.uint64
            )
            e7_sh = to_jax(res[2], dtype=DATATYPE)
            re7_sh = to_jax(res[3], dtype=DATATYPE)
        else:
            dealer_rank = comm.get().get_dealer_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                cw_i64 = comm.get().recv(src=dealer_rank)
            finally:
                comm.get().set_verbosity(old_v)
            cw_all = jax.lax.bitcast_convert_type(
                to_jax(cw_i64, dtype=DATATYPE), jnp.uint64
            )
            e7_sh = generate_random_ring_element((3, 7, n), generator=generator)
            re7_sh = generate_random_ring_element(
                (3, 7, n), generator=generator
            )

        outs = (r_in_sh, s_init, cw_all, msb_r_sh, rB_sh, e7_sh, re7_sh)
        return _place_tuple(outs, shape, device=device)

    def generate_wave_key(
        self, size, J=5, j_depth=14, mode="bior", device=None
    ):
        """Generate correlated Wave FSS keys via the online dealer."""
        if device is None:
            device = self.device
        generator = OnlineDealerClient.get().get_generator()
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        J_i = int(J)
        j_i = int(j_depth)
        mode_s = str(mode)

        if mode_s == "haar":
            _acct_fss_key(n, dpf_levels=J_i + j_i, ring_elems=4)
        elif mode_s == "bior_tr":
            _acct_fss_key(n, dpf_levels=J_i, ring_elems=9)
        else:
            _acct_fss_key(
                n, dpf_levels=J_i + j_i, dcf_levels=j_i, ring_elems=10
            )

        r_sh = generate_random_ring_element((n,), generator=generator)
        s_dpf_raw = generate_random_ring_element(
            _seed_shape(n), generator=generator
        )
        s_dpf = _seed(s_dpf_raw)

        if mode_s in ("haar", "bior_tr"):
            bvr_rows = 3 if mode_s == "haar" else 8
            if comm.get().get_rank() == 0:
                cw_dpf_i64, bvr_sh = OnlineDealerClient.get().request(
                    "wave_key", None, shape, J_i, j_i, mode_s
                )
                cw_dpf = jax.lax.bitcast_convert_type(
                    to_jax(cw_dpf_i64, dtype=DATATYPE), jnp.uint64
                )
                bvr_sh = to_jax(bvr_sh, dtype=DATATYPE)
            else:
                dealer_rank = comm.get().get_dealer_rank()
                old_v = comm.get().is_verbose()
                comm.get().set_verbosity(False)
                try:
                    cw_dpf_i64 = comm.get().recv(src=dealer_rank)
                finally:
                    comm.get().set_verbosity(old_v)
                cw_dpf = jax.lax.bitcast_convert_type(
                    to_jax(cw_dpf_i64, dtype=DATATYPE), jnp.uint64
                )
                bvr_sh = generate_random_ring_element(
                    (bvr_rows, n), generator=generator
                )
            outs = (r_sh, s_dpf, cw_dpf, bvr_sh)
        else:
            s_dcf_raw = generate_random_ring_element(
                _seed_shape(n), generator=generator
            )
            s_dcf = _seed(s_dcf_raw)
            if comm.get().get_rank() == 0:
                (
                    cw_dpf_i64,
                    r_lo_sh,
                    cw_dcf_i64,
                    v_cw_dcf,
                    g_cw_dcf,
                    bvr_sh,
                ) = OnlineDealerClient.get().request(
                    "wave_key", None, shape, J_i, j_i, mode_s
                )
                cw_dpf = jax.lax.bitcast_convert_type(
                    to_jax(cw_dpf_i64, dtype=DATATYPE), jnp.uint64
                )
                r_lo_sh = to_jax(r_lo_sh, dtype=DATATYPE)
                cw_dcf = jax.lax.bitcast_convert_type(
                    to_jax(cw_dcf_i64, dtype=DATATYPE), jnp.uint64
                )
                v_cw_dcf = to_jax(v_cw_dcf, dtype=DATATYPE)
                g_cw_dcf = to_jax(g_cw_dcf, dtype=DATATYPE)
                bvr_sh = to_jax(bvr_sh, dtype=DATATYPE)
            else:
                dealer_rank = comm.get().get_dealer_rank()
                old_v = comm.get().is_verbose()
                comm.get().set_verbosity(False)
                try:
                    cw_dpf_i64, cw_dcf_i64, v_cw_dcf_np, g_cw_dcf_np = (
                        comm.get().recv(src=dealer_rank)
                    )
                finally:
                    comm.get().set_verbosity(old_v)
                cw_dpf = jax.lax.bitcast_convert_type(
                    to_jax(cw_dpf_i64, dtype=DATATYPE), jnp.uint64
                )
                cw_dcf = jax.lax.bitcast_convert_type(
                    to_jax(cw_dcf_i64, dtype=DATATYPE), jnp.uint64
                )
                v_cw_dcf = to_jax(v_cw_dcf_np, dtype=DATATYPE)
                g_cw_dcf = to_jax(g_cw_dcf_np, dtype=DATATYPE)
                r_lo_sh = generate_random_ring_element(
                    (n,), generator=generator
                )
                bvr_sh = generate_random_ring_element(
                    (8, n), generator=generator
                )
            outs = (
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
        return _place_tuple(outs, shape, device=device)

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
        """Generate correlated comparison and Wave keys via online dealer."""
        from prix.fss import dpf_cw_levels

        if device is None:
            device = self.device
        generator = OnlineDealerClient.get().get_generator()
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        nbits_i = int(nbits)
        dcf_s = str(dcf_mode)
        J_i = int(J)
        j_depths_t = tuple(int(x) for x in j_depths)
        wmode = str(wave_mode)
        is_multi = dcf_s.startswith("multi_")
        m_multi = int(dcf_s.split("_")[1]) if is_multi else 0
        dpf_lvls = dpf_cw_levels(nbits_i, True)

        if is_multi:
            _acct_fss_key(
                n,
                dpf_levels=dpf_lvls,
                ring_elems=1 + m_multi,
                bit_elems=1 + m_multi,
            )
        elif dcf_s == "ltz":
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=2, bit_elems=2)
        elif dcf_s == "relu":
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=3, bit_elems=2)
        elif dcf_s == "ltz_abs_lt_b2a":
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=3, bit_elems=3)
        else:
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=4, bit_elems=3)
        for jk in j_depths_t:
            if wmode == "haar" or jk == 0:
                _acct_fss_key(n, dpf_levels=J_i + jk, ring_elems=3)
            else:
                _acct_fss_key(
                    n, dpf_levels=J_i + jk, dcf_levels=jk, ring_elems=9
                )

        r_in_sh = generate_random_ring_element(shape, generator=generator)
        s_cmp_raw = generate_random_ring_element(
            _seed_shape(n), generator=generator
        )
        s_init_cmp = _seed(s_cmp_raw)
        msb_raw = generate_kbit_random_tensor(
            (n,), bitlength=1, generator=generator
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
            b2a_shape, bitlength=1, generator=generator
        )

        is_rank0 = comm.get().get_rank() == 0
        if is_rank0:
            p0_iter = iter(
                OnlineDealerClient.get().request(
                    "gated_wave_key",
                    None,
                    shape,
                    nbits_i,
                    dcf_s,
                    J_i,
                    j_depths_t,
                    wmode,
                )
            )
            cw_all_cmp = jax.lax.bitcast_convert_type(
                to_jax(next(p0_iter), dtype=DATATYPE), jnp.uint64
            )
            msb_r_sh = jax.lax.bitcast_convert_type(
                to_jax(next(p0_iter), dtype=DATATYPE), jnp.uint64
            )
            rA_sh = to_jax(next(p0_iter), dtype=DATATYPE)
            if dcf_s in ("relu", "ltz_abs_lt"):
                w_sh = to_jax(next(p0_iter), dtype=DATATYPE)
        else:
            dealer_rank = comm.get().get_dealer_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                p1_cws = comm.get().recv(src=dealer_rank)
            finally:
                comm.get().set_verbosity(old_v)
            p1_iter = iter(p1_cws)
            cw_all_cmp = jax.lax.bitcast_convert_type(
                to_jax(next(p1_iter), dtype=DATATYPE), jnp.uint64
            )
            rA_sh = generate_random_ring_element(b2a_shape, generator=generator)
            if dcf_s in ("relu", "ltz_abs_lt"):
                w_sh = generate_random_ring_element(shape, generator=generator)

        if dcf_s in ("relu", "ltz_abs_lt"):
            outs = [
                r_in_sh,
                s_init_cmp,
                cw_all_cmp,
                msb_r_sh,
                rA_sh,
                rB_sh,
                w_sh,
            ]
        else:
            outs = [r_in_sh, s_init_cmp, cw_all_cmp, msb_r_sh, rA_sh, rB_sh]

        for jk in j_depths_t:
            s_dpf_raw = generate_random_ring_element(
                _seed_shape(n), generator=generator
            )
            s_dpf = _seed(s_dpf_raw)
            if wmode == "haar" or jk == 0:
                if is_rank0:
                    cw_dpf = jax.lax.bitcast_convert_type(
                        to_jax(next(p0_iter), dtype=DATATYPE), jnp.uint64
                    )
                    bvr_sh = to_jax(next(p0_iter), dtype=DATATYPE)
                else:
                    cw_dpf = jax.lax.bitcast_convert_type(
                        to_jax(next(p1_iter), dtype=DATATYPE), jnp.uint64
                    )
                    bvr_sh = generate_random_ring_element(
                        (3, n), generator=generator
                    )
                outs.extend([s_dpf, cw_dpf, bvr_sh])
            else:
                s_dcf_raw = generate_random_ring_element(
                    _seed_shape(n), generator=generator
                )
                s_dcf = _seed(s_dcf_raw)
                if is_rank0:
                    r_lo_sh = to_jax(next(p0_iter), dtype=DATATYPE)
                    cw_dpf = jax.lax.bitcast_convert_type(
                        to_jax(next(p0_iter), dtype=DATATYPE), jnp.uint64
                    )
                    cw_dcf = jax.lax.bitcast_convert_type(
                        to_jax(next(p0_iter), dtype=DATATYPE), jnp.uint64
                    )
                    v_cw_dcf = to_jax(next(p0_iter), dtype=DATATYPE)
                    g_cw_dcf = to_jax(next(p0_iter), dtype=DATATYPE)
                    bvr_sh = to_jax(next(p0_iter), dtype=DATATYPE)
                else:
                    cw_dpf = jax.lax.bitcast_convert_type(
                        to_jax(next(p1_iter), dtype=DATATYPE), jnp.uint64
                    )
                    cw_dcf = jax.lax.bitcast_convert_type(
                        to_jax(next(p1_iter), dtype=DATATYPE), jnp.uint64
                    )
                    v_cw_dcf = to_jax(next(p1_iter), dtype=DATATYPE)
                    g_cw_dcf = to_jax(next(p1_iter), dtype=DATATYPE)
                    r_lo_sh = generate_random_ring_element(
                        (n,), generator=generator
                    )
                    bvr_sh = generate_random_ring_element(
                        (8, n), generator=generator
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
        return _place_tuple(tuple(outs), shape, device=device)

    def generate_spline_key(self, size, *spec, device=None):
        """Generate a FuseFSS spline-gate key (`prix.fss.spline`)."""
        from prix.fss import spline as fss_spline

        if device is None:
            device = self.device
        generator = OnlineDealerClient.get().get_generator()
        _, _, coeffs, nbits, _ = fss_spline.spec_from_args(*spec)
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        p = int(coeffs.shape[1])
        bits = fss_spline.spline_key_bits(n, p, nbits)
        _acct_preproc(bits, bits)

        r_sh = generate_random_ring_element((n,), generator=generator)
        s_raw = generate_random_ring_element(
            _seed_shape(n), generator=generator
        )
        s_init = _seed(s_raw)
        if comm.get().get_rank() == 0:
            cw_i64, v_cw, g_cw, rho_sh = OnlineDealerClient.get().request(
                "spline_key", None, shape, *spec
            )
            cw_i64 = to_jax(cw_i64, dtype=DATATYPE)
            v_cw = to_jax(v_cw, dtype=DATATYPE)
            g_cw = to_jax(g_cw, dtype=DATATYPE)
            rho_sh = to_jax(rho_sh, dtype=DATATYPE)
        else:
            dealer_rank = comm.get().get_dealer_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                cw_i64, v_np, g_np = comm.get().recv(src=dealer_rank)
            finally:
                comm.get().set_verbosity(old_v)
            cw_i64 = to_jax(cw_i64, dtype=DATATYPE)
            v_cw = to_jax(v_np, dtype=DATATYPE)
            g_cw = to_jax(g_np, dtype=DATATYPE)
            rho_sh = generate_random_ring_element((n, p), generator=generator)
        cw_all = jax.lax.bitcast_convert_type(cw_i64, jnp.uint64)
        return _place_tuple(
            (r_sh.reshape(shape), rho_sh, s_init, cw_all, v_cw, g_cw),
            shape,
            device=device,
        )

    def generate_wave_full_key(
        self, size, J, j_depth, nbits=64, linear=False, device=None
    ):
        """Generate a full-domain Wave LUT key via the online dealer."""
        from prix.fss import wave

        if device is None:
            device = self.device
        generator = OnlineDealerClient.get().get_generator()
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        k = 2 + wave.wave_full_tuple_rows(bool(linear))
        _acct_fss_key(
            n, dpf_levels=int(nbits), dcf_levels=int(j_depth), ring_elems=k
        )
        r_sh = generate_random_ring_element((n,), generator=generator)
        s_dpf = _seed(
            generate_random_ring_element(_seed_shape(n), generator=generator)
        )
        s_dcf = _seed(
            generate_random_ring_element(_seed_shape(n), generator=generator)
        )
        if comm.get().get_rank() == 0:
            cw_dpf, cw_dcf, v_cw, g_cw, t_sh = OnlineDealerClient.get().request(
                "wave_full_key",
                None,
                shape,
                int(J),
                int(j_depth),
                int(nbits),
                bool(linear),
            )
        else:
            dealer_rank = comm.get().get_dealer_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                cw_dpf, cw_dcf, v_cw, g_cw = comm.get().recv(src=dealer_rank)
            finally:
                comm.get().set_verbosity(old_v)
            t_sh = generate_random_ring_element((k - 1, n), generator=generator)
        cw_dpf, cw_dcf = (
            jax.lax.bitcast_convert_type(to_jax(c, dtype=DATATYPE), jnp.uint64)
            for c in (cw_dpf, cw_dcf)
        )
        t_sh = to_jax(t_sh, dtype=DATATYPE)
        return _place_tuple(
            (
                r_sh.reshape(shape),
                t_sh[0],
                s_dpf,
                cw_dpf,
                s_dcf,
                cw_dcf,
                to_jax(v_cw, dtype=DATATYPE),
                to_jax(g_cw, dtype=DATATYPE),
                t_sh[1:],
            ),
            shape,
            device=device,
        )

    def generate_grotto_key(self, size, *spec, device=None):
        """Generate a Grotto-selected spline-gate key (`prix.fss.grotto`)."""
        from prix.fss import grotto
        from prix.fss import spline as fss_spline

        if device is None:
            device = self.device
        generator = OnlineDealerClient.get().get_generator()
        _, _, coeffs, nbits, _ = fss_spline.spec_from_args(*spec)
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        p = int(coeffs.shape[1])
        bits = grotto.grotto_key_bits(n, p, nbits)
        _acct_preproc(bits, bits)

        r_sh = generate_random_ring_element((n,), generator=generator)
        s_raw = generate_random_ring_element(
            _seed_shape(n), generator=generator
        )
        s_init = _seed(s_raw)
        if comm.get().get_rank() == 0:
            cw_i64, t_sh = OnlineDealerClient.get().request(
                "grotto_key", None, shape, *spec
            )
            cw_i64 = to_jax(cw_i64, dtype=DATATYPE)
            t_sh = to_jax(t_sh, dtype=DATATYPE)
        else:
            dealer_rank = comm.get().get_dealer_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                (cw_i64,) = comm.get().recv(src=dealer_rank)
            finally:
                comm.get().set_verbosity(old_v)
            cw_i64 = to_jax(cw_i64, dtype=DATATYPE)
            t_sh = generate_random_ring_element(
                (grotto.tuple_words(p), n), generator=generator
            )
        cw_all = jax.lax.bitcast_convert_type(cw_i64, jnp.uint64)
        return _place_tuple(
            (r_sh.reshape(shape), s_init, cw_all, t_sh), shape, device=device
        )

    def generate_fusefss_key(self, size, *spec, step=None, device=None):
        """Generate a FuseFSS DMPF gate key (`prix.fss.fusefss`)."""
        from prix.fss import fusefss

        if device is None:
            device = self.device
        generator = OnlineDealerClient.get().get_generator()
        starts, _, coeffs, nbits, _, _ = fusefss.spec_from_args(*spec)
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        m_pieces = int(starts.shape[0])
        p = int(coeffs.shape[1])

        if step == "mask":
            _acct_preproc(n * 64, n * 64)
            r_sh = generate_random_ring_element((n,), generator=generator)
            if comm.get().get_rank() == 0:
                OnlineDealerClient.get().request("fusefss_mask", None, n)
            return _place_tuple((r_sh.reshape(shape),), shape, device=device)[0]

        if isinstance(step, (tuple, list)) and step and step[0] == "chunk":
            _, off, total_n = step
            bits = fusefss.fusefss_key_bits(n, m_pieces, p, nbits) - n * 64
            _acct_preproc(bits, bits)
            s_raw = generate_random_ring_element(
                _seed_shape(n * m_pieces), generator=generator
            )
            s_init = _seed(s_raw)
            if comm.get().get_rank() == 0:
                cw_i64, v_cw, g_cw, base_sh = OnlineDealerClient.get().request(
                    "fusefss_chunk",
                    None,
                    int(off),
                    n,
                    int(total_n),
                    *spec,
                )
                cw_i64 = to_jax(cw_i64, dtype=DATATYPE)
                v_cw = to_jax(v_cw, dtype=DATATYPE)
                g_cw = to_jax(g_cw, dtype=DATATYPE)
                base_sh = to_jax(base_sh, dtype=DATATYPE)
            else:
                dealer_rank = comm.get().get_dealer_rank()
                old_v = comm.get().is_verbose()
                comm.get().set_verbosity(False)
                try:
                    cw_i64, v_np, g_np = comm.get().recv(src=dealer_rank)
                finally:
                    comm.get().set_verbosity(old_v)
                cw_i64 = to_jax(cw_i64, dtype=DATATYPE)
                v_cw = to_jax(v_np, dtype=DATATYPE)
                g_cw = to_jax(g_np, dtype=DATATYPE)
                base_sh = generate_random_ring_element(
                    (n, p), generator=generator
                )
            cw_all = jax.lax.bitcast_convert_type(cw_i64, jnp.uint64)
            return _place_tuple(
                (base_sh, s_init, cw_all, v_cw, g_cw),
                shape,
                device=device,
            )

        bits = fusefss.fusefss_key_bits(n, m_pieces, p, nbits)
        _acct_preproc(bits, bits)

        r_sh = generate_random_ring_element((n,), generator=generator)
        s_raw = generate_random_ring_element(
            _seed_shape(n * m_pieces), generator=generator
        )
        s_init = _seed(s_raw)
        if comm.get().get_rank() == 0:
            cw_i64, v_cw, g_cw, base_sh = OnlineDealerClient.get().request(
                "fusefss_key", None, shape, *spec
            )
            cw_i64 = to_jax(cw_i64, dtype=DATATYPE)
            v_cw = to_jax(v_cw, dtype=DATATYPE)
            g_cw = to_jax(g_cw, dtype=DATATYPE)
            base_sh = to_jax(base_sh, dtype=DATATYPE)
        else:
            dealer_rank = comm.get().get_dealer_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                cw_i64, v_np, g_np = comm.get().recv(src=dealer_rank)
            finally:
                comm.get().set_verbosity(old_v)
            cw_i64 = to_jax(cw_i64, dtype=DATATYPE)
            v_cw = to_jax(v_np, dtype=DATATYPE)
            g_cw = to_jax(g_np, dtype=DATATYPE)
            base_sh = generate_random_ring_element((n, p), generator=generator)
        cw_all = jax.lax.bitcast_convert_type(cw_i64, jnp.uint64)
        return _place_tuple(
            (r_sh.reshape(shape), base_sh, s_init, cw_all, v_cw, g_cw),
            shape,
            device=device,
        )

    def generate_sigma_tr_key(self, size, j_depth, device=None, with_msb=False):
        """Generate SIGMA faithful Truncate-Reduce key via online dealer."""
        if device is None:
            device = self.device
        generator = OnlineDealerClient.get().get_generator()
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        j_i = int(j_depth)
        k = 3 if with_msb else 2
        _acct_fss_key(n, dcf_levels=j_i, ring_elems=k)

        r_sh = generate_random_ring_element((n,), generator=generator)
        s_dcf_raw = generate_random_ring_element(
            _seed_shape(n), generator=generator
        )
        s_dcf = _seed(s_dcf_raw)
        if comm.get().get_rank() == 0:
            res = OnlineDealerClient.get().request(
                "sigma_tr_key", None, shape, j_i, bool(with_msb)
            )
            cw_dcf = jax.lax.bitcast_convert_type(
                to_jax(res[0], dtype=DATATYPE), jnp.uint64
            )
            v_cw_dcf = to_jax(res[1], dtype=DATATYPE)
            g_cw_dcf = to_jax(res[2], dtype=DATATYPE)
            r_hi_sh = to_jax(res[3], dtype=DATATYPE)
            if with_msb:
                msb_sh = to_jax(res[4], dtype=DATATYPE)
        else:
            dealer_rank = comm.get().get_dealer_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                cw_dcf_i64, v_cw_dcf_np, g_cw_dcf_np = comm.get().recv(
                    src=dealer_rank
                )
            finally:
                comm.get().set_verbosity(old_v)
            cw_dcf = jax.lax.bitcast_convert_type(
                to_jax(cw_dcf_i64, dtype=DATATYPE), jnp.uint64
            )
            v_cw_dcf = to_jax(v_cw_dcf_np, dtype=DATATYPE)
            g_cw_dcf = to_jax(g_cw_dcf_np, dtype=DATATYPE)
            r_hi_sh = generate_random_ring_element((n,), generator=generator)
            if with_msb:
                msb_sh = generate_random_ring_element((n,), generator=generator)
        if with_msb:
            outs = (r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, msb_sh)
        else:
            outs = (r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf)
        return _place_tuple(outs, shape, device=device)

    def generate_dpf_embed_key(self, size, J, device=None):
        """Generate `J`-level arithmetic DPF embedding keys via dealer."""
        if device is None:
            device = self.device
        generator = OnlineDealerClient.get().get_generator()
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        j_i = int(J)
        _acct_fss_key(n, dpf_levels=j_i, ring_elems=2)

        r_sh = generate_random_ring_element((n,), generator=generator)
        s_dpf_raw = generate_random_ring_element(
            _seed_shape(n), generator=generator
        )
        s_dpf = _seed(s_dpf_raw)
        if comm.get().get_rank() == 0:
            cw_dpf_i64, g_cw = OnlineDealerClient.get().request(
                "dpf_embed_key", None, shape, j_i
            )
            cw_dpf = jax.lax.bitcast_convert_type(
                to_jax(cw_dpf_i64, dtype=DATATYPE), jnp.uint64
            )
            g_cw = to_jax(g_cw, dtype=DATATYPE)
        else:
            dealer_rank = comm.get().get_dealer_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                cw_dpf_i64, g_cw_np = comm.get().recv(src=dealer_rank)
            finally:
                comm.get().set_verbosity(old_v)
            cw_dpf = jax.lax.bitcast_convert_type(
                to_jax(cw_dpf_i64, dtype=DATATYPE), jnp.uint64
            )
            g_cw = to_jax(g_cw_np, dtype=DATATYPE)
        return _place_tuple((r_sh, s_dpf, cw_dpf, g_cw), shape, device=device)

    @staticmethod
    def _init(device=None):
        OnlineDealerClient._init(device)

    @staticmethod
    def uninit():
        """Shut down the online dealer client and terminate the server."""
        OnlineDealerClient.uninit()


class OnlineDealerClient:
    """Client on each MPC party that communicates with `OnlineDealerServer`."""

    _instance = None

    class _Client:
        def __init__(self, device=None):
            self.dealer_group = comm.get().dealer_group
            self.comm_group = comm.get().dealer_comm_group
            self.device = device
            self._setup_generators(device)

        def _setup_generators(self, device=None):
            c = comm.get()
            dealer_rank = c.get_dealer_rank()
            old_v = c.is_verbose()
            c.set_verbosity(False)
            try:
                seed = np.asarray(c.recv(src=dealer_rank))
                c.send_obj(prg_handshake_profile(), dealer_rank)
                ack = c.recv_obj(dealer_rank)
            finally:
                c.set_verbosity(old_v)
            self.generator = PRNGGenerator(
                seed=seed_to_key(seed), device=device
            )
            # Cross-check the resolved PRGs (and configuration) with the
            # dealer: it must expand exactly the streams this party expands.
            if ack != "ok":
                raise RuntimeError(
                    f"Online dealer rejected this session: {ack}"
                )

        def get_generator(self, device=None):
            return self.generator

        def request(self, func_name, device, *args, **kwargs):
            """Send one RPC request from party 0 to `OnlineDealerServer`."""
            if comm.get().get_rank() != 0:
                raise RuntimeError(
                    "Only party 0 communicates with OnlineDealerServer"
                )
            if func_name not in OnlineDealerServer._ALLOWED_RPC_METHODS:
                raise ValueError(f"Disallowed dealer RPC method: {func_name!r}")
            message = {
                "function": func_name,
                "device": str(device) if device is not None else None,
                "args": args,
                "kwargs": kwargs,
            }
            dealer_rank = comm.get().get_dealer_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                comm.get().send_obj(message, dealer_rank, self.dealer_group)
                result = comm.get().recv(src=dealer_rank)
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
        if OnlineDealerClient._instance is None:
            OnlineDealerClient._instance = OnlineDealerClient._Client(device)

    @staticmethod
    def _reset():
        """Discard an inherited singleton instance in a child process."""
        OnlineDealerClient._instance = None

    @staticmethod
    def uninit():
        """Terminate the singleton client and notify `OnlineDealerServer`."""
        if OnlineDealerClient._instance is not None and comm.is_initialized():
            if comm.get().get_rank() == 0:
                try:
                    comm.get().send_obj(
                        "terminate", comm.get().get_dealer_rank()
                    )
                except Exception:
                    pass
        OnlineDealerClient._instance = None

    @staticmethod
    def get():
        """Return the active singleton `_Client` instance."""
        if OnlineDealerClient._instance is None:
            raise RuntimeError("OnlineDealerClient is not initialized")
        return OnlineDealerClient._instance


_ONLINE_CHUNK_U64 = 1 << 22


class OnlineDealerServer:
    """Dedicated online dealer process (`cfg.mpc.dealer = 'online'`)."""

    _ALLOWED_RPC_METHODS = frozenset(
        {
            "additive",
            "square",
            "binary",
            "b2a",
            "one_hot",
            "egk_trunc_pr",
            "trig_triple",
            "weight_mask",
            "masked_linear",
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
        }
    )

    def __init__(self):
        self.dealer_group = comm.get().dealer_group
        self.comm_group = comm.get().dealer_comm_group
        self.device = "cpu"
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
                _rnd.sync_prng_mode()
                from prix.dealer.bundles import config_hash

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
        r = self._get_additive_prss(tensor_size)
        lut_sz = int(lut_size)
        r_clear = (r % lut_sz).reshape(-1)
        n_elem = int(r_clear.shape[0])
        prss = self._get_additive_prss((n_elem, lut_sz), remove_rank=True)
        out = (
            jnp.zeros((n_elem, lut_sz), dtype=DATATYPE)
            if prss is None
            else -prss
        )
        return out.at[jnp.arange(n_elem), r_clear].add(1)

    def egk_trunc_pr(self, size, l_bits, m):
        """Generate party 0's shares `(r_0, rp_0, b_0)` for EGK truncation."""
        r = self._draw_kbit(size, int(l_bits) - int(m))
        r_p = self._draw_kbit(size, int(m))
        b = self._draw_kbit(size, 1)
        r0 = r - self._get_additive_prss(size, remove_rank=True)
        rp0 = r_p - self._get_additive_prss(size, remove_rank=True)
        b0 = b - self._get_additive_prss(size, remove_rank=True)
        return (r0, rp0, b0)

    def trig_triple(self, size, period, terms, prec):
        """Generate party 0's shares `(t_0, u_0, v_0)` of trig triple."""
        scale = 1 << int(prec)
        period_scaled = int(round(float(period) * scale))
        _check_trig_period(period_scaled)
        t = generate_random_ring_element(size, generator=self._local_gen)
        t_mod = jnp.mod(t, jnp.int64(period_scaled)).astype(
            jnp.float32
        ) / jnp.float32(scale)
        ks = jnp.arange(1, int(terms) + 1, dtype=jnp.float32) * jnp.float32(
            2.0 * np.pi / float(period)
        )
        angles = jnp.tensordot(ks, t_mod, axes=0)
        u = jnp.round(jnp.sin(angles) * jnp.float32(scale)).astype(DATATYPE)
        v = jnp.round(jnp.cos(angles) * jnp.float32(scale)).astype(DATATYPE)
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
        from prix.fss import wave

        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        k = 2 + wave.wave_full_tuple_rows(bool(linear))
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
        cw_dpf, r_lo, cw_dcf, v_cw, g_cw, rows = wave.wave_full_gen_jit(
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
