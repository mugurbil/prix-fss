#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Online dealer client (`OnlineDealer`, `OnlineDealerClient`)."""

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.config import cfg
from prix.dealer.base import Dealer
from prix.dealer.base import _acct_fss_key
from prix.dealer.base import _acct_preproc
from prix.dealer.base import _place_tuple
from prix.dealer.base import _seed
from prix.dealer.base import _seed_shape
from prix.dealer.base import _weight_entry
from prix.dealer.base import prg_handshake_profile
from prix.dealer.base import resolve_wview
from prix.encoder import DATATYPE
from prix.encoder import adapt_sharding
from prix.encoder import replicated_device
from prix.encoder import resolve_device
from prix.encoder import to_jax
from prix.random import PRNGGenerator
from prix.random import generate_kbit_random_tensor
from prix.random import generate_random_ring_element
from prix.random import seed_to_key
from prix.ring import _eval_ring_op
from prix.runtime.tls import PartyLocal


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

        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=dev_a)
        is_rank0 = comm.get().get_rank() == 0
        if is_rank0:
            local = {}

            def _overlap():
                local["a"] = generate_random_ring_element(
                    size0, generator=generator, device=dev_a
                )
                local["b"] = generate_random_ring_element(
                    size1, generator=generator, device=dev_b
                )

            c = cli.request(
                "additive",
                dev_c,
                size0,
                size1,
                op,
                *args,
                _overlap_fn=_overlap,
                **kwargs,
            )
            a = local["a"]
            b = local["b"]
        else:
            a = generate_random_ring_element(
                size0, generator=generator, device=dev_a
            )
            b = generate_random_ring_element(
                size1, generator=generator, device=dev_b
            )
            if op == "mul":
                c_shape = jnp.broadcast_shapes(tuple(size0), tuple(size1))
            elif op == "matmul" and len(size0) >= 2 and len(size1) >= 2:
                c_shape = (
                    *jnp.broadcast_shapes(tuple(size0)[:-2], tuple(size1)[:-2]),
                    size0[-2],
                    size1[-1],
                )
            else:
                c_shape = jax.eval_shape(
                    lambda a_s, b_s: _eval_ring_op(
                        op, a_s, b_s, *args, **kwargs
                    ),
                    jax.ShapeDtypeStruct(tuple(size0), DATATYPE),
                    jax.ShapeDtypeStruct(tuple(size1), DATATYPE),
                ).shape
            generator_c = (
                cli.get_generator(device=dev_c) if dev_c != dev_a else generator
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

    def generate_square_and_mul(self, size0, size1, device=None):
        """Generate `(r, r^2, b, r * b)` via online dealer, sharing mask `r`."""
        from prix.array import Array

        if device is None:
            device = self.device
        if isinstance(device, (tuple, list)):
            dev_a = device[0] if len(device) > 0 else None
            dev_b = device[1] if len(device) > 1 else dev_a
            dev_c = device[2] if len(device) > 2 else dev_a
        else:
            dev_a = dev_b = dev_c = device

        s0, s1 = tuple(size0), tuple(size1)
        c_shape = jnp.broadcast_shapes(s0, s1)
        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=dev_a)
        if comm.get().get_rank() == 0:
            local = {}

            def _overlap():
                local["r"] = generate_random_ring_element(
                    s0, generator=generator, device=dev_a
                )
                local["b"] = generate_random_ring_element(
                    s1, generator=generator, device=dev_b
                )

            r2, c = cli.request(
                "square_and_mul", dev_c, s0, s1, _overlap_fn=_overlap
            )
            r = local["r"]
            b = local["b"]
            r2 = to_jax(r2, device=dev_a, dtype=DATATYPE)
            c = to_jax(c, device=dev_c, dtype=DATATYPE)
        else:
            r = generate_random_ring_element(
                s0, generator=generator, device=dev_a
            )
            b = generate_random_ring_element(
                s1, generator=generator, device=dev_b
            )
            r2 = generate_random_ring_element(
                s0, generator=generator, device=dev_a
            )
            c = generate_random_ring_element(
                c_shape, generator=generator, device=dev_c
            )
        _acct_preproc(
            64
            * (2 * int(np.prod(s0)) + int(np.prod(s1)) + int(np.prod(c_shape)))
        )
        return (
            Array.from_shares(r, precision=0, device=dev_a),
            Array.from_shares(r2, precision=0, device=dev_a),
            Array.from_shares(b, precision=0, device=dev_b),
            Array.from_shares(c, precision=0, device=dev_c),
        )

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

    def generate_bit_mul_triple(self, size, device=None):
        """Generate `(r_b in {0,1}, r_x, r_b * r_x)` via the online dealer."""
        from prix.array import Array

        if device is None:
            device = self.device
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        _acct_preproc(64 * 3 * n)
        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=device)
        if comm.get().get_rank() == 0:
            local = {}

            def _overlap():
                local["rx"] = generate_random_ring_element(
                    shape, generator=generator, device=device
                )

            r_b, w = cli.request("bit_mul", device, shape, _overlap_fn=_overlap)
            r_x = local["rx"]
        else:
            r_x = generate_random_ring_element(
                shape, generator=generator, device=device
            )
            r_b = generate_random_ring_element(
                shape, generator=generator, device=device
            )
            w = generate_random_ring_element(
                shape, generator=generator, device=device
            )
        return (
            Array.from_shares(r_b, precision=0, device=device),
            Array.from_shares(r_x, precision=0, device=device),
            Array.from_shares(w, precision=0, device=device),
        )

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

    def generate_f2_embed_public(
        self,
        n_tokens,
        vocab_size,
        embed_dim,
        k_bits,
        use_lift=True,
        device=None,
    ):
        """Generate public-table F_2 embedding correlation via online dealer."""
        from prix.step.embedding import b2a_slot_layout
        from prix.step.embedding import embed_pad_bits
        from prix.step.embedding import f2_embed_preproc_bits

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
        oh_bl = v_pad if v_pad < 64 else 64
        m = (k + 1) if lift else 64
        n_words, _ = b2a_slot_layout(k, m)
        n_out = n * d
        r_dt = jnp.uint32 if k <= 32 else jnp.uint64
        _acct_preproc(
            f2_embed_preproc_bits(n, v, d, k, private=False, use_lift=lift)
        )

        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=dev)
        if comm.get().get_rank() == 0:
            local = {}

            def _overlap():
                local["r"] = generate_random_ring_element(
                    (n,), generator=generator, device=dev
                )
                r_b = generate_kbit_random_tensor(
                    (n_out,), bitlength=k, generator=generator, device=dev
                )
                local["r_bit"] = (
                    r_b.astype(jnp.uint32)
                    if k <= 32
                    else jax.lax.bitcast_convert_type(r_b, jnp.uint64)
                )

            rep = cli.request(
                "f2_embed_public",
                dev,
                n,
                v,
                d,
                k,
                lift,
                _overlap_fn=_overlap,
            )
            r = local["r"]
            r_bit = local["r_bit"]
            if lift:
                oh_r, b2a_packed, r_lift, r_lift_msb = rep
            else:
                oh_r, b2a_packed = rep
                r_lift = r_lift_msb = None
        else:
            r = generate_random_ring_element(
                (n,), generator=generator, device=dev
            )
            r_b = generate_kbit_random_tensor(
                (n_out,), bitlength=k, generator=generator, device=dev
            )
            r_bit = (
                r_b.astype(jnp.uint32)
                if k <= 32
                else jax.lax.bitcast_convert_type(r_b, jnp.uint64)
            )
            oh_r = generate_kbit_random_tensor(
                (n, w_v), bitlength=oh_bl, generator=generator, device=dev
            )
            b2a_packed = generate_kbit_random_tensor(
                (n_words, n_out), bitlength=64, generator=generator, device=dev
            )
            if lift:
                r_lift = generate_random_ring_element(
                    (n_out,), generator=generator, device=dev
                )
                r_lift_msb = generate_random_ring_element(
                    (n_out,), generator=generator, device=dev
                )
            else:
                r_lift = r_lift_msb = None

        oh_r = to_jax(oh_r, device=dev, dtype=DATATYPE)
        b2a_packed = to_jax(b2a_packed, device=dev, dtype=DATATYPE)
        r_bit = to_jax(r_bit, device=dev, dtype=r_dt)
        if lift:
            r_lift = to_jax(r_lift, device=dev, dtype=DATATYPE)
            r_lift_msb = to_jax(r_lift_msb, device=dev, dtype=DATATYPE)
        return r, oh_r, r_bit, b2a_packed, r_lift, r_lift_msb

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
        """Generate Step comparison / ARS material via the online dealer."""
        from prix.array import Array
        from prix.step import kernels as step_kernels

        if device is None:
            device = self.device
        n = int(n)
        lay = step_kernels.resolve_layout(
            kind, int(nbits), int(chunk_bits), f2_monos=bool(f2_monos)
        )
        k_masks, _ = step_kernels.mode_k_and_neg(mode)
        m_shape = (n,) if mode in ("cmp", "relu", "ars") else (k_masks, n)
        width = step_kernels.block_width(lay, mode)
        bits = step_kernels.preproc_bits(lay, n, mode)

        _acct_preproc(bits)
        generator = OnlineDealerClient.get().get_generator(device=device)
        r = generate_random_ring_element(
            (n,), generator=generator, device=device
        )
        m = generate_kbit_random_tensor(
            m_shape, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            blk = OnlineDealerClient.get().request(
                "step",
                device,
                (n,),
                kind,
                int(nbits),
                int(chunk_bits),
                str(mode),
                bool(f2_monos),
            )
        else:
            blk = generate_random_ring_element(
                (width, n), generator=generator, device=device
            )
        return (
            Array.from_shares(r, precision=0, device=device),
            Array.from_shares(m, precision=0, device=device, ptype="binary"),
            Array.from_shares(blk, precision=0, device=device),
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
        """Generate weighted-sum Step material via the online dealer."""
        from prix.array import Array
        from prix.step import sum_kernels

        if device is None:
            device = self.device
        n = int(size[0]) if isinstance(size, (tuple, list)) else int(size)
        lay = sum_kernels.resolve_sum_layout(
            int(nbits), int(chunk_bits), kind=kind, mode=str(mode)
        )
        k_masks, _ = sum_kernels.mode_k_and_neg(mode)
        width = sum_kernels.block_width(lay, mode)
        _acct_preproc(sum_kernels.preproc_bits(lay, n, mode))
        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=device)
        packed_n = sum_kernels.rho_packed_len(lay, n)
        if comm.get().get_rank() == 0:
            local = {}

            def _overlap():
                local["r"] = generate_random_ring_element(
                    (n,), generator=generator, device=device
                )
                local["rho"] = generate_random_ring_element(
                    (k_masks, lay.rho_words, packed_n),
                    generator=generator,
                    device=device,
                )

            blk = cli.request(
                "step_sum",
                device,
                (n,),
                kind,
                int(nbits),
                int(chunk_bits),
                str(mode),
                _overlap_fn=_overlap,
            )
            r = local["r"]
            rho = local["rho"]
        else:
            r = generate_random_ring_element(
                (n,), generator=generator, device=device
            )
            rho = generate_random_ring_element(
                (k_masks, lay.rho_words, packed_n),
                generator=generator,
                device=device,
            )
            blk = generate_random_ring_element(
                (width, n), generator=generator, device=device
            )
        return (
            Array.from_shares(r, precision=0, device=device),
            Array.from_shares(rho, precision=0, device=device),
            Array.from_shares(blk, precision=0, device=device),
        )

    def generate_step_tele(self, size, shift, max_chunks=16, device=None):
        """Generate 1-round Telescoping-Step material via online dealer."""
        from prix.array import Array
        from prix.step import tele_kernels

        if device is None:
            device = self.device
        n = int(size[0]) if isinstance(size, (tuple, list)) else int(size)
        lay = tele_kernels.resolve_tele_layout(
            int(shift), max_chunks=int(max_chunks)
        )
        width = lay.width
        _acct_preproc(tele_kernels.preproc_bits(lay, n))
        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=device)
        if comm.get().get_rank() == 0:
            local = {}

            def _overlap():
                local["r"] = generate_random_ring_element(
                    (n,), generator=generator, device=device
                )

            blk = cli.request(
                "step_tele",
                device,
                (n,),
                int(shift),
                int(max_chunks),
                _overlap_fn=_overlap,
            )
            r = local["r"]
        else:
            r = generate_random_ring_element(
                (n,), generator=generator, device=device
            )
            blk = generate_random_ring_element(
                (width, n), generator=generator, device=device
            )
        return (
            Array.from_shares(r, precision=0, device=device),
            Array.from_shares(blk, precision=0, device=device),
        )

    def generate_step_radix4_max(self, shape, nbits, chunk_bits=0, device=None):
        """Generate 3-round Step F2 radix-4 max material via online dealer."""
        from prix.array import Array
        from prix.array import Ptype
        from prix.step import sum_kernels

        if device is None:
            device = self.device
        shape_t = tuple(shape)
        n = int(np.prod(shape_t)) if len(shape_t) > 0 else 1
        lay = sum_kernels.resolve_sum_f2_layout(int(nbits), int(chunk_bits))
        f2_w = sum_kernels.f2_lut_words(lay)
        n6 = 6 * n
        packed_6n = sum_kernels.rho_packed_len(lay, n6)
        _acct_preproc(
            n * (64 * (45 + 6 * (lay.cdf_words + f2_w)) + 6 * lay.r2_bits)
        )
        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=device)
        if comm.get().get_rank() == 0:
            local = {}

            def _overlap():
                local["r_in"] = generate_random_ring_element(
                    (3,) + shape_t, generator=generator, device=device
                )
                local["rho"] = generate_random_ring_element(
                    (1, lay.rho_words, packed_6n),
                    generator=generator,
                    device=device,
                )

            cdf, f2_lut, e7, re7 = cli.request(
                "step_radix4_max",
                device,
                shape_t,
                int(nbits),
                int(chunk_bits),
                _overlap_fn=_overlap,
            )
            r_in = local["r_in"]
            rho = local["rho"]
        else:
            r_in = generate_random_ring_element(
                (3,) + shape_t, generator=generator, device=device
            )
            rho = generate_random_ring_element(
                (1, lay.rho_words, packed_6n),
                generator=generator,
                device=device,
            )
            cdf = generate_random_ring_element(
                (lay.cdf_words, n6), generator=generator, device=device
            )
            f2_lut = generate_random_ring_element(
                (6, f2_w, n), generator=generator, device=device
            )
            e7 = generate_random_ring_element(
                (3, 7, n), generator=generator, device=device
            )
            re7 = generate_random_ring_element(
                (3, 7, n), generator=generator, device=device
            )
        return (
            Array.from_shares(
                r_in, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                rho, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                cdf, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                f2_lut, precision=0, device=device, ptype=Ptype.binary
            ),
            Array.from_shares(
                e7, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                re7, precision=0, device=device, ptype=Ptype.arithmetic
            ),
        )

    def generate_step_radix8_max(self, shape, nbits, chunk_bits=0, device=None):
        """Generate 3-round Step F2 radix-8 max material via online dealer."""
        from prix.array import Array
        from prix.array import Ptype
        from prix.step import sum_kernels

        if device is None:
            device = self.device
        shape_t = tuple(shape)
        n = int(np.prod(shape_t)) if len(shape_t) > 0 else 1
        lay = sum_kernels.resolve_sum_f2_layout(int(nbits), int(chunk_bits))
        f2_w = sum_kernels.f2_lut_words(lay)
        n28 = 28 * n
        packed_28n = sum_kernels.rho_packed_len(lay, n28)
        _acct_preproc(
            n * (64 * (1785 + 28 * (lay.cdf_words + f2_w)) + 28 * lay.r2_bits)
        )
        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=device)
        if comm.get().get_rank() == 0:
            local = {}

            def _overlap():
                local["r_in"] = generate_random_ring_element(
                    (7,) + shape_t, generator=generator, device=device
                )
                local["rho"] = generate_random_ring_element(
                    (1, lay.rho_words, packed_28n),
                    generator=generator,
                    device=device,
                )

            cdf, f2_lut, e127, re127 = cli.request(
                "step_radix8_max",
                device,
                shape_t,
                int(nbits),
                int(chunk_bits),
                _overlap_fn=_overlap,
            )
            r_in = local["r_in"]
            rho = local["rho"]
        else:
            r_in = generate_random_ring_element(
                (7,) + shape_t, generator=generator, device=device
            )
            rho = generate_random_ring_element(
                (1, lay.rho_words, packed_28n),
                generator=generator,
                device=device,
            )
            cdf = generate_random_ring_element(
                (lay.cdf_words, n28), generator=generator, device=device
            )
            f2_lut = generate_random_ring_element(
                (28, f2_w, n), generator=generator, device=device
            )
            e127 = generate_random_ring_element(
                (7, 127, n), generator=generator, device=device
            )
            re127 = generate_random_ring_element(
                (7, 127, n), generator=generator, device=device
            )
        return (
            Array.from_shares(
                r_in, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                rho, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                cdf, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                f2_lut, precision=0, device=device, ptype=Ptype.binary
            ),
            Array.from_shares(
                e127, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                re127, precision=0, device=device, ptype=Ptype.arithmetic
            ),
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
        """Generate 2-round NO-F Step bior LUT material via online dealer."""
        from prix.array import Array
        from prix.array import Ptype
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
        if rs_i > 0:
            preproc_bits += 64 * n_i * (rs_i + 1)
        for lay_b in lays_b:
            width_b = lay_b.cdf_words + k_lut_b * lay_b.lut_words + 3
            preproc_bits += n_i * (64 * width_b + lay_b.r2_bits)
        if lay_cmp is not None:
            width_c = sum_kernels.block_width(lay_cmp, cmp_mode)
            preproc_bits += n_i * (64 * width_c + k_c * lay_cmp.r2_bits)
        _acct_preproc(preproc_bits)

        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=device)
        is_rank0 = comm.get().get_rank() == 0
        if is_rank0:
            local = {}

            def _overlap():
                local["r"] = generate_random_ring_element(
                    (n_i,), generator=generator, device=device
                )
                local["u_pqr_all"] = (
                    generate_random_ring_element(
                        (n_act, 3, n_i), generator=generator, device=device
                    )
                    if n_act > 0
                    else jnp.zeros((0, 3, n_i), dtype=DATATYPE)
                )
                rho_b_list = []
                for lay_b in lays_b:
                    packed_n = sum_kernels.rho_packed_len(lay_b, n_i)
                    rho_b_list.append(
                        Array.from_shares(
                            generate_random_ring_element(
                                (1, lay_b.rho_words, packed_n),
                                generator=generator,
                                device=device,
                            ),
                            precision=0,
                            device=device,
                            ptype=Ptype.arithmetic,
                        )
                    )
                local["rho_b_list"] = rho_b_list
                cmp_rho = None
                if lay_cmp is not None:
                    packed_nc = sum_kernels.rho_packed_len(lay_cmp, n_i)
                    cmp_rho = Array.from_shares(
                        generate_random_ring_element(
                            (k_c, lay_cmp.rho_words, packed_nc),
                            generator=generator,
                            device=device,
                        ),
                        precision=0,
                        device=device,
                        ptype=Ptype.arithmetic,
                    )
                local["cmp_rho"] = cmp_rho

            if rs_i > 0:
                e_all, bb_list_raw, cmp_blk_raw, tele_raw = cli.request(
                    "step_bior2r",
                    device,
                    n_i,
                    jd,
                    s_sz,
                    c_nb,
                    k_c,
                    cb,
                    rs_i,
                    _overlap_fn=_overlap,
                )
            else:
                e_all, bb_list_raw, cmp_blk_raw = cli.request(
                    "step_bior2r",
                    device,
                    n_i,
                    jd,
                    s_sz,
                    c_nb,
                    k_c,
                    cb,
                    _overlap_fn=_overlap,
                )
                tele_raw = None
            r = local["r"]
            u_pqr_all = local["u_pqr_all"]
            rho_b_list = local["rho_b_list"]
            cmp_rho = local["cmp_rho"]
        else:
            r = generate_random_ring_element(
                (n_i,), generator=generator, device=device
            )
            e_all = generate_random_ring_element(
                (k_wins, n_i, s_sz), generator=generator, device=device
            )
            u_pqr_all = (
                generate_random_ring_element(
                    (n_act, 3, n_i), generator=generator, device=device
                )
                if n_act > 0
                else jnp.zeros((0, 3, n_i), dtype=DATATYPE)
            )
            rho_b_list = []
            bb_list_raw = []
            for lay_b in lays_b:
                width_b = lay_b.cdf_words + k_lut_b * lay_b.lut_words + 3
                packed_n = sum_kernels.rho_packed_len(lay_b, n_i)
                rho_b_list.append(
                    Array.from_shares(
                        generate_random_ring_element(
                            (1, lay_b.rho_words, packed_n),
                            generator=generator,
                            device=device,
                        ),
                        precision=0,
                        device=device,
                        ptype=Ptype.arithmetic,
                    )
                )
                bb_list_raw.append(
                    generate_random_ring_element(
                        (width_b, n_i), generator=generator, device=device
                    )
                )
            cmp_rho = None
            cmp_blk_raw = None
            if lay_cmp is not None:
                width_c = sum_kernels.block_width(lay_cmp, cmp_mode)
                packed_nc = sum_kernels.rho_packed_len(lay_cmp, n_i)
                cmp_rho = Array.from_shares(
                    generate_random_ring_element(
                        (k_c, lay_cmp.rho_words, packed_nc),
                        generator=generator,
                        device=device,
                    ),
                    precision=0,
                    device=device,
                    ptype=Ptype.arithmetic,
                )
                cmp_blk_raw = generate_random_ring_element(
                    (width_c, n_i), generator=generator, device=device
                )
            tele_raw = (
                generate_random_ring_element(
                    (rs_i + 1, n_i), generator=generator, device=device
                )
                if rs_i > 0
                else None
            )

        out = (
            Array.from_shares(
                r, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                e_all, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                u_pqr_all, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            tuple(rho_b_list),
            tuple(
                Array.from_shares(
                    bb, precision=0, device=device, ptype=Ptype.arithmetic
                )
                for bb in bb_list_raw
            ),
            cmp_rho,
            (
                Array.from_shares(
                    cmp_blk_raw,
                    precision=0,
                    device=device,
                    ptype=Ptype.arithmetic,
                )
                if cmp_blk_raw is not None
                else None
            ),
        )
        if rs_i > 0:
            return (
                *out,
                Array.from_shares(
                    tele_raw, precision=0, device=device, ptype=Ptype.arithmetic
                ),
            )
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
        """Generate 2-round step_prob Y0 gate correlation material."""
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

        extra_w = 2 if s_in_i > 0 else 0
        _acct_preproc(
            n_i
            * (
                64 * (1 + s_sz + n_u + width_c + extra_w)
                + k_c * lay_cmp.r2_bits
            )
        )

        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=device)
        is_rank0 = comm.get().get_rank() == 0
        r_mask = None
        b_wrap = None
        if is_rank0:
            local = {}

            def _overlap():
                local["u_mask"] = generate_random_ring_element(
                    (n_u, n_i), generator=generator, device=device
                )
                local["cmp_rho"] = generate_random_ring_element(
                    (k_c, lay_cmp.rho_words, packed_n),
                    generator=generator,
                    device=device,
                )
                if s_in_i == 0:
                    local["r"] = generate_random_ring_element(
                        (n_i,), generator=generator, device=device
                    )

            reply = cli.request(
                "step_y0_gate",
                device,
                n_i,
                s_sz,
                j_i,
                c_nb,
                k_c,
                s_in_i,
                wx,
                cb,
                _overlap_fn=_overlap,
            )
            u_mask = local["u_mask"]
            cmp_rho = local["cmp_rho"]
            if s_in_i == 0:
                r = local["r"]
                e_mat, cmp_blk = reply
            else:
                e_mat, cmp_blk, r, r_mask, b_wrap = reply
        else:
            u_mask = generate_random_ring_element(
                (n_u, n_i), generator=generator, device=device
            )
            cmp_rho = generate_random_ring_element(
                (k_c, lay_cmp.rho_words, packed_n),
                generator=generator,
                device=device,
            )
            if s_in_i == 0:
                r = generate_random_ring_element(
                    (n_i,), generator=generator, device=device
                )
                e_mat = generate_random_ring_element(
                    (n_i, s_sz), generator=generator, device=device
                )
                cmp_blk = generate_random_ring_element(
                    (width_c, n_i), generator=generator, device=device
                )
            else:
                e_mat = generate_random_ring_element(
                    (n_i, s_sz), generator=generator, device=device
                )
                cmp_blk = generate_random_ring_element(
                    (width_c, n_i), generator=generator, device=device
                )
                r = generate_random_ring_element(
                    (n_i,), generator=generator, device=device
                )
                r_mask = generate_random_ring_element(
                    (n_i,), generator=generator, device=device
                )
                b_wrap = generate_random_ring_element(
                    (n_i,), generator=generator, device=device
                )

        return (
            Array.from_shares(
                r, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                e_mat, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                u_mask, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                cmp_rho, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                cmp_blk, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            (
                Array.from_shares(
                    r_mask, precision=0, device=device, ptype=Ptype.arithmetic
                )
                if r_mask is not None
                else None
            ),
            (
                Array.from_shares(
                    b_wrap, precision=0, device=device, ptype=Ptype.arithmetic
                )
                if b_wrap is not None
                else None
            ),
        )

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
        """Generate multi-window 2-round step_prob Y0 gate material."""
        from prix.array import Array
        from prix.array import Ptype
        from prix.step import sum_kernels

        if device is None:
            device = self.device
        n_i = int(n)
        s_sz = int(lut_size)
        jd_t = tuple(int(j) for j in j_depths)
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

        _acct_preproc(
            n_i
            * (64 * (1 + k_wins * (s_sz + 2) + width_c) + k_c * lay_cmp.r2_bits)
        )

        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=device)
        is_rank0 = comm.get().get_rank() == 0
        if is_rank0:
            local = {}

            def _overlap():
                local["u_mask"] = generate_random_ring_element(
                    (k_wins, 2, n_i), generator=generator, device=device
                )
                local["cmp_rho"] = generate_random_ring_element(
                    (k_c, lay_cmp.rho_words, packed_n),
                    generator=generator,
                    device=device,
                )
                if s_in_i == 0:
                    local["r"] = generate_random_ring_element(
                        (n_i,), generator=generator, device=device
                    )

            reply = cli.request(
                "step_y0_multi_gate",
                device,
                n_i,
                s_sz,
                jd_t,
                c_nb,
                k_c,
                sat,
                s_in_i,
                cb,
                _overlap_fn=_overlap,
            )
            u_mask = local["u_mask"]
            cmp_rho = local["cmp_rho"]
            if s_in_i == 0:
                r = local["r"]
                r_mask = None
                e_all, cmp_blk = reply
            else:
                r = None
                e_all, cmp_blk, r_mask = reply
        else:
            u_mask = generate_random_ring_element(
                (k_wins, 2, n_i), generator=generator, device=device
            )
            cmp_rho = generate_random_ring_element(
                (k_c, lay_cmp.rho_words, packed_n),
                generator=generator,
                device=device,
            )
            if s_in_i == 0:
                r = generate_random_ring_element(
                    (n_i,), generator=generator, device=device
                )
                r_mask = None
                e_all = generate_random_ring_element(
                    (k_wins, n_i, s_sz), generator=generator, device=device
                )
                cmp_blk = generate_random_ring_element(
                    (width_c, n_i), generator=generator, device=device
                )
            else:
                r = None
                e_all = generate_random_ring_element(
                    (k_wins, n_i, s_sz), generator=generator, device=device
                )
                cmp_blk = generate_random_ring_element(
                    (width_c, n_i), generator=generator, device=device
                )
                r_mask = generate_random_ring_element(
                    (n_i,), generator=generator, device=device
                )

        return (
            (
                Array.from_shares(
                    r, precision=0, device=device, ptype=Ptype.arithmetic
                )
                if r is not None
                else None
            ),
            Array.from_shares(
                e_all, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                u_mask, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                cmp_rho, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                cmp_blk, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            (
                Array.from_shares(
                    r_mask, precision=0, device=device, ptype=Ptype.arithmetic
                )
                if r_mask is not None
                else None
            ),
        )

    def generate_step_spline_f2(
        self, n, cmp_nbits, k_thresh, max_chunk_bits=0, device=None
    ):
        """Generate 3r exact F2-Step Spline material via online dealer."""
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
        _acct_preproc(
            n_i
            * (64 * (1 + lay.cdf_words + n_f2w + 2 * k_t) + k_t * lay.r2_bits)
        )

        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=device)
        if comm.get().get_rank() == 0:
            local = {}

            def _overlap():
                local["r"] = generate_random_ring_element(
                    (n_i,), generator=generator, device=device
                )
                local["rho"] = generate_random_ring_element(
                    (k_t, lay.rho_words, packed_n),
                    generator=generator,
                    device=device,
                )

            cdf_sh, f2_sh, m_sh, rm_sh = cli.request(
                "step_spline_f2",
                device,
                n_i,
                c_nb,
                k_t,
                mcb,
                _overlap_fn=_overlap,
            )
            r_sh = local["r"]
            rho_sh = local["rho"]
        else:
            r_sh = generate_random_ring_element(
                (n_i,), generator=generator, device=device
            )
            rho_sh = generate_random_ring_element(
                (k_t, lay.rho_words, packed_n),
                generator=generator,
                device=device,
            )
            cdf_sh = generate_random_ring_element(
                (lay.cdf_words, n_i), generator=generator, device=device
            )
            f2_sh = generate_random_ring_element(
                (n_f2w, n_i), generator=generator, device=device
            )
            m_sh = generate_random_ring_element(
                (k_t, n_i), generator=generator, device=device
            )
            rm_sh = generate_random_ring_element(
                (k_t, n_i), generator=generator, device=device
            )

        return (
            Array.from_shares(
                r_sh, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                cdf_sh, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                rho_sh, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                f2_sh, precision=0, device=device, ptype=Ptype.binary
            ),
            Array.from_shares(
                m_sh, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                rm_sh, precision=0, device=device, ptype=Ptype.arithmetic
            ),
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
        """Generate 2r prob Ring Step Spline material via online dealer."""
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
        extra_w = 2 if s_in_i > 0 else 0
        _acct_preproc(n_i * (64 * (1 + width_c + extra_w) + k_t * lay.r2_bits))

        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=device)
        r_mask = None
        b_wrap = None
        if comm.get().get_rank() == 0:
            local = {}

            def _overlap():
                local["rho"] = generate_random_ring_element(
                    (k_t, lay.rho_words, packed_n),
                    generator=generator,
                    device=device,
                )
                if s_in_i == 0:
                    local["r"] = generate_random_ring_element(
                        (n_i,), generator=generator, device=device
                    )

            reply = cli.request(
                "step_spline_2r",
                device,
                n_i,
                c_nb,
                sh_i,
                k_t,
                s_in_i,
                mcb,
                _overlap_fn=_overlap,
            )
            rho_sh = local["rho"]
            if s_in_i == 0:
                r_sh = local["r"]
                blk_sh = reply
            else:
                blk_sh, r_sh, r_mask, b_wrap = reply
        else:
            rho_sh = generate_random_ring_element(
                (k_t, lay.rho_words, packed_n),
                generator=generator,
                device=device,
            )
            if s_in_i == 0:
                r_sh = generate_random_ring_element(
                    (n_i,), generator=generator, device=device
                )
                blk_sh = generate_random_ring_element(
                    (width_c, n_i), generator=generator, device=device
                )
            else:
                blk_sh = generate_random_ring_element(
                    (width_c, n_i), generator=generator, device=device
                )
                r_sh = generate_random_ring_element(
                    (n_i,), generator=generator, device=device
                )
                r_mask = generate_random_ring_element(
                    (n_i,), generator=generator, device=device
                )
                b_wrap = generate_random_ring_element(
                    (n_i,), generator=generator, device=device
                )

        return (
            Array.from_shares(
                r_sh, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                rho_sh, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            Array.from_shares(
                blk_sh, precision=0, device=device, ptype=Ptype.arithmetic
            ),
            (
                Array.from_shares(
                    r_mask, precision=0, device=device, ptype=Ptype.arithmetic
                )
                if r_mask is not None
                else None
            ),
            (
                Array.from_shares(
                    b_wrap, precision=0, device=device, ptype=Ptype.arithmetic
                )
                if b_wrap is not None
                else None
            ),
        )

    def prob_trunc_rng(self, size, l_bits, m, device=None):
        """Generate probabilistic truncation masks via the online dealer."""
        from prix.array import Array

        if device is None:
            device = self.device
        shape = tuple(size)
        _acct_preproc((int(l_bits) + 1) * int(np.prod(shape)))
        generator = OnlineDealerClient.get().get_generator(device=device)

        if comm.get().get_rank() == 0:
            r, r_p, b = OnlineDealerClient.get().request(
                "prob_trunc", device, shape, int(l_bits), int(m)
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
            from prix.distributed.pipeline import no_pipeline_yield

            with no_pipeline_yield():
                ent["delta"] = comm.get().all_reduce(base.share - b, op="sum")
            ent["share"] = base.share
        return ent["delta"]

    def _weight_xor_setup(self, wid, k_bits, w_src, device):
        """Open ``xor_delta = E_bits ^ B_xor`` once per `(wid, k)`."""
        from prix.communicator.bits import reveal_packed_row_bits
        from prix.distributed.pipeline import no_pipeline_yield
        from prix.step.embedding import encode_embed_kbits

        k_i = int(k_bits)
        ent = _weight_entry(wid)
        if k_i in ent["xor_delta"]:
            return ent["xor_delta"][k_i], ent["xor_e_share"][k_i]
        base = ent["base"]
        w_dev = (
            device
            if (device is not None and not isinstance(device, (tuple, list)))
            else getattr(base, "device", None)
        )
        rep_dev = replicated_device(w_dev)
        out_dt = jnp.uint32 if k_i <= 32 else jnp.uint64
        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=w_dev)
        b_xor_sh = generate_kbit_random_tensor(
            tuple(base.share.shape),
            bitlength=k_i,
            generator=generator,
            device=rep_dev,
        )
        b_xor_u = (
            b_xor_sh.astype(jnp.uint32)
            if k_i <= 32
            else jax.lax.bitcast_convert_type(b_xor_sh, jnp.uint64)
        )
        if comm.get().get_rank() == 0:
            cli.request(
                "weight_xor_mask", None, wid, tuple(base.share.shape), k_i
            )
        if comm.get().get_rank() == int(w_src or 0):
            e_bits = to_jax(
                encode_embed_kbits(base._plain_encoded, k_i),
                device=rep_dev,
                dtype=out_dt,
            )
            msg = e_bits ^ b_xor_u
        else:
            msg = b_xor_u
        with no_pipeline_yield():
            xor_delta = reveal_packed_row_bits(msg, k_i, out_u32=(k_i <= 32))
        ent["xor_delta"][k_i] = xor_delta
        ent["xor_e_share"][k_i] = (
            (xor_delta ^ b_xor_u) if comm.get().get_rank() == 0 else b_xor_u
        )
        ent["xor_share"] = base.share
        return ent["xor_delta"][k_i], ent["xor_e_share"][k_i]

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
        """Generate masked static-weight F_2 correlation via dealer."""
        from prix.step.embedding import b2a_slot_layout
        from prix.step.embedding import embed_pad_bits
        from prix.step.embedding import f2_embed_preproc_bits
        from prix.step.embedding import f2_xor_dot

        if _wview is None:
            raise RuntimeError(
                "online dealer static-weight F_2 embeddings need _wview"
            )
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
        oh_bl = v_pad if v_pad < 64 else 64
        m = (k + 1) if lift else 64
        n_words, _ = b2a_slot_layout(k, m)
        n_out = n * d
        c_dt = jnp.uint32 if k <= 32 else jnp.uint64
        tail_bits = v & 63
        tail_mask = jnp.uint64((1 << tail_bits) - 1) if tail_bits else None

        wid, chain = _wview
        w_src_i = int(_w_src or 0)
        xor_delta_view = resolve_wview(
            wid,
            chain,
            lambda w: self._weight_xor_setup(w, k, w_src_i, dev)[0],
        )
        xor_delta_view = to_jax(xor_delta_view, device=dev, dtype=c_dt)
        _acct_preproc(
            f2_embed_preproc_bits(n, v, d, k, private=True, use_lift=lift)
        )

        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=dev)

        def _draw_a():
            a_raw = generate_kbit_random_tensor(
                (n, w_v_act), bitlength=64, generator=generator, device=dev
            )
            if tail_mask is not None and n > 0:
                a_u = jax.lax.bitcast_convert_type(a_raw, jnp.uint64)
                a_u = a_u.at[:, -1].set(a_u[:, -1] & tail_mask)
                return jax.lax.bitcast_convert_type(a_u, DATATYPE)
            return a_raw

        if comm.get().get_rank() == 0:
            local = {}

            def _overlap():
                local["r"] = generate_random_ring_element(
                    (n,), generator=generator, device=dev
                )
                a_v = _draw_a()
                local["a"] = a_v
                local["a_delta"] = f2_xor_dot(a_v, xor_delta_view, v, k)

            rep = cli.request(
                "f2_embed_private",
                dev,
                n,
                v,
                d,
                k,
                lift,
                wid,
                chain,
                _overlap_fn=_overlap,
            )
            r = local["r"]
            a_bits = local["a"]
            if lift:
                oh_r, c_0, b2a_packed, r_lift, r_lift_msb = rep
            else:
                oh_r, c_0, b2a_packed = rep
                r_lift = r_lift_msb = None
            c_xor_rbit = to_jax(c_0, device=dev, dtype=c_dt) ^ local["a_delta"]
        else:
            r = generate_random_ring_element(
                (n,), generator=generator, device=dev
            )
            a_bits = _draw_a()
            oh_r = generate_kbit_random_tensor(
                (n, w_v), bitlength=oh_bl, generator=generator, device=dev
            )
            c_raw = generate_kbit_random_tensor(
                (n, d), bitlength=k, generator=generator, device=dev
            )
            c_base = (
                c_raw.astype(jnp.uint32)
                if k <= 32
                else jax.lax.bitcast_convert_type(c_raw, jnp.uint64)
            )
            b2a_packed = generate_kbit_random_tensor(
                (n_words, n_out), bitlength=64, generator=generator, device=dev
            )
            if lift:
                r_lift = generate_random_ring_element(
                    (n_out,), generator=generator, device=dev
                )
                r_lift_msb = generate_random_ring_element(
                    (n_out,), generator=generator, device=dev
                )
            else:
                r_lift = r_lift_msb = None
            a_delta = f2_xor_dot(a_bits, xor_delta_view, v, k)
            c_xor_rbit = c_base ^ a_delta

        oh_r = to_jax(oh_r, device=dev, dtype=DATATYPE)
        b2a_packed = to_jax(b2a_packed, device=dev, dtype=DATATYPE)
        if lift:
            r_lift = to_jax(r_lift, device=dev, dtype=DATATYPE)
            r_lift_msb = to_jax(r_lift_msb, device=dev, dtype=DATATYPE)
        return r, oh_r, a_bits, c_xor_rbit, b2a_packed, r_lift, r_lift_msb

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
        cli = OnlineDealerClient.get()
        generator_a = cli.get_generator(device=dev_a)
        s0 = tuple(size0)
        if comm.get().get_rank() == 0:
            local = {}

            def _overlap():
                a_val = generate_random_ring_element(
                    s0, generator=generator_a, device=dev_a
                )
                local["a"] = a_val
                local["a_delta"] = _eval_ring_op(
                    op, a_val, delta_view, *args, **kwargs
                )

            c = cli.request(
                "masked_linear",
                dev_c,
                s0,
                op,
                wid,
                chain,
                *args,
                _overlap_fn=_overlap,
                **kwargs,
            )
            a = local["a"]
            _acct_preproc(64 * (int(np.prod(s0)) + int(np.prod(c.shape))))
            c = c + local["a_delta"]
        else:
            a = generate_random_ring_element(
                s0, generator=generator_a, device=dev_a
            )
            generator_c = (
                cli.get_generator(device=dev_c)
                if dev_c != dev_a
                else generator_a
            )
            d_shape = tuple(delta_view.shape)
            if op == "mul":
                c_shape = jnp.broadcast_shapes(s0, d_shape)
            elif op == "matmul" and len(s0) >= 2 and len(d_shape) >= 2:
                c_shape = (
                    *jnp.broadcast_shapes(s0[:-2], d_shape[:-2]),
                    s0[-2],
                    d_shape[-1],
                )
            else:
                c_shape = jax.eval_shape(
                    lambda a_s, b_s: _eval_ring_op(
                        op, a_s, b_s, *args, **kwargs
                    ),
                    jax.ShapeDtypeStruct(s0, DATATYPE),
                    jax.ShapeDtypeStruct(d_shape, DATATYPE),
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

    def generate_square_and_linear_mul(
        self,
        size0,
        size1,
        device=None,
        _w_plain=None,
        _wview=None,
        **kwargs,
    ):
        """Generate `(r, r^2, r * W)` via online dealer, sharing mask `r`."""
        from prix.array import Array

        if _wview is None:
            raise RuntimeError(
                "online dealer static-weight triples need a weight view "
                "(_wview); use generate_square_and_mul"
            )
        if device is None:
            device = self.device
        dev_b = kwargs.pop("_dev_b", None)
        kwargs.pop("_w_src", None)
        if isinstance(device, (tuple, list)):
            dev_a = device[0] if len(device) > 0 else None
            dev_c = device[1] if len(device) > 1 else dev_a
        else:
            dev_a = dev_c = device
        wid, chain = _wview
        delta_view = resolve_wview(
            wid, chain, lambda w: self._weight_delta(w, dev_b)
        )
        s0 = tuple(size0)
        d_shape = tuple(delta_view.shape)
        c_shape = jnp.broadcast_shapes(s0, d_shape)
        cli = OnlineDealerClient.get()
        generator = cli.get_generator(device=dev_a)
        if comm.get().get_rank() == 0:
            local = {}

            def _overlap():
                r_val = generate_random_ring_element(
                    s0, generator=generator, device=dev_a
                )
                local["r"] = r_val
                local["r_delta"] = r_val * delta_view

            r2, c = cli.request(
                "square_and_masked_linear",
                dev_c,
                s0,
                wid,
                chain,
                _overlap_fn=_overlap,
            )
            r = local["r"]
            r_delta = local["r_delta"]
            r2 = to_jax(r2, device=dev_a, dtype=DATATYPE)
            c = to_jax(c, device=dev_c, dtype=DATATYPE)
        else:
            r = generate_random_ring_element(
                s0, generator=generator, device=dev_a
            )
            r2 = generate_random_ring_element(
                s0, generator=generator, device=dev_a
            )
            c = generate_random_ring_element(
                c_shape, generator=generator, device=dev_c
            )
            r_delta = r * delta_view
        _acct_preproc(64 * (2 * int(np.prod(s0)) + int(np.prod(c_shape))))
        c = c + r_delta
        return (
            Array.from_shares(r, precision=0, device=dev_a),
            Array.from_shares(r2, precision=0, device=dev_a),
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
        from prix.fss import wave_full

        if device is None:
            device = self.device
        generator = OnlineDealerClient.get().get_generator()
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        k = 2 + wave_full.wave_full_tuple_rows(bool(linear))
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

    class _Client:
        def __init__(self, device=None):
            self.dealer_group = comm.get().dealer_group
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

        def send_request(self, func_name, device, *args, **kwargs):
            """Send async RPC request from party 0 to `OnlineDealerServer`."""
            from prix.dealer.online_server import OnlineDealerServer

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
            finally:
                comm.get().set_verbosity(old_v)
            return device

        def recv_reply(self, device):
            """Receive the pending reply from `OnlineDealerServer`."""
            dealer_rank = comm.get().get_dealer_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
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
                is_named = isinstance(dev, jax.sharding.NamedSharding)

                def _place_if_needed(a):
                    if not hasattr(a, "shape"):
                        return a
                    if (
                        isinstance(a, jax.Array)
                        and not is_named
                        and a.devices() == {dev}
                    ):
                        return a
                    return jax.device_put(a, adapt_sharding(dev, np.shape(a)))

                result = jax.tree_util.tree_map(_place_if_needed, result)
            return result

        def request(self, func_name, device, *args, _overlap_fn=None, **kwargs):
            """Send one RPC request from party 0 to `OnlineDealerServer`."""
            dev = self.send_request(func_name, device, *args, **kwargs)
            if _overlap_fn is not None:
                try:
                    _overlap_fn()
                except BaseException:
                    try:
                        self.recv_reply(dev)
                    except Exception:
                        pass
                    raise
            return self.recv_reply(dev)

    _tls = PartyLocal()

    @staticmethod
    def _get_inst():
        return getattr(OnlineDealerClient._tls, "instance", None)

    @staticmethod
    def _set_inst(inst):
        OnlineDealerClient._tls.instance = inst

    @staticmethod
    def _init(device=None):
        if OnlineDealerClient._get_inst() is None:
            OnlineDealerClient._set_inst(OnlineDealerClient._Client(device))

    @staticmethod
    def _reset():
        """Discard an inherited singleton instance in a child process."""
        OnlineDealerClient._set_inst(None)

    @staticmethod
    def uninit():
        """Terminate the singleton client and notify `OnlineDealerServer`."""
        if OnlineDealerClient._get_inst() is not None and comm.is_initialized():
            if comm.get().get_rank() == 0:
                try:
                    comm.get().send_obj(
                        "terminate", comm.get().get_dealer_rank()
                    )
                except Exception:
                    pass
        OnlineDealerClient._set_inst(None)

    @staticmethod
    def get():
        """Return the active singleton `_Client` instance."""
        inst = OnlineDealerClient._get_inst()
        if inst is None:
            raise RuntimeError("OnlineDealerClient is not initialized")
        return inst
