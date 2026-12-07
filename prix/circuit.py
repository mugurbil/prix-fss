#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Binary arithmetic and Set-Propagate-Kill (SPK) tree circuits."""

import functools
import math

import jax
import jax.numpy as jnp

from prix.encoder import DATATYPE

__BITS = 64
__LOG_BITS = int(math.log2(__BITS))


_SPK_MASKS = (
    6148914691236517205,
    2459565876494606882,
    578721382704613384,
    36029346783166592,
    140737488388096,
    2147483648,
)
_SPK_OUT_MASKS = (
    -6148914691236517206,
    -3689348814741910324,
    -1085102592571150096,
    -71777214294589696,
    -281470681808896,
    -4294967296,
)
_SPK_NOT_OUT_MASKS = (
    6148914691236517205,
    3689348814741910323,
    1085102592571150095,
    71777214294589695,
    281470681808895,
    4294967295,
)
_SPK_MULTIPLIERS = (2, 6, 30, 510, 131070, 8589934590)


@functools.cache
def _spk_circuit_constants():
    """Generate the masks and multipliers used by `_spk_circuit`."""
    masks = jnp.array(_SPK_MASKS, dtype=DATATYPE)
    multipliers = jnp.array(_SPK_MULTIPLIERS, dtype=DATATYPE)
    out_masks = masks * multipliers
    return masks, out_masks, multipliers


@jax.jit
def _spk_pre_and_mask(
    sp_share, a_share, b_share, in_mask, out_mask, multiplier
):
    p0_share = sp_share[1] & out_mask
    s1p1_share = (sp_share & in_mask) * multiplier
    e_share = p0_share ^ a_share
    f_share = s1p1_share ^ b_share
    return jnp.concatenate([e_share[None], f_share], axis=0)


@jax.jit
def _spk_round0_pre(s_share, p_share, a_all, b_all):
    sp_share = jnp.stack([s_share, p_share], axis=0)
    in_mask = jnp.int64(_SPK_MASKS[0])
    out_mask = jnp.int64(_SPK_OUT_MASKS[0])
    multiplier = jnp.int64(_SPK_MULTIPLIERS[0])
    p0_share = p_share & out_mask
    s1p1_share = (sp_share & in_mask) * multiplier
    e_share = p0_share ^ a_all[0]
    f_share = s1p1_share ^ b_all[0]
    return sp_share, jnp.concatenate([e_share[None], f_share], axis=0)


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def _a2b_post_and_spk_round0_pre(
    x_share, c0_share, ed, a0_share, b0_share, a_all, b_all, is_rank0: bool
):
    eps = ed[0]
    delta = ed[1]
    b0_eff = (b0_share ^ delta) if is_rank0 else b0_share
    s_share = c0_share ^ (b0_eff & eps) ^ (a0_share & delta)
    sp_share = jnp.stack([s_share, x_share], axis=0)
    in_mask = jnp.int64(_SPK_MASKS[0])
    out_mask = jnp.int64(_SPK_OUT_MASKS[0])
    multiplier = jnp.int64(_SPK_MULTIPLIERS[0])
    p0_share = x_share & out_mask
    s1p1_share = (sp_share & in_mask) * multiplier
    e_share = p0_share ^ a_all[0]
    f_share = s1p1_share ^ b_all[0]
    return sp_share, jnp.concatenate([e_share[None], f_share], axis=0)


@functools.partial(jax.jit, static_argnames=("i", "is_rank0"))
def _spk_step_fused(
    sp_share, ef_prev, a_all, b_all, c_all, i: int, is_rank0: bool
):
    eps = ef_prev[0]
    delta = ef_prev[1:]
    a_prev = a_all[i]
    b_prev = b_all[i]
    c_prev = c_all[i]
    b_eff = (b_prev ^ delta) if is_rank0 else b_prev
    update_share = c_prev ^ (b_eff & eps) ^ (a_prev & delta)
    not_out_mask = jnp.int64(_SPK_NOT_OUT_MASKS[i])
    s_new = sp_share[0] ^ update_share[0]
    p_new = (sp_share[1] & not_out_mask) ^ update_share[1]
    sp_new = jnp.stack([s_new, p_new], axis=0)

    in_mask_next = jnp.int64(_SPK_MASKS[i + 1])
    out_mask_next = jnp.int64(_SPK_OUT_MASKS[i + 1])
    mult_next = jnp.int64(_SPK_MULTIPLIERS[i + 1])
    p0_share = p_new & out_mask_next
    s1p1_share = (sp_new & in_mask_next) * mult_next
    e_next = p0_share ^ a_all[i + 1]
    f_next = s1p1_share ^ b_all[i + 1]
    ef_next = jnp.concatenate([e_next[None], f_next], axis=0)
    return sp_new, ef_next


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def _spk_round_last_post(
    sp_share, ef_last, a_all, b_all, c_all, is_rank0: bool
):
    i = __LOG_BITS - 1
    eps = ef_last[0]
    delta = ef_last[1:]
    a_prev = a_all[i]
    b_prev = b_all[i]
    c_prev = c_all[i]
    b_eff = (b_prev ^ delta) if is_rank0 else b_prev
    update_share = c_prev ^ (b_eff & eps) ^ (a_prev & delta)
    not_out_mask = jnp.int64(_SPK_NOT_OUT_MASKS[i])
    s_new = sp_share[0] ^ update_share[0]
    p_new = (sp_share[1] & not_out_mask) ^ update_share[1]
    return s_new, p_new


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def _spk_round_last_and_ltz_b2a_pre(
    sp_share, x_share, ef_last, a_all, b_all, c_all, rB_share, is_rank0: bool
):
    i = __LOG_BITS - 1
    eps = ef_last[0]
    delta = ef_last[1:]
    a_prev = a_all[i]
    b_prev = b_all[i][0]
    c_prev = c_all[i][0]
    b_eff = (b_prev ^ delta[0]) if is_rank0 else b_prev
    update_s = c_prev ^ (b_eff & eps) ^ (a_prev & delta[0])
    s_new = sp_share[0] ^ update_s
    bin_share = x_share ^ (s_new << jnp.int64(1))
    msb_share = (bin_share >> jnp.int64(63)) & jnp.int64(1)
    return msb_share ^ rB_share


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def _spk_combine_and_post(
    sp_share, c_share, ef, a_share, b_share, out_mask, is_rank0
):
    eps = ef[0]
    delta = ef[1:]
    b_eff = (b_share ^ delta) if is_rank0 else b_share
    update_share = c_share ^ (b_eff & eps) ^ (a_share & delta)
    not_out_mask = out_mask ^ jnp.int64(-1)
    s_new = sp_share[0] ^ update_share[0]
    p_new = (sp_share[1] & not_out_mask) ^ update_share[1]
    return jnp.stack([s_new, p_new], axis=0)


def _spk_circuit(S, P):
    """Compute the Set-Propagate-Kill Tree circuit for a set (S, P).

    K is implied by S, P since (SPK) is one-hot. See section 6.3 of Damgard et
    al., "Unconditionally Secure Constant-Rounds Multi-Party Computation for
    Equality, Comparison, Bits and Exponentiation".
    """
    from prix.array import SENTINEL
    from prix.array import Array
    from prix.array import Ptype
    import prix.communicator as comm
    from prix.dealer import get_dealer

    dealer = get_dealer()
    s_shape = S.size()
    is_rank0 = comm.get().get_rank() == 0

    import numpy as np

    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        if hasattr(dealer, "generate_spk_triples"):
            dealer.generate_spk_triples(
                s_shape, k_rounds=__LOG_BITS, device=S.device
            )
            for _ in range(__LOG_BITS):
                comm.get().all_reduce(
                    _MetaShare((3,) + s_shape, np.int64), op="bxor"
                )
        else:
            sp_shape = (2,) + s_shape
            for _ in range(__LOG_BITS):
                dealer.generate_binary_triple(
                    s_shape, sp_shape, device=S.device
                )
                comm.get().all_reduce(
                    _MetaShare((3,) + s_shape, np.int64), op="bxor"
                )
        s_out = Array(
            src=SENTINEL, precision=0, device=S.device, ptype=Ptype.binary
        )
        s_out.share = _MetaShare(s_shape, np.int64)
        p_out = Array(
            src=SENTINEL, precision=0, device=S.device, ptype=Ptype.binary
        )
        p_out.share = _MetaShare(s_shape, np.int64)
        return s_out, p_out

    if hasattr(dealer, "generate_spk_triples"):
        a_all, b_all, c_all = dealer.generate_spk_triples(
            s_shape, k_rounds=__LOG_BITS, device=S.device
        )
        sp_share, ef_share = _spk_round0_pre(S.share, P.share, a_all, b_all)
        for i in range(__LOG_BITS - 1):
            ef = comm.get().all_reduce(ef_share, op="bxor")
            sp_share, ef_share = _spk_step_fused(
                sp_share, ef, a_all, b_all, c_all, i, is_rank0
            )
        ef_last = comm.get().all_reduce(ef_share, op="bxor")
        s_out_share, p_out_share = _spk_round_last_post(
            sp_share, ef_last, a_all, b_all, c_all, is_rank0
        )
    else:
        masks, out_masks, multipliers = _spk_circuit_constants()
        sp_share = jnp.stack([S.share, P.share], axis=0)
        sp_shape = (2,) + s_shape
        for i in range(__LOG_BITS):
            a, b, c = dealer.generate_binary_triple(
                s_shape, sp_shape, device=S.device
            )
            ef_share = _spk_pre_and_mask(
                sp_share,
                a.share,
                b.share,
                masks[i],
                out_masks[i],
                multipliers[i],
            )
            ef = comm.get().all_reduce(ef_share, op="bxor")
            sp_share = _spk_combine_and_post(
                sp_share, c.share, ef, a.share, b.share, out_masks[i], is_rank0
            )
        s_out_share, p_out_share = sp_share[0], sp_share[1]

    s_out = Array(
        src=SENTINEL, precision=0, device=S.device, ptype=Ptype.binary
    )
    s_out.share = s_out_share
    p_out = Array(
        src=SENTINEL, precision=0, device=S.device, ptype=Ptype.binary
    )
    p_out.share = p_out_share
    return s_out, p_out


def _p_circuit(P):
    """Compute the Propagate Tree circuit for input P.

    Returns sign bit 1 only if the binary of the input is all ones (-1).
    """
    shift = __BITS // 2
    for _ in range(__LOG_BITS):
        P = P & (P << shift)
        shift //= 2
    return P


def _flip_sign_bit(x):
    return x ^ jnp.int64(-9223372036854775808)


def _get_sign_bit(x):
    from prix.array import Array
    from prix.diagnostics.cost_model import _MetaShare

    y = x >> 63
    if isinstance(y, Array):
        if not isinstance(y.share, _MetaShare):
            y.share = (y.share == -1).astype(DATATYPE)
    elif not isinstance(y, _MetaShare):
        y = (y == -1).astype(DATATYPE)
    return y


def add(x, y):
    """Returns x + y from binary-shared Arrays `x` and `y`."""
    S = x & y
    P = x ^ y
    carry, _ = _spk_circuit(S, P)
    return P ^ (carry << 1)


def eq(x, y):
    """Returns x == y from binary-shared Arrays `x` and `y`."""
    bitwise_equal = ~(x ^ y)
    P = _p_circuit(bitwise_equal)
    return _get_sign_bit(P)


def ne(x, y):
    """Returns x != y from binary-shared Arrays `x` and `y`."""
    return eq(x, y) ^ 1


def lt(x, y):
    """Returns x < y from binary-shared Arrays `x` and `y`."""
    x, y = _flip_sign_bit(x), _flip_sign_bit(y)
    S = y & ~x
    P = ~(x ^ y)
    S, _ = _spk_circuit(S, P)
    return _get_sign_bit(S)


def le(x, y):
    """Returns x <= y from binary-shared Arrays `x` and `y`."""
    x, y = _flip_sign_bit(x), _flip_sign_bit(y)
    S = y & ~x
    P = ~(x ^ y)
    S, P = _spk_circuit(S, P)
    return _get_sign_bit(S ^ P)


def gt(x, y):
    """Returns x > y from binary-shared Arrays `x` and `y`."""
    x, y = _flip_sign_bit(x), _flip_sign_bit(y)
    S = x & ~y
    P = ~(x ^ y)
    S, _ = _spk_circuit(S, P)
    return _get_sign_bit(S)


def ge(x, y):
    """Returns x >= y from binary-shared Arrays `x` and `y`."""
    x, y = _flip_sign_bit(x), _flip_sign_bit(y)
    S = x & ~y
    P = ~(x ^ y)
    S, P = _spk_circuit(S, P)
    return _get_sign_bit(S ^ P)


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def _a2b_pre_and(x_share, a_share, b_share, is_rank0):
    e_s = (x_share ^ a_share) if is_rank0 else a_share
    f_s = b_share if is_rank0 else (x_share ^ b_share)
    return jnp.stack([e_s, f_s], axis=0)


@jax.jit
def _a2b_finalize(p_share, carry_share):
    return p_share ^ (carry_share << jnp.int64(1))


@jax.jit
def _binary_and_combine(c_share, eps, delta, a_share, b_share, is_rank0):
    b_eff = jnp.where(is_rank0, b_share ^ delta, b_share)
    return c_share ^ (b_eff & eps) ^ (a_share & delta)


@jax.jit
def _b2a_combine(rA_share, z, is_rank0):
    res = rA_share * (jnp.int64(1) - jnp.int64(2) * z)
    return jnp.where(is_rank0, res + z, res)


def _binary_and(x, y):
    """Perform Beaver AND protocol for binary secret-shared Arrays x and y."""
    from prix.array import Array
    import prix.communicator as comm
    from prix.dealer import get_dealer

    dealer = get_dealer()
    a, b, c = dealer.generate_binary_triple(x.size(), y.size(), device=x.device)
    epsilon, delta = Array.reveal_batch([x ^ a, y ^ b])
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        return c
    c.share = _binary_and_combine(
        c.share, epsilon, delta, a.share, b.share, comm.get().get_rank() == 0
    )
    return c


def _b2a_single_bit(xB):
    """Convert a single-bit binary-shared `xB` into an arithmetic `Array`."""
    from prix.array import Array
    from prix.array import Ptype
    import prix.communicator as comm
    from prix.config import cfg
    from prix.dealer import get_dealer
    from prix.diagnostics.cost_model import is_symbolic_mode

    if comm.get().get_world_size() < 2:
        return Array(
            xB.share,
            precision=0,
            src=0,
            device=xB.device,
            ptype=Ptype.arithmetic,
        )

    from prix.communicator.bits import reveal_packed_bits

    dealer = get_dealer()
    rA, rB = dealer.B2A_rng(xB.size(), device=xB.device)
    if getattr(cfg.mpc, "protocol", "beaver") == "fss":
        comm.check_fss_parties()
    z = reveal_packed_bits(xB.share ^ rB.share)
    if is_symbolic_mode():
        return Array.from_shares(
            rA.share, precision=0, device=xB.device, ptype=Ptype.arithmetic
        )
    out_share = _b2a_combine(rA.share, z, comm.get().get_rank() == 0)
    return Array.from_shares(
        out_share, precision=0, device=xB.device, ptype=Ptype.arithmetic
    )


def a2b(self):
    """Convert an arithmetic `Array` to binary sharing via SPK adder."""
    import numpy as np

    from prix.array import Array
    from prix.array import Ptype
    import prix.communicator as comm
    from prix.dealer import get_dealer
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    world_size = comm.get().get_world_size()
    if world_size == 2:
        dealer = get_dealer()
        s_shape = self.size()
        a, b, c = dealer.generate_binary_triple(
            s_shape, s_shape, device=self.device
        )
        is_rank0 = self.rank == 0
        if is_symbolic_mode():
            comm.get().all_reduce(
                _MetaShare((2,) + s_shape, np.int64), op="bxor"
            )
            P = Array.from_shares(
                _MetaShare(s_shape, np.int64),
                precision=0,
                device=self.device,
                ptype=Ptype.binary,
            )
            _spk_circuit(c, P)
            binary_tensor = P.clone()
            binary_tensor.precision = self.precision
            return binary_tensor
        ed_share = _a2b_pre_and(self.share, a.share, b.share, is_rank0)
        ed = comm.get().all_reduce(ed_share, op="bxor")
        c.share = _binary_and_combine(
            c.share, ed[0], ed[1], a.share, b.share, is_rank0
        )
        P = Array.from_shares(
            self.share, precision=0, device=self.device, ptype=Ptype.binary
        )
        carry, _ = _spk_circuit(c, P)
        binary_tensor = P.clone()
        binary_tensor.share = _a2b_finalize(P.share, carry.share)
    else:
        shares = [
            Array(
                self.share,
                src=i,
                precision=0,
                device=self.device,
                ptype=Ptype.binary,
            )
            for i in range(world_size)
        ]
        binary_tensor = Array.stack(shares).sum(dim=0)
    binary_tensor.precision = self.precision
    return binary_tensor


def b2a(self, precision=None, bits=None):
    """Convert a binary-shared `Array` to arithmetic sharing."""
    from prix.array import SENTINEL
    from prix.array import Array
    from prix.array import Ptype
    from prix.config import cfg

    if bits is None:
        bits = 64
    if bits == 1:
        binary_bit = self & 1
        arithmetic_tensor = _b2a_single_bit(binary_bit)
    else:
        import numpy as np

        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode

        if is_symbolic_mode():
            binary_bits = Array(
                src=SENTINEL,
                precision=0,
                device=self.device,
                ptype=Ptype.binary,
            )
            binary_bits.share = _MetaShare((bits,) + self.size(), np.int64)
            arithmetic_bits = _b2a_single_bit(binary_bits)
            arithmetic_tensor = arithmetic_bits.sum(dim=0)
        else:
            shifts = jnp.arange(bits, dtype=DATATYPE).reshape(
                (bits,) + (1,) * self.dim()
            )
            binary_bits = Array(
                src=SENTINEL,
                precision=0,
                device=self.device,
                ptype=Ptype.binary,
            )
            binary_bits.share = (self.share[None, ...] >> shifts) & jnp.int64(1)
            arithmetic_bits = _b2a_single_bit(binary_bits)

            u_shifts = jnp.arange(bits, dtype=jnp.uint64)
            multiplier = jax.lax.bitcast_convert_type(
                jnp.uint64(1) << u_shifts, DATATYPE
            )
            multiplier = multiplier.reshape((bits,) + (1,) * self.dim())
            arithmetic_bits.share = arithmetic_bits.share * multiplier
            arithmetic_tensor = arithmetic_bits.sum(dim=0)

    target_prec = (
        cfg.encoder.precision_bits if precision is None else int(precision)
    )
    if target_prec < self.precision:
        arithmetic_tensor.precision = self.precision
        arithmetic_tensor = arithmetic_tensor.trunc_pr(
            62, self.precision - target_prec
        )
        arithmetic_tensor.precision = target_prec
    elif target_prec > self.precision:
        arithmetic_tensor.precision = target_prec
        scale = 1 << (target_prec - self.precision)
        arithmetic_tensor.share = arithmetic_tensor.share * scale
    else:
        arithmetic_tensor.precision = target_prec
    return arithmetic_tensor


# ------------------------------------------------------------------------------
# GMW carry-lookahead (SPK A2B/B2A) comparison protocols over Z_{2^64}
# ------------------------------------------------------------------------------


def gmw_ltz(x):
    """Return 1 for elements < 0 and 0 otherwise via GMW SPK A2B/B2A."""
    from prix.array import Array
    from prix.array import Ptype
    import prix.communicator as comm
    from prix.dealer import get_dealer
    from prix.diagnostics import ringprobe

    ringprobe.record("cmp", x.share)
    if comm.get().get_world_size() == 2:
        dealer = get_dealer()
        if hasattr(dealer, "generate_ltz_rng_and_pre"):
            is_rank0 = x.rank == 0
            (
                ed_share,
                a0_sh,
                b0_sh,
                c0_sh,
                a_all,
                b_all,
                c_all,
                rA_sh,
                rB_sh,
            ) = dealer.generate_ltz_rng_and_pre(x.share, k_rounds=6)
            ed = comm.get().all_reduce(ed_share, op="bxor")
            sp_share, ef_share = _a2b_post_and_spk_round0_pre(
                x.share, c0_sh, ed, a0_sh, b0_sh, a_all, b_all, is_rank0
            )
            for i in range(5):
                ef = comm.get().all_reduce(ef_share, op="bxor")
                sp_share, ef_share = _spk_step_fused(
                    sp_share, ef, a_all, b_all, c_all, i, is_rank0
                )
            ef_last = comm.get().all_reduce(ef_share, op="bxor")
            z_share = _spk_round_last_and_ltz_b2a_pre(
                sp_share,
                x.share,
                ef_last,
                a_all,
                b_all,
                c_all,
                rB_sh,
                is_rank0,
            )
            from prix.communicator.bits import reveal_packed_bits

            z = reveal_packed_bits(z_share)
            out_share = _b2a_combine(rA_sh, z, is_rank0)
            return Array.from_shares(
                out_share,
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
    result = x._to_ptype(Ptype.binary)
    from prix.diagnostics.cost_model import _MetaShare

    if not isinstance(result.share, _MetaShare):
        result.share = (result.share >> jnp.int64(63)) & jnp.int64(1)
    result = _b2a_single_bit(result)
    result.precision = 0
    return result


def gmw_eqz_2pc(x):
    """Return 1 for elements == 0 in 2PC via propagate tree, 0 otherwise."""
    from prix.array import Array
    from prix.array import Ptype

    xor_share = x.share if x.rank == 0 else -x.share
    bitwise_equal = ~Array.from_shares(
        xor_share, precision=0, device=x.device, ptype=Ptype.binary
    )
    p_tree = _p_circuit(bitwise_equal)
    eq_bin = _get_sign_bit(p_tree)
    result = eq_bin._to_ptype(Ptype.arithmetic, precision=0, bits=1)
    result.precision = 0
    return result


def gmw_eqz(x):
    """Return 1 for elements == 0 and 0 otherwise."""
    import prix.communicator as comm

    if comm.get().get_world_size() == 2:
        return gmw_eqz_2pc(x)
    return 1 - gmw_neq(x)


def gmw_neq(x):
    """Return 1 for elements != 0 and 0 otherwise."""
    import prix.communicator as comm

    if comm.get().get_world_size() == 2:
        return 1 - gmw_eqz_2pc(x)
    return type(x).stack([x, -x])._ltz().sum(0)


def gmw_relu(x, return_ltz: bool = False):
    """Return `max(x, 0)` (and optionally `x < 0`) via GMW comparison + mul."""
    is_neg = gmw_ltz(x)
    if return_ltz:
        return x - x * is_neg, is_neg
    return x * (1 - is_neg)


def gmw_abs(x, return_ltz: bool = False):
    """Return `|x|` (and optionally `x < 0`) via GMW comparison + mul."""
    is_neg = gmw_ltz(x)
    abs_x = x * (1 - 2 * is_neg)
    if return_ltz:
        return abs_x, is_neg
    return abs_x


def gmw_ltz_and_abs_lt(x, width, return_neg_part: bool = False):
    """Compute `(x < 0, |x| < width[, x * (x < 0)])` in one batched _ltz()."""
    import prix

    ltz_all = prix.stack([x, x - width, -x - width])._ltz()
    is_neg, check = ltz_all[0], ltz_all[1] + ltz_all[2] - 1
    if return_neg_part:
        return is_neg, check, x * is_neg
    return is_neg, check


def gmw_lt_multi(x, thresholds, thresholds_are_raw: bool = False):
    """Compute stacked `[x < t_0, ..., x < t_{K-1}]` in one batched _ltz()."""
    import prix
    from prix.array import Array
    from prix.array import Ptype

    k = len(thresholds)
    if k == 0:
        return Array.from_shares(
            jnp.zeros((0,) + x.size(), dtype=DATATYPE),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    if thresholds_are_raw:
        is_rank0 = x.rank == 0
        rows = []
        for t in thresholds:
            t_i = jnp.int64(int(t))
            sh = (x.share - t_i) if is_rank0 else x.share
            rows.append(
                Array.from_shares(sh, precision=x.precision, device=x.device)
            )
        return prix.stack(rows)._ltz()
    return prix.stack([x - t for t in thresholds])._ltz()


def gmw_max_pairwise(x, y):
    """Return elementwise `max(x, y)` via GMW comparison + where."""
    import prix

    return prix.where(x >= y, x, y)
