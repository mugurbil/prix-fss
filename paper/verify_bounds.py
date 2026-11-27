#!/usr/bin/env python3
"""Verify the computer-checked bounds in paper/comparison.tex.

Verifies:
  1. Theorem 5.3(c): multiplexer upper bound (3 * 2^(C-1) - 2 values) for C <= 4
     — correctness on all reachable inputs Y x {0, 1}, linear independence with
     the constant 1, and integral coefficients for every opening e.
  2. Theorem 5.3(d):
     - Explicit 3-value Z_4 evaluator for B at C = 2 on all 48 reachable pairs.
     - Inductive 5 * 2^(C-2) - 2 = 8-value Z_4 evaluator for B at C = 3 on all
       reachable pairs.
     - Exhaustive nonexistence of any 3-value Z_{2^ell} evaluator at C = 2 for
       ell >= 3 (4 rank-4 F_2 completions -> 16 Z_4 lifts -> 0 Z_8 lifts).
  3. Theorem 5.6: exact 2-adic invariant factors (Smith normal form) of A^o_B
     and A^o_{q xor B} over Z for C <= 4, confirming
     L_B ~= Z_{2^ell}^{2^C - 1} + Z_{2^{ell-1}}^{2^{C-1} - 1} and
     L_{q xor B} ~= Z_{2^ell}^{2^C - 1} + Z_{2^{ell-1}}^{2^{C-1}} (C >= 2).
  4. Proposition 7.4 dealerless improvements and Section 7.4 evaluation cost:
     - Direct recursive construction of merged F_2 values Gamma_W and m^U in
       2^C - C - 1 ANDs (247 at C = 8).
     - Recursive outer-product one-hot step table in ceil(log2(w)) rounds and
       2^w - w - 1 ANDs.
     - Exact offline Beaver AND evaluation communication for Pi^(3)_Cmp
       (C = 8, widths (5, 6^7)): 1,344 bits/peer (336 B across 2 peers) naive,
       and 391 bits/peer (97.75 B across 2 peers) with wire-mask reuse.
  5. Section 7.5 MAC-weighted chunk optimization (ell = 64, sigma = 64, n = 48):
     - Pi_Cmp^act optimal at C = 7 (12,489.625 B vs 30,729.125 B at C = 5).
     - Pi_Cmp^(3),act optimal at C = 8 (6,165.875 B).
"""

import itertools

import numpy as np


def _borrow_int(y_lt, y_eq):
    """Evaluate B = sum_i lt_i * prod_{j > i} eq_j over Z."""
    val = y_lt[0]
    for i in range(1, len(y_lt)):
        val = y_lt[i] + y_eq[i - 1] * val
    return val


def _mux_functions(c_chunks):
    """Build the 3*2^(C-1) - 2 functions G_{C-1} on (m', m_eq) for C chunks.

    Each function is represented as a numpy int64 vector over all
    2^(2C - 1) assignments to (m'_0, ..., m'_{C-1}, m_eq_1, ..., m_eq_{C-1}).
    """
    n_vars = 2 * c_chunks - 1
    n_pts = 1 << n_vars
    idx = np.arange(n_pts, dtype=np.int64)
    mp = [(idx >> i) & 1 for i in range(c_chunks)]
    meq = [(idx >> (c_chunks + i)) & 1 for i in range(c_chunks - 1)]

    r_list = []
    for i in range(1, c_chunks):
        prev = list(r_list)
        e_i = meq[i - 1]
        r_list = (
            prev
            + [mp[i] - mp[0]]
            + [e_i * g for g in prev]
            + [e_i * (mp[0] - mp[i]), e_i * (1 - 2 * mp[i])]
        )
    return [mp[0]] + r_list, mp, meq


def _rank_mod_p(mat, p=1_000_000_007):
    """Compute exact rank of an integer matrix over F_p."""
    a = [[int(x) % p for x in row] for row in mat]
    rows = len(a)
    cols = len(a[0]) if rows else 0
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if a[i][c] != 0), None)
        if piv is None:
            continue
        a[r], a[piv] = a[piv], a[r]
        inv_p = pow(a[r][c], -1, p)
        row_r = [(x * inv_p) % p for x in a[r]]
        a[r] = row_r
        for i in range(r + 1, rows):
            f = a[i][c]
            if f:
                a[i] = [(a[i][j] - f * row_r[j]) % p for j in range(cols)]
        r += 1
    return r


def verify_theorem_reachable_c(max_c=4):
    """Verify Theorem 5.3(c) for 1 <= C <= max_c."""
    for c_chunks in range(1, max_c + 1):
        g_list, mp, meq = _mux_functions(c_chunks)
        expected = 3 * (1 << (c_chunks - 1)) - 2
        assert len(g_list) == expected
        n_vars = 2 * c_chunks - 1
        n_pts = 1 << n_vars

        # Stack [1, G_0, ..., G_{k-1}] as (k + 1) x 2^(2C-1) integer matrix.
        basis = np.vstack([np.ones(n_pts, dtype=np.int64)] + g_list)
        # Exact linear independence over Q (certified via full rank mod p).
        rank = _rank_mod_p(basis)
        assert rank == expected + 1, (
            f"C={c_chunks}: rank {rank} != {expected + 1}"
        )

        # Build coefficients per e and check exact match on all (m', m_eq).
        for e_bits in range(1 << n_vars):
            e_lt = [(e_bits >> i) & 1 for i in range(c_chunks)]
            e_eq = [(e_bits >> (c_chunks + i)) & 1 for i in range(c_chunks - 1)]

            # Target B^mux(y', y_eq) on all 2^(2C-1) points (m', m_eq).
            yp = [e_lt[i] + (1 - 2 * e_lt[i]) * mp[i] for i in range(c_chunks)]
            yeq = [
                e_eq[i] + (1 - 2 * e_eq[i]) * meq[i]
                for i in range(c_chunks - 1)
            ]
            target = yp[0].copy()
            for i in range(1, c_chunks):
                target = (1 - yeq[i - 1]) * yp[i] + yeq[i - 1] * target

            # Compute public integer coefficients from the proof recurrence.
            alpha = e_lt[0]
            gamma = []
            for i in range(1, c_chunks):
                b_star = 1 - 2 * alpha
                b_lt = 1 - 2 * e_lt[i]
                b_eq = 1 - 2 * e_eq[i - 1]
                c_diff = b_star
                c_flip = 0 if alpha == e_lt[i] else -b_star
                if e_eq[i - 1] == 0:
                    alpha_new = e_lt[i]
                    non_meq = [0] * len(gamma) + [b_lt]
                else:
                    alpha_new = alpha
                    non_meq = list(gamma) + [0]
                meq_part = [b_eq * c for c in gamma] + [
                    b_eq * c_diff,
                    b_eq * c_flip,
                ]
                gamma = non_meq + meq_part
                alpha = alpha_new

            coeff = np.array([alpha, 1 - 2 * alpha] + gamma, dtype=np.int64)
            recon = coeff @ basis
            assert np.array_equal(recon, target), (
                f"mismatch C={c_chunks}, e={e_bits}"
            )

            # Also check equality with q xor B on every reachable (y, q).
            for q in (0, 1):
                # Reconstruct y_lt = q xor y'
                y_lt = [q ^ yv for yv in yp]
                reach = np.ones(n_pts, dtype=bool)
                for i in range(1, c_chunks):
                    reach &= (y_lt[i] * yeq[i - 1]) == 0
                q_xor_b = q ^ _borrow_int(y_lt, yeq)
                assert np.array_equal(recon[reach], q_xor_b[reach])
    print(f"[OK] Theorem 5.3(c) verified for C = 1..{max_c}")


def _rank_f2(mat):
    """Compute rank of binary matrix over F_2."""
    a = (mat % 2).copy()
    rows, cols = a.shape
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if a[i, c]), None)
        if piv is None:
            continue
        a[[r, piv]] = a[[piv, r]]
        for i in range(rows):
            if i != r and a[i, c]:
                a[i] ^= a[r]
        r += 1
    return r


def _inv_mod_2k(mat, mod):
    """Invert an odd-determinant square integer matrix modulo 2^k."""
    n = mat.shape[0]
    aug = np.hstack([mat % mod, np.eye(n, dtype=np.int64)]) % mod
    for i in range(n):
        piv = next(j for j in range(i, n) if aug[j, i] % 2 == 1)
        aug[[i, piv]] = aug[[piv, i]]
        inv_p = pow(int(aug[i, i]), -1, mod)
        aug[i] = (aug[i] * inv_p) % mod
        for j in range(n):
            if j != i:
                aug[j] = (aug[j] - aug[j, i] * aug[i]) % mod
    return aug[:, n:]


def verify_theorem_reachable_d():
    """Verify Theorem 5.3(d): Z_4 evaluators (C=2,3) and Z_8 bound (C=2)."""
    # 1. Explicit C=2 Z_4 evaluator on all 48 reachable pairs.
    coeffs = {
        (0, 0, 0): (0, 1, 0, 0),
        (0, 0, 1): (0, 0, 1, 0),
        (0, 1, 0): (1, -1, 0, 1),
        (0, 1, 1): (2, 2, 1, -1),
        (1, 0, 0): (0, 1, 0, 1),
        (1, 0, 1): (1, 2, -1, -1),
        (1, 1, 0): (1, -1, 0, 0),
        (1, 1, 1): (1, 0, -1, 0),
    }
    n_reach = 0
    for e0, e1, ee in itertools.product((0, 1), repeat=3):
        b, a1, a2, a3 = coeffs[(e0, e1, ee)]
        for m0, m1, me in itertools.product((0, 1), repeat=3):
            y0, y1, ye = e0 ^ m0, e1 ^ m1, ee ^ me
            if y1 * ye != 0:
                continue
            g1 = m1 * (1 - me) + m0 * me
            g2 = m0 * (1 - me) + m1 * me
            g3 = me * (1 - 2 * m0) * (1 - 2 * m1)
            assert (b + a1 * g1 + a2 * g2 + a3 * g3) % 4 == y1 + ye * y0
            n_reach += 1
    assert n_reach == 48

    # 2. Inductive C=3 Z_4 evaluator (5 * 2^(3-2) - 2 = 8 values).
    n_reach3 = 0
    for e0, e1, ee1, e2, ee2 in itertools.product((0, 1), repeat=5):
        b, a1, a2, a3 = coeffs[(e0, e1, ee1)]
        b2 = 1 - 2 * e2
        be2 = 1 - 2 * ee2
        for m0, m1, me1, m2, me2 in itertools.product((0, 1), repeat=5):
            y0, y1, ye1, y2, ye2 = (
                e0 ^ m0,
                e1 ^ m1,
                ee1 ^ me1,
                e2 ^ m2,
                ee2 ^ me2,
            )
            if y1 * ye1 != 0 or y2 * ye2 != 0:
                continue
            g = [
                m1 * (1 - me1) + m0 * me1,
                m0 * (1 - me1) + m1 * me1,
                me1 * (1 - 2 * m0) * (1 - 2 * m1),
            ]
            # 8 values: g[0..2], me2*g[0..2], me2, m2.
            val = (
                (e2 + ee2 * b)
                + ee2 * (a1 * g[0] + a2 * g[1] + a3 * g[2])
                + be2 * (a1 * me2 * g[0] + a2 * me2 * g[1] + a3 * me2 * g[2])
                + (be2 * b) * me2
                + b2 * m2
            ) % 4
            assert val == y2 + ye2 * (y1 + ye1 * y0)
            n_reach3 += 1
    assert n_reach3 == 2 * (3**2) * (2**5)

    # 3. Exhaustive nonexistence of 3-value Z_{2^ell} evaluator (C=2, ell>=3).
    known = {}
    dc = []
    for e in range(8):
        e0, e1, ee = (e >> 2) & 1, (e >> 1) & 1, e & 1
        for m in range(8):
            m0, m1, me = (m >> 2) & 1, (m >> 1) & 1, m & 1
            y0, y1, ye = e0 ^ m0, e1 ^ m1, ee ^ me
            if y1 * ye == 0:
                known[(e, m)] = y1 + ye * y0
            else:
                dc.append((e, m))

    f2_sols = []
    for bits in itertools.product((0, 1), repeat=16):
        mat = np.zeros((8, 8), dtype=np.int64)
        for (e, m), v in known.items():
            mat[e, m] = v & 1
        for idx, (e, m) in enumerate(dc):
            mat[e, m] = bits[idx]
        if _rank_f2(mat) <= 4:
            f2_sols.append(mat)
    assert len(f2_sols) == 4

    def lift_solutions(m_prev, mod_prev, mod_next):
        ones = np.ones((1, 8), dtype=np.int64)
        basis_rows = next(
            comb
            for comb in itertools.combinations(range(8), 3)
            if _rank_f2(np.vstack([ones, m_prev[list(comb)]])) == 4
        )
        b_dc = [(e, m) for (e, m) in dc if e in basis_rows]
        other_rows = [e for e in range(8) if e not in basis_rows]
        b0 = np.vstack([ones, m_prev[list(basis_rows)]]) % 2
        piv_cols = next(
            list(cols)
            for cols in itertools.combinations(range(8), 4)
            if _rank_f2(b0[:, list(cols)]) == 4
        )
        sols = {}
        for deltas in itertools.product((0, mod_prev), repeat=len(b_dc)):
            b_mat = np.vstack([ones, m_prev[list(basis_rows)]]).copy()
            for idx, (e, m) in enumerate(b_dc):
                b_mat[1 + basis_rows.index(e), m] = (
                    b_mat[1 + basis_rows.index(e), m] + deltas[idx]
                ) % mod_next
            inv_sub = _inv_mod_2k(b_mat[:, piv_cols], mod_next)
            row_opts = []
            ok_all = True
            for e in other_rows:
                c_prev = (m_prev[e, piv_cols] @ inv_sub) % mod_prev
                opts = []
                for d_c in itertools.product((0, mod_prev), repeat=4):
                    c_try = (c_prev + np.array(d_c, dtype=np.int64)) % mod_next
                    row_try = (c_try @ b_mat) % mod_next
                    if all(
                        row_try[m] == (known[(e, m)] % mod_next)
                        for m in range(8)
                        if (e, m) in known
                    ):
                        opts.append(row_try)
                if not opts:
                    ok_all = False
                    break
                row_opts.append((e, opts))
            if ok_all:
                for combo in itertools.product(*(o for _, o in row_opts)):
                    m_new = np.zeros((8, 8), dtype=np.int64)
                    for e in basis_rows:
                        m_new[e] = b_mat[1 + basis_rows.index(e)]
                    for (e, _), rv in zip(row_opts, combo, strict=True):
                        m_new[e] = rv
                    sols[tuple(m_new.flatten())] = m_new
        return list(sols.values())

    z4_sols = {}
    for m2 in f2_sols:
        for m4 in lift_solutions(m2, 2, 4):
            z4_sols[tuple(m4.flatten())] = m4
    assert len(z4_sols) == 16

    z8_sols = []
    for m4 in z4_sols.values():
        z8_sols.extend(lift_solutions(m4, 4, 8))
    assert len(z8_sols) == 0

    print(
        "[OK] Theorem 5.3(d) verified "
        "(Z_4 C=2,3; 4 F_2 -> 16 Z_4 -> 0 Z_8 lifts)"
    )


def _snf_2adic_valuations(mat, max_v=4):
    """Compute the multiset of 2-adic valuations of nonzero invariant factors.

    Works modulo 2^max_v via elementary row/column operations over Z_{2^max_v}.
    """
    mod = 1 << max_v
    a = (mat % mod).astype(np.int64).copy()
    rows, cols = a.shape
    vals = []
    r = 0
    while r < rows and r < cols:
        # Find entry in submatrix a[r:, r:] with minimal 2-adic valuation.
        best_v = max_v
        best_pos = None
        for i in range(r, rows):
            for j in range(r, cols):
                x = int(a[i, j]) % mod
                if x == 0:
                    continue
                v = (x & -x).bit_length() - 1
                if v < best_v:
                    best_v = v
                    best_pos = (i, j)
                    if v == 0:
                        break
            if best_v == 0:
                break
        if best_pos is None:
            break
        pi, pj = best_pos
        a[[r, pi]] = a[[pi, r]]
        a[:, [r, pj]] = a[:, [pj, r]]
        # Write a[r, r] = 2^best_v * u with u odd; invert u mod 2^max_v.
        u = (int(a[r, r]) >> best_v) % mod
        inv_u = pow(u, -1, mod)
        a[r, r:] = (a[r, r:] * inv_u) % mod
        for i in range(r + 1, rows):
            q = (int(a[i, r]) >> best_v) % mod
            if q:
                a[i, r:] = (a[i, r:] - q * a[r, r:]) % mod
        for j in range(r + 1, cols):
            q = (int(a[r, j]) >> best_v) % mod
            if q:
                a[r:, j] = (a[r:, j] - q * a[r:, r]) % mod
        vals.append(best_v)
        r += 1
    return sorted(vals)


def verify_theorem_ring_borrow(max_c=4):
    """Verify Theorem 5.6 (2-adic SNF of A^o_B and A^o_{q xor B})."""
    for c_chunks in range(1, max_c + 1):
        n_vars = 2 * c_chunks - 1
        # Build A^o_B rows using the Horner coefficient recurrence (eq. 10).
        rows_b = []
        rows_qb = []
        for e_bits in range(1 << n_vars):
            e_lt = [(e_bits >> i) & 1 for i in range(c_chunks)]
            e_eq = [(e_bits >> (c_chunks + i)) & 1 for i in range(c_chunks - 1)]
            alpha = [e_lt[0], 1 - 2 * e_lt[0]]
            for i in range(1, c_chunks):
                ae, be = e_eq[i - 1], 1 - 2 * e_eq[i - 1]
                al, bl = e_lt[i], 1 - 2 * e_lt[i]
                first = [ae * x for x in alpha]
                first[0] += al
                alpha = first + [be * x for x in alpha] + [bl]
            rows_b.append(alpha[1:])
            rows_qb.append([1 - 2 * alpha[0]] + alpha[1:])

        vals_b = _snf_2adic_valuations(np.array(rows_b, dtype=np.int64))
        exp_b = [0] * ((1 << c_chunks) - 1) + [1] * ((1 << (c_chunks - 1)) - 1)
        assert vals_b == exp_b, f"C={c_chunks} B: {vals_b} != {exp_b}"

        vals_qb = _snf_2adic_valuations(np.array(rows_qb, dtype=np.int64))
        if c_chunks == 1:
            exp_qb = [0]
        else:
            exp_qb = [0] * ((1 << c_chunks) - 1) + [1] * (1 << (c_chunks - 1))
        assert vals_qb == exp_qb, f"C={c_chunks} q^B: {vals_qb} != {exp_qb}"
    print(f"[OK] Theorem 5.6 SNF invariant factors verified for C = 1..{max_c}")


def verify_z4_witnesses():
    """Check the SAT-found Z_4 evaluators at C = 3 (paper/witnesses/*.json).

    Each file gives k functions G_j of (m[, q]), coefficients alpha_j(e) and
    beta(e) over Z_4. We recompute the borrow and the reachable set here and
    check z(e, m, q) = beta(e) + sum_j alpha_j(e) G_j(m, q) = F(e xor m, q)
    mod 4 on every reachable entry, where F = B or q xor B = q + (1 - 2q) B.
    """
    import json
    import os

    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "witnesses")
    for fname in ("z4_C3_B_k7.json", "z4_C3_qxorB_k8.json"):
        with open(os.path.join(here, fname)) as fh:
            w = json.load(fh)
        c_chunks, mod, k = w["C"], w["modulus"], w["k"]
        with_q = w["target"] == "q_xor_B"
        n_vars = 2 * c_chunks - 1
        pts = list(itertools.product((0, 1), repeat=n_vars))
        g = [[int(ch) for ch in s] for s in w["G"]]
        alpha = [[int(ch) for ch in s] for s in w["alpha"]]
        beta = [int(ch) for ch in w["beta"]]
        assert len(g) == len(alpha) == k
        n_reach = 0
        for ei, e in enumerate(pts):
            for mi, m in enumerate(pts):
                y = tuple(a ^ b for a, b in zip(e, m, strict=True))
                y_lt, y_eq = y[:c_chunks], y[c_chunks:]
                if any(y_lt[i] and y_eq[i - 1] for i in range(1, c_chunks)):
                    continue
                b_val = _borrow_int(y_lt, y_eq)
                for q in (0, 1) if with_q else (0,):
                    col = 2 * mi + q if with_q else mi
                    want = (q + (1 - 2 * q) * b_val) % mod
                    lin = sum(alpha[j][ei] * g[j][col] for j in range(k))
                    got = (beta[ei] + lin) % mod
                    assert got == want, (fname, e, m, q, got, want)
                    n_reach += 1
        print(
            f"[OK] {fname}: Z_{mod} evaluator with k = {k} correct on all "
            f"{n_reach} reachable entries at C = {c_chunks}"
        )


def verify_dealerless_improvements():
    """Verify Proposition 7.4 dealerless recurrences (Gamma_W and one-hot)."""
    # 1. Direct recursive Gamma_W uses 2^(C-1) - 1 ANDs (total 2^C - C - 1).
    for c_chunks in range(1, 7):
        n_vars = 2 * c_chunks - 1
        n_pts = 1 << n_vars
        idx = np.arange(n_pts, dtype=np.int64)
        mlt = [(idx >> i) & 1 for i in range(c_chunks)]
        meq = [(idx >> (c_chunks + i)) & 1 for i in range(c_chunks - 1)]

        # Inductive construction: keys are bitmasks W over {eq_1, ..., eq_{i}}.
        gamma = {0: mlt[0]}
        ands = 0
        for i in range(1, c_chunks):
            bit_i = 1 << (i - 1)
            nxt = {}
            for w_mask, g_prev in gamma.items():
                nxt[w_mask | bit_i] = g_prev
                prod = meq[i - 1] & g_prev
                ands += 1
                nxt[w_mask] = (mlt[i] ^ prod) if w_mask == 0 else prod
            gamma = nxt
        assert ands == (1 << (c_chunks - 1)) - 1

        # Compare against direct definition of Gamma_W in Theorem 5.2.
        for w_mask in range(1 << (c_chunks - 1)):
            iota = next(
                (j + 1 for j in range(c_chunks - 1) if (w_mask >> j) & 1),
                c_chunks,
            )
            want = np.zeros(n_pts, dtype=np.int64)
            for i in range(iota):
                term = mlt[i].copy()
                for j in range(i + 1, c_chunks):
                    if not ((w_mask >> (j - 1)) & 1):
                        term = term & meq[j - 1]
                want ^= term
            assert np.array_equal(gamma[w_mask], want), (c_chunks, w_mask)

    # 2. Recursive outer-product one-hot table: ceil(log2(w)) rounds, 2^w-w-1.
    def build_onehot(bits):
        w = len(bits)
        if w == 1:
            return [1 ^ bits[0], bits[0]], 0, 0
        a = w // 2
        b = w - a
        oh_a, and_a, rnd_a = build_onehot(bits[:a])
        oh_b, and_b, rnd_b = build_onehot(bits[a:])
        na, nb = 1 << a, 1 << b
        # Multiply (na - 1) x (nb - 1) entries; recover last row/col by parity.
        grid = [[0] * nb for _ in range(na)]
        for i in range(na - 1):
            row_xor = 0
            for j in range(nb - 1):
                val = oh_a[i] & oh_b[j]
                grid[i][j] = val
                row_xor ^= val
            grid[i][nb - 1] = oh_a[i] ^ row_xor
        for j in range(nb):
            col_xor = 0
            for i in range(na - 1):
                col_xor ^= grid[i][j]
            grid[na - 1][j] = oh_b[j] ^ col_xor
        flat = [grid[v & (na - 1)][v >> a] for v in range(1 << w)]
        return flat, and_a + and_b + (na - 1) * (nb - 1), max(rnd_a, rnd_b) + 1

    for w in range(1, 9):
        exp_rounds = (w - 1).bit_length()
        exp_ands = (1 << w) - w - 1
        for r in range(1 << w):
            bits = [(r >> j) & 1 for j in range(w)]
            oh, ands, rnds = build_onehot(bits)
            assert ands == exp_ands and rnds == exp_rounds
            assert oh == [1 if v == r else 0 for v in range(1 << w)]

    # 3. Exact offline AND-evaluation bits/peer for Pi^(3)_Cmp (C=8, (5, 6^7)).
    def onehot_eval_bits(w):
        if w == 1:
            return 0, 0, 0
        a = w // 2
        b = w - a
        a_and, a_naive, a_reuse = onehot_eval_bits(a)
        b_and, b_naive, b_reuse = onehot_eval_bits(b)
        na, nb = 1 << a, 1 << b
        cur = (na - 1) * (nb - 1)
        return (
            a_and + b_and + cur,
            a_naive + b_naive + 2 * cur,
            a_reuse + b_reuse + (na - 1) + (nb - 1),
        )

    widths = [5] + [6] * 7
    oh_ands = sum(onehot_eval_bits(w)[0] for w in widths)
    oh_naive = sum(onehot_eval_bits(w)[1] for w in widths)
    oh_reuse = sum(onehot_eval_bits(w)[2] for w in widths)
    assert (oh_ands, oh_naive, oh_reuse) == (425, 850, 200)
    c_chunks = 8
    mono_ands = (1 << c_chunks) - c_chunks - 1
    mono_naive = 2 * mono_ands
    # Wire-mask reuse: C-1 singletons m_{eq_1..7}, deg>=2 m^U not containing
    # eq_{C-1} (2^{C-2} - 1 - (C - 2)), and all Gamma^{(0..C-2)} (2^{C-1} - 1).
    mono_reuse = (
        (c_chunks - 1)
        + ((1 << (c_chunks - 2)) - 1 - (c_chunks - 2))
        + ((1 << (c_chunks - 1)) - 1)
    )
    assert (mono_ands, mono_naive, mono_reuse) == (247, 494, 191)
    assert oh_ands + mono_ands == 672
    assert oh_naive + mono_naive == 1344
    assert oh_reuse + mono_reuse == 391
    print(
        "[OK] Proposition 7.4 dealerless recurrences & Section 7.4 offline "
        "eval verified (Gamma_W in 2^(C-1)-1 ANDs; one-hot in ceil(log2(w)) "
        "rounds; 672 ANDs -> 1344 naive / 391 mask-reuse bits/peer)"
    )


def verify_active_mac_optimization():
    """Verify Section 7.5 MAC-weighted chunk optima (n=48, ell=64, sigma=64)."""
    span = 47
    ring_bits = 2 * (64 + 64)  # 256 bits = 32 B per authenticated ring word
    bit_bits = 1 + 64  # 65 bits = 8.125 B per authenticated F_2 bit

    def balanced_table_bits(s, c):
        w_lo, delta = divmod(s, c)
        return (c - delta) * (1 << w_lo) + delta * (1 << (w_lo + 1))

    # 2-round Pi_Cmp^act: table bits + (2C-1) mask bits + (1 + 3*2^(C-1)-1) ring
    costs_2r = {}
    for c in range(2, 11):
        auth_bits = balanced_table_bits(span, c) + (2 * c - 1)
        auth_rings = 1 + (3 * (1 << (c - 1)) - 1)
        costs_2r[c] = (auth_bits * bit_bits + auth_rings * ring_bits) / 8.0
    best_2r = min(costs_2r, key=costs_2r.get)
    assert best_2r == 7
    assert costs_2r[5] == 30729.125
    assert costs_2r[7] == 12489.625

    # 3-round Pi_Cmp^(3),act: table + (2^C-1) merged + (2C-1) mask + 1 daBit bit
    # plus 2 authenticated ring words (r and arithmetic half of daBit).
    costs_3r = {}
    for c in range(2, 12):
        auth_bits = (
            balanced_table_bits(span, c) + ((1 << c) - 1) + (2 * c - 1) + 1
        )
        costs_3r[c] = (auth_bits * bit_bits + 2 * ring_bits) / 8.0
    best_3r = min(costs_3r, key=costs_3r.get)
    assert best_3r == 8
    assert costs_3r[8] == 6165.875
    print(
        "[OK] Section 7.5 MAC-weighted optimization verified "
        f"(2R opt C={best_2r}: {costs_2r[best_2r]:.3f} B vs C=5: "
        f"{costs_2r[5]:.3f} B; 3R opt C={best_3r}: {costs_3r[best_3r]:.3f} B)"
    )


def verify_breakeven_table():
    """Verify Table 4 break-even batch sizes b* at n = 48, N = 3."""
    lan_bw_d = 0.1e-3 * (10e9 / 8.0)  # 125,000 B
    wan_bw_d = 20e-3 * (100e6 / 8.0)  # 250,000 B
    # (proto_r, proto_on, proto_dlr, base_r, base_on, base_dlr, lan_b, wan_b)
    cases = [
        (2, 9.125, 824.0, 8, 29.625, 26.75, 992, 1983),
        (3, 10.0, 104.0, 8, 29.625, 26.75, 16447, 32895),
        (2, 9.125, 824.0, 6, 12.625, 39.875, 643, 1287),
        (3, 10.0, 104.0, 6, 12.625, 39.875, 6369, 12739),
        (2, 9.125, 824.0, 4, 11.625, 45.625, 323, 647),
        (3, 10.0, 104.0, 4, 11.625, 45.625, 2268, 4535),
    ]
    for pr, pon, pdlr, br, bon, bdlr, exp_lan, exp_wan in cases:
        dr = br - pr
        dbytes = (pdlr - bdlr) + 2.0 * (pon - bon)
        assert round(dr * lan_bw_d / dbytes) == exp_lan
        assert round(dr * wan_bw_d / dbytes) == exp_wan
    print(
        "[OK] Table 4 break-even batch sizes verified against all 3 baselines"
    )


def main():
    """Run all standalone bound verifications."""
    verify_theorem_reachable_c(max_c=4)
    verify_theorem_reachable_d()
    verify_theorem_ring_borrow(max_c=4)
    verify_z4_witnesses()
    verify_dealerless_improvements()
    verify_active_mac_optimization()
    verify_breakeven_table()


if __name__ == "__main__":
    main()
