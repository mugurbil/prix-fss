#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression tests for high-severity bugs fixed during codebase audit."""

import threading
import unittest

import jax
import jax.numpy as jnp
import numpy as np

import prix
import prix.communicator as comm
from prix.config import cfg
from prix.encoder import encode
import prix.nn as nn

# ---------------------------------------------------------------------------
# Module-level workers (safe under spawn)
# ---------------------------------------------------------------------------


def _worker_pad_private():
    x = prix.array(np.array([1.0, 2.0], dtype=np.float32), src=0)
    v = prix.array(np.float32(3.5), src=1)
    y = x.pad((1, 2), value=v)
    return np.asarray(y.reconstruct())


def _worker_custom_cmp_ltz_abs_lt():
    from prix import comparisons
    from prix.step import step_cmp

    def _custom_ltz(x, nbits=None, widen=False):
        return step_cmp(x, "ltz")

    prix.register_comparison(
        "test_custom_cmp",
        ltz=_custom_ltz,
        overwrite=True,
    )
    try:
        vals = np.array([-4.0, -3.99, 0.0, 3.99, 4.0], dtype=np.float32)
        x = prix.array(vals, src=0)
        with cfg.temp_override({"mpc.cmp": "test_custom_cmp"}):
            is_neg, in_band = comparisons.ltz_and_abs_lt(x, 4.0)
        return np.asarray(is_neg.reconstruct()), np.asarray(
            in_band.reconstruct()
        )
    finally:
        prix.unregister_comparison("test_custom_cmp")


def _worker_ptype_guards():
    a_bin = prix.array(
        np.array([5, 3], dtype=np.int64),
        src=0,
        precision=0,
        ptype=prix.Ptype.binary,
    )
    b_bin = prix.array(
        np.array([2, 1], dtype=np.int64),
        src=0,
        precision=0,
        ptype=prix.Ptype.binary,
    )
    a_arith = prix.array(np.array([5.0, 3.0], dtype=np.float32), src=0)

    errors = {}
    for name, fn in [
        ("bin_sub", lambda: a_bin - b_bin),
        ("bin_mul", lambda: a_bin * b_bin),
        ("bin_mul_int", lambda: a_bin * 3),
        ("bin_div", lambda: a_bin / 2),
        ("bin_neg", lambda: -a_bin),
        ("bin_sq", lambda: a_bin.square()),
        ("mixed_add_ab", lambda: a_arith + b_bin),
        ("mixed_add_ba", lambda: a_bin + a_arith),
        ("mixed_sub", lambda: a_arith - b_bin),
        ("mixed_mul", lambda: a_arith * b_bin),
    ]:
        try:
            fn()
            errors[name] = False
        except TypeError:
            errors[name] = True
    return errors


def _worker_max_pairwise_no_argmax():
    x = prix.array(
        np.array([[1.0, 4.0, 2.0], [-3.0, -1.0, -5.0]], dtype=np.float32),
        src=0,
    )
    with cfg.temp_override({"functions.max.method": "pairwise"}):
        res = x.max(dim=-1, keepdim=False, return_argmax=False)
    is_array = isinstance(res, prix.Array)
    return is_array, np.asarray(res.reconstruct())


def _worker_flash_softmax_long():
    from prix.nn.experimental.flash_attention import tiled_online_softmax

    rng = np.random.RandomState(0)
    scores_np = (rng.randn(1, 1, 2, 128) * 0.25).astype(np.float32)
    scores = prix.array(scores_np, src=0)
    probs = tiled_online_softmax(scores, block_size=64)
    return np.asarray(probs.reconstruct()), scores_np


def _worker_int8_make_public():
    from prix.nn.experimental.quantized import Int8Linear

    layer = Int8Linear(4, 3, private_weights=True)
    layer.make_private(src=0)
    layer.make_public()
    return isinstance(layer.w_scale, jax.Array), tuple(layer.w_scale.shape)


def _worker_custom_inv_sqrt():
    def _half_inv_sqrt(x):
        return x * 0.0 + 0.5

    prix.register_approximation("inv_sqrt", "test_inv_sqrt", _half_inv_sqrt)
    try:
        x = prix.array(np.array([4.0, 4.0], dtype=np.float32), src=0)
        with cfg.temp_override({"functions.inv_sqrt.method": "test_inv_sqrt"}):
            y1 = x.inv_sqrt()
            y2 = x.inv_sqrt(_out_scale=3.0)
        return np.asarray(y1.reconstruct()), np.asarray(y2.reconstruct())
    finally:
        prix.unregister_approximation("inv_sqrt", "test_inv_sqrt")


def _worker_mixed_cat():
    from prix.nn.experimental.rag import _cat_mixed
    from prix.nn.generation import _cat as gen_cat

    priv = prix.array(np.ones((1, 2, 3), dtype=np.float32), src=0)
    pub = jnp.full((1, 1, 3), 2.0, dtype=jnp.float32)
    r1 = gen_cat([pub, priv], axis=1)
    r2 = _cat_mixed([priv, pub], dim=1)
    return np.asarray(r1.reconstruct()), np.asarray(r2.reconstruct())


def _worker_torch_sdpa_masks():
    import torch
    import torch.nn as tnn
    import torch.nn.functional as tnf

    class _SDPA(tnn.Module):
        def forward(self, q, k, v, mask):
            return tnf.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    q_np = np.zeros((1, 1, 1, 2), dtype=np.float32)
    k_np = np.zeros((1, 1, 2, 2), dtype=np.float32)
    v_np = np.array([[[[10.0, 0.0], [0.0, 20.0]]]], dtype=np.float32)

    # Boolean mask: True = attend to key 0, False = mask out key 1.
    bool_mask = torch.tensor([[[[True, False]]]])
    float_mask = torch.tensor([[[[0.0, float("-inf")]]]])

    mod = _SDPA().eval()
    ref_bool = mod(
        torch.from_numpy(q_np),
        torch.from_numpy(k_np),
        torch.from_numpy(v_np),
        bool_mask,
    ).numpy()
    ref_float = mod(
        torch.from_numpy(q_np),
        torch.from_numpy(k_np),
        torch.from_numpy(v_np),
        float_mask,
    ).numpy()

    p_mod = nn.from_pytorch(mod, backend="fx")
    q_p = prix.array(q_np, src=0)
    k_p = prix.array(k_np, src=0)
    v_p = prix.array(v_np, src=0)

    out_bool = np.asarray(p_mod(q_p, k_p, v_p, bool_mask).reconstruct())
    out_float = np.asarray(p_mod(q_p, k_p, v_p, float_mask).reconstruct())
    return out_bool, ref_bool, out_float, ref_float


def _worker_he_autograd_rejected():
    lin = nn.Linear(4, 3)
    lin.make_private(src=1)
    x = prix.array(np.ones((2, 4), dtype=np.float32), src=0, requires_grad=True)
    with cfg.temp_override({"mpc.he_linear": True}):
        try:
            lin(x)
            return False
        except NotImplementedError:
            return True


def _worker_cat_stack_kwargs_autograd():
    a = prix.array(
        np.array([1.0, 2.0], dtype=np.float32), src=0, requires_grad=True
    )
    b = prix.array(
        np.array([3.0, 4.0], dtype=np.float32), src=0, requires_grad=True
    )
    c = prix.Array.cat(tensors=[a, b], dim=0)
    w = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    (c * w).sum().backward()
    ga_cat = np.asarray(a.grad.reconstruct())
    gb_cat = np.asarray(b.grad.reconstruct())

    a2 = prix.array(
        np.array([1.0, 2.0], dtype=np.float32), src=0, requires_grad=True
    )
    b2 = prix.array(
        np.array([3.0, 4.0], dtype=np.float32), src=0, requires_grad=True
    )
    s = prix.Array.stack(tensors=[a2, b2], dim=0)
    w2 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    (s * w2).sum().backward()
    ga_stack = np.asarray(a2.grad.reconstruct())
    gb_stack = np.asarray(b2.grad.reconstruct())
    return ga_cat, gb_cat, ga_stack, gb_stack


def _worker_max_pool2d_narrow_cmp_autograd():
    x = prix.array(
        np.full((1, 1, 2, 2), -1.0, dtype=np.float32),
        src=0,
        requires_grad=True,
    )
    with cfg.temp_override({"mpc.cmp_bits": 32}):
        y = x.max_pool2d(kernel_size=2, stride=1, padding=1)
        y.sum().backward()
    return np.asarray(y.reconstruct()), np.asarray(x.grad.reconstruct())


def _worker_log_softmax_bwd():
    x_np = np.array([[3.0, -1.0, -2.0]], dtype=np.float32)
    x = prix.array(x_np, src=0, requires_grad=True)
    ls = x.log_softmax(dim=-1)
    target = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    loss = -(ls * target).sum()
    loss.backward()
    return np.asarray(x.grad.reconstruct())


def _worker_async_tag_isolation():
    c = comm.get()
    rank = c.get_rank()
    # Start a tagged async all_reduce, then exchange an untagged send_obj /
    # recv_obj before waiting on the async handle.
    ar_val = jnp.array([10 + rank], dtype=jnp.int64)
    handle = c.all_reduce(ar_val, op="sum", async_op=True)
    other = 1 - rank
    c.send_obj({"hello": rank}, dst=other)
    got_obj = c.recv_obj(src=other)
    ar_out = np.asarray(handle.wait())
    return got_obj, ar_out


def _worker_thread_gather_ready():
    c = comm.get()
    rank = c.get_rank()
    val = jnp.array([rank + 1], dtype=jnp.int64)
    h_g = c.gather(val, dst=0, async_op=True)
    c.barrier()
    g_ready = h_g.is_completed()
    g_out = h_g.wait()

    h_ag = c.all_gather(val, async_op=True)
    c.barrier()
    ag_ready = h_ag.is_completed()
    ag_out = h_ag.wait()
    return g_ready, ag_ready, [int(np.asarray(x)[0]) for x in ag_out], g_out


def _worker_adaptive_max_pool_identity():
    x = prix.array(np.ones((1, 2, 4, 4), dtype=np.float32), src=0)
    _, idx = x.adaptive_max_pool2d((4, 4), return_indices=True)
    y_h = x.adaptive_avg_pool2d((None, 2))
    return idx.shape, y_h.shape


def _worker_secondary_autograd():
    # pad(..., value=private_array)
    x = prix.array(
        np.array([1.0, 2.0], dtype=np.float32), src=0, requires_grad=True
    )
    v = prix.array(np.float32(3.0), src=0, requires_grad=True)
    y = x.pad((1, 2), value=v)
    w = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    (y * w).sum().backward()
    gx_pad = np.asarray(x.grad.reconstruct())
    gv_pad = float(np.asarray(v.grad.reconstruct()))

    # cross_entropy with private target
    logits = prix.array(
        np.array([[1.0, 2.0]], dtype=np.float32), src=0, requires_grad=True
    )
    tgt = prix.array(
        np.array([[0.3, 0.7]], dtype=np.float32), src=0, requires_grad=True
    )
    logits.cross_entropy(tgt).backward()
    gt_xent = np.asarray(tgt.grad.reconstruct())

    # binary_cross_entropy_with_logits with private target
    logits2 = prix.array(
        np.array([[0.5, -1.5]], dtype=np.float32), src=0, requires_grad=True
    )
    tgt2 = prix.array(
        np.array([[1.0, 0.0]], dtype=np.float32), src=0, requires_grad=True
    )
    logits2.binary_cross_entropy_with_logits(tgt2).backward()
    gt_bce = np.asarray(tgt2.grad.reconstruct())
    return gx_pad, gv_pad, gt_xent, gt_bce


def _worker_tcp_trace_comm_bytes(trace_on):
    c = comm.get()
    c.set_verbosity(True)
    with cfg.temp_override({"debug.trace_comm": bool(trace_on)}):
        c.reset_communication_stats()
        x = prix.array(np.ones((4, 4), dtype=np.float32), src=0)
        y = prix.array(np.ones((4, 4), dtype=np.float32), src=1)
        _ = (x * y).reconstruct()
        return int(c.comm_bytes)


def _worker_breakdown_mode():
    from prix.diagnostics import breakdown

    x = prix.array(np.ones((2, 2), dtype=np.float32), src=0)
    with breakdown() as bd:
        _ = (x + x).reconstruct()
    return bd.result.mode


def _worker_offline_inproc_step():
    x = prix.array(np.array([1.5, -2.0], dtype=np.float32), src=0)
    y = prix.array(np.array([2.0, 3.0], dtype=np.float32), src=1)
    return np.asarray((x * y).reconstruct())


def _worker_offline_inproc_party():
    import prix.dealer as dealer

    setup = dealer.receive_setup()
    bundle = dealer.receive()
    dealer.bind_setup(setup)
    with dealer.replay(bundle):
        return _worker_offline_inproc_step()


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


class TestAuditRegressions(unittest.TestCase):
    def test_encode_narrow_numpy_integers(self):
        for dt in (
            np.int8,
            np.int16,
            np.int32,
            np.uint8,
            np.uint16,
            np.uint32,
        ):
            val = dt(7)
            got = int(encode(val, precision=16).item())
            self.assertEqual(got, 7 * (1 << 16), f"failed for {dt}")
        got_big = int(encode(np.int32(100000), precision=16).item())
        self.assertEqual(got_big, 100000 * (1 << 16))
        got_f16 = int(encode(np.float16(1.5), precision=16).item())
        self.assertEqual(got_f16, int(round(1.5 * (1 << 16))))

    def test_register_preset_mixed_dotted_and_nested(self):
        from prix.config.config import _expand_dotted_dict

        expanded = _expand_dotted_dict(
            {
                "functions.gelu.method": "poly",
                "functions": {"gelu": {"haar_size_bits": 8}},
            }
        )
        self.assertEqual(expanded["functions"]["gelu"]["method"], "poly")
        self.assertEqual(expanded["functions"]["gelu"]["haar_size_bits"], 8)

    def test_pad_private_array(self):
        res = prix.run(_worker_pad_private, world_size=2, mode="step")
        np.testing.assert_allclose(res, [3.5, 1.0, 2.0, 3.5, 3.5], atol=1e-3)

    def test_custom_cmp_ltz_and_abs_lt_strict_boundary(self):
        is_neg, in_band = prix.run(
            _worker_custom_cmp_ltz_abs_lt, world_size=2, mode="step"
        )
        np.testing.assert_allclose(is_neg, [1, 1, 0, 0, 0], atol=1e-3)
        np.testing.assert_allclose(in_band, [0, 1, 1, 1, 0], atol=1e-3)

    def test_ptype_guards(self):
        errors = prix.run(_worker_ptype_guards, world_size=2, mode="step")
        for op_name, raised in errors.items():
            self.assertTrue(raised, f"expected TypeError for {op_name}")

    def test_max_pairwise_return_argmax_false(self):
        is_array, vals = prix.run(
            _worker_max_pairwise_no_argmax, world_size=2, mode="step"
        )
        self.assertTrue(is_array)
        np.testing.assert_allclose(vals, [4.0, -1.0], atol=1e-3)

    def test_tiled_online_softmax_long_sequence(self):
        probs, scores_np = prix.run(
            _worker_flash_softmax_long, world_size=2, mode="spline"
        )
        row_sums = probs.sum(axis=-1)
        np.testing.assert_allclose(row_sums, np.ones_like(row_sums), atol=5e-2)
        ref = np.asarray(jax.nn.softmax(scores_np, axis=-1))
        np.testing.assert_allclose(probs, ref, atol=5e-3)

    def test_int8_linear_make_public(self):
        is_jax, shape = prix.run(
            _worker_int8_make_public, world_size=2, mode="step"
        )
        self.assertTrue(is_jax)
        self.assertEqual(shape, (3,))

    def test_custom_inv_sqrt_plugin(self):
        y1, y2 = prix.run(_worker_custom_inv_sqrt, world_size=2, mode="step")
        np.testing.assert_allclose(y1, [0.5, 0.5], atol=1e-3)
        np.testing.assert_allclose(y2, [1.5, 1.5], atol=1e-3)

    def test_mixed_cat_helpers(self):
        r1, r2 = prix.run(_worker_mixed_cat, world_size=2, mode="step")
        self.assertEqual(r1.shape, (1, 3, 3))
        self.assertEqual(r2.shape, (1, 3, 3))
        np.testing.assert_allclose(r1[0, 0], [2.0, 2.0, 2.0], atol=1e-3)
        np.testing.assert_allclose(r2[0, 2], [2.0, 2.0, 2.0], atol=1e-3)

    def test_torch_sdpa_bool_and_float_masks(self):
        out_bool, ref_bool, out_float, ref_float = prix.run(
            _worker_torch_sdpa_masks, world_size=2, mode="step"
        )
        np.testing.assert_allclose(out_bool, ref_bool, atol=5e-2)
        np.testing.assert_allclose(out_float, ref_float, atol=5e-2)

    def test_symbolic_estimate_cost_metashare_modules(self):
        from prix.diagnostics import estimate_cost
        from prix.diagnostics import estimate_training_cost
        from prix.models.inkling import TINY_INKLING
        from prix.models.inkling import InklingTextModel
        from prix.nn.attention import MLAttention
        from prix.nn.experimental.quantized import Int8Linear

        mla = MLAttention(
            dim=16,
            n_heads=2,
            kv_lora_rank=8,
            qk_nope_dim=4,
            qk_rope_dim=4,
            v_dim=4,
            max_len=16,
        )
        rep_mla = estimate_cost(mla, (1, 4, 16), mode="spline")
        self.assertGreater(rep_mla.rounds, 0)

        ink = InklingTextModel(TINY_INKLING)
        rep_ink = estimate_cost(ink, (1, 4, TINY_INKLING.dim), mode="spline")
        self.assertGreater(rep_ink.rounds, 0)

        q_lin = Int8Linear(8, 4, private_weights=False)
        rep_q = estimate_cost(q_lin, (2, 8), mode="step")
        self.assertGreaterEqual(rep_q.rounds, 0)

        conv = nn.Conv2d(2, 3, kernel_size=3, padding=1)
        rep_conv = estimate_training_cost(conv, (1, 2, 4, 4), mode="step")
        self.assertGreater(rep_conv.rounds, 0)

    def test_he_autograd_rejected(self):
        rejected = prix.run(
            _worker_he_autograd_rejected, world_size=2, mode="step"
        )
        self.assertTrue(rejected)

    def test_cat_stack_kwargs_autograd(self):
        ga_cat, gb_cat, ga_stack, gb_stack = prix.run(
            _worker_cat_stack_kwargs_autograd, world_size=2, mode="step"
        )
        np.testing.assert_allclose(ga_cat, [1.0, 2.0], atol=1e-2)
        np.testing.assert_allclose(gb_cat, [3.0, 4.0], atol=1e-2)
        np.testing.assert_allclose(ga_stack, [1.0, 2.0], atol=1e-2)
        np.testing.assert_allclose(gb_stack, [3.0, 4.0], atol=1e-2)

    def test_max_pool2d_narrow_cmp_autograd(self):
        y, gx = prix.run(
            _worker_max_pool2d_narrow_cmp_autograd,
            world_size=2,
            mode="step",
        )
        np.testing.assert_allclose(y, np.full((1, 1, 3, 3), -1.0), atol=1e-2)
        np.testing.assert_allclose(gx.sum(), 9.0, atol=0.1)

    def test_log_softmax_bwd_clamped(self):
        grad = prix.run(_worker_log_softmax_bwd, world_size=2, mode="curl")
        x_np = np.array([[3.0, -1.0, -2.0]], dtype=np.float32)
        sm = np.asarray(jax.nn.softmax(x_np, axis=-1))
        ref = sm - np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(grad, ref, atol=0.1)

    def test_async_tag_isolation_shm_and_inproc(self):
        for runner in (prix.run, prix.simulate):
            got_obj, ar_out = runner(
                _worker_async_tag_isolation, world_size=2, mode="step"
            )
            self.assertEqual(got_obj, {"hello": 1})
            np.testing.assert_array_equal(ar_out, [21])

    def test_thread_gather_all_gather_is_completed(self):
        g_ready, ag_ready, ag_out, _ = prix.simulate(
            _worker_thread_gather_ready, world_size=2, mode="step"
        )
        self.assertTrue(g_ready)
        self.assertTrue(ag_ready)
        self.assertEqual(ag_out, [1, 2])

    def test_offline_dealer_inproc_thread_safe(self):
        import copy

        import prix.dealer as dealer

        saved = copy.deepcopy(cfg.config)
        try:
            cfg.load_config("step")
            with cfg.temp_override(
                {"mpc.dealer": "offline", "mpc.simulated_dealer": True}
            ):
                tr = dealer.trace(_worker_offline_inproc_step, world_size=2)
                res = prix.simulate(
                    _worker_offline_inproc_party,
                    world_size=2,
                    mode="step",
                    dealer=dealer.Job(tr, n=1),
                )
        finally:
            cfg.set_config(saved)
        np.testing.assert_allclose(res, [3.0, -6.0], atol=1e-2)

    def test_forget_inherited_session_preserves_party_local(self):
        from prix.communicator.process_communicator import InProcessCommunicator
        from prix.communicator.thread_communicator import ThreadCommunicator
        from prix.runtime.launcher import _forget_inherited_session
        from prix.runtime.tls import PartyLocal

        _forget_inherited_session()
        self.assertIsInstance(InProcessCommunicator.tls, PartyLocal)
        self.assertIsInstance(ThreadCommunicator._tls, PartyLocal)

    def test_backward_shard_array_no_alias_clobber(self):
        from prix.autograd import engine as autograd

        # Verify shard_array runs on a clone instead of mutating in place.
        calls = []

        import prix.distributed.sharding as sharding_mod

        orig_shard = sharding_mod.shard_array
        mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("tp",))
        s1 = jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec("tp", None)
        )
        s2 = jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec(None, "tp")
        )

        def _spy_shard(arr, sharding):
            calls.append((id(arr), sharding))
            arr.device = sharding
            return arr

        sharding_mod.shard_array = _spy_shard
        try:
            a = prix.Array.from_shares(
                jnp.ones((2, 2), dtype=jnp.int64), precision=0, device=s1
            )
            b = prix.Array.from_shares(
                jnp.ones((2, 2), dtype=jnp.int64), precision=0, device=s2
            )
            a.requires_grad = True
            b.requires_grad = True
            out = prix.Array.from_shares(
                jnp.ones((2, 2), dtype=jnp.int64), precision=0
            )
            shared_g = prix.Array.from_shares(
                jnp.ones((2, 2), dtype=jnp.int64), precision=0
            )
            ctx = autograd.Context((a, b), {})
            ctx.inputs = (a, b)
            autograd._mark(
                out,
                autograd.Node(
                    "fake_add",
                    lambda _c, _g: [(a, shared_g), (b, shared_g)],
                    ctx,
                ),
            )
            autograd._backward(out, shared_g)
            self.assertEqual(len(calls), 2)
            self.assertNotEqual(calls[0][0], calls[1][0])
            self.assertEqual(a.grad.device, s1)
            self.assertEqual(b.grad.device, s2)
            self.assertIsNot(a.grad, b.grad)
        finally:
            sharding_mod.shard_array = orig_shard

    def test_metal_after_fork_disables_gpu(self):
        from prix.runtime import metal_loader

        prev = (
            metal_loader._METAL_LIB,
            metal_loader._METAL_ERROR,
            metal_loader._METAL_GPU_OK,
            dict(metal_loader._METAL_INFO),
        )
        try:
            metal_loader._METAL_GPU_OK = True
            metal_loader._METAL_ERROR = None
            metal_loader._after_fork_in_child()
            self.assertFalse(metal_loader._METAL_GPU_OK)
            self.assertIn("forked child", metal_loader._METAL_ERROR)
            self.assertIsInstance(
                metal_loader._METAL_LOCK, type(threading.Lock())
            )
        finally:
            (
                metal_loader._METAL_LIB,
                metal_loader._METAL_ERROR,
                metal_loader._METAL_GPU_OK,
                info,
            ) = prev
            metal_loader._METAL_INFO.clear()
            metal_loader._METAL_INFO.update(info)

    def test_peer_communicator_barrier_rejects_unexpected_message(self):
        from prix.communicator.peer_communicator import PeerCommunicator

        class _BadPeer(PeerCommunicator):
            def __init__(self):
                super().__init__(rank=0, world_size=2)
                self.sent = []

            def _send_msg(self, src, dst, payload):
                self.sent.append((src, dst, payload))

            def _recv_msg(self, src, dst):
                return "unexpected_payload"

        p = _BadPeer()
        with self.assertRaises(RuntimeError):
            p.barrier()

    def test_array_does_not_expose_registry_helpers(self):
        for name in (
            "register_approximation",
            "unregister_approximation",
            "get_approximation",
            "list_approximations",
        ):
            self.assertFalse(hasattr(prix.Array, name))

    def test_modern_bert_large_layer_count(self):
        from prix.models.modern_bert import ModernBertLarge

        m = ModernBertLarge(seq_len=16, full=False)
        self.assertEqual(len(m.layers), 28)

    def test_plaintext_dropout_conv_and_pool(self):
        x = jnp.ones((2, 3, 6, 6), dtype=jnp.float32)
        d = nn.Dropout(0.5)
        d.eval()
        np.testing.assert_allclose(np.asarray(d(x)), np.asarray(x))
        d1 = nn.Dropout(1.0)
        d1.train()
        np.testing.assert_array_equal(np.asarray(d1(x)), np.zeros_like(x))

        conv2 = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.assertEqual(conv2(x).shape, (2, 4, 6, 6))
        # Default float64 input (jax_enable_x64=True) against float32 weights.
        x64 = jnp.ones((2, 3, 6, 6), dtype=jnp.float64)
        self.assertEqual(conv2(x64).shape, (2, 4, 6, 6))
        conv1 = nn.Conv1d(3, 4, kernel_size=3, padding=1)
        self.assertEqual(
            conv1(jnp.ones((2, 3, 6), jnp.float64)).shape, (2, 4, 6)
        )
        self.assertEqual(nn.AvgPool2d(2)(x).shape, (2, 3, 3, 3))
        self.assertEqual(nn.MaxPool2d(2)(x).shape, (2, 3, 3, 3))
        self.assertEqual(nn.AdaptiveAvgPool2d((None, 3))(x).shape, (2, 3, 6, 3))
        self.assertEqual(nn.AdaptiveMaxPool2d((3, None))(x).shape, (2, 3, 3, 6))

    def test_adaptive_max_pool2d_identity_indices_and_partial_none(self):
        idx_shape, yh_shape = prix.simulate(
            _worker_adaptive_max_pool_identity, world_size=2, mode="step"
        )
        self.assertEqual(idx_shape, (1, 2, 4, 4, 1, 1))
        self.assertEqual(yh_shape, (1, 2, 4, 2))

    def test_moe_shared_expert_uses_activate_override(self):
        from prix.nn.moe import MoE

        called = []

        class _CustomMoE(MoE):
            def _activate(self, gate, up):
                called.append(True)
                return gate * up

        m = _CustomMoE(
            dim=4,
            n_experts=2,
            top_k=1,
            ffn_dim=4,
            n_shared=1,
            shared_ffn_dim=4,
        )
        _ = m(jnp.ones((1, 2, 4), dtype=jnp.float32))
        # At least 2 calls: routed experts + shared expert.
        self.assertGreaterEqual(len(called), 2)

    def test_luts_mem_cache_distinguishes_functions(self):
        from prix.approximations.luts import LookupTables

        LookupTables.generate_haar(
            2,
            4,
            lambda t: t + 1.0,
            "_test_custom_fn",
        )
        t1 = np.asarray(LookupTables.LUTs["_test_custom_fn"]).copy()
        LookupTables.generate_haar(
            2,
            4,
            lambda t: t + 5.0,
            "_test_custom_fn",
        )
        t2 = np.asarray(LookupTables.LUTs["_test_custom_fn"]).copy()
        self.assertFalse(np.array_equal(t1, t2))

    def test_generation_and_training_reports_to_json_with_hardware(self):
        import json

        from prix.diagnostics import estimate_generation_cost
        from prix.diagnostics import estimate_training_cost
        from prix.nn.generation import CachedDecoderLM

        lm = CachedDecoderLM(
            vocab_size=32,
            dim=16,
            n_layers=1,
            n_heads=2,
            n_kv_heads=2,
            ffn_dim=32,
        )
        g_rep = estimate_generation_cost(
            lm,
            prompt_len=4,
            gen_len=2,
            modes=["step"],
            hardware="gpu",
        )
        parsed_g = json.loads(g_rep.to_json())
        self.assertIsInstance(parsed_g["hardware"], dict)

        lin = nn.Linear(4, 2)
        t_rep = estimate_training_cost(
            lin, (2, 4), modes=["step"], hardware="gpu"
        )
        parsed_t = json.loads(t_rep.to_json())
        self.assertIsInstance(parsed_t["hardware"], dict)

    def test_empty_summary_tables_and_verify_truncation_small_n(self):
        from prix.diagnostics.breakdown import BreakdownNode
        from prix.diagnostics.breakdown import CostBreakdown
        from prix.testing.verify import VerificationReport
        from prix.testing.verify import verify_truncation

        rep = VerificationReport("empty", [])
        self.assertIn("empty", rep.summary())
        bd = CostBreakdown(BreakdownNode("root", "root"))
        self.assertIn("Tree", bd.summary(by="tree", top_k=0))
        v = verify_truncation("step_ars", num_points=8)
        self.assertTrue(v.passed)

    def test_infer_matmul_sharding_1d_operands(self):
        from prix.distributed.sharding import infer_matmul_sharding
        from prix.distributed.sharding import infer_triple_devices

        mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("tp",))
        s_2d = jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec("tp", None)
        )
        s_1d = jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec(None)
        )
        out_2d_1d = infer_matmul_sharding(
            mesh, s_2d.spec, (4, 8), s_1d.spec, (8,), (4,)
        )
        self.assertEqual(out_2d_1d.spec, jax.sharding.PartitionSpec("tp"))

        x = prix.Array.from_shares(
            jnp.ones((4, 8), dtype=jnp.int64), precision=0, device=s_2d
        )
        y = prix.Array.from_shares(
            jnp.ones((8,), dtype=jnp.int64), precision=0, device=s_1d
        )
        _, _, dev_c = infer_triple_devices("matmul", x, y)
        self.assertEqual(dev_c.spec, jax.sharding.PartitionSpec("tp"))

    def test_value_and_grad_restores_requires_grad_on_error(self):
        x = prix.Array.from_shares(jnp.ones((2,), dtype=jnp.int64), precision=0)
        self.assertFalse(x.requires_grad)

        def _boom(a, b):
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            prix.value_and_grad(_boom, argnums=(0, 1))(x, x)
        self.assertFalse(x.requires_grad)

    def test_tcp_bandwidth_zero_rejected(self):
        import os

        from prix.communicator.tcp_communicator import _net_emulation

        prev = os.environ.get("PRIX_NET_BANDWIDTH_MBPS")
        os.environ["PRIX_NET_BANDWIDTH_MBPS"] = "0"
        try:
            with self.assertRaises(ValueError):
                _net_emulation()
        finally:
            if prev is None:
                os.environ.pop("PRIX_NET_BANDWIDTH_MBPS", None)
            else:
                os.environ["PRIX_NET_BANDWIDTH_MBPS"] = prev

    def test_tcp_num_streams_removed(self):
        import inspect

        from prix.communicator.tcp_communicator import TCPCommunicator

        self.assertNotIn(
            "num_streams",
            inspect.signature(TCPCommunicator.__init__).parameters,
        )

    def test_secondary_arg_autograd(self):
        gx_pad, gv_pad, gt_xent, gt_bce = prix.simulate(
            _worker_secondary_autograd, world_size=2, mode="step"
        )
        np.testing.assert_allclose(gx_pad, [2.0, 3.0], atol=1e-2)
        np.testing.assert_allclose(gv_pad, 10.0, atol=1e-2)
        ls_ref = np.asarray(
            jax.nn.log_softmax(
                np.array([[1.0, 2.0]], dtype=np.float32), axis=-1
            )
        )
        np.testing.assert_allclose(gt_xent, -ls_ref, atol=5e-2)
        np.testing.assert_allclose(gt_bce, [[-0.25, 0.75]], atol=1e-2)

    def test_tcp_trace_envelope_does_not_inflate_comm_bytes(self):
        b_off = prix.run(
            _worker_tcp_trace_comm_bytes,
            False,
            world_size=2,
            mode="step",
            transport="tcp",
        )
        b_on = prix.run(
            _worker_tcp_trace_comm_bytes,
            True,
            world_size=2,
            mode="step",
            transport="tcp",
        )
        self.assertEqual(b_on, b_off)

    def test_breakdown_sets_mode(self):
        mode_seen = prix.simulate(
            _worker_breakdown_mode, world_size=2, mode="step"
        )
        self.assertEqual(mode_seen, "step")

    def test_spline_vdcf_eval_tiling_matches_untiled(self):
        from unittest import mock

        from prix.fss import fusefss
        from prix.fss import spline

        rng = np.random.RandomState(42)
        n_keys, r_q, nbits, p = 10, 3, 12, 2
        alpha = jnp.asarray(
            rng.randint(0, 1 << nbits, size=(n_keys,)), jnp.uint64
        )
        beta = jnp.asarray(rng.randint(-100, 100, size=(n_keys, p)), jnp.int64)
        k0 = jnp.asarray(rng.randint(0, 1 << 30, size=(2, n_keys)), jnp.uint64)
        k1 = jnp.asarray(rng.randint(0, 1 << 30, size=(2, n_keys)), jnp.uint64)
        x_2d = jnp.asarray(
            rng.randint(0, 1 << nbits, size=(r_q, n_keys)), jnp.uint64
        )
        with cfg.temp_override({"mpc.fss_prg": "chacha12"}):
            cw, vcw, gcw = fusefss.vdcf_gen_jit(alpha, beta, k0, k1, nbits)
            y0_full = np.asarray(
                spline.vdcf_eval_jit(x_2d, k0, cw, vcw, gcw, 0, nbits)
            )
            with mock.patch.object(spline, "_fss_eval_lanes", return_value=9):
                jax.clear_caches()
                y0_tiled = np.asarray(
                    spline.vdcf_eval_jit(x_2d, k0, cw, vcw, gcw, 0, nbits)
                )
            np.testing.assert_array_equal(y0_tiled, y0_full)
            with self.assertRaises(ValueError):
                spline.vdcf_eval_jit(
                    jnp.zeros((7,), dtype=jnp.uint64),
                    k0,
                    cw,
                    vcw,
                    gcw,
                    0,
                    nbits,
                )


if __name__ == "__main__":
    unittest.main()
