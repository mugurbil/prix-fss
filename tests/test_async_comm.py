#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import time
import unittest

import jax.numpy as jnp
import numpy as np

import prix
from prix.communicator import AsyncCommHandle
from prix.communicator import get
from prix.runtime.launcher import MultiProcessLauncher


def _worker_async_all_reduce():
    comm = get()
    rank = comm.get_rank()

    # 1. Basic async all_reduce
    val = jnp.array([10.0 * (rank + 1), 20.0 * (rank + 1)], dtype=jnp.float32)
    handle = comm.all_reduce(val, op="sum", async_op=True)
    assert isinstance(handle, AsyncCommHandle)

    # Do some local computation while communication is pending
    local_calc = jnp.sum(val**2)

    # Complete communication
    res = handle.wait()
    expected = jnp.array(
        [30.0, 60.0], dtype=jnp.float32
    )  # 10*1 + 10*2, 20*1 + 20*2
    np.testing.assert_allclose(np.asarray(res), np.asarray(expected), atol=1e-5)
    assert local_calc > 0

    # 2. Out-of-order waits on multiple in-flight collectives
    val0 = jnp.array([1.0, 2.0], dtype=jnp.float32) * (rank + 1)
    val1 = jnp.array([100.0, 200.0], dtype=jnp.float32) * (rank + 1)

    h0 = comm.all_reduce(val0, op="sum", async_op=True)
    h1 = comm.all_reduce(val1, op="sum", async_op=True)

    # Wait for h1 before h0!
    res1 = h1.wait()
    res0 = h0.wait()

    np.testing.assert_allclose(
        np.asarray(res0), np.array([3.0, 6.0], dtype=np.float32), atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(res1), np.array([300.0, 600.0], dtype=np.float32), atol=1e-5
    )

    # 3. Async broadcast
    b_val = (
        jnp.array([42.0, 99.0], dtype=jnp.float32)
        if rank == 0
        else jnp.zeros(2, dtype=jnp.float32)
    )
    b_handle = comm.broadcast(b_val, src=0, async_op=True)
    assert isinstance(b_handle, AsyncCommHandle)
    b_res = b_handle.wait()
    np.testing.assert_allclose(
        np.asarray(b_res), np.array([42.0, 99.0], dtype=np.float32), atol=1e-5
    )

    # 4. Async reduce
    r_val = jnp.array([5.0, 7.0], dtype=jnp.float32) * (rank + 1)
    r_handle = comm.reduce(r_val, dst=1, op="sum", async_op=True)
    r_res = r_handle.wait()
    if rank == 1:
        np.testing.assert_allclose(
            np.asarray(r_res),
            np.array([15.0, 21.0], dtype=np.float32),
            atol=1e-5,
        )
    else:
        assert r_res is None

    # 5. Async all_gather
    g_val = jnp.array([float(rank + 1)], dtype=jnp.float32)
    g_handle = comm.all_gather(g_val, async_op=True)
    g_res = g_handle.wait()
    assert len(g_res) == 2
    np.testing.assert_allclose(
        np.asarray(g_res[0]), np.array([1.0], dtype=np.float32), atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(g_res[1]), np.array([2.0], dtype=np.float32), atol=1e-5
    )

    # 6. Async int64 all_reduce (SHM fast-pipe path) + >4 concurrent slots
    # (PIPE-5)
    i_val = jnp.array([1000 * (rank + 1), 2000 * (rank + 1)], dtype=jnp.int64)
    i_h0 = comm.all_reduce(i_val, op="sum", async_op=True)
    i_res = i_h0.wait()
    np.testing.assert_allclose(
        np.asarray(i_res), np.array([3000, 6000], dtype=np.int64)
    )

    many_handles = [
        comm.all_reduce(
            jnp.array([k * 10 * (rank + 1)], dtype=jnp.int64),
            op="sum",
            async_op=True,
        )
        for k in range(1, 9)
    ]
    for k, h in enumerate(many_handles, start=1):
        np.testing.assert_allclose(
            np.asarray(h.wait()), np.array([k * 30], dtype=np.int64)
        )

    # 7. Batched async all_reduce
    b1 = jnp.array([1.0, 2.0], dtype=jnp.float32) * (rank + 1)
    b2 = jnp.array([10.0, 20.0], dtype=jnp.float32) * (rank + 1)
    batched_h = comm.all_reduce([b1, b2], op="sum", batched=True, async_op=True)
    batched_res = batched_h.wait()
    np.testing.assert_allclose(
        np.asarray(batched_res[0]),
        np.array([3.0, 6.0], dtype=np.float32),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(batched_res[1]),
        np.array([30.0, 60.0], dtype=np.float32),
        atol=1e-5,
    )

    # 8. Non-blocking is_completed() polling (PIPE-2)
    p_val = jnp.array([7.0 * (rank + 1)], dtype=jnp.float32)
    p_h = comm.all_reduce(p_val, op="sum", async_op=True)
    deadline = time.monotonic() + 5.0
    while not p_h.is_completed() and time.monotonic() < deadline:
        time.sleep(1e-3)
    assert p_h.is_completed()
    np.testing.assert_allclose(
        np.asarray(p_h.wait()), np.array([21.0], dtype=np.float32), atol=1e-5
    )

    # 9. Malicious transcript audit with out-of-order async waits across ranks
    # (PIPE-1)
    with prix.diagnostics.security.malicious_audit() as auditor:
        a0 = jnp.array([11 * (rank + 1), 22 * (rank + 1)], dtype=jnp.int64)
        a1 = jnp.array([33 * (rank + 1), 44 * (rank + 1)], dtype=jnp.int64)
        ah0 = comm.all_reduce(a0, op="sum", async_op=True)
        ah1 = comm.all_reduce(a1, op="sum", async_op=True)
        if rank == 0:
            # Rank 0 waits out of order (ah1 then ah0), Rank 1 waits in order
            # (ah0 then ah1).
            r1 = ah1.wait()
            r0 = ah0.wait()
        else:
            r0 = ah0.wait()
            r1 = ah1.wait()
        np.testing.assert_allclose(
            np.asarray(r0), np.array([33, 66], dtype=np.int64)
        )
        np.testing.assert_allclose(
            np.asarray(r1), np.array([99, 132], dtype=np.int64)
        )
    assert auditor.num_events == 2


def _worker_async_array():
    x = prix.array([[1.0, 2.0], [3.0, 4.0]], src=0)
    y = prix.array([[10.0, 20.0], [30.0, 40.0]], src=1)
    z = x + y

    # Async reveal and reconstruct
    h_reveal = z.reveal(async_op=True)
    assert isinstance(h_reveal, AsyncCommHandle)
    rev = h_reveal.wait()
    assert rev is not None

    h_rec = z.reconstruct(async_op=True)
    assert isinstance(h_rec, AsyncCommHandle)
    res = h_rec.wait()
    np.testing.assert_allclose(
        np.asarray(res),
        np.array([[11.0, 22.0], [33.0, 44.0]], dtype=np.float32),
        atol=1e-4,
    )


def _worker_shm_multi_dtype_and_all_gather():
    c = get()
    c.set_verbosity(True)
    rank = c.get_rank()
    ws = c.get_world_size()

    # Multi-dtype all_reduce with modular wrap-around + exact byte accounting.
    cases = (
        (np.uint8, np.array([200, 250, 7], dtype=np.uint8)),
        (np.uint16, np.array([60000, 65000, 5], dtype=np.uint16)),
        (np.uint32, np.array([0xFFFFFFF0, 17, 3], dtype=np.uint32)),
        (np.int64, np.array([12345, -6789, 1], dtype=np.int64)),
    )
    for dt, base in cases:
        arr = jnp.asarray((base * (rank + 1)).astype(dt))
        c.reset_communication_stats()
        res_sync = c.all_reduce(arr, op="sum", async_op=False)
        sync_bytes = int(c.comm_bytes)
        res_async = c.all_reduce(arr, op="sum", async_op=True).wait()
        self_sum = np.zeros_like(base, dtype=dt)
        with np.errstate(over="ignore"):
            for r in range(ws):
                self_sum = (self_sum + (base * (r + 1)).astype(dt)).astype(dt)
        self_arr = np.asarray(res_sync)
        assert self_arr.dtype == np.dtype(dt)
        assert np.asarray(res_async).dtype == np.dtype(dt)
        np.testing.assert_array_equal(self_arr, self_sum)
        np.testing.assert_array_equal(np.asarray(res_async), self_sum)
        # Verify byte accounting matches reduced tensor payload per peer.
        assert sync_bytes == (ws - 1) * int(arr.nbytes)

    if ws == 2:
        for dt in (np.int64, np.uint32, np.uint16, np.uint8):
            val = jnp.asarray(np.arange(1, 6, dtype=dt) * (rank + 1), dtype=dt)
            c.reset_communication_stats()
            g_sync = c.all_gather(val, async_op=False)
            g_bytes = int(c.comm_bytes)
            g_async = c.all_gather(val, async_op=True).wait()
            assert len(g_sync) == 2 and len(g_async) == 2
            for rk in (0, 1):
                exp = np.arange(1, 6, dtype=dt) * (rk + 1)
                np.testing.assert_array_equal(np.asarray(g_sync[rk]), exp)
                np.testing.assert_array_equal(np.asarray(g_async[rk]), exp)
                assert np.asarray(g_sync[rk]).dtype == np.dtype(dt)
            assert g_bytes == int(val.nbytes)

        empty = jnp.zeros((0,), dtype=np.uint16)
        g_empty = c.all_gather(empty, async_op=True).wait()
        assert len(g_empty) == 2
        assert tuple(g_empty[0].shape) == (0,)
        assert np.asarray(g_empty[0]).dtype == np.dtype(np.uint16)


class TestAsyncComm(unittest.TestCase):
    def test_tcp_async_operations(self):
        launcher = MultiProcessLauncher(
            2, _worker_async_all_reduce, None, transport="tcp"
        )
        launcher.start()
        launcher.join()
        launcher.terminate()

    def test_shm_async_operations(self):
        launcher = MultiProcessLauncher(
            2, _worker_async_all_reduce, None, transport="shm"
        )
        launcher.start()
        launcher.join()
        launcher.terminate()

    def test_async_array_reconstruct(self):
        launcher = MultiProcessLauncher(
            2, _worker_async_array, None, transport="tcp"
        )
        launcher.start()
        launcher.join()
        launcher.terminate()

    def test_shm_and_mailbox_multi_dtype_and_all_gather(self):
        l2 = MultiProcessLauncher(
            2, _worker_shm_multi_dtype_and_all_gather, None, transport="shm"
        )
        l2.start()
        l2.join()
        l2.terminate()

        prix.run(
            _worker_shm_multi_dtype_and_all_gather,
            world_size=3,
            mode="crypten",
        )


if __name__ == "__main__":
    unittest.main()
