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


if __name__ == "__main__":
    unittest.main()
