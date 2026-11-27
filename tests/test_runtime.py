#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Regression tests for the runtime (communicators, TLS / session binding, network
emulation, communication counters, PeerCommunicator collectives,
speculative benchmark_overlap and core pinning).
"""

import functools
import os
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

import prix
from prix.communicator import tcp_communicator as tcpc


# ------------------------------------------------------- compilation cache
class TestCompilationCache(unittest.TestCase):
    def _config(self, **env):
        """(cache dir, min compile time) after `import prix` with `env`."""
        code = (
            "import jax, prix; c = jax.config; "
            "print(c.jax_compilation_cache_dir, "
            "c.jax_persistent_cache_min_compile_time_secs)"
        )
        base = {
            k: v
            for k, v in os.environ.items()
            if k not in ("JAX_COMPILATION_CACHE_DIR", "PRIX_COMPILATION_CACHE")
        }
        out = subprocess.run(
            [sys.executable, "-c", code],
            env={**base, "JAX_PLATFORMS": "cpu", **env},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        return out[0], float(out[1])

    def test_default_explicit_and_disabled(self):
        with tempfile.TemporaryDirectory() as d:
            path, t = self._config(PRIX_CACHE_DIR=d)
            self.assertEqual((path, t), (os.path.join(d, "jax"), 0.0))
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o700)
            mine = os.path.join(d, "mine")
            self.assertEqual(
                self._config(JAX_COMPILATION_CACHE_DIR=mine), (mine, 0.0)
            )
            self.assertEqual(
                self._config(PRIX_CACHE_DIR=d, PRIX_COMPILATION_CACHE="0"),
                ("None", 1.0),
            )


# -------------------------------------------------------------- shm slot race
def _shm_reorder_party(n_ops):
    """Async openings waited in a different order on each rank (a slot race)."""
    c = prix.comm.get()
    rank = c.get_rank()
    rng = np.random.default_rng(1234 + rank)
    vals = [
        rng.integers(-(2**40), 2**40, size=(64 + 7 * k,), dtype=np.int64)
        for k in range(n_ops)
    ]
    handles = []
    for k in range(n_ops):
        handles.append(c.all_reduce(vals[k], async_op=True))
        if rank == 0 and k >= 2:
            handles[k - 2].wait()  # rank 0 waits eagerly ...
    if rank == 1:
        time.sleep(
            0.2
        )  # ... rank 1 dispatches everything first, then waits in reverse order
        order = list(range(n_ops))[::-1]
    else:
        order = list(range(n_ops))
    out = {}
    for k in order:
        out[k] = np.asarray(handles[k].wait())
    # Peer's inputs, regenerated: every opening must be mine + peer's for op.
    peer_rng = np.random.default_rng(1234 + (1 - rank))
    peer = [
        peer_rng.integers(-(2**40), 2**40, size=(64 + 7 * k,), dtype=np.int64)
        for k in range(n_ops)
    ]
    bad = [
        k for k in range(n_ops) if not np.array_equal(out[k], vals[k] + peer[k])
    ]
    # A mix of shm-sized and oversized payloads must take the same path.
    big = np.full(
        prix.communicator.InProcessCommunicator.SHM_SLOT_ELEMS + 3,
        rank + 1,
        dtype=np.int64,
    )
    h_big = c.all_reduce(big, async_op=True)
    h_small = c.all_reduce(np.array([rank], dtype=np.int64), async_op=True)
    ok_mix = (
        int(np.asarray(h_small.wait())[0]) == 1
        and int(np.asarray(h_big.wait())[0]) == 3
    )
    return bad, ok_mix


class TestShmSlots(unittest.TestCase):
    def test_reordered_async_openings_are_not_corrupted(self):
        bad, ok_mix = prix.run(
            _shm_reorder_party, 12, world_size=2, transport="shm", timeout=300
        )
        self.assertEqual(
            bad,
            [],
            "openings read data of a different operation (slot reuse race)",
        )
        self.assertTrue(ok_mix)


# -------------------------------------------------------------------- counters
def _counter_party():
    c = prix.comm.get()
    rank = c.get_rank()
    c.set_verbosity(True)
    res = {}

    c.reset_communication_stats()
    c.all_reduce(np.zeros(10, dtype=np.int64))
    res["all_reduce"] = (c.comm_rounds, c.comm_bytes, dict(c.comm_bytes_by_dst))

    c.reset_communication_stats()
    c.reduce(np.zeros(10, dtype=np.int64), dst=0)
    res["reduce"] = (c.comm_rounds, c.comm_bytes)

    c.reset_communication_stats()
    h1 = c.all_reduce(np.zeros(4, dtype=np.int64), async_op=True)
    h2 = c.all_reduce(np.zeros(4, dtype=np.int64), async_op=True)
    h1.wait()
    h2.wait()
    res["overlapped"] = (c.comm_rounds, c.comm_bytes)

    c.reset_communication_stats()
    if rank == 0:
        c.send_obj(np.zeros(100, dtype=np.uint8), 1)
    elif rank == 1:
        c.recv_obj(0)
    res["send_obj_uint8"] = (c.comm_rounds, c.comm_bytes)
    c.set_verbosity(False)
    return res


def _check_counters(tc, res, ws):
    rounds, nbytes, by_dst = res["all_reduce"]
    tc.assertEqual(rounds, 1)
    tc.assertEqual(nbytes, 80 * (ws - 1))  # once per destination
    tc.assertEqual(sorted(by_dst), [r for r in range(1, ws)])
    tc.assertEqual(
        res["reduce"], (1, 0)
    )  # rank 0 is the destination: waits, sends nothing
    tc.assertEqual(
        res["overlapped"], (1, 64 * (ws - 1))
    )  # two overlapped openings: one round
    tc.assertEqual(
        res["send_obj_uint8"], (0, 100)
    )  # true dtype size, sender side only


class _CustomError(Exception):
    pass


def _raise_on_rank(rank, error):
    if prix.comm.get().get_rank() == rank:
        raise error
    # The other party blocks in this protocol until the failed party drops.
    return prix.array([1.0, 2.0], src=0).relu().reconstruct()


def _exit_without_report():
    os._exit(3)


def _sigkill_rank0_while_peer_waits():
    import signal

    c = prix.comm.get()
    if c.get_rank() == 0:
        # Close peer sockets first so rank 1 raises ConnectionError before
        # rank 0 finishes exiting with SIGKILL (modeling OOM teardown delay).
        c.close(linger=0)
        time.sleep(0.15)
        os.kill(os.getpid(), signal.SIGKILL)
    return c.broadcast_obj(None, 0)


class TestPartyFailures(unittest.TestCase):
    """prix.run raises what failed in a party, not just a non-zero exit code."""

    def _run(self, *args, **kwargs):
        return prix.run(
            functools.partial(*args),
            world_size=2,
            mode="crypten",
            timeout=120,
            **kwargs,
        )

    def test_builtin_keeps_its_type_message_and_traceback(self):
        for rank in (0, 1):
            with self.assertRaisesRegex(ValueError, "boom") as ctx:
                self._run(_raise_on_rank, rank, ValueError("boom"))
            self.assertIn(
                f"process {rank} failed", str(ctx.exception.__cause__)
            )
            self.assertIn("_raise_on_rank", str(ctx.exception.__cause__))

    def test_other_types_become_runtime_error_naming_them(self):
        with self.assertRaisesRegex(
            RuntimeError, "process 0 failed with _CustomError: boom"
        ):
            self._run(_raise_on_rank, 0, _CustomError("boom"))

    def test_real_error_wins_over_lost_connections(self):
        with self.assertRaisesRegex(KeyError, "boom"):
            self._run(_raise_on_rank, 1, KeyError("boom"))

    def test_spawned_parties_report_too(self):
        with self.assertRaisesRegex(ValueError, "boom"):
            self._run(
                _raise_on_rank, 0, ValueError("boom"), start_method="spawn"
            )

    def test_process_that_reports_nothing_falls_back_to_the_exit_code(self):
        with self.assertRaisesRegex(
            RuntimeError, "exited with non-zero exit code"
        ):
            prix.run(
                _exit_without_report, world_size=2, mode="crypten", timeout=120
            )

    def test_silent_signal_kill_wins_over_peer_connection_error(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._run(_sigkill_rank0_while_peer_waits, transport="tcp")
        msg = str(ctx.exception)
        self.assertIn("process 0", msg)
        self.assertIn("-9", msg)
        self.assertIn("SIGKILL", msg)
        self.assertIn("exited with non-zero exit code", msg)
        self.assertIsNotNone(ctx.exception.__cause__)
        cause = str(ctx.exception.__cause__)
        self.assertIn("ConnectionError: PriX TCP: rank 0 closed", cause)
        self.assertRegex(cause, r"(process 1|Dealer) failed")


class TestCounters(unittest.TestCase):
    def test_tcp_two_parties(self):
        _check_counters(
            self,
            prix.run(
                _counter_party, world_size=2, transport="tcp", timeout=300
            ),
            2,
        )

    def test_shm_two_parties(self):
        _check_counters(
            self,
            prix.run(
                _counter_party, world_size=2, transport="shm", timeout=300
            ),
            2,
        )

    def test_tcp_three_parties(self):
        _check_counters(
            self,
            prix.run(
                _counter_party,
                world_size=3,
                mode="crypten",
                transport="tcp",
                timeout=300,
            ),
            3,
        )


# ------------------------------------------------------------ TLS rank binding
def _make_certs(tmp, names):
    def run(*args):
        subprocess.run(
            ["openssl", *args], check=True, capture_output=True, cwd=tmp
        )

    run(
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-keyout",
        "ca.key",
        "-out",
        "ca.pem",
        "-days",
        "1",
        "-subj",
        "/CN=prix-test-ca",
        "-addext",
        "basicConstraints=critical,CA:TRUE",
        "-addext",
        "keyUsage=critical,keyCertSign,cRLSign",
        "-addext",
        "subjectKeyIdentifier=hash",
    )
    with open(os.path.join(tmp, "leaf.ext"), "w") as f:
        f.write(
            "basicConstraints=critical,CA:FALSE\n"
            "keyUsage=critical,digitalSignature,keyEncipherment\n"
            "extendedKeyUsage=serverAuth,clientAuth\n"
            "subjectKeyIdentifier=hash\n"
            "authorityKeyIdentifier=keyid,issuer\n"
            "subjectAltName=IP:127.0.0.1,DNS:localhost\n"
        )
    for i, cn in enumerate(names):
        run(
            "req",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            f"p{i}.key",
            "-out",
            f"p{i}.csr",
            "-subj",
            f"/CN={cn}",
        )
        run(
            "x509",
            "-req",
            "-in",
            f"p{i}.csr",
            "-CA",
            "ca.pem",
            "-CAkey",
            "ca.key",
            "-CAcreateserial",
            "-out",
            f"p{i}.pem",
            "-days",
            "1",
            "-extfile",
            "leaf.ext",
        )
    return {
        "certfile": os.path.join(tmp, "p{rank}.pem"),
        "keyfile": os.path.join(tmp, "p{rank}.key"),
        "cafile": os.path.join(tmp, "ca.pem"),
    }


def _tls_pair(tls, server_rank, client_rank):
    """TLS connection over a socketpair; returns (server_sock, client_sock)."""
    server_ctx, _ = tcpc._tls_contexts(tls, server_rank)
    _, client_ctx = tcpc._tls_contexts(tls, client_rank)
    a, b = socket.socketpair()
    out = {}

    def srv():
        out["s"] = server_ctx.wrap_socket(a, server_side=True)

    t = threading.Thread(target=srv)
    t.start()
    out["c"] = client_ctx.wrap_socket(b, server_hostname="localhost")
    t.join()
    return out["s"], out["c"]


def _plus_one_party():
    return float(
        np.asarray((prix.array(np.ones(3, np.float32)) + 1).reconstruct()).sum()
    )


@unittest.skipIf(shutil.which("openssl") is None, "openssl CLI not available")
class TestTLSRankBinding(unittest.TestCase):
    def test_certificate_name_must_match_claimed_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            tls = _make_certs(tmp, ["prix-rank-0", "prix-rank-1"])
            s, c = _tls_pair(tls, server_rank=0, client_rank=1)
            tcpc._verify_peer_cert(s, 1, tls)  # client really is rank 1
            tcpc._verify_peer_cert(c, 0, tls)  # server really is rank 0
            with self.assertRaises(ssl.SSLError):
                tcpc._verify_peer_cert(
                    s, 2, tls
                )  # rank 1's certificate cannot claim rank 2
            with self.assertRaises(ssl.SSLError):
                tcpc._verify_peer_cert(c, 1, tls)
            # Pinned fingerprints.
            import hashlib

            fp = hashlib.sha256(s.getpeercert(binary_form=True)).hexdigest()
            tcpc._verify_peer_cert(
                s, 1, dict(tls, fingerprints={1: fp}, peer_name=None)
            )
            with self.assertRaises(ssl.SSLError):
                tcpc._verify_peer_cert(
                    s, 1, dict(tls, fingerprints={1: "00" * 32}, peer_name=None)
                )
            s.close()
            c.close()

    def test_impersonating_rank_fails_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Rank 1 holds a valid CA-signed cert, but it is rank 0's
            # identity. Rank 2 is the online dealer, which needs its own
            # certificate.
            tls = _make_certs(
                tmp, ["prix-rank-0", "prix-rank-0", "prix-rank-2"]
            )
            with self.assertRaises((RuntimeError, TimeoutError)):
                prix.run(
                    _plus_one_party,
                    world_size=2,
                    mode="crypten",
                    transport="tcp",
                    tls=tls,
                    timeout=200,
                )
            good = _make_certs(
                tmp, ["prix-rank-0", "prix-rank-1", "prix-rank-2"]
            )
            self.assertAlmostEqual(
                prix.run(
                    _plus_one_party,
                    world_size=2,
                    mode="crypten",
                    transport="tcp",
                    tls=good,
                    timeout=200,
                ),
                6.0,
                places=3,
            )


# -------------------------------------------------------------- session secret
class TestSessionSecret(unittest.TestCase):
    def test_multi_host_requires_random_session(self):
        with self.assertRaisesRegex(ValueError, "session secret"):
            tcpc.TCPCommunicator(
                0, 2, peers=["127.0.0.1:1", "192.0.2.1:2"], session=""
            )
        with self.assertRaisesRegex(ValueError, "session secret"):
            tcpc.TCPCommunicator(
                0, 2, peers=["127.0.0.1:1", "192.0.2.1:2"], session="short"
            )

    def test_multi_host_requires_tls_or_explicit_opt_out(self):
        peers = ["127.0.0.1:1", "192.0.2.1:2"]
        session = "s" * 32
        with self.assertRaisesRegex(ValueError, "need mutual TLS"):
            tcpc.TCPCommunicator(0, 2, peers=peers, session=session)
        for bad_tls in ({}, True, "", {"certfile": "a"}):
            with self.assertRaisesRegex(ValueError, "must be a dict"):
                tcpc.TCPCommunicator(
                    0, 2, peers=peers, session=session, tls=bad_tls
                )
            with self.assertRaisesRegex(ValueError, "must be a dict"):
                tcpc.TCPCommunicator(
                    0,
                    2,
                    peers=["127.0.0.1:1", "127.0.0.1:2"],
                    session="",
                    tls=bad_tls,
                )
        with mock.patch.object(tcpc.TCPCommunicator, "_connect_all"):
            with self.assertLogs(level="WARNING") as logs:
                c = tcpc.TCPCommunicator(
                    0, 2, peers=peers, session=session, tls=False
                )
            self.assertTrue(c.plaintext_multi_host)
            self.assertIsNone(c.tls)
            self.assertIn("plaintext", "".join(logs.output))
            local = tcpc.TCPCommunicator(
                0, 2, peers=["127.0.0.1:1", "127.0.0.1:2"], session=""
            )
            self.assertFalse(local.plaintext_multi_host)

        self.assertEqual(tcpc.parse_peers([("[::1]", 9000)]), [("::1", 9000)])
        mixed = [
            (2, 1, 6, "", ("192.0.2.10", 0)),
            (2, 1, 6, "", ("127.0.0.1", 0)),
        ]
        with mock.patch("socket.getaddrinfo", return_value=mixed):
            self.assertFalse(tcpc.is_local_host("mixed.example.com"))

    def test_is_local_host_strict_loopback_only(self):
        for addr in (
            "127.0.0.1",
            "127.0.1.1",
            "::1",
            "[::1]",
            "::1%lo",
            "::ffff:127.0.0.1",
            "[::ffff:127.0.0.1]",
            "localhost",
        ):
            self.assertTrue(tcpc.is_local_host(addr), msg=addr)

        for addr in (
            "",
            "   ",
            "[]",
            "0.0.0.0",
            "::",
            "[::]",
            "0",
            "10.0.0.5",
            "192.168.1.10",
            "::ffff:10.0.0.5",
            "unresolvable.invalid",
        ):
            self.assertFalse(tcpc.is_local_host(addr), msg=addr)

        lan_info = [(2, 1, 6, "", ("10.0.0.5", 0))]
        with mock.patch("socket.getaddrinfo", return_value=lan_info):
            self.assertFalse(tcpc.is_local_host(socket.gethostname()))

        loop_infos = [
            (10, 1, 6, "", ("::1", 0, 0, 0)),
            (2, 1, 6, "", ("127.0.0.1", 0)),
        ]
        with mock.patch("socket.getaddrinfo", return_value=loop_infos):
            self.assertTrue(tcpc.is_local_host("looponly.example.com"))

        with mock.patch("socket.getaddrinfo", return_value=[]):
            self.assertFalse(tcpc.is_local_host("empty.example.com"))

    def test_same_host_lan_ip_treated_as_multi_host(self):
        lan_peers = ["10.0.0.5:29500", "10.0.0.5:29501"]
        session = "s" * 32
        with self.assertRaisesRegex(ValueError, "session secret"):
            tcpc.TCPCommunicator(0, 2, peers=lan_peers, session="")
        with self.assertRaisesRegex(ValueError, "need mutual TLS"):
            tcpc.TCPCommunicator(0, 2, peers=lan_peers, session=session)
        with mock.patch.object(tcpc.TCPCommunicator, "_connect_all"):
            with self.assertLogs(level="WARNING"):
                c = tcpc.TCPCommunicator(
                    0, 2, peers=lan_peers, session=session, tls=False
                )
        self.assertTrue(c.multi_host)
        self.assertTrue(c.plaintext_multi_host)

    def test_prix_bind_host_validation(self):
        loop_peers = ["127.0.0.1:29500", "127.0.0.1:29501"]
        lan_peers = ["10.0.0.1:29500", "10.0.0.2:29500"]
        session = "s" * 32

        for bad_bind in ("0.0.0.0", "::", "[::]", "", "10.0.0.5"):
            with mock.patch.dict(os.environ, {"PRIX_BIND_HOST": bad_bind}):
                with self.assertRaisesRegex(
                    ValueError, "PRIX_BIND_HOST must be a loopback address"
                ):
                    tcpc.TCPCommunicator(0, 2, peers=loop_peers, session="")

        with mock.patch.object(tcpc.TCPCommunicator, "_connect_all"):
            for good_bind, expected in (
                ("127.0.0.1", "127.0.0.1"),
                ("[::1]", "::1"),
                ("localhost", "localhost"),
            ):
                with mock.patch.dict(os.environ, {"PRIX_BIND_HOST": good_bind}):
                    c = tcpc.TCPCommunicator(0, 2, peers=loop_peers, session="")
                    self.assertEqual(c._bind_host, expected)

            for multi_bind, expected in (
                ("0.0.0.0", "0.0.0.0"),
                ("[::]", "::"),
            ):
                with mock.patch.dict(
                    os.environ, {"PRIX_BIND_HOST": multi_bind}
                ):
                    with self.assertLogs(level="WARNING"):
                        c = tcpc.TCPCommunicator(
                            0,
                            2,
                            peers=lan_peers,
                            session=session,
                            tls=False,
                        )
                    self.assertEqual(c._bind_host, expected)

    def test_wrong_session_is_rejected(self):
        ports = prix.runtime.launcher._free_ports(2)
        peers = [f"127.0.0.1:{p}" for p in ports]
        errors = {}
        old = tcpc.TCPCommunicator._CONNECT_TIMEOUT_S
        tcpc.TCPCommunicator._CONNECT_TIMEOUT_S = 5.0
        try:

            def party(rank, session):
                try:
                    tcpc.TCPCommunicator(
                        rank, 2, peers=peers, session=session
                    ).close(linger=0.1)
                except Exception as e:  # noqa: BLE001
                    errors[rank] = e

            ts = [
                threading.Thread(target=party, args=(0, "a" * 32)),
                threading.Thread(target=party, args=(1, "b" * 32)),
            ]
            for t in ts:
                t.start()
            for t in ts:
                t.join(60)
        finally:
            tcpc.TCPCommunicator._CONNECT_TIMEOUT_S = old
        self.assertIn(1, errors)
        self.assertIn("session authentication", str(errors[1]))


# ------------------------------------------------------------ network emulation
def _untagged_party():
    c = prix.comm.get()
    if c.get_rank() == 0:
        c.send_obj(np.arange(4), 1)
        c.recv_obj(1)
        return None
    time.sleep(0.3)  # busy: the frame has long arrived (latency 50 ms)
    t0 = time.perf_counter()
    c.recv_obj(0)
    dt = time.perf_counter() - t0
    c.send_obj(dt, 0)
    return dt


def _untagged_party_r0():
    c = prix.comm.get()
    if c.get_rank() == 0:
        c.send_obj(np.arange(4), 1)
        return float(c.recv_obj(1))
    time.sleep(0.3)
    t0 = time.perf_counter()
    c.recv_obj(0)
    c.send_obj(time.perf_counter() - t0, 0)
    return None


def _aliasing_party():
    c = prix.comm.get()
    n = (
        16 << 20
    )  # 128 MiB: far more than the socket buffers, so the send stays queued
    if c.get_rank() == 0:
        arr = np.arange(n, dtype=np.int64)
        c.send_obj(arr, 1)
        arr[:] = -1  # mutate after sending
        return bool(c.recv_obj(1))
    time.sleep(0.5)
    got = c.recv_obj(0)
    ok = bool(got[0] == 0 and got[-1] == n - 1 and got[n // 2] == n // 2)
    c.send_obj(ok, 0)
    return ok


class TestNetworkEmulation(unittest.TestCase):
    def test_profiles_match_paper(self):
        self.assertEqual(
            tcpc.network_env("lan"),
            {
                "PRIX_NET_LATENCY_MS": "0.1",
                "PRIX_NET_BANDWIDTH_MBPS": "10000.0",
            },
        )
        self.assertEqual(
            tcpc.network_env("wan"),
            {"PRIX_NET_LATENCY_MS": "20.0", "PRIX_NET_BANDWIDTH_MBPS": "100.0"},
        )

    def test_refuses_remote_peers(self):
        os.environ["PRIX_NET_LATENCY_MS"] = "1.0"
        try:
            with self.assertRaisesRegex(ValueError, "emulation"):
                tcpc.TCPCommunicator(
                    0, 2, peers=["127.0.0.1:1", "192.0.2.1:2"], session="x" * 32
                )
        finally:
            os.environ.pop("PRIX_NET_LATENCY_MS", None)

    def test_untagged_frames_are_charged_from_send_time(self):
        dt = prix.run(
            _untagged_party_r0, world_size=2, network=(50, None), timeout=300
        )
        # The frame was sent ~0.3 s before receiver asked: no extra latency.
        self.assertLess(dt, 0.03)

    def test_queued_send_does_not_alias_caller_buffer(self):
        self.assertTrue(
            prix.run(
                _aliasing_party, world_size=2, transport="tcp", timeout=300
            )
        )


# ------------------------------------------------------------ frame allocation
class TestFrameAllocation(unittest.TestCase):
    def test_buffer_grows_with_data_and_peer_budget(self):
        a, b = socket.socketpair()
        for s in (a, b):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
        a.setblocking(False)
        peer = tcpc._Peer(1, a)
        b.sendall(
            tcpc._LEN.pack(1 << 30) + b"x" * 1000
        )  # claims 1 GiB, sends 1000 bytes
        time.sleep(0.05)
        peer.read_some()
        self.assertIsNotNone(peer._body)
        self.assertLessEqual(len(peer._body), 2 * tcpc._RECV_CHUNK)
        a.close()
        b.close()

        a, b = socket.socketpair()
        for s in (a, b):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
        a.setblocking(False)
        peer = tcpc._Peer(1, a)
        old = tcpc._MAX_PEER_BUFFER
        tcpc._MAX_PEER_BUFFER = 10_000
        try:
            from prix.communicator import wire

            body = b"".join(
                bytes(p) for p in wire.encode(np.zeros(1000, np.int64))
            )  # ~8 KB
            b.sendall(
                tcpc._LEN.pack(len(body))
                + body
                + tcpc._LEN.pack(len(body))
                + body
            )
            time.sleep(0.05)
            with self.assertRaises(ConnectionError):
                peer.read_some()
        finally:
            tcpc._MAX_PEER_BUFFER = old
            a.close()
            b.close()


# --------------------------------------------------- PeerCommunicator base
def _queue_peers(n):
    """In-memory PeerCommunicators: one FIFO per (src, dst) pair."""
    import queue

    from prix.communicator.peer_communicator import PeerCommunicator

    chans = {(a, b): queue.Queue() for a in range(n) for b in range(n)}

    class _QueuePeer(PeerCommunicator):
        def _send_msg(self, src, dst, payload):
            chans[(src, dst)].put(payload)
            self._account_send(dst, payload)

        def _recv_msg(self, src, dst):
            out = chans[(src, dst)].get(timeout=60)
            self._account_wait(src)
            return out

    return [_QueuePeer(r, n) for r in range(n)], chans


class TestPeerCommunicator(unittest.TestCase):
    def test_async_collectives(self):
        comms, chans = _queue_peers(2)
        out = {}

        def party(r):
            c = comms[r]
            h = c.all_reduce(np.array([r + 1], dtype=np.int64), async_op=True)
            hb = c.all_reduce(
                [np.array([1], np.int64), np.array([2], np.int64)],
                batched=True,
                async_op=True,
            )
            hr = c.reduce(np.array([5], dtype=np.int64), dst=0, async_op=True)
            hc = c.broadcast(
                np.array([7], dtype=np.int64)
                if r == 0
                else np.zeros(1, np.int64),
                src=0,
                async_op=True,
            )
            out[r] = (
                int(np.asarray(h.wait())[0]),
                [int(np.asarray(x)[0]) for x in hb.wait()],
                hr.wait(),
                int(np.asarray(hc.wait())[0]),
            )

        ts = [threading.Thread(target=party, args=(r,)) for r in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        self.assertEqual(out[0][0], 3)
        self.assertEqual(out[1][0], 3)
        self.assertEqual(out[0][1], [2, 4])
        self.assertEqual(int(np.asarray(out[0][2])[0]), 10)
        self.assertIsNone(out[1][2])
        self.assertEqual(out[1][3], 7)
        self.assertTrue(all(q.empty() for q in chans.values()))


# --------------------------------------------------------- speculative decoding
def _copy_params(src_model, dst_model):
    import prix.nn as nn

    for (_, p_t), (name_d, _) in zip(
        src_model.named_parameters(), dst_model.named_parameters(), strict=True
    ):
        parts = name_d.split(".")
        mod = dst_model
        for part in parts[:-1]:
            mod = (
                mod[int(part)]
                if isinstance(mod, nn.ModuleList)
                else getattr(mod, part)
            )
        mod.set_parameter(parts[-1], p_t)


def _spec_party(gamma, same_draft):
    import prix.nn as nn

    prix.set_mode("sigma")
    rng = np.random.default_rng(5)
    vocab, dim = 16, 8
    target = nn.CachedDecoderLM(
        vocab_size=vocab, dim=dim, n_layers=1, n_heads=2, ffn_dim=16
    )
    draft = nn.CachedDecoderLM(
        vocab_size=vocab, dim=dim, n_layers=1, n_heads=2, ffn_dim=16
    )
    if same_draft:
        _copy_params(target, draft)
    target.make_private()
    draft.make_private()
    emb_table = rng.standard_normal((vocab, dim)).astype(np.float32) * 0.5

    def embed_fn(ids):
        return prix.array(emb_table[np.asarray(ids, dtype=np.int64)])

    prompt = prix.array(
        rng.standard_normal((1, 2, dim)).astype(np.float32) * 0.5
    )
    ref, _ = nn.generate_cached(target, prompt, new_tokens=5, embed_fn=embed_fn)

    # Log every plaintext opening during speculative decoding. Each decoded
    # opening goes through Array.reconstruct;
    # masked openings (Beaver, FSS, truncation) use raw reveals instead.
    opened = []
    orig_reconstruct = prix.Array.reconstruct

    def reconstruct(self, dst=None, async_op=False):
        out = orig_reconstruct(self, dst=dst, async_op=async_op)
        opened.append(np.asarray(out).reshape(-1).copy())
        return out

    prix.Array.reconstruct = reconstruct
    try:
        toks, stats = nn.speculative_decode(
            target, draft, prompt, new_tokens=5, embed_fn=embed_fn, gamma=gamma
        )
    finally:
        prix.Array.reconstruct = orig_reconstruct
    return np.asarray(ref), np.asarray(toks), stats, opened


class TestSpeculativeDecoding(unittest.TestCase):
    def _check(self, gamma, same_draft):
        ref, toks, stats, opened = prix.run(
            _spec_party, gamma, same_draft, world_size=2, timeout=1200
        )
        np.testing.assert_array_equal(toks, ref)
        # Expected plaintext openings: first token, then per verification step
        # n_acc and emitted tokens (accepted + bonus). Nothing else.
        n_steps = stats["target_forward_passes"] - 1
        self.assertEqual(
            len(opened),
            1 + 2 * n_steps,
            f"unexpected plaintext openings: {opened}",
        )
        n_accs = [int(np.rint(o[0])) for o in opened[1::2]]
        self.assertEqual(sum(n_accs), stats["draft_accepted"])
        emitted = np.concatenate([opened[0]] + opened[2::2])
        np.testing.assert_array_equal(
            np.rint(emitted).astype(np.int64), ref.reshape(-1)
        )
        return stats

    def test_rejected_drafts_are_never_opened(self):
        stats = self._check(gamma=3, same_draft=False)
        self.assertLess(
            stats["acceptance_rate"],
            1.0,
            "the test needs rejected draft tokens",
        )

    def test_identical_draft_accepts_everything(self):
        stats = self._check(gamma=2, same_draft=True)
        self.assertEqual(stats["acceptance_rate"], 1.0)


class _CacheProbe:
    """Wraps a CachedDecoderLM and records the cache length at every call."""

    def __init__(self, model, log, name, corrupt_every=0):
        self.model, self.log, self.name = model, log, name
        self.corrupt_every, self.calls = corrupt_every, 0

    def init_cache(self):
        return self.model.init_cache()

    def __call__(self, x, kv_cache=None, start_pos=None):
        self.log.append((self.name, kv_cache.seq_len(0), int(x.shape[1])))
        out = self.model(x, kv_cache=kv_cache, start_pos=start_pos)
        self.calls += 1
        if self.corrupt_every and self.calls % self.corrupt_every == 0:
            # Force a wrong proposal now and then for partial acceptance.
            wrong = (int(np.argmax(np.asarray(out[0, -1]))) + 1) % out.shape[-1]
            out = out.at[:, -1, wrong].add(1e3)
        return out


class TestDraftCacheRollback(unittest.TestCase):
    def test_draft_cache_matches_target_after_partial_acceptance(self):
        import jax.numpy as jnp

        import prix.nn as nn

        vocab, dim = 12, 8
        target = nn.CachedDecoderLM(
            vocab_size=vocab, dim=dim, n_layers=1, n_heads=2, ffn_dim=16
        )
        draft = (
            target  # same weights (own cache): proposals agree unless corrupted
        )
        table = (
            np.random.default_rng(0)
            .standard_normal((vocab, dim))
            .astype(np.float32)
        )

        def embed_fn(ids):
            return jnp.asarray(table[np.asarray(ids)])

        log = []
        toks, stats = nn.speculative_decode(
            _CacheProbe(target, log, "t"),
            _CacheProbe(draft, log, "d", corrupt_every=5),
            jnp.asarray(table[[1, 2, 3]][None]),
            new_tokens=16,
            embed_fn=embed_fn,
            gamma=3,
        )
        ref, _ = nn.generate_cached(
            target,
            jnp.asarray(table[[1, 2, 3]][None]),
            new_tokens=16,
            embed_fn=embed_fn,
        )
        np.testing.assert_array_equal(toks, np.asarray(ref))
        self.assertGreater(
            stats["draft_proposed"],
            stats["draft_accepted"],
            "needs partial acceptance",
        )
        self.assertGreater(
            stats["draft_accepted"],
            0,
            "needs partial (not only zero) acceptance",
        )
        # Before every verification the draft's last proposal must sit at
        # start + cur_gamma - 1, where start is target's cache length (the
        # rollback must not lose a position after a partial acceptance).
        verify_idx = [k for k, e in enumerate(log) if e[0] == "t" and k > 0]
        prev = 0
        for b in verify_idx:
            drafts = [e for e in log[prev + 1 : b] if e[0] == "d"]
            cur_gamma = log[b][2] - 1
            self.assertEqual(
                drafts[-1][1] - (cur_gamma - 1),
                log[b][1],
                f"draft/target cache mismatch: {log}",
            )
            prev = b
        self.assertGreater(len(verify_idx), 1)


# ------------------------------------------------------------ benchmark_overlap
class TestBenchmarkOverlap(unittest.TestCase):
    def test_waits_for_returned_device_work(self):
        from prix.distributed import pipeline

        class _Out:
            def __init__(self):
                self.ready = False

            def block_until_ready(self):
                time.sleep(0.02)
                self.ready = True
                return self

        class _C:
            def barrier(self):
                pass

        made = []

        def fn():
            o = _Out()
            made.append(o)
            return o

        old = pipeline.comm.get
        pipeline.comm.get = lambda: _C()
        try:
            res = pipeline.benchmark_overlap(fn, fn, warmup=0, repeat=2)
        finally:
            pipeline.comm.get = old
        self.assertTrue(all(o.ready for o in made))
        self.assertGreaterEqual(res["sync_time_s"], 0.02)


# ----------------------------------------------------------------- core pinning
def _pinned_party():
    from prix.runtime.launcher import runtime_env

    return runtime_env()


class TestCorePinning(unittest.TestCase):
    def test_plan_is_disjoint(self):
        from prix.runtime.launcher import plan_cpu_sets

        self.assertIsNone(plan_cpu_sets(3, pin_cores=False))
        sets = plan_cpu_sets(3, pin_cores=True, available=set(range(10)))
        self.assertEqual([len(s) for s in sets], [3, 3, 3])
        flat = [c for s in sets for c in s]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(
            plan_cpu_sets(
                2, pin_cores=True, cores_per_process=1, available={4, 5, 6}
            ),
            [[4], [5]],
        )
        with self.assertRaises(ValueError):
            plan_cpu_sets(4, pin_cores=True, available={0, 1})

    @unittest.skipUnless(
        hasattr(os, "sched_setaffinity") and len(os.sched_getaffinity(0)) >= 2,
        "needs >= 2 CPUs",
    )
    def test_parties_are_pinned(self):
        env = prix.run(_pinned_party, world_size=2, pin_cores=True, timeout=300)
        self.assertTrue(env["pinned"])
        self.assertEqual(env["affinity"], env["pinned_cpus"])
        self.assertEqual(env["intra_op_threads"], len(env["pinned_cpus"]))
        self.assertLessEqual(
            len(env["pinned_cpus"]), len(os.sched_getaffinity(0)) // 2
        )


class TestImportHygiene(unittest.TestCase):
    """Importing prix must configure allocator defaults cleanly."""

    def test_import_sets_xla_allocator_and_keeps_backend_uninitialized(self):
        base = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "XLA_PYTHON_CLIENT_PREALLOCATE",
                "XLA_PYTHON_CLIENT_ALLOCATOR",
                "PRIX_START_METHOD",
            )
        }
        code = (
            "import multiprocessing as mp, os, prix; "
            "from prix.runtime.launcher import ("
            "_jax_backend_initialized, _resolve_start_method); "
            "assert os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] == 'false'; "
            "assert os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] == 'cuda_async'; "
            "assert not _jax_backend_initialized(); "
            "sm = _resolve_start_method('auto'); "
            "print(sm, 'fork' in mp.get_all_start_methods())"
        )
        out = subprocess.run(
            [sys.executable, "-c", code],
            env={**base, "JAX_PLATFORMS": "cpu"},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        sm, has_fork = out[0], out[1] == "True"
        if has_fork:
            self.assertEqual(sm, "fork")

        # User-specified XLA env vars must not be overwritten.
        keep_code = (
            "import os, prix; "
            "assert os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] == 'true'; "
            "assert os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] == 'platform'"
        )
        subprocess.run(
            [sys.executable, "-c", keep_code],
            env={
                **base,
                "JAX_PLATFORMS": "cpu",
                "XLA_PYTHON_CLIENT_PREALLOCATE": "true",
                "XLA_PYTHON_CLIENT_ALLOCATOR": "platform",
            },
            capture_output=True,
            text=True,
            check=True,
        )

    def test_import_uses_default_allocator_for_rocm_and_hides_rocm_on_cpu(self):
        base = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "XLA_PYTHON_CLIENT_PREALLOCATE",
                "XLA_PYTHON_CLIENT_ALLOCATOR",
                "CUDA_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
                "PRIX_CUDA_DEVICES",
                "PRIX_ROCM_DEVICES",
            )
        }
        rocm_code = (
            "import os, prix; "
            "assert os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] == 'false'; "
            "assert os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] == 'default'"
        )
        for extra in (
            {"JAX_PLATFORMS": "rocm,cpu"},
            {"JAX_PLATFORMS": "cpu", "PRIX_ROCM_DEVICES": "0,1"},
        ):
            subprocess.run(
                [sys.executable, "-c", rocm_code],
                env={**base, **extra},
                capture_output=True,
                text=True,
                check=True,
            )

        cpu_code = (
            "import os, prix; "
            "assert os.environ['CUDA_VISIBLE_DEVICES'] == ''; "
            "assert os.environ['ROCR_VISIBLE_DEVICES'] == ''"
        )
        subprocess.run(
            [sys.executable, "-c", cpu_code],
            env={**base, "JAX_PLATFORMS": "cpu"},
            capture_output=True,
            text=True,
            check=True,
        )


if __name__ == "__main__":
    unittest.main()
