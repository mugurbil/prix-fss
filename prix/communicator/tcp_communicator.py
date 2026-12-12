#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Peer-to-peer TCP communicator, optionally over mutually authenticated TLS.

Every process (MPC parties, and the dealer if used) has an address in `peers`,
indexed by rank. Each pair of processes shares one direct TCP connection; there
is no coordinator in the data path. Messages use PriX's pickle-free wire format
(`prix.communicator.wire`).

All sockets are non-blocking and every blocking wait keeps flushing pending
outgoing data, so two parties that send large messages to each other at the
same time cannot deadlock.
"""

import collections
import functools
import hashlib
import hmac
import ipaddress
import logging
import os
import selectors
import socket
import ssl
import struct
import threading
import time

import jax
import numpy as np

from . import wire
from .communicator import AsyncCommHandle
from .communicator import _logging
from .desync import capture_callsite
from .desync import payload_shape_sig
from .desync import trace_comm_enabled
from .desync import unwrap_trace_envelope
from .desync import wrap_trace_envelope
from .peer_communicator import PeerCommunicator

_MAGIC = b"PRIX\x02"
_TAG_MAGIC = b"PRIX_TAG\x01"
_LEN = struct.Struct("<Q")
_NET_HDR = struct.Struct(
    "<Qd"
)  # frame length, sender departure time (network emulation only)
_HELLO = struct.Struct("<5sI16s")  # magic, claimed rank, client nonce
_NONCE = 16
_MAC = 32
_MAX_MESSAGE = int(os.environ.get("PRIX_MAX_MESSAGE_BYTES", str(16 << 30)))
# Upper bound on received-but-not-yet-consumed bytes per peer (frames are
# buffered until the protocol asks for them). Exceeding it aborts the run
# instead of exhausting memory.
_MAX_PEER_BUFFER = int(
    os.environ.get("PRIX_MAX_PEER_BUFFER_BYTES", str(32 << 30))
)
_RECV_CHUNK = 16 << 20  # frame buffers grow as data arrives, never ahead of it
_MIN_SESSION_LEN = 16


def _assemble_body_chunks(chunks, total_len):
    """Concatenate received frame chunks into one contiguous uint8 ndarray."""
    import ctypes

    from prix.runtime.csrc_loader import _get_aes_lib
    from prix.runtime.csrc_loader import check_aes_rc
    from prix.runtime.csrc_loader import step_c_enabled

    out = np.empty(total_len, dtype=np.uint8)
    if total_len == 0:
        return out
    views = [
        c if isinstance(c, np.ndarray) else np.frombuffer(c, dtype=np.uint8)
        for c in chunks
    ]
    if step_c_enabled() and (lib := _get_aes_lib()):
        ptrs = np.asarray([int(v.ctypes.data) for v in views], dtype=np.uint64)
        lens = np.asarray([int(v.nbytes) for v in views], dtype=np.uint64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        rc = lib.prix_gather_copy_u8(
            ptrs.ctypes.data_as(u64_p),
            lens.ctypes.data_as(u64_p),
            ctypes.c_size_t(len(views)),
            out.ctypes.data,
            ctypes.c_size_t(total_len),
        )
        check_aes_rc(rc, "prix_gather_copy_u8")
        return out
    off = 0
    for v in views:
        nv = int(v.nbytes)
        if nv:
            out[off : off + nv] = v
            off += nv
    return out


# Named profiles for `prix.run(..., network=...)` / `prix.init(...)`:
# (one-way latency in ms, per-direction bandwidth in Mbit/s). LAN and WAN match
# the paper's evaluation settings (LAN 0.2 ms RTT / 10 Gbit/s, WAN 40 ms RTT /
# 100 Mbit/s) and benchmarks/run_network.sh.
NETWORK_PROFILES = {
    "local": (None, None),  # loopback, no emulation
    "lan": (0.1, 10000.0),  # 0.2 ms RTT, 10 Gbit/s
    "wan": (20.0, 100.0),  # 40 ms RTT, 100 Mbit/s
}


def network_env(network):
    """Return PRIX_NET_* environment variables for `network`.

    `network` can be a profile name ("local", "lan", "wan"), a
    (latency_ms, bandwidth_mbps) pair (either may be None), or a dict with
    those keys.
    """
    if network is None:
        return {}
    if isinstance(network, str):
        if network not in NETWORK_PROFILES:
            raise ValueError(
                f"unknown network profile {network!r}; choose from "
                f"{sorted(NETWORK_PROFILES)} or pass "
                "(latency_ms, bandwidth_mbps)"
            )
        lat, bw = NETWORK_PROFILES[network]
    elif isinstance(network, dict):
        lat, bw = network.get("latency_ms"), network.get("bandwidth_mbps")
    else:
        lat, bw = network
    env = {"PRIX_NET_LATENCY_MS": "", "PRIX_NET_BANDWIDTH_MBPS": ""}
    if lat:
        env["PRIX_NET_LATENCY_MS"] = str(float(lat))
    if bw:
        env["PRIX_NET_BANDWIDTH_MBPS"] = str(float(bw))
    return env


def _net_emulation():
    """Return optional network emulation settings for single-host experiments.

    Uses PRIX_NET_LATENCY_MS (one-way propagation delay) and
    PRIX_NET_BANDWIDTH_MBPS (per-direction link rate) without requiring root or
    `tc`. Returns (latency_s, bytes_per_s) or None when both are unset.
    """
    lat = os.environ.get("PRIX_NET_LATENCY_MS")
    bw = os.environ.get("PRIX_NET_BANDWIDTH_MBPS")
    if not lat and not bw:
        return None
    if bw:
        bw_val = float(bw)
        if bw_val <= 0:
            raise ValueError(f"PRIX_NET_BANDWIDTH_MBPS must be > 0, got {bw!r}")
        rate = bw_val * 1e6 / 8.0
    else:
        rate = float("inf")
    return (float(lat or 0.0) / 1e3, rate)


def _is_loopback_ip(addr):
    """Return True iff `addr` is a literal IPv4 or IPv6 loopback address."""
    ip = ipaddress.ip_address(addr.split("%")[0])
    return ip.is_loopback or bool(
        getattr(ip, "ipv4_mapped", None) and ip.ipv4_mapped.is_loopback
    )


def is_local_host(host):
    """Return True iff `host` is a loopback IP or loopback-only hostname."""
    h = str(host).strip().strip("[]")
    if not h:
        return False
    try:
        return _is_loopback_ip(h)
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(h, None)
        return bool(infos) and all(
            _is_loopback_ip(info[4][0]) for info in infos
        )
    except (OSError, ValueError):
        return False


def parse_peers(peers):
    """Parse ["host:port", ...] or comma-separated string into (host, port)."""
    if isinstance(peers, str):
        peers = [p for p in peers.split(",") if p.strip()]
    out = []
    for p in peers:
        if isinstance(p, (tuple, list)):
            host, port = p
            host = str(host).strip().strip("[]")
        else:
            host, _, port = str(p).strip().rpartition(":")
            host = host.strip("[]")
        out.append((host or "127.0.0.1", int(port)))
    return out


def _tls_contexts(tls, rank=None):
    """Build server and client SSL contexts for mutual TLS with a shared CA.

    `certfile` / `keyfile` may contain "{rank}", which is replaced by this
    process's rank.
    """

    def fmt(v):
        return (
            v.format(rank=rank) if (v is not None and rank is not None) else v
        )

    certfile, keyfile, cafile = (
        fmt(tls["certfile"]),
        fmt(tls.get("keyfile")),
        tls["cafile"],
    )
    server = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH, cafile=cafile)
    server.load_cert_chain(certfile, keyfile)
    server.verify_mode = ssl.CERT_REQUIRED
    client = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=cafile)
    client.load_cert_chain(certfile, keyfile)
    # Peers are pinned by the shared CA and bound to their rank by
    # _verify_peer_cert (certificate name or pinned fingerprint); DNS hostname
    # checking is optional on top.
    client.check_hostname = bool(tls.get("check_hostname", False))
    for ctx in (server, client):
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return server, client


DEFAULT_PEER_NAME = "prix-rank-{rank}"


def _cert_names(cert):
    names = set()
    for rdn in cert.get("subject", ()):
        for key, value in rdn:
            if key == "commonName":
                names.add(value)
    for kind, value in cert.get("subjectAltName", ()):
        if kind in ("DNS", "URI"):
            names.add(value)
    return names


def _verify_peer_cert(sock, rank, tls):
    """Bind an authenticated TLS peer to the rank it claims.

    Its certificate must carry tls["peer_name"].format(rank=rank) (default
    "prix-rank-{rank}") as CN or SAN, and, if tls["fingerprints"] = {rank:
    sha256_hex} is given, match the pinned SHA-256 fingerprint. Raises
    ssl.SSLError on mismatch. tls["verify_rank"] = False disables the check
    (not recommended: any CA-signed participant could then impersonate any
    rank, e.g. the dealer).
    """
    if tls.get("verify_rank", True) is False:
        return
    der = sock.getpeercert(binary_form=True)
    if not der:
        raise ssl.SSLError(f"PriX TLS: rank {rank} presented no certificate")
    fps = tls.get("fingerprints")
    if fps:
        expected = fps.get(rank, fps.get(str(rank)))
        got = hashlib.sha256(der).hexdigest()
        if expected is None or not hmac.compare_digest(
            got, str(expected).replace(":", "").lower()
        ):
            raise ssl.SSLError(
                f"PriX TLS: certificate fingerprint of rank {rank} does not "
                "match the pinned one"
            )
    template = tls.get("peer_name", DEFAULT_PEER_NAME)
    if template:
        want = template.format(rank=rank)
        names = _cert_names(sock.getpeercert() or {})
        if want not in names:
            raise ssl.SSLError(
                f"PriX TLS: certificate of the peer claiming rank {rank} is "
                f"issued to {sorted(names)}, expected {want!r}"
            )
    elif not fps:
        raise ssl.SSLError(
            "PriX TLS: peer_name=None requires pinned `fingerprints`"
        )


class _Peer:
    """One connection: outgoing buffer queue and incremental frame parser.

    Frame format: an 8-byte little-endian length, then (only when network
    emulation is on, which both sides agree on through the session key) the
    sender's departure time as a float64 `time.monotonic()` value, then the
    wire-encoded body.
    """

    def __init__(self, rank, sock, net=None):
        self.rank = rank
        self.sock = sock
        self.net = net
        self.out = collections.deque()
        self.tagged = {}  # seq_id -> (decoded_payload, t_deliver, frame_len)
        self.untagged = (
            collections.deque()
        )  # (decoded_payload, t_deliver, frame_len)
        # Bytes of received frames not yet consumed (plus the partial one).
        self.buffered = 0
        self.link_free = (
            0.0  # emulated link: time the incoming direction becomes idle
        )
        self.eof = False
        self._hdr_size = _NET_HDR.size if net is not None else _LEN.size
        self._hdr = bytearray(self._hdr_size)
        self._hdr_got = 0
        self._body = None
        self._body_chunks = None
        self._chunk_got = 0
        self._body_len = 0
        self._body_got = 0
        self._t_depart = 0.0
        self._registered_events = selectors.EVENT_READ
        self._want_write_for_read = False
        self._want_read_for_write = False

    def wants_write(self):
        """Return whether there is queued outgoing data to send."""
        return (
            bool(self.out) and not self._want_read_for_write
        ) or self._want_write_for_read

    def flush_some(self):
        """Send as much pending data as the socket accepts without blocking."""
        self._want_read_for_write = False
        while self.out:
            buf = self.out[0]
            try:
                n = self.sock.send(buf)
            except (BlockingIOError, ssl.SSLWantWriteError):
                return
            except ssl.SSLWantReadError:
                self._want_read_for_write = True
                return
            if n == 0:
                return
            if n == len(buf):
                self.out.popleft()
            else:
                self.out[0] = buf[n:]

    def _deliver_time(self, frame_len):
        """Compute emulated arrival time in link order when frame completes."""
        if self.net is None:
            return 0.0
        latency, rate = self.net
        start = max(self._t_depart, self.link_free)
        self.link_free = start + (frame_len + self._hdr_size) / rate
        return self.link_free + latency

    def _enqueue_frame(self, body):
        t_deliver = self._deliver_time(len(body))
        data = wire.decode(body)
        if (
            isinstance(data, tuple)
            and len(data) == 3
            and isinstance(data[0], bytes)
            and data[0] == _TAG_MAGIC
        ):
            tag = data[1]
            if tag in self.tagged:
                raise ConnectionError(
                    f"PriX TCP: duplicate message tag {tag!r} from rank "
                    f"{self.rank}"
                )
            self.tagged[tag] = (data[2], t_deliver, len(body))
        else:
            self.untagged.append((data, t_deliver, len(body)))

    def consumed(self, frame_len):
        """Release `frame_len` bytes from the peer's receive buffer quota."""
        self.buffered -= frame_len

    def has_tag(self, tag):
        """Return whether tagged message `tag` is ready for delivery."""
        if tag not in self.tagged:
            return False
        return self.net is None or time.monotonic() >= self.tagged[tag][1]

    def read_some(self):
        """Read available data without blocking and parse complete frames."""
        self._want_write_for_read = False
        while not self.eof:
            try:
                if self._body is None:
                    n = self.sock.recv_into(
                        memoryview(self._hdr)[self._hdr_got :]
                    )
                else:
                    if self._body_chunks is None:
                        if self._body_got == len(
                            self._body
                        ):  # grow only as data actually arrives
                            self._body_chunks = [self._body]
                            nxt = min(
                                self._body_len - self._body_got,
                                _RECV_CHUNK,
                            )
                            self._body_chunks.append(
                                np.empty(nxt, dtype=np.uint8)
                            )
                            self._chunk_got = 0
                            buf_view = memoryview(self._body_chunks[-1])
                        else:
                            buf_view = memoryview(self._body)[self._body_got :]
                    else:
                        if self._chunk_got == len(self._body_chunks[-1]):
                            nxt = min(
                                self._body_len - self._body_got,
                                _RECV_CHUNK,
                            )
                            self._body_chunks.append(
                                np.empty(nxt, dtype=np.uint8)
                            )
                            self._chunk_got = 0
                        buf_view = memoryview(self._body_chunks[-1])[
                            self._chunk_got :
                        ]
                    n = self.sock.recv_into(buf_view)
            except ssl.SSLWantWriteError:
                self._want_write_for_read = True
                return
            except (
                BlockingIOError,
                ssl.SSLWantReadError,
            ):
                return
            except (
                ConnectionResetError,
                BrokenPipeError,
                ssl.SSLEOFError,
                ssl.SSLZeroReturnError,
            ):
                n = 0
            if n == 0:
                self.eof = True
                return
            self._want_read_for_write = False
            if self._body is None:
                self._hdr_got += n
                if self._hdr_got == len(self._hdr):
                    if self.net is not None:
                        length, self._t_depart = _NET_HDR.unpack(self._hdr)
                    else:
                        length = _LEN.unpack(self._hdr)[0]
                    if length > _MAX_MESSAGE:
                        raise ConnectionError(
                            f"PriX TCP: message from rank {self.rank} "
                            "is too large"
                        )
                    if self.buffered + length > _MAX_PEER_BUFFER:
                        raise ConnectionError(
                            f"PriX TCP: rank {self.rank} has more than "
                            f"{_MAX_PEER_BUFFER} unconsumed bytes outstanding "
                            "(PRIX_MAX_PEER_BUFFER_BYTES)"
                        )
                    self.buffered += length
                    self._hdr_got = 0
                    self._body_len = length
                    self._body = bytearray(min(length, _RECV_CHUNK))
                    self._body_chunks = None
                    self._chunk_got = 0
                    self._body_got = 0
                    if length == 0:
                        self._enqueue_frame(self._body)
                        self._body = None
            else:
                self._body_got += n
                if self._body_chunks is not None:
                    self._chunk_got += n
                if self._body_got == self._body_len:
                    body = (
                        _assemble_body_chunks(self._body_chunks, self._body_len)
                        if self._body_chunks is not None
                        else self._body
                    )
                    self._body = None
                    self._body_chunks = None
                    self._chunk_got = 0
                    self._enqueue_frame(body)

    def pending_tls(self):
        """Return whether the TLS socket has buffered unread bytes."""
        return isinstance(self.sock, ssl.SSLSocket) and self.sock.pending() > 0


def _is_non_cpu_jax_array(a):
    """Return True if `a` is a JAX array residing on a non-CPU device."""
    if not isinstance(a, jax.Array):
        return False
    return any(d.platform != "cpu" for d in a.devices())


@jax.jit
def _dev_add2_jit(a, b):
    return a + b


@jax.jit
def _dev_xor2_jit(a, b):
    return a ^ b


def _reduce_2p_on_device(local_jax, peer_np, op: str):
    """Move peer NumPy payload to `local_jax.sharding` and reduce on device."""
    peer_dev = jax.device_put(peer_np, local_jax.sharding)
    if op == "sum":
        return _dev_add2_jit(local_jax, peer_dev)
    if op in ("xor", "bxor"):
        return _dev_xor2_jit(local_jax, peer_dev)
    raise NotImplementedError(f"Unsupported reduction op: {op}")


class TCPCommunicator(PeerCommunicator):
    """Direct TCP (optionally TLS) communicator between all PriX processes.

    Create via `prix.init(rank, world_size, transport="tcp", peers=[...])`.
    """

    _instance = None
    _TIMEOUT_S = 600.0
    _CONNECT_TIMEOUT_S = 120.0
    dealer_shm = None
    dealer_pipes = None

    @classmethod
    def initialize(
        cls,
        rank,
        world_size,
        init_dealer=False,
        peers=None,
        tls=None,
        session=None,
        timeout=None,
    ):
        """Initialize the singleton TCPCommunicator instance."""
        if cls._instance is not None:
            return
        cls._instance = cls(
            rank,
            world_size,
            init_dealer=init_dealer,
            peers=peers,
            tls=tls,
            session=session,
            timeout=timeout,
        )

    def __init__(
        self,
        rank,
        world_size,
        init_dealer=False,
        peers=None,
        tls=None,
        session=None,
        timeout=None,
    ):
        super().__init__(
            rank,
            world_size,
            init_dealer=init_dealer,
        )
        peers = peers if peers is not None else os.environ.get("PRIX_PEERS")
        if not peers:
            raise ValueError(
                "transport='tcp' needs `peers`: one 'host:port' per process "
                "(or PRIX_PEERS)"
            )
        self.addresses = parse_peers(peers)
        total = world_size + self.dealer_offset
        if len(self.addresses) != total:
            raise ValueError(
                f"transport='tcp' needs {total} peer addresses "
                f"(parties and dealer); got {len(self.addresses)}"
            )
        if timeout is not None:
            self._TIMEOUT_S = float(timeout)
        session = (
            session
            if session is not None
            else os.environ.get("PRIX_SESSION", "")
        )
        session = str(session)
        multi_host = not all(is_local_host(h) for h, _ in self.addresses)
        raw_bind = os.environ.get("PRIX_BIND_HOST")
        if raw_bind is not None:
            bind_clean = raw_bind.strip().strip("[]")
            if not multi_host and not is_local_host(bind_clean):
                raise ValueError(
                    "PriX TCP: PRIX_BIND_HOST must be a loopback address "
                    f"when all peers are loopback (got {raw_bind!r}); unset "
                    "PRIX_BIND_HOST for single-host runs or pass reachable "
                    "host addresses in `peers`."
                )
            self._bind_host = bind_clean
        else:
            self._bind_host = None
        if multi_host and len(session) < _MIN_SESSION_LEN:
            raise ValueError(
                "PriX TCP: multi-host runs need a random session secret shared "
                f"by all processes (at least {_MIN_SESSION_LEN} characters), "
                "e.g. session=secrets.token_hex(16) or the PRIX_SESSION "
                "environment variable. It authenticates every connection "
                "(HMAC challenge-response) so that processes outside the run "
                "cannot join it."
            )
        self._net = _net_emulation()
        if self._net is not None and multi_host:
            raise ValueError(
                "PriX TCP: network emulation (PRIX_NET_* / network=...) needs "
                "every peer on this host (it compares time.monotonic() values "
                "across processes); emulate cross-host networks with "
                "`tc netem` instead"
            )
        # Shared key binding connections to this run (secret, peer list and
        # emulation settings; processes with different emulation settings would
        # disagree on the frame format).
        net_desc = (
            "none"
            if self._net is None
            else f"{self._net[0]!r}/{self._net[1]!r}"
        )
        self._session_key = hashlib.sha256(
            b"PRIX-session-v2|"
            + session.encode()
            + b"|"
            + ",".join(f"{h}:{p}" for h, p in self.addresses).encode()
            + b"|"
            + net_desc.encode()
        ).digest()
        if tls is not None and tls is not False:
            if (
                not isinstance(tls, dict)
                or not tls.get("certfile")
                or not tls.get("cafile")
            ):
                raise ValueError(
                    "PriX TCP: `tls` must be a dict with 'certfile' and "
                    "'cafile' (and optional 'keyfile'), False, or None."
                )
        if tls is None and multi_host:
            raise ValueError(
                "PriX TCP: multi-host runs need mutual TLS. Without it, "
                "traffic (PRNG seeds, dealer messages, output shares) is "
                "neither encrypted nor authenticated after the handshake, so "
                "an on-path attacker can read or change it. Pass "
                "tls={'certfile', 'keyfile', 'cafile'}, or tls=False to opt "
                "in to plaintext on a trusted isolated network (cost "
                "measurements only)."
            )
        if tls is False and multi_host:
            logging.warning(
                "PriX TCP: plaintext between hosts (tls=False). Traffic is "
                "neither encrypted nor authenticated; use only on a trusted "
                "isolated network for cost measurements."
            )
        self.tls = None if tls is False else tls
        self._tls_verify_rank = (
            bool(self.tls.get("verify_rank", True))
            if isinstance(self.tls, dict)
            else True
        )
        self.multi_host = multi_host
        self.plaintext_multi_host = multi_host and self.tls is None
        self._selector = selectors.DefaultSelector()
        self._uplink_free = (
            0.0  # emulated: time this process's outgoing link becomes idle
        )
        self._peers = {}
        self._seq_id = 0
        self._group_seq_ids = {}
        self._connect_all(total)
        self._io_lock = threading.Lock()
        self._io_cv = threading.Condition(self._io_lock)
        self._io_stop = False
        self._io_shutdown_wr = False
        self._io_error = None
        self._wake_pending = False
        self._wake_r, self._wake_w = socket.socketpair()
        self._wake_r.setblocking(False)
        self._wake_w.setblocking(False)
        self._selector.register(self._wake_r, selectors.EVENT_READ, None)
        self._io_thread = threading.Thread(
            target=self._io_loop,
            name=f"prix-tcp-io-{rank}",
            daemon=True,
        )
        self._io_thread.start()
        self._dealer_shm = None
        if (
            init_dealer
            and not multi_host
            and self._net is None
            and self.tls is None
            and TCPCommunicator.dealer_shm is not None
            and TCPCommunicator.dealer_pipes is not None
            and self.rank in (0, self.world_size)
        ):
            from .process_communicator import InProcessCommunicator
            from .process_communicator import _DealerShmChannel

            slot_bytes = InProcessCommunicator.DEALER_SHM_SLOT_BYTES
            conn = (
                TCPCommunicator.dealer_pipes[1]
                if self.rank == self.world_size
                else TCPCommunicator.dealer_pipes[0]
            )
            self._dealer_shm = _DealerShmChannel(
                conn,
                TCPCommunicator.dealer_shm,
                slot_bytes,
                timeout=self._TIMEOUT_S,
            )

    # ------------------------------------------------------------------ setup
    def _connect_all(self, total):
        server_ctx, client_ctx = (
            _tls_contexts(self.tls, self.rank)
            if self.tls is not None
            else (None, None)
        )
        host, port = self.addresses[self.rank]
        bind_host = self._bind_host if self._bind_host is not None else host
        infos = socket.getaddrinfo(
            bind_host,
            port,
            type=socket.SOCK_STREAM,
            flags=socket.AI_PASSIVE,
        )
        af, socktype, proto, _, sockaddr = infos[0]
        listener = socket.socket(af, socktype, proto)
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if (
                af == socket.AF_INET6
                and bind_host in ("::", "")
                and socket.has_dualstack_ipv6()
            ):
                listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            listener.bind(sockaddr)
            listener.listen(total)
        except Exception:
            listener.close()
            raise
        listener.settimeout(1.0)
        deadline = time.monotonic() + self._CONNECT_TIMEOUT_S
        expected_accepts = set(range(self.rank + 1, total))
        to_connect = list(range(self.rank))
        try:
            # Connect to lower ranks, accept from higher ranks; interleave so
            # that no ordering of process start-up can deadlock.
            while to_connect or expected_accepts:
                if time.monotonic() > deadline:
                    missing = sorted(set(to_connect) | expected_accepts)
                    raise TimeoutError(
                        f"PriX TCP: rank {self.rank} could not reach ranks "
                        f"{missing}"
                    )
                if to_connect:
                    dst = to_connect[0]
                    sock = self._try_connect(dst, client_ctx)
                    if sock is not None:
                        self._add_peer(dst, sock)
                        to_connect.pop(0)
                        continue
                if expected_accepts:
                    try:
                        conn, _ = listener.accept()
                    except TimeoutError:
                        continue
                    src = self._accept_hello(conn, server_ctx, expected_accepts)
                    if src is not None:
                        expected_accepts.discard(src)
                elif to_connect:
                    time.sleep(0.05)
        except Exception:
            for peer in self._peers.values():
                try:
                    self._selector.unregister(peer.sock)
                except (KeyError, ValueError):
                    pass
                try:
                    peer.sock.close()
                except OSError:
                    pass
            self._peers.clear()
            raise
        finally:
            listener.close()

    def _try_connect(self, dst, client_ctx):
        try:
            sock = socket.create_connection(self.addresses[dst], timeout=2.0)
        except OSError:
            return None
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if client_ctx is not None:
                sock = client_ctx.wrap_socket(
                    sock, server_hostname=self.addresses[dst][0]
                )
                _verify_peer_cert(sock, dst, self.tls)
            sock.settimeout(self._CONNECT_TIMEOUT_S)
            c_nonce = os.urandom(_NONCE)
            sock.sendall(_HELLO.pack(_MAGIC, self.rank, c_nonce))
            reply = self._recv_exact(sock, _NONCE + _MAC)
            s_nonce, s_mac = reply[:_NONCE], reply[_NONCE:]
            if not hmac.compare_digest(
                s_mac, self._hello_mac(b"S", c_nonce, s_nonce, self.rank, dst)
            ):
                raise ConnectionError(
                    f"PriX TCP: rank {dst} failed session authentication"
                )
            sock.sendall(
                self._hello_mac(b"C", c_nonce, s_nonce, self.rank, dst)
            )
            ack = self._recv_exact(sock, 1)
            if ack != b"\x01":
                raise ConnectionError(
                    f"PriX TCP: rank {dst} rejected the connection"
                )
            return sock
        except (OSError, ssl.SSLError):
            sock.close()
            raise

    def _hello_mac(self, role, c_nonce, s_nonce, src, dst):
        """HMAC-SHA256 under the session key over both nonces and both ranks."""
        msg = role + c_nonce + s_nonce + struct.pack("<II", src, dst)
        return hmac.new(self._session_key, msg, hashlib.sha256).digest()

    def _accept_hello(self, conn, server_ctx, expected):
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(10.0)
            if server_ctx is not None:
                conn = server_ctx.wrap_socket(conn, server_side=True)
            magic, src, c_nonce = _HELLO.unpack(
                self._recv_exact(conn, _HELLO.size)
            )
            if magic != _MAGIC or src not in expected:
                logging.warning(
                    f"PriX TCP: rank {self.rank} rejected a connection "
                    f"(claimed rank {src})"
                )
                conn.close()
                return None
            if server_ctx is not None:
                _verify_peer_cert(
                    conn, src, self.tls
                )  # the certificate must belong to rank `src`
            s_nonce = os.urandom(_NONCE)
            conn.sendall(
                s_nonce
                + self._hello_mac(b"S", c_nonce, s_nonce, src, self.rank)
            )
            c_mac = self._recv_exact(conn, _MAC)
            if not hmac.compare_digest(
                c_mac, self._hello_mac(b"C", c_nonce, s_nonce, src, self.rank)
            ):
                logging.warning(
                    f"PriX TCP: rank {self.rank} rejected a connection "
                    f"claiming rank {src} (wrong session secret)"
                )
                conn.sendall(b"\x00")
                conn.close()
                return None
            conn.sendall(b"\x01")
            self._add_peer(src, conn)
            return src
        except (OSError, ssl.SSLError, struct.error) as e:
            logging.warning(
                f"PriX TCP: rank {self.rank} dropped a bad incoming "
                f"connection: {e}"
            )
            conn.close()
            return None

    @staticmethod
    def _recv_exact(sock, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError(
                    "PriX TCP: connection closed during handshake"
                )
            buf += chunk
        return bytes(buf)

    def _add_peer(self, rank, sock):
        sock.setblocking(False)
        for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
            try:
                sock.setsockopt(socket.SOL_SOCKET, opt, 8 << 20)
            except OSError:
                pass
        peer = _Peer(rank, sock, self._net)
        self._peers[rank] = peer
        self._selector.register(sock, selectors.EVENT_READ, peer)

    # --------------------------------------------------------------- transport
    def _sync_selector(self, allow_write=True):
        """Synchronize registered selector events, unregistering EOF peers."""
        for peer in self._peers.values():
            events = 0
            if not peer.eof:
                events |= selectors.EVENT_READ
            if allow_write and peer.wants_write():
                events |= selectors.EVENT_WRITE
            if events == peer._registered_events:
                continue
            if events == 0:
                if peer._registered_events != 0:
                    try:
                        self._selector.unregister(peer.sock)
                    except (KeyError, ValueError):
                        pass
            elif peer._registered_events == 0:
                self._selector.register(peer.sock, events, peer)
            else:
                self._selector.modify(peer.sock, events, peer)
            peer._registered_events = events

    def _wake_io(self):
        """Wake the background I/O thread (caller holds `self._io_lock`)."""
        if not self._wake_pending:
            self._wake_pending = True
            try:
                self._wake_w.send(b"\x01")
            except (BlockingIOError, OSError):
                pass

    def _drain_wake(self):
        """Drain pending wakeup bytes (caller holds `self._io_lock`)."""
        while True:
            try:
                if not self._wake_r.recv(4096):
                    break
            except (BlockingIOError, OSError):
                break
        self._wake_pending = False

    def _io_loop(self):
        """Background socket pump overlapping TCP I/O with local compute."""
        try:
            while True:
                with self._io_lock:
                    self._drain_wake()
                    if self._io_stop:
                        return
                    changed = False
                    for peer in self._peers.values():
                        had_out = bool(peer.out)
                        n_t = len(peer.tagged)
                        n_u = len(peer.untagged)
                        was_eof = peer.eof
                        if self._io_shutdown_wr:
                            try:
                                peer.flush_some()
                            except (
                                OSError,
                                ConnectionError,
                                ssl.SSLError,
                                ValueError,
                            ):
                                peer.out.clear()
                                peer.eof = True
                            try:
                                peer.read_some()
                            except (
                                OSError,
                                ConnectionError,
                                ssl.SSLError,
                                ValueError,
                                TypeError,
                            ):
                                peer.eof = True
                        else:
                            peer.flush_some()
                            peer.read_some()
                        if (
                            self._io_shutdown_wr
                            and not peer.out
                            and not getattr(peer, "_wr_closed", False)
                        ):
                            peer._wr_closed = True
                            try:
                                peer.sock.shutdown(socket.SHUT_WR)
                            except (OSError, ssl.SSLError, ValueError):
                                pass
                        if (
                            (had_out and not peer.out)
                            or len(peer.tagged) != n_t
                            or len(peer.untagged) != n_u
                            or peer.eof != was_eof
                        ):
                            changed = True
                    if changed:
                        self._io_cv.notify_all()
                    self._sync_selector(allow_write=True)
                    pending_tls = any(
                        p.pending_tls() for p in self._peers.values()
                    )
                    has_map = bool(self._selector.get_map())
                if pending_tls:
                    continue
                if has_map:
                    self._selector.select(0.2)
                else:
                    time.sleep(0.01)
        except Exception as err:  # noqa: BLE001
            with self._io_lock:
                if not self._io_stop and self._io_error is None:
                    self._io_error = err
                self._io_cv.notify_all()

    def _send_msg(self, src, dst, payload, tag=None, account_payload=None):
        wrapped = (_TAG_MAGIC, tag, payload) if tag is not None else payload
        parts = wire.encode(wrapped)
        body_len = sum(len(p) for p in parts)
        peer = self._peer(dst)
        hdr = _NET_HDR.size if self._net is not None else _LEN.size
        if account_payload is not None:
            acct_wrapped = (
                (_TAG_MAGIC, tag, account_payload)
                if tag is not None
                else account_payload
            )
            acct_bytes = sum(len(p) for p in wire.encode(acct_wrapped)) + hdr
        else:
            acct_bytes = body_len + hdr
        # Prepare immutable outgoing chunks outside `_io_lock` so encoding and
        # buffer copies never stall the background I/O thread.
        small = body_len + hdr <= 65536
        if small:
            body_bytes = b"".join(bytes(p) for p in parts)
            body_chunks = None
        else:
            body_bytes = None
            body_chunks = []
            meta = bytearray()
            for p in parts:
                if len(p) <= 4096:
                    meta += p
                else:
                    if meta:
                        body_chunks.append(memoryview(bytes(meta)))
                        meta = bytearray()
                    mv = p if isinstance(p, memoryview) else memoryview(p)
                    if not mv.readonly:
                        mv = memoryview(bytes(mv))
                    body_chunks.append(mv)
            if meta:
                body_chunks.append(memoryview(bytes(meta)))

        with self._io_lock:
            if self._io_error is not None:
                raise self._io_error
            if self._net is not None:
                # Every frame carries its departure time; this process's uplink
                # is shared by all destinations, so back-to-back frames queue
                # behind each other.
                _latency, rate = self._net
                t_depart = max(time.monotonic(), self._uplink_free)
                self._uplink_free = t_depart + (body_len + _NET_HDR.size) / rate
                hdr_bytes = _NET_HDR.pack(body_len, t_depart)
            else:
                hdr_bytes = _LEN.pack(body_len)
            if small:
                peer.out.append(memoryview(hdr_bytes + body_bytes))
            elif body_chunks and len(body_chunks[0]) <= 4096:
                peer.out.append(memoryview(hdr_bytes + bytes(body_chunks[0])))
                peer.out.extend(body_chunks[1:])
            else:
                peer.out.append(memoryview(hdr_bytes))
                peer.out.extend(body_chunks)
            self._account_send(
                dst,
                account_payload if account_payload is not None else payload,
                wire_bytes=acct_bytes,
            )
            self._wake_io()

    def _recv_msg(self, src, dst, tag=None):
        peer = self._peer(src)
        deadline = time.monotonic() + self._TIMEOUT_S
        with self._io_lock:
            while True:
                if self._io_error is not None:
                    raise self._io_error
                if tag is not None:
                    if tag in peer.tagged:
                        payload, t_deliver, frame_len = peer.tagged.pop(tag)
                        break
                elif peer.untagged:
                    payload, t_deliver, frame_len = peer.untagged.popleft()
                    break
                if peer.eof:
                    raise ConnectionError(
                        f"PriX TCP: rank {src} closed the connection"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"PriX TCP: rank {self.rank} timed out waiting for "
                        "peers"
                    )
                self._io_cv.wait(timeout=min(remaining, 1.0))
            peer.consumed(frame_len)

        if self._net is not None:
            # t_deliver was fixed when the frame arrived: departure time
            # (sender clock; all peers are on this host), queued behind earlier
            # frames on the link, plus serialization and propagation delay.
            # The background I/O thread keeps all peers moving while we sleep.
            rem = t_deliver - time.monotonic()
            if rem > 0:
                time.sleep(rem)
        with self._io_lock:
            self._account_wait(src)
        return payload

    def _peer(self, rank):
        try:
            return self._peers[rank]
        except KeyError:
            raise ValueError(
                f"PriX TCP: rank {self.rank} has no connection to rank {rank}"
            ) from None

    def _put_to_mailbox(self, dst, payload):
        self._send_msg(self.rank, dst, payload)

    def _get_from_mailbox(self, src=None):
        if src is None:
            raise ValueError("TCPCommunicator requires an explicit source rank")
        return src, self._recv_msg(src, self.rank)

    def flush(self):
        """Block until all queued outgoing data has been handed to kernel."""
        deadline = time.monotonic() + self._TIMEOUT_S
        with self._io_lock:
            self._wake_io()
            while any(p.out and not p.eof for p in self._peers.values()):
                if self._io_error is not None:
                    raise self._io_error
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"PriX TCP: rank {self.rank} timed out waiting for "
                        "peers"
                    )
                self._io_cv.wait(timeout=min(remaining, 1.0))

    @staticmethod
    def _np_reduce(arrays, op):
        if op == "sum":
            return functools.reduce(np.add, arrays)
        if op in ("xor", "bxor"):
            return functools.reduce(np.bitwise_xor, arrays)
        raise NotImplementedError(f"Unsupported reduction op: {op}")

    def _device_put(self, arr, device):
        if isinstance(arr, tuple):
            return tuple(self._device_put(x, device) for x in arr)
        if isinstance(arr, jax.Array):
            from prix.encoder import adapt_sharding

            if device is None:
                return arr
            dev = adapt_sharding(device, arr.shape)
            if not isinstance(
                dev, jax.sharding.NamedSharding
            ) and arr.devices() == {dev}:
                return arr
            return jax.device_put(arr, dev)
        if isinstance(arr, np.ndarray):
            from prix.encoder import _cpu_fast_device_put
            from prix.encoder import adapt_sharding

            if device is not None:
                device = adapt_sharding(device, arr.shape)
            fast = _cpu_fast_device_put(arr, device)
            if fast is not None:
                return fast
            # device_put is ~2x faster than jnp.asarray for large host arrays.
            return jax.device_put(arr, device)
        return arr

    def _host_payload(self, array, batched):
        if batched:
            raw = [a.share if hasattr(a, "share") else a for a in array]
            non_cpu = jax.default_backend() != "cpu"
            out = []
            for x in jax.device_get(raw):
                arr = np.asarray(x)
                if non_cpu and arr.flags.owndata:
                    arr.flags.writeable = False
                out.append(arr)
            return out
        return self._to_transport(array)

    @_logging
    def all_reduce(self, array, op="sum", batched=False, async_op=False):
        """Reduce array data across all parties and return to all."""
        raw = (
            [a.share if hasattr(a, "share") else a for a in array]
            if batched
            else (array.share if hasattr(array, "share") else array)
        )
        payload = self._host_payload(array, batched)
        tracing = trace_comm_enabled()
        cs = capture_callsite() if tracing else None
        sig = payload_shape_sig(payload) if tracing else None
        op_name = f"all_reduce:{op}"
        wire_payload = (
            wrap_trace_envelope(op_name, payload, cs) if tracing else payload
        )
        seq_id = self._next_seq_id()
        for dst in range(self.world_size):
            if dst != self.rank:
                self._send_msg(
                    self.rank,
                    dst,
                    wire_payload,
                    tag=seq_id,
                    account_payload=payload if tracing else None,
                )

        devices = (
            [self._get_device(a) for a in array]
            if batched
            else self._get_device(array)
        )
        fast_2p = self.world_size == 2 and op in ("sum", "xor", "bxor")

        def _unwrap(r, got):
            if not tracing:
                return got
            return unwrap_trace_envelope(op_name, sig, self.rank, r, cs, got)

        def _do_wait():
            if fast_2p:
                peer_rank = 1 - self.rank
                peer_payload = _unwrap(
                    peer_rank,
                    self._recv_msg(peer_rank, self.rank, tag=seq_id),
                )
                if batched:
                    return [
                        _reduce_2p_on_device(raw[k], peer_payload[k], op)
                        if _is_non_cpu_jax_array(raw[k])
                        else self._device_put(
                            self._np_reduce([payload[k], peer_payload[k]], op),
                            devices[k],
                        )
                        for k in range(len(payload))
                    ]
                if _is_non_cpu_jax_array(raw):
                    return _reduce_2p_on_device(raw, peer_payload, op)
                return self._device_put(
                    self._np_reduce([payload, peer_payload], op), devices
                )

            can_dev_reduce = op in ("sum", "xor", "bxor")
            peer_received = [
                _unwrap(r, self._recv_msg(r, self.rank, tag=seq_id))
                for r in range(self.world_size)
                if r != self.rank
            ]
            if batched:
                out = []
                for k in range(len(payload)):
                    peers_k = [p[k] for p in peer_received]
                    if (
                        can_dev_reduce
                        and peers_k
                        and _is_non_cpu_jax_array(raw[k])
                    ):
                        peer_red = (
                            peers_k[0]
                            if len(peers_k) == 1
                            else self._np_reduce(peers_k, op)
                        )
                        out.append(_reduce_2p_on_device(raw[k], peer_red, op))
                    else:
                        out.append(
                            self._device_put(
                                self._np_reduce([payload[k], *peers_k], op),
                                devices[k],
                            )
                        )
                return out
            if can_dev_reduce and peer_received and _is_non_cpu_jax_array(raw):
                peer_red = (
                    peer_received[0]
                    if len(peer_received) == 1
                    else self._np_reduce(peer_received, op)
                )
                return _reduce_2p_on_device(raw, peer_red, op)
            return self._device_put(
                self._np_reduce([payload, *peer_received], op), devices
            )

        def _is_ready():
            with self._io_lock:
                return all(
                    r == self.rank or self._peer(r).has_tag(seq_id)
                    for r in range(self.world_size)
                )

        if async_op:
            return AsyncCommHandle(_do_wait, _is_ready)
        return _do_wait()

    @_logging
    def reduce(self, array, dst, op="sum", batched=False, async_op=False):
        """Reduce array data across all parties to `dst`."""
        raw = (
            [a.share if hasattr(a, "share") else a for a in array]
            if batched
            else (array.share if hasattr(array, "share") else array)
        )
        payload = self._host_payload(array, batched)
        tracing = trace_comm_enabled()
        cs = capture_callsite() if tracing else None
        sig = payload_shape_sig(payload) if tracing else None
        op_name = f"reduce:{op}:dst={dst}"
        wire_payload = (
            wrap_trace_envelope(op_name, payload, cs) if tracing else payload
        )
        seq_id = self._next_seq_id()
        if self.rank != dst:
            self._send_msg(
                self.rank,
                dst,
                wire_payload,
                tag=seq_id,
                account_payload=payload if tracing else None,
            )
            if async_op:
                return AsyncCommHandle(lambda: None, lambda: True)
            return None

        devices = (
            [self._get_device(a) for a in array]
            if batched
            else self._get_device(array)
        )

        def _unwrap(r, got):
            if not tracing:
                return got
            return unwrap_trace_envelope(op_name, sig, self.rank, r, cs, got)

        def _do_wait():
            can_dev_reduce = op in ("sum", "xor", "bxor")
            peer_received = [
                _unwrap(r, self._recv_msg(r, self.rank, tag=seq_id))
                for r in range(self.world_size)
                if r != self.rank
            ]
            if batched:
                out = []
                for k in range(len(payload)):
                    peers_k = [p[k] for p in peer_received]
                    if (
                        can_dev_reduce
                        and peers_k
                        and _is_non_cpu_jax_array(raw[k])
                    ):
                        peer_red = (
                            peers_k[0]
                            if len(peers_k) == 1
                            else self._np_reduce(peers_k, op)
                        )
                        out.append(_reduce_2p_on_device(raw[k], peer_red, op))
                    else:
                        out.append(
                            self._device_put(
                                self._np_reduce([payload[k], *peers_k], op),
                                devices[k],
                            )
                        )
                return out
            if can_dev_reduce and peer_received and _is_non_cpu_jax_array(raw):
                peer_red = (
                    peer_received[0]
                    if len(peer_received) == 1
                    else self._np_reduce(peer_received, op)
                )
                return _reduce_2p_on_device(raw, peer_red, op)
            return self._device_put(
                self._np_reduce([payload, *peer_received], op), devices
            )

        def _is_ready():
            with self._io_lock:
                return all(
                    r == self.rank or self._peer(r).has_tag(seq_id)
                    for r in range(self.world_size)
                )

        if async_op:
            return AsyncCommHandle(_do_wait, _is_ready)
        return _do_wait()

    @_logging
    def broadcast(self, array, src, group=None, async_op=False):
        """Broadcast an array from `src` to all parties in `group`."""
        device = self._get_device(array)
        tracing = trace_comm_enabled()
        cs = capture_callsite() if tracing else None
        op_name = f"broadcast:src={src}"
        if group is None:
            targets = tuple(range(self.world_size))
            tag = self._next_seq_id()
        else:
            targets = tuple(dict.fromkeys(int(r) for r in group))
            if self.rank != src and self.rank not in targets:
                if async_op:
                    return AsyncCommHandle(lambda: array, lambda: True)
                return array
            key = (int(src), tuple(sorted(set(targets) | {int(src)})))
            sub_seq = self._group_seq_ids.get(key, 0) + 1
            self._group_seq_ids[key] = sub_seq
            tag = f"bcast:{key[0]}:{','.join(map(str, key[1]))}:{sub_seq}"
        if self.rank == src:
            raw = array.share if hasattr(array, "share") else array
            payload = self._host_payload(array, batched=False)
            wire_payload = (
                wrap_trace_envelope(op_name, payload, cs)
                if tracing
                else payload
            )
            for dst in targets:
                if dst != self.rank:
                    self._send_msg(
                        self.rank,
                        dst,
                        wire_payload,
                        tag=tag,
                        account_payload=payload if tracing else None,
                    )
            out = (
                raw
                if isinstance(raw, jax.Array)
                else self._device_put(payload, device)
            )
            if async_op:
                return AsyncCommHandle(lambda: out, lambda: True)
            return out
        else:

            def _do_wait():
                recv_payload = self._recv_msg(src, self.rank, tag=tag)
                if tracing:
                    recv_payload = unwrap_trace_envelope(
                        op_name, None, self.rank, src, cs, recv_payload
                    )
                return self._device_put(recv_payload, device)

            def _is_ready():
                with self._io_lock:
                    return self._peer(src).has_tag(tag)

            if async_op:
                return AsyncCommHandle(_do_wait, _is_ready)
            return _do_wait()

    @_logging
    def all_gather(self, array, async_op=False):
        """Gather arrays from all parties to every party."""
        payload = self._host_payload(array, batched=False)
        tracing = trace_comm_enabled()
        cs = capture_callsite() if tracing else None
        sig = payload_shape_sig(payload) if tracing else None
        wire_payload = (
            wrap_trace_envelope("all_gather", payload, cs)
            if tracing
            else payload
        )
        seq_id = self._next_seq_id()
        for dst in range(self.world_size):
            if dst != self.rank:
                self._send_msg(
                    self.rank,
                    dst,
                    wire_payload,
                    tag=seq_id,
                    account_payload=payload if tracing else None,
                )

        raw = array.share if hasattr(array, "share") else array
        device = self._get_device(array)

        def _do_wait():
            result = []
            for r in range(self.world_size):
                if r == self.rank:
                    result.append(
                        raw
                        if isinstance(raw, jax.Array)
                        else self._device_put(payload, device)
                    )
                else:
                    got = self._recv_msg(r, self.rank, tag=seq_id)
                    if tracing:
                        got = unwrap_trace_envelope(
                            "all_gather", sig, self.rank, r, cs, got
                        )
                    result.append(self._device_put(got, device))
            return result

        def _is_ready():
            with self._io_lock:
                return all(
                    r == self.rank or self._peer(r).has_tag(seq_id)
                    for r in range(self.world_size)
                )

        if async_op:
            return AsyncCommHandle(_do_wait, _is_ready)
        return _do_wait()

    @_logging
    def send(self, array, dst):
        """Send an array to destination rank `dst`."""
        payload = self._to_transport(array)
        if (
            self._dealer_shm is not None
            and self.rank == self.world_size
            and dst == 0
        ):
            self._account_send(dst, payload)
            self._dealer_shm.send(payload)
            return
        self._send_msg(self.rank, dst, payload)

    @_logging
    def recv(self, array=None, src=None):
        """Receive an array from source rank `src`."""
        if src is None:
            raise ValueError(
                "TCPCommunicator.recv requires an explicit `src` rank."
            )
        dev = self._get_device(array)
        if (
            self._dealer_shm is not None
            and self.rank == 0
            and src == self.world_size
        ):
            self._account_wait(src)
            payload = self._dealer_shm.recv(
                to_jax_cpu=(dev is None and jax.default_backend() == "cpu")
            )
            return self._device_put(payload, dev)
        return self._device_put(self._recv_msg(src, self.rank), dev)

    @_logging
    def barrier(self):
        """Synchronize all parties at a tagged barrier."""
        if self.world_size <= 1:
            return
        self._barrier_counter += 1
        tag = self._barrier_counter
        btag = f"__barrier_{tag}"
        for dst in range(self.world_size):
            if dst != self.rank:
                self._send_msg(self.rank, dst, ("barrier", tag), tag=btag)
        for src in range(self.world_size):
            if src != self.rank:
                msg = self._recv_msg(src, self.rank, tag=btag)
                if msg != ("barrier", tag):
                    raise RuntimeError(
                        f"Unexpected message during TCP barrier from rank "
                        f"{src}: expected ('barrier', {tag}), got {msg!r}"
                    )

    # ---------------------------------------------------------------- teardown
    @classmethod
    def shutdown(cls):
        """Shut down the singleton TCPCommunicator instance."""
        inst = cls._instance
        cls._instance = None
        cls.dealer_shm = None
        cls.dealer_pipes = None
        if inst is not None:
            inst.close()

    def close(self, linger=5.0):
        """Flushes pending data, then closes every connection gracefully."""
        try:
            self.flush()
        except (OSError, TimeoutError, ConnectionError) as e:
            logging.warning(
                f"PriX TCP: rank {self.rank} could not flush on shutdown: {e}"
            )
        deadline = time.monotonic() + linger
        with self._io_lock:
            self._io_shutdown_wr = True
            self._wake_io()
            while self._io_error is None and not all(
                p.eof for p in self._peers.values()
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._io_cv.wait(timeout=min(remaining, 0.05))
            self._io_stop = True
            self._wake_io()
        self._io_thread.join(timeout=5.0)
        try:
            self._selector.unregister(self._wake_r)
        except (KeyError, ValueError):
            pass
        for s in (self._wake_r, self._wake_w):
            try:
                s.close()
            except OSError:
                pass
        for peer in self._peers.values():
            try:
                self._selector.unregister(peer.sock)
            except (KeyError, ValueError):
                pass
            peer.sock.close()
        self._selector.close()
        self._peers = {}
