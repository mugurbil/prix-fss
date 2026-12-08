#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Communication backends and transport initialization for PriX."""

import logging

from prix.runtime.tls import PartyLocal

from .communicator import AsyncCommHandle
from .communicator import Communicator
from .desync import RankDesyncError
from .peer_communicator import PeerCommunicator
from .process_communicator import InProcessCommunicator
from .tcp_communicator import TCPCommunicator
from .thread_communicator import ThreadCommunicator
from .thread_communicator import _InProcCluster


def check_fss_parties():
    """Raise if an FSS protocol would run with more than 2 parties."""
    world_size = get().get_world_size()
    if world_size > 2:
        raise ValueError(
            "FSS protocols are 2-party only, but the configuration selects "
            f"one with world_size={world_size}. Use world_size=2, or settings "
            'without FSS (mpc.protocol: "beaver", encoder.lut_indexing not '
            "wave | sigma, encoder.truncation not sigma_ars | sigma_ars_floor)."
        )


def fss_active(setting_uses_fss):
    """Return True if an FSS protocol should run (enabled and 2 parties).

    One party has no FSS protocol to run. More than 2 parties raise instead of
    silently running a different protocol from the one requested, whichever way
    the configuration was changed.
    """
    if not setting_uses_fss:
        return False
    check_fss_parties()
    return get().get_world_size() == 2


_TRANSPORTS = {
    "shm": InProcessCommunicator,
    "tcp": TCPCommunicator,
    "inproc": ThreadCommunicator,
}
_transport = "shm"
_TRANSPORT_TLS = PartyLocal()


def _get_cls():
    name = getattr(_TRANSPORT_TLS, "transport", None) or _transport
    return _TRANSPORTS[name]


def get():
    """Return the active communicator instance."""
    override = getattr(_TRANSPORT_TLS, "override", None)
    if override is not None:
        return override
    cls = _get_cls()
    if not cls.is_initialized():
        raise RuntimeError(
            "PriX not initialized. Please call prix.init() first."
        )
    return cls.get()


def _init(
    rank=0,
    world_size=1,
    mailbox=None,
    barrier=None,
    init_dealer=False,
    transport=None,
    peers=None,
    tls=None,
    session=None,
    timeout=None,
    cluster=None,
    **kwargs,
):
    """Select and initialize the communicator.

    `transport` is "shm" (single-host processes, the default), "tcp" (direct
    peer-to-peer TCP, optionally TLS; needs `peers`), or "inproc" (in-process
    threads, used internally by `prix.simulate()`).
    """
    global _transport
    if transport is None:
        transport = "shm"
    if transport not in _TRANSPORTS:
        raise ValueError(
            f"Unknown transport {transport!r}; "
            f"choose from {sorted(_TRANSPORTS)}"
        )
    if transport == "inproc":
        _TRANSPORT_TLS.transport = "inproc"
    else:
        _TRANSPORT_TLS.transport = None
        _transport = transport
    cls = _get_cls()

    if cls.is_initialized():
        logging.info("Communicator is already initialized")
        return

    if transport == "tcp":
        cls.initialize(
            rank=rank,
            world_size=world_size,
            init_dealer=init_dealer,
            peers=peers,
            tls=tls,
            session=session,
            timeout=timeout,
        )
    elif transport == "inproc":
        try:
            cls.initialize(
                rank=rank,
                world_size=world_size,
                cluster=cluster,
                init_dealer=init_dealer,
            )
        except Exception:
            _TRANSPORT_TLS.transport = None
            raise
    else:
        cls.initialize(
            rank=rank,
            world_size=world_size,
            mailbox=mailbox,
            barrier=barrier,
            init_dealer=init_dealer,
        )


def uninit():
    """Shut down the active communicator."""
    cls = _get_cls()
    cls.shutdown()
    if getattr(_TRANSPORT_TLS, "transport", None) == "inproc":
        _TRANSPORT_TLS.transport = None


def is_initialized():
    """Return whether the active communicator is initialized."""
    if getattr(_TRANSPORT_TLS, "override", None) is not None:
        return True
    cls = _get_cls()
    return cls.is_initialized()


__all__ = [
    "Communicator",
    "AsyncCommHandle",
    "InProcessCommunicator",
    "PeerCommunicator",
    "RankDesyncError",
    "TCPCommunicator",
    "ThreadCommunicator",
    "_InProcCluster",
    "get",
    "_init",
    "uninit",
    "is_initialized",
]
