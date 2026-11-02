#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Communication backends and transport initialization for PriX."""

import logging

from .communicator import AsyncCommHandle
from .communicator import Communicator
from .distributed_communicator import DistributedCommunicator
from .process_communicator import InProcessCommunicator
from .tcp_communicator import TCPCommunicator


def check_fss_parties():
    """Raise if an FSS protocol would run with more than 2 parties."""
    world_size = get().get_world_size()
    if world_size > 2:
        raise ValueError(
            "FSS protocols are 2-party only, but the configuration selects "
            f"one with world_size={world_size}. Use world_size=2, or settings "
            'without FSS (mpc.protocol: "beaver", encoder.lut_indexing not '
            "wave | wave_prob | sigma, encoder.trunc_pr not sigma_ars)."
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
    "jax": DistributedCommunicator,
}
_transport = "shm"


def _get_cls():
    return _TRANSPORTS[_transport]


def get():
    """Return the active communicator instance."""
    cls = _get_cls()
    if not cls.is_initialized():
        raise RuntimeError(
            "PriX not initialized. Please call prix.init() first."
        )
    return cls.get()


def _init(
    rank=0,
    world_size=1,
    evaluator_size=0,
    mailbox=None,
    barrier=None,
    init_ttp=False,
    distributed=False,
    use_distributed=False,
    coordinator_address=None,
    transport=None,
    peers=None,
    tls=None,
    session=None,
    **kwargs,
):
    """Select and initialize the communicator.

    `transport` is "shm" (single-host processes, the default), "tcp" (direct
    peer-to-peer TCP, optionally TLS; needs `peers`), or "jax" (legacy:
    messages relayed through the jax.distributed coordinator).
    """
    global _transport
    if transport is None:
        transport = "jax" if (distributed or use_distributed) else "shm"
    if transport not in _TRANSPORTS:
        raise ValueError(
            f"Unknown transport {transport!r}; "
            f"choose from {sorted(_TRANSPORTS)}"
        )
    _transport = transport
    cls = _get_cls()

    if cls.is_initialized():
        logging.info("Communicator is already initialized")
        return

    if transport == "tcp":
        cls.initialize(
            rank=rank,
            world_size=world_size,
            evaluator_size=evaluator_size,
            init_ttp=init_ttp,
            peers=peers,
            tls=tls,
            session=session,
        )
    elif transport == "jax":
        cls.initialize(
            rank=rank,
            world_size=world_size,
            evaluator_size=evaluator_size,
            coordinator_address=coordinator_address,
            init_ttp=init_ttp,
        )
    else:
        cls.initialize(
            rank=rank,
            world_size=world_size,
            evaluator_size=evaluator_size,
            mailbox=mailbox,
            barrier=barrier,
            init_ttp=init_ttp,
        )


def uninit():
    """Shut down the active communicator."""
    cls = _get_cls()
    cls.shutdown()


def is_initialized():
    """Return whether the active communicator is initialized."""
    cls = _get_cls()
    return cls.is_initialized()


__all__ = [
    "Communicator",
    "AsyncCommHandle",
    "InProcessCommunicator",
    "DistributedCommunicator",
    "TCPCommunicator",
    "get",
    "_init",
    "uninit",
    "is_initialized",
]
