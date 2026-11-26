#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in rank-desync and deadlock diagnostics for PriX communicators."""

import os
import sys
import traceback

import numpy as np

from prix.config import cfg

_TRACE_MAGIC = b"PRIX_TRACE\x01"


class RankDesyncError(RuntimeError):
    """Raised when MPC parties execute mismatched or deadlocked collectives."""


def trace_comm_enabled():
    """Return True if collective trace/desync checking is enabled."""
    dbg = getattr(cfg, "debug", None)
    if dbg is not None and bool(getattr(dbg, "trace_comm", False)):
        return True
    raw = os.environ.get("PRIX_TRACE_COMM", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def capture_callsite(skip_prefix=None):
    """Return a concise callsite string outside `prix/communicator/`."""
    frame = sys._getframe(1)
    prix_frame = None
    user_frame = None
    comm_marker = os.path.join("prix", "communicator")
    prix_marker = os.path.sep + "prix" + os.path.sep
    while frame is not None:
        fname = frame.f_code.co_filename
        if comm_marker not in fname and (
            skip_prefix is None or skip_prefix not in fname
        ):
            loc = (
                f"{os.path.basename(fname)}:{frame.f_lineno} "
                f"({frame.f_code.co_name})"
            )
            if prix_marker in fname:
                if prix_frame is None:
                    prix_frame = loc
            else:
                user_frame = loc
                break
        frame = frame.f_back
    if prix_frame and user_frame:
        return f"{user_frame} -> {prix_frame}"
    return user_frame or prix_frame or "<unknown>"


def format_stack_brief(frame, limit=6):
    """Format the top frames of a live thread stack outside communicators."""
    comm_marker = os.path.join("prix", "communicator")
    lines = []
    for fs in reversed(traceback.extract_stack(frame)):
        if comm_marker in fs.filename:
            continue
        lines.append(
            f"    at {os.path.basename(fs.filename)}:{fs.lineno} ({fs.name})"
        )
        if len(lines) >= limit:
            break
    return "\n".join(lines)


def payload_shape_sig(payload):
    """Return a compact, value-free shape/dtype signature for `payload`."""
    if hasattr(payload, "share"):
        payload = payload.share
    if isinstance(payload, np.ndarray) or (
        hasattr(payload, "shape") and hasattr(payload, "dtype")
    ):
        return ("arr", tuple(int(d) for d in payload.shape), str(payload.dtype))
    if isinstance(payload, (list, tuple)):
        kind = "list" if isinstance(payload, list) else "tuple"
        if len(payload) <= 8:
            return (kind, tuple(payload_shape_sig(x) for x in payload))
        return (kind, len(payload))
    if isinstance(payload, dict):
        return ("dict", len(payload))
    return (type(payload).__name__,)


def wrap_trace_envelope(op, payload, callsite):
    """Wrap `payload` in a pickle-free trace-checking envelope."""
    return (
        _TRACE_MAGIC,
        str(op),
        payload_shape_sig(payload),
        str(callsite),
        payload,
    )


def unwrap_trace_envelope(
    expected_op, expected_sig, my_rank, peer_rank, my_callsite, raw
):
    """Validate and unwrap a trace envelope; raise `RankDesyncError`."""
    if not (
        isinstance(raw, tuple)
        and len(raw) == 5
        and isinstance(raw[0], bytes)
        and raw[0] == _TRACE_MAGIC
    ):
        raise RankDesyncError(
            f"MPC parties diverged (rank {my_rank} has debug.trace_comm=True "
            f"waiting on {expected_op} at {my_callsite}, but rank {peer_rank} "
            "sent an untraced message)"
        )
    _, peer_op, peer_sig, peer_callsite, payload = raw
    mismatch = peer_op != str(expected_op) or (
        expected_sig is not None and peer_sig != expected_sig
    )
    if mismatch:
        raise RankDesyncError(
            "MPC parties diverged:\n"
            f"  rank {my_rank}: {expected_op} sig={expected_sig} "
            f"at {my_callsite}\n"
            f"  rank {peer_rank}: {peer_op} sig={peer_sig} at {peer_callsite}"
        )
    return payload
