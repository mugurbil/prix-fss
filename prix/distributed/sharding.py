#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Intra-party multi-device sharding across CPU, GPU, and TPU meshes.

Each MPC party process manages a local JAX `Mesh` over its own accelerators
(`jax.local_devices()`), while inter-party MPC collectives run between party
processes over `TCPCommunicator` (or `InProcessCommunicator`).

Because additive secret sharing over Z_{2^64} is linear, intra-party tensor
parallelism (Megatron-style ColumnParallel / RowParallel / ParallelAttention /
ShardedMoE) adds zero inter-party MPC communication rounds or bytes: shard-wise
Beaver openings occur between corresponding party shards, and cross-shard
reductions (`psum`) execute locally inside each party over NVLink or TPU ICI.
"""

import os

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec
import numpy as np

import prix.communicator as comm
from prix.config import cfg
from prix.encoder import DATATYPE
from prix.encoder import adapt_sharding
from prix.encoder import to_jax

_CURRENT_MESH = None


def reset_mesh():
    """Clear the active sharding mesh (called by `prix.uninit`)."""
    global _CURRENT_MESH
    _CURRENT_MESH = None


def get_party_devices(tp_degree=None, dp_degree=1, devices=None, backend=None):
    """Returns the list of local JAX devices assigned to the current MPC party.

    Works seamlessly in both deployment modes:
      1. Multi-Instance GCP Mode: each party runs on its own VM with `K` local
         accelerators (`len(jax.local_devices()) == K`), so every party uses
         `jax.local_devices()[:K]`.
      2. Single-Host Multi-Device Mode: `N` party processes share a single host
         with `N * K` visible devices (e.g., 4 GPUs or 4 XLA CPU devices for 2
         parties of 2 devices each), so party `rank` slices
         `jax.local_devices()[rank * K : (rank + 1) * K]`.
    """
    if devices is not None:
        return list(devices)

    all_devs = list(jax.local_devices(backend=backend))
    world_size = comm.get().get_world_size() if comm.is_initialized() else 1
    rank = comm.get().get_rank() if comm.is_initialized() else 0
    dedicated = os.environ.get("PRIX_DEDICATED_HOST", "").lower() in (
        "1",
        "true",
        "yes",
    )

    if tp_degree is None:
        if (
            not dedicated
            and world_size > 1
            and len(all_devs) >= world_size * dp_degree
            and len(all_devs) % (world_size * dp_degree) == 0
        ):
            tp_degree = len(all_devs) // (world_size * dp_degree)
        else:
            tp_degree = max(1, len(all_devs) // max(1, dp_degree))

    total_k = int(tp_degree) * int(dp_degree)
    if len(all_devs) < total_k:
        raise ValueError(
            f"Requested {total_k} devices per party "
            f"(tp_degree={tp_degree}, dp_degree={dp_degree}), "
            f"but only {len(all_devs)} local devices are available: {all_devs}"
        )

    if (
        not dedicated
        and world_size > 1
        and len(all_devs) >= world_size * total_k
    ):
        start = (rank % world_size) * total_k
        return all_devs[start : start + total_k]
    return all_devs[:total_k]


def init_device_mesh(tp_degree=None, dp_degree=1, devices=None, backend=None):
    """Initializes and activates the intra-party JAX `Mesh` for this party.

    - When `dp_degree == 1`, creates a 1D mesh with axis `('tp',)`.
    - When `dp_degree > 1`, creates a 2D mesh with axes `('dp', 'tp')`.
    """
    global _CURRENT_MESH
    party_devs = get_party_devices(
        tp_degree=tp_degree,
        dp_degree=dp_degree,
        devices=devices,
        backend=backend,
    )
    dp = int(dp_degree)
    tp = len(party_devs) // dp
    if dp == 1:
        dev_grid = np.array(party_devs, dtype=object)
        mesh = Mesh(dev_grid, ("tp",))
    else:
        dev_grid = np.array(party_devs, dtype=object).reshape(dp, tp)
        mesh = Mesh(dev_grid, ("dp", "tp"))
    _CURRENT_MESH = mesh
    return mesh


def _resolve_mesh(mesh=None):
    m = mesh if mesh is not None else _CURRENT_MESH
    if m is None:
        m = init_device_mesh()
    return m


def replicated(mesh=None):
    """Replicated sharding `PartitionSpec()` across all devices in the mesh."""
    return NamedSharding(_resolve_mesh(mesh), PartitionSpec())


def col_sharded(mesh=None, ndim=2):
    """Shards the last dimension across `'tp'`: `PartitionSpec(..., 'tp')`."""
    prefix = (None,) * max(0, int(ndim) - 1)
    return NamedSharding(_resolve_mesh(mesh), PartitionSpec(*prefix, "tp"))


def row_sharded(mesh=None, axis=0, ndim=2):
    """Shards dimension `axis` across `'tp'` (e.g. `(out, in)`)."""
    spec = [None] * int(ndim)
    spec[axis] = "tp"
    return NamedSharding(_resolve_mesh(mesh), PartitionSpec(*spec))


def head_sharded(mesh=None):
    """Shards attention heads `(B, H, T, D_h)` along `'tp'` (and `'dp'`)."""
    m = _resolve_mesh(mesh)
    b_ax = "dp" if "dp" in m.axis_names else None
    return NamedSharding(m, PartitionSpec(b_ax, "tp", None, None))


def expert_sharded(mesh=None):
    """Shards MoE experts `(E, D_1, D_2)` along `'tp'`."""
    return NamedSharding(_resolve_mesh(mesh), PartitionSpec("tp", None, None))


def batch_sharded(mesh=None, ndim=3):
    """Shards batch dimension 0 along `'dp'` (if 2D mesh) or `'tp'`."""
    m = _resolve_mesh(mesh)
    axis = "dp" if "dp" in m.axis_names else "tp"
    suffix = (None,) * max(0, int(ndim) - 1)
    return NamedSharding(m, PartitionSpec(axis, *suffix))


def shard_array(x, sharding):
    """Places a `prix.Array`, `jax.Array`, or `np.ndarray` onto `sharding`."""
    from prix.array import Array

    if isinstance(sharding, PartitionSpec):
        sharding = NamedSharding(_resolve_mesh(), sharding)

    if isinstance(x, Array):
        target = adapt_sharding(sharding, x.shape)
        x.share = to_jax(x.share, device=target, dtype=DATATYPE)
        x.device = target
        if getattr(x, "_plain_encoded", None) is not None:
            from prix.diagnostics.cost_model import _MetaShare

            if not isinstance(x._plain_encoded, _MetaShare):
                pe_dev = (
                    jax.devices("cpu")[0]
                    if bool(getattr(cfg.mpc, "offload_plain_weights", False))
                    else target
                )
                x._plain_encoded = to_jax(
                    x._plain_encoded, device=pe_dev, dtype=DATATYPE
                )
        return x
    if isinstance(x, (jax.Array, np.ndarray)):
        target = adapt_sharding(sharding, x.shape)
        return jax.device_put(jnp.asarray(x), target)
    raise TypeError(f"Cannot shard object of type {type(x)}")


def infer_matmul_sharding(mesh, spec_a, shape_a, spec_b, shape_b, shape_c):
    """Infers the output `NamedSharding` of `a @ b` matching XLA GSPMD rules."""
    rc = len(shape_c)
    if rc == 0:
        return NamedSharding(mesh, PartitionSpec())
    a_1d = len(shape_a) == 1
    b_1d = len(shape_b) == 1
    sa = list(spec_a) + [None] * max(0, len(shape_a) - len(spec_a))
    sb = list(spec_b) + [None] * max(0, len(shape_b) - len(spec_b))
    a_batch = sa[:-2] if not a_1d else []
    b_batch = sb[:-2] if not b_1d else []
    n_batch = rc - (0 if a_1d else 1) - (0 if b_1d else 1)
    a_batch = [None] * max(0, n_batch - len(a_batch)) + a_batch
    b_batch = [None] * max(0, n_batch - len(b_batch)) + b_batch
    sc = [None] * rc
    used = set()
    for i in range(n_batch):
        v = a_batch[i] if a_batch[i] is not None else b_batch[i]
        if v is not None and v not in used:
            sc[i] = v
            used.add(v)
    pos = n_batch
    if not a_1d:
        m_spec = sa[-2]
        if m_spec is not None and m_spec not in used:
            sc[pos] = m_spec
            used.add(m_spec)
        pos += 1
    if not b_1d:
        n_spec = sb[-1]
        if n_spec is not None and n_spec not in used:
            sc[pos] = n_spec
            used.add(n_spec)
    if all(x is None for x in sc):
        return NamedSharding(mesh, PartitionSpec())
    return adapt_sharding(NamedSharding(mesh, PartitionSpec(*sc)), shape_c)


def infer_triple_devices(op, x, y):
    """Infers `(dev_a, dev_b, dev_c)` placements for Beaver triples.

    When neither `x` nor `y` uses multi-device `NamedSharding`, returns the
    single device.
    """
    dx = x.device
    dy = y.device
    has_named = isinstance(dx, NamedSharding) or isinstance(dy, NamedSharding)
    if not has_named:
        d = dx if dx is not None else dy
        return d, d, d

    mesh = dx.mesh if isinstance(dx, NamedSharding) else dy.mesh
    s0, s1 = x.size(), y.size()
    dev_a = (
        adapt_sharding(dx, s0)
        if isinstance(dx, NamedSharding)
        else NamedSharding(mesh, PartitionSpec())
    )
    dev_b = (
        adapt_sharding(dy, s1)
        if isinstance(dy, NamedSharding)
        else NamedSharding(mesh, PartitionSpec())
    )

    if op == "mul":
        c_shape = jnp.broadcast_shapes(s0, s1)
        base = dev_a if len(dev_a.spec) > 0 else dev_b
        dev_c = adapt_sharding(base, c_shape)
    elif op == "matmul":
        if len(s0) == 1 and len(s1) == 1:
            c_shape = ()
        elif len(s0) == 1:
            c_shape = s1[:-2] + (s1[-1],)
        elif len(s1) == 1:
            c_shape = s0[:-1]
        else:
            c_shape = jnp.broadcast_shapes(s0[:-2], s1[:-2]) + (s0[-2], s1[-1])
        dev_c = infer_matmul_sharding(
            mesh, dev_a.spec, s0, dev_b.spec, s1, c_shape
        )
    else:
        dev_c = NamedSharding(mesh, PartitionSpec())
    return dev_a, dev_b, dev_c
