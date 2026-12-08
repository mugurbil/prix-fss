#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Hierarchical per-module and per-op cost attribution for PriX."""

import contextlib
import dataclasses
import functools
import json
import time

import prix.communicator as comm
from prix.config import cfg
from prix.dealer.base import _PREPROC_STATS
from prix.dealer.base import pop_interceptor
from prix.dealer.base import push_interceptor
from prix.nn.base import pop_module_hook
from prix.nn.base import push_module_hook
from prix.runtime.tls import PartyLocal

_STATE = PartyLocal()


class _NoopContext:
    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


_NOOP_CTX = _NoopContext()


@dataclasses.dataclass
class BreakdownNode:
    """Inclusive and exclusive (self) MPC costs for one module or op scope."""

    name: str
    kind: str
    calls: int = 0
    rounds: int = 0
    online_bytes: int = 0
    preproc_bytes: float = 0.0
    preproc_bytes_l128: float = 0.0
    wall_ms: float = 0.0
    comm_ms: float = 0.0
    self_rounds: int = 0
    self_online_bytes: int = 0
    self_preproc_bytes: float = 0.0
    self_preproc_bytes_l128: float = 0.0
    self_wall_ms: float = 0.0
    self_comm_ms: float = 0.0
    dealer_calls: dict = dataclasses.field(default_factory=dict)
    children: list = dataclasses.field(default_factory=list)

    def to_dict(self):
        """Serialize this node and its subtree to plain JSON-safe dicts."""
        return {
            "name": self.name,
            "kind": self.kind,
            "calls": int(self.calls),
            "rounds": int(self.rounds),
            "online_bytes": int(self.online_bytes),
            "preproc_bytes": float(self.preproc_bytes),
            "preproc_bytes_l128": float(self.preproc_bytes_l128),
            "wall_ms": float(self.wall_ms),
            "comm_ms": float(self.comm_ms),
            "self_rounds": int(self.self_rounds),
            "self_online_bytes": int(self.self_online_bytes),
            "self_preproc_bytes": float(self.self_preproc_bytes),
            "self_preproc_bytes_l128": float(self.self_preproc_bytes_l128),
            "self_wall_ms": float(self.self_wall_ms),
            "self_comm_ms": float(self.self_comm_ms),
            "dealer_calls": dict(self.dealer_calls),
            "children": [c.to_dict() for c in self.children],
        }


def _fmt_bytes(n):
    n = float(n)
    if abs(n) >= 1e9:
        return f"{n / 1e9:.2f} GB"
    if abs(n) >= 1e6:
        return f"{n / 1e6:.2f} MB"
    if abs(n) >= 1e3:
        return f"{n / 1e3:.2f} KB"
    return f"{n:.0f} B"


class CostBreakdown:
    """Structured hierarchical cost breakdown produced by `breakdown()`."""

    def __init__(self, root: BreakdownNode, *, mode=None, world_size=None):
        self.root = root
        self.mode = mode
        self.world_size = world_size

    @property
    def total(self) -> BreakdownNode:
        """Root aggregate `BreakdownNode`."""
        return self.root

    def _walk(self, node, depth=0):
        yield depth, node
        for child in node.children:
            yield from self._walk(child, depth + 1)

    def tree(self):
        """Return flattened `(depth, BreakdownNode)` pairs in preorder."""
        return list(self._walk(self.root, 0))

    def _aggregate(self, kind, *, inclusive):
        agg = {}
        for _, node in self._walk(self.root):
            if node.kind != kind:
                continue
            cur = agg.get(node.name)
            if cur is None:
                cur = BreakdownNode(name=node.name, kind=kind)
                agg[node.name] = cur
            cur.calls += node.calls
            if inclusive:
                cur.rounds += node.rounds
                cur.online_bytes += node.online_bytes
                cur.preproc_bytes += node.preproc_bytes
                cur.preproc_bytes_l128 += node.preproc_bytes_l128
                cur.wall_ms += node.wall_ms
                cur.comm_ms += node.comm_ms
            else:
                cur.rounds += node.self_rounds
                cur.online_bytes += node.self_online_bytes
                cur.preproc_bytes += node.self_preproc_bytes
                cur.preproc_bytes_l128 += node.self_preproc_bytes_l128
                cur.wall_ms += node.self_wall_ms
                cur.comm_ms += node.self_comm_ms
            for k, v in node.dealer_calls.items():
                cur.dealer_calls[k] = cur.dealer_calls.get(k, 0) + v
        rows = list(agg.values())
        rows.sort(
            key=lambda r: (r.rounds, r.online_bytes, r.preproc_bytes_l128),
            reverse=True,
        )
        return rows

    def by_op(self, *, inclusive=False):
        """Return per-op aggregated `BreakdownNode` list (exclusive)."""
        return self._aggregate("op", inclusive=inclusive)

    def by_module(self, *, inclusive=True):
        """Return per-module aggregated `BreakdownNode` list (inclusive)."""
        return self._aggregate("module", inclusive=inclusive)

    def summary(
        self,
        by="op",
        *,
        top_k=None,
        fmt="text",
        inclusive=None,
    ):
        """Render a human-readable text or Markdown breakdown table."""
        if by == "tree":
            pairs = self.tree()
            if top_k is not None:
                pairs = pairs[: int(top_k)]
            rows = [
                (
                    "  " * d + n.name,
                    n.calls,
                    n.rounds,
                    n.online_bytes,
                    n.preproc_bytes_l128,
                    n.wall_ms,
                )
                for d, n in pairs
            ]
        elif by == "module":
            inc = True if inclusive is None else bool(inclusive)
            nodes = self.by_module(inclusive=inc)
            if top_k is not None:
                nodes = nodes[: int(top_k)]
            rows = [
                (
                    n.name,
                    n.calls,
                    n.rounds,
                    n.online_bytes,
                    n.preproc_bytes_l128,
                    n.wall_ms,
                )
                for n in nodes
            ]
        elif by == "op":
            inc = False if inclusive is None else bool(inclusive)
            nodes = self.by_op(inclusive=inc)
            if top_k is not None:
                nodes = nodes[: int(top_k)]
            rows = [
                (
                    n.name,
                    n.calls,
                    n.rounds,
                    n.online_bytes,
                    n.preproc_bytes_l128,
                    n.wall_ms,
                )
                for n in nodes
            ]
        else:
            raise ValueError(
                f"by must be 'op', 'module', or 'tree', got {by!r}"
            )

        tot = self.root
        tot_r = max(1, tot.rounds)
        headers = [
            by.capitalize(),
            "Calls",
            "Rounds",
            "R%",
            "Online (1P)",
            "Preproc (L128)",
            "Time (ms)",
        ]
        str_rows = []
        for name, calls, rnds, ob, pb, ms in rows:
            str_rows.append(
                [
                    name,
                    str(calls),
                    str(rnds),
                    f"{100.0 * rnds / tot_r:4.1f}%",
                    _fmt_bytes(ob),
                    _fmt_bytes(pb),
                    f"{ms:.2f}",
                ]
            )
        if by != "tree":
            str_rows.append(
                [
                    "TOTAL",
                    str(tot.calls),
                    str(tot.rounds),
                    "100.0%",
                    _fmt_bytes(tot.online_bytes),
                    _fmt_bytes(tot.preproc_bytes_l128),
                    f"{tot.wall_ms:.2f}",
                ]
            )
        if fmt == "markdown":
            lines = [
                "| " + " | ".join(headers) + " |",
                "| "
                + " | ".join(["---"] + ["---:"] * (len(headers) - 1))
                + " |",
            ]
            for r in str_rows:
                lines.append("| " + " | ".join(r) + " |")
            return "\n".join(lines)
        widths = [
            max([len(headers[i]), *(len(r[i]) for r in str_rows)])
            for i in range(len(headers))
        ]

        def fmt_row(r):
            return f"{r[0]:<{widths[0]}}  " + "  ".join(
                f"{r[i]:>{widths[i]}}" for i in range(1, len(r))
            )

        sep = "-" * len(fmt_row(headers))
        lines = [fmt_row(headers), sep]
        for idx, r in enumerate(str_rows):
            if by != "tree" and idx == len(str_rows) - 1:
                lines.append(sep)
            lines.append(fmt_row(r))
        return "\n".join(lines)

    def to_latex(
        self,
        by="op",
        *,
        top_k=None,
        caption=None,
        label=None,
        inclusive=None,
    ):
        """Render a publication-ready `booktabs` LaTeX breakdown table."""
        inc = (by == "module") if inclusive is None else bool(inclusive)
        nodes = (
            self.by_module(inclusive=inc)
            if by == "module"
            else self.by_op(inclusive=inc)
        )
        if top_k is not None:
            nodes = nodes[: int(top_k)]
        tot = self.root
        tot_r = max(1, tot.rounds)

        def _esc(s):
            return str(s).replace("_", r"\_")

        hdr_col = _esc(by.capitalize())
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            (
                f"{hdr_col} & Calls & Rounds & R\\% & "
                r"Online (1P) & Preproc (L128) \\"
            ),
            r"\midrule",
        ]
        for n in nodes:
            lines.append(
                f"{_esc(n.name)} & {n.calls} & {n.rounds} & "
                f"{100.0 * n.rounds / tot_r:.1f}\\% & "
                f"{_fmt_bytes(n.online_bytes)} & "
                f"{_fmt_bytes(n.preproc_bytes_l128)} \\\\"
            )
        lines.extend(
            [
                r"\midrule",
                f"\\textbf{{Total}} & {tot.calls} & {tot.rounds} & "
                f"100.0\\% & {_fmt_bytes(tot.online_bytes)} & "
                f"{_fmt_bytes(tot.preproc_bytes_l128)} \\\\",
                r"\bottomrule",
                r"\end{tabular}",
            ]
        )
        if caption:
            lines.append(f"\\caption{{{caption}}}")
        if label:
            lines.append(f"\\label{{{label}}}")
        lines.append(r"\end{table}")
        return "\n".join(lines)

    def to_dict(self):
        """Return a JSON-serializable dictionary of the entire breakdown."""
        return {
            "mode": self.mode,
            "world_size": self.world_size,
            "total": self.root.to_dict(),
            "by_op": [n.to_dict() for n in self.by_op(inclusive=False)],
            "by_module": [n.to_dict() for n in self.by_module(inclusive=True)],
        }

    def to_json(self, indent=2):
        """Serialize the breakdown report to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent)


class _DealerCounter:
    def __init__(self, recorder):
        self._rec = recorder

    def call(self, dealer, name, call, *args, **kwargs):
        out = call(*args, **kwargs)
        self._rec.record_dealer_call(name)
        return out


class _BreakdownRecorder:
    def __init__(self, c_inst, *, sync=False, module_names=None):
        self._c = c_inst
        self._sync = bool(sync)
        self._module_names = module_names or {}
        self.root = BreakdownNode(name="root", kind="root", calls=1)
        self._stack = []  # list of (node, snap_start, child_totals)

    def _snap(self):
        c = self._c
        return (
            int(getattr(c, "comm_rounds", 0)) if c is not None else 0,
            int(getattr(c, "comm_bytes", 0)) if c is not None else 0,
            float(getattr(c, "comm_time", 0.0)) if c is not None else 0.0,
            int(_PREPROC_STATS["bits"]),
            int(_PREPROC_STATS["bits_l128"]),
            time.perf_counter(),
        )

    def _find_or_create_child(self, parent, name, kind):
        for ch in parent.children:
            if ch.name == name and ch.kind == kind:
                return ch
        ch = BreakdownNode(name=name, kind=kind)
        parent.children.append(ch)
        return ch

    def enter_root(self):
        self._stack.append((self.root, self._snap(), [0, 0, 0.0, 0, 0, 0.0]))

    def exit_root(self):
        if self._sync:
            self._sync_device()
        node, start, child = self._stack.pop()
        self._apply_delta(node, start, child)

    def push(self, name, kind):
        parent = self._stack[-1][0] if self._stack else self.root
        node = self._find_or_create_child(parent, name, kind)
        node.calls += 1
        self._stack.append((node, self._snap(), [0, 0, 0.0, 0, 0, 0.0]))

    def pop(self):
        if self._sync:
            self._sync_device()
        node, start, child = self._stack.pop()
        dr, db, dcm, dpb, dpb128, dwall = self._apply_delta(node, start, child)
        if self._stack:
            p_child = self._stack[-1][2]
            p_child[0] += dr
            p_child[1] += db
            p_child[2] += dcm
            p_child[3] += dpb
            p_child[4] += dpb128
            p_child[5] += dwall

    def _apply_delta(self, node, start, child):
        end = self._snap()
        dr = end[0] - start[0]
        db = end[1] - start[1]
        dcm = (end[2] - start[2]) * 1e3
        dpb = end[3] - start[3]
        dpb128 = end[4] - start[4]
        dwall = (end[5] - start[5]) * 1e3

        node.rounds += dr
        node.online_bytes += db
        node.comm_ms += dcm
        node.preproc_bytes += dpb / 8.0
        node.preproc_bytes_l128 += dpb128 / 8.0
        node.wall_ms += dwall

        node.self_rounds += max(0, dr - child[0])
        node.self_online_bytes += max(0, db - child[1])
        node.self_comm_ms += max(0.0, dcm - child[2])
        node.self_preproc_bytes += max(0.0, (dpb - child[3]) / 8.0)
        node.self_preproc_bytes_l128 += max(0.0, (dpb128 - child[4]) / 8.0)
        node.self_wall_ms += max(0.0, dwall - child[5])
        return dr, db, dcm, dpb, dpb128, dwall

    def record_dealer_call(self, name):
        if self._stack:
            node = self._stack[-1][0]
            node.dealer_calls[name] = node.dealer_calls.get(name, 0) + 1

    def module_hook(self, module, args, kwargs, proceed):
        name = self._module_names.get(id(module)) or type(module).__name__
        self.push(name, "module")
        try:
            return proceed()
        finally:
            self.pop()

    @staticmethod
    def _sync_device():
        try:
            import jax

            jax.effects_barrier()
        except Exception:  # noqa: BLE001
            pass


class _ActiveScope:
    __slots__ = ("_rec", "_name", "_kind")

    def __init__(self, rec, name, kind):
        self._rec = rec
        self._name = name
        self._kind = kind

    def __enter__(self):
        self._rec.push(self._name, self._kind)
        return self

    def __exit__(self, exc_type, exc, tb):
        self._rec.pop()
        return False


def cost_scope(name, *, kind="op"):
    """Record MPC costs inside a named scope (zero-cost no-op when inactive)."""
    rec = getattr(_STATE, "active", None)
    if rec is None:
        return _NOOP_CTX
    return _ActiveScope(rec, name, kind)


def scoped(name, *, kind="op"):
    """Decorator wrapping a function in a `cost_scope` (no-op when inactive)."""

    def _dec(fn):
        @functools.wraps(fn)
        def _wrapped(*args, **kwargs):
            rec = getattr(_STATE, "active", None)
            if rec is None:
                return fn(*args, **kwargs)
            label = name(*args, **kwargs) if callable(name) else name
            rec.push(label, kind)
            try:
                return fn(*args, **kwargs)
            finally:
                rec.pop()

        return _wrapped

    return _dec


class _BreakdownHandle:
    """Context handle yielded by `breakdown()`; `.result` is `CostBreakdown`."""

    def __init__(self):
        self.result: CostBreakdown | None = None

    def summary(self, *args, **kwargs):
        """Delegate to `self.result.summary(...)`."""
        return self.result.summary(*args, **kwargs)

    def to_latex(self, *args, **kwargs):
        """Delegate to `self.result.to_latex(...)`."""
        return self.result.to_latex(*args, **kwargs)

    def to_dict(self):
        """Delegate to `self.result.to_dict()`."""
        return self.result.to_dict()


@contextlib.contextmanager
def breakdown(root=None, *, sync=False, comm_override=None, mode=None):
    """Attribute MPC rounds, bytes, preprocessing keys, and time per module/op.

    Usage inside a party function:

        with prix.diagnostics.breakdown(root=model) as bd:
            out = model(x).reconstruct()
        print(bd.summary(by="op"))
        print(bd.summary(by="module"))
    """
    c = (
        comm_override
        if comm_override is not None
        else (comm.get() if comm.is_initialized() else None)
    )
    old_v = c.is_verbose() if c is not None else False
    old_sync = comm.Communicator.sync_before_timing
    module_names = {}
    if root is not None and hasattr(root, "named_modules"):
        for path, mod in root.named_modules():
            module_names[id(mod)] = path or type(mod).__name__
    rec = _BreakdownRecorder(c, sync=sync, module_names=module_names)
    handle = _BreakdownHandle()
    dealer_icpt = _DealerCounter(rec)

    prev_active = getattr(_STATE, "active", None)
    if c is not None:
        c.set_verbosity(True)
    if sync:
        comm.Communicator.sync_before_timing = True
    _STATE.active = rec
    mod_hook = rec.module_hook
    push_module_hook(mod_hook)
    push_interceptor(dealer_icpt)
    rec.enter_root()
    try:
        yield handle
    finally:
        rec.exit_root()
        pop_interceptor(dealer_icpt)
        pop_module_hook(mod_hook)
        _STATE.active = prev_active
        if sync:
            comm.Communicator.sync_before_timing = old_sync
        if c is not None:
            c.set_verbosity(old_v)
        ws = c.get_world_size() if c is not None else None
        eff_mode = mode if mode is not None else cfg.current_mode
        handle.result = CostBreakdown(rec.root, mode=eff_mode, world_size=ws)
