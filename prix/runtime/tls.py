#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Party-local storage isolating concurrent `prix.simulate()` parties.

Within a single party, helper worker threads (such as `MicroBatchPipeline`
lanes) bind to the parent party's token via `bind_party_context` so they share
that party's PRNGs, dealer interceptors, config overrides, and communicator
state while remaining isolated from other parties in `prix.simulate()`.
"""

from collections.abc import MutableMapping
import contextlib
import threading
import weakref

_CTX = threading.local()


def current_party_token():
    """Return the weak-referenceable token identifying the current party."""
    token = getattr(_CTX, "token", None)
    return token if token is not None else threading.current_thread()


@contextlib.contextmanager
def bind_party_context(token):
    """Bind the current thread to another thread's party-local storage."""
    prev = getattr(_CTX, "token", None)
    _CTX.token = token
    try:
        yield
    finally:
        _CTX.token = prev


class PartyLocal:
    """Drop-in `threading.local` shared by a party's worker lanes."""

    def __init__(self):
        object.__setattr__(self, "_store", weakref.WeakKeyDictionary())
        object.__setattr__(self, "_lock", threading.Lock())

    def _ns(self):
        token = current_party_token()
        store = object.__getattribute__(self, "_store")
        ns = store.get(token)
        if ns is None:
            with object.__getattribute__(self, "_lock"):
                ns = store.get(token)
                if ns is None:
                    ns = {}
                    store[token] = ns
        return ns

    def __getattr__(self, name):
        ns = object.__getattribute__(self, "_ns")()
        try:
            return ns[name]
        except KeyError:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute {name!r}"
            ) from None

    def __setattr__(self, name, value):
        object.__getattribute__(self, "_ns")()[name] = value

    def __delattr__(self, name):
        ns = object.__getattribute__(self, "_ns")()
        try:
            del ns[name]
        except KeyError:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute {name!r}"
            ) from None


class ThreadLocalDict(MutableMapping):
    """Dictionary whose contents are isolated per party.

    Provides the full `MutableMapping` interface (`[]`, `.get`, `.clear`,
    `.update`, `.pop`, `in`, `len`, iteration) so single-process `prix.simulate`
    party threads never clobber each other's PRNGs, dealer instances, or stats,
    while worker lanes bound via `bind_party_context` share their party's state.
    """

    def __init__(self, factory=dict):
        self._store = weakref.WeakKeyDictionary()
        self._lock = threading.Lock()
        self._factory = factory

    def _data(self):
        token = current_party_token()
        d = self._store.get(token)
        if d is None:
            with self._lock:
                d = self._store.get(token)
                if d is None:
                    d = self._factory()
                    self._store[token] = d
        return d

    def __getitem__(self, key):
        return self._data()[key]

    def __setitem__(self, key, value):
        self._data()[key] = value

    def __delitem__(self, key):
        del self._data()[key]

    def __iter__(self):
        return iter(self._data())

    def __len__(self):
        return len(self._data())

    def __repr__(self):
        return repr(self._data())

    def copy(self):
        """Return a shallow dict copy of the current thread's mapping."""
        return dict(self._data())
