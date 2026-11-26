#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Thread-local dict proxy used to isolate party state in `prix.simulate()`."""

from collections.abc import MutableMapping
import threading


class ThreadLocalDict(MutableMapping):
    """Dictionary whose contents are isolated per thread.

    Provides the full `MutableMapping` interface (`[]`, `.get`, `.clear`,
    `.update`, `.pop`, `in`, `len`, iteration) so single-process `prix.simulate`
    party threads never clobber each other's PRNGs, dealer instances, or stats.
    """

    def __init__(self, factory=dict):
        self._tls = threading.local()
        self._factory = factory

    def _data(self):
        d = getattr(self._tls, "data", None)
        if d is None:
            d = self._tls.data = self._factory()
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
