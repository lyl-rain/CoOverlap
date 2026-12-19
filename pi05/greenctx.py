"""CUDA Green Contexts for the block graphs: the board's second SM partition path, next to libsmctrl's TPC masks.

A green context is carved out of the device's SMs by the driver. probe/ctx_helpers.cu makes the driver calls —
the same ones as probe/greenctx_probe.cu, with which what they do on the AGX Orin was measured
(results/20261209-greenctx-acceptance, modes pure, streams, pair, graph): a context of n SMs runs on
SMs {0 .. n-1}, its complement in a split on {n .. 15}; a CUDA graph takes the partition of the context its
capture stream belongs to, whichever stream launches it afterwards; a stream of the primary context is not held
back by an idle green context. Neither path is validated on the Orin NX.

GreenShares answers what pair_run.Pair asks of partition.StreamMasks, so that runner works on this path as it is:
`lowest(n)` names the lowest n TPCs (2n SMs), `masked_stream(tpcs)` is a stream of the green context on exactly
those SMs, and `others`, `tpcs` and `clear` are as before. There is no mask to set or clear: the partition is made
when a quota's stream is first asked for, both shares of a quota come out of one split, and the contexts live as
long as this object (creating one costs about 2 ms of host time, an idle one reserves nothing).

A stream of a green context is a torch.cuda.ExternalStream: torch launches on it as on any other stream, so
Blocks.capture(key, stream, witness) records the block's graph inside that context.
"""
import ctypes

import torch


class GreenShares:
    """Green contexts by TPC quota, in the place of partition.StreamMasks."""

    def __init__(self, library, tpcs=8):
        self.lib = ctypes.CDLL(str(library))
        handle, count = ctypes.c_ulonglong, ctypes.c_uint
        self.lib.cx_green_split.argtypes = [count] + [ctypes.POINTER(handle), ctypes.POINTER(handle),
                                                       ctypes.POINTER(count)] * 2
        self.lib.cx_green_split.restype = ctypes.c_int
        self.lib.cx_green_split_destroy.argtypes = [handle] * 4
        self.lib.cx_green_split_destroy.restype = ctypes.c_int
        self.lib.cx_device_sms.argtypes = [ctypes.POINTER(count), ctypes.POINTER(count)]
        self.lib.cx_device_sms.restype = ctypes.c_int
        self.lib.cx_last_error.restype = ctypes.c_char_p
        torch.cuda.init()  # the primary context has to exist before a green context is made from it
        sms, smallest = count(), count()
        self._ok(self.lib.cx_device_sms(ctypes.byref(sms), ctypes.byref(smallest)), "cx_device_sms")
        if sms.value % tpcs:
            raise RuntimeError(f"{sms.value} SMs do not split into {tpcs} equal TPCs")
        self.sms, self.min_partition, self.tpcs = sms.value, smallest.value, tpcs
        self.per_tpc = sms.value // tpcs  # the SMs of one TPC: TPC i is {per_tpc * i, ..., per_tpc * i + per_tpc - 1}
        self.splits = {}  # lowest SMs of the split -> {"low", "high": ExternalStream; "handles"; "granted"}

    def _ok(self, code, what):
        if code:
            raise RuntimeError(f"{what}: {self.lib.cx_last_error().decode()} (CUDA error {code})")

    def lowest(self, n):
        return list(range(n))

    def highest(self, n):
        return list(range(self.tpcs - n, self.tpcs))

    def others(self, tpcs):
        return [tpc for tpc in range(self.tpcs) if tpc not in set(tpcs)]

    def set(self, stream, enabled):
        raise NotImplementedError("a green context has no mask to set: its partition is made when it is created")

    def clear(self, stream):
        """Nothing to clear: a green context keeps its SMs for as long as it exists."""

    def _split(self, low_sms):
        if low_sms not in self.splits:
            handles = {name: ctypes.c_ulonglong() for name in ("low_ctx", "low_stream", "high_ctx", "high_stream")}
            granted = {name: ctypes.c_uint() for name in ("low", "high")}
            self._ok(self.lib.cx_green_split(
                low_sms, ctypes.byref(handles["low_ctx"]), ctypes.byref(handles["low_stream"]),
                ctypes.byref(granted["low"]), ctypes.byref(handles["high_ctx"]), ctypes.byref(handles["high_stream"]),
                ctypes.byref(granted["high"])), "cuGreenCtxCreate")
            self.splits[low_sms] = {
                "handles": handles, "granted": {name: value.value for name, value in granted.items()},
                "low": torch.cuda.ExternalStream(handles["low_stream"].value),
                "high": torch.cuda.ExternalStream(handles["high_stream"].value)}
        return self.splits[low_sms]

    def masked_stream(self, enabled):
        """A stream of the green context on exactly the SMs of `enabled` TPCs — the lowest n TPCs, or all but the
        lowest k (what others(lowest(k)) names). Any other set of TPCs is not a split the driver makes."""
        tpcs = sorted(enabled)
        if tpcs == list(range(len(tpcs))):  # the lowest n
            return self._split(self.per_tpc * len(tpcs))["low"]
        if tpcs == list(range(self.tpcs - len(tpcs), self.tpcs)):  # all but the lowest k
            return self._split(self.sms - self.per_tpc * len(tpcs))["high"]
        raise ValueError(f"green contexts are the lowest n SMs or all but the lowest k, not TPCs {tpcs}")

    def quota_sms(self, low_tpcs):
        """-> ({SMs of the lowest `low_tpcs` TPCs}, {SMs of the other TPCs}) as two green contexts give them."""
        low = self.per_tpc * low_tpcs
        return list(range(low)), list(range(low, self.sms))

    def close(self):
        for split in self.splits.values():
            h = split["handles"]
            self._ok(self.lib.cx_green_split_destroy(h["low_ctx"].value, h["low_stream"].value,
                                                     h["high_ctx"].value, h["high_stream"].value),
                     "cuGreenCtxDestroy")
        self.splits = {}

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001  - at interpreter exit nothing can be reported any more
            pass
