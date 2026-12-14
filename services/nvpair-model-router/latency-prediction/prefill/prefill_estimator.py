# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Instance-specific full prefill predictions. Durations use seconds."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
import logging
from math import isfinite
from statistics import fmean
from threading import RLock
from typing import Iterable, Sequence

from vllm_apc import PrefixLookup


@dataclass(frozen=True)
class TaskKey:
    originated_from: str
    engine: str
    run_id: str
    id: str


@dataclass(frozen=True)
class RateSample:
    profile_id: str
    gpu_percent: int | None
    cpu_percent: int | None
    bandwidth_gbps: float | None
    prefill_tps: float
    stress_group: str = ""
    # decode_tps is measured in the same campaign and left optional: a table
    # without the column keeps working, and routing falls back to its configured
    # per-token time.
    decode_tps: float | None = None


class RateUnavailable(LookupError):
    pass


class PredictionMissing(LookupError):
    pass


def _bucket(percent: int | None, width: int) -> int:
    if type(percent) not in (int, float) or not 0 <= percent <= 100:
        raise ValueError("load must be a percentage in [0, 100]")
    return int(min(percent, 99) // width)


def _idle_sample(sample):
    return (
        sample.stress_group == "baseline_0"
        and sample.gpu_percent is None
        and sample.cpu_percent is None
        and sample.bandwidth_gbps is None
    )


class RateTable:
    def __init__(self, samples: Iterable[RateSample], bin_width: int = 10, *, baseline_fallback=False):
        if type(bin_width) is not int or not 1 <= bin_width <= 100:
            raise ValueError("bin_width must be an integer in [1, 100]")
        self._width = bin_width
        self.samples = tuple(samples)
        self._curves = {}
        points = defaultdict(list)
        for sample in self.samples:
            if sample.stress_group.startswith("bandwidth_"):
                continue
            if _idle_sample(sample):
                axes = [("gpu", 0), ("cpu", 0)]
            elif sample.gpu_percent is not None and sample.cpu_percent is None:
                axes = [("gpu", sample.gpu_percent)]
            elif sample.cpu_percent is not None and sample.gpu_percent is None:
                axes = [("cpu", sample.cpu_percent)]
            else:
                continue
            for axis, load in axes:
                if type(load) is not int or not 0 <= load <= 100:
                    continue
                for stage, speed in (("prefill", sample.prefill_tps), ("decode", sample.decode_tps)):
                    if speed is not None and isfinite(speed) and speed > 0:
                        points[sample.profile_id, stage, axis, load].append(speed)
        for (profile, stage, axis, load), values in points.items():
            self._curves.setdefault((profile, stage, axis), []).append((load, fmean(values)))
        for curve in self._curves.values():
            curve.sort()

        groups = defaultdict(list)
        baselines = defaultdict(list)
        for sample in self.samples:
            if not isfinite(sample.prefill_tps) or sample.prefill_tps <= 0:
                continue
            if baseline_fallback and sample.stress_group == "baseline_0":
                baselines[sample.profile_id].append(sample.prefill_tps)
            try:
                gpu = _bucket(sample.gpu_percent, bin_width)
                cpu = _bucket(sample.cpu_percent, bin_width)
            except ValueError:
                continue
            groups[sample.profile_id, gpu, cpu].append(sample.prefill_tps)
        self._baselines = {profile: fmean(values) for profile, values in baselines.items()}
        self._rates = {key: fmean(values) for key, values in groups.items()}

        decode_groups = defaultdict(list)
        decode_by_load = defaultdict(list)
        for sample in self.samples:
            if sample.decode_tps is None or not isfinite(sample.decode_tps) or sample.decode_tps <= 0:
                continue
            # The two percentages are optional independently: a one-factor run
            # records only the load it induced, and a baseline records neither.
            try:
                gpu = _bucket(sample.gpu_percent, bin_width)
            except ValueError:
                gpu = None
            try:
                cpu = _bucket(sample.cpu_percent, bin_width)
            except ValueError:
                cpu = None
            if gpu is None:
                if _idle_sample(sample):
                    decode_by_load[sample.profile_id, 0].append(sample.decode_tps)
                continue
            decode_by_load[sample.profile_id, gpu].append(sample.decode_tps)
            if cpu is not None:
                decode_groups[sample.profile_id, gpu, cpu].append(sample.decode_tps)
        self._decode_tps = {key: fmean(values) for key, values in decode_groups.items()}
        self._decode_by_load = {key: fmean(values) for key, values in decode_by_load.items()}

    def _interpolate(self, profile, stage, gpu, cpu):
        # The M4 campaign varied one resource at a time. Avoid counting
        # the same slowdown twice when both resources are busy.
        speeds = []
        for axis, load in (("gpu", gpu), ("cpu", cpu)):
            curve = self._curves.get((profile, stage, axis))
            if not curve or len(curve) < 2 or load is None:
                continue
            if type(load) not in (int, float) or not 0 <= load <= 100:
                raise ValueError("invalid load percentage")
            if load < curve[0][0]:
                continue
            index = bisect_left(curve, (load,))
            if index == len(curve):
                speeds.append(curve[-1][1])
            elif curve[index][0] == load:
                speeds.append(curve[index][1])
            else:
                left, low = curve[index - 1]
                right, high = curve[index]
                speeds.append(low + (high - low) * (load - left) / (right - left))
        return min(speeds, default=None)

    def lookup_decode_tpot(self, profile_id, gpu_percent, cpu_percent):
        """Return tokens per second. The HTTP bridge converts to ns/token."""
        if gpu_percent is None:
            return None
        try:
            gpu = _bucket(gpu_percent, self._width)
        except ValueError:
            return None
        if cpu_percent is not None:
            try:
                key = (profile_id, gpu, _bucket(cpu_percent, self._width))
            except ValueError:
                key = None
            if key is not None and key in self._decode_tps:
                return self._decode_tps[key]
        speed = self._interpolate(profile_id, "decode", gpu_percent, cpu_percent)
        if speed is not None:
            return speed
        return self._decode_by_load.get((profile_id, gpu))

    def lookup_prefill_rate(self, profile_id, gpu_percent, cpu_percent):
        if gpu_percent is not None and cpu_percent is not None:
            key = (profile_id, _bucket(gpu_percent, self._width), _bucket(cpu_percent, self._width))
            if key in self._rates:
                return self._rates[key]
        if gpu_percent is not None:
            speed = self._interpolate(profile_id, "prefill", gpu_percent, cpu_percent)
            if speed is not None:
                return speed
        if profile_id in self._baselines:
            rate = self._baselines[profile_id]
            logging.getLogger(__name__).warning("Using temporary baseline_0: profile=%s prefill_tps=%s", profile_id, rate)
            return rate
        if gpu_percent is None or cpu_percent is None:
            raise ValueError("load observation unavailable")
        raise RateUnavailable(profile_id, gpu_percent, cpu_percent)




class PrefillEstimator:
    def __init__(self, prefixes: PrefixLookup, rates: RateTable, *, disabled=(),
                 unsupported=()):
        self._prefixes = prefixes
        self._rates = rates
        self._disabled = frozenset(disabled)
        self._unsupported = frozenset(unsupported)
        self._records = {}
        self._lock = RLock()

    def estimate_with_decode(self, key: TaskKey, host_uuid: str,
                             instance_id: str, profile_id: str,
                             token_ids: Sequence[int], gpu_percent: int | None,
                             cpu_percent: int | None, *, store=True,
                             confirmed_only=False) -> tuple[float, float | None]:
        if not all((host_uuid, instance_id, profile_id)) or not token_ids:
            raise ValueError("instance, host, profile and final tokens are required")
        if instance_id in self._unsupported:
            raise NotImplementedError("instance does not support suffix-only costing")
        with self._lock:
            estimated = 0
            if instance_id not in self._disabled:
                hit = self._prefixes.lookup_prefix(instance_id, token_ids)
                estimated = hit.estimated_tokens
                if not 0 <= hit.confirmed_tokens <= estimated <= len(token_ids):
                    raise ValueError("invalid prefix observation")
                if confirmed_only:
                    estimated = hit.confirmed_tokens
            rate = self._rates.lookup_prefill_rate(profile_id, gpu_percent, cpu_percent)
            seconds = (len(token_ids) - estimated) / rate
            if store:
                self._records[key, host_uuid] = seconds
            return seconds, self._rates.lookup_decode_tpot(profile_id, gpu_percent, cpu_percent)

    def estimate_and_store_prefill(self, key: TaskKey, host_uuid: str,
                                   instance_id: str, profile_id: str,
                                   token_ids: Sequence[int], gpu_percent: int | None,
                                   cpu_percent: int | None, *, store=True) -> float:
        seconds, _ = self.estimate_with_decode(
            key, host_uuid, instance_id, profile_id, token_ids, gpu_percent, cpu_percent, store=store
        )
        return seconds

    def store_prefill(self, key: TaskKey, host_uuid: str, seconds: float):
        with self._lock:
            self._records[key, host_uuid] = seconds

    def lookup_prefill(self, key: TaskKey, host_uuid: str) -> float:
        with self._lock:
            try:
                return self._records[key, host_uuid]
            except KeyError as exc:
                raise PredictionMissing(key, host_uuid) from exc

    def discard(self, key: TaskKey, host_uuid: str):
        with self._lock:
            self._records.pop((key, host_uuid), None)
