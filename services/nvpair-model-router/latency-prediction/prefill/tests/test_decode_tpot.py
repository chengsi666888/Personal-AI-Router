# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The decode half of the rate table: same bins as prefill, no baseline fallback."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prefill_estimator import RateSample, RateTable  # noqa: E402
from prefill_server import _decode_tps, load_rates  # noqa: E402


def sample(gpu, cpu, prefill_tps, decode_tps=None, profile="p", group=""):
    return RateSample(profile, gpu, cpu, None, prefill_tps, group, decode_tps)


def test_decode_rate_is_averaged_inside_one_bin():
    table = RateTable([
        sample(10, 20, 1000.0, 40.0),
        sample(12, 22, 1200.0, 60.0),
    ])

    # 40 and 60 tokens/s in the same (10% wide) bin average to 50 -> 20 ms/token.
    assert table.lookup_decode_tpot("p", 11, 21) == 50.0


def test_decode_rate_is_none_when_the_bin_has_no_measurement():
    table = RateTable([sample(10, 20, 1000.0, 40.0)])

    assert table.lookup_decode_tpot("p", 80, 80) is None
    assert table.lookup_decode_tpot("p", None, 20) is None


def test_decode_rate_ignores_baseline_fallback():
    """A baseline_0 row is a prefill fallback; borrowing it for decode would
    silently change every score, so decode stays unmeasured instead.

    The baseline row sits in a different 10% bin than the query, which is exactly
    the case where prefill falls back and decode must not.
    """
    table = RateTable([sample(10, 10, 1000.0, 25.0, group="baseline_0")], baseline_fallback=True)

    assert table.lookup_prefill_rate("p", 95, 95) == 1000.0
    assert table.lookup_decode_tpot("p", 95, 95) is None


def test_decode_rate_uses_a_gpu_only_sample():
    """The one-factor campaigns record only the load they induced. That row must
    still answer a lookup, or the whole table would be unusable."""
    table = RateTable([sample(20, None, 1000.0, 39.08)])

    assert table.lookup_decode_tpot("p", 20, None) == 39.08
    assert table.lookup_decode_tpot("p", 22, None) == 39.08


def test_decode_rate_prefers_the_two_key_bin():
    table = RateTable([
        sample(20, None, 1000.0, 40.0),
        sample(20, 30, 1000.0, 25.0),
    ])

    assert table.lookup_decode_tpot("p", 20, 30) == 25.0, "an exact (gpu, cpu) bin wins"
    # Without an exact bin the fallback is the marginal over that GPU load, which
    # includes the row that also recorded a CPU percentage.
    assert table.lookup_decode_tpot("p", 20, 90) == (40.0 + 25.0) / 2


def test_decode_rate_files_a_baseline_sample_as_idle():
    idle = RateTable([sample(None, None, 1000.0, 47.88, group="baseline_0")])

    assert idle.lookup_decode_tpot("p", 0, None) == 47.88
    assert idle.lookup_decode_tpot("p", 80, None) is None, "an idle rate must not answer a loaded bin"


def test_decode_rate_skips_non_positive_samples():
    table = RateTable([
        sample(10, 20, 1000.0, 0.0),
        sample(10, 20, 1000.0, -5.0),
    ])

    assert table.lookup_decode_tpot("p", 10, 20) is None


def test_load_rates_reads_the_optional_column(tmp_path):
    path = tmp_path / "samples.csv"
    path.write_text(
        "profile_id,gpu_percent,cpu_percent,bandwidth_gbps,prefill_tps,decode_tps\n"
        "p,10,20,,1000,50\n"
        "p,10,20,,1000,\n",
        encoding="utf-8",
    )

    table = load_rates(path)

    assert table.lookup_decode_tpot("p", 10, 20) == 50.0


def test_load_rates_without_the_column_still_works(tmp_path):
    path = tmp_path / "samples.csv"
    path.write_text(
        "profile_id,gpu_percent,cpu_percent,bandwidth_gbps,prefill_tps\n"
        "p,10,20,,1000\n",
        encoding="utf-8",
    )

    table = load_rates(path)

    assert table.lookup_decode_tpot("p", 10, 20) is None


def test_decode_column_parser_tolerates_blanks_and_junk():
    assert _decode_tps({"decode_tps": ""}) is None
    assert _decode_tps({}) is None
    assert _decode_tps({"decode_tps": "n/a"}) is None
    assert _decode_tps({"decode_tps": "42.5"}) == 42.5


def test_single_factor_curves_ignore_bandwidth_and_clamp_above_max():
    table = RateTable([
        sample(None, None, 100, 50, group="baseline_0"),
        sample(None, None, 20, 10, group="bandwidth_80"),
        sample(20, None, 80, 40),
        sample(80, None, 50, 25),
        sample(None, 40, 60, 30),
    ])
    assert table.lookup_decode_tpot("p", 0, 0) == 50
    assert table.lookup_decode_tpot("p", 10, 0) == 45
    assert table.lookup_decode_tpot("p", 50, 0) == 32.5
    assert table.lookup_decode_tpot("p", 99, 0) == 25
    assert table.lookup_decode_tpot("p", 10, 30) == 35
    assert table.lookup_prefill_rate("p", 10, 30) == 70
    assert table.lookup_prefill_rate("p", 50, 0) == 65
