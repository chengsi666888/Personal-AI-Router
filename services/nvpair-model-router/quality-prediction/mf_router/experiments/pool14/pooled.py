"""Train one quality router per pool on the training questions of all six
datasets together, and compare adjacent pools pairwise on the validation
questions: A (the 12 historical models) versus B (12 plus the 2 edge
models), and B versus C (the 14 of B plus Qwen3.8-Flash-Next).

Every router uses the historical MF settings (rank 64, linear encoder,
lr 1e-3, 200 epochs, seed 1234); nothing is tuned.  A validation
question counts only when every model of the larger pool has a grade for
it, so the two pools of a comparison are judged on the same questions.
"""

import json
from math import comb

import pandas as pd

from ...data import io
from .accept import MERGED_DIR
from .compare import (
    POOL_A,
    POOL_B,
    POOL_C,
    cost_latency,
    evaluate_pair,
    train_pair,
)
from .config import DATASETS, RESULTS_DIR, SPLIT

POOLED = "pooled"
QUERY_COLUMNS = ("sample_id", "dataset", "prompt", "model_input")
POOLED_DIR = RESULTS_DIR / "pooled"
POOLED_C_DIR = RESULTS_DIR / "pooled_c"


def build_pooled():
    """Write the six merged datasets as one dataset directory; returns the
    size of its splits."""
    queries, executions, parts = [], [], {"train": [], "val": []}
    for dataset in DATASETS:
        table, answers = io.load_dataset(MERGED_DIR, dataset)
        queries.append(table[list(QUERY_COLUMNS)])
        executions.append(answers)
        split = io.read_split(
            MERGED_DIR / dataset / "splits" / f"{SPLIT}.json"
        )
        for name, ids in parts.items():
            ids.extend(str(sample_id) for sample_id in split[name])
    io.save_dataset(
        MERGED_DIR,
        POOLED,
        pd.concat(queries, ignore_index=True),
        pd.concat(executions, ignore_index=True),
    )
    io.write_split(MERGED_DIR / POOLED / "splits" / f"{SPLIT}.json", parts)
    return {name: len(ids) for name, ids in parts.items()}


def _with_source(decisions):
    """The decisions indexed by question, with the dataset every question
    came from."""
    queries, _ = io.load_dataset(MERGED_DIR, POOLED, validate=False)
    source = queries.set_index("sample_id")["dataset"]
    return decisions.assign(
        source=decisions["sample_id"].map(source)
    ).set_index("sample_id")


def _per_dataset(frame):
    """Every source dataset's questions in turn, then all of them."""
    for dataset in (*DATASETS, POOLED):
        yield dataset, (
            frame if dataset == POOLED else frame[frame["source"] == dataset]
        )


def mcnemar_p(improved, regressed):
    """Two-sided exact binomial test of improved against regressed."""
    total = improved + regressed
    if total == 0:
        return 1.0
    lower = min(improved, regressed)
    tail = sum(comb(total, k) for k in range(lower + 1)) / 2**total
    return min(1.0, 2 * tail)


def by_dataset(frame, left="a", right="b"):
    """Per source dataset, and over all of them: the paired result of the
    two routers."""
    rows = []
    for dataset, mine in _per_dataset(frame):
        ca = mine[f"{left}_correct"].to_numpy()
        cb = mine[f"{right}_correct"].to_numpy()
        improved = int(((ca == 0) & (cb == 1)).sum())
        regressed = int(((ca == 1) & (cb == 0)).sum())
        rows.append(
            {
                "dataset": dataset,
                "n_paired": len(mine),
                f"accuracy_{left}": float(ca.mean()),
                f"accuracy_{right}": float(cb.mean()),
                "diff_pp": float((cb.mean() - ca.mean()) * 100),
                "improved": improved,
                "regressed": regressed,
                "p_value": mcnemar_p(improved, regressed),
            }
        )
    return pd.DataFrame(rows)


def _choice_columns(base, extended, left, right):
    return ((base, f"{left}_choice"), (extended, f"{right}_choice"))


def selection(frame, base, extended, left, right):
    """Per source dataset, and over all of them: how many questions each
    router gave to each model."""
    rows = []
    for dataset, mine in _per_dataset(frame):
        for pool, column in _choice_columns(base, extended, left, right):
            for model, count in mine[column].value_counts().items():
                rows.append(
                    {
                        "dataset": dataset,
                        "pool": pool,
                        "model": model,
                        "selected": int(count),
                    }
                )
    return pd.DataFrame(rows)


def cost_by_dataset(frame, base, extended, left, right):
    """Per source dataset, and over all of them: price, output length and
    elapsed time of the answers each router selected."""
    _, executions = io.load_dataset(MERGED_DIR, POOLED)
    rows = []
    for dataset, mine in _per_dataset(frame):
        mine = mine.reset_index()
        choices = {
            pool: mine[column]
            for pool, column in _choice_columns(base, extended, left, right)
        }
        rows.extend(cost_latency(dataset, mine, choices, executions))
    return pd.DataFrame(rows)


def run_pooled(base, extended, left, right, out_dir):
    """Train the two routers of ``base`` and ``extended`` on the pooled
    training questions and compare them; writes the tables into
    ``out_dir``."""
    sizes = build_pooled()
    for pool, weights in train_pair(POOLED, base, extended).items():
        print(f"{POOLED} {pool}: {weights}")
    result, decisions, utilization, _, missing = evaluate_pair(
        POOLED, base, extended, left, right
    )
    frame = _with_source(decisions)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("by_dataset", by_dataset(frame, left, right)),
        (
            "cost_latency",
            cost_by_dataset(frame, base, extended, left, right),
        ),
        ("decisions", decisions),
        ("selection", selection(frame, base, extended, left, right)),
        ("utilization", pd.DataFrame(utilization)),
    ):
        table.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps(
            {"splits": sizes, "result": result, "missing": missing}, indent=1
        ),
        encoding="utf-8",
    )
    print(by_dataset(frame, left, right).to_string(index=False))
    print(json.dumps(result, indent=1))
    return 0


def main_pooled():
    return run_pooled(POOL_A, POOL_B, "a", "b", POOLED_DIR)


def main_pooled_c():
    return run_pooled(POOL_B, POOL_C, "b", "c", POOLED_C_DIR)
