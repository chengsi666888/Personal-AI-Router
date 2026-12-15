"""Step 三 of the plan: train the quality router of the 12-model pool (A)
and of the 14-model pool (B) on the same training questions and compare
them pairwise on the historical validation questions.

Both routers use the historical MF settings (rank 64, linear encoder, lr
1e-3, 200 epochs, seed 1234); nothing is tuned.  A validation question
counts when every one of the 14 models has a grade for it, so A and B are
always compared on the same questions.
"""

import json

import numpy as np
import pandas as pd

from ... import api
from ...config import PACKAGE_ROOT, ScoreConfig, TrainConfig
from ...core import scoring
from ...data import io
from ...registry import ModelRegistry
from ...train import train
from .accept import CACHE_PATH, MERGED_DIR
from .config import (
    HISTORICAL_REGISTRY,
    JOINT_REGISTRY,
    JOINT_REGISTRY_C,
    RESULTS_DIR,
    SPLIT,
)

WEIGHTS_DIR = RESULTS_DIR / "weights"
POOL_A, POOL_B, POOL_C = "pool12", "pool14", "pool15"
POOLS = {
    POOL_A: HISTORICAL_REGISTRY,
    POOL_B: JOINT_REGISTRY,
    POOL_C: JOINT_REGISTRY_C,
}


def train_config(name, dataset, registry):
    """Historical training settings; only the model pool differs."""
    return TrainConfig(
        name=name,
        dataset=dataset,
        split=SPLIT,
        registry=str(registry),
        datasets_dir=str(MERGED_DIR),
        weights_dir=str(WEIGHTS_DIR),
        cache_path=str(CACHE_PATH),
        score=ScoreConfig(policy=scoring.QUALITY),
    )


def train_pool(pool, dataset):
    return train(train_config(f"{dataset}_{pool}", dataset, POOLS[pool]))


def train_pair(dataset, base=POOL_A, extended=POOL_B):
    return {pool: train_pool(pool, dataset) for pool in (base, extended)}


def train_both(dataset):
    return train_pair(dataset)


def _answered(executions, new_models):
    """Rows holding an answer.  The historical collectors stored a failed
    request as 0 without a response, so an empty historical row is not an
    answer.  The pool-14 collector records a failed request with an error;
    its answers that spent the whole output budget on reasoning have no
    text but a valid grade and do count."""
    text = executions["response"].astype(str).str.strip()
    error = executions["error"].astype(str).str.strip()
    collected = executions["model_name"].isin(new_models)
    return error.eq("") & (text.ne("") | collected)


def _matrix(rows, executions, models, values):
    table = executions.assign(value=values).pivot(
        index="sample_id", columns="model_name", values="value"
    )
    return table.reindex(index=rows["sample_id"], columns=models).to_numpy(
        dtype=float
    )


def _chosen(performance, models, choices):
    columns = [models.index(model) for model in choices]
    return performance[np.arange(len(choices)), columns]


def reference_loss(dataset):
    """Final loss of the stored historical training, when there is one."""
    path = PACKAGE_ROOT / "weights" / f"{dataset}_r64" / "meta.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["final_loss"]


def evaluate_pair(dataset, base=POOL_A, extended=POOL_B, left="a", right="b"):
    """Paired comparison of ``base`` against ``extended`` on the validation
    questions of ``dataset``; returns ``(summary row, decision table,
    utilization rows, cost and latency rows, missing report)``.

    The summary keys and decision columns are prefixed with ``left`` and
    ``right``, so the historical A-versus-B comparison uses ``a_*``/``b_*``
    and the C group (B-versus-C) uses ``b_*``/``c_*``.
    """
    queries, executions = io.load_dataset(MERGED_DIR, dataset)
    parts = io.read_split(MERGED_DIR / dataset / "splits" / f"{SPLIT}.json")
    ids = [str(sample_id) for sample_id in parts["val"]]
    rows = io.select_rows(queries, ids)
    predictors = {
        pool: api.load(
            WEIGHTS_DIR / f"{dataset}_{pool}", cache_path=CACHE_PATH
        )
        for pool in (base, extended)
    }
    a, b = predictors[base], predictors[extended]
    prompts = rows["prompt"].tolist()
    quality = {
        pool: predictor.predict_quality(prompts)
        for pool, predictor in predictors.items()
    }
    performance = io.performance_matrix(rows, executions, b.models)
    new_models = [model for model in b.models if model not in a.models]
    answered = (
        _matrix(rows, executions, b.models, _answered(executions, new_models))
        > 0.5
    )
    complete = ~np.isnan(performance).any(axis=1) & answered.all(axis=1)
    missing = {
        model: int((~answered[:, j] | np.isnan(performance[:, j])).sum())
        for j, model in enumerate(b.models)
    }

    paired = rows[complete].reset_index(drop=True)
    perf = performance[complete]
    choices = {
        pool: scoring.route(
            scoring.QUALITY,
            quality[pool].matrix[complete],
            predictors[pool].models,
        )
        for pool in (base, extended)
    }
    correct = {
        pool: _chosen(perf, b.models, choices[pool])
        for pool in (base, extended)
    }
    ca, cb = correct[base], correct[extended]
    historical = [b.models.index(model) for model in a.models]
    new = [j for j in range(len(b.models)) if j not in historical]
    all_history_wrong = perf[:, historical].max(axis=1) == 0
    new_model_right = perf[:, new].max(axis=1) == 1
    complementary = all_history_wrong & new_model_right

    result = {
        "dataset": dataset,
        "n_val": len(ids),
        "n_paired": int(complete.sum()),
        "n_excluded": int((~complete).sum()),
        f"correct_{left}": int(ca.sum()),
        f"correct_{right}": int(cb.sum()),
        f"accuracy_{left}": float(ca.mean()) if len(ca) else float("nan"),
        f"accuracy_{right}": float(cb.mean()) if len(cb) else float("nan"),
        "diff_pp": float((cb.mean() - ca.mean()) * 100) if len(ca) else 0.0,
        "improved": int(((ca == 0) & (cb == 1)).sum()),
        "regressed": int(((ca == 1) & (cb == 0)).sum()),
        "changed_choices": int(
            (np.array(choices[base]) != np.array(choices[extended])).sum()
        ),
        f"best_single_{left}": float(perf[:, historical].mean(axis=0).max()),
        f"best_single_{right}": float(perf.mean(axis=0).max()),
        f"oracle_{left}": float(perf[:, historical].max(axis=1).mean()),
        f"oracle_{right}": float(perf.max(axis=1).mean()),
        "complementary_questions": int(complementary.sum()),
        "complementary_routed_right": int(cb[complementary].sum()),
        f"loss_{left}": a.meta["final_loss"],
        f"loss_{right}": b.meta["final_loss"],
    }
    stored = reference_loss(dataset)
    if stored is not None:
        result["historical_loss"] = stored

    decisions = pd.DataFrame(
        {
            "dataset": dataset,
            "sample_id": paired["sample_id"],
            f"{left}_choice": choices[base],
            f"{left}_correct": ca,
            f"{right}_choice": choices[extended],
            f"{right}_correct": cb,
        }
    )
    decisions["improved"] = (decisions[f"{left}_correct"] == 0) & (
        decisions[f"{right}_correct"] == 1
    )
    decisions["regressed"] = (decisions[f"{left}_correct"] == 1) & (
        decisions[f"{right}_correct"] == 0
    )

    utilization = []
    for j in new:
        selected = np.array(choices[extended]) == b.models[j]
        utilization.append(
            {
                "dataset": dataset,
                "model": b.models[j],
                "single_accuracy": float(perf[:, j].mean()),
                "selected": int(selected.sum()),
                "correct_when_selected": int(cb[selected].sum()),
                "selected_share": float(selected.mean()),
            }
        )
    return (
        result,
        decisions,
        utilization,
        cost_latency(dataset, paired, choices, executions),
        {
            "excluded_ids": rows.loc[~complete, "sample_id"].tolist(),
            "per_model": missing,
        },
    )


def evaluate_dataset(dataset):
    """Paired A-versus-B comparison on the validation questions of
    ``dataset``."""
    return evaluate_pair(dataset)


def cost_latency(dataset, paired, choices, executions):
    """Price and elapsed time of the answers each router selected."""
    table = executions.set_index(["sample_id", "model_name"])
    rows = []
    for pool, models in choices.items():
        registry = ModelRegistry.load(POOLS[pool])
        index = pd.MultiIndex.from_arrays(
            [paired["sample_id"].tolist(), models]
        )
        elapsed = table["e2e_s"].reindex(index).to_numpy(dtype=float)
        tokens = (
            table["completion_tokens"].reindex(index).to_numpy(dtype=float)
        )
        cost = table["cost_usd"].reindex(index).to_numpy(dtype=float)
        unpriced = [
            registry.get(model).price_prompt == 0.0
            and registry.get(model).price_completion == 0.0
            and registry.get(model).price_request == 0.0
            for model in models
        ]
        priced = np.array([not unpriced for unpriced in unpriced])
        known = priced & np.isfinite(cost)
        rows.append(
            {
                "dataset": dataset,
                "pool": pool,
                "mean_e2e_s": (
                    float(np.nanmean(elapsed))
                    if np.isfinite(elapsed).any()
                    else float("nan")
                ),
                "answers_without_time": int(np.isnan(elapsed).sum()),
                "mean_completion_tokens": (
                    float(np.nanmean(tokens))
                    if np.isfinite(tokens).any()
                    else float("nan")
                ),
                "answers": int(len(cost)),
                "priced_answers": int(known.sum()),
                "mean_cost_priced_usd": (
                    float(cost[known].mean()) if known.any() else float("nan")
                ),
                "unpriced_share": float((~priced).mean()),
            }
        )
    return rows
