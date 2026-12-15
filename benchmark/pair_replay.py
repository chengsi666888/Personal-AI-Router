"""Unscored Async-RBench prompt replay through PAIR's automatic model route."""

import argparse
import json
import time
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "Async-RBench/data/async-rbench/cases"
FOLLOWUPS = (
    "Identify the main dependencies and provide a concise execution plan.",
    "Review your plan for failures caused by late results. Revise it.",
    "Give concrete acceptance checks for that revised plan.",
)


# Mirrors inventoryMaxAge in nvpair-model-router/estimator/service.go.
INVENTORY_TTL_S = 300


def check(session: requests.Session, proxy: str, estimator: str) -> None:
    status = session.get(estimator + "/status", timeout=5)
    status.raise_for_status()
    data = status.json()
    hosts = {
        h["host"]
        for h in data["hosts"]
        if h["host"]
        and h["advertisedModels"] > 0
        and 0 <= h["secondsSinceNodeSnapshot"] < INVENTORY_TTL_S
    }
    issues = []
    if len(hosts) < 2:
        ages = [h["secondsSinceNodeSnapshot"] for h in data["hosts"]]
        issues.append(f"{len(hosts)} eligible hosts, snapshot ages (s) {ages}")
    if not data["qualityReady"]:
        issues.append("quality service unavailable")
    if not data["decodeEnabled"]:
        issues.append("decode predictor disabled")
    try:
        models = session.get(proxy + "/v1/models", timeout=5)
        models.raise_for_status()
        if not models.json().get("data"):
            issues.append("empty Proxy model inventory")
    except requests.RequestException as exc:
        issues.append(f"Proxy inventory failed ({exc})")
    if issues:
        raise SystemExit("PAIR not ready. " + ". ".join(issues))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="data-recovery-service")
    parser.add_argument("--proxy-port", type=int, default=1234)
    parser.add_argument("--estimator-port", type=int, default=8261)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    proxy = f"http://127.0.0.1:{args.proxy_port}"
    estimator = f"http://127.0.0.1:{args.estimator_port}"
    if args.case not in {p.name for p in CASES.glob("*") if p.is_dir()}:
        parser.error("Unknown case or missing Async-RBench checkout")
    task = CASES / args.case / "task/task.yaml"
    instruction = yaml.safe_load(task.read_text(encoding="utf-8"))["instruction"]
    with requests.Session() as session:
        session.trust_env = False
        session.max_redirects = 0
        check(session, proxy, estimator)
        if args.check_only:
            print("PAIR preflight passed")
            return
        runs = ROOT / "runs"
        runs.mkdir(exist_ok=True)
        output = runs / f"{args.case}-{time.time_ns()}.jsonl"
        print(output)
        messages = [{"role": "system", "content": "Plan only. No tools are available."}]
        for turn, question in enumerate(FOLLOWUPS, 1):
            prompt = instruction + "\n\n" + question if turn == 1 else question
            messages.append({"role": "user", "content": prompt})
            started = time.time()
            before = time.monotonic()
            response = session.post(
                proxy + "/v1/chat/completions",
                json={
                    "messages": messages,
                    "max_tokens": 256,
                    "stream": False,
                },
                timeout=(5, 300),
            )
            elapsed = time.monotonic() - before
            response.raise_for_status()
            body = response.json()
            choice = body["choices"][0]
            reply = choice["message"]["content"]
            if not reply or not reply.strip():
                raise SystemExit(f"Empty answer at turn {turn}")
            messages.append({"role": "assistant", "content": reply})
            row = {
                "case": args.case,
                "turn": turn,
                "start_unix": started,
                "elapsed_s": elapsed,
                "model": body.get("model"),
                "response_id": body.get("id"),
                "usage": body.get("usage"),
                "finish_reason": choice.get("finish_reason"),
            }
            with output.open("a", encoding="utf-8") as log:
                print(json.dumps(row), file=log)
            print(row)


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as error:
        raise SystemExit(str(error)) from error
