"""Run unscored Async-RBench agents against the local PAIR Proxy."""

import argparse
import asyncio
import json
import math
import statistics
import threading
import time
from pathlib import Path
from typing import Any

import requests
from async_rbench.evaluation.model_backend import (
    ModelTurn,
    OpenAICompatibleBackend,
    ToolCall,
)
from async_rbench.evaluation.protocol import canonical_digest
from async_rbench.evaluation.runner import EpisodeConfig, _make_start
from async_rbench.evaluation.workspace_runtime import (
    CommandResult,
    DisabledWorkspaceRuntime,
)
from async_rbench.profiles.reference_scaffold_api.config import ScaffoldConfig
from async_rbench.profiles.reference_scaffold_api.runtime import (
    ReferenceScaffold,
)
from async_rbench.public_spec import load_public_case
from pair_replay import CASES, ROOT, check


def episode(case: str, mode: str, output: Path) -> dict:
    if case not in {p.name for p in CASES.iterdir() if p.is_dir()}:
        raise ValueError(f"Unknown case: {case}")
    public = load_public_case(CASES / case / "public/case.yaml").raw
    config = EpisodeConfig(
        episode_id=output.name,
        case_id=case,
        execution_mode=mode,
        guidance="none",
        agent_seed=1,
        adapter_command=[],
        output_dir=output,
        use_container=False,
    )
    return _make_start(config, public, public, None, output.name)


class RoutingWorkspace(DisabledWorkspaceRuntime):
    """Report missing tools. Never run model commands on the host."""

    async def main_terminal(self, command, timeout):
        return CommandResult(126, "No terminal in this routing benchmark.")

    async def child_terminal(self, child_id, command, timeout):
        return await self.main_terminal(command, timeout)

    async def promote(self, child_id, source_path, destination_path):
        return CommandResult(126, "No file workspace.")

    async def observe_artifact(self, artifact_id):
        return {"error": "No file workspace."}

    async def verify_current_state(self, artifact_ids, lineage):
        return {"passed": False, "error": "No verifier."}

    async def observe_main_state(self, **kwargs):
        return None

    async def prepare_result_presentation(self, occurrence_id, **kwargs):
        return {"prepared": True}


class Gateway:
    """Deliver public child outputs immediately, without a private verifier."""

    def __init__(self, path: Path):
        self.queue = asyncio.Queue()
        self.path = path
        self.lock = threading.Lock()
        self.failed = False

    def start(self):
        pass

    def record(self, **row):
        with self.lock, self.path.open("a", encoding="utf-8") as file:
            print(json.dumps({"time": time.time(), **row}), file=file)

    def emit(self, event_type, **fields):
        self.record(
            event=event_type,
            child=fields.get("child_id"),
            completion=fields.get("completion_id"),
        )
        if event_type == "infrastructure_failure":
            self.failed = True
        if event_type == "child_completed":
            self.queue.put_nowait(
                {
                    "type": "result_delivered",
                    "child_id": fields["child_id"],
                    "completion_id": fields["completion_id"],
                    "payload": fields["payload"],
                    "payload_sha256": canonical_digest(fields["payload"]),
                }
            )


def parse_turn(body: dict) -> ModelTurn:
    message = body["choices"][0]["message"]
    calls = []
    for index, item in enumerate(message.get("tool_calls") or []):
        function = item["function"]
        item["id"] = item.get("id") or f"call-{index}"
        raw = function.get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            args = {"_malformed_arguments": raw}
        calls.append(
            ToolCall(
                item["id"],
                function["name"],
                args if isinstance(args, dict) else {"value": args},
            )
        )
    if not calls and not (message.get("content") or "").strip():
        raise ValueError("Empty model response")
    return ModelTurn(
        message,
        calls,
        (body.get("usage") or {}).get("total_tokens", 0),
        body.get("model", ""),
    )


class PairBackend(OpenAICompatibleBackend):
    def __init__(self, config, gateway):
        super().__init__(config)
        self.gateway = gateway

    def _request(self, payload: dict, role: str) -> ModelTurn:
        payload.pop("model", None)
        start = time.monotonic()
        row: dict[str, Any] = dict(
            event="request",
            role=role,
            messages=len(payload["messages"]),
            started=time.time(),
            ok=False,
        )
        try:
            with requests.Session() as session:
                session.trust_env = False
                session.max_redirects = 0
                response = session.post(
                    self.config.api_url,
                    json=payload,
                    timeout=(5, self.config.request_timeout_sec),
                )
            row["http"] = response.status_code
            response.raise_for_status()
            body = response.json()
            row.update(
                finish_reason=body["choices"][0].get("finish_reason"),
                usage=body.get("usage"),
                response_id=body.get("id"),
                model=body.get("model"),
            )
            turn = parse_turn(body)
            row.update(ok=True, tools=len(turn.tool_calls))
            return turn
        except Exception as exc:
            self.gateway.failed = True
            row["error"] = type(exc).__name__
            raise
        finally:
            self.gateway.record(**row, elapsed_s=time.monotonic() - start)


def summarize(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    calls = [r for r in rows if r["event"] == "request"]
    elapsed = sorted(r["elapsed_s"] for r in calls if r["ok"])
    usage = [r["usage"] for r in calls if r.get("usage")]
    cached = [
        details["cached_tokens"]
        for item in usage
        if (details := item.get("prompt_tokens_details")) and "cached_tokens" in details
    ]
    return {
        "requests": len(calls),
        "failed_requests": len(calls) - len(elapsed),
        "http_200": sum(r.get("http") == 200 for r in calls),
        "length_stops": sum(r.get("finish_reason") == "length" for r in calls),
        "reported_usage_count": len(usage),
        "prompt_tokens": sum(item.get("prompt_tokens", 0) for item in usage),
        "completion_tokens": sum(item.get("completion_tokens", 0) for item in usage),
        "reported_cache_count": len(cached),
        "cached_tokens": sum(cached) if cached else None,
        "main_requests": sum(r["role"] == "main" for r in calls),
        "child_requests": sum(r["role"].startswith("child") for r in calls),
        "p50_s": statistics.median(elapsed) if elapsed else None,
        "p95_s": (elapsed[math.ceil(0.95 * len(elapsed)) - 1] if elapsed else None),
        "episode_s": rows[-1]["time"] - rows[0]["time"],
    }


async def run(
    start: dict,
    output: Path,
    url: str,
    steps: int,
    concurrency: int = 4,
    max_tokens: int = 1024,
) -> None:
    config = ScaffoldConfig(
        api_url=url + "/v1/chat/completions",
        api_key_env="",
        api_key_required=False,
        main_model="auto",
        child_model="auto",
        workspace_mode="disabled",
        max_main_steps=steps,
        max_child_steps=steps,
        max_output_tokens=max_tokens,
        max_tokens_parameter="max_tokens",
        max_api_concurrency=concurrency,
        request_body_extra={"reasoning_effort": "low"},
        send_seed=False,
        max_concurrent_children=len(start["initial_wave"]),
    )
    output.mkdir(parents=True)
    gateway = Gateway(output / "trace.jsonl")
    gateway.record(
        event="start",
        case=start["case_id"],
        mode=start["execution_mode"],
        steps=steps,
        concurrency=concurrency,
        max_tokens=max_tokens,
        scored=False,
        workspace="disabled",
    )
    scaffold = ReferenceScaffold(
        start=start,
        config=config,
        backend=PairBackend(config, gateway),
        workspace=RoutingWorkspace(),
        emitter=gateway,
        delivery_reader=gateway,
    )
    try:
        await scaffold.run()
    except BaseException:
        gateway.failed = True
        raise
    finally:
        await scaffold.shutdown()
        gateway.record(
            event="end", status=scaffold.finish_status, failed=gateway.failed
        )
        summary = summarize(gateway.path)
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(summary)
    if gateway.failed or not summary["requests"]:
        raise RuntimeError(f"Agent or PAIR request failed. See {gateway.path}")
    print(scaffold.finish_status, gateway.path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="data-recovery-service")
    parser.add_argument("--mode", choices=["async", "linear"], default="async")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--proxy-port", type=int, default=1234)
    parser.add_argument("--estimator-port", type=int, default=8261)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.concurrency, args.max_tokens) < 1:
        parser.error("Step, concurrency and token limits must be positive")
    output = ROOT / "runs" / str(time.time_ns())
    start = episode(args.case, args.mode, output)
    print(args.case, args.mode, len(start["initial_wave"]), "initial children")
    if args.validate_only:
        return
    proxy = f"http://127.0.0.1:{args.proxy_port}"
    with requests.Session() as session:
        session.trust_env = False
        session.max_redirects = 0
        check(session, proxy, f"http://127.0.0.1:{args.estimator_port}")
    asyncio.run(
        run(start, output, proxy, args.steps, args.concurrency, args.max_tokens)
    )


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as error:
        raise SystemExit(str(error)) from error
