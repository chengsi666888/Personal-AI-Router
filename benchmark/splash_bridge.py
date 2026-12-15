"""Loopback Splash observations for a PAIR benchmark with one slot per node."""

import argparse
import json
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import requests
from prefill_server import handler, load_rates
from vllm_apc import CacheDirectory, PrefixLookup

PROFILE = "m4pro-64gb_splash_qwen3.8-27b-ud-q4_k_m_dflash2-bf16_c1"
MODEL = "qwen3.8-27b"
DATA = (
    Path(__file__).resolve().parents[1]
    / "services/nvpair-model-router/latency-prediction/prefill/data"
)


def observe(port, path, body=None):
    with requests.Session() as s:
        s.trust_env = False
        s.max_redirects = 0
        response = s.request(
            "GET" if body is None else "POST",
            f"http://127.0.0.1:{port}/{path}",
            json=body,
            timeout=1,
        )
        response.raise_for_status()
        return response.text if body is None else response.json()


def idle_snapshot(host, engine, text):
    counters = {}
    for line in text.splitlines():
        if line.startswith("splash_") and "{" not in line:
            name, value, *_ = line.split()
            counters[name] = float(value)
    if counters["splash_ready"] != 1 or any(
        counters["splash_" + name] != 0
        for name in (
            "scheduler_queued",
            "scheduler_prefilling",
            "scheduler_decoding",
            "frontend_active",
            "transport_pending",
        )
    ):
        raise ValueError("No verifiable idle snapshot")
    return dict(
        HostUUID=host,
        Engine=engine,
        K=1,
        Running=[],
        Queued=[],
        Predictions=[],
    )


class Adapter:
    disabled = ()
    unsupported = ()

    def __init__(self, nodes, origin):
        self.nodes = nodes
        self.originated_from = origin
        self.prefixes = PrefixLookup(
            {host: CacheDirectory(MODEL, 64) for host in nodes}
        )

    def prepare(self, host, engine, model, request):
        if engine != "lmstudio" or model != MODEL:
            raise ValueError("Unknown deployment")
        port = self.nodes[host]
        prompt = observe(port, "apply-template", request)["prompt"]
        tokens = observe(
            port,
            "tokenize",
            {"content": prompt, "add_special": False, "parse_special": True},
        )["tokens"]
        print(
            json.dumps(
                dict(
                    time=time.time(),
                    host=host,
                    tokens=len(tokens),
                    estimated_prefix=self.prefixes.lookup_prefix(
                        host, tokens
                    ).estimated_tokens,
                )
            ),
            flush=True,
        )
        return dict(
            instance_id=host,
            profile_id=PROFILE,
            token_ids=tokens,
            gpu_percent=None,
            cpu_percent=None,
        )


def bridge(adapter):
    rates = load_rates(DATA / "splash_qwen38_27b_20261203_pending_telemetry.csv")

    class Bridge(handler(adapter, rates)):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path != "/waiting":
                self.send_error(404)
                return
            try:
                query = parse_qs(url.query)
                host = query["hostUUID"][0]
                engine = query["engine"][0]
                if engine != "lmstudio":
                    raise ValueError("Unexpected engine")
                snapshot = idle_snapshot(
                    host, engine, observe(adapter.nodes[host], "metrics")
                )
            except (KeyError, ValueError, OSError) as exc:
                print("Queue unavailable", type(exc).__name__, flush=True)
                self.send_error(503)
                return
            data = json.dumps(snapshot).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Bridge


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--node", action="append", required=True, help="hostUUID=loopback_port"
    )
    parser.add_argument("--origin", required=True)
    parser.add_argument("--port", type=int, default=18202)
    args = parser.parse_args()
    nodes = {host: int(port) for host, port in (item.split("=") for item in args.node)}
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port), bridge(Adapter(nodes, args.origin))
    )
    server.serve_forever()
