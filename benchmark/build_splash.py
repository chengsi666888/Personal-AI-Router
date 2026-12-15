"""Build the two-node Splash test deployment with a Go overlay on macOS."""

import json
import subprocess
from pathlib import Path


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Unexpected PAIR source at {old!r}")
    return text.replace(old, new)


def scanner_overlay(text: str) -> str:
    # Under peerMu, refresh the unchanged snapshot only after successful
    # inventory reads from both benchmark nodes within the same 15s sweep.
    text = replace_once(
        text,
        "type daemon struct {",
        """type daemon struct {
    benchReads map[string]time.Time
    benchPublished time.Time""",
    )
    return replace_once(
        text,
        """if changed {
\t\td.emit(noderec.NotifyNodeUpdated, node)
\t}
\treturn changed""",
        """if d.benchReads == nil {
        d.benchReads = make(map[string]time.Time)
    }
    now := time.Now()
    d.benchReads[node.HostUUID] = now
    targets := d.dir.snapshot(noderec.ServiceEngineManager)
    fresh := len(targets) == 2 && now.Sub(d.benchPublished) >= time.Minute
    for _, peer := range targets {
        if now.Sub(d.benchReads[peer.HostUUID]) > peerRefreshInterval {
            fresh = false
        }
    }
    if changed || fresh {
        d.emit(noderec.NotifyNodeUpdated, node)
        d.benchPublished = now
    }
    return changed""",
    )


def main():
    root = Path.cwd()
    manager = root / "services/nvpair-engine-manager"
    scanner = root / "services/nvpair-node-scanner"
    manifest = manager / "manifests/lmstudio.json"
    daemon = scanner / "daemon.go"
    profile = json.loads(manifest.read_text())
    profile["detect"] = ["/opt/homebrew/bin/splash"]
    profile["runtime"]["port"] = 18081
    profile["display_name"] = "Splash (OpenAI compatible)"
    for action in ("list_models", "loaded_models"):
        profile["actions"][action] = {
            "description": "List resident Splash model aliases",
            "http": {"method": "GET", "path": "/v1/models"},
            "result": {"array": "data", "field": "id"},
        }
    deployed = root / "splash-manifest.json"
    deployed.write_text(json.dumps(profile))
    refresh = root / "scanner-bench.go"
    refresh.write_text(scanner_overlay(daemon.read_text()))
    overlay = root / "bench-overlay.json"
    overlay.write_text(
        json.dumps(
            {
                "Replace": {
                    str(manifest): str(deployed),
                    str(daemon): str(refresh),
                }
            }
        )
    )
    for module in (scanner, manager):
        subprocess.run(
            [
                "go",
                "build",
                "-overlay",
                str(overlay),
                "-o",
                str(root / "bin" / module.name),
                ".",
            ],
            cwd=module,
            check=True,
        )


if __name__ == "__main__":
    main()
