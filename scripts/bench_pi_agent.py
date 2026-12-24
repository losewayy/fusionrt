"""Run a fixed end-to-end editing task through a real Pi CLI and a dedicated local server."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


def fixture(rows):
    """The prompt carries history; the agent must discover the active release in the workspace."""
    if rows < 6:
        raise ValueError("Need at least six log rows")
    before = {"auth": "v2", "search": "v5", "export": "v1", "billing": "v9", "retry": 3}
    after = dict(before, auth="v8", search="v7", export="v4")
    lines = [f"job {i}: build rc-{i + 60} service {('auth','search','export')[i % 3]} "
             f"passed smoke v{i % 11 + 1}; no rollout." for i in range(rows)]
    for position, service in zip((1, rows // 2, rows - 2), ("auth", "search", "export")):
        lines[position] = f"job {position}: APPROVED rc-42 {service} -> {after[service]}"
    lines[0] = "job 0: APPROVED rc-41 auth -> v1"
    lines[-1] = "job end: REJECTED rc-42 search -> v6"
    prompt = ("Update routes.json for the release named in release.txt. Read both files. "
              "Use only APPROVED entries for that release from the attached build history. "
              "Leave all other values intact. Edit routes.json, then read it back to verify. "
              "Reply with one sentence naming the changed services.\n\nBuild history:\n" + "\n".join(lines))
    return prompt, {"release.txt": "rc-42\n", "routes.json": json.dumps(before, indent=2) + "\n"}, after


# Pi's regular tools run in a disposable directory. Limit access to the two fixture paths.
GUARD = """
import path from "node:path";
export default function(pi) {
    pi.on("tool_call", (e, ctx) => {
        const file = e.input.path;
        const allowed = e.toolName === "read" ? ["release.txt", "routes.json"] :
                        e.toolName === "edit" ? ["routes.json"] : [];
        if (typeof file !== "string" || !allowed.some(f => path.resolve(ctx.cwd, file) === path.resolve(ctx.cwd, f)))
            return { block: true, reason: "Fixture files only", terminate: true };
    });
}
"""


def cli():
    # Call Node directly for npm installations on Windows, avoiding the .cmd shell wrapper.
    exe = shutil.which("pi")
    if not exe:
        raise RuntimeError("Pi not found on PATH")
    if os.name != "nt" or exe.lower().endswith(".exe"):
        return [exe]
    pkg = Path(exe).parent / "node_modules/@earendil-works/pi-coding-agent"
    entry = json.loads((pkg / "package.json").read_bytes())["bin"]["pi"]
    return [shutil.which("node") or "node", str(pkg / entry)]


def get(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", path)
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(f"{path}: HTTP {r.status}")
        return json.load(r)
    finally:
        conn.close()


def judge(events, work, expected):
    steps = []
    paths = {}
    answer = ""
    for e in events:
        if e.get("type") == "tool_execution_start":
            paths[e["toolCallId"]] = Path(e["args"].get("path", "")).name
        if e.get("type") == "tool_execution_end":
            steps.append([e["toolName"], paths.pop(e["toolCallId"], ""), e.get("isError") is False])
        if e.get("type") == "message_end" and e["message"]["role"] == "assistant":
            m = e["message"]
            answer = " ".join(c["text"] for c in m["content"] if c["type"] == "text") if m.get("stopReason") == "stop" else ""
    last_edit = max((i for i, step in enumerate(steps) if step == ["edit", "routes.json", True]), default=-1)
    path_ok = (last_edit >= 0 and ["read", "routes.json", True] in steps[last_edit + 1:] and
               all(["read", name, True] in steps[:last_edit] for name in ("release.txt", "routes.json")))
    try:
        pairs = json.loads((work / "routes.json").read_bytes(), object_pairs_hook=list)
        correct = len(pairs) == len(expected) and dict(pairs) == expected
    except (TypeError, ValueError, OSError):
        correct = False
    return {"steps": steps, "workflow_ok": path_ok, "file_ok": correct,
            "answer_ok": all(s in answer.lower() for s in ("auth", "search", "export"))}


def throughput(requests):
    """Weight by actual work; don't average per-request speeds or count cache hits."""
    def rate(rows, tokens, ms, first=0):
        if any(r.get(tokens) is None or r.get(ms) is None for r in rows):
            return None
        count = sum(max(0, r[tokens] - first) for r in rows)
        duration = sum(r[ms] for r in rows)
        return round(1000 * count / duration, 2) if count and duration > 0 else None

    return {
        "initial_prefill_tok_s": rate(requests[:1], "prefilled_tokens", "prefill_ms"),
        "incremental_prefill_tok_s": rate(requests[1:], "prefilled_tokens", "prefill_ms"),
        # As in cuda_serve, the first token of each request belongs to prefill.
        "decode_tok_s": rate(requests, "generated_tokens", "decode_ms", first=1),
    }


def run(port, rows, timeout):
    health = get(port, "/health")
    feed = get(port, "/v1/telemetry")
    if not health.get("loaded") or feed.get("active") or feed["recent"]:
        raise RuntimeError("Start a fresh, dedicated local server first")
    prompt, files, expected = fixture(rows)
    model = {"id": health["model"], "reasoning": True, "contextWindow": health["max_seq"],
             "input": ["text"], "maxTokens": min(16384, health["max_seq"])}
    provider = {"api": "openai-responses", "baseUrl": f"http://127.0.0.1:{port}/v1",
                "apiKey": "local", "models": [model]}
    with tempfile.TemporaryDirectory(prefix="frt-pi-") as root:
        cfg, work = Path(root) / "config", Path(root) / "workspace"
        cfg.mkdir()
        work.mkdir()
        for name, contents in files.items():
            (work / name).write_bytes(contents.encode())
        (cfg / "models.json").write_text(json.dumps({"providers": {"fusionrt": provider}}), encoding="utf8")
        (cfg / "settings.json").write_text('{"retry":{"enabled":false}}', encoding="utf8")
        guard = cfg / "guard.mjs"
        guard.write_text(GUARD, encoding="utf8")
        env = {k: os.environ[k] for k in ("PATH", "SystemRoot", "ComSpec", "PATHEXT", "TEMP", "TMP", "LANG")
               if k in os.environ}
        env.update(HOME=root, USERPROFILE=root, PI_OFFLINE="1", NO_PROXY="127.0.0.1")
        cmd = cli()
        version = subprocess.check_output([*cmd, "--version"], env=env, cwd=work, timeout=30).decode().strip()
        args = [*cmd, "--mode", "json", "--print", "--no-session", "--agent-dir", str(cfg),
                "--no-extensions", "--no-mcp", "--no-skills", "--no-prompt-templates", "--no-themes",
                "--no-context-files", "--no-approve", "--offline", "-e", str(guard),
                "--tools", "read,edit", "--provider", "fusionrt", "--model", model["id"], "--thinking", "high"]
        start = time.monotonic()
        try:
            proc = subprocess.run(args, input=prompt.encode(), capture_output=True, cwd=work, env=env, timeout=timeout)
            output, code = proc.stdout, proc.returncode
            if code:
                print(proc.stderr.decode(errors="replace")[-600:], file=sys.stderr)
        except subprocess.TimeoutExpired as ex:
            output, code = ex.stdout or b"", None
        wall = time.monotonic() - start
        events = (json.loads(line) for line in output.split(b"\n")[:-1] if line)
        result = judge(events, work, expected)
    feed = get(port, "/v1/telemetry")
    recent = sorted(feed["recent"], key=lambda x: x["id"])
    fields = ("id", "phase", "prompt_tokens", "cached_tokens", "prefilled_tokens", "prefill_ms",
              "first_token_ms", "generated_tokens", "reasoning_tokens", "decode_ms", "elapsed_ms",
              "spec_proposed", "spec_accepted", "cuda_graph_eager_fallback_steps", "speculative_mode",
              "sampling", "reasoning")
    result.update(pi=version, model=model["id"], context=model["contextWindow"], rows=rows,
                  fixture_sha256=hashlib.sha256(json.dumps([prompt, files, expected]).encode()).hexdigest(),
                  wall_s=round(wall, 3), exit_code=code, timed_out=code is None,
                  requests=[{k: row.get(k) for k in fields} for row in recent])
    result["telemetry_ok"] = (len(recent) >= 3 and not feed.get("active") and
                              all(r["phase"] == "completed" and r["id"] == i
                                  for i, r in enumerate(recent, start=1)))
    result["passed"] = (code == 0 and result["file_ok"] and result["workflow_ok"] and result["answer_ok"]
                        and result["telemetry_ok"])
    result["throughput"] = throughput(recent) if result["telemetry_ok"] else None
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--rows", type=int, required=True, help="History rows; report actual server tokens")
    parser.add_argument("--timeout", type=float, default=600)
    options = parser.parse_args()
    report = run(options.port, options.rows, options.timeout)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
