"""Audit saved FusionRT completions against an ordered JSON object array."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def reject_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def parse(text):
    return json.loads(text, object_pairs_hook=unique_keys, parse_constant=reject_constant)


# Tokenize the already validated answer key. Matching tokens in order allows
# layout changes, without repairing incomplete output or skipping bad records.
TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|[][{}:,]|[^][{}:," \t\r\n]+')
SPACE = re.compile(r'[ \t\r\n]*')


def score(text, tokens, finish):
    decoder = json.JSONDecoder()
    pos = depth = count = 0
    for token in tokens:
        pos = SPACE.match(text, pos).end()
        if not text.startswith(token, pos):
            if finish == "length" and token.startswith(text[pos:]):
                return "truncated", count
            if token.startswith('"') and text.startswith('"', pos):
                try:
                    value, pos = decoder.raw_decode(text, pos)
                except json.JSONDecodeError:
                    return "invalid", count
                if value == json.loads(token):
                    continue
            return "invalid", count
        pos += len(token)
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
            if not depth:
                count += 1
    if SPACE.match(text, pos).end() != len(text):
        return "invalid", count
    return ("complete" if finish == "stop" else "truncated"), count


def sample(path, body_hash, tokens):
    run = parse(path.with_name("evidence.json").read_bytes())
    raw = path.read_bytes()
    reply = parse(raw)
    if not isinstance(run, dict) or not isinstance(run.get("rows"), list):
        raise ValueError("missing evidence rows")
    rows = [r for r in run["rows"] if isinstance(r, dict) and r.get("body_sha256") == body_hash
            and path.name == f"{r.get('name')}.reply.json"]
    if len(rows) != 1:
        raise ValueError(f"{path.name}: expected one matching request")
    row = rows[0]
    run_id, wall = run.get("run_id"), row.get("wall_ms")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("missing run_id")
    if type(wall) not in (int, float) or not math.isfinite(wall) or wall <= 0:
        raise ValueError(f"{run_id}: invalid wall_ms")
    if not isinstance(reply, dict) or not isinstance(reply.get("usage"), dict):
        raise ValueError(f"{run_id}: missing response usage")
    choices = reply.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError(f"{run_id}: expected one completion")
    text, finish = choices[0].get("text"), choices[0].get("finish_reason")
    if not isinstance(text, str) or finish not in ("stop", "length"):
        raise ValueError(f"{run_id}: invalid text completion")
    if (row.get("phase") != "completed" or row.get("status") != ("completed" if finish == "stop" else finish)
            or row.get("finish_reason", finish) != finish):
        raise ValueError(f"{run_id}: inconsistent request status")
    if (type(row.get("id")) is not int or type(reply.get("created")) is not int
            or reply.get("id") != f"cmpl-{reply['created']}-{row['id']}"):
        raise ValueError(f"{run_id}: inconsistent request ID")
    diagnostics = reply.get("fusionrt_diagnostics", {})
    if not isinstance(diagnostics, dict):
        raise ValueError(f"{run_id}: invalid response diagnostics")
    for key in ("spec_proposed", "spec_accepted"):
        if key in diagnostics and key in row and diagnostics[key] != row[key]:
            raise ValueError(f"{run_id}: inconsistent {key}")
    for field, key in (("generated_tokens", "completion_tokens"), ("prompt_tokens", "prompt_tokens")):
        n = row.get(field)
        if type(n) is not int or n < 0 or type(reply["usage"].get(key)) is not int or reply["usage"][key] != n:
            raise ValueError(f"{run_id}: inconsistent {field}")
    digest = hashlib.sha256(raw).hexdigest()
    if row.get("reply_sha256", digest) != digest:
        raise ValueError(f"{run_id}: inconsistent reply hash")
    status, count = score(text, tokens, finish)
    return dict(run_id=run_id, reply_sha256=digest, finish_reason=finish, status=status,
                generated_tokens=row["generated_tokens"], wall_ms=wall, valid_prefix_objects=count,
                prefix_objects_per_wall_s=1000 * count / wall, completion_ms=wall if status == "complete" else None)


def check(request, expected, replies):
    body = request.read_bytes()
    if not isinstance(parse(body), dict):
        raise ValueError("expected a JSON request object")
    key = expected.read_bytes()
    key_text = key.decode("utf-8")
    items = parse(key_text)
    if not isinstance(items, list) or not items or not all(isinstance(item, dict) for item in items):
        raise ValueError("expected a nonempty array of objects")
    tokens = TOKEN.findall(key_text)
    body_hash = hashlib.sha256(body).hexdigest()
    samples = [sample(path, body_hash, tokens) for path in replies]
    if not samples or len({s["run_id"] for s in samples}) != len(samples):
        raise ValueError("expected distinct runs")
    return dict(body_sha256=body_hash, expected_sha256=hashlib.sha256(key).hexdigest(),
                expected_objects=len(items), samples=samples,
                all_complete=all(s["status"] == "complete" for s in samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--expected", required=True, type=Path)
    parser.add_argument("replies", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        report = check(args.request, args.expected, args.replies)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))
    return int(not report["all_complete"])


if __name__ == "__main__":
    raise SystemExit(main())
