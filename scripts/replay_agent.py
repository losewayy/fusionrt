"""Replay synthetic agent turns against a fresh, dedicated local FusionRT server."""
import argparse
import base64
import hashlib
import http.client
import json
import struct
import time
import zlib


def screenshot(color):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    size = 224
    rows = b"".join(b"\0" + (color if y < size // 2 else b"\xff" * 3) * size for y in range(size))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    uri = "data:image/png;base64," + base64.b64encode(png).decode()
    return {"type": "image_url", "image_url": {"url": uri}}


def usage_counts(usage):
    if "prompt_tokens" in usage:
        return usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"], usage["completion_tokens"]
    if "cache_read_input_tokens" in usage:
        cached = usage["cache_read_input_tokens"]
        return usage["input_tokens"] + cached, cached, usage["output_tokens"]
    return usage["input_tokens"], usage["input_tokens_details"]["cached_tokens"], usage["output_tokens"]


class Replay:
    def __init__(self, port):
        self.port = port
        self.index = 0
        if self.request("telemetry")["recent"]:
            raise RuntimeError("Use a fresh, dedicated server")

    def request(self, path, data=None, interrupt=False):
        conn = http.client.HTTPConnection("127.0.0.1", self.port)
        try:
            conn.request("GET" if data is None else "POST", "/v1/" + path, data,
                         {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"{path} returned HTTP {response.status}")
                if not interrupt:
                    return json.load(response)
                for line in response:
                    if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                        delta = json.loads(line[5:])["choices"][0]["delta"]
                        if delta.get("content") or delta.get("reasoning_content"):
                            return None
                raise RuntimeError("No generated SSE fragment to interrupt")
        finally:
            conn.close()

    def turn(self, name, body, minimum=0, path="chat/completions", interrupt=False):
        self.index += 1
        data = json.dumps(body, sort_keys=True).encode()
        result = self.request(path, data, interrupt)
        while True:
            report = self.request("telemetry")
            recent = report["recent"]
            if recent and recent[0]["id"] >= self.index:
                break
            if not report.get("active"):
                raise RuntimeError(f"{name}: request missing from telemetry")
            time.sleep(.05)
        row = recent[0]
        fields = ("id", "phase", "prompt_tokens", "cached_tokens", "prefilled_tokens", "generated_tokens",
                  "prepare_ms", "prefill_ms", "first_token_ms", "decode_ms", "reasoning_tokens",
                  "spec_proposed", "spec_accepted", "cuda_graph", "sampling", "failure_phase", "error_category")
        print(json.dumps({"case": name, "sha256": hashlib.sha256(data).hexdigest(),
                          **{k: row[k] for k in fields if k in row}}), flush=True)
        if row["id"] != self.index or row["phase"] != ("cancelled" if interrupt else "completed"):
            raise RuntimeError(f"{name}: unexpected request or terminal phase")
        total, cached = row["prompt_tokens"], row["cached_tokens"]
        if not minimum <= cached <= total or cached + row["prefilled_tokens"] != total:
            raise RuntimeError(f"{name}: invalid prefix accounting, expected at least {minimum} cached tokens")
        if not interrupt:
            expected = total, cached, row["generated_tokens"]
            if not expected[-1] or usage_counts(result["usage"]) != expected:
                raise RuntimeError(f"{name}: empty generation or inconsistent usage")
        return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--rows", type=int, default=128, help="Number of synthetic log records")
    parser.add_argument("--vision", action="store_true")
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")
    run = Replay(args.port)
    settings = dict(temperature=1.0, top_p=.95, top_k=20, seed=42, reasoning_effort="high")
    history = [dict(role="user", content="Inspect this build log. Check the final frame.\n" +
                    "".join(f"Frame {i}: batch {i // 8} ok.\n" for i in range(args.rows)))]
    tool = dict(name="inspect", parameters={"type": "object", "properties": {"frame": {"type": "integer"}}})
    chat = dict(settings, messages=history, tools=[dict(type="function", function=tool)], max_tokens=64)
    first = run.turn("log", chat)
    call = dict(name="inspect", arguments=json.dumps({"frame": args.rows - 1}))
    history.extend([dict(role="assistant", content="", reasoning_content="Check the last record.",
                         tool_calls=[dict(id="call_frame", type="function", function=call)]),
                    dict(role="tool", tool_call_id="call_frame", content="Build passed. Inspect colors.")])
    tool_end = run.turn("tool", chat, first)
    history.append(dict(role="assistant", reasoning_content="Check the colors.", content="Ready."))
    last = tool_end
    for i, color in enumerate((b"\xff\0\0", b"\0\0\xff")):
        prompt = f"Describe the top bar in view {i + 1}."
        content = [dict(type="text", text=prompt), screenshot(color)] if args.vision else prompt
        history.append(dict(role="user", content=content))
        last = run.turn(f"view{i + 1}", chat, last)
        history.append(dict(role="assistant", reasoning_content="Reviewed.", content="OK"))
    history.append(dict(role="user", content="Compare the two views and list the changes."))
    run.turn("compare", chat, last)
    history[-1]["content"] = "Summarize only the final frame."
    run.turn("branch", chat, tool_end)

    # Keep the disconnect independent of models that immediately finish with a tool call.
    query = "Write a detailed numbered report for every frame."
    retry = dict(settings, messages=[history[0], dict(role="assistant", content="Ready."),
                                     dict(role="user", content=query)], max_tokens=64)
    cancelled = run.turn("disconnect", dict(retry, stream=True, max_tokens=512), interrupt=True)
    if run.turn("retry", retry, cancelled) != cancelled:
        raise RuntimeError("Prompt changed on retry")

    # Replay a closed thought through each wire format. Templates can differ
    # across protocols, so require exact hits on same-protocol retransmission.
    question = dict(role="user", content="Which of frames 8 and 9 is later?")
    reply = dict(role="assistant", content="Frame 9.")
    follow = dict(role="user", content="Explain in one sentence.")
    thought = "Compare the frame numbers."
    thinking = dict(role="assistant", content=[dict(type="thinking", thinking=thought),
                                               dict(type="text", text=reply["content"])])
    reason = dict(type="reasoning", summary=[dict(type="summary_text", text=thought)])
    for path, payload in (
        ("chat/completions", dict(messages=[question, dict(reply, reasoning_content=thought), follow], max_tokens=64)),
        ("responses", dict(input=[question, reason, reply, follow], max_output_tokens=64)),
        ("messages", dict(messages=[question, thinking, follow], max_tokens=64)),
    ):
        body = dict(settings, **payload)
        length = run.turn(path, body, path=path)
        if run.turn(path + "-repeat", body, length, path) != length:
            raise RuntimeError(f"{path}: prompt changed on repeat")


if __name__ == "__main__":
    main()
