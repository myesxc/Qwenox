#!/usr/bin/env python3
"""CPU-only integration coverage for the /v1/responses keepalive change.

Starts the tiny api_responses_keepalive_fake.py engine and the compiled API
binary (--console on Windows) on free loopback ports, then drives real
chunked-SSE reads against the wire protocol. It never resolves or connects to
the production 8730/8731 ports and only terminates the subprocesses it spawned.

Cases (all /v1/responses, tokenized to the synthetic "Hi" answer):
  1. keepalive-stall  -- engine defers T for --stall-seconds; the API must send
       response.created once + repeated response.in_progress every ~15s, with
       continuous sequence numbers, one response id, empty output / null usage
       on the in-progress heartbeats, and a terminal response.completed after
       which no further event is written.
  2. disconnect-cancel -- the client closes right after the first in_progress;
       the API must send `X <req>` so the engine TRACE shows cancel and the
       generation slot drains well before the stall elapses.
  3. upstream-error -- the engine answers `D ... error`; the API must end the
       stream with response.failed and write nothing after it.
  4. upstream-length -- `D ... length`; the API must end with response.incomplete.
  5. fast-no-extra-heartbeats -- an immediate answer must not emit repeated
       in_progress events or SSE comments.

Run:
  <python> tools/api_responses_keepalive_test.py \\
      --api build/qwenox-api-stall-fix.exe \\
      --results logs/stall-fix-20261125/api-keepalive-test-17s.json

Pass `--stall-seconds 310` to mimic a >300s silent decode (the run then takes
about five minutes and prints per-heartbeat progress).
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

CONSOLE_FLAG = ["--console"] if os.name == "nt" else []


def now():
    return time.monotonic()


def wait_for(predicate, name, timeout):
    deadline = now() + timeout
    while now() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError(f"{name}: timed out after {timeout}s")


def free_port():
    with socket.socket() as conn:
        conn.bind(("127.0.0.1", 0))
        return conn.getsockname()[1]


def make_tokenizer(directory):
    # Synthetic 1-byte vocab plus a couple of multi-byte words; identical to
    # api_disconnect_test.py so tool-streaming reuse stays byte-compatible.
    byte_values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    alphabet = {value: value for value in byte_values}
    extra = 256
    for value in range(256):
        if value not in alphabet:
            alphabet[value] = extra
            extra += 1
    vocab = {chr(alphabet[value]): 1024 + value for value in range(256)}
    vocab.update({"Hi": 12675, chr(alphabet[32]) + "Par": 4130, "is": 284})
    special = [("<|endoftext|>", 248043), ("<|im_start|>", 248045),
               ("<|im_end|>", 248046), (" thinking", 248068), (" response", 248069)]
    tokenizer = {"model": {"vocab": vocab, "merges": []}, "added_tokens": [
        {"content": content, "id": token_id, "special": True}
        for content, token_id in special
    ]}
    directory.mkdir()
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")


class Checks:
    """Collector that records every assertion instead of aborting the case."""

    def __init__(self):
        self.items = []
        self.failed = False
        self.events = []

    def check(self, ok, name, detail=""):
        self.items.append({"name": name, "pass": bool(ok),
                           "detail": "" if ok else str(detail)[:500]})
        if not ok:
            self.failed = True


def events_from_sse(sse_bytes, start):
    """One SSE frame per parsed event with a receive timestamp."""
    events = []
    for frame in sse_bytes.split(b"\n\n"):
        if not frame.strip():
            continue
        text = frame.decode("utf-8", "replace")
        lines = [ln for ln in text.split("\n") if ln]
        if text.startswith(":"):
            events.append({"t": round(now() - start, 3), "type": ":comment",
                           "comment": text[1:].strip()})
            continue
        data = None
        for ln in lines:
            if ln.startswith("data: "):
                data = ln[6:]
                break
        if data is None:
            events.append({"t": round(now() - start, 3), "type": ":raw",
                           "raw": text[:200]})
            continue
        try:
            payload = json.loads(data)
        except (ValueError, TypeError):
            events.append({"t": round(now() - start, 3), "type": ":raw", "raw": data[:200]})
            continue
        payload = dict(payload)
        payload["t"] = round(now() - start, 3)
        events.append(payload)
    return events


def events_len_bytes(sse):
    """Bytes consumed by the complete `...\\n\\n` frames in `sse`."""
    marker = b"\n\n"
    last = 0
    while True:
        idx = sse.find(marker, last)
        if idx < 0:
            break
        last = idx + 2
    return last


def sse_session(api_port, body, start, timeout, on_progress=None, cancel_after=None):
    """POST /v1/responses and read the chunked SSE stream to its 0-chunk.

    Returns a dict with status/content-type/events plus how it ended. When
    `cancel_after(events)` turns true (disconnect test) the socket is closed
    immediately and the events read so far are returned.
    """
    raw = json.dumps(body).encode("utf-8")
    request = (f"POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n"
               f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n"
               "Connection: close\r\n\r\n").encode("ascii") + raw
    sock = socket.create_connection(("127.0.0.1", api_port), timeout=5)
    sock.sendall(request)
    sock.settimeout(min(timeout, 30.0))
    pending = b""
    sse = b""
    phase = "headers"
    chunk_left = 0
    status = None
    content_type = ""
    events = []
    closed = False
    done = False
    deadline = now() + timeout
    while now() < deadline:
        if phase == "headers":
            idx = pending.find(b"\r\n\r\n")
            if idx < 0:
                try:
                    chunk = sock.recv(65536)
                except socket.timeout:
                    break
                if not chunk:
                    break
                pending += chunk
                continue
            head = pending[:idx].decode("ascii", "replace")
            pending = pending[idx + 4:]
            try:
                status = int(head.split("\r\n", 1)[0].split(" ", 2)[1])
            except (IndexError, ValueError):
                break
            content_type = next((ln.split(":", 1)[1].strip() for ln in
                                 head.split("\r\n")[1:]
                                 if ln.lower().startswith("content-type:")), "")
            phase = "size"
            continue
        if phase == "size":
            nl = pending.find(b"\r\n")
            if nl < 0:
                try:
                    chunk = sock.recv(65536)
                except socket.timeout:
                    break
                if not chunk:
                    break
                pending += chunk
                continue
            size_line = pending[:nl].split(b";", 1)[0].strip()
            pending = pending[nl + 2:]
            try:
                size = int(size_line, 16)
            except ValueError:
                break
            if size == 0:
                done = True
                break  # chunked terminator reached
            chunk_left = size
            phase = "data"
            continue
        if len(pending) < chunk_left + 2:
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                break
            if not chunk:
                break
            pending += chunk
            continue
        sse += pending[:chunk_left]
        pending = pending[chunk_left + 2:]
        chunk_left = 0
        phase = "size"
        consumed = events_len_bytes(sse)
        fresh = events_from_sse(sse[:consumed], start)
        sse = sse[consumed:]
        for ev in fresh:
            events.append(ev)
            if ev.get("type") == "response.in_progress" and on_progress:
                n = len([e for e in events if e.get("type") == "response.in_progress"])
                on_progress(ev, n)
        if cancel_after is not None and cancel_after(events):
            closed = True
            sock.close()
            break
    if not closed:
        try:
            sock.close()
        except OSError:
            pass
    return {"status": status, "content_type": content_type, "events": events,
            "done": done, "closed_by_us": closed}


def check_header_field(head, name):
    prefix = name.lower() + ":"
    for ln in head.split("\r\n")[1:]:
        if ln.lower().startswith(prefix):
            return ln.split(":", 1)[1].strip()
    return ""


def response_id(ev):
    resp = ev.get("response")
    if isinstance(resp, dict):
        return resp.get("id")
    return None


def terminal_of(ev):
    return ev.get("type") in ("response.completed", "response.incomplete", "response.failed")


def health(base):
    hostport = base.split("://", 1)[1]
    host, port = hostport.rsplit(":", 1)
    with socket.create_connection((host.strip("/"), int(port)), timeout=2) as conn:
        conn.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        data = b""
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                break
            data += chunk
        body = data.split(b"\r\n\r\n", 1)[1]
        return json.loads(body.decode("utf-8"))


def engine_state(port):
    with socket.create_connection(("127.0.0.1", port), timeout=2) as conn:
        conn.sendall(b"TESTSTATE\n")
        with conn.makefile("rb") as reader:
            return json.loads(reader.readline())


def set_mode(port, mode_seconds):
    command = f"SETMODE {mode_seconds}\n" if mode_seconds else "SETMODE normal\n"
    with socket.create_connection(("127.0.0.1", port), timeout=2) as conn:
        conn.sendall(command.encode("ascii"))
        reply = conn.makefile("rb").readline().decode("ascii").strip()
    if reply != "OK":
        raise AssertionError(f"SETMODE {mode_seconds}: engine replied {reply!r}")


def responses_body():
    return {"input": "hi", "stream": True, "temperature": 0,
            "max_output_tokens": 65536, "enable_thinking": False}


def summarize_event(ev):
    kept = {"type": ev.get("type"), "seq": ev.get("sequence_number"), "t": ev.get("t")}
    rid = response_id(ev)
    if rid:
        kept["response_id"] = rid
    resp = ev.get("response")
    if isinstance(resp, dict):
        kept["status"] = resp.get("status")
        output = resp.get("output")
        kept["output"] = output if isinstance(output, list) else None
        usage = resp.get("usage")
        kept["usage"] = usage if isinstance(usage, dict) else usage
    if ev.get("type") == "response.output_text.delta":
        kept["delta"] = ev.get("delta")
    if ev.get("type") == "response.output_text.done":
        kept["text"] = ev.get("text")
    return kept


def run_test(name, fn):
    """Runs one case and records its assertions plus any exception."""
    start = now()
    local = Checks()
    detail = None
    try:
        fn(local)
    except Exception as exc:  # noqa: BLE001 - record infra failures per case
        local.check(False, "case-ran", repr(exc))
        detail = repr(exc)[:400]
    return {"case": name, "pass": not local.failed, "detail": detail,
            "duration_s": round(now() - start, 3), "assertions": local.items,
            "events": [summarize_event(e) for e in local.events]}


def case_keepalive(c, engine_port, api_port, stall):
    set_mode(engine_port, f"stall {stall}")

    def progress(ev, n):
        print(f"  [t={ev['t']:6.1f}s] in_progress #{n}")

    session = sse_session(api_port, responses_body(), now(),
                          timeout=stall + 15.0, on_progress=progress)
    evs = session["events"]
    c.events = evs
    c.check(session["status"] == 200, "http-200", session["status"])
    c.check("text/event-stream" in session["content_type"],
            "content-type-event-stream", session["content_type"])
    created = [e for e in evs if e.get("type") == "response.created"]
    c.check(len(created) == 1, "created-once", len(created))
    c.check(bool(created) and response_id(created[0])
            and str(response_id(created[0])).startswith("resp_"),
            "created-response-id", created and created[0])
    prog = [e for e in evs if e.get("type") == "response.in_progress"]
    min_ip = 2 if stall < 19 else 1 + int((stall - 4.0) // 15.0)
    c.check(len(prog) >= min_ip, "in-progress-min",
            {"count": len(prog), "min": min_ip})
    c.check(len(prog) <= min_ip + 2, "in-progress-bounded",
            {"count": len(prog), "min": min_ip})
    ids = [response_id(e) for e in evs if response_id(e)]
    c.check(len(ids) >= 2 and len(set(ids)) == 1, "same-response-id", ids)
    c.check(all(e.get("sequence_number") == i for i, e in enumerate(evs)),
            "sequence-continuous",
            [(i, e.get("sequence_number")) for i, e in enumerate(evs)])
    c.check(not any(e.get("type") == ":comment" for e in evs),
            "no-sse-comments", [e.get("type") for e in evs if e.get("type") == ":comment"])
    for e in prog:
        resp = e.get("response") or {}
        c.check(resp.get("status") == "in_progress", "in-progress-status", resp)
        c.check(resp.get("output", "missing") == [], "in-progress-output-empty",
                resp.get("output"))
        c.check(resp.get("usage") is None, "in-progress-usage-null", resp.get("usage"))
    if created and len(prog) >= 2:
        gap = prog[1]["t"] - created[0]["t"]
        c.check(gap >= 13.0, "second-in-progress-at-about-15s", gap)
    text_events = [e for e in evs if e.get("type") in ("response.output_text.delta",
                                                       "response.output_text.done")]
    c.check(len(text_events) >= 1, "real-output-present", len(text_events))
    c.check(all((e.get("delta") == "Hi") or (e.get("text") == "Hi") for e in text_events),
            "no-fabricated-assistant-text", text_events[:3])
    term = [e for e in evs if terminal_of(e)]
    c.check(len(term) == 1, "one-terminal", len(term))
    c.check(term and evs[-1] is term[0], "terminal-is-last",
            term[0].get("type") if term else None)
    c.check(term and term[0].get("type") == "response.completed",
            "terminal-completed", term[0].get("type") if term else None)
    resp = term[0]["response"] if term else {}
    c.check(resp.get("status") == "completed", "terminal-status", resp)
    usage = resp.get("usage")
    c.check(isinstance(usage, dict), "terminal-usage-present", usage)
    c.check(isinstance(usage, dict) and usage.get("output_tokens", 0) >= 1,
            "terminal-usage-output", usage)
    c.check(isinstance(usage, dict) and usage.get("input_tokens", 0) > 0,
            "terminal-usage-input", usage)
    c.check(session["done"], "clean-chunked-terminator", session["done"])


def case_disconnect(c, engine_port, api_port, stall):
    set_mode(engine_port, f"stall {stall}")
    before = len(engine_state(engine_port))

    def first_progress(evs):
        return any(e.get("type") == "response.in_progress" for e in evs)

    session = sse_session(api_port, responses_body(), now(),
                          timeout=stall + 15.0, cancel_after=first_progress)
    evs = session["events"]
    c.events = evs
    c.check(session["closed_by_us"], "closed-by-client", session["closed_by_us"])
    c.check(any(e.get("type") == "response.created" for e in evs),
            "created-before-close", [e.get("type") for e in evs])
    c.check(any(e.get("type") == "response.in_progress" for e in evs),
            "in-progress-before-close", [e.get("type") for e in evs])
    wait_for(lambda: health(f"http://127.0.0.1:{api_port}")["in_flight"] == 0,
             "slot-drained", timeout=max(4.0, stall - 2.0))
    entries = engine_state(engine_port)[before:]
    c.check(len(entries) == 1, "one-engine-entry", len(entries))
    entry = entries[0] if entries else {}
    c.check(entry.get("cancel", 0) >= 1, "engine-received-x-cancel", entry)
    c.check(entry.get("done") is True, "engine-cancel-drained", entry)


def case_upstream_error(c, engine_port, api_port, error_after_s):
    set_mode(engine_port, f"error {error_after_s}")
    session = sse_session(api_port, responses_body(), now(),
                          timeout=max(10.0, error_after_s + 10.0))
    evs = session["events"]
    c.events = evs
    c.check(session["status"] == 200, "http-200", session["status"])
    created = [e for e in evs if e.get("type") == "response.created"]
    failed = [e for e in evs if e.get("type") == "response.failed"]
    c.check(len(created) == 1, "created-once", len(created))
    c.check(len(failed) == 1, "failed-once", len(failed))
    c.check(failed and evs[-1] is failed[0], "failed-is-last",
            evs[-1].get("type") if evs else None)
    resp = failed[0]["response"] if failed else {}
    c.check(resp.get("status") == "failed", "failed-status", resp)
    err = resp.get("error")
    c.check(isinstance(err, dict) and err.get("message"), "failed-error-detail", err)
    c.check(all(e.get("sequence_number") == i for i, e in enumerate(evs)),
            "sequence-continuous",
            [(i, e.get("sequence_number")) for i, e in enumerate(evs)])
    prog = [e for e in evs if e.get("type") == "response.in_progress"]
    c.check(len(prog) <= 2, "no-heartbeat-leak-after-failed", len(prog))
    if failed:
        after = evs[evs.index(failed[0]) + 1:]
        c.check(not any(e.get("type") == "response.in_progress" for e in after),
                "no-in-progress-after-failed", [e.get("type") for e in after])


def case_upstream_length(c, engine_port, api_port, error_after_s):
    set_mode(engine_port, f"length {error_after_s}")
    session = sse_session(api_port, responses_body(), now(),
                          timeout=max(10.0, error_after_s + 10.0))
    evs = session["events"]
    c.events = evs
    incomplete = [e for e in evs if e.get("type") == "response.incomplete"]
    c.check(session["status"] == 200, "http-200", session["status"])
    c.check(len(incomplete) == 1, "incomplete-once", len(incomplete))
    c.check(incomplete and evs[-1] is incomplete[0], "incomplete-is-last",
            evs[-1].get("type") if evs else None)
    resp = incomplete[0]["response"] if incomplete else {}
    c.check(resp.get("status") == "incomplete", "incomplete-status", resp)
    c.check(all(e.get("sequence_number") == i for i, e in enumerate(evs)),
            "sequence-continuous",
            [(i, e.get("sequence_number")) for i, e in enumerate(evs)])
    ids = [response_id(e) for e in evs if response_id(e)]
    c.check(len(ids) >= 1 and len(set(ids)) == 1, "same-response-id", ids)


def case_fast(c, engine_port, api_port):
    set_mode(engine_port, None)  # normal
    session = sse_session(api_port, responses_body(), now(), timeout=15.0)
    evs = session["events"]
    c.events = evs
    c.check(session["status"] == 200, "http-200", session["status"])
    created = [e for e in evs if e.get("type") == "response.created"]
    c.check(len(created) == 1, "created-once", len(created))
    prog = [e for e in evs if e.get("type") == "response.in_progress"]
    c.check(len(prog) <= 1, "fast-at-most-one-in-progress", len(prog))
    term = [e for e in evs if terminal_of(e)]
    c.check(term and evs[-1] is term[0] and term[0].get("type") == "response.completed",
            "fast-completed-last", evs[-1].get("type") if evs else None)
    c.check(not any(e.get("type") == ":comment" for e in evs),
            "fast-no-sse-comments", [e.get("type") for e in evs if e.get("type") == ":comment"])
    total = (evs[-1]["t"] - evs[0]["t"]) if evs else 0.0
    c.check(total < 8.0, "fast-sub-8s", total)
    c.check(all(e.get("sequence_number") == i for i, e in enumerate(evs)),
            "sequence-continuous",
            [(i, e.get("sequence_number")) for i, e in enumerate(evs)])


def write_summary(results_path, summary):
    with results_path.open("w", encoding="utf-8") as out:
        json.dump(summary, out, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True, help="path to the compiled qwenox-api binary")
    parser.add_argument("--stall-seconds", type=float, default=17.0,
                        help="fake prefill delay for the keepalive / disconnect cases")
    parser.add_argument("--error-after-s", type=float, default=2.5,
                        help="delay before the engine sends D error / D length")
    parser.add_argument("--results", default=None,
                        help="path to write the JSON summary (default: logs/.../api-keepalive-test-<stall>s.json)")
    args = parser.parse_args()

    api_binary = str(Path(args.api).resolve())
    fake_engine = str(Path(__file__).with_name("api_responses_keepalive_fake.py").resolve())
    root = Path(__file__).resolve().parent.parent
    results_path = Path(args.results) if args.results else (
        root / "logs" / "stall-fix-20261125"
        / f"api-keepalive-test-{args.stall_seconds:.0f}s.json")
    results_path.parent.mkdir(parents=True, exist_ok=True)

    engine_port, api_port = free_port(), free_port()
    while engine_port == api_port:
        api_port = free_port()
    base = f"http://127.0.0.1:{api_port}"
    children = []
    test_results = []
    summary = {"argv": sys.argv, "api_binary": api_binary, "python": sys.executable,
               "stall_seconds": args.stall_seconds, "error_after_s": args.error_after_s,
               "engine_port": engine_port, "api_port": api_port, "ts": None,
               "tests": [], "result": "FAIL"}
    try:
        with tempfile.TemporaryDirectory(prefix="qwenox-api-keepalive-") as temporary:
            temp = Path(temporary)
            make_tokenizer(temp / "tokenizer")
            env = dict(os.environ, QWENOX_API_TOKCACHE_FILE="", QWENOX_API_ADMIN_KEY="",
                       QWENOX_API_TOKCACHE="0", QWENOX_REQSTAT="0", ROPE_FACTOR="1")
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            summary["ts"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
            with (temp / "keepalive-test.log").open("w+") as log:
                try:
                    children.append(subprocess.Popen(
                        [sys.executable, fake_engine, "--port", str(engine_port),
                         "--slots", "1", "--stall-seconds", str(args.stall_seconds),
                         "--error-after-s", str(args.error_after_s)],
                        cwd=temp, stdout=log, stderr=log, creationflags=creationflags))

                    def engine_ready():
                        try:
                            with socket.create_connection(("127.0.0.1", engine_port), timeout=0.1):
                                return True
                        except OSError:
                            return False

                    wait_for(engine_ready, "fake-engine-ready", timeout=3.5)
                    children.append(subprocess.Popen(
                        [api_binary, *CONSOLE_FLAG,
                         "--tokenizer", str(temp / "tokenizer"),
                         "--engine", f"127.0.0.1:{engine_port}",
                         "--host", "127.0.0.1", "--port", str(api_port),
                         "--overrides", ""],
                        cwd=temp, env=env, stdout=log, stderr=log,
                        creationflags=creationflags))

                    def health_ready():
                        try:
                            return health(base).get("in_flight") is not None
                        except (OSError, ValueError):
                            return False

                    wait_for(health_ready, "api-ready", timeout=12)

                    stall = args.stall_seconds
                    test_results.append(run_test(
                        "keepalive-stall",
                        lambda c: case_keepalive(c, engine_port, api_port, stall)))
                    test_results.append(run_test(
                        "disconnect-cancel",
                        lambda c: case_disconnect(c, engine_port, api_port, stall)))
                    test_results.append(run_test(
                        "upstream-error",
                        lambda c: case_upstream_error(c, engine_port, api_port,
                                                      args.error_after_s)))
                    test_results.append(run_test(
                        "upstream-length",
                        lambda c: case_upstream_length(c, engine_port, api_port,
                                                       args.error_after_s)))
                    test_results.append(run_test(
                        "fast-no-extra-heartbeats",
                        lambda c: case_fast(c, engine_port, api_port)))
                except BaseException as exc:  # noqa: BLE001 - infra failure, still report
                    test_results.append(run_test(
                        "infrastructure",
                        lambda c: c.check(False, "case-ran", repr(exc))))
                finally:
                    log.flush()
                    if not test_results:
                        test_results.append(run_test(
                            "infrastructure",
                            lambda c: c.check(False, "no-cases-ran")))
                    summary["tests"] = test_results
                    for child in reversed(children):
                        try:
                            if child.poll() is None:
                                child.terminate()
                                child.wait(timeout=5)
                        except OSError:
                            pass

        passed = sum(1 for t in test_results if t["pass"])
        summary["summary"] = {"total": len(test_results), "passed": passed,
                              "failed": len(test_results) - passed}
        summary["result"] = "PASS" if passed == len(test_results) and test_results else "FAIL"
        write_summary(results_path, summary)
        print(json.dumps(summary["summary"], ensure_ascii=False))
        for tr in test_results:
            print(f"{'PASS' if tr['pass'] else 'FAIL'} {tr['case']} "
                  f"({tr['duration_s']}s)")
        print(f"RESULT {summary['result']}")
        print(f"summary written: {results_path}")
        return 0 if summary["result"] == "PASS" else 1
    except BaseException:
        raise


if __name__ == "__main__":
    sys.exit(main())
