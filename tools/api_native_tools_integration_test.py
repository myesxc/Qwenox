#!/usr/bin/env python3
"""Loopback integration coverage for native /v1/responses Codex tool mapping.

This is the sidecar companion to tools/api_native_tools_test.cpp (pure CPU
helper tests) and tools/stall_fix_bridge_test.py (real bridge). It drives the
*compiled API binary* end to end against a self-contained canned fake engine
that this file owns -- it does not connect to production 8730/8731 and never
starts the GPU. The fake speaks the same PING/INFO/MEM/GEN subset the API uses,
answers every GEN with a preset XML token stream (synthetic byte tokenizer, so
no GPU is needed), and exposes a SCENARIO/TRACE control channel so each case
can install its canned response and then inspect what the API actually sent to
the engine.

Cases (all /v1/responses, tool_choice "auto" so nothing is prefilled):
  1. namespaced-function-nonstream -- namespace child restores name + namespace
     on a function_call item; fake confirms the decoded GEN prompt carries the
     qualified backend name (not just the output map).
  2. namespaced-function-stream      -- same via SSE: created once, continuous
     sequence, function_call_arguments.delta/done with name+namespace, clean
     response.completed.
  3. custom-unicode-nonstream        -- freeform custom (top-level and in a
     namespace) restores custom_tool_call.input as the raw string byte-for-byte,
     including newline, quote, backslash and e+U+0301.
  4. custom-unicode-stream           -- the single buffered
     custom_tool_call_input.delta/done equals the raw input exactly.
  5. history-render-qualified        -- replayed namespaced function_call and
     custom_tool_call history render qualified names into the prompt.
     The same history must work with empty, omitted, or unrelated current tools.
  6. custom-missing-input-nonstream  -- custom call with no input parameter
     fails loud: HTTP 500, error code invalid_custom_tool_call.
  7. custom-missing-input-stream     -- same mid-stream becomes a terminal
     response.failed with the error on the response object.

Run (after the main task rebuilds the API; --api is the rebuilt binary):
  <python> tools/api_native_tools_integration_test.py \\
      --api build/qwenox-api-stall-fix.exe \\
      --results logs/stall-fix-20261125/api-native-tools-integration.json
"""
import argparse
import json
import os
from pathlib import Path
import select
import socket
import unicodedata
import subprocess
import sys
import tempfile
import threading
import time

CONSOLE_FLAG = ["--console"] if os.name == "nt" else []

# Synthetic byte vocabulary (identical to api_responses_keepalive_test.py so a
# tool-streaming byte token decodes back to the exact byte on the API side).


def byte_alphabet():
    byte_values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    alphabet = {value: value for value in byte_values}
    extra = 256
    for value in range(256):
        if value not in alphabet:
            alphabet[value] = extra
            extra += 1
    return byte_values, alphabet


def make_tokenizer(directory):
    byte_values, alphabet = byte_alphabet()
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


def decode_prompt_ids(ids):
    """Byte-exact reverse of the synthetic byte tokenizer (client prompts)."""
    byte_values, alphabet = byte_alphabet()
    unicode_to_byte = {ch: value for value, ch in alphabet.items()}
    added = {248043: "<|endoftext|>", 248045: "<|im_start|>",
             248046: "<|im_end|>", 248068: " thinking", 248069: " response"}
    extra_tokens = {12675: "Hi", 4130: chr(alphabet[32]) + "Par", 284: "is"}
    out = bytearray()
    for token in ids:
        if token in added:
            out += added[token].encode("utf-8")
            continue
        text = extra_tokens.get(token)
        if text is None and 1024 <= token <= 1024 + 255:
            out.append(token - 1024)
            continue
        if text is None:
            continue
        for ch in text:
            byte = unicode_to_byte.get(ord(ch))
            if byte is not None:
                out.append(byte)
    return bytes(out).decode("utf-8", "replace")


# ------------------------------------------------------------------ fake --

_STATE_LOCK = threading.Lock()
_SCENARIO = {"response": "ok"}
_TRACE = []


def send_line(conn, line):
    conn.sendall((line + "\n").encode("ascii"))


def info_line(slots):
    return f"I 1 0 262144 8 1 1 0 0 0 {slots} 262144 0 1 0 1"


def mem_line():
    return "M 1 100 120 200 10 20 310 900 1000 100 400 50"


def handle_connection(conn, slots):
    pending = b""
    with conn:
        while True:
            while b"\n" not in pending:
                chunk = conn.recv(65536)
                if not chunk:
                    return
                pending += chunk
            raw, pending = pending.split(b"\n", 1)
            # Engine lines are ASCII, but the SCENARIO control command carries
            # the custom raw input as UTF-8 (including an e+U+0301 combining
            # mark), so decode leniently as UTF-8 instead of strict ASCII.
            line = raw.decode("utf-8", "replace")
            if line == "PING":
                send_line(conn, "PONG")
                continue
            if line == "INFO":
                send_line(conn, info_line(slots))
                continue
            if line == "MEM":
                send_line(conn, mem_line())
                continue
            if line.startswith("SCENARIO "):
                payload = line[len("SCENARIO "):].strip()
                try:
                    scenario = json.loads(payload)
                except ValueError:
                    send_line(conn, "ERR")
                    continue
                if not isinstance(scenario, dict) or "response" not in scenario:
                    send_line(conn, "ERR")
                    continue
                response = scenario["response"]
                if not isinstance(response, str):
                    send_line(conn, "ERR")
                    continue
                with _STATE_LOCK:
                    _SCENARIO["response"] = response
                send_line(conn, "OK")
                continue
            if line == "TRACE":
                with _STATE_LOCK:
                    send_line(conn, json.dumps(list(_TRACE)))
                continue
            if line.startswith("X "):
                try:
                    req = int(line.split()[1])
                except ValueError:
                    continue
                with _STATE_LOCK:
                    for entry in _TRACE:
                        if entry["req"] == req:
                            entry["cancel"] = True
                send_line(conn, f"D {req} cancel 0 0 0.0 0.0")
                continue
            if not line.startswith("GEN "):
                continue
            fields = line.split()
            try:
                req = int(fields[1])
                n_eos = int(fields[3])
                n_ids = int(fields[4 + n_eos])
            except (ValueError, IndexError):
                continue
            ids = fields[5 + n_eos:5 + n_eos + n_ids]
            try:
                prompt_ids = [int(x) for x in ids]
            except ValueError:
                continue
            prompt = decode_prompt_ids(prompt_ids)
            with _STATE_LOCK:
                response = _SCENARIO["response"]
                _TRACE.append({"req": req, "n_ids": n_ids,
                               "prompt": prompt, "cancel": False})
            tokens = [1024 + b for b in response.encode("utf-8")]
            for token in tokens:
                send_line(conn, f"T {req} {token} -0.1")
            with _STATE_LOCK:
                for entry in _TRACE:
                    if entry["req"] == req:
                        entry["tokens"] = len(tokens)
            send_line(conn, f"D {req} done {n_ids} {len(tokens)} 1.0 2.0 0 0 0 0 0")


def fake_engine_main(args):
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", args.port))
        server.listen(16)
        while True:
            conn, _ = server.accept()
            threading.Thread(target=handle_connection, args=(conn, args.slots),
                             daemon=True).start()


# ------------------------------------------------------------ HTTP client --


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


def sse_events_from_bytes(raw):
    """Split completed `data: ...` SSE frames out of a byte buffer."""
    events = []
    end = 0
    while True:
        idx = raw.find(b"\n\n", end)
        if idx < 0:
            break
        frame = raw[end:idx]
        end = idx + 2
        text = frame.decode("utf-8", "replace")
        data = None
        for ln in text.split("\n"):
            if ln.startswith("data: "):
                data = ln[6:]
        if data is None:
            continue
        try:
            events.append(json.loads(data))
        except ValueError:
            events.append({"_raw": data[:200]})
    return events, end


def http_json(api_port, path, body, timeout=20.0):
    """Non-streaming POST that returns (status, json body)."""
    raw = json.dumps(body).encode("utf-8")
    request = (f"POST {path} HTTP/1.1\r\nHost: localhost\r\n"
               f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n"
               "Connection: close\r\n\r\n").encode("ascii") + raw
    with socket.create_connection(("127.0.0.1", api_port), timeout=5) as sock:
        sock.settimeout(timeout)
        sock.sendall(request)
        data = b""
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            data += chunk
    head, _, body_bytes = data.partition(b"\r\n\r\n")
    status = int(head.split(b"\r\n", 1)[0].split(b" ", 2)[1])
    content_type = next((ln.split(b":", 1)[1].strip().decode() for ln in
                         head.split(b"\r\n")[1:]
                         if ln.lower().startswith(b"content-type:")), "")
    parsed = None
    if body_bytes.strip():
        try:
            parsed = json.loads(body_bytes.decode("utf-8"))
        except ValueError:
            parsed = {"_raw": body_bytes.decode("utf-8", "replace")[:400]}
    return status, content_type, parsed


def http_sse(api_port, path, body, timeout=20.0):
    """Streaming POST; returns (status, content_type, events, clean_finish)."""
    raw = json.dumps(body).encode("utf-8")
    request = (f"POST {path} HTTP/1.1\r\nHost: localhost\r\n"
               f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n"
               "Connection: close\r\n\r\n").encode("ascii") + raw
    sock = socket.create_connection(("127.0.0.1", api_port), timeout=5)
    sock.sendall(request)
    sock.settimeout(min(timeout, 20.0))
    pending = b""
    sse = b""
    phase = "headers"
    chunk_left = 0
    status = None
    content_type = ""
    events = []
    clean = False
    deadline = now() + timeout
    while now() < deadline:
        if phase == "headers":
            idx = pending.find(b"\r\n\r\n")
            if idx < 0:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                pending += chunk
                continue
            head = pending[:idx].decode("ascii", "replace")
            pending = pending[idx + 4:]
            status = int(head.split("\r\n", 1)[0].split(" ", 2)[1])
            content_type = next((ln.split(":", 1)[1].strip() for ln in
                                 head.split("\r\n")[1:]
                                 if ln.lower().startswith("content-type:")), "")
            phase = "size"
            continue
        if phase == "size":
            nl = pending.find(b"\r\n")
            if nl < 0:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                pending += chunk
                continue
            size = int(pending[:nl].split(b";", 1)[0].strip(), 16)
            pending = pending[nl + 2:]
            if size == 0:
                clean = True
                break
            chunk_left = size
            phase = "data"
            continue
        if len(pending) < chunk_left + 2:
            chunk = sock.recv(65536)
            if not chunk:
                break
            pending += chunk
            continue
        sse += pending[:chunk_left]
        pending = pending[chunk_left + 2:]
        chunk_left = 0
        phase = "size"
        fresh, consumed = sse_events_from_bytes(sse)
        sse = sse[consumed:]
        events.extend(fresh)
    sock.close()
    return status, content_type, events, clean


def health(api_port):
    with socket.create_connection(("127.0.0.1", api_port), timeout=2) as conn:
        conn.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n"
                     b"Connection: close\r\n\r\n")
        data = b""
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                break
            data += chunk
    body = data.split(b"\r\n\r\n", 1)[1]
    return json.loads(body.decode("utf-8"))


def set_scenario(engine_port, response):
    payload = json.dumps({"response": response}, ensure_ascii=False)
    with socket.create_connection(("127.0.0.1", engine_port), timeout=2) as conn:
        conn.sendall(f"SCENARIO {payload}\n".encode("utf-8"))
        reply = conn.makefile("rb").readline().decode("ascii").strip()
    if reply != "OK":
        raise AssertionError(f"SCENARIO: engine replied {reply!r}")


def engine_trace(engine_port):
    with socket.create_connection(("127.0.0.1", engine_port), timeout=2) as conn:
        conn.sendall(b"TRACE\n")
        with conn.makefile("rb") as reader:
            return json.loads(reader.readline())


def new_gen_prompts(before, after):
    """Prompt texts for GENs recorded after the `before` snapshot."""
    seen = {e["req"] for e in before}
    return [e.get("prompt", "") for e in after if e["req"] not in seen]


# ----------------------------------------------------------------- fixtures --


def tools_fixture():
    return [
        {"type": "function", "function": {
            "name": "read_file", "description": "read a file",
            "parameters": {"type": "object"}}},
        {"type": "namespace", "name": "functions", "tools": [
            {"type": "function", "function": {
                "name": "exec_command", "description": "run a command",
                "parameters": {"type": "object",
                               "properties": {"command": {"type": "string"}},
                               "required": ["command"]}}}]},
        {"type": "namespace", "name": "shell", "tools": [
            {"type": "function", "function": {
                "name": "exec_command", "description": "run a shell command",
                "parameters": {"type": "object",
                               "properties": {"command": {"type": "string"}},
                               "required": ["command"]}}}]},
        {"type": "namespace", "name": "plugins", "tools": [
            {"type": "custom", "name": "apply_patch",
             "description": "freeform apply_patch inside plugins"}]},
    ]


def custom_tools_fixture():
    return [
        {"type": "custom", "name": "apply_patch_local",
         "description": "top-level freeform"},
        {"type": "namespace", "name": "plugins", "tools": [
            {"type": "custom", "name": "apply_patch",
             "description": "namespaced freeform"}]},
    ]


def xml_call(function, parameters):
    inner = ""
    for name, raw in parameters or []:
        inner += f"<parameter={name}>\n{raw}\n</parameter>\n"
    return f"<tool_call>\n<function={function}>\n{inner}</function>\n</tool_call>"


RAW_TOP = "top\n\"quote\" \\ sep e\u0301 end"
RAW_NS = "ns line1\nline2 \"q\" \\ path e\u0301\nfin"


def responses_req(input_, stream, tools, **extra):
    body = {"input": input_, "stream": stream, "temperature": 0,
            "max_output_tokens": 65536, "enable_thinking": False,
            "tools": tools, "tool_choice": "auto"}
    body.update(extra)
    return body


class Checks:
    def __init__(self):
        self.items = []
        self.failed = False
        self.events = []

    def check(self, ok, name, detail=""):
        self.items.append({"name": name, "pass": bool(ok),
                           "detail": "" if ok else str(detail)[:500]})
        if not ok:
            self.failed = True


def run_case(name, fn):
    local = Checks()
    detail = None
    try:
        fn(local)
    except Exception as exc:  # noqa: BLE001 - report infra failures per case
        local.check(False, "case-ran", repr(exc))
        detail = repr(exc)[:400]
    return {"case": name, "pass": not local.failed, "detail": detail,
            "assertions": local.items, "events": local.events}


def check_sequence(c, evs):
    c.check(all(e.get("sequence_number") == i for i, e in enumerate(evs)),
            "sequence-continuous",
            [(i, e.get("sequence_number")) for i, e in enumerate(evs)]
            if evs else "no events")


def case_namespaced_function_nonstream(c, ep, ap):
    set_scenario(ep, xml_call("functions.exec_command", [("command", "ls -la")]))
    before = engine_trace(ep)
    status, _, body = http_json(ap, "/v1/responses",
                                responses_req("run a command", False,
                                              tools_fixture()))
    c.check(status == 200, "http-200", status)
    calls = [o for o in (body or {}).get("output", [])
             if isinstance(o, dict) and o.get("type") == "function_call"]
    c.check(len(calls) == 1, "one-function-call", len(calls))
    if calls:
        fn = calls[0]
        c.check(fn.get("name") == "exec_command", "name-restored", fn)
        c.check(fn.get("namespace") == "functions", "namespace-restored", fn)
        args = fn.get("arguments", "")
        try:
            parsed = json.loads(args)
        except ValueError:
            parsed = {}
        c.check(parsed.get("command") == "ls -la", "arguments-preserved", args)
        c.check(fn.get("status") == "completed", "status-completed", fn)
    prompts = new_gen_prompts(before, engine_trace(ep))
    c.check(bool(prompts), "gen-observed", len(prompts))
    c.check(any("functions.exec_command" in p for p in prompts),
            "prompt-renders-qualified", prompts and prompts[0][:200])
    fn_prompts = [p for p in prompts if "functions.exec_command" in p]
    c.check(any("shell.exec_command" in p for p in prompts),
            "prompt-renders-both-namespaces",
            fn_prompts[0][:200] if fn_prompts else "")
    c.events = [{"type": "nonstream", "name": fn.get("name") if calls else None,
                 "namespace": fn.get("namespace") if calls else None}
                for fn in calls]


def case_namespaced_function_stream(c, ep, ap):
    set_scenario(ep, xml_call("shell.exec_command", [("command", "pwd")]))
    before = engine_trace(ep)
    status, ctype, evs, clean = http_sse(
        ap, "/v1/responses", responses_req("run a command", True, tools_fixture()))
    c.events = [{"type": e.get("type"), "seq": e.get("sequence_number"),
                 "name": e.get("name"),
                 "namespace": e.get("namespace"),
                 "arguments": e.get("arguments")} for e in evs]
    c.check(status == 200, "http-200", status)
    c.check("text/event-stream" in ctype, "content-type-event-stream", ctype)
    created = [e for e in evs if e.get("type") == "response.created"]
    c.check(len(created) == 1, "created-once", len(created))
    check_sequence(c, evs)
    added = [e for e in evs
             if e.get("type") == "response.output_item.added"
             and isinstance(e.get("item"), dict)
             and e["item"].get("type") == "function_call"]
    c.check(len(added) == 1, "one-function-call-added", len(added))
    if added:
        item = added[0]["item"]
        c.check(item.get("name") == "exec_command", "added-name-restored", item)
        c.check(item.get("namespace") == "shell", "added-namespace-restored", item)
    deltas = [e for e in evs if e.get("type") == "response.function_call_arguments.delta"]
    c.check(len(deltas) >= 3, "multiple-arg-deltas", len(deltas))
    joined = "".join(e.get("delta", "") for e in deltas)
    try:
        args = json.loads(joined)
    except ValueError:
        args = {}
    c.check(args.get("command") == "pwd", "arg-deltas-join-to-json", joined)
    done = [e for e in evs if e.get("type") == "response.function_call_arguments.done"]
    c.check(len(done) == 1, "arg-done-once", len(done))
    if done:
        c.check(done[0].get("name") == "exec_command", "done-name-restored", done[0])
        c.check(done[0].get("namespace") == "shell", "done-namespace-restored", done[0])
    final_items = [e for e in evs
                   if e.get("type") == "response.output_item.done"
                   and isinstance(e.get("item"), dict)
                   and e["item"].get("type") == "function_call"]
    c.check(len(final_items) == 1, "final-function-call-once", len(final_items))
    if final_items:
        item = final_items[0]["item"]
        c.check(item.get("name") == "exec_command", "final-name-restored", item)
        c.check(item.get("namespace") == "shell", "final-namespace-restored", item)
    term = [e for e in evs if e.get("type") in
            ("response.completed", "response.incomplete", "response.failed")]
    c.check(len(term) == 1 and term and evs[-1] is term[0] and
            term[0].get("type") == "response.completed",
            "completed-terminal-last", term and term[0].get("type"))
    c.check(clean, "clean-chunked-terminator", clean)
    prompts = new_gen_prompts(before, engine_trace(ep))
    c.check(any("shell.exec_command" in p for p in prompts),
            "prompt-renders-qualified", prompts and prompts[0][:200])


def case_custom_unicode_nonstream(c, ep, ap):
    response = (xml_call("apply_patch_local", [("input", RAW_TOP)]) +
                xml_call("plugins.apply_patch", [("input", RAW_NS)]))
    set_scenario(ep, response)
    before = engine_trace(ep)
    status, _, body = http_json(ap, "/v1/responses",
                                responses_req("call the patch tools", False,
                                              custom_tools_fixture()))
    c.check(status == 200, "http-200", status)
    calls = [o for o in (body or {}).get("output", [])
             if isinstance(o, dict) and o.get("type") == "custom_tool_call"]
    c.check(len(calls) == 2, "two-custom-calls", len(calls))
    by_name = {}
    for call in calls:
        by_name[call.get("name")] = call
    top = by_name.get("apply_patch_local")
    ns = by_name.get("apply_patch")
    c.check(top is not None, "top-level-custom-present", list(by_name))
    c.check(ns is not None, "namespaced-custom-present", list(by_name))
    if top is not None:
        c.check(top.get("input") == RAW_TOP, "top-raw-input-byte-exact",
                repr(top.get("input")))
        c.check(top.get("input", "").count("\u0301") == 1, "top-combining-mark",
                [hex(ord(ch)) for ch in top.get("input", "")])
        c.check("namespace" not in top, "top-custom-no-namespace", top)
    if ns is not None:
        c.check(ns.get("input") == RAW_NS, "ns-raw-input-byte-exact", repr(ns.get("input")))
        c.check(ns.get("namespace") == "plugins", "ns-custom-namespace", ns)
        c.check(ns.get("input", "").count("\u0301") == 1, "ns-combining-mark",
                [hex(ord(ch)) for ch in ns.get("input", "")])
    prompts = new_gen_prompts(before, engine_trace(ep))
    c.check(any("apply_patch_local" in p for p in prompts),
            "prompt-renders-top-custom", prompts and prompts[0][:200])
    c.check(any("plugins.apply_patch" in p for p in prompts),
            "prompt-renders-ns-custom", prompts and prompts[0][:200])


def case_custom_unicode_stream(c, ep, ap):
    set_scenario(ep, xml_call("plugins.apply_patch", [("input", RAW_NS)]))
    before = engine_trace(ep)
    status, ctype, evs, clean = http_sse(
        ap, "/v1/responses", responses_req("call the patch tool", True,
                                           custom_tools_fixture()))
    c.events = [{"type": e.get("type"), "seq": e.get("sequence_number"),
                 "delta": e.get("delta"), "input": e.get("input")} for e in evs]
    c.check(status == 200, "http-200", status)
    created = [e for e in evs if e.get("type") == "response.created"]
    c.check(len(created) == 1, "created-once", len(created))
    check_sequence(c, evs)
    added = [e for e in evs
             if e.get("type") == "response.output_item.added"
             and isinstance(e.get("item"), dict)
             and e["item"].get("type") == "custom_tool_call"]
    c.check(len(added) == 1, "custom-call-added", len(added))
    if added:
        item = added[0]["item"]
        c.check(item.get("name") == "apply_patch", "added-name-restored", item)
        c.check(item.get("namespace") == "plugins", "added-namespace-restored", item)
        c.check(item.get("input") == "", "added-input-delayed", item)
    deltas = [e for e in evs if e.get("type") == "response.custom_tool_call_input.delta"]
    c.check(len(deltas) == 1, "custom-delta-once", len(deltas))
    if deltas:
        c.check(deltas[0].get("delta") == RAW_NS, "custom-delta-byte-exact",
                repr(deltas[0].get("delta")))
    dones = [e for e in evs if e.get("type") == "response.custom_tool_call_input.done"]
    c.check(len(dones) == 1, "custom-done-once", len(dones))
    if dones:
        c.check(dones[0].get("input") == RAW_NS, "custom-done-input-byte-exact",
                repr(dones[0].get("input")))
    final_items = [e for e in evs
                   if e.get("type") == "response.output_item.done"
                   and isinstance(e.get("item"), dict)
                   and e["item"].get("type") == "custom_tool_call"]
    c.check(len(final_items) == 1, "final-custom-once", len(final_items))
    if final_items:
        item = final_items[0]["item"]
        c.check(item.get("input") == RAW_NS, "final-input-byte-exact", repr(item.get("input")))
        c.check(item.get("name") == "apply_patch", "final-name-restored", item)
        c.check(item.get("namespace") == "plugins", "final-namespace-restored", item)
    no_arg_deltas = any(e.get("type") == "response.function_call_arguments.delta"
                        for e in evs)
    c.check(not no_arg_deltas, "no-json-shell-streamed", no_arg_deltas)
    term = [e for e in evs if e.get("type") in
            ("response.completed", "response.incomplete", "response.failed")]
    c.check(len(term) == 1 and term and evs[-1] is term[0] and
            term[0].get("type") == "response.completed",
            "completed-terminal-last", term and term[0].get("type"))
    c.check(clean, "clean-chunked-terminator", clean)
    prompts = new_gen_prompts(before, engine_trace(ep))
    c.check(any("plugins.apply_patch" in p for p in prompts),
            "prompt-renders-ns-custom", prompts and prompts[0][:200])


def case_history_render_qualified(c, ep, ap, catalog="declared"):
    set_scenario(ep, "ok")
    before = engine_trace(ep)
    input_ = [
        {"type": "function_call", "call_id": "call_hist1",
         "name": "exec_command", "namespace": "functions",
         "arguments": '{"command": "echo hi"}'},
        {"type": "function_call_output", "call_id": "call_hist1", "output": "hi"},
        {"type": "custom_tool_call", "call_id": "call_hist2",
         "name": "apply_patch", "namespace": "plugins", "input": RAW_NS},
        {"type": "custom_tool_call_output", "call_id": "call_hist2", "output": "ok"},
        {"role": "user", "content": "continue"},
    ]
    current_tools = tools_fixture() if catalog == "declared" else []
    if catalog == "unrelated":
        current_tools = [{"type": "namespace", "name": "other", "tools": [
            {"type": "function", "name": "exec_command",
             "parameters": {"type": "object", "properties": {}}}]}]
    request = responses_req(input_, False, current_tools)
    if catalog == "omitted":
        request.pop("tools")
    status, _, body = http_json(ap, "/v1/responses", request)
    c.check(status == 200, "http-200", status)
    c.check((body or {}).get("status") == "completed", "status-completed",
            (body or {}).get("status"))
    prompts = new_gen_prompts(before, engine_trace(ep))
    c.check(bool(prompts), "gen-observed", len(prompts))
    fn_prompts = [p for p in prompts if "<function=functions.exec_command>" in p]
    custom_prompts = [p for p in prompts if "<function=plugins.apply_patch>" in p]
    input_prompts = [p for p in prompts if "<parameter=input>" in p and "ns line1" in p]
    c.check(any("<function=functions.exec_command>" in p for p in prompts),
            "history-function-call-qualified", fn_prompts[0][:300] if fn_prompts else "")
    c.check(any("<function=plugins.apply_patch>" in p for p in prompts),
            "history-custom-call-qualified",
            custom_prompts[0][:300] if custom_prompts else "")
    c.check(bool(input_prompts), "history-custom-raw-rendered",
            input_prompts[0][:300] if input_prompts else "")
    # Inspecting GEN sees the tokenizer's NFC form. The CPU helper checks
    # exact input bytes before tokenization, including the combining mark.
    c.check(any(unicodedata.normalize("NFC", RAW_NS) in p for p in prompts),
            "history-custom-after-tokenizer-nfc",
            repr([p[p.find("<parameter=input>"):][:220] for p in custom_prompts]))
    c.events = [{"type": "nonstream", "prompt_has_function": bool(
        fn_prompts),
        "prompt_has_custom": bool(
            custom_prompts)}]


def case_custom_missing_input_nonstream(c, ep, ap):
    response = "<tool_call>\n<function=plugins.apply_patch>\n</function>\n</tool_call>"
    set_scenario(ep, response)
    status, _, body = http_json(ap, "/v1/responses",
                                responses_req("call the patch tool", False,
                                              custom_tools_fixture()))
    c.check(status == 500, "http-500", status)
    err = (body or {}).get("error", {})
    c.check(isinstance(err, dict) and "custom tool call" in err.get("message", ""),
            "error-message-custom-arguments", err)
    c.check(err.get("code") == "invalid_custom_tool_call", "error-code", err)


def case_custom_missing_input_stream(c, ep, ap):
    response = "<tool_call>\n<function=plugins.apply_patch>\n</function>\n</tool_call>"
    set_scenario(ep, response)
    status, ctype, evs, clean = http_sse(
        ap, "/v1/responses", responses_req("call the patch tool", True,
                                           custom_tools_fixture()))
    c.events = [{"type": e.get("type"), "seq": e.get("sequence_number"),
                 "status": (e.get("response") or {}).get("status"),
                 "code": ((e.get("response") or {}).get("error") or {}).get("code")}
                for e in evs]
    c.check(status == 200, "http-200", status)
    created = [e for e in evs if e.get("type") == "response.created"]
    c.check(len(created) == 1, "created-once", len(created))
    check_sequence(c, evs)
    failed = [e for e in evs if e.get("type") == "response.failed"]
    c.check(len(failed) == 1, "failed-once", len(failed))
    c.check(failed and evs[-1] is failed[0], "failed-terminal-last",
            evs[-1].get("type") if evs else None)
    if failed:
        resp = failed[0].get("response", {})
        c.check(resp.get("status") == "failed", "failed-status", resp)
        err = resp.get("error") or {}
        c.check(err.get("code") == "invalid_custom_tool_call", "failed-code", err)
        c.check("custom tool call" in err.get("message", ""), "failed-message", err)
    completed = any(e.get("type") == "response.completed" for e in evs)
    c.check(not completed, "no-completed-after-failure", completed)
    c.check(clean, "clean-chunked-terminator", clean)


CASES = [
    ("namespaced-function-nonstream", case_namespaced_function_nonstream),
    ("namespaced-function-stream", case_namespaced_function_stream),
    ("custom-unicode-nonstream", case_custom_unicode_nonstream),
    ("custom-unicode-stream", case_custom_unicode_stream),
    ("history-render-qualified", case_history_render_qualified),
    ("history-empty-tools", lambda c, ep, ap:
     case_history_render_qualified(c, ep, ap, "empty")),
    ("history-omitted-tools", lambda c, ep, ap:
     case_history_render_qualified(c, ep, ap, "omitted")),
    ("history-unrelated-tools", lambda c, ep, ap:
     case_history_render_qualified(c, ep, ap, "unrelated")),
    ("custom-missing-input-nonstream", case_custom_missing_input_nonstream),
    ("custom-missing-input-stream", case_custom_missing_input_stream),
]


def write_summary(results_path, summary):
    with results_path.open("w", encoding="utf-8") as out:
        json.dump(summary, out, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake-only", action="store_true",
                        help="run the canned fake engine only (helper mode)")
    parser.add_argument("--port", type=int, default=18750,
                        help="fake engine listen port")
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--api", default=None,
                        help="path to the compiled qwenox-api binary")
    parser.add_argument("--results", default=None,
                        help="path to write the JSON summary")
    args = parser.parse_args()

    if args.fake_only:
        fake_engine_main(args)
        return 0

    if not args.api:
        parser.error("--api is required outside --fake-only mode")
    api_binary = str(Path(args.api).resolve())
    root = Path(__file__).resolve().parent.parent
    results_path = Path(args.results) if args.results else (
        root / "logs" / "stall-fix-20261125" / "api-native-tools-integration.json")
    results_path.parent.mkdir(parents=True, exist_ok=True)

    engine_port, api_port = free_port(), free_port()
    while engine_port == api_port:
        api_port = free_port()
    base = f"http://127.0.0.1:{api_port}"
    children = []
    test_results = []
    summary = {"argv": sys.argv, "api_binary": api_binary,
               "python": sys.executable, "engine_port": engine_port,
               "api_port": api_port, "base": base,
               "ts": time.strftime("%Y-%m-%d %H:%M:%S %z"),
               "tests": [], "result": "FAIL"}
    try:
        with tempfile.TemporaryDirectory(prefix="qwenox-api-native-tools-") as temporary:
            temp = Path(temporary)
            make_tokenizer(temp / "tokenizer")
            env = dict(os.environ, QWENOX_API_TOKCACHE_FILE="",
                       QWENOX_API_ADMIN_KEY="", QWENOX_API_TOKCACHE="0",
                       QWENOX_REQSTAT="0", ROPE_FACTOR="1")
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            fake_script = str(Path(__file__).resolve())
            with (temp / "integration-test.log").open("w+") as log:
                try:
                    children.append(subprocess.Popen(
                        [sys.executable, fake_script, "--fake-only",
                         "--port", str(engine_port), "--slots", str(args.slots)],
                        cwd=temp, stdout=log, stderr=log, creationflags=creationflags))

                    def engine_ready():
                        try:
                            with socket.create_connection(("127.0.0.1", engine_port),
                                                          timeout=0.1):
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
                            return health(api_port).get("in_flight") is not None
                        except (OSError, ValueError):
                            return False

                    wait_for(health_ready, "api-ready", timeout=12)
                    for case_name, case_fn in CASES:
                        test_results.append(run_case(
                            case_name, lambda c, n=case_name, f=case_fn:
                            f(c, engine_port, api_port)))
                except BaseException as exc:  # noqa: BLE001 - infra failure
                    test_results.append(run_case(
                        "infrastructure",
                        lambda c: c.check(False, "case-ran", repr(exc))))
                finally:
                    log.flush()
                    if not test_results:
                        test_results.append(run_case(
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

    except BaseException:
        raise

    passed = sum(1 for t in test_results if t["pass"])
    summary["summary"] = {"total": len(test_results), "passed": passed,
                          "failed": len(test_results) - passed}
    summary["result"] = "PASS" if passed == len(test_results) and test_results else "FAIL"
    write_summary(results_path, summary)
    print(json.dumps(summary["summary"], ensure_ascii=False))
    for tr in test_results:
        print(f"{'PASS' if tr['pass'] else 'FAIL'} {tr['case']}")
    print(f"RESULT {summary['result']}")
    print(f"summary written: {results_path}")
    return 0 if summary["result"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
