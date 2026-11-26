#!/usr/bin/env python3
"""CPU-only canned engine for api_responses_keepalive_test.py.

Speaks the subset of the qwenox engine line protocol the API client uses
(PING/PONG, INFO, MEM, SETMODE, TESTSTATE, GEN, X). It is deliberately tiny and
deterministic: every GEN answers with the synthetic tokenizer's "Hi" token
(12675) after a configurable stall, or fails / length-cuts on command, so the
/v1/responses keepalive wiring in src/api/main.cpp can be exercised end to end
on loopback without any GPU and without touching the production engine.

Modes (set with `SETMODE <name> [seconds]` on any connection):
  normal : answer "Hi" immediately, then `D ... done`.
  stall  : wait `seconds` (default --stall-seconds) before "Hi" + done.
  error  : wait `seconds` (default --error-after-s) then `D ... error`
           (drives the API's terminal response.failed event).
  length : wait `seconds` then `D ... length` (drives response.incomplete).

`X <req>` written during a stall is recorded on the TRACE entry and answered
with `D <req> cancel ...` so the API's generate() drains the slot instead of
blocking until the stall elapses.
"""
import argparse
import json
import select
import socket
import threading
import time

TVAL = 12675  # "Hi" in the synthetic tokenizer (same vocab as api_disconnect_test.py)

_TRACE = []
_TRACE_LOCK = threading.Lock()
_MODE = {"name": "normal", "stall_s": 17.0, "error_s": 2.5}
_MODE_LOCK = threading.Lock()


def send_line(conn, line):
    conn.sendall((line + "\n").encode("ascii"))


def _trace_entry(req):
    with _TRACE_LOCK:
        for entry in _TRACE:
            if entry["req"] == req:
                return entry
        entry = {"req": req, "mode": "?", "stall": 0.0, "cancel": 0,
                 "tokens": 0, "done": False, "error": False}
        _TRACE.append(entry)
        return entry


def _update(req, **fields):
    with _TRACE_LOCK:
        for entry in _TRACE:
            if entry["req"] == req:
                entry.update(fields)
                break


def info_line(slots):
    return f"I 1 0 262144 8 1 1 0 0 0 {slots} 262144 0 1 0 1"


def mem_line():
    return "M 1 100 120 200 10 20 310 900 1000 100 400 50"


def handle(conn, slots):
    global _MODE
    pending = b""

    # Block on the stall but still watch for `X <req>` (and a peer going away)
    # so a downstream disconnect cancels promptly instead of waiting it out.
    def wait_cancellable(req, seconds):
        nonlocal pending
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            readable, _, _ = select.select([conn], [], [], 0.05)
            if readable:
                chunk = conn.recv(65536)
                if not chunk:
                    return "gone"
                pending += chunk
            while b"\n" in pending:
                raw, pending = pending.split(b"\n", 1)
                line = raw.decode("ascii", "strict")
                if line == f"X {req}":
                    _update(req, cancel=1, done=True)
                    send_line(conn, f"D {req} cancel 0 0 0.0 0.0")
                    return "cancel"
        return "ok"

    def run_gen(req, n_ids, mode):
        name = mode["name"]
        entry = _trace_entry(req)
        entry["mode"] = name
        stall = 0.0
        if name == "stall":
            stall = mode["stall_s"]
        elif name in ("error", "length"):
            stall = mode["error_s"]
        entry["stall"] = stall
        if stall > 0 and wait_cancellable(req, stall) in ("cancel", "gone"):
            return
        if name == "error":
            _update(req, error=True, done=True)
            send_line(conn, f"D {req} error {n_ids} 0 0.0 0.0 0 0 0 0 0")
            return
        if name == "length":
            _update(req, done=True)
            send_line(conn, f"D {req} length {n_ids} 0 1.0 2.0 0 0 0 0 0")
            return
        send_line(conn, f"T {req} {TVAL} -0.1")
        _update(req, tokens=1, done=True)
        send_line(conn, f"D {req} done {n_ids} 1 1.0 2.0 0 0 0 0 0")

    with conn:
        while True:
            while b"\n" not in pending:
                chunk = conn.recv(65536)
                if not chunk:
                    return
                pending += chunk
            raw, pending = pending.split(b"\n", 1)
            line = raw.decode("ascii", "strict")
            if line == "PING":
                send_line(conn, "PONG")
                continue
            if line == "INFO":
                send_line(conn, info_line(slots))
                continue
            if line == "MEM":
                send_line(conn, mem_line())
                continue
            if line == "TESTSTATE":
                with _TRACE_LOCK:
                    send_line(conn, json.dumps(_TRACE))
                continue
            if line.startswith("SETMODE "):
                parts = line.split()
                if len(parts) < 2 or parts[1] not in ("normal", "stall", "error", "length"):
                    send_line(conn, "ERR")
                    continue
                with _MODE_LOCK:
                    cfg = dict(_MODE)
                    cfg["name"] = parts[1]
                    if len(parts) > 2:
                        try:
                            value = float(parts[2])
                        except ValueError:
                            send_line(conn, "ERR")
                            continue
                        if parts[1] == "stall":
                            cfg["stall_s"] = value
                        else:
                            cfg["error_s"] = value
                    _MODE = cfg
                send_line(conn, "OK")
                continue
            if line.startswith("X "):
                try:
                    _update(int(line.split()[1]), cancel=1)
                except ValueError:
                    pass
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
            with _MODE_LOCK:
                mode = dict(_MODE)
            run_gen(req, n_ids, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18740)
    parser.add_argument("--slots", type=int, default=1, help="INFO kv_slots")
    parser.add_argument("--stall-seconds", type=float, default=17.0,
                        help="default stall-mode prefill delay")
    parser.add_argument("--error-after-s", type=float, default=2.5,
                        help="default error/length-mode delay")
    args = parser.parse_args()
    global _MODE
    _MODE = {"name": "normal", "stall_s": args.stall_seconds,
             "error_s": args.error_after_s}
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", args.port))
        server.listen(16)
        while True:
            conn, _ = server.accept()
            threading.Thread(target=handle, args=(conn, args.slots), daemon=True).start()


if __name__ == "__main__":
    main()
