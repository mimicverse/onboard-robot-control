#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

"""Exercise the installed-style process and SDK clients against a PTY fleet."""

from contextlib import closing
from copy import deepcopy
import errno
import hashlib
import json
import os
from pathlib import Path
import select
import socket
import sqlite3
import struct
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time

from observation_stream import IncompleteObservations, Observations, connect, frame
from managed_fleet import profile, span
from rig import Rig, acquire, await_file, await_result, deadline, query, release, submit
from walk_model import fixture_policy, fixture_walk_setup

def service_environment(settings, notification_socket):
    return os.environ | {
        "NOTIFY_SOCKET": str(notification_socket),
        "RUNTIME_DIRECTORY": settings["runtime_directory"],
        "STATE_DIRECTORY": settings["persistent_directory"],
    }


def start(rig, notifier, config, state, *, announce=True, preload=None, wait_for_ready=True,
          settlement_only=False):
    notification_socket = notifier.getsockname() if announce else rig.directory / "absent-notifier"
    env = service_environment(json.loads(config.read_text()), notification_socket)
    if preload is not None:
        env["LD_PRELOAD"] = str(preload)
    argv = [RUNTIME, "serve", "--config", config]
    if settlement_only:
        argv.append("--settlement-only")
    provider = subprocess.Popen(argv, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    rig.server = provider
    read_ready(provider, config, state, notifier if announce and wait_for_ready else None)
    return provider


def read_ready(provider, config, state, notifier):
    if notifier is not None:
        try:
            note = notifier.recv(512).decode()
        except TimeoutError:
            if provider.poll() is not None:
                raise AssertionError(provider.communicate()[1]) from None
            raise
        assert note.startswith(f"READY=1\nSTATUS={state}; configuration "), note
    assert select.select([provider.stdout], [], [], 5)[0]
    readback = json.loads(provider.stdout.readline())
    assert readback["configuration_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert readback["binding"] == "fixture-binding" and readback["state"] == state
    assert provider.poll() is None


def manage(config, action, expected, *arguments):
    response = subprocess.run([RUNTIME, action, "--config", config, *arguments],
                              capture_output=True, text=True, timeout=4)
    report = json.loads(response.stdout)
    assert report == {"binding": "fixture-binding", "state": expected}, report
    assert (response.returncode == 0) == (action != "drain" or expected == "Drained"), response
    return report


def claims(name, *, modes=("discrete",), binding="fixture-binding"):
    return {"run_binding": binding, "execution": name, "step": "0", "target_revision": 7,
            "modes": list(modes), "until": deadline(30)}


def session(rig, data, rejected=False):
    with NamedTemporaryFile(mode="w", dir=rig.directory, suffix=".json", delete=False) as claim_file:
        json.dump(data, claim_file)
        claim = Path(claim_file.name)
    command = [rig.binaries / "sdk-call", rig.directory / "run" / "skill.sock", claim]
    if rejected:
        denied = subprocess.run(command, input="", capture_output=True, timeout=4, text=True)
        assert denied.returncode != 0 and not denied.stdout, denied
        return
    client = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True)
    rig.clients.append(client)
    return client


def original_closed(rig, client, number):
    cutoff = time.monotonic() + 4
    while time.monotonic() < cutoff:
        result = rig.call(client, query("Acquire", number))
        if isinstance(result, dict) and "Closed" in result:
            return result
        time.sleep(.01)
    raise AssertionError("original grant did not settle")


def operation_wait(rig, notifier):
    cfg = rig.directory / "runtime.json"
    cfg.write_text(json.dumps(profile(rig, "skill_runtime")))
    start(rig, notifier, cfg, "Standby")
    identity = claims("settlement")

    def request(kind, number, condition="Receipt", seconds=3):
        return {"Wait": {"operation": {"kind": kind, "number": number},
                         "condition": condition, "until": deadline(seconds)}}

    owner = session(rig, identity)
    handback = session(rig, identity)
    rig.send(handback, request("Acquire", 1, "Handback"))
    same_release = session(rig, identity)
    rig.send(same_release, request("Release", 1))
    waiting = [handback.stdout, same_release.stdout]
    # Keep the two original dispositions pending while the WAL writer is
    # busy. The live grant must not satisfy the handback readback.
    ledger = json.loads(cfg.read_text())["ledger"]
    with closing(sqlite3.connect(ledger)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        rig.send(owner, acquire(1))
        assert not select.select([owner.stdout, *waiting], [], [], .04)[0]
        writer.rollback()
    granted = rig.receive(owner)
    assert not select.select(waiting, [], [], .03)[0]
    grant = granted["Granted"]["grant"]
    assert "Denied" in rig.call(owner, request("Acquire", 1))
    assert rig.call(owner, query("Acquire", 1)) == granted
    hold = rig.call(owner, submit(1, grant, "HoldAndEnable"))
    after = session(rig, identity)
    assert rig.call(after, request("Submit", 1)) == hold

    foreign = session(rig, claims("other-execution"))
    rig.send(foreign, request("Acquire", 1, "Handback", seconds=.15))
    assert not select.select([foreign.stdout], [], [], .03)[0]
    assert foreign.wait(timeout=1) != 0 and not foreign.stdout.read()

    expired = session(rig, identity)
    rig.send(expired, request("Release", 1, seconds=.15))
    assert expired.wait(timeout=1) != 0 and not expired.stdout.read()
    assert rig.call(owner, query("Release", 1)) == "NotFound"

    assert not select.select(waiting, [], [], .03)[0]
    sealed = rig.call(owner, release(1, "Grant", grant))
    assert sealed["Closed"]["handed_back"]
    assert rig.receive(handback) == rig.receive(same_release) == sealed

    invalid_wait = session(rig, identity)
    rig.send(invalid_wait, request("Acquire", 1))
    assert invalid_wait.wait(timeout=1) != 0 and not invalid_wait.stdout.read()
    missing = rig.call(owner, release(2, "Grant", grant + 100))
    assert missing == "NotFound"
    stored_missing = session(rig, identity)
    assert rig.call(stored_missing, request("Release", 2)) == missing

    history = {**identity, "until": deadline(0)}
    historical = session(rig, history)
    assert rig.call(historical, query("Acquire", 1)) == sealed
    assert rig.call(historical, query("Submit", 1)) == hold
    assert rig.call(historical, query("Release", 1)) == sealed
    historical.communicate(timeout=1)
    assert historical.returncode == 0
    expired = session(rig, history)
    rig.send(expired, request("Release", 1))
    assert expired.wait(timeout=1) != 0 and not expired.stdout.read()

    # Fill all remaining Skill endpoint slots with one-shot readbacks. A
    # killed peer must free its original slot before any of the deadlines.
    waits = [session(rig, identity) for _ in range(3)]
    for client in waits:
        rig.send(client, request("Acquire", 200, "Handback", seconds=5))
        assert not select.select([client.stdout], [], [], .02)[0]
    session(rig, identity, rejected=True)
    waits[0].kill()
    waits[0].wait(timeout=1)
    cutoff = time.monotonic() + .5
    while True:
        reconnected = session(rig, identity)
        try:
            rig.send(reconnected, query("Acquire", 1))
            if select.select([reconnected.stdout], [], [], .05)[0] and reconnected.stdout.readline():
                break
        except BrokenPipeError:
            pass
        if reconnected.poll() is None:
            reconnected.kill()
        reconnected.communicate()
        assert time.monotonic() < cutoff, "the cancelled readback kept its endpoint slot"
    draining = subprocess.run([RUNTIME, "drain", "--config", cfg], capture_output=True, text=True, timeout=4)
    drain_state = json.loads(draining.stdout)
    assert drain_state["binding"] == "fixture-binding" and drain_state["state"] in ("Draining", "Drained")
    assert (draining.returncode == 0) == (drain_state["state"] == "Drained")
    for client in waits[1:]:
        assert client.wait(timeout=1) != 0 and not client.stdout.read()
    manage(cfg, "status", "Drained")
    assert rig.call(reconnected, query("Release", 1)) == sealed
    assert rig.writes() == [(42, 2048), (40, 1), (40, 0)]
    print(json.dumps({"operation_wait": ["no_live_grant", "WAL_writer", "after", "parallel_handback",
                                         "timeout_retry", "historical_query", "source", "EOF", "drain"],
                      "endpoint_capacity": 4, "device_writes": rig.writes()}), flush=True)


def run(rig, notifier):
    cfg = rig.directory / "runtime.json"
    cfg.write_text(json.dumps(profile(rig, "skill_runtime")))
    provider = start(rig, notifier, cfg, "Standby")
    manage(cfg, "status", "Standby")
    duplicate = subprocess.run([RUNTIME, "serve", "--config", cfg], capture_output=True, timeout=4)
    assert duplicate.returncode != 0 and not duplicate.stdout

    session(rig, claims("unqualified-mode", modes=("other",)), rejected=True)
    control = rig.directory / "run" / "control.sock"
    denied = subprocess.run([rig.binaries / "sdk-call", control], input=json.dumps(acquire(19)) + "\n",
                            capture_output=True, text=True, timeout=4)
    assert denied.returncode != 0 and not denied.stdout
    historical = session(rig, claims("different-binding", binding="different"))
    assert "Denied" in rig.call(historical, acquire(19)) and not rig.writes()

    caller = session(rig, claims("execution-1"))
    first = rig.call(caller, acquire(1))["Granted"]
    held = rig.call(caller, submit(2, first["grant"], "HoldAndEnable"))
    assert held["Submitted"]["axes"][0]["adoption"] == "Adopted"
    manage(cfg, "status", "Controlling")
    caller.kill()
    assert caller.wait(timeout=4) != 0 and provider.poll() is None
    reconnect = session(rig, claims("execution-1"))
    handoff = original_closed(rig, reconnect, 1)
    assert handoff["Closed"]["handed_back"] and rig.call(reconnect, query("Submit", 2)) == held
    other = session(rig, claims("execution-2"))
    assert rig.call(other, query("Submit", 2)) == "NotFound"
    assert rig.call(reconnect, release(2**64 - 1, "Grant", first["grant"])) == handoff
    assert rig.call(reconnect, query("Release", 2**64 - 1)) == handoff

    second = rig.call(other, acquire(1))["Granted"]
    second_held = rig.call(other, submit(2, second["grant"], "HoldAndEnable"))
    assert second_held["Submitted"]["axes"][0]["adoption"] == "Adopted"

    def moving(_, writes):
        if [(w["register"], w["value"]) for w in writes] == [(40, 0)]:
            struct.pack_into("<H", rig.registers[17], 58, 50)
        return False

    rig.trigger = moving
    manage(cfg, "drain", "NeedsSettlement")
    assert provider.poll() is None
    assert rig.call(other, query("Acquire", 1))["Closed"]["handed_back"] is False
    assert rig.call(reconnect, acquire(3)) == {"Denied": "ordinary admission is closed"}
    wire = rig.writes()
    assert wire == [(42, 2048), (40, 1), (40, 0), (40, 1), (40, 0)], wire
    rig.trigger = None
    struct.pack_into("<H", rig.registers[17], 58, 0)
    manage(cfg, "drain", "Drained")
    confirmed = rig.call(other, query("Acquire", 1))
    assert confirmed["Closed"]["handed_back"] and rig.call(other, query("Submit", 2)) == second_held
    assert rig.writes() == wire
    provider.terminate()
    assert provider.wait(timeout=4) == 0
    assert notifier.recv(512).startswith(b"STOPPING=1\n")
    assert not control.exists()
    rig.reset_pty()

    replacement = start(rig, notifier, cfg, "Standby")
    saved = session(rig, claims("execution-2"))
    assert rig.call(saved, query("Submit", 2)) == second_held
    assert rig.call(saved, query("Acquire", 1)) == confirmed
    assert rig.writes() == wire
    replacement.terminate()
    assert replacement.wait(timeout=4) == 0
    print(json.dumps({"independent_client_exit": handoff, "unconfirmed_handoff_retained": True,
                      "managed_drain": confirmed, "restored_original": second_held, "writes": wire}))


def check_role(rig, notifier):
    cfg = rig.directory / "runtime.json"
    cfg.write_text(json.dumps(profile(rig, "independent")))
    live = start(rig, notifier, cfg, "Standby")
    session(rig, claims("execution-by-independent-source"), rejected=True)
    assert not rig.writes()
    live.terminate()
    assert live.wait(timeout=4) == 0


def retry_handoff_while_storage_is_blocked(rig, notifier):
    cfg = rig.directory / "runtime.json"
    settings = profile(rig, "skill_runtime")
    cfg.write_text(json.dumps(settings))
    provider = start(rig, notifier, cfg, "Standby")
    claim = claims("storage-blocked-handoff")
    owner, first, retry = [session(rig, claim) for _ in range(3)]
    grant = rig.call(owner, acquire(1))["Granted"]["grant"]
    assert "Submitted" in rig.call(owner, submit(2, grant, "HoldAndEnable"))

    def moving(_, writes):
        if [(entry["register"], entry["value"]) for entry in writes] == [(40, 0)]:
            struct.pack_into("<H", rig.registers[17], 58, 50)
        return False

    def wait_for(predicate):
        cutoff = time.monotonic() + 1.5
        while time.monotonic() < cutoff:
            if predicate():
                return
            time.sleep(0.005)
        raise AssertionError("No physical handoff progress with a blocked ledger")

    rig.trigger = moving
    with closing(sqlite3.connect(settings["ledger"])) as writer:
        writer.execute("BEGIN IMMEDIATE")
        rig.send(first, release(3, "Grant", grant))

        def needs_settlement():
            result = subprocess.run([RUNTIME, "status", "--config", cfg],
                                    capture_output=True, text=True, timeout=1, check=True)
            return json.loads(result.stdout)["state"] == "NeedsSettlement"

        wait_for(needs_settlement)
        assert rig.writes() == [(42, 2048), (40, 1), (40, 0)]
        assert rig.call(owner, query("Release", 3)) == "Pending"
        before = len(rig.events)
        struct.pack_into("<H", rig.registers[17], 58, 0)
        rig.send(retry, release(4, "Grant", grant))
        wait_for(lambda: len(rig.events) > before)
        assert rig.call(owner, query("Release", 4)) == "Pending"
        frames_during_block = len(rig.events) - before
        writer.rollback()

    old = rig.receive(first)
    new = rig.receive(retry)
    assert old["Closed"]["handed_back"] is False and new["Closed"]["handed_back"]
    assert old["Closed"]["device_generation"] == new["Closed"]["device_generation"]
    assert rig.call(owner, query("Release", 3)) == old
    assert rig.call(owner, query("Release", 4)) == new
    assert rig.call(owner, query("Acquire", 1)) == new
    assert rig.writes() == [(42, 2048), (40, 1), (40, 0)]
    manage(cfg, "drain", "Drained")
    provider.terminate()
    assert provider.wait(timeout=4) == 0
    print(json.dumps({"retry_frames_while_ledger_locked": frames_during_block,
                      "unconfirmed_original_release": old, "confirmed_retry": new,
                      "writes": rig.writes()}))


def settlement_only_start(rig, notifier):
    cfg = rig.directory / "runtime.json"
    cfg.write_text(json.dumps(profile(rig, "independent")))

    def client():
        connection = subprocess.Popen([rig.binaries / "sdk-call",
                                       rig.directory / "run" / "control.sock"],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True)
        rig.clients.append(connection)
        return connection

    initial = start(rig, notifier, cfg, "Standby")
    caller = client()
    grant = rig.call(caller, acquire(1))["Granted"]["grant"]
    hold = rig.call(caller, submit(2, grant, "HoldAndEnable"))
    assert hold["Submitted"]["axes"][0]["adoption"] == "Adopted"
    handoff = rig.call(caller, release(1, "Grant", grant))
    assert handoff["Closed"]["handed_back"]
    initial.terminate()
    assert initial.wait(timeout=4) == 0
    assert notifier.recv(512).startswith(b"STOPPING=1\n")
    rig.crash()

    sealed = start(rig, notifier, cfg, "Drained", settlement_only=True)
    frames_after_ready = len(rig.events)
    caller = client()
    # Attempt admission on the real socket before the supervisor sends Drain.
    refused = rig.call(caller, acquire(3))
    assert refused == {"Denied": "ordinary admission is closed"}, refused
    assert rig.call(caller, query("Acquire", 3)) == refused
    assert rig.call(caller, query("Acquire", 1)) == handoff
    assert rig.call(caller, query("Submit", 2)) == hold
    assert rig.call(caller, query("Release", 1)) == handoff
    assert len(rig.events) == frames_after_ready
    manage(cfg, "status", "Drained")
    manage(cfg, "drain", "Drained")
    assert sealed.poll() is None and len(rig.events) == frames_after_ready
    sealed.terminate()
    assert sealed.wait(timeout=4) == 0
    assert notifier.recv(512).startswith(b"STOPPING=1\n")
    rig.crash()

    resumed = start(rig, notifier, cfg, "Standby")
    caller = client()
    assert rig.call(caller, query("Acquire", 3)) == refused
    assert "Granted" in rig.call(caller, acquire(4))
    assert resumed.poll() is None
    print(json.dumps({"settlement_only_ready": "Drained", "before_drain_acquire": refused,
                      "prior_handoff": handoff, "post_ready_device_frames": 0,
                      "normal_restart_admission": True}), flush=True)


def recovery(rig, notifier, *, announce=True, fill_notify_queue=False, settlement_only=False):
    cfg = rig.directory / "runtime.json"
    cfg.write_text(json.dumps(profile(rig, "skill_runtime")))
    provider = start(rig, notifier, cfg, "Standby")
    client = session(rig, claims("interrupted"))
    granted = rig.call(client, acquire(1))["Granted"]
    hold = rig.call(client, submit(2, granted["grant"], "HoldAndEnable"))
    assert hold["Submitted"]["axes"][0]["adoption"] == "Adopted"
    trace = rig.writes()
    rig.crash()
    queued = 0
    if fill_notify_queue:
        # A single sender can exhaust its send buffer before the supervisor queue fills.
        while True:
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK) as sender:
                try:
                    sender.sendto(b"fixture queue entry", notifier.getsockname())
                except BlockingIOError:
                    break
            queued += 1
        assert queued > 0
    replacement = start(rig, notifier, cfg, "NeedsSettlement", announce=announce,
                        wait_for_ready=not fill_notify_queue, settlement_only=settlement_only)
    manage(cfg, "status", "NeedsSettlement")
    if fill_notify_queue:
        assert select.select([replacement.stderr], [], [], 1)[0]
        messages = os.read(replacement.stderr.fileno(), 4096).decode()
        error = next((line for line in messages.splitlines()
                      if line.startswith("Supervisor readiness failed during recovery:")), "")
        assert f"(os error {errno.EAGAIN})" in error, messages
    assert "Mode" in rig.call(session(rig, claims("interrupted")),
                             {"QueryMode": {"binding": "fixture-binding", "mode": "discrete"}})
    reconnect = session(rig, claims("interrupted"))
    assert rig.call(reconnect, query("Submit", 2)) == hold
    occupied = rig.call(reconnect, query("Acquire", 1))
    assert occupied["Closed"]["handed_back"] is False
    if settlement_only:
        assert rig.call(reconnect, acquire(3)) == {"Denied": "ordinary admission is closed"}
    manage(cfg, "drain", "NeedsSettlement")
    assert replacement.poll() is None and rig.writes() == trace and provider.poll() != 0
    print(json.dumps({"service_available_with_unresolved_handoff": occupied,
                      "settlement_only": settlement_only,
                      "supervisor_notified": announce and not fill_notify_queue,
                      "supervisor_queue_entries": queued, "writes": trace}))


def failed_readiness_with_original_obligation(rig, notifier):
    recovery(rig, notifier, announce=False)


def settlement_only_with_original_obligation(rig, notifier):
    recovery(rig, notifier, settlement_only=True)


def stalled_supervisor_with_original_obligation(rig, notifier):
    recovery(rig, notifier, fill_notify_queue=True)


def failed_readiness_at_standby(rig, _notifier):
    cfg = rig.directory / "runtime.json"
    settings = profile(rig, "skill_runtime")
    cfg.write_text(json.dumps(settings))
    result = subprocess.run([RUNTIME, "serve", "--config", cfg],
                            env=service_environment(settings, rig.directory / "missing-notify"),
                            capture_output=True, text=True, timeout=5)
    assert result.returncode != 0 and json.loads(result.stdout)["state"] == "Standby", result
    assert not rig.writes()
    assert not (rig.directory / "run" / "skill.sock").exists()
    print(json.dumps({"standby_notification_failure_has_no_device_writes": True}))


def check_service_directories(rig, notifier):
    cfg = rig.directory / "runtime.json"
    settings = profile(rig, "independent")
    cfg.write_text(json.dumps(settings))
    argv = [RUNTIME, "serve", "--config", cfg]
    managed = service_environment(settings, notifier.getsockname())
    wrong = rig.directory / "wrong"
    wrong.mkdir()
    keys = ("RUNTIME_DIRECTORY", "STATE_DIRECTORY")
    rejections = {}

    def rejected(label, env, diagnostic):
        result = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=4)
        assert result.returncode == 1 and not result.stdout and diagnostic in result.stderr, result
        assert not select.select([notifier], [], [], 0)[0]
        assert not list(Path(settings["runtime_directory"]).iterdir())
        assert not list(Path(settings["persistent_directory"]).iterdir())
        assert not rig.events
        rejections[label] = result.returncode

    for key in keys:
        rejected(f"missing {key}", {name: value for name, value in managed.items() if name != key},
                 f"{key} is required when NOTIFY_SOCKET is set")
        rejected(f"empty {key}", managed | {key: ""}, "provider directories must be absolute")
        rejected(f"mismatched {key}", managed | {key: str(wrong)},
                 "profile directory differs from service manager directory")
    standalone = {name: value for name, value in managed.items()
                  if name not in (*keys, "NOTIFY_SOCKET")}
    rejected("missing both directories", standalone | {"NOTIFY_SOCKET": notifier.getsockname()},
             "RUNTIME_DIRECTORY is required when NOTIFY_SOCKET is set")

    notified = start(rig, notifier, cfg, "Standby")
    manage(cfg, "status", "Standby")
    notified.terminate()
    assert notified.wait(timeout=4) == 0
    assert notifier.recv(512).startswith(b"STOPPING=1\n")
    rig.reset_pty()
    process = subprocess.Popen(argv, env=standalone, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True)
    rig.server = process
    assert select.select([process.stdout], [], [], 5)[0]
    assert json.loads(process.stdout.readline())["state"] == "Standby"
    manage(cfg, "status", "Standby")
    process.terminate()
    assert process.wait(timeout=4) == 0
    assert not select.select([notifier], [], [], 0)[0] and not rig.writes()
    print(json.dumps({"service_directory_rejections": rejections, "rejected_startup_device_frames": 0,
                      "matching_systemd_environment": "Standby",
                      "standalone_profile": "Standby"}), flush=True)


def revoke_observation(rig, notifier):
    cfg = rig.directory / "runtime.json"
    configured = profile(rig, "skill_runtime")
    first = rig.directory / "run" / "feedback.sock"
    second = rig.directory / "run" / "receipts.sock"
    configured["control"]["observation_readers"] = 2
    configured["sockets"]["observations"] = [
        {"path": str(path), "uid": os.getuid(), "feedback": feedback, "receipts": True,
         "capacity": 8, "check_period": span(10)}
        for path, feedback in ((first, True), (second, False))
    ]
    cfg.write_text(json.dumps(configured))
    provider = start(rig, notifier, cfg, "Standby")

    with connect(OPERATOR, first) as revoked, connect(OPERATOR, second) as kept:
        try:
            revoked_feed = Observations(revoked)
            kept_feed = Observations(kept)
            client = session(rig, claims("recorder-witness"))
            granted = rig.call(client, acquire(1))["Granted"]
            hold = rig.call(client, submit(2, granted["grant"], "HoldAndEnable"))
            revoked_feed.feedback(hold)
            revoked_feed.receipt("Submit", 2, hold)
            kept_feed.receipt("Submit", 2, hold)
            revoked_feed.read()
            kept_feed.read()
            assert hold == rig.call(client, query("Submit", 2))
            try:
                revoked_feed.require_complete()
                kept_feed.require_complete()
            except IncompleteObservations:
                print(json.dumps({"before_revocation": {"revoked": revoked_feed.coverage(),
                                                       "kept": kept_feed.coverage()}}))
                manage(cfg, "drain", "Drained")
                provider.terminate()
                assert provider.wait(timeout=4) == 0
                raise
            manage(cfg, "revoke-observation", "Controlling", first)
            assert revoked.wait(timeout=4) != 0 and not revoked.stdout.read()
            retry = subprocess.run([OPERATOR, "--socket", first, "watch"],
                                   capture_output=True, timeout=4)
            assert retry.returncode != 0 and not retry.stdout
            number = 2**64 - 1
            outcome = rig.call(client, release(number, "Grant", granted["grant"]))
            kept_feed.receipt("Release", number, outcome)
            kept_feed.read()
            assert outcome == rig.call(client, query("Release", number))
            assert outcome["Closed"]["handed_back"] and rig.writes() == [(42, 2048), (40, 1), (40, 0)]
            manage(cfg, "drain", "Drained")
            provider.terminate()
            assert provider.wait(timeout=4) == 0
            print(json.dumps({"revoked_and_reconnect_refused": True,
                              "remaining_receipt": kept_feed.received.get(1),
                              "revoked_coverage": revoked_feed.coverage(),
                              "remaining_coverage": kept_feed.coverage(),
                              "writes": rig.writes()}))
            kept_feed.require_complete()
        finally:
            revoked.terminate()
            kept.terminate()


def check_configuration(rig, _notifier):
    cfg = rig.directory / "runtime.json"
    fleet = profile(rig, "skill_runtime")
    Path(fleet["runtime_directory"]).rmdir()
    Path(fleet["persistent_directory"]).rmdir()
    endpoint = str(rig.directory / "absent-device")
    fleet["hardware"]["buses"][0]["endpoint"] = endpoint
    gimbal = deepcopy(fleet)
    gimbal["hardware"] = {
        "endpoint": endpoint, "baud": 115200, "vid": 0x0483, "pid": 0x5740,
        "serial": "fixture-g474", "firmware": "fixture-main", "watchdog_ms": 200,
        "adoption_bound": span(40), "ack_wait": span(140), "receipt_capacity": 32,
    }
    gimbal["control"]["device"] = {"resource": "g474"}
    mode = gimbal["control"]["modes"][0]
    del mode["synchronized_feedback"]
    mode["scope"] = {"yaw_deg": [-30, 20], "pitch_deg": [-10, 12],
                     "service_period": span(12), "status_budget": span(10),
                     "command_budget": span(800)}
    gimbal_provider = GIMBAL

    def run_config(provider, action, config, dispatch=None):
        cfg.write_text(json.dumps(config))
        args = [provider, action, "--config", cfg]
        if dispatch is not None:
            args.append("--skill-dispatch-stdin")
        return subprocess.run(args, input=None if dispatch is None else json.dumps(dispatch),
                              capture_output=True, text=True, timeout=4)

    for name, provider, config in (("fleet", RUNTIME, fleet), ("g474", gimbal_provider, gimbal)):
        report = run_config(provider, "check-config", config)
        assert report.returncode == 0 and not report.stderr, report
        expected = {
            "config_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest(),
            "control_skill_endpoint_requirements": [],
            "control_skill_endpoint_offers": [{"socket_path": config["sockets"]["skill"], "connections": 4}],
        }
        assert json.loads(report.stdout) == expected
        source = config["control"]["sources"][0]
        mode = config["control"]["modes"][0]
        selection = {
            "socket_path": config["sockets"]["skill"],
            "uid": source["uid"],
            "run_binding": config["control"]["identity"],
            "mode": mode["name"],
            "resources": ["elbow" if name == "fleet" else config["control"]["device"]["resource"]],
        }
        unrelated = selection | {
            "socket_path": str(rig.directory / "other-skill.sock"), "uid": selection["uid"] ^ 1,
            "run_binding": "other-binding", "mode": "other-mode", "resources": [],
        }
        for dispatch in ([], [selection], [unrelated], [unrelated, selection]):
            qualified = run_config(provider, "check-config", config, dispatch)
            assert qualified.returncode == 0 and not qualified.stderr, qualified
            assert json.loads(qualified.stdout) == expected
        modes = config["control"]["modes"] + [mode | {"name": "unapproved"}]
        with_unapproved_mode = config | {"control": config["control"] | {"modes": modes}}
        other_role = config | {
            "control": config["control"] | {"sources": [source | {"role": "independent"}]},
        }
        wrong = (
            ("run_binding", "old-binding", config, "exceed permission"),
            ("mode", "absent-mode", config, "exceed permission"),
            ("mode", "unapproved", with_unapproved_mode, "exceed permission"),
            ("resources", ["absent-resource"], config, "exceed permission"),
            ("resources", selection["resources"] * 2, config, "exceed permission"),
            ("resources", [], config, "exceed permission"),
            ("uid", selection["uid"] ^ 1, config, "not configured for the Skill Runtime role"),
            ("uid", selection["uid"], other_role, "not configured for the Skill Runtime role"),
        )
        for field, value, supplied, message in wrong:
            denied = run_config(provider, "check-config", supplied, [unrelated, selection | {field: value}])
            assert denied.returncode == 1 and not denied.stdout and message in denied.stderr, denied
        invalid_batch = [selection, unrelated, selection | {"resources": ["absent-resource"]}]
        denied = run_config(provider, "check-config", config, invalid_batch)
        assert denied.returncode == 1 and not denied.stdout and "exceed permission" in denied.stderr, denied
        regular_files = config | {
            "ledger": str(Path(config["persistent_directory"]) / ("x" * 160)),
            "sockets": config["sockets"] | {"lock": str(Path(config["runtime_directory"]) / ("y" * 160))},
        }
        report = run_config(provider, "check-config", regular_files)
        assert report.returncode == 0 and json.loads(report.stdout)["control_skill_endpoint_offers"] == (
            expected["control_skill_endpoint_offers"]
        ), report
        runtime_dir = Path(config["runtime_directory"])
        state_dir = Path(config["persistent_directory"])
        assert not runtime_dir.exists() and not state_dir.exists()
        present = deepcopy(config)
        physical = os.ttyname(rig.slave)
        if name == "fleet":
            present["hardware"]["buses"][0]["endpoint"] = physical
        else:
            present["hardware"]["endpoint"] = physical
        runtime_dir.mkdir()
        state_dir.mkdir()
        control = config["control"]
        binding_error = "incomplete or invalid run binding, permission or timing evidence"
        invalid_body = present | {
            "control": control | {"observation_readers": 1},
            "sockets": config["sockets"] | {"observations": [{
                "path": str(runtime_dir / "body.sock"), "uid": os.getuid(), "feedback": False,
                "receipts": False, "body_feedback": True, "capacity": 2, "check_period": span(10),
            }]},
        }
        body_error = ("body observation requires a locomotion mode" if name == "fleet"
                      else "body observation requires a Fleet binding")
        for action in ("serve", "check-config"):
            rejected = run_config(provider, action, invalid_body)
            assert rejected.returncode != 0 and not rejected.stdout and body_error in rejected.stderr, rejected
            assert not rig.events and not Path(present["ledger"]).exists()
            for bad, message in (
                ({"version": 1}, "unsupported runtime configuration"),
                ({"max_connections_per_endpoint": 0}, "nonzero usize"),
                ({"startup_budget": span(0)}, "invalid runtime budgets"),
                ({"sockets": config["sockets"] | {"skill": "relative.sock"}}, "must be absolute"),
                ({"sockets": config["sockets"] | {"skill": "/"}}, "missing provider filename"),
                ({"sockets": config["sockets"] | {"skill": str(runtime_dir / ("s" * 160))}},
                 "path must be shorter than SUN_LEN"),
                ({"sockets": config["sockets"] | {"skill": str(runtime_dir / "skill\0.sock")}},
                 "paths must not contain interior null bytes"),
                ({"sockets": config["sockets"] | {"skill": config["sockets"]["control"]}},
                 "runtime endpoint paths must be distinct"),
                ({"control": control | {"observation_readers": 1}},
                 "invalid runtime budgets or observation configuration"),
                ({"control": control | {"sources": control["sources"] * 2}},
                 "multiple sources use the same UID"),
                ({"control": control | {"identity": ""}}, binding_error),
                ({"control": control | {"modes": []}}, binding_error),
                ({"control": control | {"sources": [control["sources"][0] | {"modes": ["missing"]}]}},
                 binding_error),
                ({"control": control | {"valid_for": span(0)}}, "invalid run binding lifetime"),
                ({"control": control | {"reclaim_after": span(0)}}, "invalid run binding lifetime"),
            ):
                rejected = run_config(provider, action, present | bad)
                assert rejected.returncode != 0 and not rejected.stdout and message in rejected.stderr, rejected
                assert not rig.events
        runtime_dir.rmdir()
        state_dir.rmdir()
        print(json.dumps({"cold_config": name, "report": expected, "device_events": 0}), flush=True)
        print(json.dumps({"skill_dispatch_qualification": name, "allowed_scope": selection,
                          "accepts_other_socket_entries": True,
                          "denied_single_selections": len(wrong), "denied_mixed_batch": True,
                          "device_events": 0}), flush=True)

    for provider, config, message in (
        (RUNTIME, gimbal, "missing field `buses`"),
        (gimbal_provider, fleet, "unknown field `handoff_bound`"),
    ):
        rejected = run_config(provider, "check-config", config)
        assert rejected.returncode != 0 and not rejected.stdout and message in rejected.stderr, rejected


def long_runtime_alias(rig, settings):
    long_directory = rig.directory / ("d" * 112)
    long_directory.mkdir()
    short_directory = rig.directory / "via"
    short_directory.symlink_to(long_directory, target_is_directory=True)
    sockets = {
        name: str(short_directory / Path(path).name)
        for name, path in settings["sockets"].items()
        if name != "observations"
    }
    return settings | {
        "runtime_directory": str(short_directory),
        "sockets": sockets | {"observations": []},
    }


def check_ledger_paths(rig, _notifier):
    cfg = rig.directory / "runtime.json"
    configured = profile(rig, "skill_runtime")
    state = Path(configured["persistent_directory"])
    volatile = Path(configured["runtime_directory"])
    alias = rig.directory / "alias"
    alias.symlink_to(volatile, target_is_directory=True)

    def rejected(values, expected):
        cfg.write_text(json.dumps(values))
        result = subprocess.run([RUNTIME, "serve", "--config", cfg],
                                capture_output=True, text=True, timeout=4)
        assert result.returncode != 0 and not result.stdout and expected in result.stderr, result
        assert not rig.events

    long_address = long_runtime_alias(rig, configured)
    cfg.write_text(json.dumps(long_address))
    cold = subprocess.run([RUNTIME, "check-config", "--config", cfg],
                          capture_output=True, text=True, timeout=4)
    assert cold.returncode == 0 and json.loads(cold.stdout)["control_skill_endpoint_offers"], cold
    rejected(long_address, "path must be shorter than SUN_LEN")
    assert list(Path(long_address["runtime_directory"]).resolve().iterdir()) == []
    assert not Path(long_address["ledger"]).exists()
    print(json.dumps({"overlong_resolved_socket_rejected_before_startup": True,
                      "cold_pathname_valid": True, "device_frames": 0}), flush=True)

    ledger = volatile / "control.sqlite"
    rejected(configured | {"persistent_directory": str(alias), "ledger": str(alias / ledger.name)},
             "persistent directory overlaps")
    assert not ledger.exists()
    ledger.write_bytes(b"retained foreign ledger")
    rejected(configured | {"ledger": str(alias / ledger.name)}, "outside its configured directory")
    assert ledger.read_bytes() == b"retained foreign ledger"
    for suffix in ("", "-wal", "-shm"):
        link = state / f"{ledger.name}{suffix}"
        link.symlink_to(ledger)
        rejected(configured, "regular unaliased files")
        assert link.is_symlink() and ledger.read_bytes() == b"retained foreign ledger"
        link.unlink()
    bus = configured["hardware"]["buses"][0]
    endpoint = bus["endpoint"]
    lock = Path(configured["sockets"]["lock"])
    bus["endpoint"] = str(lock)
    rejected(configured, "device endpoints must be distinct absolute paths")
    assert not lock.exists()
    bus["endpoint"] = endpoint
    configured["control"]["sources"] *= 2
    rejected(configured, "multiple sources use the same UID")
    print(json.dumps({"storage_aliases_rejected_before_io": True}))


def check_binding_configuration(rig, _notifier):
    cfg = rig.directory / "runtime.json"
    settings = profile(rig, "skill_runtime")
    control = settings["control"]
    bad_binding = "incomplete or invalid run binding, permission or timing evidence"
    bad_limits = "joint identity or position limits unqualified"

    def rejected(values, expected):
        cfg.write_text(json.dumps(values))
        result = subprocess.run([RUNTIME, "serve", "--config", cfg],
                                capture_output=True, text=True, timeout=4)
        assert result.returncode == 1 and not result.stdout and expected in result.stderr, result
        assert not Path(settings["ledger"]).exists()

    for invalid in ({"device": control["device"] | {"max_feedback_age": span(1)}},
                    {"device": control["device"] | {"stopped_velocity_rad_per_s": -1.0}}):
        rejected(settings | {"control": control | invalid}, bad_binding)
        assert not rig.events
    rejected(settings | {"version": 1}, "unsupported runtime configuration")
    rejected(settings | {"control": {k: v for k, v in control.items() if k != "device"}}, "missing field")

    motor = settings["hardware"]["buses"][0]["read_groups"][0]["motors"][0]
    motor["control_limits_rad"] = [0.5, -0.5]
    rejected(settings, bad_limits)
    assert not rig.events

    motor["control_limits_rad"] = [-2.0, 2.0]
    rejected(settings, bad_limits)
    assert rig.events and not rig.writes()
    print(json.dumps({"invalid_binding_rejected_before_io": True,
                      "fleet_limits_qualified_after_open": True}))


def policy_selection(rig, notifier):
    cfg = rig.directory / "runtime.json"
    settings = profile(rig, "skill_runtime")
    control = settings["control"]
    plain = deepcopy(settings)
    setup = {"identity": "shared"}
    control["device"]["policy_setup"] = setup
    first = control["modes"][0] | {"tracking": {
        "slots": 1, "period": span(500), "startup_timeout": span(1000), "cycle_budget": span(480),
        "policy": {"uses_setup": True, "layout": ["elbow"], "prefix_joint": "elbow",
                   "submission_budget": span(60)},
    }}
    second = first | {"name": "second", "tracking": first["tracking"] | {
        "slots": 3, "period": {"secs": 0, "nanos": 625_000_123}, "cycle_budget": span(490),
    }}
    command = [RUNTIME, "describe-policy", "--config", cfg, "second"]
    protection = {key: control[key] for key in ("valid_for", "reclaim_after", "max_grant", "protection_budget")}
    protection.update({key: control["device"][key] for key in
                       ("max_feedback_age", "max_sample_span", "adoption_margin",
                        "stopped_velocity_rad_per_s", "stop_confirmation")})
    protection.update({key: second["tracking"][key] for key in ("startup_timeout", "cycle_budget")})
    protection["synchronized_feedback"] = second["synchronized_feedback"]
    for modes, index in (([first, second], 1), ([second, first], 0)):
        control["modes"] = modes
        cfg.write_text(json.dumps(settings))
        result = subprocess.run(command, capture_output=True, text=True, timeout=4, check=True)
        assert json.loads(result.stdout) == {
            "binding": "fixture-binding", "mode_index": index,
            "control_socket": settings["sockets"]["control"],
            "slots": second["tracking"]["slots"], "period": second["tracking"]["period"],
            "protection": protection, "policy_setup": setup,
        }
    changed = deepcopy(settings)
    changed["control"]["protection_budget"] = span(1100)
    cfg.write_text(json.dumps(changed))
    result = subprocess.run(command, capture_output=True, text=True, timeout=4, check=True)
    assert json.loads(result.stdout)["protection"] == protection | {"protection_budget": span(1100)}
    renamed = deepcopy(settings)
    renamed["control"]["identity"] = "renamed-binding"
    renamed["control"]["sources"][0]["uid"] += 1
    renamed["sockets"]["control"] = str(rig.directory / "run" / "renamed.sock")
    cfg.write_text(json.dumps(renamed))
    result = subprocess.run(command, capture_output=True, text=True, timeout=4, check=True)
    selected = json.loads(result.stdout)
    assert selected["protection"] == protection and selected["binding"] == "renamed-binding"
    assert selected["control_socket"] == renamed["sockets"]["control"]
    without_hardware = {key: value for key, value in settings.items() if key != "hardware"}
    hardware = settings["hardware"]
    invalid_profiles = (
        (json.dumps(without_hardware), "missing field `hardware`"),
        (json.dumps(without_hardware | {"fleet": hardware, "gimbal": hardware}), "unknown field `fleet`"),
        (json.dumps(settings | {"hardware": {"endpoint": "/unused"}}), "missing field `buses`"),
        (json.dumps(settings)[:-1] + ', "hardware": ' + json.dumps(hardware) + '}',
         "duplicate field `hardware`"),
    )
    management = [[RUNTIME, action, "--config", cfg] for action in ("status", "drain")]
    management.append([RUNTIME, "revoke-observation", "--config", cfg, "/unused"])
    cold_qualification = [command, [RUNTIME, "check-config", "--config", cfg]]
    qualification = [*cold_qualification, [RUNTIME, "serve", "--config", cfg]]
    for profile_text, error in invalid_profiles:
        cfg.write_text(profile_text)
        for invalid in (*qualification, *management):
            rejected = subprocess.run(invalid, capture_output=True, text=True, timeout=4)
            assert rejected.returncode == 1 and not rejected.stdout and error in rejected.stderr, rejected
    window = deepcopy(settings)
    feedback = window["control"]["device"]
    for budget, sample_span, duration, gap, accepted in (
        (1000, 500, 1, 400, False),
        (1000, 200, 20, 5, False),
        (1000, 200, 750, 250, True),
        (1000, 200, 751, 250, False),
        (250, 5, 20, 18, True),
        (250, 30, 20, 5, False),
        (250, 9, 15, 5, False),
        (250, 10, 10, 5, True),
    ):
        window["control"]["protection_budget"] = span(budget)
        feedback["max_sample_span"] = span(sample_span)
        feedback["stop_confirmation"] = {"minimum_duration": span(duration), "max_sample_gap": span(gap)}
        cfg.write_text(json.dumps(window))
        for action in cold_qualification if accepted else qualification:
            response = subprocess.run(action, capture_output=True, text=True, timeout=4, check=accepted)
            if not accepted:
                assert response.returncode == 1 and not response.stdout, response
                assert "invalid Fleet stop confirmation window" in response.stderr, response
    control["modes"] = [first, second, second]
    cfg.write_text(json.dumps(settings))
    result = subprocess.run(command, capture_output=True, text=True, timeout=4)
    assert result.returncode == 1 and "one Fleet tracking mode" in result.stderr
    assert not rig.events and not Path(settings["ledger"]).exists()
    print(json.dumps({"typed_policy_selection_indices": [1, 0], "duplicate_rejected": True,
                      "selected_grid": {key: second["tracking"][key] for key in ("slots", "period")},
                      "portable_protection": protection, "changed_protection_detected": True,
                      "single_hardware_input_rejected_by_all_actions": True,
                      "control_socket": settings["sockets"]["control"], "device_frames": 0}))

    unused_setup = deepcopy(plain)
    unused_setup["control"]["device"]["policy_setup"] = setup
    unused_by_tracking = deepcopy(unused_setup)
    unused_by_tracking["control"]["modes"][0]["tracking"] = deepcopy(first["tracking"])
    unused_by_tracking["control"]["modes"][0]["tracking"]["policy"]["uses_setup"] = False
    missing_setup = deepcopy(plain)
    missing_setup["control"]["modes"] = [first, second]
    for invalid, message in (
        (unused_setup, "policy_setup has no configured consumer"),
        (unused_by_tracking, "policy_setup has no configured consumer"),
        (missing_setup, "a configured tracking policy requires policy_setup"),
    ):
        cfg.write_text(json.dumps(invalid))
        for action in ("check-config", "serve"):
            result = subprocess.run([RUNTIME, action, "--config", cfg],
                                    capture_output=True, text=True, timeout=4)
            assert result.returncode != 0 and not result.stdout and message in result.stderr, result
            assert "fixture policy factory" not in result.stderr
            assert not rig.events and not Path(settings["ledger"]).exists()
            assert not Path(settings["sockets"]["lock"]).exists()

    wrong_scope = deepcopy(plain)
    mode = wrong_scope["control"]["modes"][0]
    mode["tracking"] = deepcopy(first["tracking"])
    wrong_scope["control"]["device"]["policy_setup"] = fixture_walk_setup(rig.directory, rig.directory / "absent.so")
    mode["tracking"]["policy"] = fixture_policy(rig.directory / "absent.onnx", rig.directory / "absent.json")
    cfg.write_text(json.dumps(wrong_scope))
    accepted = subprocess.run([RUNTIME, "check-config", "--config", cfg],
                              capture_output=True, text=True, timeout=4)
    assert accepted.returncode == 0 and json.loads(accepted.stdout), accepted
    for scope in ("joint", {"teaching": {"period": span(500), "read_budget": span(400)}}):
        mode["scope"] = scope
        cfg.write_text(json.dumps(wrong_scope))
        for action in ("check-config", "serve"):
            result = subprocess.run([RUNTIME, action, "--config", cfg],
                                    capture_output=True, text=True, timeout=4)
            assert result.returncode != 0 and not result.stdout, result
            assert "incomplete or invalid run binding" in result.stderr, result
            assert "fixture policy factory" not in result.stderr and not rig.events
            assert not Path(settings["sockets"]["lock"]).exists()
    print(json.dumps({"walk_scope_rejected_before_policy_setup": ["joint", "teaching"],
                      "fleet_scope_qualified": True, "device_frames": 0}), flush=True)

    cfg.write_text(json.dumps(plain))
    provider = start(rig, notifier, cfg, "Standby")
    provider.terminate()
    _, diagnostics = provider.communicate(timeout=4)
    assert provider.returncode == 0 and "fixture policy factory" not in diagnostics, diagnostics
    assert notifier.recv(512).startswith(b"STOPPING=1")
    rig.reset_pty()
    control["modes"] = [second, first]
    cfg.write_text(json.dumps(settings))
    provider = start(rig, notifier, cfg, "Standby")
    manage(cfg, "status", "Standby")
    assert select.select([provider.stderr], [], [], 1)[0]
    diagnostics = os.read(provider.stderr.fileno(), 4096).decode().splitlines()
    assert diagnostics.count("fixture policy factory") == 1, diagnostics
    assert diagnostics.count("fixture policy setup shared") == 1, diagnostics
    assert diagnostics.count("fixture prepared policy shared") == 2, diagnostics
    assert not rig.writes()
    print(json.dumps({"policy_setup_calls": 1, "prepared_modes": 2, "device_writes": 0,
                      "unused_or_missing_setup_rejected_before_io": True,
                      "discrete_policy_factory_calls": 0}))


def check_startup_deadline(rig, notifier):
    cfg = rig.directory / "runtime.json"
    settings = profile(rig, "skill_runtime")
    for budget, delay in ((130, 130), (130, 200)):
        settings["startup_budget"] = span(budget)
        settings["hardware"]["prepare_delay"] = span(delay)
        cfg.write_text(json.dumps(settings))
        result = subprocess.run([RUNTIME, "serve", "--config", cfg],
                                capture_output=True, text=True, timeout=4)
        assert result.returncode == 1 and not result.stdout, result
        assert "control startup deadline expired" in result.stderr, result
        assert "fixture opener" not in result.stderr and not rig.events
        assert not Path(settings["ledger"]).exists()
    settings["startup_budget"] = span(2200)
    settings["hardware"]["prepare_delay"] = span(700)
    cfg.write_text(json.dumps(settings))
    provider = start(rig, notifier, cfg, "Standby")
    assert select.select([provider.stderr], [], [], 2)[0]
    report = provider.stderr.readline()
    marker = "fixture opener remaining ms="
    assert report.startswith(marker), report
    remaining = int(report.removeprefix(marker))
    assert 0 < remaining <= 1500 and rig.events and not rig.writes(), remaining
    print(json.dumps({"startup_budget_ms": 2200, "preparation_ms": 700,
                      "opener_remaining_ms": remaining, "expired_preparation_writes": 0}))


def ready_notification_commits_startup(rig, notifier):
    cfg = rig.directory / "runtime.json"
    settings = profile(rig, "skill_runtime")
    settings["startup_budget"] = span(1000)
    cfg.write_text(json.dumps(settings))
    provider = start(rig, notifier, cfg, "Standby", preload=STARTUP_READY)
    # The interposer pauses after the actual READY datagram has reached the
    # supervisor. Ordinary admission must still open after the original cutoff.
    manage(cfg, "status", "Standby")
    assert provider.poll() is None and not rig.writes()
    print(json.dumps({"readiness_committed_before_pause": True, "admission_resumed": True}))


def body_startup_profile(rig):
    settings = profile(rig, "independent", "walk")
    settings["control"]["modes"][0]["tracking"] = {
        "slots": 1, "period": span(500), "startup_timeout": span(1000), "cycle_budget": span(450),
        "policy": {"body_source_directory": str(rig.directory)},
    }
    return settings


def binding_remains_available_while_idle(rig, notifier):
    config = rig.directory / "runtime.json"
    settings = profile(rig, "independent")
    control = settings["control"]
    control.update(valid_for=span(1200), reclaim_after=span(1800), observation_readers=2)
    control["modes"][0]["scope"] = "joint"
    endpoints = [rig.directory / "run" / f"observer{i}.sock" for i in range(2)]
    settings["sockets"]["observations"] = [
        dict(path=str(endpoint), uid=os.getuid(), feedback=True, receipts=False,
             capacity=8, check_period=span(10)) for endpoint in endpoints
    ]
    config.write_text(json.dumps(settings))
    provider = start(rig, notifier, config, "Standby")
    owner = subprocess.Popen([rig.binaries / "sdk-call", settings["sockets"]["control"]],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
    rig.clients.append(owner)
    query_mode = {"QueryMode": {"binding": "fixture-binding", "mode": "discrete"}}
    with connect(OPERATOR, endpoints[0]) as existing:
        try:
            assert "Started" in frame(existing)
            time.sleep(1.9)
            assert not rig.writes()
            offered = rig.call(owner, query_mode)["Mode"]["joint_control"]["grant_until"]
            assert 0 < offered["ns"] - time.monotonic_ns() <= 800_000_000
            refused = acquire(1)
            refused["Acquire"]["until"] = deadline(1)
            assert "Denied" in rig.call(owner, refused)
            assert not rig.writes()
            with connect(OPERATOR, endpoints[1]) as joining:
                try:
                    assert "Started" in frame(joining)
                    request = acquire(2)
                    request["Acquire"]["until"] = deadline(.7)
                    grant = rig.call(owner, request)["Granted"]["grant"]
                    hold = submit(1, grant, "HoldAndEnable")
                    hold["Submit"]["until"] = request["Acquire"]["until"]
                    adopted = rig.call(owner, hold)["Submitted"]
                    assert adopted["axes"][0]["adoption"] == "Adopted"
                    assert frame(existing)["Feedback"]["transaction"] == adopted["transaction"]
                    assert frame(joining)["Feedback"]["transaction"] == adopted["transaction"]
                finally:
                    joining.terminate()
            final = await_result(rig, owner, query("Acquire", 2), time.monotonic() + 3)
            assert final["Closed"]["handed_back"]
            assert rig.call(owner, query("Acquire", 2)) == final
            assert "Mode" in rig.call(owner, query_mode)
            assert rig.writes() == [(42, 2048), (40, 1), (40, 0)], rig.writes()
        finally:
            existing.terminate()
    provider.terminate()
    assert provider.wait(timeout=4) == 0
    assert notifier.recv(512).startswith(b"STOPPING=1\n")
    print(json.dumps({"idle_binding_survived_original_window": True,
                      "observer_connections": "existing and new",
                      "finite_grant_handoff": final}), flush=True)


def body_feedback_at_readiness(rig, notifier):
    config = rig.directory / "runtime.json"
    source, published = (rig.directory / name for name in ("body-source", "body-published"))
    settings = body_startup_profile(rig)
    settings["startup_budget"] = span(1800)
    settings["hardware"]["prepare_delay"] = span(700)
    config.write_text(json.dumps(settings))
    command = [RUNTIME, "serve", "--config", config]
    env = service_environment(settings, notifier.getsockname())
    control = Path(settings["sockets"]["control"])

    def launch(value):
        source.write_text(value)
        published.unlink(missing_ok=True)
        rig.server = subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True)
        return rig.server

    for value in ("stale", "wide", "fresh"):
        if value == "fresh":
            # Withdraw the initially valid frame while the device still owes
            # its first reply, before the readiness check can run.
            rig.trigger = lambda _frame, _writes: True
        began = time.monotonic()
        provider = launch(value)
        if value == "fresh":
            assert rig.reached.wait(1.5), "startup did not reach the device"
            try:
                await_file(published, "fresh")
                source.write_text("absent")
                await_file(published, "absent")
            finally:
                rig.done.set()
        stdout, stderr = provider.communicate(timeout=3)
        elapsed = time.monotonic() - began
        assert provider.returncode == 1 and not stdout, (value, stdout, stderr)
        assert "body feedback unavailable at the control startup deadline" in stderr, stderr
        assert 1.65 < elapsed < 2.3, (value, elapsed)
        assert not select.select([notifier], [], [], 0)[0]
        assert not control.exists() and not rig.writes()
        rig.reset_pty()
        print(json.dumps({"body_readiness_rejected": "withdrawn" if value == "fresh" else value,
                          "elapsed_ms": round(elapsed * 1000), "device_writes": 0}), flush=True)

    provider = launch("absent")
    await_file(published, "absent")
    await_file(control)
    peer = subprocess.Popen([rig.binaries / "sdk-call", control], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    rig.clients.append(peer)
    rig.send(peer, {"QueryMode": {"binding": "fixture-binding", "mode": "walk"}})
    assert not select.select([provider.stdout, notifier, peer.stdout], [], [], .05)[0]
    source.write_text("fresh")
    read_ready(provider, config, "Standby", notifier)
    mode = rig.receive(peer)["Mode"]
    assert mode["walk_control"] == {"forward_m_per_s": [-0.4, 0.4],
                                    "lateral_m_per_s": [-0.2, 0.2],
                                    "yaw_rad_per_s": [-0.3, 0.3]}
    provider.terminate()
    assert provider.wait(timeout=4) == 0
    assert notifier.recv(512).startswith(b"STOPPING=1\n")
    rig.crash()
    assert not rig.writes()

    stopping = launch("absent")
    await_file(control)
    stopping.terminate()
    stdout, stderr = stopping.communicate(timeout=1)
    assert stopping.returncode == 0 and not stdout, (stdout, stderr)
    assert notifier.recv(512).startswith(b"STOPPING=1\n")
    assert not control.exists() and not rig.writes()
    rig.reset_pty()

    published.unlink(missing_ok=True)
    source.write_text("absent")
    settlement = start(rig, notifier, config, "Drained", settlement_only=True)
    report = subprocess.run([RUNTIME, "status", "--config", config], capture_output=True,
                            text=True, timeout=4, check=True)
    assert json.loads(report.stdout) == {"binding": "fixture-binding", "state": "Drained",
                                         "body_feedback_available": False}
    manage(config, "drain", "Drained")
    settlement.terminate()
    assert settlement.wait(timeout=4) == 0
    assert notifier.recv(512).startswith(b"STOPPING=1\n") and not rig.writes()
    print(json.dumps({"body_readiness_recovered_before_accept": True,
                      "unavailable_startup_responded_to_stop": True,
                      "settlement_without_body_feedback": True, "device_writes": 0}), flush=True)


def body_feedback_after_startup_report(rig, notifier):
    config = rig.directory / "runtime.json"
    source, published = (rig.directory / name for name in ("body-source", "body-published"))
    settings = body_startup_profile(rig)
    settings["startup_budget"] = span(1200)
    config.write_text(json.dumps(settings))
    control = Path(settings["sockets"]["control"])
    settings_env = service_environment(settings, notifier.getsockname())

    for mode, action, supervise in (("supervised", "serve", True),
                                    ("standalone", "serve", False),
                                    ("embedded", "serve-embedded", False),
                                    ("queued-stop", "serve", True)):
        source.write_text("fresh")
        published.unlink(missing_ok=True)
        env = settings_env.copy()
        if not supervise:
            env.pop("NOTIFY_SOCKET")
        entered_read, entered_write = os.pipe()
        resume_read, resume_write = os.pipe()
        try:
            env.update(LD_PRELOAD=str(STARTUP_READY),
                       FIXTURE_READY_STDOUT_ENTERED_FD=str(entered_write),
                       FIXTURE_READY_STDOUT_RESUME_FD=str(resume_read))
            if mode == "queued-stop":
                env["FIXTURE_READY_PAUSE_STOP_POLL"] = "1"
            provider = subprocess.Popen([RUNTIME, action, "--config", config], env=env,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                        pass_fds=(entered_write, resume_read))
            rig.server = provider
            assert select.select([entered_read], [], [], 1)[0], "startup report was not reached"
            assert os.read(entered_read, 1) == b"W"
            await_file(published, "fresh")
            source.write_text("absent")
            await_file(published, "absent")
            peer = subprocess.Popen([rig.binaries / "sdk-call", control], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            rig.clients.append(peer)
            rig.send(peer, {"QueryMode": {"binding": "fixture-binding", "mode": "walk"}})
            os.write(resume_write, b"R")
            if mode == "queued-stop":
                assert select.select([entered_read], [], [], .5)[0], "startup stop poll was not reached"
                assert os.read(entered_read, 1) == b"S"
                provider.terminate()
                source.write_text("fresh")
                await_file(published, "fresh")
                os.write(resume_write, b"R")
            else:
                assert not select.select([peer.stdout, notifier], [], [], .05)[0]
            stdout, stderr = provider.communicate(timeout=3)
            assert json.loads(stdout)["state"] == "Standby"
            if mode == "queued-stop":
                assert provider.returncode == 0, stderr
                assert notifier.recv(512).startswith(b"STOPPING=1\n")
            else:
                assert provider.returncode == 1 and "body feedback unavailable" in stderr, stderr
            response, _ = peer.communicate(timeout=2)
            assert not response and not select.select([notifier], [], [], 0)[0]
            rig.clients.remove(peer)
            assert not control.exists() and not rig.writes()
            rig.crash()
        finally:
            for fd in entered_read, entered_write, resume_read, resume_write:
                os.close(fd)
        print(json.dumps({"body_withdrawn_during_startup_report": mode,
                          "request_answered": False, "device_writes": 0}), flush=True)


if __name__ == "__main__":
    binaries = Path(sys.argv[1])
    RUNTIME = Path(sys.argv[2]).resolve()
    OPERATOR = Path(sys.argv[3]).resolve()
    STARTUP_READY = Path(sys.argv[4]).resolve()
    GIMBAL = Path(sys.argv[5]).resolve(strict=True)
    for exercise in (run, operation_wait, check_role, retry_handoff_while_storage_is_blocked, recovery,
                     settlement_only_start, settlement_only_with_original_obligation,
                     revoke_observation, check_configuration, check_ledger_paths, check_service_directories,
                     check_binding_configuration, policy_selection, check_startup_deadline,
                     ready_notification_commits_startup, binding_remains_available_while_idle,
                     body_feedback_at_readiness,
                     body_feedback_after_startup_report, failed_readiness_at_standby,
                     failed_readiness_with_original_obligation,
                     stalled_supervisor_with_original_obligation):
        for attempt in range(3):
            try:
                with TemporaryDirectory() as directory, closing(Rig(binaries, directory)) as rig:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notify:
                        notify.bind(str(rig.directory / "notify"))
                        notify.settimeout(5)
                        exercise(rig, notify)
            except IncompleteObservations:
                if attempt == 2:
                    raise
            else:
                break
