from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


@dataclass(frozen=True)
class WatchdogDecision:
    action: str
    heartbeat_age_seconds: float
    grace_age_seconds: float


def read_heartbeat(path: Path) -> Optional[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def decide_watchdog_action(
    *,
    now: float,
    worker_started_at: float,
    heartbeat_timestamp: Optional[float],
    grace_started_at: Optional[float],
    no_progress_seconds: float,
    grace_seconds: float,
) -> WatchdogDecision:
    progress_timestamp = (
        float(heartbeat_timestamp)
        if heartbeat_timestamp is not None
        else float(worker_started_at)
    )
    heartbeat_age = max(0.0, float(now) - progress_timestamp)
    grace_age = (
        max(0.0, float(now) - float(grace_started_at))
        if grace_started_at is not None
        else 0.0
    )
    if heartbeat_age < float(no_progress_seconds):
        return WatchdogDecision("healthy", heartbeat_age, grace_age)
    if grace_started_at is None or grace_age < float(grace_seconds):
        return WatchdogDecision("grace", heartbeat_age, grace_age)
    return WatchdogDecision("terminate", heartbeat_age, grace_age)


def write_watchdog_report(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def terminate_process_tree(process: subprocess.Popen[Any], grace_seconds: float) -> None:
    """Terminate the worker and its DataLoader descendants."""

    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        try:
            process.wait(timeout=max(1.0, float(grace_seconds)))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        return
    process.terminate()
    try:
        process.wait(timeout=max(1.0, float(grace_seconds)))
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def supervise_command(
    command: Sequence[str],
    *,
    heartbeat_path: Path,
    report_path: Path,
    heartbeat_required_until_path: Optional[Path] = None,
    cwd: Optional[Path] = None,
    poll_seconds: float = 5.0,
    no_progress_seconds: float = 120.0,
    grace_seconds: float = 30.0,
) -> int:
    """Run one worker and stop it if its atomic heartbeat ceases to advance.

    Restart policy deliberately stays outside this primitive: a caller must
    construct a fresh command that explicitly resumes a complete checkpoint.
    """

    if not command:
        raise ValueError("watchdog command must not be empty")
    if min(float(poll_seconds), float(no_progress_seconds), float(grace_seconds)) <= 0:
        raise ValueError("watchdog timing values must be positive")
    started_at = time.time()
    initial_completion_mtime = (
        heartbeat_required_until_path.stat().st_mtime_ns
        if heartbeat_required_until_path is not None
        and heartbeat_required_until_path.is_file()
        else None
    )
    initial_heartbeat = read_heartbeat(heartbeat_path)
    initial_timestamp = (
        float(initial_heartbeat.get("timestamp", 0.0))
        if initial_heartbeat is not None
        else 0.0
    )
    process = subprocess.Popen(list(command), cwd=str(cwd) if cwd else None)
    grace_started_at: Optional[float] = None
    latest_heartbeat: Optional[dict[str, Any]] = None
    while True:
        return_code = process.poll()
        if return_code is not None:
            return int(return_code)
        now = time.time()
        stage_complete = False
        if (
            heartbeat_required_until_path is not None
            and heartbeat_required_until_path.is_file()
        ):
            completion_mtime = heartbeat_required_until_path.stat().st_mtime_ns
            stage_complete = (
                initial_completion_mtime is None
                or completion_mtime > initial_completion_mtime
            )
        if stage_complete:
            time.sleep(float(poll_seconds))
            continue
        observed = read_heartbeat(heartbeat_path)
        observed_timestamp = (
            float(observed.get("timestamp", 0.0)) if observed is not None else None
        )
        if observed_timestamp is not None and observed_timestamp > initial_timestamp:
            latest_heartbeat = observed
        effective_timestamp = (
            float(latest_heartbeat["timestamp"])
            if latest_heartbeat is not None
            else None
        )
        decision = decide_watchdog_action(
            now=now,
            worker_started_at=started_at,
            heartbeat_timestamp=effective_timestamp,
            grace_started_at=grace_started_at,
            no_progress_seconds=no_progress_seconds,
            grace_seconds=grace_seconds,
        )
        if decision.action == "healthy":
            grace_started_at = None
        elif decision.action == "grace":
            if grace_started_at is None:
                grace_started_at = now
                write_watchdog_report(
                    report_path,
                    {
                        "status": "grace",
                        "worker_pid": process.pid,
                        "command": list(command),
                        "decision": asdict(decision),
                        "last_heartbeat": latest_heartbeat,
                        "timestamp": now,
                    },
                )
        else:
            write_watchdog_report(
                report_path,
                {
                    "status": "terminated",
                    "worker_pid": process.pid,
                    "command": list(command),
                    "decision": asdict(decision),
                    "last_heartbeat": latest_heartbeat,
                    "timestamp": now,
                },
            )
            terminate_process_tree(process, grace_seconds)
            return 124
        time.sleep(float(poll_seconds))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Supervise a Stage A worker via its atomic heartbeat JSON"
    )
    parser.add_argument("--heartbeat-path", type=Path, required=True)
    parser.add_argument("--report-path", type=Path, required=True)
    parser.add_argument("--heartbeat-required-until-path", type=Path)
    parser.add_argument("--cwd", type=Path)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--no-progress-seconds", type=float, default=120.0)
    parser.add_argument("--grace-seconds", type=float, default=30.0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    raise SystemExit(
        supervise_command(
            command,
            heartbeat_path=args.heartbeat_path,
            report_path=args.report_path,
            heartbeat_required_until_path=args.heartbeat_required_until_path,
            cwd=args.cwd,
            poll_seconds=args.poll_seconds,
            no_progress_seconds=args.no_progress_seconds,
            grace_seconds=args.grace_seconds,
        )
    )


if __name__ == "__main__":
    main()
