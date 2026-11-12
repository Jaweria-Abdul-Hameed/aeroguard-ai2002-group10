"""Deterministic helper for the AeroGuard task queue (``tasklist.md``).

Agents use this script instead of editing task markers by hand, so task selection,
status changes, the progress counter and log entries are always consistent.
Standard library only, so it also works before the project venv exists.

Usage (from the repository root):
    python scripts/tasks.py next              # print the next eligible task id + title
    python scripts/tasks.py show T007         # print the full section of a task
    python scripts/tasks.py status            # one line per task
    python scripts/tasks.py done T007 --note "RMSE 13.2 on test_last"
    python scripts/tasks.py block T007 --note "LightGBM import fails on Python 3.14"
    python scripts/tasks.py reopen T007 --note "audit T017a: verify output differs"

Exit codes for ``next``: 0 = a task is printed (or ALL DONE), 2 = STALLED (nothing eligible).
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKLIST = ROOT / "tasklist.md"
AGENT_LOG = ROOT / "docs" / "AGENT_LOG.md"
MAX_ATTEMPTS = 2  # a task blocked this many times is not retried automatically

HEADING_RE = re.compile(r"^### \[(?P<mark>[ x!])\] (?P<id>T\d{3}[a-z]?) · (?P<title>.+)$")
SECTION_END_RE = re.compile(r"^(### |# |---\s*$)")
ATTEMPT_RE = re.compile(r"BLOCKED \(attempt (\d+)\)")


@dataclass
class Task:
    """One task section of tasklist.md."""

    task_id: str
    title: str
    mark: str
    owner: str
    deps: list[str]
    start: int  # line index of the heading
    end: int  # line index one past the section's last line
    note: str

    @property
    def attempts(self) -> int:
        """Number of recorded blocked attempts."""
        found = ATTEMPT_RE.findall(self.note)
        return max((int(n) for n in found), default=0)


def _read_lines() -> list[str]:
    """Read all lines from ``tasklist.md``."""
    return TASKLIST.read_text(encoding="utf-8").splitlines()


def _write_lines(lines: list[str]) -> None:
    """Write lines back to ``tasklist.md`` with trailing newline."""
    TASKLIST.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_tasks(lines: list[str]) -> list[Task]:
    """Parse every task section in file order."""
    tasks: list[Task] = []
    for i, line in enumerate(lines):
        match = HEADING_RE.match(line)
        if not match:
            continue
        end = i + 1
        while end < len(lines) and not SECTION_END_RE.match(lines[end]):
            end += 1
        body = "\n".join(lines[i:end])
        owner_m = re.search(r"\*\*Owner:\*\* (\w+)", body)
        deps_m = re.search(r"\*\*Depends on:\*\* ([^·\n]*)", body)
        note_m = re.search(r"\*\*Completion note:\*\*(.*)", body)
        tasks.append(
            Task(
                task_id=match["id"],
                title=match["title"].strip(),
                mark=match["mark"],
                owner=owner_m.group(1) if owner_m else "UNKNOWN",
                deps=re.findall(r"T\d{3}[a-z]?", deps_m.group(1)) if deps_m else [],
                start=i,
                end=end,
                note=note_m.group(1).strip() if note_m else "",
            )
        )
    return tasks


def _find(tasks: list[Task], task_id: str) -> Task:
    """Locate a parsed task by its ID or exit with an error."""
    for task in tasks:
        if task.task_id == task_id:
            return task
    sys.exit(f"ERROR: task {task_id} not found in tasklist.md")


def next_task(tasks: list[Task]) -> tuple[int, str]:
    """Return (exit_code, message) describing the next eligible task."""
    done = {t.task_id for t in tasks if t.mark == "x"}
    unfinished = [t for t in tasks if t.mark != "x"]
    if not unfinished:
        return 0, "ALL DONE"
    for task in unfinished:
        if task.owner != "AGENT":
            continue
        if task.mark == "!" and task.attempts >= MAX_ATTEMPTS:
            continue
        if all(dep in done for dep in task.deps):
            retry = f" (retry after {task.attempts} blocked attempt(s))" if task.mark == "!" else ""
            return 0, f"NEXT {task.task_id} | {task.title}{retry}"
    blocked = ", ".join(f"{t.task_id}[{t.mark}]" for t in unfinished[:5])
    return 2, f"STALLED: no eligible AGENT task. First unfinished: {blocked}"


def _set_progress(lines: list[str], tasks: list[Task]) -> None:
    """Update the progress summary counter in ``tasklist.md``."""
    done = sum(1 for t in tasks if t.mark == "x")
    for i, line in enumerate(lines):
        if line.startswith("**Progress:"):
            lines[i] = re.sub(
                r"\*\*Progress: \d+ / \d+ done\*\*",
                f"**Progress: {done} / {len(tasks)} done**",
                line,
            )
            return


def _set_note(lines: list[str], task: Task, text: str) -> None:
    """Update the completion note field for a task section."""
    for i in range(task.start, task.end):
        if "**Completion note:**" in lines[i]:
            prefix = lines[i].split("**Completion note:**")[0]
            lines[i] = f"{prefix}**Completion note:** {text}"
            return
    sys.exit(f"ERROR: no Completion note line in {task.task_id}")


def _set_mark(lines: list[str], task: Task, mark: str) -> None:
    """Update the status checkbox marker on a task heading line."""
    lines[task.start] = re.sub(r"^### \[[ x!]\]", f"### [{mark}]", lines[task.start])
    task.mark = mark


def _append_log(task: Task, status: str, note: str) -> None:
    """Append a task status entry to ``docs/AGENT_LOG.md``."""
    today = dt.date.today().strftime("%d %b %Y")
    entry = (
        f"\n## {today} · {task.task_id} · {task.title} · {status}\n"
        f"- Summary: {note}\n"
        f"- Build report: docs/runs/{task.task_id}_build.md\n"
        f"- Verification report: docs/runs/{task.task_id}_verify.md\n"
    )
    with AGENT_LOG.open("a", encoding="utf-8") as handle:
        handle.write(entry)


def change_status(task_id: str, action: str, note: str) -> str:
    """Apply done / block / reopen to a task and return a confirmation line."""
    lines = _read_lines()
    tasks = parse_tasks(lines)
    task = _find(tasks, task_id)
    today = dt.date.today().strftime("%d %b %Y")
    if action == "done":
        _set_mark(lines, task, "x")
        for i in range(task.start, task.end):
            lines[i] = lines[i].replace("- [ ] ", "- [x] ", 1) if "- [ ] " in lines[i] else lines[i]
        _set_note(lines, task, f"{today} — {note}")
        status = "DONE"
    elif action == "block":
        attempt = task.attempts + 1
        _set_mark(lines, task, "!")
        _set_note(lines, task, f"BLOCKED (attempt {attempt}) {today} — {note}")
        status = f"BLOCKED (attempt {attempt})"
    elif action == "reopen":
        _set_mark(lines, task, " ")
        for i in range(task.start, task.end):
            lines[i] = lines[i].replace("- [x] ", "- [ ] ")
        _set_note(lines, task, f"REOPENED {today} — {note}")
        status = "REOPENED"
    else:  # pragma: no cover - argparse restricts choices
        sys.exit(f"ERROR: unknown action {action}")
    _set_progress(lines, tasks)
    _write_lines(lines)
    _append_log(task, status, note)
    return f"{task.task_id} -> {status}"


def main() -> int:
    """Command-line entry point."""
    # Windows consoles default to cp1252; task titles contain Unicode (→, ·, —).
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("next")
    sub.add_parser("status")
    show = sub.add_parser("show")
    show.add_argument("task_id")
    for name in ("done", "block", "reopen"):
        cmd = sub.add_parser(name)
        cmd.add_argument("task_id")
        cmd.add_argument("--note", required=True)
    args = parser.parse_args()

    lines = _read_lines()
    tasks = parse_tasks(lines)
    if args.command == "next":
        code, message = next_task(tasks)
        print(message)
        return code
    if args.command == "status":
        for t in tasks:
            deps = ",".join(t.deps) or "-"
            print(f"[{t.mark}] {t.task_id:6} {t.owner:6} deps={deps:20} {t.title}")
        return 0
    if args.command == "show":
        task = _find(tasks, args.task_id)
        print("\n".join(lines[task.start : task.end]))
        return 0
    print(change_status(args.task_id, args.command, args.note))
    return 0


if __name__ == "__main__":
    sys.exit(main())
