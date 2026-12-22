"""Follow-ups: tasks to finish later by themselves, once something slow (a download...) is over.

The model creates them with a tool. The bot then runs the task again at growing intervals, silently,
until the model reports that it is finished.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .tools import LocalTool, ToolSpec

log = logging.getLogger(__name__)

FIRST_DELAY = 5 * 60
MAX_DELAY = 60 * 60
LIFETIME = 7 * 24 * 3600
MAX_ACTIVE = 50
WAIT = "WAIT"

CHECK_PROMPT = """\
[Automatic check, not a user message] You had planned this follow-up:
<task>
{task}
</task>
Look at the current state with your tools.
- If what the task is waiting for has not happened yet, do nothing at all and answer exactly: {wait}
- If it has happened, first make sure that the result is really what was asked for, then finish the task and answer
  with a short report for the administrators, in the language of the task. An earlier check may have been
  interrupted: do not repeat what is already done, such as a comment already posted.
  A verification tool that is unavailable or not configured is not a failure, even if the task asks for it: what the
  services report themselves about the new file (audio languages, quality...) is then enough proof.
- If it clearly failed and will not happen by itself, publish nothing: explain the problem to the administrators.{last}"""

LAST_CHECK = f"\n- This is the last check: do not answer {WAIT}, tell the administrators where things stand."


@dataclass
class FollowUp:
    id: int
    thread_id: int
    task: str
    created: float
    next_check: float
    checks: int = 0

    def expired(self, now: float) -> bool:
        return now - self.created >= LIFETIME

    def prompt(self, now: float) -> str:
        return CHECK_PROMPT.format(task=self.task, wait=WAIT, last=LAST_CHECK if self.expired(now) else "")

    def postpone(self, now: float) -> None:
        self.next_check = now + min(FIRST_DELAY * 1.5 ** self.checks, MAX_DELAY)
        self.checks += 1


class FollowUps:
    """The active follow-ups, saved to a file so that they survive a restart."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self.items: dict[int, FollowUp] = {}
        self._last_id = 0
        if path is None:
            return
        try:
            self.items = {f["id"]: FollowUp(**f) for f in json.loads(path.read_text(encoding="utf-8"))}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError) as e:
            log.error("cannot read %s, starting without follow-ups: %s", path, e)
        self._last_id = max(self.items, default=0)

    def save(self) -> bool:
        if self._path is None:
            return False
        try:
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps([asdict(f) for f in self.items.values()], ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._path)
            return True
        except OSError as e:
            log.warning("follow-ups will be lost on restart, cannot write %s: %s", self._path, e.strerror)
            return False

    def remove(self, id: int) -> bool:
        if self.items.pop(id, None) is None:
            return False
        self.save()
        return True

    def due(self, now: float) -> list[FollowUp]:
        return [f for f in self.items.values() if f.next_check <= now]

    def tools(self, thread_id: int) -> list[LocalTool]:
        """The tools given to the model in a conversation."""

        async def create(args: dict[str, Any]) -> str:
            task = str(args.get("task") or "").strip()
            if not task:
                return "Error: 'task' is required."
            if len(self.items) >= MAX_ACTIVE:
                return f"Error: already {MAX_ACTIVE} active follow-ups, cancel some first."
            now = time.time()
            self._last_id += 1
            self.items[self._last_id] = FollowUp(self._last_id, thread_id, task, now, now + FIRST_DELAY)
            saved = self.save()
            log.info("follow-up %d created", self._last_id)
            return json.dumps({"follow_up_id": self._last_id, "first_check": "in 5 minutes, then less and less often",
                               "given_up_after": "7 days", "survives_a_restart_of_the_bot": saved})

        async def active(_args: dict[str, Any]) -> str:
            return json.dumps([{"follow_up_id": f.id, "task": f.task, "checks_done": f.checks,
                                "next_check_in_minutes": max(0, round((f.next_check - time.time()) / 60))}
                               for f in self.items.values()], ensure_ascii=False)

        async def cancel(args: dict[str, Any]) -> str:
            id = args.get("follow_up_id")
            return "Cancelled." if isinstance(id, int) and self.remove(id) else f"Error: no follow-up {id}."

        return [
            LocalTool(ToolSpec("bot_follow_up", (
                "Finish a task later, by yourself, when something slow is over (a download, an import...). You will be "
                "woken up regularly to check, silently, until it is done; the administrators then get your report here."),
                {"type": "object", "required": ["task"], "properties": {"task": {"type": "string", "description": (
                    "Complete instructions to yourself, in the user's language: you will remember nothing else. What to "
                    "wait for and how to check it, what must be true of the result, then what to do. Include every "
                    "title, instance and ID needed (movie, series, episodes, issue...).")}}}), create),
            LocalTool(ToolSpec("bot_follow_ups", "List the active follow-ups.",
                               {"type": "object", "properties": {}}), active),
            LocalTool(ToolSpec("bot_cancel_follow_up", "Cancel a follow-up.",
                               {"type": "object", "required": ["follow_up_id"],
                                "properties": {"follow_up_id": {"type": "integer"}}}), cancel),
        ]
