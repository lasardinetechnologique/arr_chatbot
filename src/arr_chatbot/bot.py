"""Discord side: one dedicated channel, one thread per conversation."""

from __future__ import annotations

import ast
import asyncio
import io
import json
import logging
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import discord
from discord.ext import tasks

from .agent import Agent, ConfirmationRequest, Conversation, Decision
from .followups import WAIT, FollowUp, FollowUps
from .llm import LLMError
from .tools import ToolImage, ToolsUnavailable

log = logging.getLogger(__name__)

HEALTH_FILE = Path("/tmp/arr-chatbot.healthy")
CONFIRM_TIMEOUT = 600
MESSAGE_LIMIT = 2000
MAX_SESSIONS = 50
MAX_FILES = 10  # per Discord message
WARNING = "⚠️"
USER_MESSAGES = (discord.MessageType.default, discord.MessageType.reply)


def split_message(text: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    """Split on line breaks when possible, closing and reopening code blocks across chunks."""
    chunks: list[str] = []
    current, fence = "", ""

    def flush() -> None:
        nonlocal current
        if current.strip() and current.strip() != fence:
            chunks.append(current.rstrip("\n") + ("\n```" if fence else ""))
        current = f"{fence}\n" if fence else ""

    for line in text.splitlines(keepends=True):
        while line:
            room = limit - len(current) - 4  # 4 = closing fence
            if len(line) <= room:
                current += line
                if line.lstrip().startswith("```"):
                    fence = "" if fence else line.strip()[:20]
                break
            if current and current != f"{fence}\n":
                flush()
                continue
            current += line[:room]
            line = line[room:]
            flush()
    fence = ""  # the model's own closing fence, if any, is already in the text
    flush()
    return chunks


def describe(message: discord.Message) -> tuple[str, list[str]]:
    """Text given to the model for a user message, and the URLs of its images."""
    lines = [f"[{message.author.display_name}] {message.content}".rstrip()]
    images = []
    for a in message.attachments:
        is_image = (a.content_type or "").startswith("image/")
        lines.append(f"({'image' if is_image else 'file'} attached: {a.filename} {a.url})")
        if is_image:
            images.append(a.url)
    return "\n".join(lines), images


def outline(data: Any, depth: int = 0) -> str:
    """JSON data as a readable nested list, with nothing left out except empty values."""
    data = _parsed(data)
    pad = "  " * depth
    if isinstance(data, dict):
        lines = []
        for key, value in data.items():
            value = _parsed(value)
            if value is None or value in ("", [], {}):
                continue
            name = str(key).replace("_", " ")
            if isinstance(value, dict) or (isinstance(value, list) and any(isinstance(v, (dict, list)) for v in value)):
                lines.append(f"{pad}- **{name}**:\n{outline(value, depth + 1)}")
            else:
                lines.append(f"{pad}- **{name}**: {outline(value)}")
        return "\n".join(lines)
    if isinstance(data, list):
        if not any(isinstance(v, (dict, list)) for v in data):
            return ", ".join(outline(v) for v in data)
        return "\n".join(f"{pad}- {outline(v, depth).lstrip().removeprefix('- ')}" for v in data)
    if isinstance(data, bool):
        return "✓" if data else "✗"
    return discord.utils.escape_markdown(str(data))


_FENCE = re.compile(r"```([\w+-]*)[ \t]*\n?(.*?)(?:```|\Z)", re.DOTALL)
_LOOKS_LIKE_DATA = re.compile(r"""[\[{][\s\[{]*(["'])[^"'\n]*\1\s*:""")


def _read_data(text: str, start: int = 0) -> tuple[Any, int]:
    """The JSON (or Python) object or list starting there and its end, or (None, start)."""
    try:
        return json.JSONDecoder().raw_decode(text, start)
    except (ValueError, RecursionError):
        pass
    depth, quote, i = 0, "", start
    while i < len(text):
        c = text[i]
        if quote:
            if c == "\\":
                i += 1
            elif c == quote:
                quote = ""
        elif c == '"' or (c == "'" and text[i - 1] in "[{(,: \n"):
            quote = c
        elif c in "[{":
            depth += 1
        elif c in "]}":
            depth -= 1
            if depth == 0:
                break
        i += 1
    else:
        return None, start
    try:
        return ast.literal_eval(text[start:i + 1]), i + 1
    except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError):
        return None, start


def _is_data(value: Any) -> bool:
    """Not "[1]" nor "[image 1]", which are ordinary text."""
    if isinstance(value, dict):
        return bool(value) and all(isinstance(key, str) for key in value)
    return (isinstance(value, list) and any(isinstance(v, (dict, list, str)) for v in value))


def _parsed(value: Any) -> Any:
    """A parameter can itself be a string of JSON."""
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        data, end = _read_data(value.strip())
        if _is_data(data) and end == len(value.strip()):
            return data
    return value


def _without_syntax(text: str) -> str:
    """For data that cannot be parsed, for example because it is cut."""
    lines = (re.sub(r"""[{}\[\]"]|,\s*$""", "", line).rstrip() for line in text.splitlines())
    return "\n".join(line for line in lines if line.strip(" ,"))


def _convert(text: str, whole: bool = False) -> str:
    """Replace the data found in a text. whole: the text is supposed to be nothing but data."""
    out, position = "", 0
    for attempt, match in enumerate(re.finditer(r"[\[{]", text)):
        if attempt > 500:  # not something a model writes: do not spend seconds on it
            break
        start = match.start()
        if start < position:
            continue
        data, end = _read_data(text, start)
        if not _is_data(data):
            if not (whole or _LOOKS_LIKE_DATA.match(text, start)):
                continue
            end = len(text) if whole else (text.find("\n\n", start) + 1 or len(text) + 1) - 1
            shown = _without_syntax(text[start:end])
            out += text[position:start] + shown
            position = end
            continue
        before, after = text[position:start], text[end:]
        if before.endswith("`") and after.startswith("`"):
            before, end = before[:-1], end + 1
        line = (out + before).rsplit("\n", 1)[-1]
        rest = text[end:].split("\n", 1)[0]
        alone = not line.strip() and not rest.strip(" ,;")
        shown = outline(data) if alone else _line(_facts(data), MESSAGE_LIMIT)
        out += before + (shown or "-")
        position = end
    return out + text[position:]


def without_json(text: str) -> str:
    """Models sometimes copy a tool result as is: show it as plain text instead. Other code blocks are kept."""
    out, position = "", 0
    for match in _FENCE.finditer(text):
        language, body = match[1].lower(), match[2]
        data, end = _read_data(body.strip()) if body.lstrip().startswith(("{", "[")) else (None, 0)
        is_json = language.startswith("json") or (_is_data(data) and end == len(body.strip()))
        out += _convert(text[position:match.start()])
        out += _convert(body, whole=True).rstrip() if is_json else match[0]
        position = match.end()
    return out + _convert(text[position:])


def _readable(answer: str) -> str:
    try:
        return without_json(answer).strip() or "-"
    except Exception:  # cosmetic: the answer matters more
        log.exception("cannot convert the JSON of an answer")
        return answer


def _facts(data: Any, key: str = "") -> list[tuple[str, str]]:
    """Flatten JSON into readable (name, value) pairs, leaving out empty values and hashes."""
    data = _parsed(data)
    if isinstance(data, dict):
        return [fact for k, v in data.items() for fact in _facts(v, str(k))]
    if isinstance(data, list):
        if any(isinstance(v, (dict, list)) for v in data):
            return [fact for v in data for fact in _facts(v, key)]
        values = [text for v in data for _, text in _facts(v, key)]
        return [(key, ", ".join(values))] if values else []
    if data is None or data == "":
        return []
    if isinstance(data, bool):
        return [(key, "✓" if data else "✗")]
    if isinstance(data, (int, float)) and "size" in key.lower() and data >= 1e6:
        return [(key, f"{data / 1e9:.1f} GB")]
    text = " ".join(str(data).split())
    if re.fullmatch(r"[0-9a-fA-F]{32,}", text):
        return []
    if text.startswith("/") and "." in text.rsplit("/", 1)[1]:
        text = text.rsplit("/", 1)[1]  # a file: its name is enough
    return [(key, text)]


def _line(facts: list[tuple[str, str]], limit: int) -> str:
    line = " · ".join(f"{k.replace('_', ' ')}: {discord.utils.escape_markdown(v)}" for k, v in dict.fromkeys(facts))
    return line if len(line) <= limit else f"{line[:limit - 1]}…"


def _details(request: ConfirmationRequest) -> Any:
    try:
        preview = json.loads(request.preview or "null")
    except ValueError:
        return without_json(request.preview or "")
    return preview.get("details", preview) if isinstance(preview, dict) else preview


# Facts of the server's own preview worth showing: they reveal a description that does not match the real target
_KEY_FACTS = re.compile(r"title|name|replace|problem|service|refused|reject", re.IGNORECASE)


def confirmation_embed(requests: list[ConfirmationRequest]) -> discord.Embed:
    """The model's own words, then one line of facts that do not come from it."""
    def plain(text: str, limit: int) -> str:
        text = discord.utils.escape_markdown(" ".join(without_json(text).split()))
        return text if len(text) <= limit else f"{text[:limit - 1]}…"

    room = 3900 // len(requests)
    blocks = []
    for i, request in enumerate(requests, 1):
        number = f"{i}. " if len(requests) > 1 else ""
        args = _facts(request.args)
        facts = args + [f for f in _facts(_details(request)) if f not in args and _KEY_FACTS.search(f[0])]
        lines = [f"**{number}{plain(request.summary, room // 4)}**", plain(request.advice, min(room // 3, 700)),
                 " · ".join(x for x in (f"↳ `{request.tool}`", _line(facts, min(room // 4, 350))) if x)]
        blocks.append("\n".join(line for line in lines if line))
    return discord.Embed(description="\n\n".join(blocks), colour=discord.Colour.orange())


def confirmation_details(requests: list[ConfirmationRequest]) -> str:
    """Everything that is known about the actions, unabridged."""
    parts = []
    for i, request in enumerate(requests, 1):
        parts.append(f"**{i}. {without_json(request.summary)}**\n{outline({'tool': request.tool, 'parameters': request.args})}")
        if (details := _details(request)) is not None:
            parts.append(outline({"preview": details}))
    return "\n\n".join(parts)


class ConfirmView(discord.ui.View):
    """✅ / ❌ buttons, and 🔍 for the full details. Everyone in the channel is an administrator, so anyone may answer."""

    def __init__(self, requests: list[ConfirmationRequest]) -> None:
        super().__init__(timeout=None)  # the timeout is handled by wait_decision
        self.requests = requests
        self.embed = confirmation_embed(requests)
        self._decision: asyncio.Future[Decision] = asyncio.get_running_loop().create_future()

    def resolve(self, decision: Decision) -> bool:
        if self._decision.done():
            return False
        self._decision.set_result(decision)
        self.stop()
        return True

    async def wait_decision(self, timeout: float = CONFIRM_TIMEOUT) -> Decision:
        try:
            return await asyncio.wait_for(asyncio.shield(self._decision), timeout)
        except TimeoutError:
            self.resolve(Decision(False, "nobody answered the confirmation prompt in time"))
            return self._decision.result()

    def closed_embed(self, decision: Decision, who: str = "") -> discord.Embed:
        """Once answered, only the summaries are worth keeping in the thread."""
        embed = discord.Embed(description="\n".join(
            block.split("\n")[0].strip("*") for block in (self.embed.description or "").split("\n\n")))
        embed.colour = discord.Colour.green() if decision.approved else discord.Colour.dark_grey()
        embed.set_footer(text=f"{'✅' if decision.approved else '❌'} {who}".strip())
        return embed

    async def _answer(self, interaction: discord.Interaction, approved: bool) -> None:
        who = interaction.user.display_name
        decision = Decision(approved, f"{'approved' if approved else 'declined'} by {who}")
        if not self.resolve(decision):
            await interaction.response.defer()
            return
        await interaction.response.edit_message(embed=self.closed_embed(decision, who), view=None)

    @discord.ui.button(emoji="✅", style=discord.ButtonStyle.danger)
    async def approve(self, interaction: discord.Interaction, _button: discord.ui.Button) -> None:
        await self._answer(interaction, True)

    @discord.ui.button(emoji="❌", style=discord.ButtonStyle.secondary)
    async def decline(self, interaction: discord.Interaction, _button: discord.ui.Button) -> None:
        await self._answer(interaction, False)

    @discord.ui.button(emoji="🔍", style=discord.ButtonStyle.secondary)
    async def details(self, interaction: discord.Interaction, _button: discord.ui.Button) -> None:
        text = confirmation_details(self.requests)
        if len(text) <= MESSAGE_LIMIT:
            await interaction.response.send_message(text, ephemeral=True)
        else:
            file = discord.File(io.BytesIO(text.encode()), filename="details.md")
            await interaction.response.send_message(file=file, ephemeral=True)


class Session:
    """State of one thread."""

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.waiting = 0
        self.conversation: Conversation | None = None  # None = to be rebuilt from the thread
        self.pending: ConfirmView | None = None


class ThreadUI:
    """What the agent shows in the thread while it works."""

    def __init__(self, thread: discord.Thread, session: Session) -> None:
        self._thread = thread
        self._session = session
        self._status: discord.Message | None = None
        self.images: list[ToolImage] = []
        self._typing: Any = None

    async def start_typing(self) -> None:
        self._typing = self._thread.typing()
        await self._typing.__aenter__()

    async def stop_typing(self) -> bool:
        if self._typing is None:
            return False
        typing, self._typing = self._typing, None
        await typing.__aexit__(None, None, None)
        return True

    async def show(self, images: list[ToolImage]) -> None:
        self.images = images[-MAX_FILES:]

    async def progress(self, tool: str) -> None:
        # Cosmetic: a failure here must not interrupt the work
        try:
            if self._status is None:
                self._status = await self._thread.send(f"-# ⏳ `{tool}`", silent=True)
            else:
                await self._status.edit(content=f"-# ⏳ `{tool}`")
        except discord.HTTPException as e:
            log.warning("cannot update the status message: %s", e)

    async def clear(self) -> None:
        if self._status is not None:
            status, self._status = self._status, None
            try:
                await status.delete()
            except discord.HTTPException as e:
                log.warning("cannot delete the status message: %s", e)

    async def confirm(self, requests: list[ConfirmationRequest]) -> Decision:
        await self.clear()
        was_typing = await self.stop_typing()  # it is the user's turn
        view = ConfirmView(requests)
        # Registered before sending: a message posted meanwhile must cancel the prompt
        self._session.pending = view
        try:
            prompt = await self._thread.send(embed=view.embed, view=view)
            decision = await view.wait_decision()
        finally:
            self._session.pending = None
        if not decision.approved and not decision.detail.startswith("declined"):
            try:
                await prompt.edit(embed=view.closed_embed(decision), view=None)
            except discord.HTTPException as e:
                log.warning("cannot close the confirmation prompt: %s", e)
        if was_typing:
            await self.start_typing()
        return decision


class SilentUI(ThreadUI):
    """For automatic checks: nothing is shown, except confirmation prompts."""

    async def progress(self, tool: str) -> None:
        pass


class ChatBot(discord.Client):
    def __init__(self, agent: Agent, channel_id: int, follow_ups: FollowUps | None = None) -> None:
        intents = discord.Intents(guilds=True, guild_messages=True, message_content=True)
        super().__init__(intents=intents, allowed_mentions=discord.AllowedMentions.none())
        self._agent = agent
        self._channel_id = channel_id
        self._sessions: OrderedDict[int, Session] = OrderedDict()
        self._online = False
        self._follow_ups = follow_ups or FollowUps(None)
        self._checks: dict[int, asyncio.Task[None]] = {}

    async def setup_hook(self) -> None:
        self._heartbeat.start()
        self._run_follow_ups.start()

    async def on_ready(self) -> None:
        self._online = True
        channel = self.get_channel(self._channel_id)
        if channel is None:
            log.error("channel %s not found: check DISCORD_CHANNEL_ID and the bot's access", self._channel_id)
        else:
            log.info("logged in as %s, listening in #%s", self.user, channel)

    async def on_resumed(self) -> None:
        self._online = True

    async def on_disconnect(self) -> None:
        self._online = False

    @tasks.loop(seconds=30)
    async def _heartbeat(self) -> None:
        """Read by the container's health check."""
        if self._online:
            HEALTH_FILE.touch()

    @tasks.loop(seconds=30)
    async def _run_follow_ups(self) -> None:
        if not self._online:
            return
        for follow_up in self._follow_ups.due(time.time()):
            if follow_up.id not in self._checks:
                task = self._checks[follow_up.id] = asyncio.create_task(self._check(follow_up))
                task.add_done_callback(lambda _t, id=follow_up.id: self._checks.pop(id, None))

    async def _check(self, follow_up: FollowUp) -> None:
        try:
            thread = self.get_channel(follow_up.thread_id) or await self.fetch_channel(follow_up.thread_id)
        except (discord.NotFound, discord.Forbidden):
            log.warning("follow-up %d dropped: its thread is gone", follow_up.id)
            self._follow_ups.remove(follow_up.id)
            return
        except discord.HTTPException as e:
            log.warning("follow-up %d: %s", follow_up.id, e)
            return  # tried again at the next tick
        session = self._session(follow_up.thread_id)
        session.waiting += 1
        try:
            async with session.lock:
                if follow_up.id in self._follow_ups.items:  # may have been cancelled meanwhile
                    await self._check_locked(follow_up, thread, session)
        except Exception:
            log.exception("follow-up %d: unexpected error", follow_up.id)
        finally:
            session.waiting -= 1

    async def _check_locked(self, follow_up: FollowUp, thread: discord.Thread, session: Session) -> None:
        ui = SilentUI(thread, session)
        now = time.time()
        last = follow_up.expired(now)
        prompt = follow_up.prompt(now)
        follow_up.postpone(now)
        self._follow_ups.save()
        try:
            # A fresh conversation each time: checks must not pile up in the history of the thread
            answer = await self._agent.run(Conversation(), prompt, [], ui)
        except (LLMError, ToolsUnavailable) as e:
            if not last:
                log.warning("follow-up %d: %s", follow_up.id, e)
                return
            answer = f"{WARNING} {e}\n{follow_up.task}"
        if answer.strip().strip("`*.").startswith(WAIT) and not last:
            log.info("follow-up %d: not ready after %d checks", follow_up.id, follow_up.checks)
            return
        log.info("follow-up %d: finished", follow_up.id)
        self._follow_ups.remove(follow_up.id)
        if session.conversation is not None:  # otherwise it will be rebuilt from the thread, report included
            session.conversation.messages += [
                {"role": "user", "content": f"[Automatic check] {follow_up.task}"},
                {"role": "assistant", "content": answer}]
        await self._post(thread, answer, ui)

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or message.type not in USER_MESSAGES:
            return
        if not message.content.strip() and not message.attachments:
            return
        channel = message.channel
        if channel.id == self._channel_id:
            title = " ".join(message.clean_content.split())[:80] or "💬"
            try:
                thread = await message.create_thread(name=title, auto_archive_duration=1440)
            except discord.HTTPException as e:
                log.error("cannot create a thread: %s", e)
                await message.reply(f"{WARNING} Cannot create a thread here: check the bot's permissions.")
                return
        elif isinstance(channel, discord.Thread) and channel.parent_id == self._channel_id:
            thread = channel
        else:
            return
        await self._handle(message, thread)

    def _session(self, thread_id: int) -> Session:
        session = self._sessions.setdefault(thread_id, Session())
        self._sessions.move_to_end(thread_id)
        if len(self._sessions) > MAX_SESSIONS:
            idle = next((k for k, s in self._sessions.items() if not s.waiting and k != thread_id), None)
            if idle is not None:
                del self._sessions[idle]
        return session

    async def _handle(self, message: discord.Message, thread: discord.Thread) -> None:
        session = self._session(thread.id)
        if session.pending:
            session.pending.resolve(Decision(False, "the user wrote a new message instead of confirming"))
        session.waiting += 1
        try:
            async with session.lock:
                await self._answer(message, thread, session)
        finally:
            session.waiting -= 1

    async def _answer(self, message: discord.Message, thread: discord.Thread, session: Session) -> None:
        ui = ThreadUI(thread, session)
        try:
            await ui.start_typing()
            if session.conversation is None:
                session.conversation = Conversation(await self._rebuild(thread, message))
            text, images = describe(message)
            answer = await self._agent.run(session.conversation, text, images, ui, self._follow_ups.tools(thread.id))
        except (LLMError, ToolsUnavailable) as e:
            log.error("%s", e)
            answer = f"{WARNING} {e}"
        except Exception:
            log.exception("unexpected error")
            answer = f"{WARNING} Unexpected error, see the bot's logs."
        finally:
            await ui.stop_typing()
        await self._post(thread, answer, ui)

    async def _post(self, thread: discord.Thread, answer: str, ui: ThreadUI) -> None:
        await ui.clear()
        for chunk in split_message(_readable(answer)):
            await thread.send(chunk)
        if ui.images:
            try:
                await thread.send(files=[discord.File(io.BytesIO(i.data), filename=i.filename) for i in ui.images])
            except discord.HTTPException as e:
                log.warning("cannot send the images: %s", e)

    async def _rebuild(self, thread: discord.Thread, current: discord.Message) -> list[dict[str, Any]]:
        """Recover the conversation from Discord after a restart (texts only, not the tool results)."""
        if current.id == thread.id:  # the message that has just opened this thread
            return []
        past = [m async for m in thread.history(limit=100, before=current)]
        past.reverse()
        if len(past) < 100 and isinstance(thread.parent, discord.TextChannel):
            try:  # a thread has the ID of the message it was created from, which lives in the parent channel
                past.insert(0, await thread.parent.fetch_message(thread.id))
            except discord.NotFound:
                pass
        messages: list[dict[str, Any]] = []
        for m in past:
            if m.type not in USER_MESSAGES or not (m.content or m.attachments):
                continue
            if m.author == self.user:
                if m.content.startswith((WARNING, "-# ⏳")):
                    continue
                if messages and messages[-1]["role"] == "assistant":
                    messages[-1]["content"] += f"\n{m.content}"
                else:
                    messages.append({"role": "assistant", "content": m.content})
            elif not m.author.bot:
                messages.append({"role": "user", "content": describe(m)[0]})
        return messages
