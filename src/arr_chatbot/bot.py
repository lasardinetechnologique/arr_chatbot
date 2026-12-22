"""Discord side: one dedicated channel, one thread per conversation."""

from __future__ import annotations

import asyncio
import io
import json
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any

import discord
from discord.ext import tasks

from .agent import Agent, ConfirmationRequest, Conversation, Decision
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


def confirmation_view(request: ConfirmationRequest) -> tuple[discord.Embed, str | None]:
    """The embed describing the action, and the full text when it had to be shortened."""
    def shorten(text: str) -> str:
        text = text.replace("```", "'''")
        return text if len(text) <= 1500 else f"{text[:1500]}…"

    args = json.dumps(request.args, ensure_ascii=False, indent=2)
    preview = request.preview or ""
    try:
        parsed = json.loads(preview)
        preview = json.dumps(parsed.get("details", parsed), ensure_ascii=False, indent=2)
    except (ValueError, AttributeError):
        pass
    blocks = [f"**{discord.utils.escape_markdown(request.summary[:500])}**"] if request.summary else []
    blocks += [f"`{request.tool}`", f"```json\n{shorten(args)}\n```"]
    if preview:
        blocks.append(f"```json\n{shorten(preview)}\n```")
    full = f"{args}\n\n{preview}" if len(args) > 1500 or len(preview) > 1500 else None
    return discord.Embed(description="\n".join(blocks), colour=discord.Colour.orange()), full


class ConfirmView(discord.ui.View):
    """✅ / ❌ buttons. Everyone in the channel is an administrator, so anyone may answer."""

    def __init__(self, embed: discord.Embed) -> None:
        super().__init__(timeout=None)  # the timeout is handled by wait_decision
        self.embed = embed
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
        embed = self.embed.copy()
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

    async def confirm(self, request: ConfirmationRequest) -> Decision:
        await self.clear()
        embed, full = confirmation_view(request)
        view = ConfirmView(embed)
        extra: dict[str, Any] = {}
        if full:
            extra["file"] = discord.File(io.BytesIO(full.encode()), filename="action.json")
        # Registered before sending: a message posted meanwhile must cancel the prompt
        self._session.pending = view
        try:
            prompt = await self._thread.send(embed=embed, view=view, **extra)
            decision = await view.wait_decision()
        finally:
            self._session.pending = None
        if not decision.approved and not decision.detail.startswith("declined"):
            try:
                await prompt.edit(embed=view.closed_embed(decision), view=None)
            except discord.HTTPException as e:
                log.warning("cannot close the confirmation prompt: %s", e)
        return decision


class ChatBot(discord.Client):
    def __init__(self, agent: Agent, channel_id: int) -> None:
        intents = discord.Intents(guilds=True, guild_messages=True, message_content=True)
        super().__init__(intents=intents, allowed_mentions=discord.AllowedMentions.none())
        self._agent = agent
        self._channel_id = channel_id
        self._sessions: OrderedDict[int, Session] = OrderedDict()
        self._online = False

    async def setup_hook(self) -> None:
        self._heartbeat.start()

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
            async with thread.typing():
                if session.conversation is None:
                    session.conversation = Conversation(await self._rebuild(thread, message))
                text, images = describe(message)
                answer = await self._agent.run(session.conversation, text, images, ui)
        except (LLMError, ToolsUnavailable) as e:
            log.error("%s", e)
            answer = f"{WARNING} {e}"
        except Exception:
            log.exception("unexpected error")
            answer = f"{WARNING} Unexpected error, see the bot's logs."
        await ui.clear()
        for chunk in split_message(answer):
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
