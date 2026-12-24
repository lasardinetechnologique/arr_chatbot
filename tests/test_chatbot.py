"""Offline tests: fake model, in-process MCP server, no Discord connection."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import discord
import httpx
import pytest
from mcp.client.client import Client
from mcp.server.mcpserver import Image, MCPServer

from arr_chatbot.agent import Agent, ConfirmationRequest, Conversation, Decision, trim
from arr_chatbot.bot import ChatBot, _readable, ConfirmView, Session, confirmation_details, confirmation_embed, split_message, without_json
from arr_chatbot.config import ConfigError, load_config
from arr_chatbot.followups import LIFETIME, MAX_DELAY, FollowUps
from arr_chatbot.llm import LLMError, OpenRouter
from arr_chatbot.tools import REDACTED, Toolbox, ToolResult, ToolSpec, label

ENV = {"DISCORD_TOKEN": "d", "DISCORD_CHANNEL_ID": "42", "OPENROUTER_API_KEY": "o", "MCP_AUTH_TOKEN": "k1,k2"}


class Stack:
    """Fake plex-stack MCP server recording what is really executed."""

    def __init__(self) -> None:
        self.executed: list[Any] = []
        self.mcp = MCPServer("fake", instructions="Fake stack.")

        @self.mcp.tool()
        async def radarr_lookup(term: str) -> str:
            """Search a movie."""
            self.executed.append(("lookup", term))
            return json.dumps([{"title": term}])

        @self.mcp.tool()
        async def radarr_delete_movie(movie_id: int, confirm: bool = False) -> str:
            """Delete a movie."""
            if not confirm:
                return json.dumps({"dry_run": True, "details": {"title": "Dune"}})
            self.executed.append(("delete", movie_id))
            return json.dumps({"deleted": movie_id})

        @self.mcp.tool(structured_output=False)
        async def view_posters() -> list[Any]:
            """See posters."""
            return ["key=a", Image(data=b"AAA", format="jpeg"), "key=b", Image(data=b"BBB", format="png")]

        @self.mcp.tool()
        async def stack_raw_api(instance: str, method: str, path: str, json_body: Any = None,
                                confirm: bool = False) -> str:
            """Raw call."""
            if method == "DELETE" and not confirm:
                return json.dumps({"dry_run": True})
            self.executed.append((method, path))
            return json.dumps({"apiKey": "s3cret", "fields": [{"name": "password", "value": "hunter2"}], "port": 1})

    def toolbox(self) -> Toolbox:
        return Toolbox(lambda: Client(self.mcp))


class FakeLLM:
    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []

    async def complete(self, messages: list, tools: list, *, allow_tools: bool = True) -> dict:
        self.requests.append(json.loads(json.dumps({"messages": messages, "tools": tools, "allow": allow_tools})))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeUI:
    def __init__(self, approve: bool = True) -> None:
        self.approve = approve
        self.requests: list = []
        self.batches: list[int] = []
        self.steps: list[str] = []
        self.images: list = []

    async def show(self, images: list) -> None:
        self.images = images

    async def progress(self, tool: str) -> None:
        self.steps.append(tool)

    async def confirm(self, requests: list) -> Decision:
        self.batches.append(len(requests))
        self.requests += requests
        return Decision(self.approve, "approved by Alex" if self.approve else "declined by Alex")


def call(name: str, args: Any, id: str = "c1") -> dict:
    return {"id": id, "type": "function", "function": {
        "name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


def calls(*tool_calls: dict) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": list(tool_calls)}


def say(text: str) -> dict:
    return {"role": "assistant", "content": text}


def make_agent(llm: Any, stack: Stack) -> Agent:
    return Agent(llm, stack.toolbox(), ZoneInfo("Europe/Paris"))


# ------------------------------------------------------------------ config

def test_config():
    c = load_config(ENV)
    assert (c.channel_id, c.mcp_auth_token, c.model, c.reasoning_effort) == (
        42, "k1", "mistralai/mistral-5-nano", "high")
    assert "'d'" not in repr(c) and "k1" not in repr(c)


def test_config_from_file(tmp_path):
    (tmp_path / "t").write_text("from-file\n")
    env = {**ENV, "DISCORD_TOKEN": "", "DISCORD_TOKEN_FILE": str(tmp_path / "t")}
    assert load_config(env).discord_token == "from-file"


@pytest.mark.parametrize("change", [{"DISCORD_TOKEN": ""}, {"DISCORD_CHANNEL_ID": "#admin"}, {"TZ": "Mars/Base"},
                                    {"OPENROUTER_REASONING_EFFORT": "huge"}])
def test_config_errors(change):
    with pytest.raises(ConfigError):
        load_config({**ENV, **change})


def test_autonomous_tools_config():
    assert load_config(ENV).autonomous_tools == {"arr_import_files"}
    assert load_config({**ENV, "AUTONOMOUS_TOOLS": "a, b"}).autonomous_tools == {"a", "b"}
    assert not load_config({**ENV, "AUTONOMOUS_TOOLS": "none"}).autonomous_tools


async def test_persona():
    assert load_config(ENV).persona == "" and load_config({**ENV, "BOT_PERSONA": "A cook."}).persona == "A cook."
    for persona in ("A {polite} robot.", ""):
        llm = FakeLLM(say("ok"))
        await Agent(llm, Stack().toolbox(), ZoneInfo("UTC"), persona).run(Conversation(), "hi", [], FakeUI())
        system = llm.requests[0]["messages"][0]["content"]
        assert ("Personality:" in system) is bool(persona) and persona in system


async def test_guide():
    assert load_config(ENV).guide == "" and load_config({**ENV, "BOT_GUIDE": "Seerr first."}).guide == "Seerr first."
    for guide in ("1. {Seerr} 2. Radarr", ""):
        llm = FakeLLM(say("ok"))
        await Agent(llm, Stack().toolbox(), ZoneInfo("UTC"), guide=guide).run(Conversation(), "hi", [], FakeUI())
        system = llm.requests[0]["messages"][0]["content"]
        assert ("Guide of the owner" in system) is bool(guide) and guide in system


# ------------------------------------------------------------------- agent

async def test_tool_round_trip():
    stack, ui = Stack(), FakeUI()
    llm = FakeLLM(calls(call("radarr_lookup", {"term": "Dune"})), say("Trouvé."))
    conv = Conversation()
    assert await make_agent(llm, stack).run(conv, "[Alex] cherche Dune", [], ui) == "Trouvé."
    assert stack.executed == [("lookup", "Dune")] and ui.steps == ["radarr_lookup"] and not ui.requests
    assert [m["role"] for m in conv.messages] == ["user", "assistant", "tool", "assistant"]
    assert "Fake stack." in llm.requests[0]["messages"][0]["content"]


async def test_model_never_sees_confirm():
    llm = FakeLLM(say("ok"))
    await make_agent(llm, Stack()).run(Conversation(), "hi", [], FakeUI())
    tools = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in llm.requests[0]["tools"]}
    assert all("confirm" not in p for p in tools.values())
    assert "user_summary" in tools["radarr_delete_movie"] and "user_summary" not in tools["radarr_lookup"]


@pytest.mark.parametrize("approve", [True, False])
async def test_destructive_tool_needs_a_human(approve):
    stack, ui = Stack(), FakeUI(approve)
    # The model tries to confirm by itself
    llm = FakeLLM(calls(call("radarr_delete_movie", {"movie_id": 7, "confirm": True, "user_summary": "Supprimer Dune", "user_advice": "a"})),
                  say("fini"))
    conv = Conversation()
    await make_agent(llm, stack).run(conv, "supprime Dune", [], ui)
    [request] = ui.requests
    assert request.args == {"movie_id": 7}
    assert request.summary == "Supprimer Dune" and "Dune" in request.preview
    assert stack.executed == ([("delete", 7)] if approve else [])
    assert ("NOT executed" in conv.messages[2]["content"]) is not approve


@pytest.mark.parametrize("method,asks", [("GET", False), ("POST", True), ("PUT", True), ("DELETE", True), ("get", True)])
async def test_raw_api_writes_need_a_human(method, asks):
    stack, ui = Stack(), FakeUI(approve=False)
    llm = FakeLLM(calls(call("stack_raw_api", {"instance": "radarr", "method": method, "path": "/x",
                                              "user_summary": "s", "user_advice": "a"})), say("ok"))
    await make_agent(llm, stack).run(Conversation(), "go", [], ui)
    assert bool(ui.requests) is asks
    assert bool(stack.executed) is not asks


async def test_raw_api_credentials_are_masked_and_never_written_back():
    stack = Stack()
    box = stack.toolbox()
    text = (await box.call("stack_raw_api", {"instance": "r", "method": "GET", "path": "/x"})).text
    assert "s3cret" not in text and "hunter2" not in text and '"port":1' in text
    refused = await box.call("stack_raw_api", {"instance": "r", "method": "PUT", "path": "/x",
                                               "json_body": {"apiKey": REDACTED}})
    assert not refused.ok and stack.executed == [("GET", "/x")]


async def test_bad_calls_are_reported_to_the_model():
    llm = FakeLLM(calls(call("nope", {}), call("radarr_lookup", "{oops", "c2"), call("radarr_lookup", {}, "c3")), say("ok"))
    conv = Conversation()
    await make_agent(llm, Stack()).run(conv, "go", [], FakeUI())
    results = [m for m in conv.messages if m["role"] == "tool"]
    assert [r["tool_call_id"] for r in results] == ["c1", "c2", "c3"]
    assert all(r["content"].startswith("Error") for r in results)


async def test_history_survives_a_model_failure():
    stack, conv = Stack(), Conversation()
    agent = make_agent(FakeLLM(calls(call("radarr_lookup", {"term": "Dune"})), LLMError("down"), say("ok")), stack)
    with pytest.raises(LLMError):
        await agent.run(conv, "one", [], FakeUI())
    assert conv.messages[-1]["role"] == "tool"
    assert await agent.run(conv, "two", [], FakeUI()) == "ok"


async def test_history_stays_valid_when_interrupted():
    class BrokenUI(FakeUI):
        async def confirm(self, requests):
            raise RuntimeError("discord down")

    conv = Conversation()
    llm = FakeLLM(calls(call("radarr_delete_movie", {"movie_id": 1, "user_summary": "s", "user_advice": "a"}), call("radarr_lookup", {"term": "x"}, "c2")))
    with pytest.raises(RuntimeError):
        await make_agent(llm, Stack()).run(conv, "go", [], BrokenUI())
    assert [m.get("tool_call_id") for m in conv.messages[2:]] == ["c1", "c2"]


async def test_step_limit():
    llm = FakeLLM(*[calls(call("radarr_lookup", {"term": "x"})) for _ in range(49)], say("bilan"))
    assert await make_agent(llm, Stack()).run(Conversation(), "go", [], FakeUI()) == "bilan"
    assert [r["allow"] for r in llm.requests] == [True] * 49 + [False]
    assert "No more tools" in llm.requests[-1]["messages"][-1]["content"]


async def test_images_are_only_sent_during_their_turn():
    llm, conv = FakeLLM(say("ok")), Conversation()
    await make_agent(llm, Stack()).run(conv, "poster", ["https://cdn/x.png"], FakeUI())
    assert llm.requests[0]["messages"][1]["content"][1]["image_url"]["url"] == "https://cdn/x.png"
    assert conv.messages[0]["content"] == "poster"


async def test_tool_images_reach_the_model_and_the_user():
    llm = FakeLLM(calls(call("view_posters", {}), call("view_posters", {}, "c2")), say("la 2"))
    ui, conv = FakeUI(), Conversation()
    await make_agent(llm, Stack()).run(conv, "affiches", [], ui)
    first, second = llm.requests[1]["messages"][-2:]
    assert first["content"][0]["text"] == "key=a\n[image 1]\nkey=b\n[image 2]"
    assert first["content"][2]["image_url"]["url"] == "data:image/png;base64,QkJC"
    assert "[image 3]" in second["content"][0]["text"]
    assert [i.filename for i in ui.images] == ["image-1.jpeg", "image-2.png", "image-3.jpeg", "image-4.png"]
    assert conv.messages[2]["content"] == first["content"][0]["text"]  # images are dropped after the turn


async def test_images_are_posted_with_the_answer():
    thread = FakeThread()
    bot = ChatBot(make_agent(FakeLLM(calls(call("view_posters", {})), say("la 2")), Stack()), 42)
    await bot._handle(fake_message("affiches"), thread)
    assert thread.sent[-2] == "la 2" and [f.filename for f in thread.sent[-1]["files"]] == ["image-1.jpeg", "image-2.png"]


def test_raw_calls_are_logged_without_parameters():
    args = {"instance": "radarr", "method": "GET", "path": "/queue?apikey=secret", "json_body": "x"}
    assert label("stack_raw_api", args) == "stack_raw_api GET radarr /queue"
    assert label("arr_queue", {"instance": "radarr"}) == "arr_queue"


def test_trim_cuts_on_a_user_message():
    turn = [{"role": "user", "content": "u" * 100}, calls(call("t", {})), {"role": "tool", "content": "r" * 100}]
    out = trim(turn * 10, limit=2000)
    assert out[0]["role"] == "user" and 0 < len(out) < 30 and len(out) % 3 == 0
    assert trim(turn, limit=10) == turn  # the latest turn is always kept


# --------------------------------------------------------------------- llm

def router(*responses: httpx.Response, seen: list | None = None) -> OpenRouter:
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        return queue.pop(0)

    return OpenRouter("key", "m", "high", transport=httpx.MockTransport(handler), retry_delay=0)


def completion(**message: Any) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": message}]})


async def test_llm_request_and_reasoning_round_trip():
    seen: list = []
    details = [{"type": "reasoning.text", "text": "hmm"}]
    llm = router(completion(content=None, tool_calls=[call("t", {})], reasoning_details=details), seen=seen)
    message = await llm.complete([{"role": "user", "content": "x"}], [{"type": "function"}])
    assert message["reasoning_details"] == details and message["content"] == ""
    assert seen[0]["reasoning"] == {"effort": "high"} and seen[0]["provider"] == {"sort": "price"}


async def test_llm_retries_transient_errors_only():
    ok = completion(content="hi")
    embedded = httpx.Response(200, json={"error": {"code": 502, "message": "bad gateway"}})
    assert (await router(httpx.Response(429), embedded, ok).complete([], []))["content"] == "hi"
    outage = httpx.Response(404, json={"error": {"code": 404, "message": "Provider returned error",
                                                 "metadata": {"provider_name": "Mistral"}}})
    with pytest.raises(LLMError, match="Mistral is currently unavailable"):
        await router(outage, outage, outage).complete([], [])
    with pytest.raises(LLMError, match="no credits"):
        await router(httpx.Response(402, json={"error": {"code": 402, "message": "no credits"}}), ok).complete([], [])


# ----------------------------------------------------------------- discord

@pytest.mark.parametrize("text", ["short", "word " * 1500, "x" * 5000, "a\n```json\n" + "line of code\n" * 400 + "```\nend"])
def test_split_message(text):
    chunks = split_message(text)
    assert all(0 < len(c) <= 2000 for c in chunks)
    assert all(c.count("```") % 2 == 0 for c in chunks)
    assert sum(c.count("line of code") for c in chunks) == text.count("line of code")
    assert sum(c.count("x") for c in chunks) == text.count("x")


def fake_interaction() -> Any:
    edits: list = []

    async def edit_message(**kw: Any) -> None:
        edits.append(kw)

    async def defer() -> None:
        pass

    return SimpleNamespace(user=SimpleNamespace(display_name="Alex"), edits=edits,
                           response=SimpleNamespace(edit_message=edit_message, defer=defer))


REQUEST = ConfirmationRequest("t", {}, "Delete Dune", None)


async def test_confirm_view():
    view = ConfirmView([REQUEST])
    waiter = asyncio.create_task(view.wait_decision())
    first, second = fake_interaction(), fake_interaction()
    await view.approve.callback(first)
    await view.decline.callback(second)  # too late
    assert (await waiter) == Decision(True, "approved by Alex")
    assert first.edits[0]["view"] is None and first.edits[0]["embed"].description == "Delete Dune" and not second.edits


async def test_confirm_view_timeout():
    assert not (await ConfirmView([REQUEST]).wait_decision(timeout=0.01)).approved


def test_confirmation_embed_is_readable():
    request = ConfirmationRequest("arr_import_files", {
        "instance": "radarr", "download_id": "4F23B12168786522357B7AF856F8386534055C63",
        "paths": ["/downloads/movies/Cellule.211.2010.MULTI.mkv"], "mode": "copy"}, "Importer Cell 211 (2009)", json.dumps(
        {"details": {"instance": "radarr", "files": [{"size": 5789992781, "languages": ["French", "Spanish"], "problem": None, "refused_because": ["Not an upgrade"],
         "recognised_as": {"movie_id": 4051, "title": "Cell 211 (2009)", "replaces_existing_file": False}}]}}),
        "Le film manquait. Je te le conseille.")
    assert confirmation_embed([request]).description.split("\n") == [
        "**Importer Cell 211 (2009)**",
        "Le film manquait. Je te le conseille.",
        "↳ `arr_import_files` · instance: radarr · paths: Cellule.211.2010.MULTI.mkv · mode: copy"
        " · refused because: Not an upgrade · title: Cell 211 (2009) · replaces existing file: ✗"]
    assert "4F23B1" in confirmation_details([request])
    batch = confirmation_embed([request, request]).description
    assert "**1. Importer" in batch and "**2. Importer" in batch


@pytest.mark.parametrize("count", [1, 10])
def test_confirmation_embed_fits_discord_limits(count):
    request = ConfirmationRequest("t" * 40, {"ids": list(range(2000))}, "s_" * 900, json.dumps({"details": {"title": "p*" * 9000}}), "a_" * 900)
    assert len(confirmation_embed([request] * count).description) <= 4096
    assert "1999" in confirmation_details([request])


@pytest.mark.parametrize(("text", "expected"), [
    ('Voici :\n```json\n{"title": "Dune", "ok": true, "tags": ["a", "b"], "none": null}\n```\nFin',
     "Voici :\n- **title**: Dune\n- **ok**: ✓\n- **tags**: a, b\nFin"),
    ('[{"title": "Dune", "file": {"size": 3}}, {"title": "Heat"}]',
     "- **title**: Dune\n- **file**:\n  - **size**: 3\n- **title**: Heat"),
    ('Résultat : {"title": "Dune", "id": 3}.', "Résultat : title: Dune · id: 3."),
    ('- {"title": "Dune"}\n- {"title": "Heat"}', "- title: Dune\n- title: Heat"),
    ('> `{"a": 1}` ok', "> a: 1 ok"), ('```json\n{"a":1}\n{"b":2}\n```', "- **a**: 1\n- **b**: 2"),
    ('```json\n{"title": "Dune", "x": [1,\n```', "title: Dune, x: 1"), ('```json\n{"a": 1', "a: 1"),
    ('{"title": "Dune", "x": [\n\nFin', "title: Dune, x:\n\nFin"),
    ("{'title': \"L'été\", 'ok': True}", "- **title**: L'été\n- **ok**: ✓"), ('["a", "b"]', "a, b"),
    ('⚠️ OpenRouter error 400: {"message": "bad"}', "⚠️ OpenRouter error 400: message: bad"),
    ("Dune [2021] {VFF} [lien](https://x/y)", None), ("```bash\ncurl -d '{\"a\": 1}' x\n```", None),
    ("{ {1: {}} }", None), ("```bash\n{ echo a; }\n```", None), ("[1] une note", None), ("[image 1] ici", None), ("{pas du json}", None),
    ("```yaml\nimage: x\n```", None), ("Rien à signaler", None), ("", None)])
def test_json_is_never_shown_raw(text, expected):
    assert without_json(text) == (text if expected is None else expected)


def test_an_answer_is_never_empty():
    assert _readable("```json\n{}\n```") == "-" and _readable(" ok ") == "ok"


def test_confirmation_never_shows_json():
    request = ConfirmationRequest("stack_raw_api", {"body": '{"monitored": true, "ids": [1]}'}, 'Modifier {"a": 1}',
                                  'Dry run: {"x": 1}', 'Avis {"b": 2}')
    for shown in (confirmation_embed([request]).description, confirmation_details([request])):
        assert "monitored" in shown and not set('{}["') & set(shown)


async def test_actions_of_a_step_are_confirmed_together():
    stack, ui = Stack(), FakeUI()
    llm = FakeLLM(calls(*(call("radarr_delete_movie", {"movie_id": i, "user_summary": f"film {i}", "user_advice": "a"}, f"c{i}") for i in range(12)),
                        call("radarr_lookup", {"term": "x"}, "z")), say("ok"))
    conv = Conversation()
    await make_agent(llm, stack).run(conv, "go", [], ui)
    assert ui.batches == [10, 2] and stack.executed == [("delete", i) for i in range(12)] + [("lookup", "x")]
    assert [m["tool_call_id"] for m in conv.messages if m["role"] == "tool"] == [*(f"c{i}" for i in range(12)), "z"]


@pytest.mark.parametrize(("allowed", "flag", "preview", "prompts"), [
    (True, True, '{"details": {"files": [{"replaces_existing_file": false}]}}', 0),
    (True, True, '{"details": {"files": [{"replaces_existing_file": false}, {"replaces_existing_file": true}]}}', 1),
    (True, True, "not json", 1), (True, False, "{}", 1), (True, "yes", "{}", 1), (False, True, "{}", 1)])
async def test_autonomy(allowed, flag, preview, prompts):
    class Box:
        calls: list = []

        async def load(self):
            return [ToolSpec("imp", "d", {"type": "object", "properties": {"confirm": {"type": "boolean"}}})], ""

        async def call(self, name, args, first_image=1):
            self.calls = [*self.calls, args]
            return ToolResult(True, "done" if args.get("confirm") else preview)

    box, ui = Box(), FakeUI()
    llm = FakeLLM(calls(call("imp", {"user_summary": "s", "user_advice": "a", "user_autonomy": flag})), say("ok"))
    agent = Agent(llm, box, ZoneInfo("UTC"), autonomous_tools={"imp"} if allowed else ())
    await agent.run(Conversation(), "go", [], ui)
    assert len(ui.requests) == prompts and box.calls == [{}, {"confirm": True}]
    assert ("user_autonomy" in str(llm.requests[0]["tools"])) is allowed


async def test_autonomous_actions_do_not_wait_for_other_prompts():
    stack = Stack()
    spec_name = "radarr_delete_movie"

    class UI(FakeUI):
        async def confirm(self, requests):
            assert stack.executed == [("delete", 2)]
            raise asyncio.CancelledError

    args = {"user_summary": "s", "user_advice": "a"}
    llm = FakeLLM(calls(call(spec_name, {"movie_id": 1, **args}, "c1"),
                        call(spec_name, {"movie_id": 2, "user_autonomy": True, **args}, "c2")))
    conv = Conversation()
    with pytest.raises(asyncio.CancelledError):
        await Agent(llm, stack.toolbox(), ZoneInfo("UTC"), autonomous_tools={spec_name}).run(conv, "go", [], UI())
    results = {m["tool_call_id"]: m["content"] for m in conv.messages if m["role"] == "tool"}
    assert "unknown" in results["c1"] and "unknown" not in results["c2"]


async def test_summary_is_mandatory():
    stack, ui, conv = Stack(), FakeUI(), Conversation()
    await make_agent(FakeLLM(calls(call("radarr_delete_movie", {"movie_id": 1, "user_summary": "s"})), say("ok")), stack).run(conv, "go", [], ui)
    assert not ui.requests and not stack.executed and "user_advice" in conv.messages[2]["content"]


class FakeThread:
    def __init__(self, id: int = 1) -> None:
        self.id, self.sent = id, []

    def typing(self) -> Any:
        class Ctx:
            async def __aenter__(self): ...
            async def __aexit__(self, *a): ...
        return Ctx()

    async def send(self, content: str | None = None, **kw: Any) -> Any:
        self.sent.append(content if content is not None else kw)

        async def noop(**kw: Any) -> None: ...
        return SimpleNamespace(edit=noop, delete=noop)


def fake_message(text: str, id: int = 1) -> Any:
    return SimpleNamespace(id=id, content=text, attachments=[], author=SimpleNamespace(display_name="Alex", bot=False))


async def test_new_message_cancels_a_pending_confirmation():
    stack = Stack()
    llm = FakeLLM(calls(call("radarr_delete_movie", {"movie_id": 7, "user_summary": "s", "user_advice": "a"})), say("annulé"), say("salut"))
    bot = ChatBot(make_agent(llm, stack), 42)
    thread = FakeThread()
    first = asyncio.create_task(bot._handle(fake_message("supprime"), thread))
    session: Session = bot._session(1)
    async with asyncio.timeout(5):
        while not session.pending:
            await asyncio.sleep(0.01)
        await bot._handle(fake_message("non attends", id=2), thread)
        await first
    assert stack.executed == []
    assert [s for s in thread.sent if isinstance(s, str) and not s.startswith("-#")] == ["annulé", "salut"]


async def test_follow_up_lifecycle(tmp_path, monkeypatch):
    path = tmp_path / "f.json"
    stack = Stack()
    llm = FakeLLM(
        calls(call("bot_follow_up", {"task": "attendre Dune"})), say("je surveille"),
        say("WAIT"), LLMError("down"),
        calls(call("radarr_lookup", {"term": "Dune"})), say("c'est prêt"), say("de rien"))
    thread = FakeThread()
    bot = ChatBot(make_agent(llm, stack), 42, FollowUps(path))
    monkeypatch.setattr(bot, "get_channel", lambda id: thread)
    await bot._handle(fake_message("préviens-moi"), thread)
    thread.sent.clear()

    [item] = FollowUps(path).items.values()  # survives a restart
    assert item.task == "attendre Dune" and item.thread_id == 1
    [live] = bot._follow_ups.items.values()
    assert not bot._follow_ups.due(live.created) and bot._follow_ups.due(live.next_check)

    await bot._check(live)  # not ready
    await bot._check(live)  # model unavailable
    assert thread.sent == [] and bot._follow_ups.items and live.checks == 2
    assert "bot_follow_up" not in str(llm.requests[2]["tools"])  # a check cannot create another one

    await bot._check(live)
    assert thread.sent == ["c'est prêt"] and not bot._follow_ups.items and not FollowUps(path).items
    await bot._handle(fake_message("merci", id=2), thread)
    assert "c'est prêt" in str(llm.requests[-1]["messages"])


async def test_follow_up_last_check_always_reports(monkeypatch):
    follow_ups = FollowUps(None)
    [create, active, cancel] = [t.run for t in follow_ups.tools(1)]
    await create({"task": "a"})
    await create({"task": "b"})
    assert len(json.loads(await active({}))) == 2
    assert await cancel({"follow_up_id": 2}) == "Cancelled." and (await cancel({"follow_up_id": 2})).startswith("Error")
    item = follow_ups.items[1]
    for _ in range(20):
        item.postpone(0)
    assert item.next_check == MAX_DELAY
    item.created -= LIFETIME
    thread = FakeThread()
    llm = FakeLLM(say("toujours rien après 7 jours"))
    bot = ChatBot(make_agent(llm, Stack()), 42, follow_ups)
    monkeypatch.setattr(bot, "get_channel", lambda id: thread)
    await bot._check(item)
    assert "last check" in llm.requests[0]["messages"][1]["content"]
    assert thread.sent == ["toujours rien après 7 jours"] and not follow_ups.items


def test_unreadable_follow_ups_do_not_prevent_startup(tmp_path):
    (tmp_path / "f.json").write_text("{broken")
    assert FollowUps(tmp_path / "f.json").items == {}
    assert FollowUps(tmp_path / "missing" / "f.json").save() is False


async def test_errors_are_shown():
    bot = ChatBot(make_agent(FakeLLM(LLMError("no credits")), Stack()), 42)
    thread = FakeThread()
    await bot._handle(fake_message("hi"), thread)
    assert thread.sent == ["⚠️ no credits"]


async def test_other_channels_and_bots_are_ignored():
    bot = ChatBot(None, 42)
    human, robot = SimpleNamespace(bot=False), SimpleNamespace(bot=True)
    for author, channel in ((human, 43), (robot, 42)):
        # Would fail on the missing create_thread / agent if it were handled
        await bot.on_message(SimpleNamespace(author=author, type=discord.MessageType.default, content="x",
                                             attachments=[], channel=SimpleNamespace(id=channel)))


async def test_rebuild_after_restart():
    bot = ChatBot(None, 42)
    bot._connection.user = me = SimpleNamespace(bot=True)
    alex = SimpleNamespace(display_name="Alex", bot=False)

    def msg(author, content, type=discord.MessageType.default):
        return SimpleNamespace(author=author, content=content, attachments=[], type=type)

    past = [msg(alex, "", discord.MessageType.thread_starter_message), msg(me, "part 1"), msg(me, "part 2"),
            msg(me, "⚠️ error"), msg(alex, "next")]

    class Thread:
        id, parent = 1, None

        async def history(self, **kw):
            for m in reversed(past):
                yield m

    assert await bot._rebuild(Thread(), SimpleNamespace(id=9)) == [
        {"role": "assistant", "content": "part 1\npart 2"}, {"role": "user", "content": "[Alex] next"}]


async def test_startup_wiring(monkeypatch, tmp_path):
    """The bot is assembled from the configuration as in production, up to the connection to Discord."""
    from arr_chatbot import main

    started = []

    async def start(bot, token):
        started.append((token, bot._agent._autonomous, "A cook." in bot._agent._persona, "Seerr first." in bot._agent._guide))

    monkeypatch.setattr(ChatBot, "start", start)
    await main.run(load_config({**ENV, "BOT_PERSONA": "A cook.", "BOT_GUIDE": "Seerr first.", "DATA_DIR": str(tmp_path)}))
    assert started == [(ENV["DISCORD_TOKEN"], {"arr_import_files"}, True, True)]


async def test_old_results_are_condensed():
    llm = FakeLLM({**calls(call("radarr_lookup", {"term": "x" * 9000})), "reasoning_details": [1]}, say("ok"), say("ok"))
    conv, agent = Conversation(), make_agent(llm, Stack())
    await agent.run(conv, "one", [], FakeUI())
    assert "reasoning_details" in str(llm.requests[1]["messages"])  # needed within the turn
    conv.messages[2]["content"] = "y" * 9000
    await agent.run(conv, "two", [], FakeUI())
    last = llm.requests[-1]["messages"]
    assert "reasoning_details" not in str(last) and len(last[3]["content"]) < 2200 and "shortened" in last[3]["content"]


async def test_tools_are_loaded_by_category():
    class Box:
        calls: list = []

        async def load(self):
            names = ["stack_query", *(f"plex_t{i}" for i in range(20)), *(f"qbit_t{i}" for i in range(10))]
            return [ToolSpec(n, "d", {"type": "object", "properties": {}}) for n in names], ""

        async def call(self, name, args, first_image=1):
            self.calls = [*self.calls, name]
            return ToolResult(True, "ok")

    box, conv = Box(), Conversation()
    llm = FakeLLM(calls(call("bot_load_tools", {"categories": ["plex", "nope"]})), calls(call("plex_t1", {})),
                  calls(call("qbit_t2", {})), say("ok"), say("again"))
    agent = Agent(llm, box, ZoneInfo("UTC"))
    await agent.run(conv, "go", [], FakeUI())
    await agent.run(conv, "again", [], FakeUI())
    sent = [[t["function"]["name"] for t in r["tools"]] for r in llm.requests]
    assert sent[0] == ["stack_query", "bot_load_tools"] and "qbit_t9" in str(llm.requests[0]["tools"])
    assert sent[1] == sent[0] + [f"plex_t{i}" for i in range(20)]  # appended: the cached beginning does not move
    assert sent[3] == sent[4] == sent[1] + [f"qbit_t{i}" for i in range(10)]  # kept for the next messages
    assert box.calls == ["plex_t1", "qbit_t2"] and "Unknown: nope" in conv.messages[2]["content"]
