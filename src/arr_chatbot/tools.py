"""Access to the MCP tools, and the confirmation policy applied to them.

The policy is enforced here, in code: the model never sees the `confirm` parameter, and a
guarded tool only runs once a human has clicked the confirmation button.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx2
from mcp.client.client import Client
from mcp.client.streamable_http import streamable_http_client

RAW_API = "stack_raw_api"
# Tools without a `confirm` parameter on the MCP side that still deserve a human check
EXTRA_GUARDED = {"wizarr_reset_password"}
SUMMARY_PARAM = "user_summary"
MAX_RESULT_CHARS = 30_000
REDACTED = "[redacted]"
_SECRET_KEY = re.compile(r"api_?key|password|passkey|secret|token|cookie", re.IGNORECASE)
_GUARD_NOTE = (" The bot itself asks the user to confirm with a button: call this tool directly, "
               "do not ask for confirmation in text.")


class ToolsUnavailable(Exception):
    pass


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    schema: dict[str, Any]

    @property
    def has_confirm(self) -> bool:
        return "confirm" in self.schema.get("properties", {})

    @property
    def guarded(self) -> bool:
        return self.has_confirm or self.name in EXTRA_GUARDED

    def needs_confirmation(self, args: dict[str, Any]) -> bool:
        if self.name == RAW_API:
            return args.get("method") != "GET"
        return self.guarded

    def can_preview(self, args: dict[str, Any]) -> bool:
        """Whether calling the tool without confirm=true is a dry run on the MCP side."""
        if self.name == RAW_API:
            return args.get("method") == "DELETE"
        return self.has_confirm

    def for_model(self) -> dict[str, Any]:
        schema, description = self.schema, self.description
        if self.guarded:
            props = {k: v for k, v in schema.get("properties", {}).items() if k != "confirm"}
            props[SUMMARY_PARAM] = {
                "type": "string",
                "description": "One sentence shown on the confirmation prompt: exactly what will be done, "
                               "in the user's language. Not needed for read-only calls.",
            }
            schema = {**schema, "properties": props}
            if "required" in schema:
                schema["required"] = [r for r in schema["required"] if r != "confirm"]
            description += _GUARD_NOTE
        return {"type": "function",
                "function": {"name": self.name, "description": description, "parameters": schema}}


def _redact(value: Any) -> Any:
    if isinstance(value, list):
        return [_redact(v) for v in value]
    if not isinstance(value, dict):
        return value
    out = {k: REDACTED if isinstance(v, str) and v and _SECRET_KEY.search(k) else _redact(v)
           for k, v in value.items()}
    # *arr settings are lists of {"name": "apiKey", "value": "..."}
    if isinstance(out.get("name"), str) and _SECRET_KEY.search(out["name"]) and out.get("value"):
        out["value"] = REDACTED
    return out


def redact_json(text: str) -> str:
    """Mask credentials in a raw API response before it reaches the model and Discord."""
    try:
        return json.dumps(_redact(json.loads(text)), ensure_ascii=False, separators=(",", ":"))
    except ValueError:
        return text


def truncate(text: str, limit: int = MAX_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n[truncated: {len(text) - limit} more characters; use a narrower query]"


class Toolbox:
    """MCP client. Each operation opens its own session, so a restart of the MCP server is harmless."""

    def __init__(self, connect: Callable[[], Any]) -> None:
        self._connect = connect

    @classmethod
    def http(cls, url: str, token: str) -> Toolbox:
        return cls(lambda: _HttpSession(url, token))

    async def load(self) -> tuple[list[ToolSpec], str]:
        """Return the available tools and the server's instructions."""
        try:
            async with self._connect() as client:
                specs, cursor = [], None
                while True:
                    page = await client.list_tools(cursor=cursor)
                    specs += [ToolSpec(t.name, t.description or "", t.input_schema) for t in page.tools]
                    if not (cursor := page.next_cursor):
                        return specs, client.instructions or ""
        except Exception as e:
            raise ToolsUnavailable(f"MCP server unavailable: {_root_cause(e)} (check that it is running, "
                                   "MCP_AUTH_TOKEN, and that its MCP_ALLOWED_HOSTS includes the host:port of MCP_URL)") from e

    async def call(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        """Return (ok, text). Never raises: failures are reported to the model as text."""
        if name == RAW_API and REDACTED in json.dumps(args, ensure_ascii=False):
            return False, (f"Refused: the request contains the placeholder {REDACTED}, which would overwrite a "
                           "real credential. Tell the user to make this change in the service's own interface.")
        try:
            async with self._connect() as client:
                result = await client.call_tool(name, args)
        except Exception as e:
            return False, (f"MCP call failed: {_root_cause(e)}. The action may or may not have been applied: "
                           "check the current state before retrying.")
        text = "\n".join(c.text for c in result.content if c.type == "text") or "(empty result)"
        if name == RAW_API:
            text = redact_json(text)
        return not result.is_error, truncate(text)


class _HttpSession:
    def __init__(self, url: str, token: str) -> None:
        self._url, self._token = url, token

    async def __aenter__(self) -> Client:
        # Interactive release searches can take several minutes
        self._http = httpx2.AsyncClient(headers={"Authorization": f"Bearer {self._token}"},
                                        timeout=httpx2.Timeout(300, connect=10))
        await self._http.__aenter__()
        try:
            self._client = Client(streamable_http_client(self._url, http_client=self._http))
            return await self._client.__aenter__()
        except BaseException:
            await self._http.aclose()
            raise

    async def __aexit__(self, *exc: Any) -> None:
        try:
            await self._client.__aexit__(*exc)
        finally:
            await self._http.aclose()


def _root_cause(e: BaseException) -> str:
    while isinstance(e, BaseExceptionGroup):
        e = e.exceptions[0]
    return f"{type(e).__name__}: {str(e)[:300]}"
