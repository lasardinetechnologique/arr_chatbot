"""Configuration, read from environment variables only."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

EFFORTS = ("low", "high", "max")


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Config:
    discord_token: str = field(repr=False)
    channel_id: int
    openrouter_api_key: str = field(repr=False)
    mcp_auth_token: str = field(repr=False)
    mcp_url: str = "http://plex-stack-mcp:8765/mcp"
    model: str = "mistralai/mistral-5-nano"
    reasoning_effort: str = "high"
    timezone: ZoneInfo = ZoneInfo("UTC")
    persona: str = ""  # empty = neutral tone
    guide: str = ""  # which means to prefer, in the words of the owner
    autonomous_tools: frozenset[str] = frozenset({"arr_import_files"})
    data_dir: Path = Path("/data")


def load_config(env: Mapping[str, str] | None = None) -> Config:
    env = os.environ if env is None else env

    def get(name: str, default: str = "") -> str:
        """Read NAME, or the file named by NAME_FILE (Docker secrets)."""
        if value := env.get(name, "").strip():
            return value
        if path := env.get(f"{name}_FILE", "").strip():
            try:
                return Path(path).read_text(encoding="utf-8").strip()
            except OSError as e:
                raise ConfigError(f"{name}_FILE: cannot read {path} ({e.strerror})") from e
        return default

    required = {n: get(n) for n in ("DISCORD_TOKEN", "DISCORD_CHANNEL_ID", "OPENROUTER_API_KEY", "MCP_AUTH_TOKEN")}
    if missing := [n for n, v in required.items() if not v]:
        raise ConfigError(f"missing: {', '.join(missing)}")
    if not required["DISCORD_CHANNEL_ID"].isdigit():
        raise ConfigError("DISCORD_CHANNEL_ID must be the numeric channel ID (Discord developer mode > Copy Channel ID)")

    effort = get("OPENROUTER_REASONING_EFFORT", Config.reasoning_effort).lower()
    if effort not in EFFORTS:
        raise ConfigError(f"OPENROUTER_REASONING_EFFORT must be one of: {', '.join(EFFORTS)}")
    tz_name = get("TZ", "UTC")
    try:
        timezone = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError) as e:
        raise ConfigError(f"TZ: unknown time zone '{tz_name}'") from e

    return Config(
        discord_token=required["DISCORD_TOKEN"],
        channel_id=int(required["DISCORD_CHANNEL_ID"]),
        openrouter_api_key=required["OPENROUTER_API_KEY"],
        # The MCP server accepts several comma-separated keys (for rotation); any one of them works.
        mcp_auth_token=required["MCP_AUTH_TOKEN"].split(",")[0].strip(),
        mcp_url=get("MCP_URL", Config.mcp_url),
        model=get("OPENROUTER_MODEL", Config.model),
        reasoning_effort=effort,
        timezone=timezone,
        persona=get("BOT_PERSONA"),
        guide=get("BOT_GUIDE"),
        autonomous_tools=frozenset(t.strip() for t in get("AUTONOMOUS_TOOLS", ",".join(Config.autonomous_tools)).split(",")
                                   if t.strip() and t.strip().lower() != "none"),
        data_dir=Path(get("DATA_DIR", str(Config.data_dir))),
    )
