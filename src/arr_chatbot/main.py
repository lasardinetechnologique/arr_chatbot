"""Entry point."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time

import discord

from .agent import Agent
from .bot import HEALTH_FILE, ChatBot
from .config import Config, ConfigError, load_config
from .followups import FollowUps
from .llm import LLMError, OpenRouter
from .tools import Toolbox, ToolsUnavailable

HEALTH_MAX_AGE = 120


async def check(config: Config) -> bool:
    """Check the MCP server and the OpenRouter key."""
    ok = True
    try:
        specs, _ = await Toolbox.http(config.mcp_url, config.mcp_auth_token).load()
        print(f"MCP: ok, {len(specs)} tools ({sum(s.guarded for s in specs)} with confirmation)")
    except ToolsUnavailable as e:
        ok = False
        print(f"MCP: FAILED, {e}")
    llm = OpenRouter(config.openrouter_api_key, config.model, config.reasoning_effort)
    try:
        await llm.check_key()
        print(f"OpenRouter: ok, model {config.model} ({config.reasoning_effort})")
    except LLMError as e:
        ok = False
        print(f"OpenRouter: FAILED, {e}")
    finally:
        await llm.aclose()
    return ok


async def run(config: Config) -> None:
    llm = OpenRouter(config.openrouter_api_key, config.model, config.reasoning_effort)
    agent = Agent(llm, Toolbox.http(config.mcp_url, config.mcp_auth_token), config.timezone, autonomous_tools=config.autonomous_tools,
                  config.persona)
    try:
        async with ChatBot(agent, config.channel_id, FollowUps(config.data_dir / "followups.json")) as bot:
            await bot.start(config.discord_token)
    finally:
        await llm.aclose()


def healthy() -> bool:
    try:
        return time.time() - HEALTH_FILE.stat().st_mtime < HEALTH_MAX_AGE
    except OSError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Discord chatbot for a Plex stack")
    parser.add_argument("--check", action="store_true", help="check the MCP server and the OpenRouter key, then exit")
    parser.add_argument("--healthcheck", action="store_true", help="container health check")
    args = parser.parse_args()
    if args.healthcheck:
        sys.exit(0 if healthy() else 1)
    try:
        config = load_config()
    except ConfigError as e:
        sys.exit(f"[arr-chatbot] invalid configuration: {e}")
    if args.check:
        sys.exit(0 if asyncio.run(check(config)) else 1)

    discord.utils.setup_logging(level=logging.INFO)
    for name in ("httpx", "httpx2", "mcp"):
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        asyncio.run(run(config))
    except KeyboardInterrupt:
        pass
    except discord.LoginFailure:
        sys.exit("[arr-chatbot] Discord rejected DISCORD_TOKEN")
    except discord.PrivilegedIntentsRequired:
        sys.exit("[arr-chatbot] enable 'Message Content Intent' for the bot in the Discord developer portal")


if __name__ == "__main__":
    main()
