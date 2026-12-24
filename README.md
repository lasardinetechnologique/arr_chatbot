# arr_chatbot

A Discord chatbot for the administrators of a Plex server. It drives the whole stack (Sonarr, Radarr, Prowlarr,
qBittorrent, Plex, Seerr, Wizarr) through the [plex-stack MCP server](https://github.com/lasardinetechnologique/arr_mcp),
with Mistral 5 Nano on OpenRouter.

```
Discord channel <-> arr_chatbot --> OpenRouter (Mistral 5 Nano, high reasoning effort)
                         |
                         +--------> plex-stack-mcp:8765/mcp --> Sonarr, Radarr, Plex...
```

## How it behaves

- It answers every message posted in **one dedicated channel**, and ignores all the others. No mention needed.
- Each message in the channel opens a **thread**, and each thread is a separate conversation. Continue in the thread.
- It answers **in the language you write in**.
- You can give it a personality with `BOT_PERSONA`. It only changes the tone, never what the bot does.
- `BOT_GUIDE` tells it which means to prefer, in your own words: "Adding a movie: 1. Seerr request 2. Radarr directly". It
  falls back to the next one if the first is unavailable, and an explicit request in the chat still wins.
- Before a destructive action, the bot explains in plain words what is wrong, what the action changes and what it thinks of it, with ✅ / ❌ buttons, and 🔍
  for the full details. Raw JSON is never shown. Several actions of the same kind
  are confirmed together. Anyone in the channel can answer.
- Ask it to work on its own ("fix the blocked imports without asking me") and it imports what is safe without any prompt, leaves the
  doubtful files aside and reports. An import that would replace an existing file still asks, and so do all deletions.
  After 10 minutes, or if you write a new message instead, the action is cancelled.
- **It follows up by itself.** When something takes time (a download...), it checks again silently, after 5 minutes then less and
  less often up to once an hour, for 7 days at most. Once it is done, it finishes the job and reports in the thread. Ask "what are you
  following?" or "stop following X" at any time. A reported issue thus gets a single comment, when it is solved.
- Images returned by the tools (posters to choose from...) are shown to the model and posted with the answer.
- Images attached to a message can be used as Plex posters or backgrounds.

> [!WARNING]
> The bot does not check who is writing: **anyone who can post in the channel controls the stack.**
> Only use it on a server or channel restricted to administrators.

## Installation

### 1. Discord

1. Create an application in the [developer portal](https://discord.com/developers/applications).
2. In **Bot**: turn off *Public Bot*, turn on **Message Content Intent**, then *Reset Token* to get `DISCORD_TOKEN`.
   If *Public Bot* cannot be turned off, first set *Installation > Install Link* to *None*.
3. In **OAuth2 > URL Generator**, tick `bot`, then these permissions: *View Channels*, *Send Messages*,
   *Create Public Threads*, *Send Messages in Threads*, *Embed Links*, *Attach Files*, *Read Message History*.
   Open the generated URL and add the bot to your server.
4. Turn on developer mode in Discord (Settings > Advanced), right-click the channel, *Copy Channel ID*:
   that is `DISCORD_CHANNEL_ID`.

### 2. OpenRouter

Create a key at <https://openrouter.ai/settings/keys>, ideally with a credit limit.

The bot asks for the cheapest provider. Conversations, including titles and user names, are sent to it; the cheapest
offer may retain them or use them for training, depending on the provider's terms. Your
[privacy settings](https://openrouter.ai/settings/privacy) decide which offers are allowed: if requests fail because no
endpoint matches your data policy, that is where to look.

### 3. The MCP server

If the server sets `MCP_ALLOWED_HOSTS`, add the internal name the bot uses, **port included**. Otherwise it
rejects the bot's requests:

```yaml
MCP_ALLOWED_HOSTS: mcp.example.com,plex-stack-mcp:8765
```

### 4. Docker

Copy the service from `docker-compose.yml` into the compose file of your stack, on a network shared with
`plex-stack-mcp`, and add the variables from `.env.example` to your `.env`. Then:

```bash
docker compose up -d
docker compose run --rm arr-chatbot arr-chatbot --check
```

`--check` tests the MCP server and the OpenRouter key. No port is exposed.

The image is published by GitHub Actions to `ghcr.io/lasardinetechnologique/arr_chatbot` for amd64 and arm64: `latest` (and `1`)
after tests pass, `staging` for the latest build of `main`, and one tag per commit.

## Configuration

| Variable | Default | |
|---|---|---|
| `DISCORD_TOKEN` | required | Bot token |
| `DISCORD_CHANNEL_ID` | required | The dedicated channel |
| `OPENROUTER_API_KEY` | required | |
| `MCP_AUTH_TOKEN` | required | Same key as the MCP server (the first one if there are several) |
| `MCP_URL` | `http://plex-stack-mcp:8765/mcp` | |
| `OPENROUTER_MODEL` | `mistralai/mistral-5-nano` | Any OpenRouter model with tool calling and reasoning |
| `OPENROUTER_REASONING_EFFORT` | `high` | `low`, `high` or `max` |
| `BOT_PERSONA` | empty | Free-text personality (`BOT_PERSONA_FILE` for a long one). Empty: neutral tone |
| `BOT_GUIDE` | empty | Free-text order of preference of the means to use (`BOT_GUIDE_FILE` for a long one). It is a guide for the model, not a lock |
| `AUTONOMOUS_TOOLS` | `arr_import_files` | Comma-separated tools that may skip the confirmation when you ask the bot to work on its own. `none`: always ask |
| `DATA_DIR` | `/data` | Where active follow-ups are saved. Not writable: they are lost on restart |
| `TZ` | `UTC` | Used for "today", "this week"... |

Every variable also accepts a `_FILE` suffix pointing to a file (Docker secrets).

## Safety

- **Confirmations are enforced by the code, not by the model.** The model never sees the MCP's `confirm` parameter.
  Every tool that has one needs a click (for `stack_raw_api`, only the calls other than GET).
- **Tools are discovered, not hardcoded.** The bot asks the MCP server for its tools and instructions on every message, so new
  tools and instances work without changing the bot. A new destructive tool must have a `confirm` parameter to be guarded.
- **Everything else runs without asking**: adding media, starting searches, pausing torrents, editing settings
  covered by a dedicated tool...
- **Credentials** in `stack_raw_api` responses are masked before they reach the model. Requests that contain the
  mask are refused, so that it can never overwrite a real password.

## Conversations and restarts

Conversations live in memory. After a restart, the bot rebuilds them from the thread's messages, without the details of
earlier tool results. Active follow-ups are kept in the `/data` volume and resume by themselves. A confirmation prompt left open by a restart no longer works, and nothing is executed.

## Logs

```bash
docker compose logs -f arr-chatbot
docker compose logs --since 1h arr-chatbot | grep -oE "stack_raw_api .*" | sort | uniq -c | sort -rn
```

Each tool call is logged with its outcome, never its parameters. The second command lists the raw API routes used most:
good candidates for a dedicated tool in the MCP server.

## Development

```bash
uv sync --extra dev
uv run pytest        # offline tests (fake model, in-process MCP server)
```

## License

[MIT](LICENSE)
