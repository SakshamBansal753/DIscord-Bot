# Discord Lab

**Discord Lab** is a modular, AI-powered assistant built to operate natively inside Discord. It combines conversational AI, deterministic tool routing, and upcoming specialized domain engines (SymPy/NumPy mathematics, server-isolated memory, gaming intelligence, financial research, and consent-based voice transcription & meeting notes) behind Discord slash commands.

> **Current Version:** `0.5.0` (**Phase 6 Complete** — Stock & Financial Intelligence Module `/stock`)

---

## Table of Contents

1. [Product Vision & Design Principles](#product-vision--design-principles)
2. [System Architecture Model](#system-architecture-model)
3. [Request & Tool-Routing Lifecycle](#request--tool-routing-lifecycle)
4. [Deep Architectural Analysis](#deep-architectural-analysis)
5. [Repository Structure](#repository-structure)
6. [Configuration Reference](#configuration-reference)
7. [Quickstart Guide (Windows PowerShell)](#quickstart-guide-windows-powershell)
8. [Testing & Verification](#testing--verification)
9. [Troubleshooting](#troubleshooting)
10. [Development Roadmap & Milestone Tracker](#development-roadmap--milestone-tracker)

---

## Product Vision & Design Principles

- **Discord-Native Primary Interface:** Users interact directly in Discord via slash commands (`/ask`, `/ping`, `/help`, and upcoming `/math`, `/summary`, `/meeting`, `/game`, `/stock`, `/settings`). No external website or dashboard is required.
- **Tool-First Accuracy:** Language models must never guess exact arithmetic, symbolic math, current UTC dates, or live market prices. The orchestrator routes specialized tasks to deterministic libraries and verified APIs.
- **Provider Independence & Future Custom Models:** The LLM layer sits behind an abstract `LLMProvider` contract, supporting any OpenAI-compatible API today (Groq, Google Gemini, OpenRouter, OpenAI, local Ollama) and allowing a custom, non-pretrained in-house model to drop in cleanly later.
- **Security & Server Isolation by Design:** Secrets stay in `.env`, logs are automatically scrubbed, tool execution is bounded and permission-checked, and future memory/voice systems isolate context per Discord server (`guild_id`).

---

## System Architecture Model

Discord Lab separates **Discord transport**, **AI orchestration**, **LLM backends**, **domain tools**, and **configuration/security**:

```mermaid
flowchart TD
    User["Discord User (/ask, /ping, /help)"] --> Bot["DiscordLabBot (discord_lab/bot.py)"]
    Bot --> Cogs["Slash Command Cogs (discord_lab/cogs/)"]
    Cogs -->|"sanitize_user_prompt()"| TextUtils["Text & Chunking Utils (discord_lab/utils/text.py)"]
    Cogs -->|"ToolContext + prompt"| Orch["AIOrchestrator (discord_lab/orchestrator/orchestrator.py)"]

    Orch -->|"Tool schemas & execution"| Reg["ToolRegistry (discord_lab/orchestrator/tools.py)"]
    Reg --> Builtin["Built-in Utility Tools (Phase 2)"]
    Reg -.->|"Phase 3"| MathMod["Math Assistant (SymPy / NumPy)"]
    Reg -.->|"Phase 5"| GamingMod["Gaming Assistant"]
    Reg -.->|"Phase 6"| FinanceMod["Finance & Stock Intelligence"]

    Orch -->|"LLMMessage[] + tool schemas"| Fallback["FallbackLLMProvider (discord_lab/llm/fallback.py)"]
    Fallback -->|"Primary"| Compat1["OpenAICompatibleProvider (Groq / Gemini / Ollama)"]
    Fallback -.->|"Optional Fallback 1..5"| Compat2["OpenAICompatibleProvider (Backup API)"]
    Fallback -.->|"Future Milestone"| CustomLLM["Custom Self-Trained LLMProvider"]

    Bot -.->|"Phase 4"| Memory["PostgreSQL Memory (Server-Isolated)"]
    Bot -.->|"Phase 7"| Voice["Consent-Based Voice & Whisper"]
    Bot -.->|"Phase 8"| Security["Permissions & Rate Limits"]

    Env[".env / Environment"] --> Config["Settings Loader (discord_lab/config.py)"]
    Config --> Bot
    Config -->|"Secret list"| Logger["SecretRedactionFilter (discord_lab/logging_setup.py)"]
```

---

## Request & Tool-Routing Lifecycle

Every `/ask` invocation follows a deterministic async pipeline designed around Discord's 3-second interaction acknowledgment deadline and 2,000-character message limit:

```mermaid
sequenceDiagram
    participant U as Discord User
    participant C as AskCog (/ask)
    participant O as AIOrchestrator
    participant L as FallbackLLMProvider
    participant R as ToolRegistry

    U->>C: /ask prompt="..."
    C->>C: sanitize_user_prompt()
    C->>U: defer(thinking=True) [within 3s]
    C->>O: run(prompt, ToolContext)
    loop Up to max_tool_rounds (4)
        O->>L: generate(messages, tool_schemas)
        alt LLM requests tool_calls
            L-->>O: LLMResponse(tool_calls)
            O->>R: execute(name, args, ToolContext)
            R-->>O: ToolResult(JSON)
            O->>O: Append role="tool" message
        else LLM returns final text
            L-->>O: LLMResponse(content)
        end
    end
    O-->>C: OrchestratorResult
    C->>C: split_discord_message(<=2000 chars)
    C-->>U: followup.send(chunks)
```

---

## Deep Architectural Analysis

### 1. Why an Orchestrator + Tool Registry Pattern?
Directly forwarding user prompts to an LLM breaks down as soon as a bot needs exact calculations, live timestamps, stock data, or permissioned server actions. `AIOrchestrator` (`discord_lab/orchestrator/orchestrator.py`) solves this by decoupling **reasoning** from **execution**:
- **Schema Exposure:** `ToolRegistry.openai_schemas(context)` exposes only tools that the user is permitted to use (`required_permission` checked against `ToolContext.permissions`).
- **Containment & Validation:** `ToolRegistry.execute()` validates tool names against `^[a-zA-Z0-9_-]{1,64}$`, blocks hallucinated/unknown tool names, verifies JSON object arguments, and catches any unexpected exception inside a tool so a single module error returns a structured `{"ok": false, "error": ...}` JSON payload instead of crashing the bot.
- **Bounded Loop:** `max_tool_rounds=4` guarantees the bot can never enter an infinite tool-calling loop. If the limit is reached, the orchestrator performs one final synthesis call with `tools=None`.
- **Graceful Degradation:** If a lightweight or local model rejects OpenAI tool schemas with HTTP `400`, `_call_llm_with_tool_fallback()` catches `status_code == 400` and retries once without `tools` so `/ask` still answers cleanly.

### 2. LLM Provider Abstraction & Retryable Fallback Policy
`LLMProvider` (`discord_lab/llm/base.py`) defines a minimal async contract (`generate()` and `close()`), completely isolating Discord and tool logic from any specific vendor SDK:
- **`OpenAICompatibleProvider` (`discord_lab/llm/openai_compat.py`):** Uses a persistent `httpx.AsyncClient` against any `/chat/completions` endpoint (Groq, Google Gemini OpenAI-compat, OpenRouter, OpenAI, or local Ollama).
- **`FallbackLLMProvider` (`discord_lab/llm/fallback.py`):** Distinguishes **retryable** vs. **non-retryable** failures via `LLMError.retryable`:
  - **Falls back to the next provider** on rate limits (`429`), missing endpoint/model (`404`), server errors (`5xx`), timeouts, or network failures.
  - **Stops immediately** on authentication failures (`401`/`403`) or malformed requests (`400`) so configuration mistakes surface fast instead of silently masking broken keys.
- **Future Custom Model Support:** When you build and train your own non-pretrained AI model in the future, implementing a subclass of `LLMProvider` connects it directly into `AIOrchestrator` and all existing slash commands.

### 3. Security & Privacy Architecture
- **Zero Hardcoded Secrets:** `load_settings()` (`discord_lab/config.py`) reads `.env` and environment variables, rejecting missing or placeholder tokens (`your_discord_bot_token_here`, `your_llm_api_key_here`). Local `localhost` / `127.0.0.1` URLs (like Ollama) can omit `LLM_API_KEY` safely.
- **Log Redaction (`SecretRedactionFilter`):** Every log message, formatted argument tuple/dict, and exception traceback passes through `SecretRedactionFilter` (`discord_lab/logging_setup.py`), which scrubs exact secret values (`DISCORD_TOKEN`, `LLM_API_KEY`, fallback keys) as well as regex patterns for `Bearer ...`, OpenAI (`sk-...`), Groq (`gsk_...`), Gemini (`AIza...`), and Discord bot token formats.
- **Prompt & Tool Isolation:** System instructions explicitly treat user messages and tool JSON payloads as untrusted data. `ToolContext` scopes every request to `(guild_id, channel_id, user_id)` so future memory and moderation modules never leak data across servers.
- **Safe User Errors:** Internal HTTP statuses, URLs, and stack traces stay in server logs; Discord users only receive sanitized `LLMError.user_message` strings.

### 4. Discord Platform Engineering
- **3-Second Interaction Window:** Discord invalidates slash command interactions that aren't acknowledged within 3 seconds. `AskCog.ask()` validates input first (`sanitize_user_prompt`), then immediately calls `await interaction.response.defer(thinking=True)` before invoking the orchestrator.
- **Markdown-Safe Message Chunking:** `split_discord_message()` (`discord_lab/utils/text.py`) splits responses into chunks `<= 2000` characters along paragraph, line, sentence, or word boundaries—and automatically closes and reopens fenced code blocks (` ``` `) across splits so code formatting never breaks in Discord.
- **Fast Development Sync vs. Global Sync:** Setting `DISCORD_GUILD_ID` syncs slash commands immediately to your test server; leaving it blank syncs globally (which Discord propagates within ~1 hour).
- **Minimal Intents:** `ENABLE_MESSAGE_CONTENT_INTENT` defaults to `false` so slash commands work immediately without requiring privileged intent approval.

---

## Repository Structure

```text
Discord AI/
├── run.py                          # Application entrypoint (config -> logging -> fallback LLM -> bot)
├── requirements.txt                # Python dependencies (discord.py, httpx, python-dotenv)
├── .env.example                    # Safe template for environment variables
├── .gitignore                      # Excludes .env, .venv, caches, logs, DBs, and audio files
├── README.md                       # Architecture, analysis, setup, and roadmap
├── discord_lab/
│   ├── __init__.py                 # Package version (__version__) and phase (__phase__)
│   ├── bot.py                      # DiscordLabBot initialization, cog loading, slash sync, error hook
│   ├── config.py                   # Typed Settings & multi-provider validation (load_settings)
│   ├── logging_setup.py            # Console logger with SecretRedactionFilter
│   ├── cogs/
│   │   ├── ask.py                  # /ask slash command routed through AIOrchestrator
│   │   └── general.py              # /ping and /help slash commands
│   ├── llm/
│   │   ├── base.py                 # LLMProvider ABC, LLMMessage, LLMResponse, ToolCall, LLMError
│   │   ├── openai_compat.py        # Async httpx OpenAI-compatible provider with tool calling
│   │   └── fallback.py             # FallbackLLMProvider chain
│   ├── orchestrator/
│   │   ├── tools.py                # ToolDefinition, ToolContext, ToolResult, ToolRegistry
│   │   ├── builtin_tools.py        # Phase 2 starter tools (get_current_utc_time, get_discord_lab_info)
│   │   └── orchestrator.py         # AIOrchestrator bounded tool-routing loop
│   ├── utils/
│   │   └── text.py                 # sanitize_user_prompt() and split_discord_message()
│   ├── memory/                     # Phase 4: PostgreSQL conversation memory & server isolation
│   ├── security/                   # Phase 8: Permissions, rate limits, prompt-injection guards
│   └── modules/
│       ├── math_assistant/         # Phase 3: SymPy, NumPy, unit conversions, graphing
│       ├── gaming/                 # Phase 5: Game recommendations, builds, strategies
│       ├── finance/                # Phase 6: Market data, ratios, risk analysis
│       └── voice/                  # Phase 7: Consent-based voice transcription & notes
└── tests/
    ├── test_phase1.py              # Config, redaction, text splitting, OpenAICompatibleProvider, AskCog
    └── test_phase2.py              # Fallback config/provider, ToolRegistry, AIOrchestrator, tool parsing
```

---

## Configuration Reference

Copy `.env.example` to `.env` and configure the variables below:

| Variable | Required | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `DISCORD_TOKEN` | Yes | — | Bot token from [Discord Developer Portal](https://discord.com/developers/applications) |
| `DISCORD_GUILD_ID` | Recommended | Blank (global) | Numeric Server ID for instant slash-command sync |
| `ENABLE_MESSAGE_CONTENT_INTENT` | No | `false` | Enables privileged message-content intent when needed |
| `LLM_BASE_URL` | Yes | `https://api.openai.com/v1` | OpenAI-compatible base URL (Groq, Gemini, OpenRouter, Ollama) |
| `LLM_API_KEY` | Yes* | — | Provider API key (*optional for `localhost`/`127.0.0.1` Ollama) |
| `LLM_MODEL` | Yes | `gpt-4o-mini` | Model ID hosted at `LLM_BASE_URL` |
| `LLM_TIMEOUT_SECONDS` | No | `45` | HTTP request timeout (`1`–`300` seconds) |
| `LLM_MAX_TOKENS` | No | `1200` | Maximum completion tokens (`>= 64`) |
| `LLM_TEMPERATURE` | No | `0.4` | Sampling temperature (`0.0`–`2.0`) |
| `LLM_FALLBACK_1..5_NAME` | No | `fallback_N` | Label for optional backup provider `N` |
| `LLM_FALLBACK_1..5_BASE_URL` | No | — | Base URL for optional backup provider `N` |
| `LLM_FALLBACK_1..5_API_KEY` | No | — | API key for optional backup provider `N` |
| `LLM_FALLBACK_1..5_MODEL` | No | — | Model ID for optional backup provider `N` |
| `LOG_LEVEL` | No | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` |

---

## Quickstart Guide (Windows PowerShell)

### 1. Create and activate a virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once.)*

### 2. Install dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configure `.env`
```powershell
Copy-Item .env.example .env
```
Fill in:
1. **`DISCORD_TOKEN`** — [Discord Developer Portal](https://discord.com/developers/applications) → Your App → **Bot** → **Reset Token**.
2. **`DISCORD_GUILD_ID`** — In Discord, enable **Settings → Developer → Developer Mode**, right-click your test server icon → **Copy Server ID**.
3. **`LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`** — Example with Groq (free tier):
   ```env
   LLM_BASE_URL=https://api.groq.com/openai/v1
   LLM_API_KEY=gsk_your_groq_key_here
   LLM_MODEL=openai/gpt-oss-20b
   ```

### 4. Invite the bot to your Discord server
In the Discord Developer Portal → **OAuth2 → URL Generator**:
1. Under **Scopes**, check **`bot`** and **`applications.commands`**.
2. Under **Bot Permissions**, check **`Send Messages`**, **`Embed Links`**, and **`Read Message History`**.
3. Open the generated URL and authorize the bot into your server.

### 5. Run Discord Lab
```powershell
python run.py
```
Verify inside Discord with `/ping`, `/help`, and `/ask prompt:What is the current UTC date and time?`.

---

## Testing & Verification

Run syntax compilation and the full unit test suite (all external Discord and HTTP calls are mocked):

```powershell
python -m compileall -q discord_lab run.py tests
python -m unittest discover -s tests -v
```

Current suite coverage (**21 tests** across `tests/test_phase1.py` and `tests/test_phase2.py`):
- Configuration validation, `.env` parsing, local Ollama key allowance, and fallback provider loading
- Secret redaction (`DISCORD_TOKEN`, `Bearer`, `sk-`, `gsk_`, `AIza` patterns)
- Prompt sanitization and markdown-aware Discord message chunking
- `OpenAICompatibleProvider` HTTP error mapping and tool-call payload parsing
- `FallbackLLMProvider` retryable vs. non-retryable fallback behavior
- `ToolRegistry` permission enforcement and exception containment
- `AIOrchestrator` multi-round tool-calling loop and HTTP `400` tool-schema fallback
- `AskCog` interaction flow

---

## Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `[Configuration Error] DISCORD_TOKEN is missing...` | `.env` missing or still has placeholder | Copy `.env.example` to `.env` and paste your real bot token |
| `LLM HTTP error status=401` mentioning `platform.openai.com` | `LLM_BASE_URL` still points to OpenAI while using a Groq/Gemini key | Set `LLM_BASE_URL=https://api.groq.com/openai/v1` (or Gemini URL) in `.env` and ensure only one `=` is used |
| `LLM HTTP error status=404` | `LLM_MODEL` does not exist on the configured provider | Check your provider's model list (e.g., `gpt-4o-mini` is OpenAI, not Groq) |
| Slash commands don't appear in Discord | Missing `applications.commands` scope, wrong `DISCORD_GUILD_ID`, or stale client cache | Re-invite with `applications.commands`, verify `DISCORD_GUILD_ID`, restart `python run.py`, and press `Ctrl + R` in Discord |

---

## Development Roadmap & Milestone Tracker

- [x] **Phase 1:** Project structure, environment configuration, secret-redacting logging, LLM provider abstraction, Discord bot initialization, and `/ask`, `/ping`, `/help`
- [x] **Phase 2:** AI orchestrator (`AIOrchestrator`), `ToolRegistry`, built-in starter tools, and multi-provider `FallbackLLMProvider`
- [x] **Phase 3:** Mathematics module (`/math` + `math_*` tools — SymPy symbolic algebra & calculus, NumPy linear algebra & stats, unit conversions, Matplotlib graphing, plus `ScopeGuard` for domain-only responses)
- [x] **Phase 5:** Gaming assistant (`/game recommend|compare|guide|deals` + `gaming_*` orchestrator tools backed by live Steam Store, FreeToGame, and CheapShark APIs)
- [x] **Phase 6:** Stock & financial intelligence (`/stock price|research|compare|history|news|calc|watchlist` — `yfinance` market data with timestamps/freshness, ratios, NumPy return/volatility/drawdown, Matplotlib charts, server-isolated watchlists, and compliance separation of facts/analysis/risk)
- [ ] **Phase 7:** Voice conversation assistant (`/meeting`, `/summary` — explicit participant notice & consent, Whisper-compatible transcription, speaker attribution where feasible, action items, stop-immediately & retention controls)
- [ ] **Phase 8:** Permissions, rate limiting (`/settings`), prompt-injection hardening, and expanded security test suite
- [ ] **Phase 4 (Scheduled Last per Roadmap Order):** Conversation memory & PostgreSQL persistence (server-isolated context, configurable history, retention & deletion controls)
- [ ] **Phase 9:** Production deployment guide, observability, and maintenance documentation
- [ ] **Future Milestone:** Custom self-trained AI model backend (non-pretrained) integrated via `LLMProvider`
