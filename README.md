# HotWaterGas AI Service

A small, isolated [FastAPI](https://fastapi.tiangolo.com/) service that hosts
the AI Product Description Generation feature for the HotWaterGas e-commerce
platform.

The service exposes three internal routes and two operational endpoints:

| Route | Purpose |
| --- | --- |
| `GET /health` | Liveness check. |
| `GET /ready` | Readiness check. |
| `POST /internal/descriptions/generate` | English Steam description -> Vietnamese translation. |
| `POST /internal/steam/search` | Steam Store Search. |

Every generation route is served by the **local, free Ollama provider**.
The legacy Gemini-backed pipeline and the structured-draft pipeline have
been removed, along with their routes (including
`POST /internal/descriptions/generate-v2`): this service contacts no
hosted or paid LLM backend.

`POST /internal/descriptions/generate-v3` is still accepted as a
temporary, backward-compatible alias of the canonical route. It is
hidden from the OpenAPI schema; new clients should use the canonical
path.

The intended future architecture is:

```
React Admin UI  ->  ASP.NET Core 8 API  ->  Python FastAPI (this service)  ->  local Ollama
                                                                    +->  public Steam metadata (optional)
```

ASP.NET Core remains the source of truth for authentication, authorization,
product data, and persistence. Python handles AI-specific logic only.

> **Naming note.** The implementation is consolidated under neutral names.
> `SCHEMA_VERSION` stays `"3"` and the prompt version stays `"v3.1"` on
> the wire, so the response payload is unchanged. The legacy
> `POST /internal/descriptions/generate-v3` path is a temporary alias of
> the canonical route and is hidden from the OpenAPI schema.

---

## Requirements

* **Python 3.12** (developed and tested on `3.12.10`).
* **PowerShell** on Windows (the commands below are PowerShell-friendly; the
  `py` launcher and `python` interpreter both work).
* `pip` 25.x or newer.
* No global packages are required; everything installs into a project-local
  virtual environment.
* **Ollama** for the local provider. It is free and offline
  — no paid API is called during development or in the test suite.

> Do **not** install FastAPI or Pydantic globally. Use a virtual environment
> as shown below.

---

## Local setup (Windows PowerShell)

From the repository root:

```powershell
# 1. Create a project-local virtual environment
python -m venv HotWaterGas_AI\.venv

# 2. Activate it
HotWaterGas_AI\.venv\Scripts\Activate.ps1

# 3. Upgrade pip and install dependencies
python -m pip install --upgrade pip
python -m pip install -r HotWaterGas_AI\requirements.txt

# 4. Create a local .env from the example (optional; the defaults are safe)
Copy-Item HotWaterGas_AI\.env.example HotWaterGas_AI\.env
```

To leave the virtual environment when you are done:

```powershell
deactivate
```

### Ollama

The generation endpoints use a local Ollama server. Install it once, then pull the
model:

```powershell
ollama --version          # expect 0.40.x or newer
ollama pull qwen3:8b
ollama serve              # starts the API on 127.0.0.1:11434
```

Verify the server and the model are reachable:

```powershell
Invoke-RestMethod http://127.0.0.1:11434/api/tags | ConvertTo-Json -Depth 3
```

> Ollama must stay bound to **loopback**. Never expose it on a public
> interface, and never point `OLLAMA_BASE_URL` at a public host.

---

## Configuration

Configuration is loaded by **Pydantic Settings** from environment variables
and (optionally) a local `.env` file. See `app/config.py` for the full list.

| Variable | Default | Notes |
| --- | --- | --- |
| `APP_ENV` | `development` | One of `development`, `staging`, `production`. |
| `AI_GENERATION_ENABLED` | `false` | **Master switch for description generation.** When `false`, every generation route returns HTTP 503 with `code: generation_disabled`. |
| `LLM_PROVIDER` | `ollama` | Which backend serves generation. `groq` (hosted GroqCloud) is the production provider; `ollama` (local, free) is the development default. `gemini` is still accepted as a value so an existing deployment's setting stays parseable, but that backend was removed and selecting it fails closed. There is **no automatic fallback** between providers. |
| `GROQ_API_KEY` | `""` | GroqCloud API key, sent as a bearer token. **Secret** — masked in the settings representation and never logged. Empty by default; when empty and `LLM_PROVIDER=groq`, readiness reports the provider as unconfigured (HTTP 503, `provider_not_configured`) instead of crashing startup. |
| `GROQ_MODEL_ID` | `""` | GroqCloud model id. Kept in configuration on purpose, never hardcoded in application logic. `openai/gpt-oss-120b` is the recommended initial model. |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | API root. Change only for a proxy or a test. |
| `GROQ_REQUEST_TIMEOUT_SECONDS` | `120` | Per-request timeout, 1–600 s. |
| `GROQ_CONNECT_TIMEOUT_SECONDS` | `5` | TCP connect timeout, 1–60 s. |
| `GROQ_MODELS_TIMEOUT_SECONDS` | `10` | Timeout for the readiness `/models` probe, 1–60 s. Separate from the generation timeout, and kept under the container healthcheck timeout (20 s). |
| `GROQ_MAX_TOKENS` | `8192` | Upper bound on generated tokens per call, 1–32768. The default is the value a full production generation was validated with: Vietnamese is token-expensive and a long description can exhaust a smaller budget, which is reported as an incomplete answer. A deployment may still override it. |
| `GROQ_TEMPERATURE` | `0.2` | Sampling temperature, 0.0–2.0. |
| `GROQ_MAX_CONCURRENCY` | `2` | Maximum simultaneous generation calls per process, 1–32. Excess requests are refused with HTTP 429 rather than queued. Per process and in memory: not shared between instances. |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama HTTP API. Keep it on loopback; never point it at a public host. |
| `OLLAMA_MODEL_ID` | `qwen3:8b` | The local model. The service never silently falls back to a different model. |
| `OLLAMA_REQUEST_TIMEOUT_SECONDS` | `120` | Per-request timeout, 1–600 s. Local CPU inference is slow, so the default is generous. |
| `OLLAMA_CONNECT_TIMEOUT_SECONDS` | `5` | TCP connect timeout, 1–60 s. Short, so a stopped Ollama fails fast. |
| `OLLAMA_TAGS_TIMEOUT_SECONDS` | `10` | Timeout for the `/api/tags` model-availability probe, 1–60 s. The result is cached. |
| `OLLAMA_NUM_PREDICT` | `4096` | Upper bound on generated tokens per call. Sized so a verbose draft can finish rather than being cut off by the budget. |
| `OLLAMA_TEMPERATURE` | `0.2` | Sampling temperature, 0.0–2.0. Kept low for near-deterministic drafts. |
| `MAX_DESCRIPTION_WORDS` | `1200` | **Hard ceiling** on the generated description, in whitespace-separated words. Text above it is **rejected, never truncated**. The legacy spelling `V3_MAX_DESCRIPTION_WORDS` is still honoured. |
| `STEAM_RETRIEVAL_ENABLED` | `false` | Master switch for the optional Steam retrieval behind the translation route. When `false`, the route answers `502 steam_unavailable` rather than reaching out to Steam. |
| `INTERNAL_SERVICE_TOKEN` | `""` | Shared secret that ASP.NET Core will present via the `X-Internal-Token` header. When empty the service fails closed: any `/internal/*` request returns HTTP 500 with `code: internal_token_not_configured`. Token values are restricted to ASCII (RFC 7230). Generate with `python -c "import secrets; print(secrets.token_urlsafe(48))"`. |

> The `AI_GENERATION_ENABLED` flag accepts `true`, `false`, `1`, `0`, `yes`,
> `no`, `on`, `off`, and the empty string (treated as `false`). Unknown
> values raise a Pydantic validation error at startup.

### How the local launcher supplies these values

The service reads its configuration **once, at startup**. When it is
started with the repository's `run-ai.ps1` launcher, the values reach the
process as ordinary environment variables, projected from two local
PowerShell files:

| Layer | File | Contains | Committed? |
| --- | --- | --- | --- |
| Shared | `local-config.ps1` | The internal-service **secret** plus the shared tuning values | No — git-ignored, secret-bearing |
| Overrides | `run-ai.local.ps1` | **Non-secret** per-machine tuning overrides | No — git-ignored (`/*.local.ps1`) |
| Template | `local-config.example.ps1` | Placeholders for the shared layer | Yes |

Precedence, highest first:

```
run-ai.local.ps1  ->  local-config.ps1  ->  the launcher's own default
```

`run-ai.local.ps1` exists so a knob can be retuned on one machine
**without ever editing the secret-bearing file**. It is optional: when it
is absent, `local-config.ps1` supplies every value exactly as before. An
explicitly supplied value is never silently overridden — the override
layer only wins because it is consulted first, and a knob it does not
mention falls through unchanged.

The launcher sets **process-scoped** variables only. It never writes a
secret to disk, never puts one on a command line, never prints one, and
never modifies persistent user- or machine-level environment variables.

The two settings that govern output length are:

| Setting | Environment variable | Launcher default | Meaning |
| --- | --- | --- | --- |
| Hard description ceiling | `MAX_DESCRIPTION_WORDS` | `1200` | Words above this are **rejected**, never truncated. |
| Ollama generation budget | `OLLAMA_NUM_PREDICT` | `4096` | Upper bound on tokens generated per call. |

Both are read at startup, so **the service must be restarted** for a
change to take effect.

### Compile-time bounds (not env-driven)

The following bounds are constants in `app/config.py`. They are exposed on
the `Settings` object so application code reads a single typed surface:

### Translation bounds

These bound what the translation endpoint accepts and produces. Some are
compile-time constants; others are environment-driven settings whose
**default** is the constant shown here.

| Bound | Value | Env-driven | Where it is enforced |
| --- | --- | --- | --- |
| `min_target_words` | `500` | yes (`MIN_TARGET_WORDS`) | Soft target range. A shorter translation is returned with a warning, never padded. |
| `max_target_words` | `600` | yes (`MAX_TARGET_WORDS`) | Soft target range. |
| `max_description_words` | `1200` | yes (`MAX_DESCRIPTION_WORDS`) | Hard ceiling. Text above it is rejected, never truncated. |
| `max_source_bytes` | `10240` | yes (`MAX_SOURCE_BYTES`) | The English source shown to the model. Applied at whole-block boundaries. |
| `max_provider_input_bytes` | `32768` | yes (`MAX_PROVIDER_INPUT_BYTES`) | Service boundary, before the model is called. HTTP 413 `request_too_large`. |
| `max_request_bytes` | `8192` | no | Service boundary, before retrieval. HTTP 413 `request_too_large`. |
| `max_product_name_length` | `200` | no | Request schema. A whitespace-only name is rejected. |
| `min_source_tokens` | `350` | yes (`MIN_SOURCE_TOKENS`) | The source-sufficiency threshold. It selects the warning, never rejects. |

Each environment-driven bound also accepts the legacy `V3_*` spelling, so a
deployment that still exports the old name keeps working. The neutral
spelling wins when both are present.

> The **request** boundaries (`max_request_bytes`, `max_product_name_length`)
> are compile-time constants by design: they are part of the request
> contract, so an operator cannot relax them and silently change what the
> API accepts.

> `max_description_words` is a **rejection** boundary, not a truncation
> boundary. A description longer than the ceiling is refused outright; the
> text is never trimmed to fit. The ceiling sits well above the prompt's
> soft target of 500–600 words on purpose, so that a draft which
> overshoots the soft target but finished cleanly is accepted rather than
> rejected.

Every one of these **rejects**; none of them truncates. A request that is
refused tells the caller that something was wrong, while a request that is
trimmed succeeds while quietly shipping a different product than the one
that was asked about.

The two aggregate bounds count UTF-8 **bytes**, not characters and not
tokens. A character limit would behave differently for Vietnamese than for
ASCII, and a token limit would pretend the service owns the model's
tokeniser. A Vietnamese request costs roughly 1.4 bytes per character, so
the byte bound is slightly stricter for Vietnamese and exactly the same for
ASCII.

---

## Running the service locally

From the repository root, with the virtual environment activated:

```powershell
# Default host/port: 127.0.0.1:8000
python -m uvicorn app.main:app --reload --port 8000
```

Once the server is up, verify the liveness endpoint:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health | ConvertTo-Json
```

The response is a small JSON document:

```json
{
  "status": "ok",
  "service": "hotwatergas-ai",
  "version": "0.1.0",
  "ai_generation_enabled": false
}
```

The interactive API documentation is available at:

* Swagger UI — <http://127.0.0.1:8000/docs>
* ReDoc — <http://127.0.0.1:8000/redoc>

---

## Running the service in Docker

The service is packaged as a standalone container. The image contains the
**application tier only** — see [Docker image contents](#docker-image-contents)
for exactly what is and is not inside it.

### Build

From the **repository root** (the directory that contains `HotWaterGas_AI`):

```bash
docker build -t hotwatergas-ai:local HotWaterGas_AI
```

The build context is `HotWaterGas_AI/`. Its `.dockerignore` keeps the
context to the application source and the lock file only.

### Run

Configuration is supplied entirely through **environment variables**. No
configuration file and no secret is baked into the image. The values below
are **placeholders** — replace them with your own.

```bash
docker run --rm \
  --name hotwatergas-ai \
  -p 8000:8000 \
  -e APP_ENV=production \
  -e AI_GENERATION_ENABLED=true \
  -e INTERNAL_SERVICE_TOKEN=<your-internal-token> \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  -e OLLAMA_MODEL_ID=qwen3:8b \
  hotwatergas-ai:local
```

On Linux, `host.docker.internal` is not defined by default. Add
`--add-host=host.docker.internal:host-gateway` to the `docker run` command
if Ollama runs on the Docker host, or use the host's private-network
address directly.

### Port mapping

The container listens on port **8000** inside the container and binds to
`0.0.0.0`. The `-p 8000:8000` mapping publishes it on the host. The
service is reachable at <http://127.0.0.1:8000> on the host.

Only one port is exposed. Nothing else is published.

### Health-check behavior

The image declares a Docker `HEALTHCHECK` that calls:

```
GET http://localhost:8000/ready
```

* **Interval** — every 30 s.
* **Timeout** — 20 s.
* **Start period** — 30 s (failures during this window do not count
  towards the container being marked unhealthy).
* **Retries** — 3 consecutive failures mark the container unhealthy.

**Why a 20 s timeout.** The readiness endpoint probes the provider's
`/api/tags` before answering. That probe is bounded by
`OLLAMA_TAGS_TIMEOUT_SECONDS` (default **10 s**) plus
`OLLAMA_CONNECT_TIMEOUT_SECONDS` (default **5 s**) — a worst case of
**15 s**. A timeout shorter than that would let Docker mark a container
unhealthy while it is merely waiting on a slow provider, so the check
allows headroom above the worst case.

**What the check measures.** `/ready` returns HTTP 200 when the service
can serve a request, and HTTP 503 when AI generation is enabled but
broken (provider unreachable, model missing, or the internal token is not
configured). `curl --fail` treats the 503 as a failure, so a container
whose provider has gone away is correctly reported as unhealthy.

### Configuration requirements

All runtime configuration comes from environment variables. The most
important ones:

| Variable | Purpose | Notes |
| --- | --- | --- |
| `APP_ENV` | Runtime environment | `development`, `staging` or `production`. |
| `AI_GENERATION_ENABLED` | Master switch for AI generation | `true` to enable. |
| `INTERNAL_SERVICE_TOKEN` | Shared secret presented by the .NET backend via `X-Internal-Token` | **Required** when AI generation is enabled. |
| `OLLAMA_BASE_URL` | Base URL of the Ollama HTTP API | Must be a loopback or private-network address. |
| `OLLAMA_MODEL_ID` | Model id requested from Ollama | Must already be pulled on the provider. |
| `STEAM_RETRIEVAL_ENABLED` | Enables the optional Steam retrieval | Off by default. |

See [Configuration](#configuration) for the full list.

> **Note:** the service reads a `.env` file if one is present in the
> working directory. The image deliberately ships **no** `.env` file, so
> in a container the environment variables above are the only source of
> configuration.

### AI-disabled behavior

`AI_GENERATION_ENABLED=false` is a **supported deployment state**, not a
fault. In that mode the service starts normally, the generation endpoint
returns a "feature disabled" response instead of generating, and
`GET /ready` returns **HTTP 200** with:

```json
{
  "status": "ready",
  "ready": true,
  "ai_generation_enabled": false,
  "checks": [
    { "name": "ai_generation", "status": "disabled", "code": "ai_disabled" }
  ]
}
```

Because the readiness endpoint reports success in this state, an
AI-disabled container stays **healthy**. This is intentional: a container
that is correctly configured to do nothing should not be restarted in a
loop by an orchestrator.

### External provider requirements

The container does **not** include an inference model. Ollama runs as a
**separate** service, on the Docker host or on another machine on the same
private network. Before starting the container:

1. Ollama must be running and reachable at `OLLAMA_BASE_URL`.
2. The model named by `OLLAMA_MODEL_ID` must already be present on the
   provider (`ollama pull <model-id>`).
3. `INTERNAL_SERVICE_TOKEN` must match the token the .NET backend
   presents, or the internal endpoints will reject the request.

If Ollama is unreachable, `GET /ready` returns HTTP 503 and the container
is reported as unhealthy — the container will not generate anything.

> ⚠️ **Never expose Ollama publicly.** Ollama's HTTP API has **no
> authentication** and no access control. Bind it to `127.0.0.1` or to a
> private-network interface only. Never publish port `11434` to the
> internet, and never place it behind a public reverse proxy without
> adding your own authentication layer. The AI service itself is the only
> component that should be able to reach it.

### Docker image contents

| Included | Not included |
| --- | --- |
| The `app/` package (application code) | The Ollama inference server |
| The pinned Python dependencies (`requirements.lock.txt`) | Model weights or a model download |
| `curl` (used by the health check) | GPU / CUDA runtimes |
| — | Any `.env` file, API token or credential |
| — | The test suite or development tooling |

The container runs as an **unprivileged** user (`appuser`, UID `10001`),
not as `root`.

### Dependency installation strategy

The image installs dependencies from `requirements.lock.txt`, which pins
**exact versions and sha256 hashes** for every package. The install runs
with `--require-hashes`, so pip refuses to install anything whose hash
does not match the lock file. The same lock file therefore always
produces the same dependency tree.

`requirements.txt` holds the *direct* requirements as version ranges and
is used for local development. The lock file is the authoritative set for
the image.

To regenerate the lock file:

```bash
python tools/generate_lock.py --out requirements.lock.txt
```

---

## Endpoints

### `GET /health` — liveness

A **liveness** check. It confirms only that the Python process and the
FastAPI application are running. It does **not**:

* Verify the provider's connectivity.
* Check the validity of the local model's configuration.
* Verify the `INTERNAL_SERVICE_TOKEN`.
* Confirm that AI generation is operationally ready.

The **readiness** counterpart is `GET /ready`, documented below.

### `GET /ready` — readiness

A **readiness** check. It answers a different question from `/health`:
*"can this service serve an AI generation request right now?"*

It is **public** — like `/health` — because an orchestrator or a container
health check polls it and cannot present the internal service token. The
response carries no sensitive information.

The endpoint **never** triggers inference, never calls Steam, and never
returns a configuration value (no token, no base URL, no model id, no
exception message).

**Response shape**

```json
{
  "status": "ready",
  "ready": true,
  "ai_generation_enabled": false,
  "checks": [
    { "name": "ai_generation", "status": "disabled", "code": "ai_disabled" }
  ]
}
```

**The three states**

| State | HTTP | `ready` | Reported as |
| --- | --- | --- | --- |
| AI **disabled intentionally** | 200 | `true` | `ai_generation` → `status: "disabled"`, `code: "ai_disabled"` |
| AI enabled, dependencies available | 200 | `true` | every check → `status: "ok"` |
| AI enabled, a dependency missing/unavailable | 503 | `false` | the failing check → `status: "failed"` with a stable `code` |

> **A disabled service is ready.** AI being switched off is a supported
> deployment state, not a fault. Reporting it as "not ready" would
> misdescribe a healthy service and would make an orchestrator treat a
> correctly-configured container as broken.

**The checks**

| Check name | What it verifies | Fails when |
| --- | --- | --- |
| `ai_generation` | the master switch | — (reports the disabled state) |
| `internal_token` | `INTERNAL_SERVICE_TOKEN` is set | the token is empty |
| `provider_configuration` | the provider is selected and was built | the provider is unsupported or unconfigured |
| `steam_retrieval_configuration` | Steam retrieval is enabled and built | Steam is disabled — the translation path would have no English source |
| `provider_availability` | the provider's cached `/api/tags` preflight | the provider is unreachable, timed out, or the model is missing |

**Codes**

| Code | Meaning |
| --- | --- |
| `ai_disabled` | AI generation is switched off. |
| `internal_token_not_configured` | No internal service token is configured. |
| `provider_not_configured` | The provider is not configured or not supported. |
| `steam_retrieval_not_configured` | Steam retrieval is off, so generation cannot succeed. |
| `provider_available` | The provider answered and the model is present. |
| `provider_unavailable` | The provider could not be reached. |
| `provider_model_not_found` | The configured model is not installed. |
| `provider_timeout` | The provider did not answer the availability probe in time. |
| `provider_probe_unavailable` | The provider exposes no preflight; the check was skipped. |

The probe is the provider's own **cached** `/api/tags` check — the same
mechanism the generation path uses to detect a missing model — so repeated
readiness checks do not multiply the round-trips.

### `POST /internal/descriptions/generate` — English → Vietnamese translation

Translates the **English** Steam store description of an asserted App ID into
Vietnamese prose, through the local Ollama provider. It is not part of the
public API and requires the `X-Internal-Token` header.

The request carries a product name and an App ID:

```bash
curl -X POST http://127.0.0.1:8000/internal/descriptions/generate \
  -H "Content-Type: application/json" \
  -H "X-Internal-Token: $TOKEN" \
  -d '{
    "product_name": "Echoes of the Tundra",
    "steam_app_id": 620
  }'
```

**What the route returns**

| Area | Meaning |
| --- | --- |
| `schema_version` | Always `"3"`. |
| `description` | The Vietnamese text, its server-measured token count, and its verification state. |
| `release_date` | ISO-8601 `YYYY-MM-DD` or `null`. Non-ISO spellings are dropped. |
| `platforms` | A list of platform names, or an empty list when unknown. |
| `system_requirements.minimum` | The five PC fields `os`, `processor`, `memory`, `graphics`, `storage`. |
| `system_requirements.recommended` | The same five fields, **fully independent** of `minimum`. |
| `description_source` | **Always present.** Describes the English source the model was shown. |
| `warnings` | Admin-facing warnings, each with a stable `code`. |
| `evidence` | The records the service minted from the retrieved Steam payload. |
| `model` | Provider, model id, prompt version, duration. |

**The translated description is never `verified`**

A translation that completed is not a fact that was checked: the service
translates, it does not compare the translation against the source. The
contract enforces this — a payload that claims `verified` is rejected
outright rather than being quietly downgraded, and the status is always
`unverified`.

**The `description_source` block**

The block is **service-owned**: it describes the *input* the model was shown,
not anything the model produced. It names the Steam field the primary blocks
came from, the supplementary fields that contributed, the fields that were
consulted but carried nothing, the block count, the measured token count, and
whether the source was considered sufficient.

**The `warnings` collection**

Every warning carries a **stable code** and a severity. A consumer should
branch on `code`, never on the message.

| Code | Meaning |
| --- | --- |
| `source_truncated` | The source was cut at a whole-block boundary to fit the source budget. |
| `source_insufficient` | The selected source carried too little material to support the target length. |
| `translation_below_target` | The translation came out below the soft target range. It is faithful and unpadded. |
| `description_over_ceiling` | The translation exceeded the hard ceiling and the call failed. |
| `source_block_dropped` | At least one source block did not fit inside the source budget. |

There is deliberately **no** `source_missing` code: the no-description path is
a controlled HTTP error, not a successful response, so a warning code for it
could never appear in a delivered body.

**Optional Steam retrieval**

The retrieval only happens when `STEAM_RETRIEVAL_ENABLED=true` (the default is
`false`, so the service never reaches out to Steam unless an operator opts
in). The switch affects the translation route only.

When the retrieved title does not match the supplied product name, the call
fails with **HTTP 409** (`steam_identity_mismatch`): the retrieved facts
describe a *different* product, and attaching them would be worse than
failing.

**Error responses**

| HTTP | `code` | When |
| --- | --- | --- |
| 401 | `unauthorized` | The internal token is missing or invalid. |
| 404 | `steam_not_found` | The App ID identifies no retrievable Steam app. |
| 409 | `steam_identity_mismatch` | The retrieved title differs from the supplied product name. |
| 413 | `request_too_large` | The request or the assembled provider input exceeds the configured size limit. |
| 422 | `invalid_request` | The request payload is invalid. |
| 499 | `generation_cancelled` | The caller went away before the generation completed. See **Request cancellation** below. |
| 500 | `service_not_initialised` | The lifespan handler could not initialise the service. |
| 500 | `internal_token_not_configured` | The server has no internal token configured. |
| 502 | `provider_model_not_found` | The configured local model is not installed in Ollama. |
| 502 | `provider_unavailable` | Ollama is unreachable, timed out, or returned an error. |
| 502 | `invalid_provider_output` | Ollama returned malformed JSON or a payload that violates the schema. |
| 502 | `steam_unavailable` | Steam could not be reached, or published no translatable description. |
| 503 | `generation_disabled` | `AI_GENERATION_ENABLED` is `false`. |
| 503 | `provider_not_configured` | The selected provider is not configured for structured generation. |
| 504 | `provider_timeout` | Ollama did not respond before the configured timeout. |

> **No automatic regeneration.** The service calls the model exactly once per
> request. A translation that comes out short is reported with a warning and
> returned as-is; it is never padded, and it is never regenerated.

#### Request cancellation

The translation route is cancellable. If the caller closes the connection
before the generation finishes, the service stops the upstream generation
instead of running it to completion for nobody.

**Why the upstream request is streamed**

The provider calls Ollama with `"stream": true` and consumes the response as
NDJSON. This is deliberate, and it is what makes a cancellation possible at
all.

With a non-streaming request the whole answer arrives in one response body.
The client learns nothing until the model has finished, and there is no point
at which it can intervene: closing the socket would abort the *download*, not
the *inference*, and Ollama would keep generating to its own conclusion. With
`stream: true` the model emits its output incrementally, so the service can
observe the cancellation signal *while the model is still working* and close
the connection at once. Ollama detects the closed connection and stops.

The streamed form is invisible to API consumers. The service accumulates the
message deltas and presents them to the parser in the same envelope shape the
non-streaming form returned, so the extraction path, the fence stripping and
the diagnostics are unchanged — and the **response payload and status codes
are identical either way**.

**How the disconnection is detected**

The route handler is `async`, and the blocking generation runs in a worker
thread (`asyncio.to_thread`). That is what makes the cancellation observable:
a blocking generation would otherwise occupy the event loop, and nothing
could watch the connection while the model worked.

A background watcher task reads the ASGI receive channel directly and waits
for an `http.disconnect` message. When it sees one, it sets a cancellation
event. The watcher deliberately does **not** use `request.is_disconnected()`:
that helper consumes the receive channel through a cancelled `anyio` scope,
and the cancellation it installs is indistinguishable from a cancellation of
the watcher itself — the watcher survives it and keeps polling, while the
handler waits on a watcher that never stops. Reading the channel directly
keeps the two concerns apart.

The watcher is always stopped in the handler's `finally` block, on every
path. A successful generation never leaves a background task polling the
connection.

**The cancellation checkpoints**

The signal is checked at every boundary the service controls:

| Checkpoint | Effect |
| --- | --- |
| Before the Steam retrieval | A cancelled request never starts a network call to Steam. |
| Before the provider call | A cancelled request never starts a generation. |
| Between every streamed chunk | The abort lands within one chunk of the signal, while the model is still generating. Leaving the response block closes the socket, and Ollama stops. |
| After the provider returns | A cancellation that landed mid-generation still produces no result. |

**What the caller sees — HTTP 499**

A cancelled generation raises the domain error `GenerationCancelledError`,
which carries `http_status = 499` and `public_code = "generation_cancelled"`.
The dedicated handler returns the standard error envelope:

```json
{ "code": "generation_cancelled", "message": "The generation was cancelled before it completed." }
```

**499 is Nginx's non-standard "client closed request" status.** It is not in
the successful range, and it is not a server fault — it must not be confused
with an upstream failure. The service therefore reports a cancellation as its
own status and code, separately from `provider_timeout` (504) and
`provider_unavailable` (502).

The error envelope contains **only** `code` and `message`. The internal
exception text is never echoed to the caller.

> **A cancelled generation is not a failed generation.** The cause is the
> caller's intent, not the provider's health. It is not classified as a
> retryable upstream outage, and the service does **not** regenerate it —
> a retry would start a generation nobody asked for. A cancelled request
> never returns a partial or successful response: a cancelled generation
> produced no description, and a `200` with an empty body would be
> indistinguishable from a real translation.

**Scope and limits**

* The **only** trigger is the caller disconnecting. There is no
  server-side deadline, no per-request timeout that cancels a generation, and
  no administrative cancel endpoint. The provider's own request timeout still
  applies and is reported as `provider_timeout` (504), not as a cancellation.
* A cancellation is observed at the checkpoints above, so the abort is
  prompt but not instantaneous. The provider call is only passed the
  cancellation event when the callable actually accepts it; a provider that
  does not accept it cannot abort the upstream request, and the cancellation
  then takes effect at the next boundary the service controls.
* When the caller has already disconnected, the `499` response usually has
  nowhere to go — the connection is gone. The status and code are what the
  service produces; whether a given client observes them depends on how the
  disconnect happened.

**For operators**

* A cancelled request is logged as `client_disconnected generation_cancelled`
  by the watcher, and as `generation_cancelled` or `ollama_generation_cancelled`
  by the service and provider layers.
* A rising count of cancellations usually means a **client-side timeout** on
  the caller, not a provider problem. It is a distinct signal from `502` /
  `504` and should not be read as an outage.
* Because the upstream generation is aborted, a cancellation also **frees the
  local Ollama server** instead of leaving it to finish a generation whose
  result is discarded.

### `POST /internal/steam/search` — Steam Store Search

Looks up candidate Steam apps for a game title. It is not part of the public
API and requires the `X-Internal-Token` header.

```bash
curl -X POST http://127.0.0.1:8000/internal/steam/search \
  -H "Content-Type: application/json" \
  -H "X-Internal-Token: $TOKEN" \
  -d '{ "query": "Portal 2" }'
```

**A search result is a candidate, not a fact.** The endpoint exposes only what
a caller needs to *pick* a candidate:

| Field | Meaning |
| --- | --- |
| `app_id` | The Steam App ID the `appdetails` endpoint accepts. |
| `name` | The candidate's title as Steam reports it. |
| `type` | Steam's raw type string. Informational only — it does not distinguish a full game from a demo or a soundtrack. |
| `tiny_image` | The capsule image URL, when Steam reports one. |

The price block, the metascore, the platform flags and the streaming-video
flag are deliberately **not** exposed. They are product facts, and a search
result is not a source of product facts.

The response also carries `total` (how many matches Steam reported — it may
exceed the number of returned candidates), `candidate_count`, `invalid_count`
(items discarded for carrying no usable App ID or title) and `truncated_count`
(valid candidates dropped because the candidate cap had been reached).

The route is disabled when `STEAM_RETRIEVAL_ENABLED=false`, and the same
query is rate-limited by a short in-memory cooldown.

**Error responses**

| HTTP | `code` | When |
| --- | --- | --- |
| 401 | `unauthorized` | The internal token is missing or invalid. |
| 422 | `invalid_request` | The query is missing, empty or too long. |
| 429 | `steam_search_cooldown` | The same query was searched too recently. |
| 429 | `steam_rate_limited` | Steam itself is rate-limiting the request. |
| 500 | `service_not_initialised` | The lifespan handler could not initialise the service. |
| 500 | `internal_token_not_configured` | The server has no internal token configured. |
| 502 | `steam_search_unavailable` | Steam could not be reached or returned an unusable response. |
| 503 | `steam_search_disabled` | `STEAM_RETRIEVAL_ENABLED` is `false`. |

---

## Running the tests

```powershell
# From the repository root, with the virtual environment activated
python -m pytest HotWaterGas_AI
```

Pytest is configured by `HotWaterGas_AI/pytest.ini`. Tests live under
`HotWaterGas_AI/tests/`. **No network access, no provider credential, no paid
API, no live Ollama server and no database are required.** Every test that
needs a provider builds a fake or mocks the transport; the real Ollama
server is never called.

The current test suite covers:

* `test_config.py` — default values, boolean coercion, repr safety, the removal of the structured-draft settings, and the legacy environment-variable aliases.
* `test_config_provider.py` — provider selection, Ollama defaults, timeout bounds, repr safety.
* `test_health.py` — `/health` status, JSON shape, no secret leakage.
* `test_readiness.py` — `/ready` across all three states (AI disabled, AI enabled and ready, AI enabled but not ready), the no-inference / no-external-call guarantee, and the absence of sensitive values.
* `test_startup.py` — the FastAPI app boots without a provider credential.
* `test_description_fields.py` — the version-neutral shared field value objects and their pinned schema identities.
* `test_validators.py` — output text normalisation, word counting, hard ceiling.
* `test_auth.py` — internal-token dependency, constant-time comparison, ASCII-only.
* `test_errors.py` — error class → HTTP status / public code mapping.
* `test_errors_http.py` — the shared HTTP error helpers and auth handlers.
* `test_ollama_provider.py` — Ollama request construction, structured parsing, error mapping, model check, sanitised errors.
* `test_steam_retriever.py` — the Steam HTTP boundary: timeouts, content types, size caps, no retry.
* `test_steam_evidence_mapping.py` — the mapping from a Steam payload to facts and evidence.
* `test_steam_deterministic_facts.py` — the deterministic facts derived from a Steam payload.
* `test_steam_search.py` — the Steam Store Search service layer.
* `test_steam_search_endpoint.py` — the Steam Store Search route, its auth and its contract.
* `test_description_pipeline.py` — the translation pipeline and its contract.
* `test_offline_guards.py` — self-checks on the egress and dotenv guards that keep the suite offline.

---

## Manual smoke test — local Ollama

> This is a **local, free** call. It requires a running Ollama server with
> `qwen3:8b` pulled. It is **not** part of the automated test suite.

### 1. Start Ollama and confirm the model

```powershell
ollama serve
Invoke-RestMethod http://127.0.0.1:11434/api/tags | ConvertTo-Json -Depth 3
```

### 2. Configure the service

```ini
APP_ENV=development
AI_GENERATION_ENABLED=true
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL_ID=qwen3:8b
OLLAMA_REQUEST_TIMEOUT_SECONDS=120
INTERNAL_SERVICE_TOKEN=a-strong-ascii-secret
```

### 3. Start the service

```powershell
python -m uvicorn app.main:app --port 8000
```

### 4. Request a translation

Use a fictional, non-sensitive product:

```powershell
$token = "a-strong-ascii-secret"
$body = @'
{
  "product_name": "Echoes of the Tundra",
  "steam_app_id": 620
}
'@
Invoke-RestMethod `
  -Method Post `
  -Uri "http://127.0.0.1:8000/internal/descriptions/generate" `
  -ContentType "application/json" `
  -Headers @{ "X-Internal-Token" = $token } `
  -Body $body
```

### 5. Verify the response

* HTTP 200 with `schema_version == "3"`.
* `description.verification.status` is `unverified`. The service
  translates; it never claims the translation was checked.
* `description.word_count` is the server's own count of the text it
  shipped, and `within_target_range` says whether it sits inside the
  soft target range.
* `description_source` is present, and it describes the **source**:
  `primary_field`, `block_count`, `source_bytes` and `source_sufficient`
  are properties of the English text, not of the translation.
* `warnings` is present. A short translation produces a
  `translation_below_target` warning; the text is returned as-is and is
  never padded.
* `system_requirements.minimum` and `.recommended` are independent, and
  only the **PC** tier is mapped: Steam's macOS and Linux requirements
  are never read.
* The response body contains neither the internal token nor any price,
  key, or payment information.

### Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| HTTP 502 with `code: provider_unavailable` | Ollama is not running, or `OLLAMA_BASE_URL` is wrong. Check `http://127.0.0.1:11434/api/tags`. |
| HTTP 502 with `code: provider_model_not_found` | `qwen3:8b` is not pulled. Run `ollama pull qwen3:8b`. |
| HTTP 504 with `code: provider_timeout` | Local inference exceeded `OLLAMA_REQUEST_TIMEOUT_SECONDS`. Raise it, or use a smaller model. |
| HTTP 502 with `code: invalid_provider_output` | The model returned malformed JSON or violated the schema. The raw content is not logged; check the server log for the `schema_violation` warning. |
| HTTP 503 with `code: provider_not_configured` | `LLM_PROVIDER` is not `ollama`, or `OLLAMA_MODEL_ID` is empty. |

---

## Cost, quotas, and rate limits

The service applies conservative input and output bounds appropriate for
short product descriptions. The current defaults are:

* Max words per description: **1200** (hard ceiling; a longer one is
  rejected, never truncated).
* Max tokens per Ollama call: **4096**.
* Per-request timeout: **120 seconds** (local Ollama).
* Max request payload: **8 192 bytes**.
* Max provider input: **32 768 bytes**.

These are application-level safety nets. **They are not a billing limit.**
The generation path is served by a **local** Ollama model, so it incurs
no per-token cost and calls no external or paid API. The local provider
maps every upstream status of 400 or above to a `502 provider_unavailable`,
so an upstream rate limit surfaces as a 502 and never as a 429.

### HTTP 429 has two meanings

The GroqCloud provider is the one exception to the paragraph above: it can
answer HTTP 429 with `code: rate_limited`. That single status covers two
different situations, and they are not distinguished on the wire:

* **Groq is throttling the account** — too many requests or tokens for the
  plan. Waiting helps.
* **This process has no concurrency capacity** — `GROQ_MAX_CONCURRENCY`
  (default 2) generations are already in flight, so the new request is
  refused immediately rather than queued. Here a 429 means *this instance
  is busy*, not that the account was rate-limited, and an immediate retry
  will keep failing until one of the in-flight generations finishes.

Both are deliberately the same response, so a client can keep treating 429
as "retry shortly" without knowing which happened. The distinction is
recorded in the service log (`groq_rate_limited` versus
`groq_concurrency_limit_reached`). The limit is per process and in memory:
it is not shared between instances.

## What is intentionally NOT implemented yet

* No integration with the React frontend or the ASP.NET Core backend for the
  translation route.
* No **name-based disambiguation** of a Steam App ID. When the retrieved
  title does not match the requested product, the call fails with HTTP 409
  rather than searching for the right app; explicit disambiguation is a
  separate design task.
* No **second LLM verifier** and no semantic verification. The translation
  path never marks a translation `verified`: a translation that completed
  is not a fact that was checked.
* No **correction retries**. The service never regenerates: one provider
  call per request.
* No multi-agent systems, no RAG, no vector databases.
* No automatic saving or publishing of generated descriptions.
* No regeneration loops. One provider call per request.
* No Docker image (will be added when the deployment host is chosen).
* No CI workflow (will be added when one is selected).
* No production deployment configuration.

These are deliberate omissions and will be addressed in later phases per the
project feature checklist.

---

## Project layout

```
HotWaterGas_AI/
├── .env.example
├── .gitignore
├── README.md
├── pytest.ini
├── requirements.txt
├── app/
│   ├── __init__.py
│   ├── config.py                 # Pydantic Settings, provider selection, bounds
│   ├── errors.py                 # Domain exceptions → HTTP status mapping
│   ├── errors_http.py            # shared HTTP error helpers + auth handlers
│   ├── logging_config.py         # Safe root-logger configuration
│   ├── main.py                   # FastAPI app factory + lifespan
│   ├── readiness.py               # readiness evaluation (the decision)
│   ├── providers/
│   │   ├── __init__.py           # provider factory (LLM_PROVIDER selection)
│   │   ├── base.py               # StructuredProvider protocol
│   │   └── ollama.py             # local Ollama wrapper, structured output
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── steam.py              # Steam appdetails HTTP boundary (optional)
│   │   ├── steam_mapper.py       # Steam payload → facts + evidence
│   │   ├── steam_models.py       # retrieval result types
│   │   ├── steam_search.py        # Steam Store Search HTTP boundary
│   │   ├── steam_search_mapper.py # Steam search payload → search results
│   │   ├── steam_search_models.py # Steam Search result types
│   │   └── description_source.py # description source: HTML → blocks, dedup, budget
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── description_fields.py # version-neutral shared field value objects
│   │   ├── description.py       # translation contract
│   │   └── steam_search.py       # Steam Search request/response models
│   ├── validators/
│   │   ├── __init__.py
│   │   └── output.py             # deterministic text validation
│   ├── services/
│   │   ├── __init__.py
│   │   ├── prompts.py            # translation-only prompt assembly
│   │   └── generation.py         # English→Vietnamese translation orchestrator
│   ├── dependencies/
│   │   ├── __init__.py
│   │   └── auth.py               # require_internal_token dependency
│   └── routers/
│       ├── __init__.py
│       ├── health.py             # GET /health
│       ├── readiness.py          # GET /ready
│       ├── descriptions.py       # POST /internal/descriptions/generate
│       └── steam_search.py       # POST /internal/steam/search
└── tests/
    ├── __init__.py
    ├── conftest.py               # fixtures + offline egress / dotenv guards
    ├── fixtures/steam/           # canned Steam payloads (no network)
    │   └── README.md             # fixture provenance (source URL, locale, date)
    ├── test_config.py
    ├── test_health.py
    ├── test_readiness.py
    ├── test_startup.py
    ├── test_description_fields.py
    ├── test_validators.py
    ├── test_auth.py
    ├── test_errors.py
    ├── test_errors_http.py
    ├── test_ollama_provider.py
    ├── test_steam_retriever.py
    ├── test_steam_evidence_mapping.py
    ├── test_steam_deterministic_facts.py
    ├── test_steam_search.py
    ├── test_steam_search_endpoint.py
    ├── test_description_pipeline.py
    └── test_offline_guards.py
```
