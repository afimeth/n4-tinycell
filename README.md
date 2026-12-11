# n4-tinycell

**Status: proof of concept.**

A tiny OpenAI-compatible HTTP server (Deno 2) in front of
[llm.asm](https://github.com/alesha-pro/llm.asm), a Qwen3-0.6B (Q8) inference
engine written in pure x86-64 assembly. It shows that a CPU-only, single-binary
model can be dropped behind a standard chat API and used as a small "cell", for
example as a request router.

## What it demonstrates

- `POST /v1/chat/completions` (streaming over SSE or not), `GET /v1/models`, `GET /health`
- One engine job at a time with a bounded queue; requests beyond the queue get
  `503` (load shedding) instead of piling up on a CPU-bound engine
- Chat history and system prompts folded into one prompt (llm.asm is single-shot);
  `/think` and `/no_think` tags toggle the engine's thinking mode
- `router-prompt.txt`: an example system prompt that turns the model into a
  four-way request classifier (code / vision / search / chat, English and Turkish)

## How it works

`main.ts` spawns the llm.asm binary per request with the model path, prompt,
token limit and sampling flags, reads stdout as the answer (forwarded chunk by
chunk when streaming) and parses stderr for prefill/decode timing, which it
returns in `usage` and a `tinycell` stats field.

## Run

Requirements: Deno 2, an llm.asm build and its converted model file, and an
x86-64 CPU with AVX2, FMA and F16C.

```sh
cp .env.example .env          # edit paths/threads as needed
set -a; . ./.env; set +a
deno run --allow-net --allow-env=TINYCELL_BIN,TINYCELL_MODEL,TINYCELL_MODEL_ID,TINYCELL_THREADS,TINYCELL_PORT,TINYCELL_MAX_QUEUE,TINYCELL_MAX_TOKENS --allow-run main.ts
```

Or build a single binary:

```sh
deno compile --allow-net=0.0.0.0 --allow-env --allow-run --no-prompt -o n4-tinycell main.ts
```

Try it:

```sh
curl -s localhost:8796/v1/chat/completions -H 'content-type: application/json' \
  -d "{\"messages\":[{\"role\":\"system\",\"content\":$(jq -Rs . < router-prompt.txt)},
       {\"role\":\"user\",\"content\":\"why does my python script crash\"}]}"
```

## Configuration

All settings come from environment variables; see `.env.example`
(`TINYCELL_BIN`, `TINYCELL_MODEL`, `TINYCELL_MODEL_ID`, `TINYCELL_THREADS`,
`TINYCELL_PORT`, `TINYCELL_MAX_QUEUE`, `TINYCELL_MAX_TOKENS`).
The server listens on `0.0.0.0`; put it behind your own network controls.
