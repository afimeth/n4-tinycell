// n4-tinycell: OpenAI-compatible HTTP front for llm.asm (Qwen3-0.6B, pure x86-64 asm).
// One CPU-bound engine per cell: one job runs at a time, a short queue waits, the rest gets 503.

const env = (k: string, d: string) => Deno.env.get(k) ?? d;
const BIN = env("TINYCELL_BIN", "/opt/tinycell/asm-llm");
const MODEL = env("TINYCELL_MODEL", "/opt/tinycell/qwen3-0.6b-q8_0.asmbin");
const MODEL_ID = env("TINYCELL_MODEL_ID", "qwen3-0.6b-asm");
const THREADS = Number(env("TINYCELL_THREADS", "8"));
const PORT = Number(env("TINYCELL_PORT", "8796"));
const MAX_QUEUE = Number(env("TINYCELL_MAX_QUEUE", "4"));
const MAX_TOKENS = Number(env("TINYCELL_MAX_TOKENS", "512"));

type Msg = { role: string; content: string | { type: string; text?: string }[] };
type Req = {
  model?: string;
  messages?: Msg[];
  max_tokens?: number;
  temperature?: number;
  top_p?: number;
  seed?: number;
  stream?: boolean;
};

// --- one-at-a-time gate with bounded queue (load shedding) ---
let busy = false;
const waiters: (() => void)[] = [];
let served = 0, shed = 0;

async function acquire(): Promise<boolean> {
  if (!busy) return (busy = true);
  if (waiters.length >= MAX_QUEUE) return false;
  await new Promise<void>((r) => waiters.push(r));
  return true;
}
function release() {
  const next = waiters.shift();
  if (next) next();
  else busy = false;
}

function text(c: Msg["content"]): string {
  return typeof c === "string" ? c : c.map((p) => p.text ?? "").join("");
}

// llm.asm is single-shot per call: fold the conversation into one user prompt.
function buildPrompt(messages: Msg[]): { prompt: string; think: boolean } {
  const sys = messages.filter((m) => m.role === "system").map((m) => text(m.content));
  const turns = messages.filter((m) => m.role !== "system");
  const last = turns.at(-1);
  if (!last || last.role !== "user") throw new Error("last message must be from the user");
  let prompt = text(last.content);
  const history = turns.slice(0, -1).map((m) => `${m.role}: ${text(m.content)}`);
  if (history.length) prompt = `Conversation so far:\n${history.join("\n")}\n\nuser: ${prompt}`;
  if (sys.length) prompt = `${sys.join("\n")}\n\n${prompt}`;
  const think = /\/think\b/.test(prompt) && !/\/no_think\b/.test(prompt);
  prompt = prompt.replace(/\/(no_)?think\b/g, "").trim();
  return { prompt, think };
}

function args(r: Req, prompt: string, think: boolean): string[] {
  const n = Math.max(1, Math.min(r.max_tokens ?? 256, MAX_TOKENS));
  const a = ["-m", MODEL, "-p", prompt, "-n", String(n), "-t", String(THREADS)];
  if (think) a.push("--think");
  if (r.temperature && r.temperature > 0) {
    a.push("--temp", String(r.temperature), "--topp", String(r.top_p ?? 0.95));
    if (r.seed !== undefined) a.push("--seed", String(r.seed >>> 0));
  }
  return a;
}

function stats(stderr: string) {
  const pre = stderr.match(/prefill: (\d+) tok in ([\d.]+) ms/);
  const dec = stderr.match(/decode : (\d+) tok in ([\d.]+) ms \(([\d.]+) tok\/s/);
  return {
    prompt_tokens: pre ? Number(pre[1]) : 0,
    completion_tokens: dec ? Number(dec[1]) : 0,
    prefill_ms: pre ? Number(pre[2]) : null,
    decode_tok_s: dec ? Number(dec[3]) : null,
  };
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
const err = (msg: string, status: number, type = "invalid_request_error") =>
  json({ error: { message: msg, type } }, status);

async function complete(r: Req): Promise<Response> {
  let p: { prompt: string; think: boolean };
  try {
    p = buildPrompt(r.messages ?? []);
  } catch (e) {
    return err((e as Error).message, 400);
  }
  if (!(await acquire())) {
    shed++;
    return err("tinycell busy, queue full", 503, "overloaded");
  }
  const id = `chatcmpl-${crypto.randomUUID()}`;
  const created = Math.floor(Date.now() / 1000);
  let child: Deno.ChildProcess;
  try {
    child = new Deno.Command(BIN, { args: args(r, p.prompt, p.think), stdout: "piped", stderr: "piped" })
      .spawn();
  } catch (e) {
    release();
    return err(`engine spawn failed: ${(e as Error).message}`, 500, "server_error");
  }
  const stderrP = new Response(child.stderr).text();
  const done = () => { served++; release(); };

  if (!r.stream) {
    try {
      const out = await new Response(child.stdout).text();
      const st = await child.status;
      const s = stats(await stderrP);
      if (!st.success) return err(`engine exit ${st.code}`, 500, "server_error");
      return json({
        id, object: "chat.completion", created, model: MODEL_ID,
        choices: [{ index: 0, message: { role: "assistant", content: out.trimEnd() }, finish_reason: "stop" }],
        usage: { prompt_tokens: s.prompt_tokens, completion_tokens: s.completion_tokens,
          total_tokens: s.prompt_tokens + s.completion_tokens },
        tinycell: { prefill_ms: s.prefill_ms, decode_tok_s: s.decode_tok_s, threads: THREADS },
      });
    } finally {
      done();
    }
  }

  // SSE streaming: forward stdout chunks as deltas, UTF-8 safe across chunk splits.
  const enc = new TextEncoder();
  const chunk = (delta: object, finish: string | null) =>
    enc.encode(`data: ${JSON.stringify({ id, object: "chat.completion.chunk", created, model: MODEL_ID,
      choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`);
  const body = new ReadableStream<Uint8Array>({
    async start(ctl) {
      try {
        ctl.enqueue(chunk({ role: "assistant" }, null));
        const dec = new TextDecoder();
        for await (const b of child.stdout) {
          const t = dec.decode(b, { stream: true });
          if (t) ctl.enqueue(chunk({ content: t }, null));
        }
        const tail = dec.decode();
        if (tail) ctl.enqueue(chunk({ content: tail }, null));
        await child.status;
        ctl.enqueue(chunk({}, "stop"));
        ctl.enqueue(enc.encode("data: [DONE]\n\n"));
        await stderrP;
        ctl.close();
      } catch (e) {
        ctl.error(e);
      } finally {
        done();
      }
    },
    cancel() {
      try { child.kill("SIGKILL"); } catch { /* already gone */ }
    },
  });
  return new Response(body, { headers: { "content-type": "text/event-stream", "cache-control": "no-cache" } });
}

Deno.serve({ port: PORT, hostname: "0.0.0.0" }, async (req) => {
  const { pathname } = new URL(req.url);
  if (req.method === "GET" && pathname === "/health")
    return json({ ok: true, busy, queued: waiters.length, served, shed, model: MODEL_ID, threads: THREADS });
  if (req.method === "GET" && pathname === "/v1/models")
    return json({ object: "list", data: [{ id: MODEL_ID, object: "model", owned_by: "n4-tinycell" }] });
  if (req.method === "POST" && pathname === "/v1/chat/completions") {
    let r: Req;
    try {
      r = await req.json();
    } catch {
      return err("body must be JSON", 400);
    }
    return complete(r);
  }
  return err("not found", 404);
});
