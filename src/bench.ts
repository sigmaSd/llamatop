// The test a run is measured with: three things people do with a model, always the same, so two runs compare
// wherever they were measured. Its answers are thrown away; only llama.cpp's own timings are kept.
//   read    a long prompt (about 5 000 tokens of code), as a coding agent sends
//   write   an answer about that code, up to 512 tokens
//   edit    a 77-line file written back with a small change: where guessing from repeats (ngram-mod) shows, which
//           doubles this and does nothing for the answer above (~/dev/llm-bench, December 2026)
// The sampling is the test's, whatever the run sets, since it changes how many of the guessed words are right: the answer
// with llama.cpp's usual one (at temperature 0 a drafter looked half again as fast as it is in use: Muse Glimmer with
// DFlash, 45 tok/s for 35), the file with the likeliest word each time, as edits need. As little thinking as the model
// allows. Each part is done twice, a third time when the two differ by more than a tenth, and the middle one counts.
//
// The texts (bench-texts.json) are copies of two of llamatop's own files as they were in December 2026. They, the
// questions and the limits are the test: change any and TEST goes up, since the figures no longer compare.

import { cpus } from "node:os";
import texts from "./bench-texts.json" with { type: "json" };
import type { SharedRun } from "./record.ts";

export const TEST = 1;

/** The context the test needs: its longest prompt and answer, for any tokenizer. */
export const CONTEXT = 8192;

const CODE = `You are a coding agent. This is a file of the project:\n\n\`\`\`ts\n${texts.read}\`\`\``;
const FILE = `You are a coding agent. This is src/ffmpeg.ts:\n\n\`\`\`ts\n${texts.edit}\`\`\``;
const ANSWER = [
  { role: "system", content: CODE },
  {
    role: "user",
    content: "Explain in detail what this file does, part by part, and what could go wrong in each part.",
  },
];
const EDIT = [
  { role: "system", content: FILE },
  {
    role: "user",
    content:
      "Make findFfmpeg return an object { path, dir } instead of the path alone, and update the Ffmpeg class to match. Reply with the complete updated file in one ```ts code block, nothing else.",
  },
];
const USUAL = { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05, repeat_penalty: 1 };
const LIKELIEST = { temperature: 0, top_k: 1, repeat_penalty: 1 };
/** An answer isn't waited for longer than this: a slow computer's speed is known by then. */
const LONGEST_MS = 120_000;

export type Results = SharedRun["results"];

/** Where the test is: step `step` of `steps`, in words. */
export interface Step {
  step: number;
  steps: number;
  what: string;
}

export interface BenchOptions {
  /** What turns the model's thinking off, or down (thinkingOff). */
  template?: Record<string, unknown>;
  signal?: AbortSignal;
  onStep?: (s: Step) => void;
  /** Waited for before each request, while the server has nothing to do: what else the computer does shows then. */
  between?: () => Promise<void>;
}

/** The efforts from least to most (src/gateway.ts has the same). */
const EFFORTS = ["off", "none", "minimal", "low", "medium", "high", "xhigh", "max"];

/** The template arguments that make a model think the least it can, from what its template reads (src/models.ts). */
export function thinkingOff(m?: { thinkingSwitch?: boolean; efforts?: string[] }): Record<string, unknown> {
  const least = EFFORTS.find((e) => m?.efforts?.includes(e));
  return {
    ...(m?.thinkingSwitch ? { enable_thinking: false } : {}),
    ...(least ? { reasoning_effort: least } : {}),
  };
}

interface Timings {
  prompt_n?: number;
  prompt_ms?: number;
  predicted_n?: number;
  predicted_ms?: number;
  draft_n?: number;
  draft_n_accepted?: number;
}

/** One request, streamed (a long read says how far it is, so the connection isn't taken for dead); its timings. */
async function ask(
  server: { port: number; key: string },
  messages: unknown[],
  most: number,
  sampling: Record<string, number>,
  options: BenchOptions,
): Promise<Required<Timings>> {
  const r = await fetch(`http://127.0.0.1:${server.port}/v1/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json", authorization: `Bearer ${server.key}` },
    body: JSON.stringify({
      messages,
      max_tokens: most,
      t_max_predict_ms: LONGEST_MS,
      ...sampling,
      cache_prompt: false,
      stream: true,
      return_progress: true,
      ...(Object.keys(options.template ?? {}).length ? { chat_template_kwargs: options.template } : {}),
    }),
    signal: options.signal ?? null,
  });
  if (!r.ok || !r.body) throw new Error(`the server answered ${r.status}: ${(await r.text()).slice(0, 200)}`);
  let timings: Timings | undefined;
  let rest = "";
  const decoder = new TextDecoder();
  for await (const chunk of r.body) {
    rest += decoder.decode(chunk as Uint8Array, { stream: true });
    const lines = rest.split("\n");
    rest = lines.pop() ?? "";
    for (const line of lines) {
      if (!line.startsWith("data: {")) continue;
      const e = JSON.parse(line.slice(6)) as { timings?: Timings; error?: { message?: string } };
      if (e.error) throw new Error(e.error.message ?? "the server failed");
      if (e.timings) timings = e.timings;
    }
  }
  if (!timings?.predicted_n || !timings.predicted_ms || !timings.prompt_n || !timings.prompt_ms)
    throw new Error("this llama.cpp build doesn't say how long its answers take");
  return { draft_n: 0, draft_n_accepted: 0, ...timings } as Required<Timings>;
}

/** Above this, what else runs on the computer shows in the figures (a build, a video being made). */
export const BUSY = 15;

/** How much of the processor is in use while the server has nothing to do: look() at each such moment, then percent().
 * `times`: the processor's counters; a test gives its own. */
export function busyWatch(times = () => cpus().map((c) => c.times), ms = 500) {
  const wait = (n: number) => new Promise((r) => setTimeout(r, n));
  const sum = () => {
    let idle = 0;
    let all = 0;
    for (const t of times()) {
      idle += t.idle;
      all += t.user + t.nice + t.sys + t.idle + t.irq;
    }
    return { idle, all };
  };
  let idle = 0;
  let all = 0;
  return {
    async look() {
      await wait(ms / 5); // the server's own threads settle
      const before = sum();
      await wait(ms);
      const after = sum();
      idle += after.idle - before.idle;
      all += after.all - before.all;
    },
    percent: () => (all > 0 ? Math.min(100, Math.max(0, Math.round((1 - idle / all) * 100))) : undefined),
  };
}

const speed = (tokens: number, ms: number) => (tokens * 1000) / ms;
/** To a tenth, or a hundredth below 10: 0.42 tok/s isn't 0.4. */
const tidy = (n: number) => (n < 10 ? Math.round(n * 100) / 100 : Math.round(n * 10) / 10);

/** The middle value (of two, halfway). */
export function median(values: number[]): number {
  const v = [...values].sort((a, b) => a - b);
  const mid = v.length >> 1;
  return v.length % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2;
}

/** Measure a running server. Throws when it can't be: stopped (`signal`), too little context, an answer cut short. */
export async function measure(
  server: { port: number; key: string },
  options: BenchOptions = {},
): Promise<Results> {
  const steps = 5;
  const say = (step: number, what: string) => options.onStep?.({ step, steps, what });

  // not counted: the first answer of a server also prepares the card
  say(1, "Warming up");
  await options.between?.();
  await ask(server, [{ role: "user", content: "Say hi." }], 16, LIKELIEST, options);

  const twice = async (
    first: number,
    what: string,
    messages: unknown[],
    most: number,
    sampling: Record<string, number>,
  ) => {
    const all: Required<Timings>[] = [];
    const one = async () => {
      await options.between?.();
      const t = await ask(server, messages, most, { ...sampling, seed: all.length + 1 }, options);
      if (t.predicted_n < 32)
        throw new Error(`the model wrote only ${t.predicted_n} words of an answer: too few to measure`);
      all.push(t);
      return speed(t.predicted_n, t.predicted_ms);
    };
    say(first, what);
    const a = await one();
    say(first + 1, `${what}, again`);
    const b = await one();
    if (Math.abs(a - b) > 0.1 * Math.min(a, b)) {
      say(first + 1, `${what}, once more (the first two differ)`);
      await one();
    }
    const guessed = all.reduce((n, t) => n + t.draft_n, 0);
    const kept = all.reduce((n, t) => n + t.draft_n_accepted, 0);
    return {
      read: {
        tokens: all[0].prompt_n,
        tps: tidy(median(all.map((t) => speed(t.prompt_n, t.prompt_ms)))),
      },
      wrote: {
        tokens: Math.round(median(all.map((t) => t.predicted_n))),
        tps: tidy(median(all.map((t) => speed(t.predicted_n, t.predicted_ms)))),
        kept: guessed ? Math.round((kept / guessed) * 100) : null,
      },
    };
  };
  const answer = await twice(2, "Reading code and explaining it", ANSWER, 512, USUAL);
  const edit = await twice(4, "Writing a file back with a change", EDIT, 2000, LIKELIEST);
  await options.between?.();
  return { read: answer.read, write: answer.wrote, edit: edit.wrote };
}
