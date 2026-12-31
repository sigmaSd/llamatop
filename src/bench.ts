// The test a run is measured with: three things people do with a model, always the same, so two runs compare
// wherever they were measured. Its answers are thrown away; only llama.cpp's own timings are kept.
//   read    a long prompt (about 10 000 tokens of code), as a coding agent sends
//   write   answers about that code, up to 512 tokens each, in one conversation: its writing has all of it behind it,
//           as an agent's has, and some engines slow down there
//   edit    two files of about 70 lines, each written back with a small change: where guessing from repeats (ngram-mod)
//           shows
// Nothing is asked twice: ngram-mod remembers what it wrote for as long as the server runs, so the same file asked again
// is a copy of its first answer, not a rewriting (test 1 did that: Muse Glimmer, 94 tok/s the first time, 150 the second).
// The sampling is the test's, whatever the run sets, since it changes how many of the guessed words are right: the answers
// with llama.cpp's usual one (at temperature 0 a drafter looked half again as fast as it is in use: Muse Glimmer with
// DFlash, 45 tok/s for 35), the file with the likeliest word each time, as edits need. As little thinking as the model
// allows. The prompt is read once. Two questions about it, a third when the two answers' speeds differ by more than a
// tenth, and the middle one counts; of the two files, their words over their time.
//
// The texts (bench-texts.json) are copies of four of llamatop's own files as they were in December 2026. They, the
// questions and the limits are the test: change any and it needs a new version, with what it measures (src/benches.ts),
// since the figures no longer compare.

import texts from "./bench-texts.json" with { type: "json" };
import { BENCHES } from "./benches.ts";
import type { Watch } from "./busy.ts";
import type { SharedRun } from "./record.ts";

/** This test's version. */
export const TEST = BENCHES.at(-1)!.version;

/** The context the test needs: its prompt, its questions and their answers, for any tokenizer. */
export const CONTEXT = 14_336;

const CODE = {
  role: "system",
  content: `You are a coding agent. These are two files of the project.\n\nsrc/processes.ts:\n\n\`\`\`ts\n${texts.read}\`\`\`\n\nsrc/record.ts:\n\n\`\`\`ts\n${texts.read2}\`\`\``,
};
const QUESTIONS = [
  "Explain in detail what src/processes.ts does, part by part, and what could go wrong in each part.",
  "Now review src/record.ts as a careful colleague would: what's fragile, what's unclear, and what you would change first, with your reasons.",
  "Describe, step by step, what happens in src/processes.ts from the moment a run is started until it's stopped, for someone new to the project.",
];
const edit = (path: string, text: string, change: string) => [
  { role: "system", content: `You are a coding agent. This is ${path}:\n\n\`\`\`ts\n${text}\`\`\`` },
  {
    role: "user",
    content: `${change} Reply with the complete updated file in one \`\`\`ts code block, nothing else.`,
  },
];
const EDITS = [
  edit(
    "src/ffmpeg.ts",
    texts.edit,
    "Make findFfmpeg return an object { path, dir } instead of the path alone, and update the Ffmpeg class to match.",
  ),
  edit(
    "src/tailnet.ts",
    texts.edit2,
    "Make findTailnet return null when there are no tailnet addresses, instead of an empty Tailnet, and update its type and its comment to match.",
  ),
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
  /** Sees what else the computer does during each request that counts (src/busy.ts). */
  watch?: Watch;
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

/** An answer's timings, and its words. */
type Answer = Required<Timings> & { text: string };

/** One request, streamed (a long read says how far it is, so the connection isn't taken for dead): its timings, and what
 * the model wrote. `goesOn`: what the server has read of the conversation isn't read again. */
async function ask(
  server: { port: number; key: string },
  messages: unknown[],
  most: number,
  sampling: Record<string, number>,
  options: BenchOptions,
  goesOn = false,
): Promise<Answer> {
  const r = await fetch(`http://127.0.0.1:${server.port}/v1/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json", authorization: `Bearer ${server.key}` },
    body: JSON.stringify({
      messages,
      max_tokens: most,
      t_max_predict_ms: LONGEST_MS,
      ...sampling,
      cache_prompt: goesOn,
      stream: true,
      return_progress: true,
      ...(Object.keys(options.template ?? {}).length ? { chat_template_kwargs: options.template } : {}),
    }),
    signal: options.signal ?? null,
  });
  if (!r.ok || !r.body) throw new Error(`the server answered ${r.status}: ${(await r.text()).slice(0, 200)}`);
  let timings: Timings | undefined;
  let said = "";
  let thought = "";
  let rest = "";
  const decoder = new TextDecoder();
  for await (const chunk of r.body) {
    rest += decoder.decode(chunk as Uint8Array, { stream: true });
    const lines = rest.split("\n");
    rest = lines.pop() ?? "";
    for (const line of lines) {
      if (!line.startsWith("data: {")) continue;
      const e = JSON.parse(line.slice(6)) as {
        timings?: Timings;
        error?: { message?: string };
        choices?: { delta?: { content?: string | null; reasoning_content?: string | null } }[];
      };
      if (e.error) throw new Error(e.error.message ?? "the server failed");
      if (e.timings) timings = e.timings;
      said += e.choices?.[0]?.delta?.content ?? "";
      thought += e.choices?.[0]?.delta?.reasoning_content ?? "";
    }
  }
  if (!timings?.predicted_n || !timings.predicted_ms || !timings.prompt_n || !timings.prompt_ms)
    throw new Error("this llama.cpp build doesn't say how long its answers take");
  // one that thinks whatever it's told may not have come to its answer: the conversation goes on from its thoughts
  return { draft_n: 0, draft_n_accepted: 0, ...timings, text: said || thought } as Answer;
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

function enough(t: Answer) {
  if (t.predicted_n < 32)
    throw new Error(`the model wrote only ${t.predicted_n} words of an answer: too few to measure`);
  return t;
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
  await ask(server, [{ role: "user", content: "Say hi." }], 16, LIKELIEST, options);
  const counted = async (
    messages: unknown[],
    most: number,
    sampling: Record<string, number>,
    goesOn = false,
  ) => {
    await options.watch?.before();
    try {
      return enough(await ask(server, messages, most, sampling, options, goesOn));
    } finally {
      await options.watch?.after();
    }
  };

  const talk: { role: string; content: string }[] = [CODE];
  const answers: Answer[] = [];
  const answer = async (step: number, what: string) => {
    say(step, what);
    const n = answers.length;
    talk.push({ role: "user", content: QUESTIONS[n] });
    const t = await counted(talk, 512, { ...USUAL, seed: n + 1 }, n > 0);
    talk.push({ role: "assistant", content: t.text });
    answers.push(t);
    return speed(t.predicted_n, t.predicted_ms);
  };
  const a = await answer(2, "Reading code and explaining it");
  const b = await answer(3, "Going on: reviewing it");
  if (Math.abs(a - b) > 0.1 * Math.min(a, b)) await answer(3, "One more question (the first two differ)");

  const files: Answer[] = [];
  for (const [i, messages] of EDITS.entries()) {
    say(4 + i, i ? "Writing another file back with a change" : "Writing a file back with a change");
    files.push(await counted(messages, 2000, { ...LIKELIEST, seed: 1 }));
  }
  const sum = (all: Answer[], key: "predicted_n" | "predicted_ms" | "draft_n" | "draft_n_accepted") =>
    all.reduce((n, t) => n + t[key], 0);
  const kept = (all: Answer[]) =>
    sum(all, "draft_n") ? Math.round((sum(all, "draft_n_accepted") / sum(all, "draft_n")) * 100) : null;
  return {
    read: {
      tokens: answers[0].prompt_n,
      tps: tidy(speed(answers[0].prompt_n, answers[0].prompt_ms)),
    },
    write: {
      tokens: Math.round(median(answers.map((t) => t.predicted_n))),
      tps: tidy(median(answers.map((t) => speed(t.predicted_n, t.predicted_ms)))),
      kept: kept(answers),
    },
    edit: {
      tokens: Math.round(sum(files, "predicted_n") / files.length),
      tps: tidy(speed(sum(files, "predicted_n"), sum(files, "predicted_ms"))),
      kept: kept(files),
    },
  };
}
