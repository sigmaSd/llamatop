// An agent finding the best settings for this computer: what it may ask llamatop, at /llamatop/… on the gateway's
// address (src/gateway.ts), with plain curl (src/skill.ts tells it how). There's no command to install and nothing to
// start: the running llamatop answers, in short plain text that a small model reads as well as a large one.
//
// The rules are kept here, not left to the agent: only settings about speed and memory, with values they take;
// no run is changed, only copies tried and new ones saved; the figures are llamatop's own test (src/bench.ts), and
// the comparing is done for it. A try that wouldn't fit in the computer's memory isn't started (core.ts #tooBig).
//
// The agent's own model may be one of the runs, stopped while the others are tried. So one request takes all the tries,
// and answers when they're done; the model is loaded again by its next request.

import { cpus, freemem, totalmem } from "node:os";
import { basename } from "node:path";
import { type Results, TEST } from "./bench.ts";
import { benchName } from "./benches.ts";
import { BUSY } from "./busy.ts";
import type { Binary } from "./binaries.ts";
import type { Core } from "./core.ts";
import type { ModelFile } from "./models.ts";
import { checkRecord, type SharedRun, SITE } from "./record.ts";
import { cleanOptions, OPTIONS, type Run, splitArgs, usesNgramMod } from "./runs.ts";
import { LLAMA_CPP, toRun } from "./share.ts";

/** What a try changes: options by their key (null: back to llama.cpp's own), and "build", a llama-server's path. */
export type Change = Record<string, unknown>;

export interface Try {
  /** Empty: the run as it is. */
  change: Change;
  run: Run;
  results?: Results;
  memory?: SharedRun["memory"];
  /** % of the processor other programs were using meanwhile. */
  busy?: number;
  /** The program that used the most of it. */
  busyBy?: string;
  error?: string;
}

export interface Search {
  /** The run's name, or its model's when it isn't one yet. */
  name: string;
  tries: Try[];
  startedAt: number;
  /** 0: under way. */
  endedAt: number;
  cancelled: boolean;
  /** Which search of the same model this is, counting those of the last hours. */
  round: number;
}

export interface AgentRequest {
  method: string;
  /** What's after /llamatop/. */
  name: string;
  query: URLSearchParams;
  body: string;
  /** A line of the answer, sent at once. */
  write(line: string): void;
}

/** The most tries one request takes: each is minutes with the computer's card taken. */
export const MOST_TRIES = 12;

/** After so many searches of a model, the answer says to stop: a small model goes on for as long as it's let. */
export const ENOUGH_ROUNDS = 3;

/** The options an agent may set: what changes speed or memory. Not sampling, thinking or files: those change the answers. */
const TUNABLE = (
  "ctx ngl device mmprojDevice fit fitTarget cacheK cacheV cpuMoe lazy moeCache swaFull loadMode " +
  "flashAttn mtp draftMax ngram ngramMin ngramMax draftSampling threads batch ubatch noOpOffload splitMode"
).split(" ");
/** The context's precision goes no lower: below 8 bits the answers get worse, which the test doesn't see. */
const PRECISE = ["f16", "bf16", "q8_0"];

const options = () =>
  OPTIONS.filter((o) => TUNABLE.includes(o.key)).map((o) =>
    o.key === "cacheK" || o.key === "cacheV" ? { ...o, choices: PRECISE } : o,
  );

/** `base` with a change made; throws, in words an agent can act on, when the change isn't one it may make. */
export function changed(base: Run, change: Change, builds: Binary[] = []): Run {
  if (!change || typeof change !== "object" || Array.isArray(change))
    throw new Error('a change is an object of options, like {"ubatch": 1024}');
  const run = structuredClone(base);
  const next: Record<string, unknown> = { ...run.options };
  for (const [key, value] of Object.entries(change)) {
    if (key === "build") {
      const b = builds.find((x) => x.ok && x.path === value);
      if (!b)
        throw new Error(
          `build: not one of ${builds
            .filter((x) => x.ok)
            .map((x) => x.path)
            .join(", ")}`,
        );
      run.binary = b.path;
      continue;
    }
    const o = options().find((x) => x.key === key);
    if (!o) throw new Error(`"${key}" is not an option to try. They are: ${TUNABLE.join(", ")}, build`);
    // what's typed wins over the option (src/runs.ts): the try would measure the run as it is, and say "same"
    if (splitArgs(run.extraArgs).includes(o.flag))
      throw new Error(
        `${key}: this run passes ${o.flag} itself, among what's kept in every try: try another option`,
      );
    if (value === null) {
      delete next[key];
      continue;
    }
    if (!["string", "number", "boolean"].includes(typeof value)) throw new Error(`${key}: a single value`);
    if (o.kind === "choice" && !o.choices!.includes(String(value)))
      throw new Error(`${key}: one of ${o.choices!.join(", ")}, or null for llama.cpp's own`);
    if (o.kind === "number" && !(Number.isInteger(Number(value)) && Number(value) >= 0 && value !== ""))
      throw new Error(`${key}: a whole number, or null for llama.cpp's own`);
    if (o.kind === "text" && !/^\w[\w,:.]{0,59}$/.test(String(value)))
      throw new Error(`${key}: ${o.help.toLowerCase()}`);
    next[key] = value;
  }
  run.options = cleanOptions(next);
  // not passed with another kind (src/runs.ts runArgs): the try would measure the run as it is, and say "same"
  for (const key of ["ngramMin", "ngramMax"])
    if (change[key] != null && !usesNgramMod(run))
      throw new Error(`${key}: only ngram-mod uses it: set "ngram":"ngram-mod" in the same change`);
  return run;
}

// ------------------------------------------------------------------ in words

const GB = (bytes: number) => `${(bytes / 2 ** 30).toFixed(1)} GB`;
const MB = (mib: number) => GB(mib * 2 ** 20);

const speeds = (r: Results, m?: SharedRun["memory"]) =>
  `reads ${r.read.tps}, writes ${r.write.tps}, rewrites ${r.edit.tps} tok/s` +
  (m ? `; holds ${MB(m.card)} on the card, ${MB(m.host)} in the computer's memory` : "");

/** How much faster than `than`, in words; a difference under 5% is the test's own. */
export function versus(now: number, than: number): string {
  const by = (now / than - 1) * 100;
  return Math.abs(by) < 5 ? "same" : `${by > 0 ? "+" : ""}${Math.round(by)}%`;
}

const changeText = (c: Change) => (Object.keys(c).length ? JSON.stringify(c) : "as it is");

/** One try's line. */
function tryLine(search: Search, i: number): string {
  const t = search.tries[i];
  const base = search.tries[0].results;
  const head = `${i} ${changeText(t.change)}:`;
  if (!t.results) return `${head} ${t.error ? `FAILED, ${t.error}` : "not tried"}`;
  const by =
    i && base
      ? ` (${versus(t.results.read.tps, base.read.tps)}, ${versus(t.results.write.tps, base.write.tps)}, ${versus(t.results.edit.tps, base.edit.tps)} against as it is)`
      : "";
  const busy =
    (t.busy ?? 0) >= BUSY
      ? `. The computer was busy meanwhile (other programs used up to ${t.busy}% of the processor${t.busyBy ? `, ${t.busyBy} the most` : ""}): not a fair figure, tell the user`
      : "";
  return `${head} ${speeds(t.results, t.memory)}${by}${busy}`;
}

/** What the tries come to: the fastest at each part, a tie going to the earliest (nearest the run as it is). */
function verdict(search: Search): string[] {
  const done = search.tries.map((t, i) => ({ ...t, i })).filter((t) => t.results);
  if (!done.length) return ["Nothing could be measured."];
  const best = (part: "read" | "write" | "edit") => {
    const top = Math.max(...done.map((t) => t.results![part].tps));
    const t = done.find((x) => versus(top, x.results![part].tps) === "same")!;
    return `${t.i} (${changeText(t.change)})`;
  };
  return [
    search.cancelled ? "Cancelled by the user: ask them before trying more." : "Done.",
    `Fastest, or as fast as it, with the least changed: reading ${best("read")}, writing ${best("write")}, rewriting ${best("edit")}.`,
    "Nothing was saved. The runs that were up are being started again.",
    ...(search.round >= ENOUGH_ROUNDS
      ? [
          `That was round ${search.round} for this model, which is enough: don't try more unless the user asks. Tell them what was found, and save the best if they asked for a run.`,
        ]
      : []),
  ];
}

function modelLine(m: ModelFile): string {
  return [
    `${m.quant}, ${GB(m.size)}`,
    `${m.contextLength} tokens of context at most`,
    m.mtp ? "has a layer to guess ahead (mtp)" : "",
    m.mmproj.length ? "can read pictures" : "",
  ]
    .filter(Boolean)
    .join(", ");
}

async function status(core: Core, write: (line: string) => void) {
  const cards = await core.cards();
  write(`llamatop ${core.appVersion}`);
  write(
    `Computer: ${cpus()[0]?.model.trim() ?? "?"}, ${GB(totalmem())} of memory, ${GB(freemem())} free now`,
  );
  write("\nCards, by the name the device option takes:");
  for (const c of cards) write(`- ${c.name}: ${c.label}, ${MB(c.mib)}`);
  if (!cards.length) write("- none: the processor alone");
  write("\nllama.cpp builds (the option build takes the path):");
  const own = core.binaryFor({ binary: "" } as Run);
  for (const b of core.binaries)
    if (b.ok) write(`- ${b.path}: ${b.version}${b.path === own ? ", used unless a run says otherwise" : ""}`);
  write("\nRuns:");
  for (const r of core.runs) {
    const m = core.model(r.model);
    if (!m) {
      write(`- ${r.name}: can't run, its model file is gone`);
      continue;
    }
    write(`- ${r.name}${core.processes.get(r.id)?.phase === "ready" ? " (loaded now)" : ""}`);
    write(`  model: ${m.file}, ${modelLine(m)}`);
    if (r.loras.length) write(`  with the adapter ${r.loras.map((l) => basename(l)).join(", ")}`);
    if (r.draft) write(`  guessed ahead by the draft model ${basename(r.draft)}, kept in every try`);
    write(`  options: ${JSON.stringify(r.options)}`);
    if (r.binary && r.binary !== own) write(`  build: ${r.binary}`);
    if (r.extraArgs) write(`  also passed, kept in every try: ${r.extraArgs}`);
    const b = core.measuredAsIs(r);
    write(`  speed: ${b ? speeds(b.results, b.memory) : "not measured with these options"}`);
  }
  if (!core.runs.length) write("- none");
  const rest = core.models.filter((m) => m.kind === "model" && !core.runs.some((r) => r.model === m.path));
  write("\nModels with no run yet:");
  for (const m of rest) write(`- ${m.file}: ${modelLine(m)}`);
  if (!rest.length) write("- none");
}

function listOptions(write: (line: string) => void) {
  write("What a try or a saved run may set. null puts an option back to llama.cpp's own.");
  for (const o of options()) {
    const takes = o.choices ? o.choices.join(" | ") : o.kind === "switch" ? "true" : o.kind;
    write(`- ${o.key} (${takes}${o.placeholder ? `; unset: ${o.placeholder}` : ""}): ${o.help || o.label}`);
  }
  write("- build (a path from status): the llama.cpp build to run");
}

const cardKey = (label: string) =>
  label
    .replace(/\(.*?\)/g, "")
    .trim()
    .toLowerCase();

/** The shared runs' list, each checked as strictly as one being sent: what strangers wrote stays data. */
export async function fetchAll(site = SITE): Promise<(SharedRun & { id: string })[]> {
  const r = await fetch(`${site}index.json`, { signal: AbortSignal.timeout(15_000) });
  if (!r.ok) throw new Error(`the shared runs' site answered ${r.status}`);
  const out: (SharedRun & { id: string })[] = [];
  for (const one of (await r.json()) as Record<string, unknown>[]) {
    const { by: _by, issue: _issue, id, ...record } = one;
    try {
      if (/^[0-9a-f]{12}$/.test(String(id))) out.push({ ...checkRecord(record), id: String(id) });
    } catch {
      /* one llamatop doesn't know how to read: a newer version's */
    }
  }
  return out;
}

async function shared(core: Core, query: URLSearchParams, write: (line: string) => void) {
  const all = await core.sharedRuns();
  const mine = new Set((await core.cards()).map((c) => cardKey(c.label)));
  const want = (query.get("model") ?? "").toLowerCase();
  const rows = all
    .filter(
      (r) => !want || r.model.file.toLowerCase().includes(want) || r.model.title.toLowerCase().includes(want),
    )
    .map((r) => ({
      r,
      sameCard: r.computer.cards.some((c) => mine.has(cardKey(c.name))),
      have: core.models.some((m) => m.file === r.model.file && m.size === r.model.size),
    }))
    .sort(
      (a, b) =>
        Number(b.sameCard) - Number(a.sameCard) ||
        Number(b.have) - Number(a.have) ||
        b.r.results.write.tps - a.r.results.write.tps,
    )
    .slice(0, 30);
  write(`Runs people measured with llamatop's speed test (${SITE}). Speeds only compare on the same card.`);
  for (const { r, sameCard, have } of rows) {
    const set = toRun(r);
    const cards = r.computer.cards.map((c) => `${c.name}, ${MB(c.mib)}`).join(" + ") || r.computer.cpu;
    write(
      `- ${r.model.file}${have ? " (you have it)" : ""} on ${cards}${sameCard ? " (a card you have)" : ""}`,
    );
    write(`  options: ${JSON.stringify(set.options)}`);
    const also = [...Object.entries(set.env).map(([k, v]) => `${k}=${v}`), set.extraArgs].filter(Boolean);
    if (also.length) write(`  also, not options here: ${also.join(" ")}`);
    if (r.build.repo && r.build.repo !== LLAMA_CPP) write(`  with a build of ${r.build.repo}`);
    write(
      `  ${speeds(r.results, r.memory)}${r.test < TEST ? ` (${benchName(r.test)}, yours are V${TEST}: the speeds don't compare)` : ""}`,
    );
  }
  if (!rows.length) write("- none");
}

/**
 * The run a request is about: one by its name, a model's file as llamatop would first run it, or both: the run's
 * settings (options, build, flags typed in, adapters) on another model, to compare two quants of a model as they're run.
 */
function baseOf(core: Core, b: Record<string, unknown>): Run {
  let run: Run | undefined;
  if (typeof b.run === "string") {
    run = core.runs.find((r) => r.name === b.run);
    if (!run)
      throw new Error(`no run named "${b.run}". They are: ${core.runs.map((r) => r.name).join(", ")}`);
  }
  if (typeof b.model !== "string") {
    if (run) return run;
    throw new Error('say which "run", by its name, or which "model", by its file');
  }
  const m = core.models.find((x) => x.kind === "model" && (x.file === b.model || x.path === b.model));
  if (!m) throw new Error(`no model file "${b.model}" (see status)`);
  const fresh = core.newRun(m.path);
  if (!run) return fresh;
  return {
    ...structuredClone(run),
    id: fresh.id,
    name: fresh.name,
    model: m.path,
    // the run's picture reader and draft when they're found for this model too (another quant, the same folder)
    mmproj: !run.mmproj || m.mmproj.includes(run.mmproj) ? run.mmproj : fresh.mmproj,
    draft: m.drafts.includes(run.draft) ? run.draft : "",
    caps: fresh.caps,
  };
}

function parse(body: string): Record<string, unknown> {
  let b: unknown;
  try {
    b = JSON.parse(body);
  } catch (e) {
    throw new Error(`that's not valid JSON: ${(e as Error).message}`, { cause: e });
  }
  if (!b || typeof b !== "object" || Array.isArray(b)) throw new Error("send a JSON object");
  return b as Record<string, unknown>;
}

/** Writes each try's line as it's done, then what they come to. */
async function follow(core: Core, search: Search, write: (line: string) => void) {
  let next = 0;
  const say = () => {
    while (next < search.tries.length && (search.tries[next].results || search.tries[next].error))
      write(tryLine(search, next++));
  };
  say();
  if (!search.endedAt)
    await new Promise<void>((done) => {
      const off = core.onChange(() => {
        say();
        if (!search.endedAt) return;
        off();
        done();
      });
    });
  say();
  for (; next < search.tries.length; next++) write(tryLine(search, next));
  for (const line of verdict(search)) write(line);
}

const HELP = `GET status, options, shared (?model=…), result; POST try, save, cancel (JSON).`;

/** Answer an agent's request; throws what's wrong with it. */
export async function answerAgent(core: Core, req: AgentRequest) {
  const { method, name, query, body } = req;
  const write = (line: string) => req.write(line);
  switch (`${method} ${name}`) {
    case "GET status":
      return status(core, write);
    case "GET options":
      return listOptions(write);
    case "GET shared":
      return shared(core, query, write);
    case "GET result":
      if (!core.search) throw new Error("nothing was tried since llamatop started");
      write(`${core.search.name}:`);
      return follow(core, core.search, write);
    case "POST try": {
      const b = parse(body);
      const base = baseOf(core, b);
      const tries = b.tries;
      if (!Array.isArray(tries))
        throw new Error('"tries" is a list of changes, like [{"ubatch": 1024}, {"mtp": "off"}]');
      if (tries.length > MOST_TRIES) throw new Error(`at most ${MOST_TRIES} tries at once`);
      await core.quiet();
      const { search } = core.beginSearch(base, tries as Change[]);
      write(
        `${search.name}: ${search.tries.length} to measure, some minutes each. The other runs are stopped until then.`,
      );
      return follow(core, search, write);
    }
    case "POST save": {
      const b = parse(body);
      if (typeof b.name !== "string" || !b.name.trim()) throw new Error('"name" the new run');
      const run = changed(baseOf(core, b), (b.options ?? {}) as Change, core.binaries);
      const kept = core.keepRun(run, b.name);
      write(`Saved as a new run: ${kept.run.name}. Options: ${JSON.stringify(kept.run.options)}`);
      write(
        kept.measured
          ? "Its page has the figures it was measured with."
          : "It hasn't been measured with these options.",
      );
      return;
    }
    case "POST cancel":
      if (!core.search || core.search.endedAt) throw new Error("nothing is being tried");
      core.cancelBench();
      write("Cancelled.");
      return;
    default:
      throw new Error(name ? `not something llamatop answers. ${HELP}` : HELP);
  }
}
