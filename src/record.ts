// A shared run: what one run did in llamatop's test (src/bench.ts) and everything needed to do it again elsewhere
// (the model file, the flags, the build) or to compare it (the cards, the computer). People send them to
// github.com/sigmaSd/llamatop-runs, whose site lists them and whose bot checks them.
//
// This file is the same in both repositories (a test there compares them, side by side in one folder): it says what a record may
// hold, and nothing else gets through, on the way out (llamatop), in (the bot) and back (a shared run used in
// llamatop). No path, address, key or name of the user's has a place in it; flags are those that tune speed and
// memory only, each with the values it takes, so a shared run can't open a server to the network or read a file.
// No imports: it runs in Node and in a browser.

/** The shared runs' repository, and the site that lists them. */
export const REPO = "sigmaSd/llamatop-runs";
export const SITE = "https://sigmasd.github.io/llamatop-runs/";

/** A model file: enough to find the same one. */
export interface SharedFile {
  file: string;
  /** Bytes, all parts together. */
  size: number;
  /** src/share.ts fingerprint: of its first part's size, start, middle and end (16 hex digits). */
  hash: string;
  /** Where it's from on Hugging Face (owner/name), when known. */
  repo?: string;
}

export interface SharedRun {
  v: 1;
  /** The version of the test (src/bench.ts TEST): only the same one compares. */
  test: number;
  /** llamatop's version. */
  app: string;
  /** The day it was measured, YYYY-MM-DD. */
  at: string;
  model: SharedFile & { title: string; quant: string; arch: string };
  draft?: SharedFile;
  loras: SharedFile[];
  /** Its vision model was loaded too, so it reads pictures: with the model (in `memory`), or on another card of its own
   * (not in `memory`): an integrated one often has the room the main one doesn't. */
  vision: boolean | "other card";
  /** Tuning flags by name (FLAGS), "" for one that takes no value. */
  flags: Record<string, string>;
  /** Backend switches (ENV). */
  env: Record<string, string>;
  /** Names of the run's flags and variables that aren't shared (unknown here, or a path): it may not do the same without. */
  leftOut: string[];
  /** Tokens of context it ran with. */
  context: number;
  build: {
    number: number;
    commit: string;
    backend: string;
    /** On GitHub, owner/name: only when that commit is there for others to build. */
    repo?: string;
    /** The commit's tag there, when it has one: "v1.1.1". */
    tag?: string;
    /** What it computes with, when its version changes the speed much: "ROCm 10.2.0". */
    runtime?: string;
  };
  computer: {
    /** The cards the model was on, as llama.cpp names them; none: the processor only. */
    cards: { name: string; mib: number }[];
    cpu: string;
    ramGB: number;
    os: string;
  };
  /** % of the processor other programs were using meanwhile: figures from a busy computer are too low. */
  busy?: number;
  /** Memory it took, in MiB: on the cards, and the computer's. */
  memory: { card: number; host: number };
  results: {
    /** Reading a long prompt. */
    read: { tokens: number; tps: number };
    /** Writing an answer about it. `kept`: % of the words guessed ahead that were right; null: it doesn't guess. */
    write: { tokens: number; tps: number; kept: number | null };
    /** Writing a file back with a small change. */
    edit: { tokens: number; tps: number; kept: number | null };
  };
}

const INT = /^-?\d{1,9}$/;
const DECIMAL = /^\d{1,6}(\.\d{1,6})?$/;
const CACHE = /^(f32|f16|bf16|q8_0|q5_1|q5_0|q4_1|q4_0|iq4_nl|f8_e4m3)$/;
const LAYERS = /^(\d{1,4}|auto|all)$/;
const SWITCH = /^$/;

/** The flags a record may carry: the values each takes, and llama-server's other names for it. */
export const FLAGS: Record<string, { value: RegExp; also?: string[] }> = {
  "-c": { value: INT, also: ["--ctx-size"] },
  "-ngl": { value: LAYERS, also: ["--gpu-layers", "--n-gpu-layers"] },
  "--fit": { value: /^(on|off)$/, also: ["-fit"] },
  "-fitt": { value: /^\d{1,6}(,\d{1,6}){0,7}$/, also: ["--fit-target"] },
  "-ctk": { value: CACHE, also: ["--cache-type-k"] },
  "-ctv": { value: CACHE, also: ["--cache-type-v"] },
  "-ncmoe": { value: INT, also: ["--n-cpu-moe"] },
  "-cmoe": { value: SWITCH, also: ["--cpu-moe"] },
  "-ot": { value: /^[\w.*|()[\]\\+?^$=,-]{1,200}$/, also: ["--override-tensor"] },
  "--lazy-mode": { value: /^(auto|on|off)$/, also: ["-lzm"] },
  "--moe-cache-mib": { value: INT },
  // Valinor's (github.com/chaples55/valinor-llm): without them it moves experts to the computer's memory by itself
  "--moe-cache": { value: /^(auto|on|off)$/ },
  "--valinor-auto": { value: /^(on|off)$/ },
  "--no-valinor-auto": { value: SWITCH },
  "--mmproj-lazy-gpu": { value: SWITCH },
  "--no-mmproj-lazy-gpu": { value: SWITCH },
  "--swa-full": { value: SWITCH },
  "--mlock": { value: SWITCH },
  "--mmap": { value: SWITCH },
  "--no-mmap": { value: SWITCH },
  "--load-mode": { value: /^(auto|none|mmap|mlock|mmap\+mlock)$/, also: ["-lm"] },
  "-nkvo": { value: SWITCH, also: ["--no-kv-offload"] },
  "-kvu": { value: SWITCH, also: ["--kv-unified"] },
  "--no-repack": { value: SWITCH, also: ["-nr"] },
  "--no-op-offload": { value: SWITCH },
  "--no-mmproj-offload": { value: SWITCH },
  "-fa": { value: /^(auto|on|off)$/, also: ["--flash-attn"] },
  "-t": { value: INT, also: ["--threads"] },
  "-tb": { value: INT, also: ["--threads-batch"] },
  "--poll": { value: INT },
  "-b": { value: INT, also: ["--batch-size"] },
  "-ub": { value: INT, also: ["--ubatch-size"] },
  "-np": { value: INT, also: ["--parallel"] },
  "-sm": { value: /^(none|layer|row|tensor)$/, also: ["--split-mode"] },
  "-ts": { value: /^\d{1,6}(\.\d{1,3})?([,/]\d{1,6}(\.\d{1,3})?){0,15}$/, also: ["--tensor-split"] },
  "--spec-type": { value: /^[a-z0-9-]{1,30}(,[a-z0-9-]{1,30}){0,4}$/ },
  "--spec-draft-n-max": { value: INT, also: ["--draft-max", "--draft", "--draft-n"] },
  "--spec-draft-n-min": { value: INT, also: ["--draft-min", "--draft-n-min"] },
  "--spec-draft-p-min": { value: DECIMAL, also: ["--draft-p-min"] },
  "--spec-draft-sampling": { value: /^(greedy|probabilistic)$/ },
  "--spec-ngram-mod-n-match": { value: INT },
  "--spec-ngram-mod-n-min": { value: INT },
  "--spec-ngram-mod-n-max": { value: INT },
  "-ngld": { value: LAYERS, also: ["--gpu-layers-draft", "--n-gpu-layers-draft", "--spec-draft-ngl"] },
  "-ctkd": { value: CACHE, also: ["--cache-type-k-draft", "--spec-draft-type-k"] },
  "-ctvd": { value: CACHE, also: ["--cache-type-v-draft", "--spec-draft-type-v"] },
};

/** The environment a record may carry: ggml's own switches, with a number or on/off for value. Not which cards to
 * see (another computer's are others). */
export const ENV = {
  name: /^(GGML_(?!VK_VISIBLE_DEVICES$)(VK|CUDA|HIP|METAL|SYCL|OPENCL)_[A-Z0-9_]{1,40}|LLAMA_MTP_DRAFT_N)$/,
  value: /^(\d{1,9}(\.\d{1,4})?|on|off)$/,
};

/** Shown text: a line, without control characters or markup. */
// eslint-disable-next-line no-control-regex
const TEXT = /^[^\u0000-\u001f\u007f<>`]*$/;
const OWNER_NAME = /^[\w][\w.-]{0,95}\/[\w][\w.-]{0,95}$/;

export const isRepo = (text: string) => OWNER_NAME.test(text) && !text.includes("..");

/** A record as it may be kept: checked field by field, unknown fields refused. Throws what's wrong, in plain words. */
export function checkRecord(input: unknown): SharedRun {
  const top = object(input, "the record", [
    "v",
    "test",
    "app",
    "at",
    "model",
    "draft",
    "loras",
    "vision",
    "flags",
    "env",
    "leftOut",
    "context",
    "build",
    "computer",
    "busy",
    "memory",
    "results",
  ]);
  if (top.v !== 1) throw new Error(`v: ${String(top.v).slice(0, 20)} is not a version known here (1)`);

  const at = text(top.at, "at", 10);
  if (!/^20\d\d-\d\d-\d\d$/.test(at) || Number.isNaN(Date.parse(at)))
    throw new Error("at: not a day (YYYY-MM-DD)");

  const m = object(top.model, "model", ["file", "size", "hash", "repo", "title", "quant", "arch"]);
  const loras = list(top.loras, "loras", 8).map((l, i) =>
    file(object(l, `loras ${i + 1}`, FILE), `loras ${i + 1}`),
  );

  const { vision } = top;
  if (typeof vision !== "boolean" && vision !== "other card")
    throw new Error('vision: true, false or "other card"');

  const flags: Record<string, string> = {};
  for (const [name, value] of Object.entries(object(top.flags, "flags"))) {
    const known = Object.hasOwn(FLAGS, name) ? FLAGS[name] : undefined;
    if (!known) throw new Error(`flags: ${name.slice(0, 40)} is not a flag that's shared`);
    if (typeof value !== "string" || !known.value.test(value))
      throw new Error(`flags: ${name} doesn't take "${String(value).slice(0, 40)}"`);
    flags[name] = value;
  }
  const env: Record<string, string> = {};
  for (const [name, value] of Object.entries(object(top.env, "env"))) {
    if (!ENV.name.test(name)) throw new Error(`env: ${name.slice(0, 40)} is not a variable that's shared`);
    if (typeof value !== "string" || !ENV.value.test(value))
      throw new Error(`env: ${name} doesn't take "${String(value).slice(0, 40)}"`);
    env[name] = value;
  }
  const leftOut = list(top.leftOut, "leftOut", 40).map((n) => {
    if (typeof n !== "string" || !/^[\w-]{1,60}$/.test(n)) throw new Error("leftOut: names only");
    return n;
  });

  const b = object(top.build, "build", ["number", "commit", "backend", "repo", "tag", "runtime"]);
  const commit = text(b.commit, "build.commit", 40);
  if (!/^[0-9a-f]{0,40}$/.test(commit)) throw new Error("build.commit: not a commit");
  if (b.tag !== undefined && !/^[\w][\w.+-]{0,59}$/.test(text(b.tag, "build.tag", 60)))
    throw new Error("build.tag: not a tag");
  const c = object(top.computer, "computer", ["cards", "cpu", "ramGB", "os"]);
  const mem = object(top.memory, "memory", ["card", "host"]);
  const r = object(top.results, "results", ["read", "write", "edit"]);
  const read = object(r.read, "results.read", ["tokens", "tps"]);
  const wrote = (v: unknown, what: string) => {
    const o = object(v, what, ["tokens", "tps", "kept"]);
    return {
      tokens: number(o.tokens, `${what}.tokens`, 1, 100_000),
      tps: number(o.tps, `${what}.tps`, 0.01, 20_000, true),
      kept: o.kept === null ? null : number(o.kept, `${what}.kept`, 0, 100),
    };
  };

  return {
    v: 1,
    test: number(top.test, "test", 1, 1000),
    app: text(top.app, "app", 30),
    at,
    model: {
      ...file(m, "model"),
      title: text(m.title, "model.title", 120),
      quant: text(m.quant, "model.quant", 40),
      arch: text(m.arch, "model.arch", 60),
    },
    ...(top.draft === undefined ? {} : { draft: file(object(top.draft, "draft", FILE), "draft") }),
    loras,
    vision,
    flags,
    env,
    leftOut,
    context: number(top.context, "context", 1, 100_000_000),
    build: {
      number: number(b.number, "build.number", 0, 10_000_000),
      commit,
      backend: text(b.backend, "build.backend", 30),
      ...repo(b.repo, "build.repo"),
      ...(b.tag === undefined ? {} : { tag: String(b.tag) }),
      ...(b.runtime === undefined ? {} : { runtime: text(b.runtime, "build.runtime", 40, 1) }),
    },
    computer: {
      cards: list(c.cards, "computer.cards", 16).map((x) => {
        const o = object(x, "computer.cards", ["name", "mib"]);
        return {
          name: text(o.name, "computer.cards.name", 120, 1),
          mib: number(o.mib, "computer.cards.mib", 1, 10_000_000),
        };
      }),
      cpu: text(c.cpu, "computer.cpu", 120),
      ramGB: number(c.ramGB, "computer.ramGB", 1, 100_000),
      os: text(c.os, "computer.os", 60),
    },
    ...(top.busy === undefined ? {} : { busy: number(top.busy, "busy", 0, 100) }),
    memory: {
      card: number(mem.card, "memory.card", 0, 10_000_000),
      host: number(mem.host, "memory.host", 0, 10_000_000),
    },
    results: {
      read: {
        tokens: number(read.tokens, "results.read.tokens", 1, 1_000_000),
        tps: number(read.tps, "results.read.tps", 0.01, 1_000_000, true),
      },
      write: wrote(r.write, "results.write"),
      edit: wrote(r.edit, "results.edit"),
    },
  };
}

const FILE = ["file", "size", "hash", "repo"];

function object(v: unknown, what: string, keys?: string[]): Record<string, unknown> {
  if (typeof v !== "object" || v === null || Array.isArray(v)) throw new Error(`${what}: missing`);
  if (keys)
    for (const k of Object.keys(v))
      if (!keys.includes(k)) throw new Error(`${what}: "${k.slice(0, 40)}" has no place in it`);
  return v as Record<string, unknown>;
}

function list(v: unknown, what: string, most: number): unknown[] {
  if (!Array.isArray(v)) throw new Error(`${what}: missing`);
  if (v.length > most) throw new Error(`${what}: more than ${most}`);
  return v;
}

function text(v: unknown, what: string, most: number, least = 0): string {
  if (typeof v !== "string") throw new Error(`${what}: missing`);
  if (v.length > most || v.length < least) throw new Error(`${what}: ${least} to ${most} characters`);
  if (!TEXT.test(v)) throw new Error(`${what}: plain text on one line only`);
  return v;
}

function number(v: unknown, what: string, least: number, most: number, decimals = false): number {
  if (typeof v !== "number" || !Number.isFinite(v)) throw new Error(`${what}: not a number`);
  if (!decimals && !Number.isInteger(v)) throw new Error(`${what}: a whole number`);
  if (v < least || v > most) throw new Error(`${what}: ${v} is not between ${least} and ${most}`);
  return v;
}

function repo(v: unknown, what: string): { repo?: string } {
  if (v === undefined) return {};
  if (typeof v !== "string" || !isRepo(v)) throw new Error(`${what}: not owner/name`);
  return { repo: v };
}

function file(o: Record<string, unknown>, what: string): SharedFile {
  const name = text(o.file, `${what}.file`, 200, 6);
  if (/[/\\]/.test(name) || !/\.gguf$/i.test(name))
    throw new Error(`${what}.file: a .gguf file's name, without its folder`);
  const hash = text(o.hash, `${what}.hash`, 16);
  if (!/^[0-9a-f]{16}$/.test(hash)) throw new Error(`${what}.hash: 16 hex digits`);
  return {
    file: name,
    size: number(o.size, `${what}.size`, 1, 1e14),
    hash,
    ...repo(o.repo, `${what}.repo`),
  };
}
