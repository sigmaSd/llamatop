// The running runs: one llama-server process each, on 127.0.0.1 and a free port, with a random API key of its
// own (only the gateway, src/gateway.ts, and llamatop itself talk to it). A run is "loading" until its /health
// says ok, then "ready". Its output is kept (the last lines) for the window's log view; its speed is read from
// /metrics while it runs.
//
// They all stop with llamatop. Their process ids and keys are written to a file as they start, so that after a
// crash the next launch stops those left behind — only processes whose command line still carries that key.

import { type ChildProcess, spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { type Can, type Run, ownDiskCache, runArgs, serverArgs } from "./runs.ts";

/**
 * Where a running server put things, as its log says (llama.cpp prints these at -lv 4): layers on the cards, and the
 * model, its context (KV cache, recurrent state) and its compute buffers per buffer type in MiB. A buffer type named
 * CPU… or …_Host is the computer's memory; any other (Vulkan1, CUDA0, Metal…) a card. The vision model's size, when
 * there is one (on the card unless --no-mmproj-offload).
 */
export interface Placement {
  layers: { on: number; of: number } | null;
  model: Record<string, number>;
  context: Record<string, number>;
  compute: Record<string, number>;
  /** The expert cache on each card (--moe-cache-mib): the experts most used of those kept in the computer's memory. */
  cache: Record<string, number>;
  vision: number;
}

export const emptyPlacement = (): Placement => ({
  layers: null,
  model: {},
  context: {},
  compute: {},
  cache: {},
  vision: 0,
});

/** A buffer type in the computer's memory (CPU, CPU_Mapped, CPU_REPACK, Vulkan_Host, CUDA_Host…). */
export const isHostBuffer = (name: string) => /^CPU/i.test(name) || /_Host$/i.test(name);

export type Phase = "loading" | "ready" | "stopping" | "stopped" | "failed";

export interface Running {
  runId: string;
  name: string;
  pid: number;
  port: number;
  key: string;
  phase: Phase;
  startedAt: number;
  readyAt: number;
  error: string;
  /** What it was started with (build, flags, environment): the run changed since when its own differs. */
  launched: string;
  /** Tokens per second of the last answers, and requests under way (from /metrics). */
  speed: { prompt: number; predicted: number; busy: number };
  /** What those speeds are made of since it started: tokens and seconds written, and read (prompts). */
  totals: Totals;
  /** The last answer, from the server's log: tokens a second writing and reading its prompt, and how many of
   * MTP's guesses were kept (null: it doesn't guess). `now`: writing speed of an answer under way (0: none). */
  last: { writing: number; reading: number; kept: number | null; now: number } | null;
  /** Where it really is, from its log (-lv 4): see Placement. */
  placement: Placement;
  /** What the log said that's worth knowing: flash attention turned off by llama.cpp; its variant over each
   * sequence's own K/V rows off (Vulkan has none yet), so each answer attends to the whole shared cache. */
  warnings: { flashAttnOff: boolean; kvRowsOff: boolean };
}

/** Tokens and the seconds they took, written (answers) and read (prompts). */
export interface Totals {
  written: { tokens: number; seconds: number };
  read: { tokens: number; seconds: number };
}

export const noTotals = (): Totals => ({
  written: { tokens: 0, seconds: 0 },
  read: { tokens: 0, seconds: 0 },
});

const LOG_LINES = 3000;

/** A free port on 127.0.0.1, as the system hands one out. */
export function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const s = createServer();
    s.once("error", reject);
    s.listen(0, "127.0.0.1", () => {
      const a = s.address();
      s.close(() => resolve(typeof a === "object" && a ? a.port : 0));
    });
  });
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** One run's process and what's known about it. */
class Proc {
  info: Running;
  child: ChildProcess;
  lines: string[] = [];
  /** Lines written since the start (the window asks for those after the ones it has). */
  seq = 0;
  #partial = "";
  exited: Promise<void>;

  constructor(info: Running, child: ChildProcess, onLine: () => void) {
    this.info = info;
    this.child = child;
    const take = (b: Buffer) => {
      const text = this.#partial + b.toString("utf8");
      const parts = text.split(/\r?\n/);
      this.#partial = parts.pop() ?? "";
      for (const l of parts) this.#push(l);
      onLine();
    };
    child.stdout?.on("data", take);
    child.stderr?.on("data", take);
    this.exited = new Promise((r) => child.once("close", () => r()));
  }

  #push(line: string) {
    readLogLine(line, this.info); // the window hears of it with the output (onLine)
    this.lines.push(line);
    this.seq++;
    if (this.lines.length > LOG_LINES) this.lines.splice(0, this.lines.length - LOG_LINES);
  }

  note(line: string) {
    this.#push(`[llamatop] ${line}`);
  }
}

export class Processes {
  #procs = new Map<string, Proc>();
  /** The starts that haven't spawned their server yet, by run. */
  #spawning = new Map<string, Promise<Proc>>();
  #pidFile: string;
  #changed: () => void;
  #metrics: ReturnType<typeof setInterval>;
  /** Called when a run's totals grow (src/core.ts keeps them, so its speed is known once it stops). */
  onTotals: (info: Running) => void = () => {};

  constructor(pidFile: string, changed: () => void) {
    this.#pidFile = pidFile;
    this.#changed = changed;
    this.#metrics = setInterval(() => void this.#readMetrics(), 3000);
    this.#metrics.unref?.();
  }

  /** Stop the llama-servers a crashed llamatop left running (their key is in their command line). */
  reap(): number {
    let left: { pid: number; key: string }[] = [];
    try {
      left = JSON.parse(readFileSync(this.#pidFile, "utf8")) as typeof left;
    } catch {
      return 0; // none written yet
    }
    let n = 0;
    for (const { pid, key } of left) {
      try {
        const cmd = readFileSync(`/proc/${pid}/cmdline`, "utf8");
        if (key && cmd.includes(key)) {
          process.kill(pid, "SIGKILL");
          n++;
        }
      } catch {
        /* gone already, or not Linux: nothing to do */
      }
    }
    this.#writePids();
    return n;
  }

  #writePids() {
    const list = [...this.#procs.values()]
      .filter((p) => p.info.phase !== "stopped" && p.info.phase !== "failed")
      .map((p) => ({ pid: p.info.pid, key: p.info.key }));
    try {
      writeFileSync(this.#pidFile, JSON.stringify(list));
    } catch {
      /* not worth failing a start for */
    }
  }

  get(runId: string): Running | undefined {
    return this.#procs.get(runId)?.info;
  }
  all(): Running[] {
    return [...this.#procs.values()].map((p) => p.info);
  }
  /** Runs that are loading or ready. */
  live(): Running[] {
    return this.all().filter((r) => r.phase === "loading" || r.phase === "ready");
  }

  /** The log lines after `since` (a sequence number), and the newest number. */
  log(runId: string, since: number): { lines: string[]; seq: number } {
    const p = this.#procs.get(runId);
    if (!p) return { lines: [], seq: 0 };
    const first = p.seq - p.lines.length; // sequence number of lines[0]
    const from = Math.max(0, since - first);
    return { lines: p.lines.slice(from), seq: p.seq };
  }

  /**
   * Start `run` with `binary`; resolves once it answers (ready), throws if it stops first. Starting a run that
   * is already loading or ready waits for it instead.
   */
  async start(run: Run, binary: string, opts: { timeoutMs?: number; can?: Can } = {}): Promise<Running> {
    // another start of this run that hasn't spawned its server yet: wait for that one's, never a second server
    // (its entry would be overwritten, and stop would never reach the first)
    const spawning = this.#spawning.get(run.id);
    if (spawning) {
      await spawning.catch(() => {});
      return this.start(run, binary, opts);
    }
    const current = this.#procs.get(run.id);
    if (current && (current.info.phase === "loading" || current.info.phase === "ready")) {
      return this.#untilReady(current, opts.timeoutMs);
    }
    const spawned = this.#spawn(run, binary, current, opts.can);
    this.#spawning.set(run.id, spawned);
    try {
      return this.#untilReady(await spawned, opts.timeoutMs);
    } finally {
      if (this.#spawning.get(run.id) === spawned) this.#spawning.delete(run.id);
    }
  }

  /** Start the run's llama-server, once the one before it (`current`) has stopped. */
  async #spawn(run: Run, binary: string, current: Proc | undefined, can: Can | undefined): Promise<Proc> {
    if (current?.info.phase === "stopping") await current.exited;

    const port = await freePort();
    const key = randomUUID().replaceAll("-", "");
    const args = [...runArgs(run, can), ...serverArgs(port, key)];
    // the log at -lv 4 says where everything went (Placement), unless the run sets a verbosity of its own
    if (
      !args.some(
        (a) =>
          a === "-lv" || a === "--verbosity" || a === "--log-verbosity" || a === "-v" || a === "--verbose",
      )
    )
      args.push("-lv", "4");
    const child = spawn(binary, args, {
      env: { ...process.env, ...run.env },
      stdio: ["ignore", "pipe", "pipe"],
    });
    const info: Running = {
      runId: run.id,
      name: run.name,
      pid: child.pid ?? 0,
      port,
      key,
      phase: "loading",
      startedAt: Date.now(),
      readyAt: 0,
      error: "",
      // the memory for saved conversations llamatop worked out follows the computer's memory, and their folder on disk
      // Settings, not the run: left out
      launched: launchKey(binary, runArgs(run, { ...can, cacheRam: undefined, disk: undefined }), run.env),
      speed: { prompt: 0, predicted: 0, busy: 0 },
      totals: noTotals(),
      last: null,
      warnings: { flashAttnOff: false, kvRowsOff: false },
      placement: emptyPlacement(),
    };
    const proc = new Proc(info, child, () => this.#changed());
    // the key stays out of the log: the log is shown, and may be copied into a bug report
    proc.note(`${binary} ${args.join(" ").replace(key, "<key>")}`);
    this.#procs.set(run.id, proc);
    child.once("error", (e) => {
      info.phase = "failed";
      info.error = e.message;
      proc.note(`could not start: ${e.message}`);
      this.#changed();
    });
    child.once("close", (code, signal) => {
      const asked = info.phase === "stopping";
      if (asked || info.phase === "stopped") info.phase = "stopped";
      else {
        info.phase = "failed";
        info.error ||= lastError(proc.lines) || `stopped (${signal ?? `code ${code}`})`;
      }
      proc.note(asked ? "stopped" : `exited (${signal ?? `code ${code}`})`);
      this.#writePids();
      this.#changed();
    });
    this.#writePids();
    this.#changed();
    void this.#watchHealth(proc);
    return proc;
  }

  async #watchHealth(proc: Proc) {
    const { info } = proc;
    while (info.phase === "loading") {
      await sleep(400);
      try {
        const r = await fetch(`http://127.0.0.1:${info.port}/health`, {
          headers: { authorization: `Bearer ${info.key}` },
          signal: AbortSignal.timeout(2000),
        });
        if (r.ok && info.phase === "loading") {
          info.phase = "ready";
          info.readyAt = Date.now();
          proc.note(`ready in ${((info.readyAt - info.startedAt) / 1000).toFixed(1)} s`);
          this.#changed();
        }
      } catch {
        /* not listening yet */
      }
    }
  }

  async #untilReady(proc: Proc, timeoutMs = 10 * 60_000): Promise<Running> {
    const end = Date.now() + timeoutMs;
    while (proc.info.phase === "loading") {
      if (Date.now() > end) throw new Error(`${proc.info.name} is still loading`);
      await sleep(150);
    }
    if (proc.info.phase !== "ready")
      throw new Error(`${proc.info.name}: ${proc.info.error || proc.info.phase}`);
    return proc.info;
  }

  /** Stop a run: asked nicely, then killed after 5 seconds, or a minute when it writes its conversations to disk first
   * (gigabytes, at most: a killed one leaves them half written). */
  async stop(runId: string) {
    const p = this.#procs.get(runId);
    if (!p || p.info.phase === "stopped" || p.info.phase === "failed") return;
    // the answers since the last read (every 3 s) count too
    if (p.info.phase === "ready" && (await this.#readOne(p.info))) this.#changed();
    p.info.phase = "stopping";
    this.#changed();
    p.child.kill("SIGTERM");
    const killer = setTimeout(() => p.child.kill("SIGKILL"), ownDiskCache(p.child.spawnargs) ? 60_000 : 5000);
    await p.exited;
    clearTimeout(killer);
  }

  async stopAll() {
    clearInterval(this.#metrics);
    // a server about to be spawned is stopped too
    await Promise.all([...this.#spawning.values()].map((p) => p.catch(() => {})));
    await Promise.all([...this.#procs.keys()].map((id) => this.stop(id)));
  }

  /** Forget a stopped run's process (its log goes with it). */
  forget(runId: string) {
    const p = this.#procs.get(runId);
    if (p && (p.info.phase === "stopped" || p.info.phase === "failed")) this.#procs.delete(runId);
  }

  async #readMetrics() {
    let any = false;
    for (const { info } of this.#procs.values()) {
      if (info.phase === "ready" && (await this.#readOne(info))) any = true;
    }
    if (any) this.#changed();
  }

  /** Read a ready run's /metrics into it; true when its speed changed. */
  async #readOne(info: Running): Promise<boolean> {
    try {
      const r = await fetch(`http://127.0.0.1:${info.port}/metrics`, {
        headers: { authorization: `Bearer ${info.key}` },
        signal: AbortSignal.timeout(1500),
      });
      if (!r.ok) return false;
      const text = await r.text();
      const totals = parseTotals(text);
      if (JSON.stringify(totals) !== JSON.stringify(info.totals)) {
        info.totals = totals;
        this.onTotals(info);
      }
      const speed = parseMetrics(text);
      if (JSON.stringify(speed) === JSON.stringify(info.speed)) return false;
      info.speed = speed;
      return true;
    } catch {
      return false; // busy loading a prompt, or just stopped
    }
  }
}

/**
 * The figures worth showing from llama-server's Prometheus /metrics: the average speeds since it started
 * (its own *_tokens_seconds figures cover only the time since the last read, so mostly 0 between requests),
 * and the requests under way.
 */
export function parseMetrics(text: string) {
  const { written, read } = parseTotals(text);
  return {
    prompt: rate(read),
    predicted: rate(written),
    busy: metric(text, "requests_processing"),
  };
}

/** Tokens a second, to a tenth (0 for none). */
export const rate = ({ tokens, seconds }: { tokens: number; seconds: number }) =>
  seconds > 0 ? Math.round((tokens / seconds) * 10) / 10 : 0;

/** The tokens written and read since the server started, and the seconds they took (from /metrics). */
export function parseTotals(text: string): Totals {
  return {
    written: {
      tokens: metric(text, "tokens_predicted_total"),
      seconds: metric(text, "tokens_predicted_seconds_total"),
    },
    read: { tokens: metric(text, "prompt_tokens_total"), seconds: metric(text, "prompt_seconds_total") },
  };
}

function metric(text: string, name: string) {
  const m = text.match(new RegExp(`^llamacpp:${name}(?:\\{[^}]*\\})?\\s+([\\d.eE+-]+)`, "m"));
  return m ? Number(m[1]) : 0;
}

/** The line that most likely says why a server stopped. */
function lastError(lines: string[]): string {
  for (let i = lines.length - 1; i >= 0 && i >= lines.length - 60; i--) {
    if (
      /error|failed|unable|cannot|invalid|out of memory/i.test(lines[i]) &&
      !lines[i].startsWith("[llamatop]")
    )
      return lines[i].trim().slice(0, 300);
  }
  return "";
}

/** What a server's log says before what it's being read for: where the main model went when a drafter (-md, a second
 * model) loads after it, to add to, and the compute buffers said so far. */
const context = new WeakMap<object, { main: Placement | null; reserved: Set<string> }>();

/**
 * What a line of llama-server's log says about the run, put into `info`: the last answer's speeds (its
 * print_timing lines when it ends: "prompt eval time = … tokens per second", "eval time = …", "draft acceptance =
 * 0.85778 (…)"), the speed of one under way ("n_gen = 100, tg = 19.06 t/s"), and flash attention turned off.
 * True when something changed.
 */
export function readLogLine(line: string, info: Pick<Running, "last" | "warnings" | "placement">): boolean {
  let known = context.get(info);
  if (!known) context.set(info, (known = { main: null, reserved: new Set() }));
  // a drafter's load comes after the model's, and adds to it
  if (/load_model: loading model '/.test(line)) known.main = null;
  if (/: loading draft model '/.test(line)) known.main ??= structuredClone(info.placement);
  // where things went: a model load starts afresh (--fit's trial loads come before the real one)
  if (/load_tensors: loading model tensors/.test(line)) {
    known.reserved.clear();
    info.placement = {
      ...(known.main ? structuredClone(known.main) : emptyPlacement()),
      vision: info.placement.vision,
    };
    return true;
  }
  // the scheduler says its buffers again each time it makes them anew (three times for a drafter): counted once
  if (/sched_reserve: .* compute buffer size =/.test(line)) {
    const what = line.slice(line.indexOf("sched_reserve:"));
    if (known.reserved.has(what)) return false;
    known.reserved.add(what);
  }
  const layers = /offloaded (\d+)\/(\d+) layers to GPU/.exec(line);
  if (layers && known.main) return false; // the drafter's own: the model's are what the window says
  if (layers) {
    info.placement.layers = { on: +layers[1], of: +layers[2] };
    return true;
  }
  const buffer = /\s(\S+) (model|KV|RS|compute) buffer size =\s*([\d.]+) MiB/.exec(line);
  if (buffer) {
    const [, where, kind, mib] = buffer;
    const into =
      kind === "model"
        ? info.placement.model
        : kind === "compute"
          ? info.placement.compute
          : info.placement.context;
    into[where] = (into[where] ?? 0) + Number(mib);
    return true;
  }
  // "llama_moe_cache:      ROCm0 MoE cache size =  4096.00 MiB for 10956.25 MiB of host experts, …"
  const cache = /\s(\S+) MoE cache size =\s*([\d.]+) MiB/.exec(line);
  if (cache) {
    info.placement.cache[cache[1]] = (info.placement.cache[cache[1]] ?? 0) + Number(cache[2]);
    return true;
  }
  const vision = /: model size:\s+([\d.]+) MiB/.exec(line); // the vision model (mtmd); llama's own says GiB
  if (vision) {
    info.placement.vision = Number(vision[1]);
    return true;
  }
  const tps = /tokens \(\s*[\d.]+ ms per token,\s*([\d.]+) tokens per second\)/.exec(line);
  const round = (n: number) => Math.round(n * 10) / 10;
  if (tps && /\bprompt eval time =/.test(line)) {
    // the first line of an answer's summary: a new "last answer", its writing speed on the next line
    info.last = { writing: 0, reading: round(+tps[1]), kept: null, now: 0 };
    return true;
  }
  if (tps && /\|\s+eval time =/.test(line)) {
    info.last ??= { writing: 0, reading: 0, kept: null, now: 0 };
    info.last.writing = round(+tps[1]);
    info.last.now = 0;
    return true;
  }
  const kept = /draft acceptance = ([\d.]+)/.exec(line);
  if (kept && info.last) {
    info.last.kept = Math.round(+kept[1] * 100);
    return true;
  }
  const now = /n_gen =\s*\d+, tg =\s*([\d.]+) t\/s/.exec(line);
  if (now) {
    info.last ??= { writing: 0, reading: 0, kept: null, now: 0 };
    info.last.now = round(+now[1]);
    return true;
  }
  // llama-context.cpp resolves its fused ops by name: "<name> not supported, set to disabled"
  const off = /: (Flash Attention(?: over K\/V rows)?) not supported, set to disabled/.exec(line);
  if (off) {
    const key = off[1] === "Flash Attention" ? "flashAttnOff" : "kvRowsOff";
    if (info.warnings[key]) return false;
    info.warnings[key] = true;
    return true;
  }
  return false;
}

/** What a server is started with, as one string to compare (src/core.ts: has the run changed since?). */
export function launchKey(binary: string, args: string[], env: Record<string, string>): string {
  return JSON.stringify([binary, args, Object.entries(env).sort(([a], [b]) => a.localeCompare(b))]);
}
