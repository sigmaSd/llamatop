// llamatop's core: the settings, the runs, the models and llama.cpp builds found, the running servers and the
// gateway, and what the window may ask of them (src/server.ts maps its requests here). No Electron in here:
// the shell gives what only it can (a folder dialog, the theme) through `shell`.
//
// Its files, in its state folder (Electron's userData/state, or --state= for tools/dev.ts):
//   settings.json   folders, builds, the gateway's port and key, where pi's and opencode's configs are
//   runs.json       the runs
//   models.json     the model files' headers read so far (so a launch doesn't read them again)
//   speeds.json     each run's speed over its starts with the same settings (so it's known while stopped)
//   pids.json       the llama-servers running, to stop them after a crash (src/processes.ts)
//   bench.json      each run's last measuring (src/bench.ts), as it would be shared
//   agent.curl      what an agent's curl needs to ask llamatop, once its skill is installed (src/skill.ts)
//   awake.json      the graphics cards kept awake, to put them back after a crash (src/awake.ts)
//   llama.cpp/      the llama.cpp build llamatop downloaded, if it did (src/llamacpp.ts)
//   conversations/  what the runs have read, kept by llama.cpp from one start to the next (Settings' diskCache)
// And, as runs change, llamatop's own provider in pi's and opencode's configs (syncClients).

import { randomUUID } from "node:crypto";
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { arch, cpus, freemem, homedir, release, totalmem, version } from "node:os";
import { dirname, join } from "node:path";
import { Awake } from "./awake.ts";
import { CONTEXT, measure, type Results, type Step, TEST, thinkingOff } from "./bench.ts";
import { benchName } from "./benches.ts";
import * as llamacpp from "./llamacpp.ts";
import { BUSY, type Watch, watchGaps, watchProcesses } from "./busy.ts";
import { type Binary, Binaries, onPath, resolveBinary } from "./binaries.ts";
import {
  type Client,
  CLIENTS,
  type ClientPlan,
  defaultConfigPath,
  planClient,
  withoutProvider,
  writeConfig,
} from "./clients.ts";
import { type Fit, Fitter, withBlocks } from "./fit.ts";
import { type Gateway, GatewayError, startGateway } from "./gateway.ts";
import { findTailnet, type Tailnet, tailnetAddresses } from "./tailnet.ts";
import { SpeechToText } from "./speech.ts";
import { Voice } from "./voice.ts";
import { Ffmpeg } from "./ffmpeg.ts";
import { commonFolders, DRAFT_ARCHS, memoryEstimate, type ModelFile, ModelFinder } from "./models.ts";
import {
  isHostBuffer,
  launchKey,
  noTotals,
  type Placement,
  Processes,
  rate,
  type Running,
  type Totals,
} from "./processes.ts";
import {
  cacheRamDefault,
  type Can,
  cleanEnv,
  cleanName,
  cleanOptions,
  commandLine,
  lazyMode,
  mapped,
  nameFor,
  ownCacheRam,
  type Run,
  splitArgs,
  runArgs,
} from "./runs.ts";

import { checkRecord, isRepo, type SharedFile, type SharedRun } from "./record.ts";
import {
  type AgentRequest,
  answerAgent,
  type Change,
  changed as withChange,
  fetchAll,
  type Search,
  type Try,
} from "./search.ts";
import * as skill from "./skill.ts";
import {
  backendOf,
  buildOf,
  buildRepo,
  buildTag,
  inLlamaCpp,
  fetchShared,
  fingerprint,
  LLAMA_CPP,
  byUse,
  visionApart,
  sendUrl,
  sharedFile,
  sharedId,
  runtimeOf,
  sortArgs,
  toRun,
} from "./share.ts";

/** A mistake the user can fix (shown as is, answered with 400). */
export class UserError extends Error {}

export type Theme = "auto" | "light" | "dark";

export interface Settings {
  /** Model folders of the user's own, looked through with the common ones (src/models.ts). */
  folders: string[];
  /** llama-server files or llama.cpp checkouts, besides the one on the PATH. */
  binaries: string[];
  /** The build a run uses when it names none; "": the PATH's, else the first that works. */
  defaultBinary: string;
  gatewayPort: number;
  gatewayKey: string;
  /** The gateway also on this computer's tailnet addresses (Tailscale), for the user's other devices. */
  tailnet: boolean;
  /** There, the user's own devices (same Tailscale user, not tagged) need no key (src/gateway.ts). */
  ownDevices: boolean;
  /** The speech model /v1/audio/transcriptions runs (src/speech.ts): its path; "" the first found, "off" none. */
  speechModel: string;
  /** The language assumed when a request names none ("en"…); "": the model tells, if it can. */
  speechLanguage: string;
  /** The voice /v1/audio/speech reads with (src/voice.ts): its path; "" the first found, "off" none. */
  voiceModel: string;
  /** The provider llamatop owns in pi's and opencode's configs. */
  providerId: string;
  /** Where those configs are; "": the usual place. */
  configPaths: Record<Client, string>;
  theme: Theme;
  /** The context new runs get (tokens; the model's own when it was trained on less). */
  defaultContext: number;
  /** Keep the graphics cards from powering down while a run is loading or ready (src/awake.ts). */
  keepCardsAwake: boolean;
  /** Starting a run stops the others (by hand or on request through the gateway), as if every run were exclusive. */
  oneRun: boolean;
  /** Minutes a run started on request may sit unused before it's stopped (0: never); the next request starts it again. */
  unloadAfter: number;
  /** Keep the runs' conversations on disk (--cache-disk): a run started again goes on without reading them again. */
  diskCache: boolean;
  /** The most they take there, all runs together, in GB (GiB); the ones unused for longest go first. */
  diskCacheGB: number;
}

export interface Shell {
  chooseFolder?(title: string): Promise<string | null>;
  chooseFile?(title: string): Promise<string | null>;
  setTheme?(theme: Theme): void;
}

const defaults = (): Settings => ({
  folders: [],
  binaries: [],
  defaultBinary: "",
  gatewayPort: 9931,
  gatewayKey: randomUUID().replaceAll("-", ""),
  tailnet: false,
  ownDevices: false,
  speechModel: "",
  speechLanguage: "",
  voiceModel: "",
  providerId: "llamatop",
  configPaths: { pi: "", opencode: "" },
  theme: "auto",
  // a model's full context is often 262 144 tokens or more: 12 GB of KV cache for a 4B model, which a sleeping
  // card moves into the computer's memory. pi's and opencode's prompts fit in 32K with room to work, and
  // they compact their sessions against the contextWindow llamatop writes for them.
  defaultContext: 32768,
  keepCardsAwake: true,
  // two models rarely fit on one card together: the second would push the first into the computer's memory
  oneRun: true,
  // a loaded model keeps its card awake (and held awake, with keepCardsAwake): stopping an unused one lets the card
  // power down, which also clears a card stuck at full power with nothing to do (amdgpu, RX 7600 XT)
  unloadAfter: 15,
  // off: it writes what's said to the models to the disk, gigabytes of it, and llama.cpp calls it experimental
  diskCache: false,
  diskCacheGB: 4,
});

/** The id a speech model has in /v1/models: its file's name without .gguf. */
const speechName = (m: ModelFile) => m.file.replace(/\.gguf$/i, "");

function readJson<T>(path: string, fallback: T): T {
  try {
    return JSON.parse(readFileSync(path, "utf8")) as T;
  } catch {
    return fallback;
  }
}

/** Written whole through a temporary file: a crash mid-write never leaves half a file. */
function writeJson(path: string, value: unknown) {
  const tmp = `${path}.tmp`;
  writeFileSync(tmp, `${JSON.stringify(value, null, 2)}\n`);
  renameSync(tmp, path);
}

/** The memory for a run's saved conversations (--cache-ram) when it sets none, in MiB (src/runs.ts
 * cacheRamDefault): `run`, its own part of the computer's `ram`, from where llama-fit-params put it ("fit"), or from
 * its model's header with all of it counted there ("model": no llama-fit-params beside its build, or not asked yet). */
export interface CacheRam {
  mib: number;
  run: number;
  ram: number;
  from: "fit" | "model";
}

/** A run's tokens and seconds over every start with the settings it was `launched` with (speeds.json). */
interface Speed {
  launched: string;
  totals: Totals;
  at: number;
}

/** A run's last measuring (bench.json), and the settings it was `launched` with then. */
interface Bench {
  launched: string;
  /** The version of the test (src/bench.ts TEST); none: 1. Another one's figures don't compare. */
  test?: number;
  at: number;
  results: Results;
  memory: SharedRun["memory"];
  /** % of the processor other programs were using meanwhile (src/busy.ts), and the one that used the most; none:
   * measured before 0.1.30. Its name stays here: it isn't shared. */
  busy?: number;
  busyBy?: string;
  /** What sharing it would send; null when it can't be (`why`). */
  record: SharedRun | null;
  why: string;
}

/** The cards a server's model is on. */
const cardsUsed = (p: Placement) => Object.keys(p.model).filter((name) => !isHostBuffer(name));

/** What a server holds, in MiB, on the cards its model is on and in the computer's memory. The vision model is on the
 * first of them unless the run says otherwise. */
function memoryOf(p: Placement, args: string[]): SharedRun["memory"] {
  const used = cardsUsed(p);
  const elsewhere = ["-mmdev", "--mmproj-device", "--no-mmproj-offload"].some((a) => args.includes(a));
  let card = used.length && !elsewhere ? p.vision : 0;
  let host = 0;
  for (const part of [p.model, p.context, p.compute, p.cache])
    for (const [where, mib] of Object.entries(part)) {
      if (isHostBuffer(where)) host += mib;
      else if (used.includes(where)) card += mib;
    }
  return { card: Math.round(card), host: Math.round(host) };
}

/** Text from this computer (a model's title, the processor's name) as a record takes it: one plain line. */
const plain = (text: string, most: number) =>
  text
    // eslint-disable-next-line no-control-regex
    .replace(/[\u0000-\u001f\u007f<>`]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, most);

/** The system, without what tells this computer from others: "Linux 7.3 x64", "Windows 11 Pro x64". */
const system = () => {
  const short = release().split(".").slice(0, 2).join(".");
  const name =
    process.platform === "win32"
      ? version()
      : process.platform === "darwin"
        ? `macOS (Darwin ${short})`
        : `Linux ${short}`;
  return plain(`${name} ${arch()}`, 60);
};

const add = (a: Totals, b: Totals): Totals => ({
  written: { tokens: a.written.tokens + b.written.tokens, seconds: a.written.seconds + b.written.seconds },
  read: { tokens: a.read.tokens + b.read.tokens, seconds: a.read.seconds + b.read.seconds },
});

const str = (v: unknown) => (typeof v === "string" ? v : "");
const expand = (p: string) => (p.startsWith("~/") || p === "~" ? join(homedir(), p.slice(1)) : p);

export class Core {
  readonly dir: string;
  settings: Settings;
  runs: Run[];
  models: ModelFile[] = [];
  binaries: Binary[] = [];
  appVersion = "dev";
  shell: Shell = {};
  scanning = false;
  gateway: Gateway | null = null;
  gatewayError = "";
  /** Where the gateway is on the tailnet, when it's let in and Tailscale is up. */
  tailnet: Tailnet | null = null;
  #tailnetTimer: ReturnType<typeof setInterval> | undefined;
  readonly processes: Processes;
  readonly awake: Awake;
  readonly #finder = new ModelFinder();
  readonly #builds = new Binaries();
  readonly #fitter = new Fitter();
  readonly #listeners = new Set<() => void>();
  readonly #lastUsed = new Map<string, number>();
  /** Gateway requests under way, by run name. */
  readonly #inFlight = new Map<string, number>();
  /** Per run, the user's other devices with a request to it under way, and how many each. */
  readonly #usedBy = new Map<string, Map<string, number>>();
  #idleTimer: ReturnType<typeof setInterval> | undefined;
  #changeTimer: ReturnType<typeof setTimeout> | undefined;
  /** By run id (speeds.json). */
  #speeds: Record<string, Speed>;
  /** What each running server's totals add to: the saved ones when it started with the same settings. */
  readonly #speedBase = new Map<string, { startedAt: number; totals: Totals }>();

  /** The measuring under way (src/bench.ts): of which run, and how far it is. */
  bench: (Step & { runId: string; startedAt: number }) | null = null;
  #benchStop: AbortController | null = null;
  /** By run id (bench.json). */
  #benches: Record<string, Bench>;

  /** The settings an agent is having tried on a run (src/search.ts), or had tried last. */
  search: Search | null = null;
  #searching: Promise<void> | null = null;
  /** The searches of the last hours, for Search.round. */
  #searches: { model: string; at: number }[] = [];
  /** What the tries measured, by their settings, until llamatop closes: the same ones asked again aren't measured again,
   * and a run saved from any of them has its figures. */
  readonly #tried = new Map<string, Bench>();
  /** The runs up when it began: one may be the agent's own model, whose next request waits for the end (ensure). */
  #askers = new Set<string>();
  /** The run being tried: in no list, no file, and no config. */
  #trial: Run | null = null;

  readonly speech: SpeechToText;
  readonly voice: Voice;
  /** ffmpeg, which speech to text needs: where it is, or how to install it (src/ffmpeg.ts). */
  readonly ffmpeg = new Ffmpeg();

  /** `speechWorker`: acp-chat's speech-worker.mjs, where the desktop app's package has it (src/speech.ts). */
  constructor(dir: string, options: { speechWorker?: string } = {}) {
    this.dir = dir;
    this.speech = new SpeechToText({
      ...(options.speechWorker ? { worker: options.speechWorker } : {}),
      log: (line) => console.error(line),
    });
    this.voice = new Voice(join(dir, "voice-pid.json"), () => this.changed());
    mkdirSync(dir, { recursive: true });
    this.settings = { ...defaults(), ...readJson<Partial<Settings>>(join(dir, "settings.json"), {}) };
    // a settings.json from before a client was added lacks its entry
    const paths: Partial<Settings["configPaths"]> = this.settings.configPaths;
    this.settings.configPaths = { pi: paths.pi ?? "", opencode: paths.opencode ?? "" };
    // a run from before drafts were a field has none (one typed in its extra args stays there)
    this.runs = readJson<Run[]>(join(dir, "runs.json"), []).map((r) => ({ ...r, draft: r.draft ?? "" }));
    this.#finder.load(readJson(join(dir, "models.json"), []));
    this.#speeds = readJson(join(dir, "speeds.json"), {});
    this.#benches = readJson(join(dir, "bench.json"), {});
    this.#llamaDir = join(dir, "llama.cpp");
    this.#conversations = join(dir, "conversations");
    this.awake = new Awake(join(dir, "awake.json"));
    this.processes = new Processes(join(dir, "pids.json"), () => {
      this.#holdCards();
      this.changed();
    });
    this.processes.onTotals = (p) => this.#keepSpeed(p);
  }

  /** A server's totals grew: its run's speed, over this start and the earlier ones with the same settings, kept. */
  #keepSpeed(p: Running) {
    let base = this.#speedBase.get(p.runId);
    if (base?.startedAt !== p.startedAt) {
      const saved = this.#speeds[p.runId];
      base = { startedAt: p.startedAt, totals: saved?.launched === p.launched ? saved.totals : noTotals() };
      this.#speedBase.set(p.runId, base);
    }
    this.#speeds[p.runId] = { launched: p.launched, totals: add(base.totals, p.totals), at: Date.now() };
    this.#saveSpeeds();
  }
  #saveSpeeds() {
    try {
      writeJson(join(this.dir, "speeds.json"), this.#speeds);
    } catch {
      /* only a figure to show: not worth failing for */
    }
  }

  /** Cards awake while a run is loading or ready (and the setting is on), back to their own way otherwise. */
  #holdCards(again = false) {
    const want = this.settings.keepCardsAwake && this.processes.live().length > 0;
    // called on every line a server writes: only a change is acted on
    if (want === this.#cardsWanted && !again) return;
    this.#cardsWanted = want;
    if (want || this.awake.holding) this.awake.hold(want);
  }
  #cardsWanted = false;

  /** Ask for the right to switch the cards' power saving (the system's password dialog), then use it at once. */
  async allowCards() {
    try {
      await this.awake.allow();
    } catch (e) {
      throw new UserError((e as Error).message);
    }
    this.#holdCards(true);
    this.changed();
  }

  async init() {
    writeJson(join(this.dir, "settings.json"), this.settings); // the gateway key, kept from the first start
    this.awake.recover();
    const reaped = this.processes.reap() + this.voice.reap();
    if (reaped) console.log(`Stopped ${reaped} llama-server(s) left running by a previous llamatop`);
    await this.startGateway();
    this.#syncSkill();
    this.#idleTimer = setInterval(() => void this.unloadIdle(), 30_000);
    this.#idleTimer.unref?.();
    await this.scan();
    if (this.autoGetLlamaCpp && llamacpp.supported()) {
      // first start (no working llama-server anywhere): get one; else only see whether a newer one is out
      if (!this.binaries.some((b) => b.ok)) void this.getLlamaCpp();
      else if (llamacpp.installed(this.#llamaDir)) void this.checkLlamaCpp();
    }
  }

  // ------------------------------------------------------------------ llama.cpp from its releases

  /** Download llama.cpp by itself when no working build is found (the app does; tests and tools/dev.ts don't). */
  autoGetLlamaCpp = false;
  readonly #llamaDir: string;
  /** Where runs keep their conversations (Settings' diskCache). */
  readonly #conversations: string;
  #latest: llamacpp.Build | null = null;
  #getting: AbortController | null = null;
  llamaJob: llamacpp.Progress | null = null;
  llamaError = "";

  /** Asks GitHub for the newest build (for Settings' Update button); a failure is only noted. */
  async checkLlamaCpp() {
    try {
      this.#latest = await llamacpp.latestBuild(AbortSignal.timeout(15_000));
      this.llamaError = "";
    } catch (e) {
      this.llamaError = `Could not ask GitHub for llama.cpp's newest build: ${(e as Error).message}`;
    }
    this.changed();
  }

  /** Download the newest build for this system and use it (the builds are looked at again). */
  async getLlamaCpp() {
    if (this.#getting) return;
    this.#getting = new AbortController();
    this.llamaJob = { phase: "download", done: 0, total: 0 };
    this.llamaError = "";
    this.changed();
    try {
      const build = await llamacpp.latestBuild(this.#getting.signal);
      if (!build) throw new Error(`llama.cpp publishes no build for this system (${llamacpp.PLATFORM})`);
      this.#latest = build;
      await llamacpp.install(
        this.#llamaDir,
        build,
        (p) => {
          this.llamaJob = p;
          this.changed();
        },
        this.#getting.signal,
      );
      await this.#listBuilds();
    } catch (e) {
      this.llamaError = (e as Error).message;
    } finally {
      this.#getting = null;
      this.llamaJob = null;
      this.changed();
    }
  }

  /** The builds: the PATH's, the user's own, then the one llamatop downloaded (theirs come first). */
  async #listBuilds() {
    const got = llamacpp.installed(this.#llamaDir);
    const list = await this.#builds.list([...this.settings.binaries, ...(got ? [got.server] : [])]);
    this.binaries = list.map((b) => ({ ...b, downloaded: b.path === got?.server }));
    // the default may be none of these: asked too, so whether there's a voice is known once the builds are (voiceBinary)
    const usual = this.settings.defaultBinary || onPath();
    if (usual) {
      this.#builds.about(usual, () => this.changed());
      await this.#builds.asked(usual);
    }
  }

  /** Stops the runs started on request that have been ready and unused for Settings' unloadAfter minutes. */
  async unloadIdle(now = Date.now()) {
    await this.voice.unloadIdle(now);
    const after = this.settings.unloadAfter * 60_000;
    if (!after || this.bench) return;
    for (const p of this.processes.live()) {
      const run = this.runs.find((r) => r.id === p.runId);
      if (p.phase !== "ready" || !run?.onDemand) continue; // one started for good stays
      if (this.#inFlight.get(p.name) || p.speed.busy) continue;
      const since = Math.max(p.readyAt, this.#lastUsed.get(p.name) ?? 0);
      if (now - since < after) continue;
      console.log(`Stopping ${p.name}: unused for ${Math.round((now - since) / 60_000)} min`);
      await this.processes.stop(p.runId);
    }
  }

  async stop() {
    this.#getting?.abort();
    this.#benchStop?.abort();
    await Promise.all([this.processes.stopAll(), this.voice.close()]);
    this.#cardsWanted = false;
    this.awake.hold(false);
    clearInterval(this.#tailnetTimer);
    clearInterval(this.#idleTimer);
    this.speech.close();
    await this.gateway?.close();
    this.gateway = null;
  }

  /** The speech model the gateway runs: Settings' choice, else the first found; null when off or none. */
  speechModel(): ModelFile | null {
    const want = this.settings.speechModel;
    if (want === "off") return null;
    const found = this.models.filter((m) => m.kind === "speech");
    return (want ? found.find((m) => m.path === want) : found[0]) ?? null;
  }

  /** The voice the gateway reads with: Settings' choice, else the first model found that only speaks; null when off or none. */
  voiceModel(): ModelFile | null {
    const want = this.settings.voiceModel;
    if (want === "off") return null;
    return this.models.find((m) => (want ? m.path === want && m.voice : m.kind === "voice")) ?? null;
  }

  /** The build that runs the voice: the default one if it can speak, else the first that can; null when none can. */
  voiceBinary(): string | null {
    // (the default may be in no list; what it says of itself is asked once, and remembered)
    const usual = this.settings.defaultBinary || onPath();
    if (usual && this.#builds.about(usual, () => this.changed())?.speaks) return usual;
    return this.binaries.find((b) => b.ok && b.speaks)?.path ?? null;
  }

  // ------------------------------------------------------------------ change notices

  /** Call `fn` after changes (several in a row: once). Returns the unsubscribe. */
  onChange(fn: () => void) {
    this.#listeners.add(fn);
    return () => this.#listeners.delete(fn);
  }
  changed() {
    clearTimeout(this.#changeTimer);
    this.#changeTimer = setTimeout(() => {
      for (const fn of this.#listeners) fn();
    }, 50);
  }

  /** Runs changed: kept, and pi's and opencode's configs follow at once. */
  #saveRuns() {
    writeJson(join(this.dir, "runs.json"), this.runs);
    this.syncClients();
  }
  #saveSettings() {
    writeJson(join(this.dir, "settings.json"), this.settings);
    this.changed();
  }

  // ------------------------------------------------------------------ what's on disk

  folders() {
    return [...commonFolders(), ...this.settings.folders];
  }

  /** Look through the folders for models, and ask the builds their versions. */
  async scan() {
    if (this.scanning) return;
    this.scanning = true;
    this.changed();
    try {
      this.models = await this.#finder.find(this.folders());
      writeJson(join(this.dir, "models.json"), this.#finder.dump());
      await this.#listBuilds();
      // a run with no context set tells clients its model's: known once the models are read
      this.syncClients();
    } finally {
      this.scanning = false;
      this.changed();
    }
  }

  model(path: string) {
    return this.models.find((m) => m.path === path);
  }

  /** The llama-server a run starts. */
  binaryFor(run: Run): string {
    if (run.binary) return run.binary;
    if (this.settings.defaultBinary) return this.settings.defaultBinary;
    return onPath() ?? this.binaries.find((b) => b.ok)?.path ?? "llama-server";
  }

  // ------------------------------------------------------------------ the gateway

  async startGateway() {
    await this.gateway?.close();
    this.gateway = null;
    clearInterval(this.#tailnetTimer);
    this.tailnet = this.settings.tailnet ? await findTailnet() : null;
    if (this.settings.tailnet) {
      // Tailscale coming up, going down or changing address: listen where it is now (checked twice a minute,
      // and only the interfaces: no command run)
      const at = this.tailnet?.addresses.join() ?? "";
      this.#tailnetTimer = setInterval(() => {
        if (tailnetAddresses().join() !== at) void this.startGateway();
      }, 30_000);
      this.#tailnetTimer.unref?.();
    }
    const runs = {
      list: () =>
        this.runs.map((r) => ({
          name: r.name,
          ready: this.processes.get(r.id)?.phase === "ready",
          context: Number(r.options.ctx) || this.model(r.model)?.contextLength || 0,
          efforts: this.model(r.model)?.efforts,
          thinkingSwitch: this.model(r.model)?.thinkingSwitch,
        })),
      ensure: (name: string) => this.ensure(name),
      only: () => {
        const live = this.processes.live().filter((p) => p.phase === "ready");
        return live.length === 1 ? live[0] : null;
      },
      used: (name: string, by?: string) => {
        this.#lastUsed.set(name, Date.now());
        this.#inFlight.set(name, (this.#inFlight.get(name) ?? 0) + 1);
        if (by) {
          const devices = this.#usedBy.get(name) ?? new Map<string, number>();
          devices.set(by, (devices.get(by) ?? 0) + 1);
          this.#usedBy.set(name, devices);
        }
        this.changed();
      },
      done: (name: string, by?: string) => {
        this.#lastUsed.set(name, Date.now());
        const n = (this.#inFlight.get(name) ?? 1) - 1;
        if (n > 0) this.#inFlight.set(name, n);
        else this.#inFlight.delete(name);
        const devices = by ? this.#usedBy.get(name) : undefined;
        if (devices && by) {
          const left = (devices.get(by) ?? 1) - 1;
          if (left > 0) devices.set(by, left);
          else devices.delete(by);
          if (!devices.size) this.#usedBy.delete(name);
          this.changed();
        }
      },
      unload: async (name: string) => {
        const run = this.runs.find((r) => r.name === name);
        if (!run) throw new GatewayError(404, `llamatop has no run named "${name}"`);
        await this.processes.stop(run.id);
      },
      agent: (req: AgentRequest) => answerAgent(this, req),
      speech: () => {
        const m = this.speechModel();
        return m ? { name: speechName(m) } : null;
      },
      transcribe: (audio: Uint8Array, type: string, language?: string) => {
        const m = this.speechModel();
        if (!m) throw new GatewayError(404, "no speech model (Settings → Speech to text)");
        const ffmpeg = this.ffmpeg.path();
        if (!ffmpeg)
          throw new GatewayError(
            503,
            `speech to text needs ffmpeg, which isn't installed: ${this.ffmpeg.install} (then try again)`,
          );
        return this.speech.transcribe(m, ffmpeg, this.settings.speechLanguage, audio, type, language);
      },
      voice: () => {
        const m = this.voiceModel();
        // (one no build can run isn't offered: clients would ask it for nothing)
        if (!m || !this.voiceBinary()) return null;
        return {
          name: speechName(m),
          ready: this.voice.phase() === "ready",
          languages: m.voice?.languages ?? [],
        };
      },
      speak: async () => {
        const m = this.voiceModel();
        if (!m) throw new GatewayError(404, "no voice model (Settings → Reading aloud)");
        this.voiceBinary(); // asks the default build what it can do, if it wasn't yet
        await this.#builds.asked(this.settings.defaultBinary);
        const binary = this.voiceBinary();
        if (!binary)
          throw new GatewayError(
            503,
            "none of your llama.cpp builds can read aloud: it needs one from November 2026 or later",
          );
        try {
          return await this.voice.up(m, speechName(m), binary);
        } catch (e) {
          throw new GatewayError(503, (e as Error).message);
        }
      },
      speaking: (on: boolean) => (on ? this.voice.used() : this.voice.done()),
    };
    const open = (tailnet?: Tailnet) =>
      startGateway(runs, {
        port: this.settings.gatewayPort,
        key: () => this.settings.gatewayKey,
        tailnet: tailnet && { ...tailnet, ownDevices: () => this.settings.ownDevices },
      });
    this.gatewayError = "";
    try {
      this.gateway = await open(this.tailnet?.addresses.length ? this.tailnet : undefined);
    } catch (e) {
      let err = e as NodeJS.ErrnoException;
      if (this.tailnet?.addresses.length) {
        // the tailnet's address went away between finding it and listening: this computer only, said so
        this.tailnet = null;
        try {
          this.gateway = await open();
          this.gatewayError = `Not on your tailnet (${err.message}): on this computer only`;
        } catch (e2) {
          err = e2 as NodeJS.ErrnoException;
        }
      }
      if (!this.gateway)
        this.gatewayError =
          err.code === "EADDRINUSE"
            ? `Port ${this.settings.gatewayPort} is taken (another llama-server?): stop it, or pick another port`
            : err.message;
    }
    this.changed();
  }

  gatewayUrl() {
    return `http://127.0.0.1:${this.gateway?.port ?? this.settings.gatewayPort}/v1`;
  }

  /** The gateway's address for the user's other devices; "" when the tailnet isn't let in or isn't up. */
  tailnetUrl() {
    if (!this.gateway || !this.tailnet?.name) return "";
    return `http://${this.tailnet.name}:${this.gateway.port}/v1`;
  }

  /** The server for the run a client names: started first if it's marked "start on request". */
  async ensure(name: string): Promise<Running> {
    const run = this.runs.find((r) => r.name === name);
    if (!run) throw new GatewayError(404, `llamatop has no run named "${name}"`);
    // the model that asked for a search was stopped for it: its next request has the answer to read, so it waits
    if (this.#searching && this.#askers.has(name)) await this.#searching;
    // another request beside the test would slow both, and the figures would be wrong
    if (this.bench)
      throw new GatewayError(503, "llamatop is measuring a run's speed: try again in a few minutes");
    const live = this.processes.get(run.id);
    if (live?.phase === "ready") return live;
    if (live?.phase !== "loading" && !run.onDemand) {
      throw new GatewayError(
        503,
        `"${name}" is not started: start it in llamatop, or turn on "Start on request"`,
      );
    }
    try {
      return await this.startRun(run.id);
    } catch (e) {
      throw new GatewayError(503, (e as Error).message);
    }
  }

  // ------------------------------------------------------------------ runs

  run(id: string): Run {
    const r = this.#trial?.id === id ? this.#trial : this.runs.find((x) => x.id === id);
    if (!r) throw new UserError("That run no longer exists");
    return r;
  }

  #names(except?: string) {
    return new Set(this.runs.filter((r) => r.id !== except).map((r) => r.name));
  }

  /**
   * The clients a new run is listed in: pi and opencode when they're installed (their config's folder exists),
   * so a model made here can be picked there at once; never one that isn't (no config made for it).
   */
  installedClients(): Run["clients"] {
    const has = (c: Client) => existsSync(dirname(this.configPath(c)));
    return { pi: has("pi"), opencode: has("opencode") };
  }

  /** A new run of the model at `path`, with nothing set: llama-server's own defaults. */
  createRun(path: string): Run {
    const run = this.newRun(path);
    this.runs.push(run);
    this.#saveRuns();
    return run;
  }

  /** The same, not kept: what a model is first tried with. */
  newRun(path: string): Run {
    const m = this.model(path);
    if (!m || m.kind !== "model") throw new UserError("Pick a model file");
    return {
      id: randomUUID(),
      name: nameFor(m.file, this.#names()),
      model: m.path,
      mmproj: m.mmproj[0] ?? "",
      draft: "",
      loras: [],
      binary: "",
      // set, not left empty: empty means the model's whole context (src/core.ts defaults)
      options: {
        ctx: m.contextLength
          ? Math.min(this.settings.defaultContext, m.contextLength)
          : this.settings.defaultContext,
        // one request at a time: with llama.cpp's auto (4 slots), pi's and opencode's side requests (a title) run
        // beside the answer and slow it
        parallel: 1,
      },
      extraArgs: "",
      env: {},
      onDemand: true,
      exclusive: false,
      clients: this.installedClients(),
      caps: { tools: m.tools, reasoning: m.reasoning },
    };
  }

  /** The same run under another name: the way to try another setting without losing this one. */
  duplicateRun(id: string): Run {
    const src = this.run(id);
    const copy: Run = structuredClone({ ...src, id: randomUUID(), clients: this.installedClients() });
    copy.name = nameFor(src.name, this.#names());
    this.runs.splice(this.runs.indexOf(src) + 1, 0, copy);
    this.#saveRuns();
    return copy;
  }

  /** Change a run from the window's form; checked first, nothing changed when something is wrong. */
  updateRun(id: string, patch: Record<string, unknown>) {
    const run = this.run(id);
    const next: Run = structuredClone(run);
    if ("name" in patch) {
      const name = cleanName(str(patch.name));
      if (!name) throw new UserError("A run needs a name");
      if (this.#names(id).has(name)) throw new UserError(`Another run is already named "${name}"`);
      next.name = name;
    }
    if ("model" in patch) {
      const m = this.model(str(patch.model));
      if (!m || m.kind !== "model") throw new UserError("Pick a model file");
      next.model = m.path;
    }
    if ("mmproj" in patch) next.mmproj = str(patch.mmproj);
    if ("draft" in patch) {
      const d = str(patch.draft);
      const m = d ? this.model(d) : null;
      if (d && (!m || (m.kind !== "draft" && m.kind !== "model")))
        throw new UserError("Pick a draft model file");
      next.draft = d;
    }
    if ("loras" in patch) next.loras = Array.isArray(patch.loras) ? patch.loras.map(str).filter(Boolean) : [];
    if ("binary" in patch) next.binary = str(patch.binary);
    if ("options" in patch) next.options = cleanOptions((patch.options ?? {}) as Record<string, unknown>);
    if ("extraArgs" in patch) {
      next.extraArgs = str(patch.extraArgs);
      try {
        splitArgs(next.extraArgs);
      } catch (e) {
        throw new UserError((e as Error).message);
      }
    }
    if ("env" in patch) {
      try {
        next.env = cleanEnv((patch.env ?? {}) as Record<string, unknown>);
      } catch (e) {
        throw new UserError((e as Error).message);
      }
    }
    for (const k of ["onDemand", "exclusive"] as const) if (k in patch) next[k] = patch[k] === true;
    if (patch.clients && typeof patch.clients === "object") {
      const c = patch.clients as Record<string, unknown>;
      for (const k of CLIENTS) if (k in c) next.clients[k] = c[k] === true;
    }
    if (patch.caps && typeof patch.caps === "object") {
      const c = patch.caps as Record<string, unknown>;
      if ("tools" in c) next.caps.tools = c.tools === true;
      if ("reasoning" in c) next.caps.reasoning = c.reasoning === true;
    }
    Object.assign(run, next);
    this.#saveRuns();
  }

  /** The runs in the order the user dragged them to (the sidebar's, and pi's and opencode's lists). */
  reorderRuns(ids: string[]) {
    const byId = new Map(this.runs.map((r) => [r.id, r]));
    if (
      ids.length !== this.runs.length ||
      new Set(ids).size !== ids.length ||
      !ids.every((id) => byId.has(id))
    )
      throw new UserError("The runs changed meanwhile: try again");
    this.runs = ids.map((id) => byId.get(id)!);
    this.#saveRuns();
  }

  async deleteRun(id: string) {
    const run = this.run(id);
    await this.processes.stop(id);
    this.processes.forget(id);
    this.runs = this.runs.filter((r) => r !== run);
    this.#saveRuns();
    if (this.#speeds[id]) {
      delete this.#speeds[id];
      this.#saveSpeeds();
    }
    if (this.#benches[id]) {
      delete this.#benches[id];
      this.#saveBenches();
    }
  }

  /**
   * Start a run; with one run at a time (the default), or an exclusive run, the others are stopped first, and any
   * start stops a running exclusive one.
   */
  async startRun(id: string): Promise<Running> {
    const run = this.run(id);
    if (this.bench && this.bench.runId !== id)
      throw new UserError("A run is being measured: wait until it's done, or cancel it");
    const others = this.processes.live().filter((p) => p.runId !== id);
    const toStop =
      this.settings.oneRun || run.exclusive
        ? others
        : others.filter((p) => this.runs.find((r) => r.id === p.runId)?.exclusive);
    await Promise.all(toStop.map((p) => this.processes.stop(p.runId)));
    // right after a launch its build may not have said yet what it can do
    if (this.#build(run) === undefined) await this.#builds.asked(this.binaryFor(run));
    const can: Can = {
      ...this.can(run),
      cacheRam: await this.#cacheRamAtStart(run),
      // not while measuring: a prompt read back from the disk isn't the card's speed, and the test's texts aren't worth keeping
      disk: this.bench ? undefined : this.#diskFor(run),
    };
    if (can.disk) {
      try {
        // only this account's: llama.cpp writes the files readable by all
        mkdirSync(can.disk.dir, { recursive: true, mode: 0o700 });
      } catch (e) {
        console.error(`Conversations on disk: ${(e as Error).message}`);
        can.disk = undefined; // llama-server wouldn't start without the folder
      }
    }
    try {
      return await this.processes.start(run, this.binaryFor(run), { can });
    } catch (e) {
      // guessing ahead was llamatop's idea (auto), and the server didn't start with it: again without, for that model
      if (can.mtp && String(run.options.mtp ?? "auto") === "auto" && !this.#noMtp.has(run.model)) {
        this.#noMtp.add(run.model);
        try {
          return await this.processes.start(run, this.binaryFor(run), {
            can: { ...this.can(run), cacheRam: can.cacheRam, disk: can.disk },
          });
        } catch (e2) {
          throw new UserError((e2 as Error).message);
        }
      }
      throw new UserError((e as Error).message);
    }
  }

  /** Models that didn't start guessing ahead (MTP): started without it until llamatop restarts. */
  readonly #noMtp = new Set<string>();

  /** The run guesses ahead (MTP), as src/runs.ts runArgs decides it: on, or auto when the model and build can. */
  guesses(run: Run): boolean {
    const o = String(run.options.mtp ?? "auto");
    return o === "on" || (o === "auto" && !run.draft && this.can(run).mtp === true);
  }

  /** What the run's model and build can do that its flags don't say (src/runs.ts runArgs). */
  can(run: Run): Can {
    return {
      mtp:
        (this.model(run.model)?.mtp ?? 0) > 0 &&
        !this.#noMtp.has(run.model) &&
        this.#build(run)?.mtp === true,
      // a draft file of an architecture llama.cpp knows as one (DFlash, EAGLE-3), or a small model of the same family
      ...(run.draft ? { draft: DRAFT_ARCHS[this.model(run.draft)?.arch ?? ""] ?? "draft-simple" } : {}),
    };
  }

  /** Where the run keeps its conversations on disk, when Settings says so and its build can. */
  #diskFor(run: Run): Can["disk"] {
    if (!this.settings.diskCache || !this.#build(run)?.diskCache) return undefined;
    return { dir: this.#conversations, mib: this.settings.diskCacheGB * 1024 };
  }

  /** The conversations kept on disk: their files (named by llama.cpp), and how much they take in bytes. */
  #kept(): { files: string[]; size: number } {
    const files: string[] = [];
    let size = 0;
    try {
      for (const f of readdirSync(this.#conversations)) {
        if (!/^[0-9a-f]+-[0-9a-f]+\.cache$/.test(f)) continue;
        const path = join(this.#conversations, f);
        const st = statSync(path, { throwIfNoEntry: false });
        if (!st) continue; // a server made room since
        files.push(path);
        size += st.size;
      }
    } catch {
      // no folder yet: none kept
    }
    return { files, size };
  }

  /** Delete the conversations kept on disk (a loaded run still has its own in memory, and saves them as it stops). */
  clearConversations() {
    for (const f of this.#kept().files) rmSync(f, { force: true });
    this.changed();
  }

  /**
   * What the run's build says of itself: one of Settings' builds, or any other file the run names (asked once, by
   * path and modification time); undefined while that's being asked, null when the file isn't there.
   */
  #build(run: Run) {
    const bin = this.binaryFor(run);
    return this.binaries.find((b) => b.path === bin) ?? this.#builds.about(bin, () => this.changed());
  }

  /**
   * The memory for saved conversations (--cache-ram) of a run that sets none, worked out as it starts: from where
   * llama-fit-params puts it, with the cards' memory as it is then (the runs it stops already stopped).
   */
  async #cacheRamAtStart(run: Run): Promise<number | undefined> {
    if (ownCacheRam(run)) return undefined;
    // already started: processes.start waits for it, and the figure it started with stays
    const live = this.processes.get(run.id);
    if (live && (live.phase === "loading" || live.phase === "ready")) return this.cacheRam(run)?.mib;
    const { fit } = await this.fit(run.id);
    const c = this.#cacheRamFrom(run, fit);
    this.#cacheRams.set(run.id, { ...c, key: this.#cacheRamKey(run) });
    return c.mib;
  }

  /** What each run's saved conversations get, worked out at its start or when its page asked where it would go, for
   * the run as it was then (`key`). */
  readonly #cacheRams = new Map<string, CacheRam & { key: string }>();
  #cacheRamKey(run: Run) {
    return launchKey(this.binaryFor(run), runArgs(run), run.env);
  }

  /** cacheRamDefault for `run`, from what `fit` puts in the computer's memory (its part of the model, the token
   * tables included, its context and its compute buffers). */
  #cacheRamFrom(run: Run, fit: Fit | null): CacheRam {
    const ram = Math.floor(totalmem() / 2 ** 20);
    let used: number;
    if (fit) used = fit.host.model + fit.host.context + fit.host.compute;
    else {
      // without llama-fit-params nothing says what goes on the card: all of it is counted in the computer's memory
      const est = this.#estimate(run);
      used = est ? (est.total + est.disk) / 2 ** 20 : 0;
    }
    return { mib: cacheRamDefault(ram, used), run: Math.round(used), ram, from: fit ? "fit" : "model" };
  }

  /** The memory for saved conversations llamatop gives the run (src/runs.ts cacheRamDefault): what it started with,
   * or was last worked out for it as it is now; else from its model alone. null: the run sets its own. */
  cacheRam(run: Run): CacheRam | null {
    if (ownCacheRam(run)) return null;
    const known = this.#cacheRams.get(run.id);
    if (known?.key === this.#cacheRamKey(run)) {
      const { key: _, ...c } = known;
      return c;
    }
    return this.#cacheRamFrom(run, null);
  }

  /** The header's estimate of the run's memory (src/models.ts memoryEstimate); null: its model is gone. */
  #estimate(run: Run) {
    const m = this.model(run.model);
    if (!m) return null;
    return memoryEstimate(
      m,
      Number(run.options.ctx) || 0,
      String(run.options.cacheK ?? "f16"),
      String(run.options.cacheV ?? "f16"),
      run.mmproj ? (this.model(run.mmproj)?.size ?? 0) : 0,
      this.guesses(run),
      lazyMode(run),
      run.draft ? (this.model(run.draft)?.size ?? 0) : 0,
    );
  }

  /**
   * Where a run would go in memory, as llama.cpp works it out (src/fit.ts); null with the reason when its build
   * has no llama-fit-params. `busy`: other runs are loaded, so the cards' free memory doesn't count what they hold.
   */
  async fit(id: string): Promise<{ fit: Fit | null; why: string; busy: string[]; self: boolean }> {
    const run = this.run(id);
    // what holds card memory now: loaded runs, this one included, and ones still stopping
    const holding = this.processes.all().filter((p) => ["loading", "ready", "stopping"].includes(p.phase));
    const live = holding.filter((p) => p.runId !== id);
    const self = holding.some((p) => p.runId === id);
    // what's free on the cards changes as runs start and stop: answers from before don't hold
    const now = holding
      .map((p) => `${p.runId}:${p.phase}`)
      .sort()
      .join();
    if (now !== this.#fitLive) this.#fitter.forget();
    this.#fitLive = now;
    try {
      const fit = withBlocks(await this.#fitter.fit(run, this.binaryFor(run)), this.#loopedLayers(run));
      // not while it's loaded: the cards' memory it holds would move it into the computer's in the figures
      if (!self) {
        const c = { ...this.#cacheRamFrom(run, fit), key: this.#cacheRamKey(run) };
        const was = this.cacheRam(run);
        this.#cacheRams.set(id, c);
        if (was?.mib !== c.mib || was.run !== c.run) this.changed(); // the run's page shows it
      }
      return {
        fit,
        why: "",
        busy: live.map((p) => p.name),
        self,
      };
    } catch (e) {
      return { fit: null, why: (e as Error).message, busy: [], self: false };
    }
  }
  #fitLive = "";
  /** A looped model's layers in its file (0: not looped), for withBlocks. */
  #loopedLayers(run: { model: string }) {
    const m = this.model(run.model);
    return m?.looped ? m.layers : 0;
  }

  async stopRun(id: string) {
    if (this.bench?.runId === id) this.cancelBench();
    await this.processes.stop(this.run(id).id);
  }

  // ------------------------------------------------------------------ measuring a run, sharing it, using a shared one

  #saveBenches() {
    try {
      writeJson(join(this.dir, "bench.json"), this.#benches);
    } catch {
      /* the figures stay in the window until llamatop closes: not worth failing for */
    }
  }

  /**
   * Measure a run (src/bench.ts), alone on the computer: the runs that are up are stopped, it's started afresh with the
   * settings it has now, and at the end what was up before is up again. Resolves when done; the window follows
   * `bench`. A failure leaves the last figures as they were.
   */
  async benchRun(id: string): Promise<void> {
    const run = structuredClone(this.run(id));
    const live = this.#canMeasure(run);
    const stop = new AbortController();
    this.#benchStop = stop;
    try {
      await this.#alone(live, run, async () => {
        this.#benches[id] = await this.#measured(run, stop.signal);
        this.#saveBenches();
      });
    } catch (e) {
      if (stop.signal.aborted) throw new UserError("Measuring cancelled");
      throw e instanceof UserError ? e : new UserError(`Could not measure it: ${(e as Error).message}`);
    }
  }

  /** The runs that are up, when `run` can be measured now; throws why it can't. */
  #canMeasure(run: Run): Running[] {
    if (this.bench) throw new UserError("A run is already being measured");
    this.#roomForTest(run);
    const live = this.processes.live();
    const busy = live.find((p) => this.#inFlight.get(p.name) || p.speed.busy);
    if (busy) throw new UserError(`${busy.name} is answering: try again when it's done`);
    return live;
  }

  /** Waits, `ms` at most, for the runs to have nothing to answer: an agent's own request has just ended when it asks for
   * a search, and what the servers say of themselves is read every 3 s. */
  async quiet(ms = 15_000) {
    const end = Date.now() + ms;
    while (Date.now() < end && this.processes.live().some((p) => this.#inFlight.get(p.name) || p.speed.busy))
      await new Promise((r) => setTimeout(r, 200));
  }

  /** Throws when the run's model is gone, or its context is too small for the test. */
  #roomForTest(run: Run) {
    const model = this.model(run.model);
    if (!model) throw new UserError("Its model is missing");
    const context = Number(run.options.ctx) || model.contextLength;
    const slots = Number(run.options.parallel) || 1;
    if (context && context / slots < CONTEXT)
      throw new UserError(
        `The test needs ${CONTEXT} tokens of context${slots > 1 ? " for each slot" : ""}: this run has ${Math.floor(context / slots)}`,
      );
  }

  /** Do `work` with nothing else on the cards: the `live` runs are stopped first, and up again at the end. */
  async #alone(live: Running[], run: Run, work: () => Promise<void>) {
    this.bench = { step: 0, steps: 5, what: "Loading the model", runId: run.id, startedAt: Date.now() };
    this.changed();
    try {
      await Promise.all(live.map((p) => this.processes.stop(p.runId)));
      await work();
    } finally {
      this.bench = null;
      this.#benchStop = null;
      this.#lastUsed.set(run.name, Date.now()); // the idle timer starts from here
      const was = live.some((p) => p.runId === run.id);
      // it was measured without its conversations on disk: with them again if it stays up
      const again = was && !!this.#diskFor(run);
      if (!was || again) await this.processes.stop(run.id);
      for (const p of live) {
        if ((p.runId === run.id && !again) || !this.runs.some((r) => r.id === p.runId)) continue;
        void this.startRun(p.runId).catch(() => {}); // its page says what went wrong
      }
      this.changed();
    }
  }

  /** Start the run and measure it. */
  async #measured(run: Run, signal: AbortSignal): Promise<Bench> {
    const model = this.model(run.model)!;
    const startedAt = Date.now();
    const step = (s: Step) => {
      this.bench = { ...s, runId: run.id, startedAt };
      this.changed();
    };
    step({ step: 0, steps: 5, what: "Loading the model" });
    signal.throwIfAborted();
    const p = await this.startRun(run.id);
    signal.throwIfAborted();
    const watch = this.watch(p.pid);
    const results = await measure(p, {
      template: thinkingOff(model),
      signal,
      onStep: step,
      watch,
    });
    const { percent: busy, by: busyBy } = watch.busy() ?? {};
    const memory = memoryOf(p.placement, runArgs(run, this.can(run)));
    let record: SharedRun | null = null;
    let why = "";
    try {
      record = checkRecord(await this.#record(run, model, p, results, memory, busy));
    } catch (e) {
      why = (e as Error).message;
    }
    return { launched: p.launched, test: TEST, at: Date.now(), results, memory, busy, busyBy, record, why };
  }

  // ------------------------------------------------------------------ trying settings for an agent (src/search.ts)

  #key(run: Run) {
    return launchKey(this.binaryFor(run), runArgs(run, this.can(run)), run.env);
  }

  /** The same, whatever the run's name. */
  #settingsKey(run: Run) {
    return this.#key({ ...run, name: "" });
  }

  /** A run's last measuring, when it's of the settings it has now, by the test as it is now. */
  measuredAsIs(run: Run): Bench | null {
    const b = this.#benches[run.id];
    return b?.launched === this.#key(run) && b.test === TEST ? b : null;
  }

  /**
   * Try `changes` on `base` (a run, or newRun's), one after the other, each measured alone; `base` itself first unless
   * it was already. No run is touched: each try is a copy that's gone after. Everything that can be wrong with the asking
   * is thrown at once; then `search` fills in, and the promise returned with it resolves at the end.
   */
  beginSearch(base: Run, changes: Change[]): { search: Search; done: Promise<void> } {
    base = structuredClone(base);
    const asIs = this.measuredAsIs(base);
    const tries: Try[] = [
      {
        change: {},
        run: base,
        ...(asIs ? { results: asIs.results, memory: asIs.memory, busy: asIs.busy, busyBy: asIs.busyBy } : {}),
      },
      ...changes.map((change) => {
        const run = withChange(base, change, this.binaries);
        const before = this.#tried.get(this.#settingsKey(run));
        return {
          change,
          run,
          ...(before
            ? { results: before.results, memory: before.memory, busy: before.busy, busyBy: before.busyBy }
            : {}),
        };
      }),
    ];
    for (const t of tries) {
      this.#roomForTest(t.run);
      if (t.change.mtp === "on" && !this.model(t.run.model)!.mtp)
        throw new UserError("mtp: this model has no layer to guess ahead with. Try ngram instead");
    }
    const live = this.#canMeasure(base);
    const stop = new AbortController();
    this.#benchStop = stop;
    const now = Date.now();
    this.#searches = [
      ...this.#searches.filter((s) => now - s.at < 3 * 3_600_000),
      { model: base.model, at: now },
    ];
    const round = this.#searches.filter((s) => s.model === base.model).length;
    const search: Search = { name: base.name, tries, startedAt: now, endedAt: 0, cancelled: false, round };
    this.search = search;
    this.#askers = new Set(live.map((p) => p.name));
    const done = this.#alone(live, { ...base, id: "" }, async () => {
      const usual = await this.#hostNeed({ ...structuredClone(base), id: randomUUID() });
      for (const t of tries) {
        if (t.results) continue;
        if (stop.signal.aborted) break;
        await this.#tryOne(t, base, usual, stop.signal);
        this.changed();
      }
    })
      .catch((e: Error) => console.error(`Trying settings: ${e.message}`))
      .finally(() => {
        search.cancelled = stop.signal.aborted;
        search.endedAt = Date.now();
        this.#searching = null;
        this.changed();
      });
    this.#searching = done;
    return { search, done };
  }

  async #tryOne(t: Try, base: Run, usual: number, signal: AbortSignal) {
    const trial: Run = { ...structuredClone(t.run), id: randomUUID() };
    try {
      const tooBig = this.#tooBig(await this.#hostNeed(trial), usual);
      if (tooBig) throw new Error(tooBig);
      const b = await this.#measured(trial, signal);
      Object.assign(t, { results: b.results, memory: b.memory, busy: b.busy, busyBy: b.busyBy });
      this.#tried.set(this.#settingsKey(trial), b);
      // the run as it is: its page has the figures too
      if (!Object.keys(t.change).length && this.runs.some((r) => r.id === base.id)) {
        this.#benches[base.id] = b;
        this.#saveBenches();
      }
    } catch (e) {
      t.error = signal.aborted ? "cancelled" : (e as Error).message;
    } finally {
      await this.processes.stop(trial.id);
      this.processes.forget(trial.id);
      this.#trial = null;
      this.#cacheRams.delete(trial.id);
      this.#speedBase.delete(trial.id);
      if (this.#speeds[trial.id]) {
        delete this.#speeds[trial.id];
        this.#saveSpeeds();
      }
    }
  }

  /**
   * Why a try would take more of the computer's memory than there is ("": it doesn't, or nothing says). An agent asks for
   * things a person would think twice about, and a computer out of memory takes everything open with it. What the run
   * already takes as it is (`usual`) is the user's own choice, and goes.
   */
  #tooBig(need: number, usual: number): string {
    const free = freemem() / 2 ** 20;
    return need > usual + 512 && need > free - 2048
      ? `not tried: it needs ${(need / 1024).toFixed(1)} GB of the computer's memory, and ${(free / 1024).toFixed(1)} GB are free`
      : "";
  }

  /** What the run being tried keeps in the computer's memory, in MiB, as llama.cpp works it out (0: it can't say). A
   * mapped model doesn't count: the system drops its pages as it needs to. */
  async #hostNeed(run: Run): Promise<number> {
    this.#trial = run;
    const { fit } = await this.fit(run.id);
    return fit ? fit.host.context + fit.host.compute + (mapped(run) ? 0 : fit.host.model) : 0;
  }

  /** Keep `run` (a try's, or any copy) as a new run named `name`; its figures come with it when it was measured. */
  keepRun(run: Run, name: string): { run: Run; measured: boolean } {
    const kept: Run = {
      ...structuredClone(run),
      id: randomUUID(),
      name: nameFor(cleanName(name) || run.name, this.#names()),
      clients: this.installedClients(),
    };
    const tried = this.#tried.get(this.#settingsKey(kept));
    const at = this.runs.findIndex((r) => r.id === run.id);
    this.runs.splice(at < 0 ? this.runs.length : at + 1, 0, kept);
    if (tried) {
      this.#benches[kept.id] = { ...tried, launched: this.#key(kept) };
      this.#saveBenches();
    }
    this.#saveRuns();
    return { run: kept, measured: !!tried };
  }

  /** What others shared, for an agent to start from; a test gives its own. */
  sharedRuns = fetchAll;

  /** The cards the default build can use (asked once). */
  async cards() {
    return (
      (await this.#answer(() => this.#builds.cards(this.binaryFor({ binary: "" } as Run), () => {}))) ?? []
    );
  }

  /** The skill that tells agents how to ask (src/skill.ts), in the user's skill folders or out of them. */
  setSkill(on: boolean) {
    if (on) skill.install(this.dir, this.gatewayPort(), this.settings.gatewayKey);
    else skill.remove(this.dir);
    this.changed();
  }
  /** Installed and ours: its address and key follow the settings. */
  #syncSkill() {
    if (skill.installed(this.dir) !== "yes") return;
    try {
      skill.install(this.dir, this.gatewayPort(), this.settings.gatewayKey);
    } catch (e) {
      console.error(`The agents' skill: ${(e as Error).message}`);
    }
  }
  gatewayPort() {
    return this.gateway?.port ?? this.settings.gatewayPort;
  }

  /** Asks GitHub; a test answers itself. */
  isLlamaCpp = inLlamaCpp;

  /** Sees what else the computer does during the test of the server `pid`; a test makes it short. */
  watch = (pid: number): Watch =>
    process.platform === "linux" ? watchProcesses([pid, process.pid]) : watchGaps();

  /** Why the last measuring stopped short, and of which run ("": it didn't). */
  benchError = { runId: "", error: "" };

  /** benchRun for the window, which doesn't wait for it: what it can't start with is thrown, what fails later kept. */
  async beginBench(id: string) {
    if (this.bench) throw new UserError("A run is already being measured");
    this.benchError = { runId: "", error: "" };
    const work = this.benchRun(id);
    if (!this.bench) return work;
    work.catch((e: Error) => {
      this.benchError = { runId: id, error: e.message };
      this.changed();
    });
  }

  cancelBench() {
    this.#benchStop?.abort();
  }

  /** What sharing a measured run sends: nothing of the user's but the run itself (src/record.ts). */
  async #record(
    run: Run,
    model: ModelFile,
    p: Running,
    results: Results,
    memory: SharedRun["memory"],
    busy?: number,
  ): Promise<SharedRun> {
    const binary = this.binaryFor(run);
    const sorted = sortArgs(runArgs(run, this.can(run)), run.env);
    const known = await this.#answer(() => this.#builds.cards(binary, () => {}));
    const used = cardsUsed(p.placement);
    const cards = (known ?? []).filter((c) => used.includes(c.name));
    const apart = (known ?? []).some((c) => c.name === sorted.visionOn && !used.includes(c.name));
    // a value that's no card (none, a typo) isn't shared, and that's said
    if (sorted.visionOn && !apart && !used.includes(sorted.visionOn)) sorted.leftOut.push("-mmdev");
    const build =
      this.binaries.find((b) => b.path === binary) ?? (await this.#answer(() => this.#build(run)));
    const about = buildOf(build?.version ?? "");
    // the one llamatop downloaded is llama.cpp's own release
    const own = binary === llamacpp.installed(this.#llamaDir)?.server;
    const repo = own
      ? LLAMA_CPP
      : ((await buildRepo(binary, about.commit)) ??
        ((await this.isLlamaCpp(about.commit)) ? LLAMA_CPP : undefined));
    const tag = repo && (await buildTag(repo, about.commit));
    const runtime = p.pid ? await runtimeOf(p.pid) : undefined;
    return {
      v: 1,
      test: TEST,
      app: this.appVersion,
      at: new Date().toISOString().slice(0, 10),
      model: {
        ...(await sharedFile(model.path, model.size)),
        title: plain(model.title, 120),
        quant: plain(model.quant, 40),
        arch: plain(model.arch, 60),
      },
      ...(sorted.draft ? { draft: await sharedFile(sorted.draft, this.model(sorted.draft)?.size) } : {}),
      loras: await Promise.all(sorted.loras.map((l) => sharedFile(l))),
      vision: !!run.mmproj && (apart ? "other card" : true),
      flags: sorted.flags,
      env: sorted.env,
      leftOut: sorted.leftOut,
      context: Number(run.options.ctx) || model.contextLength || CONTEXT,
      build: {
        ...about,
        backend: plain(backendOf(used[0] ?? ""), 30),
        ...(repo ? { repo } : {}),
        ...(tag ? { tag } : {}),
        ...(runtime ? { runtime } : {}),
      },
      computer: {
        cards: cards.map((c) => ({ name: plain(c.label, 120), mib: c.mib })),
        cpu: plain(cpus()[0]?.model ?? "", 120),
        ramGB: Math.max(1, Math.round(totalmem() / 2 ** 30)),
        os: system(),
      },
      ...(busy === undefined ? {} : { busy }),
      memory,
      results,
    };
  }

  /** What a build says of itself, waited for (src/binaries.ts answers undefined while it asks). */
  async #answer<T>(ask: () => T | undefined): Promise<T | undefined> {
    for (let i = 0; i < 300; i++) {
      const v = ask();
      if (v !== undefined) return v;
      await new Promise((r) => setTimeout(r, 100));
    }
    return undefined;
  }

  /**
   * The GitHub page that sends a run's last measuring, filled in, and the record itself to paste when it's too long for
   * an address (`full` false). Nothing is sent from here: the user does, there. `repo`: where others can get the model.
   */
  shareRun(id: string, repo = ""): { url: string; full: boolean; json: string } {
    const bench = this.#benches[this.run(id).id];
    if (!bench) throw new UserError("Measure it first");
    if (!bench.record) throw new UserError(`It can't be shared: ${bench.why}`);
    if (bench.test !== TEST)
      throw new UserError(
        `Measured with ${benchName(bench.test ?? 1)}, and the current one is V${TEST}: measure it again first`,
      );
    const from = repo
      .trim()
      .replace(/^https:\/\/huggingface\.co\//, "")
      .replace(/\/$/, "");
    if (from && !isRepo(from)) throw new UserError("Where the model is from: owner/name, as on Hugging Face");
    const { repo: _, ...model } = bench.record.model;
    bench.record = { ...bench.record, model: { ...model, ...(from ? { repo: from } : {}) } };
    this.#saveBenches();
    const record = checkRecord(bench.record);
    return { ...sendUrl(record), json: JSON.stringify(record, null, 2) };
  }

  /** The file here that a shared run names: the same one, else one of the same name (`other`). */
  async #findShared(f: SharedFile): Promise<{ path: string; other: boolean } | null> {
    for (const m of this.models) {
      if (m.size === f.size && (await fingerprint(m.path).catch(() => "")) === f.hash)
        return { path: m.path, other: false };
    }
    const named = this.models.find((m) => m.file === f.file);
    return named ? { path: named.path, other: true } : null;
  }

  /** A new run with a shared run's settings, for a link to it; `notes`: what isn't the same here. */
  async useShared(link: string, fetched = fetchShared): Promise<{ id: string; notes: string[] }> {
    const id = sharedId(link);
    if (!id) throw new UserError("Paste a run's link from the shared runs' site");
    let shared: SharedRun;
    try {
      shared = await fetched(id);
    } catch (e) {
      throw new UserError(`Could not read that run: ${(e as Error).message}`);
    }
    const notes: string[] = [];
    const missing: string[] = [];
    const find = async (f: SharedFile | undefined) => {
      if (!f) return "";
      const found = await this.#findShared(f);
      if (!found) missing.push(`${f.file}${f.repo ? ` (huggingface.co/${f.repo})` : ""}`);
      else if (found.other) notes.push(`Your ${f.file} is another version of the file.`);
      return found?.path ?? "";
    };
    const path = await find(shared.model);
    const draft = await find(shared.draft);
    const loras: string[] = [];
    for (const l of shared.loras) loras.push(await find(l));
    if (missing.length)
      throw new UserError(
        `You don't have ${missing.join(", nor ")}. Put it in a model folder, look for models again, then retry`,
      );

    const cards = await this.cards();
    const need = Math.max(0, ...shared.computer.cards.map((c) => c.mib));
    // a 16 GB card says 16368 or 16384 MiB
    const smaller = (byUse(cards)[0]?.mib ?? 0) < need * 0.97;
    if (smaller) notes.push("Your card is smaller than theirs: llama.cpp decides what goes on it.");
    if (shared.build.repo && shared.build.repo !== LLAMA_CPP)
      notes.push(`It was measured with a build of ${shared.build.repo}: yours may lack some of its flags.`);
    if (shared.leftOut.length) notes.push(`Not shared, so not set: ${shared.leftOut.join(", ")}.`);

    const run = this.createRun(path);
    Object.assign(run, toRun(shared, { draft, loras }, smaller));
    if (!shared.vision) run.mmproj = "";
    else if (!run.mmproj) notes.push("It read pictures: you don't have this model's vision file (mmproj).");
    else if (shared.vision === "other card") {
      run.options = { ...run.options, mmprojDevice: visionApart(cards) };
      if (cards.length < 2)
        notes.push("It read pictures on a second card. You have one, so your processor reads them, slower.");
    }
    this.#saveRuns();
    return { id: run.id, notes };
  }

  log(id: string, since: number) {
    return this.processes.log(id, since);
  }

  // ------------------------------------------------------------------ pi and opencode

  configPath(client: Client) {
    return expand(this.settings.configPaths[client]) || defaultConfigPath(client);
  }

  clientPlan(client: Client): ClientPlan {
    const runs = this.runs
      .filter((r) => r.clients[client])
      .map((run) => ({ run, model: this.model(run.model) }));
    return planClient(client, this.configPath(client), this.settings.providerId, runs, {
      url: this.gatewayUrl(),
      key: this.settings.gatewayKey,
    });
  }

  /** How each config stands since it was last brought up to date: what it lists, and what went wrong. */
  clients: Record<Client, { path: string; listed: string[]; error: string; others: ClientPlan["others"] }> = {
    pi: { path: "", listed: [], error: "", others: [] },
    opencode: { path: "", listed: [], error: "", others: [] },
  };

  /**
   * Bring pi's and opencode's configs in line with the runs: called after every change to runs or settings, so a
   * switch turned on (or a run renamed, its context changed…) is in the config at once. A file only changes
   * when its llamatop provider differs; one that isn't valid JSON is left alone and the window says so.
   */
  syncClients() {
    for (const c of CLIENTS) {
      const plan = this.clientPlan(c);
      let error = plan.error;
      if (!error && plan.changed) {
        try {
          writeConfig(plan.path, plan.after);
        } catch (e) {
          error = `Could not write ${plan.path}: ${(e as Error).message}`;
        }
      }
      if (error) console.error(`${c}: ${error}`);
      this.clients[c] = { path: plan.path, listed: plan.runs, error, others: plan.others };
    }
    this.changed();
  }

  /** Take llamatop's provider `id` out of `path` (the provider was renamed, or the config moved). */
  #dropProvider(client: Client, path: string, id: string) {
    let text;
    try {
      text = readFileSync(path, "utf8");
    } catch {
      return; // no such file: nothing to take out
    }
    const after = withoutProvider(client, text, id);
    if (after !== text) writeConfig(path, after);
  }

  /** Remove one of the user's own providers that points at the gateway (its model list goes stale). */
  removeProvider(client: Client, id: string) {
    const plan = this.clientPlan(client);
    if (!plan.others.some((o) => o.id === id)) throw new UserError(`No provider "${id}" to remove`);
    writeConfig(plan.path, withoutProvider(client, plan.before, id));
    this.syncClients();
  }

  // ------------------------------------------------------------------ settings

  async setSettings(patch: Record<string, unknown>) {
    const s = this.settings;
    const was = {
      id: s.providerId,
      paths: { pi: this.configPath("pi"), opencode: this.configPath("opencode") },
    };
    let gateway = false;
    if ("gatewayPort" in patch) {
      const port = Number(patch.gatewayPort);
      if (!Number.isInteger(port) || port < 1 || port > 65535) throw new UserError("A port is 1 to 65535");
      gateway = port !== s.gatewayPort;
      s.gatewayPort = port;
    }
    if ("defaultContext" in patch) {
      const n = Number(patch.defaultContext);
      if (!Number.isInteger(n) || n < 512)
        throw new UserError("A context is a whole number of tokens, 512 or more");
      s.defaultContext = n;
    }
    if ("providerId" in patch) {
      const id = str(patch.providerId).trim();
      if (!/^[\w.-]+$/.test(id)) throw new UserError("A provider id is letters, digits, . _ and -");
      s.providerId = id;
    }
    if ("tailnet" in patch) {
      gateway ||= (patch.tailnet === true) !== s.tailnet;
      s.tailnet = patch.tailnet === true;
    }
    if ("ownDevices" in patch) s.ownDevices = patch.ownDevices === true; // read at each request
    if ("speechModel" in patch) {
      s.speechModel = str(patch.speechModel);
      this.speech.close(); // the next request loads the new one
    }
    if ("voiceModel" in patch) {
      s.voiceModel = str(patch.voiceModel);
      void this.voice.stop(); // the next request starts the new one
    }
    if ("speechLanguage" in patch) {
      const l = str(patch.speechLanguage).trim().toLowerCase();
      if (l && !/^[a-z]{2,3}$/.test(l))
        throw new UserError('A language is a code like "en" or "ar", or empty');
      s.speechLanguage = l;
    }
    if ("defaultBinary" in patch) s.defaultBinary = str(patch.defaultBinary);
    if ("oneRun" in patch) s.oneRun = patch.oneRun === true;
    if ("unloadAfter" in patch) {
      const n = Number(patch.unloadAfter);
      if (!Number.isInteger(n) || n < 0) throw new UserError("Minutes are a whole number, 0 for never");
      s.unloadAfter = n;
    }
    if ("diskCache" in patch) s.diskCache = patch.diskCache === true; // read as a run starts
    if ("diskCacheGB" in patch) {
      const n = Number(patch.diskCacheGB);
      if (!Number.isInteger(n) || n < 1) throw new UserError("The limit is a whole number of GB, 1 or more");
      s.diskCacheGB = n;
    }
    if ("keepCardsAwake" in patch) {
      s.keepCardsAwake = patch.keepCardsAwake === true;
      this.#holdCards();
    }
    if (patch.configPaths && typeof patch.configPaths === "object") {
      const c = patch.configPaths as Record<string, unknown>;
      for (const k of CLIENTS) if (k in c) s.configPaths[k] = str(c[k]).trim();
    }
    if ("theme" in patch && ["auto", "light", "dark"].includes(str(patch.theme))) {
      s.theme = patch.theme as Theme;
      this.shell.setTheme?.(s.theme);
    }
    if (patch.newGatewayKey === true) s.gatewayKey = randomUUID().replaceAll("-", "");
    this.#saveSettings();
    if (gateway) await this.startGateway();
    // a provider renamed or a config moved: the old entry would stay behind, pointing at runs it no longer has
    for (const c of CLIENTS) {
      if (was.id !== s.providerId || was.paths[c] !== this.configPath(c)) {
        try {
          this.#dropProvider(c, was.paths[c], was.id);
        } catch (e) {
          console.error(`${c}: ${(e as Error).message}`);
        }
      }
    }
    this.#syncSkill();
    this.syncClients(); // the gateway's address, its key, the provider id: all in the configs
  }

  async addFolder(path: string) {
    const p = expand(path.trim());
    if (!p) return;
    if (!this.settings.folders.includes(p)) this.settings.folders.push(p);
    this.#saveSettings();
    await this.scan();
  }
  async removeFolder(path: string) {
    this.settings.folders = this.settings.folders.filter((f) => f !== path);
    this.#saveSettings();
    await this.scan();
  }
  async addBinary(path: string) {
    const p = resolveBinary(expand(path.trim()));
    if (!p) return;
    if (!this.settings.binaries.includes(p)) this.settings.binaries.push(p);
    this.#saveSettings();
    await this.scan();
  }
  async removeBinary(path: string) {
    this.settings.binaries = this.settings.binaries.filter((b) => b !== path);
    if (this.settings.defaultBinary === path) this.settings.defaultBinary = "";
    this.#saveSettings();
    await this.scan();
  }

  // ------------------------------------------------------------------ what the window shows

  state() {
    const used = (name: string) => this.#lastUsed.get(name) ?? 0;
    return {
      version: this.appVersion,
      scanning: this.scanning,
      gateway: {
        url: this.gatewayUrl(),
        port: this.gateway?.port ?? this.settings.gatewayPort,
        up: !!this.gateway,
        error: this.gatewayError,
        key: this.settings.gatewayKey,
        tailnet: this.settings.tailnet
          ? {
              url: this.tailnetUrl(),
              // whether "Your own devices don't need the key" can work: Tailscale's command answered
              owners: !!this.tailnet?.peers,
            }
          : null,
      },
      ffmpeg: { path: this.ffmpeg.path(), install: this.ffmpeg.install },
      voice: (() => {
        const m = this.voiceModel();
        return m
          ? {
              path: m.path,
              name: speechName(m),
              title: m.title,
              languages: m.voice?.languages ?? [],
              phase: this.voice.phase(),
              /** A build can run it. */
              can: !!this.voiceBinary(),
            }
          : null;
      })(),
      speech: (() => {
        const m = this.speechModel();
        return m
          ? {
              path: m.path,
              name: speechName(m),
              title: m.title,
              languages: m.speech?.languages ?? [],
              detects: !!m.speech?.detects,
            }
          : null;
      })(),
      settings: this.settings,
      /** The conversations kept on disk, whether they still are or not. */
      kept: (({ files, size }) => ({ dir: this.#conversations, files: files.length, size }))(this.#kept()),
      cards: {
        list: this.awake.cards(),
        holding: this.awake.holding,
        error: this.awake.error,
        // shown before "Allow" asks for the password: exactly what it runs as root
        allowScript: this.awake.allowScript(),
      },
      configPaths: { pi: this.configPath("pi"), opencode: this.configPath("opencode") },
      /** The computer's memory, in bytes. */
      ram: totalmem(),
      clients: this.clients,
      commonFolders: commonFolders(),
      defaultBinary: this.binaryFor({ binary: "" } as Run),
      binaries: this.binaries,
      llamacpp: {
        supported: llamacpp.supported(),
        tag: llamacpp.installed(this.#llamaDir)?.tag ?? "",
        latest: this.#latest?.tag ?? "",
        size: this.#latest?.size ?? 0,
        job: this.llamaJob,
        error: this.llamaError,
      },
      models: this.models,
      bench: this.bench,
      benchError: this.benchError,
      // an agent's search under way, for the strip over every page
      search:
        this.search && !this.search.endedAt
          ? {
              name: this.search.name,
              done: this.search.tries.filter((t) => t.results || t.error).length,
              total: this.search.tries.length,
            }
          : null,
      skill: skill.installed(this.dir),
      runs: this.runs.map((run) => {
        const p = this.processes.get(run.id);
        const m = this.model(run.model);
        const known = this.#speeds[run.id];
        const cacheRam = this.cacheRam(run);
        const bench = this.#benches[run.id];
        return {
          ...run,
          missing: !m,
          command: commandLine(run, this.binaryFor(run), {
            ...this.can(run),
            cacheRam: cacheRam?.mib,
            disk: this.#diskFor(run),
          }),
          // whether its build can keep conversations on disk (undefined: being asked)
          diskCache: this.#build(run)?.diskCache,
          cacheRam,
          mtp: this.can(run).mtp === true,
          // whether its build has said what it can do yet (a build not in Settings is asked as it's first shown)
          buildKnown: this.#build(run) !== undefined,
          // the cards its build can use, for the form's picker (undefined: being asked; null: it couldn't say)
          cards: this.#builds.cards(this.binaryFor(run), () => this.changed()),
          mapped: mapped(run),
          guesses: this.guesses(run),
          // what llama.cpp uses for an option the run leaves empty, when the model's file says (else its own)
          defaults: m?.sampling ?? {},
          memory: this.#estimate(run),
          context: Number(run.options.ctx) || m?.contextLength || 0,
          lastUsed: used(run.name),
          // the user's other devices with a request to it under way (over the tailnet)
          usedBy: [...(this.#usedBy.get(run.name)?.keys() ?? [])],
          // its speed on average, kept from its earlier starts: what it's like when it's not running
          speed:
            known && known.totals.written.seconds > 0
              ? {
                  writing: rate(known.totals.written),
                  reading: rate(known.totals.read),
                  at: known.at,
                  // measured with other settings than it has now (a start with these begins afresh)
                  changed:
                    known.launched !== launchKey(this.binaryFor(run), runArgs(run, this.can(run)), run.env),
                }
              : null,
          // its last measuring, and whether it was with other settings than it has now
          bench: bench
            ? {
                at: bench.at,
                results: bench.results,
                memory: bench.memory,
                busy: bench.busy !== undefined && bench.busy >= BUSY ? bench.busy : 0,
                busyBy: bench.busyBy ?? "",
                record: bench.record,
                why: bench.why,
                test: bench.test ?? 1,
                oldTest: bench.test !== TEST,
                changed:
                  bench.launched !== launchKey(this.binaryFor(run), runArgs(run, this.can(run)), run.env),
              }
            : null,
          status: p
            ? {
                phase: p.phase,
                // started with other settings than the run has now: a restart applies them
                changed: p.launched !== launchKey(this.binaryFor(run), runArgs(run, this.can(run)), run.env),
                port: p.port,
                pid: p.pid,
                startedAt: p.startedAt,
                readyAt: p.readyAt,
                error: p.error,
                speed: p.speed,
                last: p.last,
                placement: p.placement,
                warnings: p.warnings,
              }
            : null,
        };
      }),
    };
  }
}
