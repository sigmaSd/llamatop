// Runs: what the user starts. A run is a model plus everything that changes how it behaves — the llama.cpp
// binary, its flags, its environment — under a name, which is also the model id pi and opencode see (through
// the gateway, src/gateway.ts). The same model can be in many runs (another context size, another build…).
// This file holds what a run is, the flags the window offers as a form, and how a run becomes a command line.
// Stored in runs.json (src/core.ts).

export interface Run {
  id: string;
  /** The model id clients ask for (llama-server's --alias): letters, digits, . _ - : and /. */
  name: string;
  model: string;
  /** An mmproj file, or "" for none. */
  mmproj: string;
  /** A draft model that guesses ahead for it (a DFlash or EAGLE-3 file, src/models.ts DRAFT_ARCHS), or "" for none. */
  draft: string;
  /** LoRA adapters, applied at full strength. */
  loras: string[];
  /** The llama-server to run; "" for the default one (Settings). */
  binary: string;
  /** The form's flags, by key (OPTIONS): only those set are passed. */
  options: Record<string, string | number | boolean>;
  /** Anything else, as typed after the command (quotes understood). */
  extraArgs: string;
  env: Record<string, string>;
  /** Started by the gateway when a client asks for it. */
  onDemand: boolean;
  /** Stops the other runs first (two big models don't fit together). */
  exclusive: boolean;
  /** Listed in pi's / opencode's configuration (src/clients.ts). */
  clients: { pi: boolean; opencode: boolean };
  /** What clients are told it can do (guessed from the chat template when the run is made). */
  caps: { tools: boolean; reasoning: boolean };
}

/** A flag the form offers. `choices` for a list; `kind` says how it's typed and passed. */
export interface Option {
  key: string;
  flag: string;
  label: string;
  help: string;
  kind: "number" | "text" | "choice" | "switch";
  choices?: string[];
  /** Shown greyed in an empty field: what llama-server does without the flag. */
  placeholder?: string;
  group: "Memory" | "Speed" | "Chat" | "Sampling";
}

const CACHE = ["f16", "bf16", "f32", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl", "f8_e4m3"];

/** The flags worth a field (from llama-server --help, build 12823, November 2026, and a few of master's, December
 * 2026); the rest go in extra args. */
export const OPTIONS: Option[] = [
  {
    key: "ctx",
    flag: "-c",
    label: "Context size",
    help: "Tokens of context; 0 or empty: the model's own",
    kind: "number",
    placeholder: "model's",
    group: "Memory",
  },
  {
    key: "ngl",
    flag: "-ngl",
    label: "GPU layers",
    help: "A number, auto or all",
    kind: "text",
    placeholder: "auto",
    group: "Memory",
  },
  {
    key: "device",
    flag: "-dev",
    label: "Cards",
    help: "Which to use, as llama-server --list-devices names them: Vulkan1, ROCm0, or several (Vulkan0,Vulkan1); none: the CPU only",
    kind: "text",
    placeholder: "all",
    group: "Memory",
  },
  {
    key: "mmprojDevice",
    flag: "-mmdev",
    label: "Pictures read on",
    help: "The card that reads pictures (the vision file), as --list-devices names it; none: the processor. Another card than the model's leaves it that much more memory",
    kind: "text",
    placeholder: "the model's",
    group: "Memory",
  },
  {
    key: "fit",
    flag: "--fit",
    label: "Fit to memory",
    help: "Lower unset options until the model fits",
    kind: "choice",
    choices: ["on", "off"],
    placeholder: "on",
    group: "Memory",
  },
  {
    key: "fitTarget",
    flag: "-fitt",
    label: "Fit margin (MiB)",
    help: "Card memory --fit keeps free; 0: none",
    kind: "number",
    placeholder: "1024",
    group: "Memory",
  },
  {
    key: "cacheK",
    flag: "-ctk",
    label: "K cache type",
    help: "Quantized: less memory, a little less precise",
    kind: "choice",
    choices: CACHE,
    placeholder: "f16",
    group: "Memory",
  },
  {
    key: "cacheV",
    flag: "-ctv",
    label: "V cache type",
    help: "Quantized V needs flash attention",
    kind: "choice",
    choices: CACHE,
    placeholder: "f16",
    group: "Memory",
  },
  {
    key: "cpuMoe",
    flag: "-ncmoe",
    label: "MoE layers on CPU",
    help: "Keep the experts of the first N layers in RAM",
    kind: "number",
    group: "Memory",
  },
  {
    key: "lazy",
    flag: "--lazy-mode",
    label: "Read big tables from disk",
    help: "A table read a row per word (Qwen4's 11.5 GB n-gram table) stays on the disk, read as needed, instead of in memory. Auto: tables over 4 GiB. Only from a mapped file (Load the model: auto or mmap)",
    kind: "choice",
    choices: ["auto", "on", "off"],
    placeholder: "auto",
    group: "Memory",
  },
  {
    key: "ple",
    flag: "--ple",
    label: "Table file",
    help: "Another precision of the model's table (Qwen4's engram/ files): replaces the one in the model",
    kind: "text",
    group: "Memory",
  },
  {
    key: "moeCache",
    flag: "--moe-cache-mib",
    label: "Expert cache on the card (MiB)",
    help: "Card memory for the experts most used of those kept in RAM: an MoE model too big for the card writes faster",
    kind: "number",
    placeholder: "0",
    group: "Memory",
  },
  {
    key: "swaFull",
    flag: "--swa-full",
    label: "Full SWA cache",
    help: "Sliding-window layers keep every token (more memory)",
    kind: "switch",
    group: "Memory",
  },
  {
    key: "mlock",
    flag: "--mlock",
    label: "Lock in RAM",
    help: "Never swap the model out",
    kind: "switch",
    group: "Memory",
  },
  {
    key: "loadMode",
    flag: "--load-mode",
    label: "Load the model",
    help: "auto: mapped from its file, which the system may drop when memory runs short and read again from the disk as needed (the card waits). none: read into the computer's memory once and kept there, big tables included (they can't be read from the disk then)",
    kind: "choice",
    choices: ["auto", "none", "mmap", "mlock", "mmap+mlock"],
    placeholder: "auto",
    group: "Memory",
  },
  {
    key: "cacheRam",
    flag: "--cache-ram",
    label: "Saved conversations (MiB)",
    help: "The computer's memory kept for conversations already read, so going back to one doesn't read it all again. Smaller when the model spills into the computer's memory: more would push the model out of it. 0: none",
    kind: "number",
    placeholder: "8192",
    group: "Memory",
  },
  {
    key: "flashAttn",
    flag: "-fa",
    label: "Flash attention",
    help: "",
    kind: "choice",
    choices: ["auto", "on", "off"],
    placeholder: "auto",
    group: "Speed",
  },
  {
    key: "mtp",
    flag: "--spec-type",
    label: "Guess ahead (MTP)",
    help: "A model with the layer for it guesses a few words and checks them at once: faster (Qwen 3.8 27B twice, Qwen4 1.3×), a little more card memory. Auto: when the model and the build can",
    kind: "choice",
    choices: ["auto", "on", "off"],
    placeholder: "auto",
    group: "Speed",
  },
  {
    key: "draftMax",
    flag: "--spec-draft-n-max",
    label: "Words guessed ahead",
    help: "At most, each time (MTP); more is not always faster: Qwen4 is fastest with 2",
    kind: "number",
    placeholder: "3",
    group: "Speed",
  },
  {
    key: "ngram",
    flag: "--spec-type",
    label: "Guess from repeats",
    help: "Guesses the next words from what the conversation already said (code, files read back): no model or card memory needed. Alone, or beside MTP, which then guesses where repeats don't. mod: the usual choice",
    kind: "choice",
    choices: ["ngram-mod", "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-cache"],
    placeholder: "none",
    group: "Speed",
  },
  {
    key: "ngramMin",
    flag: "--spec-ngram-mod-n-min",
    label: "Shortest guess",
    help: "ngram-mod only: a repeat that gives fewer words than this isn't tried. Lower: more guesses",
    kind: "number",
    placeholder: "48",
    group: "Speed",
  },
  {
    key: "ngramMax",
    flag: "--spec-ngram-mod-n-max",
    label: "Longest guess",
    help: "ngram-mod only: at most this many words at once. Shorter guesses waste less when one is wrong; long ones suit text copied with few changes",
    kind: "number",
    placeholder: "64",
    group: "Speed",
  },
  {
    key: "draftSampling",
    flag: "--spec-draft-sampling",
    label: "Guesses picked",
    help: "greedy: each guess is the likeliest word. probabilistic: guesses are sampled like the answer and checked by rejection sampling, so more are kept when the temperature is above 0",
    kind: "choice",
    choices: ["greedy", "probabilistic"],
    placeholder: "greedy",
    group: "Speed",
  },
  {
    key: "threads",
    flag: "-t",
    label: "Threads",
    help: "CPU threads while generating",
    kind: "number",
    placeholder: "auto",
    group: "Speed",
  },
  {
    key: "batch",
    flag: "-b",
    label: "Batch",
    help: "Logical batch size",
    kind: "number",
    placeholder: "2048",
    group: "Speed",
  },
  {
    key: "ubatch",
    flag: "-ub",
    label: "Micro-batch",
    help: "Physical batch size; smaller: a smaller compute buffer on the card",
    kind: "number",
    placeholder: "512",
    group: "Speed",
  },
  {
    key: "noOpOffload",
    flag: "--no-op-offload",
    label: "Keep RAM weights' work in RAM",
    help: "Don't copy the layers kept in the computer's memory to the card to read prompts: less card memory, so more of a MoE model fits (Inkling: with Micro-batch 256)",
    kind: "switch",
    group: "Memory",
  },
  {
    key: "parallel",
    flag: "-np",
    label: "Slots",
    help: "Requests served at once (the context is shared)",
    kind: "number",
    placeholder: "auto",
    group: "Speed",
  },
  {
    key: "splitMode",
    flag: "-sm",
    label: "Split mode",
    help: "Across several GPUs",
    kind: "choice",
    choices: ["layer", "row", "tensor", "none"],
    placeholder: "layer",
    group: "Speed",
  },
  {
    key: "cacheReuse",
    flag: "--cache-reuse",
    label: "Cache reuse",
    help: "Reuse prompt cache chunks of at least N tokens",
    kind: "number",
    group: "Speed",
  },
  {
    key: "jinja",
    flag: "--jinja",
    label: "Jinja template",
    help: "Needed for tool calls",
    kind: "choice",
    choices: ["on", "off"],
    placeholder: "on",
    group: "Chat",
  },
  {
    key: "reasoning",
    flag: "-rea",
    label: "Reasoning",
    help: "Thinking on, off, or as the template says",
    kind: "choice",
    choices: ["auto", "on", "off"],
    placeholder: "auto",
    group: "Chat",
  },
  {
    key: "reasoningBudget",
    flag: "--reasoning-budget",
    label: "Thinking budget",
    help: "Tokens; -1 unlimited, 0 none",
    kind: "number",
    placeholder: "-1",
    group: "Chat",
  },
  {
    key: "reasoningEffort",
    flag: "--reasoning-effort",
    label: "Reasoning effort",
    help: "Passed to the chat template",
    kind: "choice",
    choices: ["minimal", "low", "medium", "high", "xhigh", "max"],
    placeholder: "template's",
    group: "Chat",
  },
  {
    key: "templateKwargs",
    flag: "--chat-template-kwargs",
    label: "Template arguments",
    help: 'JSON, e.g. {"enable_thinking":false}',
    kind: "text",
    group: "Chat",
  },
  {
    key: "temp",
    flag: "--temp",
    label: "Temperature",
    help: "",
    kind: "number",
    placeholder: "0.8",
    group: "Sampling",
  },
  {
    key: "topP",
    flag: "--top-p",
    label: "Top-p",
    help: "",
    kind: "number",
    placeholder: "0.95",
    group: "Sampling",
  },
  {
    key: "topK",
    flag: "--top-k",
    label: "Top-k",
    help: "",
    kind: "number",
    placeholder: "40",
    group: "Sampling",
  },
  {
    key: "minP",
    flag: "--min-p",
    label: "Min-p",
    help: "",
    kind: "number",
    placeholder: "0.05",
    group: "Sampling",
  },
  {
    key: "repeatPenalty",
    flag: "--repeat-penalty",
    label: "Repeat penalty",
    help: "",
    kind: "number",
    placeholder: "1.0",
    group: "Sampling",
  },
];

const BY_KEY = new Map(OPTIONS.map((o) => [o.key, o]));

/** A run's name as a model id: what's typed, cleaned to what clients and URLs take. */
export function cleanName(name: string): string {
  return name
    .trim()
    .replace(/\s+/g, "-")
    .replace(/[^\w.:/-]/g, "")
    .slice(0, 120);
}

/** A name for a new run of `file`: its file name without .gguf and split suffix. */
export function nameFor(file: string, taken: Set<string>): string {
  const base = cleanName(
    file
      .split("/")
      .at(-1)!
      .replace(/-\d{5}-of-\d{5}\.gguf$/i, "")
      .replace(/\.gguf$/i, ""),
  );
  let name = base,
    n = 2;
  while (taken.has(name)) name = `${base}-${n++}`;
  return name;
}

/** Split a typed argument line the way a shell would (quotes, backslashes), without running one. */
export function splitArgs(line: string): string[] {
  const out: string[] = [];
  let cur = "",
    quote = "",
    any = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (quote) {
      if (c === quote) quote = "";
      else if (c === "\\" && quote === '"' && i + 1 < line.length) cur += line[++i];
      else cur += c;
    } else if (c === '"' || c === "'") {
      quote = c;
      any = true;
    } else if (c === "\\" && i + 1 < line.length) {
      cur += line[++i];
      any = true;
    } else if (/\s/.test(c)) {
      if (cur || any) out.push(cur);
      cur = "";
      any = false;
    } else cur += c;
  }
  if (quote) throw new Error(`Extra arguments: a ${quote} is not closed`);
  if (cur || any) out.push(cur);
  return out;
}

/** Quote an argument for showing a command (and pasting it in a shell). */
export function quote(arg: string): string {
  return /^[\w@%+=:,./-]+$/.test(arg) ? arg : `'${arg.replaceAll("'", `'\\''`)}'`;
}

/** What llamatop knows besides the run: the model has a layer to guess ahead with, and the build can use it; the
 * memory for saved conversations (--cache-ram, MiB) a run that sets none gets (cacheRamDefault); where they're kept on
 * disk, and the most they take there. */
export interface Can {
  mtp?: boolean;
  /** The draft's --spec-type (from its file's architecture, src/models.ts DRAFT_ARCHS): draft-dflash when unknown. */
  draft?: string;
  cacheRam?: number;
  disk?: { dir: string; mib: number };
}

/** The computer's memory left to everything but the run and its cache, in MiB: the desktop, a browser with a few tabs,
 * an editor, llamatop's window, pi or opencode, and the system's own. 5 GiB: on a 32 GB computer with Qwen4 holding
 * 23.4 GB of it (experts and n-gram table), opencode's session and a 2.2 GB cache left 4.4 GB available and 3.6 GB
 * in swap, and less than that is where the model's pages start going back to the disk (the stalls of 0.1.11). */
export const CACHE_RAM_HEADROOM = 5120;
/** llama-server's own default (MiB), and the most a run gets: a few long conversations of any model. */
export const CACHE_RAM_MAX = 8192;
/** The least a run gets when anything is left at all: a few of a hybrid model's saved states (Qwen4's: 68 MB each). */
export const CACHE_RAM_FLOOR = 512;

/**
 * The memory for saved conversations (llama-server's prompt cache, --cache-ram) for a run that sets none, in MiB:
 * what's left of the computer's `ramMiB` once the run's own part of it (`runMiB`: experts, token tables, buffers kept
 * there) and the headroom are taken, at most llama.cpp's 8192. Little left: the floor; nothing: 0, which turns the
 * cache off. llama.cpp's fixed 8192 is fine for a model on the card, but one that spills into the computer's memory
 * loses its pages to the cache as it grows, and every word then waits on the disk.
 */
export function cacheRamDefault(ramMiB: number, runMiB: number): number {
  const left = Math.floor(ramMiB - runMiB - CACHE_RAM_HEADROOM);
  if (left <= 0) return 0;
  return Math.min(CACHE_RAM_MAX, Math.max(CACHE_RAM_FLOOR, left));
}

/** The run sets its own --cache-ram, in the form or typed in extra args: llamatop adds none. */
export function ownCacheRam(run: Run): boolean {
  if (run.options.cacheRam !== undefined && run.options.cacheRam !== "") return true;
  return splitArgs(run.extraArgs).some((a) => a === "--cache-ram" || a === "-cram");
}

/** These arguments name a folder for conversations on disk themselves. */
export const ownDiskCache = (args: string[]) => args.some((a) => a === "--cache-disk" || a === "-cdisk");

/** The run guesses with ngram-mod, the one kind the guess lengths are for: picked, or in a typed --spec-type (which wins). */
export function usesNgramMod(run: Pick<Run, "options" | "extraArgs">): boolean {
  const extra = splitArgs(run.extraArgs);
  const at = extra.lastIndexOf("--spec-type");
  return at < 0 ? run.options.ngram === "ngram-mod" : (extra[at + 1] ?? "").split(",").includes("ngram-mod");
}

/** The flags of a run, in the form's order, then the extra ones. */
export function runArgs(run: Run, can: Can = {}): string[] {
  const args = ["-m", run.model];
  if (run.mmproj) args.push("--mmproj", run.mmproj);
  if (run.draft) args.push("-md", run.draft);
  for (const l of run.loras) args.push("--lora", l);
  args.push("-a", run.name);
  const extra = splitArgs(run.extraArgs);
  const mod = usesNgramMod(run);
  for (const o of OPTIONS) {
    const v = run.options[o.key];
    if (v === undefined || v === "" || v === false) continue;
    if (!mod && (o.key === "ngramMin" || o.key === "ngramMax")) continue; // kept for when it's picked again
    if (o.kind === "switch") args.push(o.flag);
    else if (o.key === "jinja") args.push(v === "off" ? "--no-jinja" : "--jinja");
    else if (o.key === "mtp" || o.key === "ngram") continue; // below: one --spec-type for both
    else args.push(o.flag, String(v));
  }
  // the draft's context (a draft model's or MTP's), as precise as the model's (llama.cpp's own is f16 whatever the
  // model's)
  const mtp = String(run.options.mtp ?? "auto");
  const mtpOn = mtp === "on" || (mtp === "auto" && !!can.mtp && !run.draft);
  if (run.draft || mtpOn) {
    for (const [key, flag] of [
      ["cacheK", "-ctkd"],
      ["cacheV", "-ctvd"],
    ] as const)
      if (isSet(run.options[key]) && !extra.includes(flag)) args.push(flag, String(run.options[key]));
  }
  // guessing ahead: MTP (auto when the model has the layer and the build the option; not beside a draft model), the
  // draft model, and guesses from repeats, in one --spec-type; typed in extra args, theirs
  if (!extra.includes("--spec-type")) {
    const ngram = String(run.options.ngram ?? "");
    const types = [];
    if (mtpOn) types.push("draft-mtp");
    if (run.draft) types.push(can.draft ?? "draft-dflash");
    if (ngram) types.push(ngram);
    if (types.length) args.push("--spec-type", types.join(","));
    else if (mtp === "off" && can.mtp) args.push("--spec-type", "none");
  }
  // the memory for saved conversations: worked out for the run (cacheRamDefault) when it sets none of its own
  if (can.cacheRam !== undefined && !ownCacheRam(run)) args.push("--cache-ram", String(can.cacheRam));
  args.push(...extra);
  // conversations on disk (Settings), unless the run has its own folder; llama.cpp fills it from the memory for saved
  // conversations, so a run with none of that has none on disk either
  const ram = Math.max(args.lastIndexOf("--cache-ram"), args.lastIndexOf("-cram"));
  if (can.disk && !ownDiskCache(args) && !(ram >= 0 && args[ram + 1] === "0"))
    args.push("--cache-disk", can.disk.dir, "--cache-disk-max-size", String(can.disk.mib));
  return args;
}

/**
 * The run reads pictures off the model's cards: on the processor (-mmdev none, --no-mmproj-offload) or on a card its
 * -dev list leaves out. With no -dev list, llama.cpp may use every card: the vision model counts as the model's.
 */
export function picturesElsewhere(run: Run): boolean {
  const args = runArgs(run);
  if (args.includes("--no-mmproj-offload")) return true;
  const at = (flags: string[]) => {
    let v = "";
    for (let i = 0; i < args.length - 1; i++) if (flags.includes(args[i])) v = args[i + 1];
    return v;
  };
  const on = at(["-mmdev", "--mmproj-device"]);
  if (!on) return false;
  if (on === "none") return true;
  const cards = at(["-dev", "--device"])
    .split(",")
    .map((c) => c.trim())
    .filter(Boolean);
  return cards.length > 0 && !cards.includes(on);
}

/** The run's --load-mode (the form's, or typed in extra args, the last one said; --no-mmap is none): auto when none. */
export function loadMode(run: Run): string {
  const args = runArgs(run);
  let mode = "auto";
  for (let i = 0; i < args.length; i++) {
    if ((args[i] === "--load-mode" || args[i] === "-lm") && i + 1 < args.length) mode = args[i + 1];
    else if (args[i] === "--no-mmap") mode = "none";
    else if (args[i] === "--mmap") mode = "mmap";
  }
  return mode;
}

/** Whether the model file is mapped (llama.cpp's auto, mmap, mmap+mlock): the system may drop and re-read it. */
export function mapped(run: Run): boolean {
  return !["none", "mlock"].includes(loadMode(run));
}

/** The run's --lazy-mode (the form's, or typed in extra args, the last one said): auto when none. Off when the file
 * isn't mapped: llama.cpp reads a table from the disk only from a mapped file. */
export function lazyMode(run: Run): string {
  if (!mapped(run)) return "off";
  const args = runArgs(run);
  let mode = "auto";
  for (let i = 0; i < args.length - 1; i++)
    if (args[i] === "--lazy-mode" || args[i] === "-lzm") mode = args[i + 1];
  return mode;
}

/** Where the server listens and how it's reached: added by the process manager, never typed by the user. */
export function serverArgs(port: number, apiKey: string): string[] {
  return ["--host", "127.0.0.1", "--port", String(port), "--api-key", apiKey, "--no-webui", "--metrics"];
}

/** The command line as it is shown (and can be copied): environment, binary, flags. */
export function commandLine(run: Run, binary: string, can: Can = {}): string {
  const env = Object.entries(run.env).map(([k, v]) => `${k}=${quote(v)}`);
  return [...env, quote(binary), ...runArgs(run, can).map(quote)].join(" ");
}

const isSet = (v: unknown) => v !== undefined && v !== "" && v !== false;

/** A run's options as stored: only known keys, of the right type, empty ones dropped. */
export function cleanOptions(input: Record<string, unknown>): Run["options"] {
  const out: Run["options"] = {};
  for (const [k, v] of Object.entries(input)) {
    const o = BY_KEY.get(k);
    if (!o || v === undefined || v === null || v === "" || v === false) continue;
    if (o.kind === "switch") out[k] = true;
    else if (o.kind === "number") {
      const n = Number(v);
      if (!Number.isFinite(n)) throw new Error(`${o.label}: not a number`);
      out[k] = n;
    } else if (o.kind === "choice") {
      if (!o.choices!.includes(String(v))) throw new Error(`${o.label}: not one of ${o.choices!.join(", ")}`);
      out[k] = String(v);
    } else out[k] = String(v).trim();
  }
  return out;
}

/** Environment variable names a shell would take. */
export function cleanEnv(input: Record<string, unknown>): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(input)) {
    const key = k.trim();
    if (!key) continue;
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(key))
      throw new Error(`Environment: "${key}" is not a variable name`);
    out[key] = String(v ?? "");
  }
  return out;
}
