// Sharing a measured run, and using someone's. What may be in a shared run is src/record.ts's to say; this file
// makes one from a run (its command's flags sorted into shared, files, and left out), builds the GitHub address that
// sends it, reads one back from the site, and turns its flags into a run's options.

import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { open, readFile, realpath, stat } from "node:fs/promises";
import { basename, dirname, join } from "node:path";
import type { Card } from "./binaries.ts";
import { checkRecord, ENV, FLAGS, isRepo, REPO, type SharedFile, type SharedRun, SITE } from "./record.ts";
import { cleanOptions, OPTIONS, quote, type Run } from "./runs.ts";

const NAMES = new Map(
  Object.entries(FLAGS).flatMap(([name, f]) => [name, ...(f.also ?? [])].map((n) => [n, name] as const)),
);
/**
 * Flags left out without a word: they don't change what the test measures (names, sampling, thinking, the memory for
 * saved conversations), or name the cards the model is on, which the record says in its own way. A card of its own for
 * the drafter is named: without it, it takes the model's.
 */
const QUIET = new Set(
  (
    "-a --alias -dev --device -mg --main-gpu " +
    "--cache-ram -cram --cache-reuse --jinja --no-jinja -rea --reasoning --reasoning-budget --reasoning-effort " +
    "--chat-template-kwargs --temp --top-p --top-k --min-p --repeat-penalty --mmproj -mm -s --seed -lv --verbosity " +
    "--log-verbosity -v --verbose --metrics --no-webui --host --port --api-key --slots --no-slots"
  ).split(" "),
);
/** Variables that only say which card to use, as -dev does. */
const WHICH_CARD = /^(GGML_VK|CUDA|HIP|ROCR)_VISIBLE_DEVICES$/;
const DRAFT = new Set(["-md", "--model-draft", "--spec-draft-model"]);

export interface Sorted {
  flags: Record<string, string>;
  env: Record<string, string>;
  leftOut: string[];
  /** The files the command names, by path. */
  draft: string;
  loras: string[];
  /** The card asked for the vision model (-mmdev), by its name here; "" for the model's. */
  visionOn: string;
}

/** What of a run's command (src/runs.ts runArgs) and environment is shared: the last one said counts, as in llama.cpp. */
export function sortArgs(args: string[], env: Record<string, string> = {}): Sorted {
  const out: Sorted = { flags: {}, env: {}, leftOut: [], draft: "", loras: [], visionOn: "" };
  const left = new Set<string>();
  for (let i = 0; i < args.length; i++) {
    if (!isFlag(args[i])) continue;
    let [flag, value] = [args[i], ""];
    if (i + 1 < args.length && !isFlag(args[i + 1])) value = args[++i];
    if (flag === "-m" || flag === "--model" || QUIET.has(flag)) continue;
    if (flag === "--lora") out.loras.push(value);
    else if (DRAFT.has(flag)) out.draft = value;
    else if (flag === "-mmdev" || flag === "--mmproj-device") out.visionOn = value;
    else {
      const name = NAMES.get(flag);
      if (name && FLAGS[name].value.test(value)) out.flags[name] = value;
      else if (/^[\w-]{1,60}$/.test(flag)) left.add(name ?? flag);
    }
  }
  for (const [k, v] of Object.entries(env)) {
    if (WHICH_CARD.test(k)) continue;
    if (ENV.name.test(k) && ENV.value.test(v)) out.env[k] = v;
    else if (/^\w{1,60}$/.test(k)) left.add(k);
  }
  out.leftOut = [...left].slice(0, 40);
  return out;
}
/** "-c", "--fit", not "-1". */
const isFlag = (a: string) => /^--?[A-Za-z]/.test(a);

const PIECE = 1 << 20;
/** A file's fingerprint: its size, and 1 MiB from its start, middle and end. The same file gives the same one on every
 * computer, in an instant (a whole model takes most of a minute to read). A split model's first part stands for it. */
export async function fingerprint(path: string): Promise<string> {
  const { size } = await stat(path);
  const hash = createHash("sha256").update(`${size}\n`);
  const fh = await open(path);
  try {
    for (const at of [0, Math.floor(size / 2), Math.max(0, size - PIECE)]) {
      const { buffer, bytesRead } = await fh.read(Buffer.alloc(PIECE), 0, PIECE, at);
      hash.update(buffer.subarray(0, bytesRead));
    }
  } finally {
    await fh.close();
  }
  return hash.digest("hex").slice(0, 16);
}

/** The Hugging Face repository a file in its download cache is from (hub/models--owner--name/snapshots/…). */
export function hubRepo(path: string): string | undefined {
  const m = /[/\\]models--([^/\\]+?)--([^/\\]+)[/\\]snapshots[/\\]/.exec(path);
  const repo = m ? `${m[1]}/${m[2]}` : "";
  return isRepo(repo) ? repo : undefined;
}

/** A file as it's shared. `size`: all its parts together, when it's split. */
export async function sharedFile(path: string, size?: number): Promise<SharedFile> {
  const repo = hubRepo(path);
  return {
    file: basename(path),
    size: size ?? (await stat(path)).size,
    hash: await fingerprint(path),
    ...(repo ? { repo } : {}),
  };
}

export const LLAMA_CPP = "ggml-org/llama.cpp";

/**
 * The GitHub repository a build is from, when it's in a checkout that knows its commit: a fork's flags and speed are its
 * own. llama.cpp's own repository when it has that commit too; none for a commit that's on no remote. A checkout of one
 * tag (git clone --branch v1) has no branch that says so: the repository's tags do (`list`, as for buildTag).
 */
export async function buildRepo(
  binary: string,
  commit: string,
  list: (repo: string) => Promise<string> = remoteTags,
): Promise<string | undefined> {
  if (!commit) return undefined;
  const dir = dirname(await realpath(binary).catch(() => binary));
  const git = (...args: string[]) =>
    new Promise<string>((resolve) => {
      execFile("git", ["-C", dir, ...args], { timeout: 5000 }, (err, out) => resolve(err ? "" : out));
    });
  const lines = async (...args: string[]) => (await git(...args)).split("\n").map((l) => l.trim());
  // a build kept in another project's checkout says nothing of itself; a fork may have a name of its own
  const ours = !!(await git("ls-tree", "--full-tree", "--name-only", commit, "include/llama.h")).trim();
  const repoOf = async (remote: string) => {
    const m = /github\.com[:/]([^/]+)\/(.+?)(?:\.git)?\/?$/.exec(
      (await git("remote", "get-url", remote)).trim(),
    );
    const repo = m && (ours || /llama/i.test(m[2])) ? `${m[1]}/${m[2]}` : "";
    return isRepo(repo) ? repo : "";
  };
  const has = await lines("branch", "-r", "--contains", commit, "--format=%(refname:lstrip=2)");
  const remotes = [...new Set(has.map((b) => b.split("/")[0]))].filter(Boolean);
  const repos = (await Promise.all(remotes.map(repoOf))).filter(Boolean);
  if (!repos.length && (await git("tag", "--points-at", commit)).trim()) {
    const others = (await lines("remote")).filter((r) => r && !remotes.includes(r));
    for (const repo of (await Promise.all(others.map(repoOf))).filter(Boolean))
      if (await buildTag(repo, commit, list)) repos.push(repo);
  }
  return repos.find((r) => r === LLAMA_CPP) ?? repos[0];
}

/** Whether a commit is in llama.cpp's own master, asked of GitHub: for a build that's in no checkout (a distribution's
 * package, a download). It's compared, not only looked up: GitHub finds a fork's commits from the repository forked too. */
export async function inLlamaCpp(commit: string, ask: typeof fetch = fetch): Promise<boolean> {
  if (!/^[0-9a-f]{7,40}$/.test(commit)) return false;
  try {
    const r = await ask(`https://api.github.com/repos/${LLAMA_CPP}/compare/master...${commit}?per_page=1`, {
      signal: AbortSignal.timeout(10_000),
    });
    if (!r.ok) return false;
    const { status } = (await r.json()) as { status?: string };
    return status === "behind" || status === "identical";
  } catch {
    return false;
  }
}

/** The tag a commit has in its GitHub repository, asked there: one that's only in the checkout helps nobody. A version's
 * ("v1.2") before another. `list`: what `git ls-remote --tags` answers; a test gives its own. */
export async function buildTag(
  repo: string,
  commit: string,
  list: (repo: string) => Promise<string> = remoteTags,
): Promise<string | undefined> {
  if (!commit) return undefined;
  const tags = (await list(repo))
    .split("\n")
    .map((l) => /^([0-9a-f]{40})\s+refs\/tags\/(.+?)(?:\^\{\})?$/.exec(l.trim()))
    .filter((m) => m?.[1].startsWith(commit))
    .map((m) => m![2])
    .filter((t) => /^[\w][\w.+-]{0,59}$/.test(t));
  return tags.find((t) => /^v?\d/.test(t)) ?? tags[0];
}
/** Over https and without the user's git logins: a public repository needs none. */
const remoteTags = (repo: string) =>
  new Promise<string>((resolve) => {
    execFile(
      "git",
      ["-c", "credential.helper=", "ls-remote", "--tags", `https://github.com/${repo}`],
      { timeout: 10_000, maxBuffer: 16 << 20, env: { ...process.env, GIT_TERMINAL_PROMPT: "0" } },
      (err, out) => resolve(err ? "" : out),
    );
  });

/** The ROCm a running server uses, "ROCm 10.2.0": the same build is several times slower with an old one. From the library
 * it loaded (`maps`: Linux's list of a process's files); undefined when it uses none, or can't be told. */
export async function runtimeOf(pid: number, maps = `/proc/${pid}/maps`): Promise<string | undefined> {
  const lib = /(\/\S*\/libamdhip64\.so[.\d]*)\S*/.exec(await readFile(maps, "utf8").catch(() => ""));
  if (!lib) return undefined;
  const says = await readFile(join(dirname(lib[1]), "..", ".info", "version"), "utf8").catch(() => "");
  const rocm = /^\d+(\.\d+){1,2}/.exec(says.trim())?.[0];
  if (rocm) return `ROCm ${rocm}`;
  // a distribution's package has no such file: its HIP library's own version
  const hip = /\.so\.(\d+\.\d+)/.exec(lib[1])?.[1];
  return hip && `HIP ${hip}`;
}

/** "build 12823 (3ab385146)" (src/binaries.ts parseVersion). */
export function buildOf(version: string): { number: number; commit: string } {
  const m = /^build (\d+) \(([0-9a-f]+)\)$/.exec(version);
  return m ? { number: Number(m[1]), commit: m[2] } : { number: 0, commit: "" };
}

/** What a device's name says of the backend: "Vulkan1" → Vulkan. */
export const backendOf = (device: string) => device.replace(/[\d:]+$/, "") || "CPU";

// ------------------------------------------------------------------ sending one

/** The longest address the system opens: Windows cuts at 2 081 characters, GitHub refuses around 8 000. */
export const longestUrl = (platform = process.platform) => (platform === "win32" ? 2000 : 7500);

/** One line that says which run it is. */
export function titleOf(r: SharedRun): string {
  const cards = r.computer.cards.map((c) => c.name.replace(/\s*\(.*$/, "")).join(" + ");
  return `Run: ${r.model.file.replace(/(-\d{5}-of-\d{5})?\.gguf$/i, "")} on ${cards || r.computer.cpu}`;
}

/** The GitHub form that sends the run, filled in; `full` false: the record didn't fit, it's to be pasted. */
export function sendUrl(r: SharedRun, longest = longestUrl()): { url: string; full: boolean } {
  const form = (record?: string) =>
    `https://github.com/${REPO}/issues/new?${new URLSearchParams({
      template: "run.yml",
      title: titleOf(r),
      ...(record ? { record } : {}),
    }).toString()}`;
  const url = form(JSON.stringify(r));
  return url.length <= longest ? { url, full: true } : { url: form(), full: false };
}

// ------------------------------------------------------------------ using someone's

/** The id in what was pasted: a run's page on the site, its file, or the id alone. */
export function sharedId(text: string): string | null {
  const t = text.trim();
  if (/^[0-9a-f]{12}$/.test(t)) return t;
  if (!t.toLowerCase().startsWith(SITE.toLowerCase())) return null;
  return /(?:#run=|\/runs\/)([0-9a-f]{12})(?:\.json)?$/.exec(t)?.[1] ?? null;
}

/** Read a shared run from the site, and check it as strictly as one being sent. */
export async function fetchShared(id: string, site = SITE): Promise<SharedRun> {
  const r = await fetch(`${site}runs/${id}.json`, { signal: AbortSignal.timeout(15_000) });
  if (r.status === 404) throw new Error("There's no shared run there (it may have been taken down)");
  if (!r.ok) throw new Error(`The site answered ${r.status}`);
  const text = await r.text();
  if (text.length > 50_000) throw new Error("That's not a shared run");
  // what the bot adds when it takes one in: who sent it, and where
  const { by: _by, issue: _issue, id: _id, ...record } = JSON.parse(text) as Record<string, unknown>;
  return checkRecord(record);
}

/** An integrated card, by its label: its memory is the computer's, and llama.cpp uses it last. */
const isIntegrated = (label: string) =>
  /\b\d{3}M\b|\b(UHD|Iris|Vega)\b|Radeon(\(TM\))? Graphics|Arc(\(TM\))? Graphics/i.test(label);

/** This computer's cards, the one llama.cpp puts a model on first. */
export const byUse = (cards: Card[]) =>
  [...cards].sort((a, b) => Number(isIntegrated(a.label)) - Number(isIntegrated(b.label)) || b.mib - a.mib);

/** Where the vision model goes when a shared run had it on another card than the model's (the option mmprojDevice):
 * the last of this computer's cards, or the processor ("none") when there's only one. */
export function visionApart(cards: Card[]): string {
  return cards.length > 1 ? byUse(cards).at(-1)!.name : "none";
}

/**
 * A shared run's flags as a run's options, and the rest as extra arguments. `smaller`: this computer's card is
 * smaller than the one it ran on, so what puts the model on the card come what may (-ngl, --fit off) is left to
 * llama.cpp instead.
 */
export function toRun(
  r: SharedRun,
  files: { draft?: string; loras?: string[] } = {},
  smaller = false,
): Pick<Run, "options" | "extraArgs" | "env" | "loras" | "draft"> {
  const options: Record<string, unknown> = {};
  const extra: string[] = [];
  for (const [flag, value] of Object.entries(r.flags)) {
    if (smaller && (flag === "-ngl" || flag === "--fit" || flag === "-fitt")) continue;
    if (flag === "--spec-type") {
      // the draft's own type: the run's draft says it (src/runs.ts runArgs, from its file)
      const types = value
        .split(",")
        .filter((t) => !(files.draft && t.startsWith("draft-") && t !== "draft-mtp"));
      const ngram = types.filter((t) => t.startsWith("ngram-"));
      const fits =
        ngram.length < 2 &&
        types.every((t) => t === "draft-mtp" || t === "none" || ngram.includes(t)) &&
        (!ngram[0] || OPTIONS.find((o) => o.key === "ngram")!.choices!.includes(ngram[0]));
      if (fits) {
        options.mtp = types.includes("draft-mtp") ? "on" : "off";
        if (ngram[0]) options.ngram = ngram[0];
      } else extra.push(flag, value);
      continue;
    }
    // the draft's context as precise as the model's: llamatop gives it that (src/runs.ts runArgs)
    if ((flag === "-ctkd" && value === r.flags["-ctk"]) || (flag === "-ctvd" && value === r.flags["-ctv"]))
      continue;
    const o = OPTIONS.find((x) => x.flag === flag);
    if (!o || (o.choices && !o.choices.includes(value))) extra.push(flag, ...(value ? [value] : []));
    else options[o.key] = o.kind === "switch" ? true : value;
  }
  // it didn't guess ahead: nor does this one, though the model may have the layer for it (auto would use it)
  if (!("--spec-type" in r.flags)) options.mtp = "off";
  return {
    options: cleanOptions(options),
    extraArgs: extra.map(quote).join(" "),
    env: { ...r.env },
    loras: files.loras ?? [],
    draft: files.draft ?? "",
  };
}
