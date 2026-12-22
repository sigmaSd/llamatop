// Where a run would go in memory, as llama.cpp itself works it out: llama-fit-params (shipped beside
// llama-server in llama.cpp's builds) is given the run's model, flags and environment, and in about a second,
// without loading the model, prints what each graphics card would hold (the model's part, the context, the
// compute scratch), what stays in the computer's memory, and the options --fit would change to make it fit.
// As in Inktyset (hand2tex's src/engine-profile.ts), whose parser this is.
//
// Only the flags llama-fit-params knows are passed (from its --help): the server's own (--jinja, --alias,
// sampling…) don't change where anything goes, and an unknown one would make it refuse. The vision part
// (mmproj) isn't in its figures: it's added as its file's size.

import { execFile } from "node:child_process";
import { existsSync, realpathSync } from "node:fs";
import { stat } from "node:fs/promises";
import { dirname, join } from "node:path";
import { picturesElsewhere, type Run, runArgs } from "./runs.ts";

/** Where a run would go, in MiB (llama-fit-params's figures). */
export interface Fit {
  /** The graphics cards (none: the processor alone): their memory, and what would be on each. */
  devices: { name: string; total: number; free: number; model: number; context: number; compute: number }[];
  /** What would be in the computer's memory. */
  host: { model: number; context: number; compute: number };
  /** Layers on the cards, and how many of those keep their experts in the computer's memory; null: as asked.
   * `passes`: a looped model's count as llama.cpp gives it, each pass through the loop a layer (withBlocks). */
  layers: { total: number; partial: number; passes?: number } | null;
  /** The mmproj file's size: on the card besides the above; 0 when it reads pictures elsewhere (picturesElsewhere). */
  vision: number;
  /** The options llama.cpp would use (what it printed, e.g. "-c 262144 -ngl -1"). */
  fitted: string;
  /** The same in words (fittedInWords). */
  fittedWords: string;
  /** --fit had to change something to make it fit (the options above say what). */
  changed: boolean;
  /** What llama.cpp said went wrong ("": nothing). */
  problem: string;
  /** The card memory --fit keeps free (MiB, -fitt; 1024 by default), and how much it had to move to keep it
   * (0: nothing), when its log says. */
  margin: number;
  reduced: number;
  /** Each card as the run asked (the first table): what it would hold, and its free memory, in MiB. */
  asked: { self: number; free: number }[];
}

/** What an option takes after it: nothing, a value, or a value it may go without ("[on|off|auto]"). */
type Arity = "none" | "value" | "optional";

/**
 * The options in a llama.cpp program's --help: each line that starts with them, as
 * "-ub,   --ubatch-size N      physical maximum batch size", the value's name one space after the last.
 */
export function parseHelp(help: string): Map<string, Arity> {
  const flags = new Map<string, Arity>();
  for (const line of help.split("\n")) {
    if (!line.startsWith("-")) continue;
    const names: string[] = [];
    let rest = line;
    for (;;) {
      const m = /^(-{1,2}[A-Za-z0-9][\w.-]*)(,\s*)?/.exec(rest);
      if (!m) break;
      names.push(m[1]);
      rest = rest.slice(m[0].length);
      if (!m[2]) break;
    }
    const value = /^ (\S+)/.exec(rest)?.[1];
    const arity: Arity = !value ? "none" : value.startsWith("[") ? "optional" : "value";
    for (const n of names) flags.set(n, arity);
  }
  return flags;
}

/** `args` with only the options `flags` knows (and their values); the vision part is counted apart. */
export function knownArgs(args: string[], flags: Map<string, Arity>): string[] {
  const out: string[] = [];
  // a value, not the next option: "-ngl -1" and "--reasoning-budget -1" take negative numbers
  const isValue = (s: string | undefined) => s !== undefined && (!s.startsWith("-") || /^-\d/.test(s));
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    const arity = a === "--mmproj" ? undefined : flags.get(a);
    if (arity === "value") out.push(a, args[++i]);
    else if (arity === "optional") out.push(a, ...(isValue(args[i + 1]) ? [args[++i]] : []));
    else if (arity === "none") out.push(a);
    // unknown here: left out with what looks like its value (a value alone would be taken for the model)
    else if (isValue(args[i + 1])) i++;
  }
  return out;
}

const MEMORY_TABLE = "memory breakdown [MiB]";
const DEVICE_ROW = /\|\s+- (.+?)\s*\|\s*(\d+) = (\d+) \+ \(\s*(\d+) =\s*(\d+) \+\s*(\d+) \+\s*(\d+)\s*\)/;
// the computer's memory: "Host", and extra CPU buffer types (CPU_REPACK: weights re-laid out for the processor)
const HOST_ROW = /\|\s+- (?:Host|CPU\S*)\s*\|\s*(\d+) =\s*(\d+) \+\s*(\d+) \+\s*(\d+)/;
const LAYERS_ROW = /common_params_fit_impl:\s+- .+?: +(\d+) layers(?: \((\d+) overflowing\))?, +\d+ MiB used/;

/**
 * llama-fit-params's answer, read: its log (-lv 4) and the options it printed. Its last memory table is the layout
 * it chose (or, when nothing had to move, the one asked for).
 */
export function parseFit(log: string, printed: string): Omit<Fit, "vision"> {
  let devices: Fit["devices"] = [];
  let host: Fit["host"] = { model: 0, context: 0, compute: 0 };
  let layers: Fit["layers"] = null;
  let asked: Fit["asked"] | null = null;
  let margin = 0,
    reduced = 0;
  const problems: string[] = [];
  for (const line of log.split("\n")) {
    // "cannot meet free memory target of 1024 MiB, need to reduce device memory by 3108 MiB"
    const t = /free memory target of (\d+) MiB, need to reduce device memory by (\d+) MiB/.exec(line);
    if (t) {
      margin = +t[1];
      reduced = +t[2];
    }
    const kept = /will leave (-?\d+) >= (\d+) MiB of free device memory/.exec(line);
    if (kept) margin = +kept[2];
    // each layout it tries has its table, and its summary after it: the last one's are the choice
    if (line.includes(MEMORY_TABLE)) {
      // the table before it: the run as asked, kept
      if (devices.length && !asked)
        asked = devices.map((d) => ({ self: d.model + d.context + d.compute, free: d.free }));
      devices = [];
      host = { model: 0, context: 0, compute: 0 };
      layers = null;
      continue;
    }
    const d = DEVICE_ROW.exec(line);
    if (d) {
      const [, name, total, free, , model, context, compute] = d;
      devices.push({ name, total: +total, free: +free, model: +model, context: +context, compute: +compute });
      continue;
    }
    const h = HOST_ROW.exec(line);
    if (h) {
      // several rows (Host, CPU_REPACK…) add up
      host = { model: host.model + +h[2], context: host.context + +h[3], compute: host.compute + +h[4] };
      continue;
    }
    const l = LAYERS_ROW.exec(line);
    if (l) {
      layers ??= { total: 0, partial: 0 };
      layers.total += +l[1];
      layers.partial += +(l[2] ?? 0);
      continue;
    }
    // "0.00.382.131 W common_fit_params: failed to fit params…", or an error
    const said = /^\S+ ([EW]) (.*)$/.exec(line);
    if (said && (said[1] === "E" || /fail|abort/i.test(said[2]))) problems.push(said[2].trim());
  }
  const changed = !/no changes needed/.test(log) && /successfully fit params/.test(log);
  asked ??= devices.map((d) => ({ self: d.model + d.context + d.compute, free: d.free }));
  return {
    devices,
    host,
    layers,
    fitted: printed.trim(),
    fittedWords: fittedInWords(printed.trim(), Infinity, layers?.total),
    changed,
    problem: problems.join("\n"),
    margin,
    reduced,
    asked,
  };
}

/** Layer numbers as ranges: "layer 22", "layers 23–48", "layers 3, 5 and 23–48". */
function layerList(ns: number[]): string {
  const sorted = [...new Set(ns)].sort((a, b) => a - b);
  const ranges: string[] = [];
  for (let i = 0; i < sorted.length;) {
    let j = i;
    while (j + 1 < sorted.length && sorted[j + 1] === sorted[j] + 1) j++;
    ranges.push(j > i ? `${sorted[i]}–${sorted[j]}` : `${sorted[i]}`);
    i = j + 1;
  }
  const list = ranges.length > 1 ? `${ranges.slice(0, -1).join(", ")} and ${ranges.at(-1)}` : ranges[0];
  return `${sorted.length > 1 ? "layers" : "layer"} ${list}`;
}

/** An -ot list (llama.cpp's "pattern=buffer,…", one entry per layer) in words, by where it puts them. */
function overridesInWords(list: string, blocks = Infinity): string[] {
  const where = new Map<string, { whole: number[]; part: number[] }>();
  const other: string[] = [];
  for (const entry of list.split(",")) {
    const eq = entry.lastIndexOf("=");
    const pattern = entry.slice(0, eq),
      buffer = entry.slice(eq + 1);
    const layer = /blk\\?\.(\d+)/.exec(pattern);
    if (eq < 0 || !layer) {
      other.push(entry);
      continue;
    }
    // a looped model's passes past its last layer: llama.cpp names them, no tensor has that name
    if (+layer[1] >= blocks) continue;
    const at = where.get(buffer) ?? { whole: [], part: [] };
    where.set(buffer, at);
    // all of a layer's experts name up and down together; one alone ("ffn_down.*") is part of them
    (/up/.test(pattern) && /down/.test(pattern) ? at.whole : at.part).push(+layer[1]);
  }
  const out = [...where].map(([buffer, { whole, part }]) => {
    const what = [
      whole.length ? `the experts of ${layerList(whole)}` : "",
      part.length ? `part of ${layerList(part)}'s` : "",
    ].filter(Boolean);
    return `${what.join(" and ")} ${/^CPU/i.test(buffer) ? "in the computer's memory" : `on ${buffer}`}`;
  });
  if (other.length) out.push(`-ot ${other.join(",")}`);
  return out;
}

/**
 * --fit's options in words: "32,768 tokens of context, 49 layers on the card, the experts of layers 23–48 and
 * part of layer 22's in the computer's memory" instead of one -ot pattern per layer. What it doesn't know stays as
 * printed. `onCards`: the layers its last table put on the cards, said instead of -ngl's number: -ngl also counts a
 * model's NextN (MTP) layers, which the loader counts but which hold nothing in the fit (common/fit.cpp hp_nsk), so
 * Qwen4's 41 layers on the card are printed as -ngl 42.
 */
export function fittedInWords(fitted: string, blocks = Infinity, onCards?: number): string {
  const words = (fitted.match(/"[^"]*"|\S+/g) ?? []).map((w) => w.replace(/^"(.*)"$/, "$1"));
  const out: string[] = [],
    rest: string[] = [];
  for (let i = 0; i < words.length; i++) {
    const flag = words[i],
      value = words[i + 1];
    if ((flag === "-c" || flag === "--ctx-size") && /^\d+$/.test(value ?? "")) {
      out.push(`${Number(value).toLocaleString("en-US")} tokens of context`);
      i++;
    } else if (["-ngl", "--gpu-layers", "--n-gpu-layers"].includes(flag) && /^-?\d+$/.test(value ?? "")) {
      out.push(
        Number(value) < 0 || Number(value) > blocks
          ? "every layer on the card"
          : `${onCards ?? value} layers on the card`,
      );
      i++;
    } else if ((flag === "-ot" || flag === "--override-tensor") && value !== undefined) {
      out.push(...overridesInWords(value, blocks));
      i++;
    } else rest.push(flag);
  }
  if (rest.length) out.push(rest.join(" "));
  return out.join(", ");
}

/**
 * A fit for a looped model whose file has `blocks` layers (0: not looped). A looped model (Inkling) runs some of
 * them more than once,
 * and llama.cpp counts each pass as a layer: Inkling 2 Mini's 24 make 49 with the output one, and --fit's -ot
 * patterns for layers 24 to 48 match no tensor. Its words and layer counts are then the file's real layers.
 */
export function withBlocks<F extends Omit<Fit, "vision">>(fit: F, blocks: number): F {
  if (!blocks) return fit;
  const words = fittedInWords(fit.fitted, blocks);
  if (!fit.layers || fit.layers.total <= blocks + 1) return { ...fit, fittedWords: words };
  const ot = /(?:^|\s)(?:-ot|--override-tensor)\s+"?([^"\s]+)/.exec(fit.fitted)?.[1] ?? "";
  const moved = new Set(
    ot
      .split(",")
      .filter((e) => /=CPU/i.test(e))
      .map((e) => Number(/blk\\?\.(\d+)/.exec(e)?.[1] ?? NaN))
      .filter((n) => n < blocks),
  );
  return {
    ...fit,
    fittedWords: words,
    layers: { total: Math.min(blocks, fit.layers.total), partial: moved.size, passes: fit.layers.total },
  };
}

/** llama-fit-params beside a llama-server (followed through symlinks: chef's exports are links); null: none. */
export function fitTool(server: string): string | null {
  let real = server;
  try {
    real = realpathSync(server);
  } catch {
    return null;
  }
  const f = join(dirname(real), process.platform === "win32" ? "llama-fit-params.exe" : "llama-fit-params");
  return existsSync(f) ? f : null;
}

function run(bin: string, args: string[], env: NodeJS.ProcessEnv, timeout: number) {
  return new Promise<{ out: string; err: string; failed: string }>((resolve) =>
    execFile(bin, args, { env, timeout, maxBuffer: 32 << 20 }, (e, out, err) =>
      resolve({ out, err, failed: e ? e.message : "" }),
    ),
  );
}

/** Asks llama-fit-params, remembering answers (same build, flags and environment: same answer). */
export class Fitter {
  #helps = new Map<string, Promise<Map<string, Arity>>>();
  #answers = new Map<string, Promise<Fit>>();

  #flags(tool: string) {
    let f = this.#helps.get(tool);
    if (!f) {
      f = run(tool, ["--help"], process.env, 15_000).then(({ out, err }) => parseHelp(out + err));
      this.#helps.set(tool, f);
    }
    return f;
  }

  /** Where `run` would go with `server`; throws when there's no llama-fit-params beside it. */
  async fit(r: Run, server: string): Promise<Fit> {
    const tool = fitTool(server);
    if (!tool) throw new Error(`no llama-fit-params beside ${server}`);
    const args = knownArgs(runArgs(r), await this.#flags(tool));
    const key = JSON.stringify([tool, (await stat(tool)).mtimeMs, args, r.env, r.mmproj]);
    let answer = this.#answers.get(key);
    if (!answer) {
      answer = (async () => {
        const { out, err, failed } = await run(
          tool,
          [...args, "-lv", "4"],
          { ...process.env, ...r.env },
          120_000,
        );
        const fit = parseFit(err, out);
        // the vision model on the processor or another card: none of it on the model's
        const vision =
          r.mmproj && !picturesElsewhere(r)
            ? ((await stat(r.mmproj).catch(() => ({ size: 0 }))).size / 2 ** 20) | 0
            : 0;
        // a failure it didn't explain in its log: the program's own (a refused option, a model it can't read)
        const problem = fit.problem || (failed ? err.trim().split("\n").at(-1) || failed : "");
        return { ...fit, vision, problem };
      })();
      answer.catch(() => this.#answers.delete(key));
      if (this.#answers.size > 200) this.#answers.clear();
      this.#answers.set(key, answer);
    }
    return answer;
  }

  /** Free memory changed (a run started or stopped): the cards' figures are asked again. */
  forget() {
    this.#answers.clear();
  }
}
