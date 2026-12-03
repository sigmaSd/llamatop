// Finding the models: the .gguf files in a short list of folders — the common places (llama.cpp's and Hugging
// Face's download caches, LM Studio's folder, ~/models) and the ones the user adds in Settings. Each folder is
// looked through a few levels deep, never the whole disk. A file's header (src/gguf.ts) says what it is: a
// model, a multimodal projector (mmproj), a LoRA adapter, or a vocabulary-only file (llama.cpp's test files),
// which is left out. A model split in parts (-00001-of-00003) is one model, named by its first part.
// Headers are kept by path, size and modification time: a second look reads only what changed.

import { readdir, realpath, stat } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, dirname, join } from "node:path";
import { type GgufValue, readGguf } from "./gguf.ts";

export type FileKind = "model" | "mmproj" | "adapter";

export interface ModelFile {
  path: string;
  file: string;
  dir: string;
  kind: FileKind;
  /** Bytes, all parts together. */
  size: number;
  parts: number;
  arch: string;
  title: string;
  quant: string;
  /** The context length it was trained for (0: not said). */
  contextLength: number;
  layers: number;
  /** A looped model (Inkling): some layers run loop.count times, and llama.cpp counts each pass as a layer. */
  looped?: boolean;
  /** KV cache size per token, in elements (K and V), over the layers that see the whole context… */
  kvFull: { k: number; v: number };
  /** …and over the sliding-window layers, which keep only `window` tokens. */
  kvSwa: { k: number; v: number };
  window: number;
  /** What its chat template suggests it does. */
  tools: boolean;
  reasoning: boolean;
  /** mmproj files next to it (a model's possible eyes). */
  mmproj: string[];
  /** Layers it has to guess the next words with (MTP, `<arch>.nextn_predict_layers`): with one, llama.cpp can
   * guess a few words ahead and check them at once, writing about twice as fast (src/runs.ts runArgs). */
  mtp: number;
  /** KV cache per token of one such layer, in elements (its own context, besides the model's). */
  mtpKv: { k: number; v: number };
  /** The token table's size in values (vocabulary × embedding width): llama.cpp keeps it in the computer's memory
   * however many layers are on the card, so that much there is normal (0: the header doesn't say). */
  tokenTable: number;
  /** The small Gemmas' (3n, 4 E2B/E4B) second one, in values (vocabulary × a few values for each layer,
   * per_layer_token_embd): kept there too, and as cheap, a row of it read per token. 2.2 GB of MedGemma 2 E4B's
   * 5.3, so without it its layers on the card looked half in the computer's memory (0: other models). */
  layerTable: number;
}

/** Where models usually are; the user's own folders are added to these. */
export function commonFolders(home = homedir()): string[] {
  return [
    join(home, ".cache", "llama.cpp"),
    join(home, ".cache", "huggingface", "hub"),
    join(home, ".lmstudio", "models"),
    join(home, "models"),
  ];
}

/** How deep to look under a folder: Hugging Face's cache is hub/models--a--b/snapshots/<hash>/x.gguf. */
const DEPTH = 4;
const SPLIT = /-(\d{5})-of-(\d{5})\.gguf$/i;

/** llama_ftype names (general.file_type), when the file name doesn't say. */
const FTYPE: Record<number, string> = {
  0: "F32",
  1: "F16",
  2: "Q4_0",
  3: "Q4_1",
  7: "Q8_0",
  8: "Q5_0",
  9: "Q5_1",
  10: "Q2_K",
  11: "Q3_K_S",
  12: "Q3_K_M",
  13: "Q3_K_L",
  14: "Q4_K_S",
  15: "Q4_K_M",
  16: "Q5_K_S",
  17: "Q5_K_M",
  18: "Q6_K",
  19: "IQ2_XXS",
  20: "IQ2_XS",
  21: "Q2_K_S",
  22: "IQ3_XS",
  23: "IQ3_XXS",
  24: "IQ1_S",
  25: "IQ4_NL",
  26: "IQ3_S",
  27: "IQ3_M",
  28: "IQ2_S",
  29: "IQ2_M",
  30: "IQ4_XS",
  31: "IQ1_M",
  32: "BF16",
  36: "TQ1_0",
  37: "TQ2_0",
  38: "MXFP4",
};

const QUANT_IN_NAME =
  /(?:^|[-_.])((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|F16|F32|BF16|MXFP4(?:_MOE)?|TQ\d_\d))(?=[-_.]|$)/i;

/** The quantization, from the file name (it says "UD-Q4_K_XL", which the header can't) or the header. */
export function quantOf(file: string, fileType: GgufValue | undefined): string {
  const m = basename(file)
    .replace(SPLIT, ".gguf")
    .replace(/\.gguf$/i, "")
    .match(QUANT_IN_NAME);
  if (m) return m[1].toUpperCase();
  return typeof fileType === "number" ? (FTYPE[fileType] ?? `type ${fileType}`) : "";
}

const num = (v: GgufValue | undefined) => (typeof v === "number" ? v : 0);
const text = (v: GgufValue | undefined) => (typeof v === "string" ? v : "");

/** What a header says about its file; null for a file that isn't worth showing (vocabulary only). */
/** How many tokens the vocabulary has: the token list's length (read as a count when it's long). */
function vocabSize(tokens: GgufValue | undefined): number {
  if (Array.isArray(tokens)) return tokens.length;
  if (tokens && typeof tokens === "object" && "arrayLength" in tokens) return tokens.arrayLength;
  return 0;
}

export function describe(path: string, header: Awaited<ReturnType<typeof readGguf>>, size: number) {
  const m = header.meta;
  const arch = text(m["general.architecture"]);
  const type = text(m["general.type"]);
  const lower = basename(path).toLowerCase();
  let kind: FileKind;
  if (type === "mmproj" || arch === "clip" || lower.includes("mmproj")) kind = "mmproj";
  else if (type === "adapter") kind = "adapter";
  else if (type === "vocab" || header.tensorCount === 0) return null;
  else kind = "model";
  const a = (k: string) => m[`${arch}.${k}`];
  const layers = num(a("block_count"));
  const perLayer = (v: GgufValue | undefined, i: number) => (Array.isArray(v) ? num(v[i]) : num(v));
  const embedding = num(a("embedding_length"));
  // the KV cache, layer by layer: head counts may be per-layer arrays; a hybrid model (Qwen 3.5) keeps one only
  // every full_attention_interval layers; a sliding-window layer (Gemma) keeps only the window's tokens
  const interval = num(a("full_attention_interval"));
  const pattern = a("attention.sliding_window_pattern");
  // a looped model (Inkling) runs layers loop.start to loop.end (not included) loop.count times, each pass with a
  // KV cache of its own: Inkling 2 Mini's 24 layers make 48 passes (llama.cpp: 49 layers, the output one included)
  const loop = { start: num(a("loop.start")), end: num(a("loop.end")), count: num(a("loop.count")) };
  const passes = (i: number) => (loop.count > 1 && i >= loop.start && i < loop.end ? loop.count : 1);
  const kvFull = { k: 0, v: 0 },
    kvSwa = { k: 0, v: 0 };
  for (let i = 0; i < layers; i++) {
    if (interval > 1 && (i + 1) % interval !== 0) continue; // a recurrent layer: no KV cache
    const heads = perLayer(a("attention.head_count"), i);
    const kvHeads = perLayer(a("attention.head_count_kv"), i) || heads;
    const swa = Array.isArray(pattern) && pattern[i] === true;
    const k =
      num(a(swa ? "attention.key_length_swa" : "attention.key_length")) || (heads ? embedding / heads : 0);
    const v = num(a(swa ? "attention.value_length_swa" : "attention.value_length")) || k;
    const into = swa ? kvSwa : kvFull;
    into.k += kvHeads * k * passes(i);
    into.v += kvHeads * v * passes(i);
  }
  // the layer that guesses ahead is a full attention layer of its own, the last one in the file
  const last = Math.max(0, layers - 1);
  const lastHeads = perLayer(a("attention.head_count"), last);
  const lastKvHeads = perLayer(a("attention.head_count_kv"), last) || lastHeads;
  const lastK = num(a("attention.key_length")) || (lastHeads ? embedding / lastHeads : 0);
  const mtpKv = { k: lastKvHeads * lastK, v: lastKvHeads * (num(a("attention.value_length")) || lastK) };
  const template = text(m["tokenizer.chat_template"]);
  const parts = Number(basename(path).match(SPLIT)?.[2] ?? 1);
  return {
    path,
    file: basename(path),
    dir: dirname(path),
    kind,
    size,
    parts,
    arch,
    title: text(m["general.name"]) || basename(path).replace(/\.gguf$/i, ""),
    quant: quantOf(path, m["general.file_type"]),
    contextLength: num(a("context_length")),
    layers,
    looped: loop.count > 1,
    kvFull,
    kvSwa,
    window: num(a("attention.sliding_window")),
    // Granite Switch puts a router there, not a layer that guesses: llama.cpp refuses it MTP (as in Inktyset)
    mtp: arch === "granite-switch" ? 0 : num(a("nextn_predict_layers")),
    mtpKv,
    tokenTable: vocabSize(m["tokenizer.ggml.tokens"]) * embedding,
    layerTable: vocabSize(m["tokenizer.ggml.tokens"]) * num(a("embedding_length_per_layer_input")) * layers,
    tools: /\btools?\b/.test(template),
    reasoning: /<think>|reasoning|enable_thinking|thinking/i.test(template),
    mmproj: [],
  } satisfies ModelFile;
}

interface Seen {
  size: number;
  mtime: number;
  model: ModelFile | null;
}

/** The .gguf files under `root`, `depth` levels down (hidden folders and node_modules skipped). */
async function ggufsUnder(root: string, depth: number, out: string[]) {
  let entries;
  try {
    entries = await readdir(root, { withFileTypes: true });
  } catch {
    return; // not there (a common folder this machine doesn't have), or not readable
  }
  for (const e of entries) {
    const path = join(root, e.name);
    // Hugging Face's snapshots are symlinks into its blobs folder: followed for files, never for folders
    if (e.isFile() || (e.isSymbolicLink() && /\.gguf$/i.test(e.name))) {
      if (/\.gguf$/i.test(e.name)) out.push(path);
    } else if (e.isDirectory() && depth > 0 && !e.name.startsWith(".") && e.name !== "node_modules") {
      await ggufsUnder(path, depth - 1, out);
    }
  }
}

/** Finds the models; keeps what it read, so looking again is quick. */
export class ModelFinder {
  #seen = new Map<string, Seen>();

  /** What was read before (from the cache file), so a launch doesn't read every header again. */
  load(entries: [string, Seen][]) {
    this.#seen = new Map(entries);
  }
  dump(): [string, Seen][] {
    return [...this.#seen];
  }

  async find(folders: string[]): Promise<ModelFile[]> {
    const paths: string[] = [];
    for (const f of new Set(folders)) await ggufsUnder(f, DEPTH, paths);

    const byReal = new Map<string, ModelFile>();
    const splitSizes = new Map<string, number>(); // first part's path → all parts' size
    const keep = new Set<string>();
    for (const path of paths) {
      const split = basename(path).match(SPLIT);
      let info;
      try {
        info = await stat(path); // follows a symlink
      } catch {
        continue; // a broken link
      }
      if (split && split[1] !== "00001") {
        const first = path.replace(SPLIT, `-00001-of-${split[2]}.gguf`);
        splitSizes.set(first, (splitSizes.get(first) ?? 0) + info.size);
        continue;
      }
      keep.add(path);
      let seen = this.#seen.get(path);
      // (read again when the file changed, or was read by a llamatop that didn't know MTP or Gemma's per-layer
      // token table yet)
      if (
        !seen ||
        seen.size !== info.size ||
        seen.mtime !== info.mtimeMs ||
        (seen.model && (seen.model.mtpKv === undefined || seen.model.layerTable === undefined))
      ) {
        let model: ModelFile | null = null;
        try {
          model = describe(path, await readGguf(path), info.size);
        } catch {
          /* not a GGUF after all, or still downloading: left out */
        }
        seen = { size: info.size, mtime: info.mtimeMs, model };
        this.#seen.set(path, seen);
      }
      if (!seen.model) continue;
      const real = await realpath(path).catch(() => path);
      if (!byReal.has(real)) byReal.set(real, { ...seen.model, mmproj: [] });
    }
    for (const path of this.#seen.keys()) if (!keep.has(path)) this.#seen.delete(path);

    const all = [...byReal.values()];
    for (const m of all) m.size += splitSizes.get(m.path) ?? 0;
    // a model's mmproj: the projectors in its own folder
    for (const m of all) {
      if (m.kind !== "model") continue;
      m.mmproj = all.filter((p) => p.kind === "mmproj" && p.dir === m.dir).map((p) => p.path);
    }
    return all.sort((a, b) => a.kind.localeCompare(b.kind) || a.title.localeCompare(b.title));
  }
}

/** Bytes per element of each KV cache type (quantized ones in blocks of 32). */
const KV_BYTES: Record<string, number> = {
  f32: 4,
  f16: 2,
  bf16: 2,
  f8_e4m3: 1,
  q8_0: 34 / 32,
  q4_0: 18 / 32,
  q4_1: 20 / 32,
  iq4_nl: 18 / 32,
  q5_0: 22 / 32,
  q5_1: 24 / 32,
};

/** A run's memory, in bytes, part by part. */
export interface Estimate {
  weights: number;
  mmproj: number;
  kv: number;
  /** Guessing ahead (MTP): its layer's weights and its own KV cache; 0 when the run doesn't. */
  mtp: number;
  /** The token tables, at most (8-bit values): the part llama.cpp always keeps in the computer's memory. */
  tokenTable: number;
  total: number;
  /** The tokens the KV cache is for (the model's own context when the run sets none). */
  tokens: number;
}

/**
 * Roughly how much memory a run needs, from the model's header alone (instant, where llama-fit-params takes a
 * second; src/fit.ts): the weights, its mmproj, and its KV cache — without the compute buffers and a recurrent
 * model's small state. A guess to compare runs, not a promise.
 */
export function memoryEstimate(
  m: ModelFile,
  ctx: number,
  cacheK = "f16",
  cacheV = "f16",
  mmproj = 0,
  mtp = false,
): Estimate {
  const bk = KV_BYTES[cacheK] ?? 2,
    bv = KV_BYTES[cacheV] ?? 2;
  const tokens = ctx || m.contextLength;
  const swaTokens = Math.min(tokens, m.window + 512); // the window, plus a batch's worth
  const kv = tokens * (m.kvFull.k * bk + m.kvFull.v * bv) + swaTokens * (m.kvSwa.k * bk + m.kvSwa.v * bv);
  // MTP: its layers' share of the file (a layer's worth each), and a KV cache of their own as long as the context
  const guess =
    mtp && m.mtp > 0 && m.layers > 0
      ? (m.size / m.layers) * m.mtp + m.mtp * tokens * ((m.mtpKv?.k ?? 0) * bk + (m.mtpKv?.v ?? 0) * bv)
      : 0;
  const tokenTable = ((m.tokenTable ?? 0) + (m.layerTable ?? 0)) * KV_BYTES.q8_0;
  return { weights: m.size, mmproj, kv, mtp: guess, tokenTable, total: m.size + mmproj + kv + guess, tokens };
}
