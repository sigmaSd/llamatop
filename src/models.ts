// Finding the models: the .gguf files in a short list of folders — the common places (llama.cpp's and Hugging
// Face's download caches, LM Studio's folder, ~/models) and the ones the user adds in Settings. Each folder is
// looked through a few levels deep, never the whole disk. A file's header (src/gguf.ts) says what it is: a
// model, a multimodal projector (mmproj), a LoRA adapter, a draft model (DFlash, EAGLE-3: it guesses for a model, never
// runs alone), or a vocabulary-only file (llama.cpp's test files),
// which is left out. A model split in parts (-00001-of-00003) is one model, named by its first part.
// Headers are kept by path, size and modification time: a second look reads only what changed.

import { readdir, realpath, stat } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, dirname, join } from "node:path";
import { type GgufHeader, type GgufValue, readGguf, tensorBytes } from "./gguf.ts";

/** A speech-to-text model is transcribe.cpp's (its header's stt.* keys): the gateway's /v1/audio/transcriptions
 * runs it (src/speech.ts), not llama.cpp. A voice only reads text aloud (src/voice.ts). */
export type FileKind = "model" | "mmproj" | "adapter" | "speech" | "draft" | "voice";

/** Architectures of the drafts that only guess for another model (it reads their guesses: --spec-type draft-…). */
export const DRAFT_ARCHS: Record<string, string> = { dflash: "draft-dflash", eagle3: "draft-eagle3" };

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
  /** Its template reads `enable_thinking`: llama-server's `chat_template_kwargs` turns its thinking on and off
   * (Qwen 3, Qwen4). A template that thinks without reading it can't be stopped from thinking. */
  thinkingSwitch?: boolean;
  /** The thinking efforts its template accepts (reasoning_effort), when it lists them: Qwen4's are xhigh, high,
   * low and off, and llama-server refuses the others ("medium"); Muse Glimmer's are low to xhigh. A template that lists none takes any. */
  efforts?: string[];
  /** mmproj files next to it (a model's possible eyes). */
  mmproj: string[];
  /** Draft models next to it (DRAFT_ARCHS): what can guess ahead for it, when it has no layer of its own for that. */
  drafts: string[];
  /** Layers it has to guess the next words with (MTP, `<arch>.nextn_predict_layers`): with one, llama.cpp can
   * guess a few words ahead and check them at once, writing about twice as fast (src/runs.ts runArgs). */
  mtp: number;
  /** KV cache per token of one such layer, in elements (its own context, besides the model's). */
  mtpKv: { k: number; v: number };
  /** The token table's size in bytes (token_embd: vocabulary × embedding width): llama.cpp keeps it in the
   * computer's memory however many layers are on the card, so that much there is normal (0: the header doesn't
   * say). Measured from the file's tensor list, else guessed at 8 bits a value. */
  tokenTable: number;
  /** A second table read a row per token (per_layer_token_embd), in bytes, measured or guessed the same way: kept
   * there too, and as cheap. The small Gemmas' (3n, 4 E2B/E4B) is vocabulary × a few values for each layer: 2.2 GB
   * of MedGemma 2 E4B's 5.3, so without it its layers on the card looked half in the computer's memory. Qwen4's
   * is its n-gram table (the "engram"), rows for 160 million pairs and triples of tokens: 11.5 GB of its 36,
   * alone in the last part of a split download, and read from the disk a row at a time (lazyTable).
   * 0: other models. */
  layerTable: number;
  /** The sampling settings its maker put in the file (general.sampling.*), by the run option they match (temp,
   * topP…): llama.cpp uses them for a run that sets none of its own, in place of its general defaults. */
  sampling: Record<string, number>;
  /** A speech model's languages (general.languages), and whether it tells which one it hears (else it must be
   * told: the first is assumed). */
  speech?: { languages: string[]; detects: boolean };
  /** It has a chat template: a voice (below) without one only reads text aloud. */
  chats?: boolean;
  /** An mmproj that makes sound (clip.has_gen_audio_encoder): the languages it speaks, as it or its model says. */
  speaks?: { languages: string[] };
  /** The model reads text aloud (src/voice.ts), with this mmproj, in these languages ([]: not said). */
  voice?: { mmproj: string; languages: string[] };
}

/** The sampling keys a file may carry, and the run options (src/runs.ts) they stand for. */
const SAMPLING: Record<string, string> = {
  temp: "temp",
  top_p: "topP",
  top_k: "topK",
  min_p: "minP",
  penalty_repeat: "repeatPenalty",
};

/** Tables bigger than this are read from the disk as needed, not loaded (llama.cpp's --lazy-mode auto). */
export const LAZY_AUTO = 4 * 2 ** 30;

/** Is a model's layer table read from the disk a row at a time with this --lazy-mode, instead of loaded? (It
 * needs mmap, which llama.cpp has on every system llamatop runs on.) */
export function lazyTable(m: Pick<ModelFile, "layerTable">, mode = "auto"): boolean {
  if (!m.layerTable || mode === "off") return false;
  return mode === "on" || m.layerTable > LAZY_AUTO;
}

/** Bytes a value, for a table whose size is guessed from the header: 8 bits (Q8_0). */
const GUESS_BYTES = 34 / 32;

/** The token tables' sizes in bytes, from a header's tensor list (0: not in this file, or not listed). */
function tablesIn(header: GgufHeader): { token: number; layer: number } {
  const size = (name: string) => {
    const t = header.tensors?.find((x) => x.name === name);
    return t ? (tensorBytes(t) ?? 0) : 0;
  };
  return { token: size("token_embd.weight"), layer: size("per_layer_token_embd.weight") };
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

export function describe(path: string, header: GgufHeader, size: number) {
  const m = header.meta;
  const arch = text(m["general.architecture"]);
  const type = text(m["general.type"]);
  const lower = basename(path).toLowerCase();
  let kind: FileKind;
  const stt = Object.keys(m).some((k) => k.startsWith("stt."));
  if (stt) kind = "speech";
  else if (type === "mmproj" || arch === "clip" || lower.includes("mmproj")) kind = "mmproj";
  else if (type === "adapter") kind = "adapter";
  else if (arch in DRAFT_ARCHS) kind = "draft";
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
  // Granite Switch puts a router there, not a layer that guesses: llama.cpp refuses it MTP (as in Inktyset)
  const mtp = arch === "granite-switch" ? 0 : num(a("nextn_predict_layers"));
  // which layers are recurrent, when the header lists them (Qwen4); the layers that guess ahead follow the
  // model's own and are counted apart (mtpKv), so the list is read for the model's own only
  const recurrent = a("attention.recurrent_layers");
  const own = Array.isArray(recurrent) ? layers - mtp : layers;
  const isRecurrent = (i: number) =>
    Array.isArray(recurrent) ? recurrent[i] === true : interval > 1 && (i + 1) % interval !== 0;
  // Qwen4's sparse attention keeps an indexer cache beside the KV one: a key per token on each attention layer,
  // raw and pooled side by side (llama.cpp's llama-memory-hybrid-idx), counted with K
  const ratios = a("attention.compress_ratios");
  const indexer =
    Array.isArray(ratios) && ratios.some((r) => num(r) > 1) ? 2 * num(a("attention.indexer.key_length")) : 0;
  const kvFull = { k: 0, v: 0 },
    kvSwa = { k: 0, v: 0 };
  for (let i = 0; i < own; i++) {
    if (isRecurrent(i)) continue; // a recurrent layer: no KV cache
    const heads = perLayer(a("attention.head_count"), i);
    const kvHeads = perLayer(a("attention.head_count_kv"), i) || heads;
    const swa = Array.isArray(pattern) && pattern[i] === true;
    const k =
      num(a(swa ? "attention.key_length_swa" : "attention.key_length")) || (heads ? embedding / heads : 0);
    const v = num(a(swa ? "attention.value_length_swa" : "attention.value_length")) || k;
    const into = swa ? kvSwa : kvFull;
    into.k += (kvHeads * k + indexer) * passes(i);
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
  // the token tables, measured when the tensor list says (a split model's later parts add theirs: ModelFinder),
  // else guessed from the header: Qwen4's n-gram table has a row for each entry of its heads' ranges; a small
  // Gemma's, a row for each token with a few values for each layer
  const vocab = vocabSize(m["tokenizer.ggml.tokens"]);
  const width = num(a("embedding_length_per_layer_input"));
  const offsets = a("ple.head_offsets"),
    ranges = a("ple.head_vocab_sizes");
  const rows =
    Array.isArray(offsets) && Array.isArray(ranges)
      ? Math.max(0, ...ranges.map((n, h) => num(offsets[h]) + num(n)))
      : vocab * layers;
  const found = tablesIn(header);
  const languages = (Array.isArray(m["general.languages"]) ? m["general.languages"] : [])
    .map(text)
    .filter(Boolean);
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
    mtp,
    mtpKv,
    tokenTable: found.token || Math.round(vocab * embedding * GUESS_BYTES),
    layerTable: found.layer || Math.round(rows * width * GUESS_BYTES),
    sampling: Object.fromEntries(
      Object.entries(SAMPLING).flatMap(([key, option]) => {
        const v = m[`general.sampling.${key}`];
        // stored as 32-bit floats: 0.95 reads 0.949999988
        return typeof v === "number" ? [[option, Number(v.toPrecision(6))]] : [];
      }),
    ),
    tools: /\btools?\b/.test(template),
    reasoning: /<think>|reasoning|enable_thinking|thinking/i.test(template),
    thinkingSwitch: /\benable_thinking\b/.test(template),
    ...efforts(template),
    mmproj: [],
    drafts: [],
    chats: !!template,
    ...(kind === "mmproj" && m["clip.has_gen_audio_encoder"] === true ? { speaks: { languages } } : {}),
    ...(stt
      ? {
          speech: {
            languages,
            detects: m["stt.capability.lang_detect"] === true,
          },
        }
      : {}),
  } satisfies ModelFile;
}

interface Seen {
  size: number;
  mtime: number;
  model: ModelFile | null;
  /** A split model's later part: the token tables in it, in bytes (Qwen4's n-gram table is alone in the last). */
  tables?: { token: number; layer: number };
  /** What llamatop read then (SEEN): an older one's entries are read again. */
  v?: number;
}

/** 2: token tables in bytes, measured from the tensor lists, and later parts read for theirs; 3: sampling; 4: speech
 * models (kind "speech"); 7: efforts listed as a map's keys (Muse Glimmer); 9: voices. */
const SEEN = 9;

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

/** Is `mmproj`, which makes sound, `m`'s? The one of the same name, or the folder's only model. */
function speaksFor(mmproj: ModelFile, m: ModelFile, all: ModelFile[]): boolean {
  const beside = all.filter((x) => x.dir === m.dir && (x.kind === "model" || x.kind === "voice"));
  return beside.some((x) => x.title === mmproj.title) ? m.title === mmproj.title : beside.length === 1;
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
    const partTables = new Map<string, { token: number; layer: number }[]>(); // … → its later parts' tables
    const keep = new Set<string>();
    for (const path of paths) {
      const split = basename(path).match(SPLIT);
      let info;
      try {
        info = await stat(path); // follows a symlink
      } catch {
        continue; // a broken link
      }
      keep.add(path);
      let seen = this.#seen.get(path);
      // (read again when the file changed, or was read by an older llamatop)
      const stale = !seen || seen.size !== info.size || seen.mtime !== info.mtimeMs || seen.v !== SEEN;
      if (split && split[1] !== "00001") {
        const first = path.replace(SPLIT, `-00001-of-${split[2]}.gguf`);
        splitSizes.set(first, (splitSizes.get(first) ?? 0) + info.size);
        if (stale) {
          let tables = { token: 0, layer: 0 };
          try {
            tables = tablesIn(await readGguf(path));
          } catch {
            /* still downloading */
          }
          seen = { size: info.size, mtime: info.mtimeMs, model: null, tables, v: SEEN };
          this.#seen.set(path, seen);
        }
        const t = seen!.tables;
        if (t && (t.token || t.layer)) partTables.set(first, [...(partTables.get(first) ?? []), t]);
        continue;
      }
      if (stale) {
        let model: ModelFile | null = null;
        try {
          model = describe(path, await readGguf(path), info.size);
        } catch {
          /* not a GGUF after all, or still downloading: left out */
        }
        seen = { size: info.size, mtime: info.mtimeMs, model, v: SEEN };
        this.#seen.set(path, seen);
      }
      if (!seen) continue;
      if (!seen.model) continue;
      const real = await realpath(path).catch(() => path);
      if (!byReal.has(real)) byReal.set(real, { ...seen.model, mmproj: [], drafts: [] });
    }
    for (const path of this.#seen.keys()) if (!keep.has(path)) this.#seen.delete(path);

    const all = [...byReal.values()];
    for (const m of all) {
      m.size += splitSizes.get(m.path) ?? 0;
      // a table in a later part, measured: in place of the first part's guess
      const tables = partTables.get(m.path) ?? [];
      const token = tables.reduce((n, t) => n + t.token, 0),
        layer = tables.reduce((n, t) => n + t.layer, 0);
      if (token) m.tokenTable = token;
      if (layer) m.layerTable = layer;
    }
    // a model's mmproj and drafts: the projectors and drafts in its own folder
    for (const m of all) {
      if (m.kind !== "model") continue;
      const beside = all.filter((p) => p.kind === "mmproj" && p.dir === m.dir);
      const voice = beside.find((p) => p.speaks && speaksFor(p, m, all));
      // a voice's mmproj is its own: it's no eyes for the other models of a folder
      m.mmproj = beside.filter((p) => !p.speaks || p === voice).map((p) => p.path);
      if (voice) {
        m.voice = { mmproj: voice.path, languages: voice.speaks!.languages };
        if (!m.chats) m.kind = "voice";
      }
      m.drafts = all.filter((p) => p.kind === "draft" && p.dir === m.dir).map((p) => p.path);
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
  /** Guessing ahead: the MTP layer's weights and its own KV cache, or the draft model's file; 0 when the run doesn't. */
  mtp: number;
  /** The token tables: the part llama.cpp always keeps on the computer's side, however many layers are on the
   * card (its memory tables count them with the computer's memory, read from the disk or not). */
  tokenTable: number;
  /** The table read from the disk as needed (lazyTable): in the file, not in the memory needed (not in total). */
  disk: number;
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
  lazy = "auto",
  draft = 0,
): Estimate {
  const bk = KV_BYTES[cacheK] ?? 2,
    bv = KV_BYTES[cacheV] ?? 2;
  const tokens = ctx || m.contextLength;
  const swaTokens = Math.min(tokens, m.window + 512); // the window, plus a batch's worth
  const kv = tokens * (m.kvFull.k * bk + m.kvFull.v * bv) + swaTokens * (m.kvSwa.k * bk + m.kvSwa.v * bv);
  const tokenTable = (m.tokenTable ?? 0) + (m.layerTable ?? 0);
  // MTP: its layers' share of the layers (a layer's worth each, the tables left out: Qwen4's is a third of the
  // file), and a KV cache of their own as long as the context
  // a draft model: its file (its KV cache is a few layers', left out)
  const guess =
    draft ||
    (mtp && m.mtp > 0 && m.layers > 0
      ? ((m.size - tokenTable) / m.layers) * m.mtp +
        m.mtp * tokens * ((m.mtpKv?.k ?? 0) * bk + (m.mtpKv?.v ?? 0) * bv)
      : 0);
  const disk = lazyTable(m, lazy) ? m.layerTable : 0;
  const weights = m.size - disk;
  return { weights, mmproj, kv, mtp: guess, tokenTable, disk, total: weights + mmproj + kv + guess, tokens };
}

/** The efforts a template lists for reasoning_effort, as a list (`reasoning_effort not in ('xhigh', 'high', 'low',
 * 'off')`, Qwen4) or as the keys of a map (`reasoning_effort_map = {'low': 8, 'high': 256}`, Muse Glimmer). */
function efforts(template: string): { efforts?: string[] } {
  const found = new Set<string>();
  for (const m of template.matchAll(/reasoning_effort\s+(?:not\s+)?in\s*[([]([^)\]]*)[)\]]/g))
    for (const q of m[1].matchAll(/['"]([\w-]+)['"]/g)) found.add(q[1]);
  for (const m of template.matchAll(/reasoning_effort\w*\s*=\s*\{([^}]*)\}/g))
    for (const q of m[1].matchAll(/['"]([\w-]+)['"]\s*:/g)) found.add(q[1]);
  return found.size ? { efforts: [...found] } : {};
}
