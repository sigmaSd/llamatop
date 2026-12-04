// Reads a .gguf file's header: its metadata (architecture, name, context length, layer count, chat template…)
// without reading the weights. The header holds every key/value pair before the tensors; the tokenizer's big
// arrays (150 000 tokens and merges) sit in the middle of it, so they are walked through and skipped, not kept.
// Format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md (version 2 and 3; 1 is long gone).

import { open } from "node:fs/promises";

/** A metadata value: a number, string or boolean; an array when short; else only how long it is. */
export type GgufValue = number | bigint | string | boolean | GgufValue[] | { arrayLength: number };

export interface GgufHeader {
  version: number;
  tensorCount: number;
  meta: Record<string, GgufValue>;
  /** The tensors the header lists after the metadata (names, ggml types, dimensions); null when it couldn't
   * be read to the end (a header-only test file, or a file still downloading). */
  tensors: GgufTensor[] | null;
}

export interface GgufTensor {
  name: string;
  /** ggml_type: 0 F32, 1 F16, 8 Q8_0, 20 IQ4_NL… */
  type: number;
  dims: number[];
}

/** Bytes and values of a block of each ggml type (ggml.c's type_traits); quantized types come in blocks. */
const BLOCKS: Record<number, [bytes: number, values: number]> = {
  0: [4, 1], // F32
  1: [2, 1], // F16
  2: [18, 32], // Q4_0
  3: [20, 32], // Q4_1
  6: [22, 32], // Q5_0
  7: [24, 32], // Q5_1
  8: [34, 32], // Q8_0
  9: [36, 32], // Q8_1
  10: [84, 256], // Q2_K
  11: [110, 256], // Q3_K
  12: [144, 256], // Q4_K
  13: [176, 256], // Q5_K
  14: [210, 256], // Q6_K
  15: [292, 256], // Q8_K
  16: [66, 256], // IQ2_XXS
  17: [74, 256], // IQ2_XS
  18: [98, 256], // IQ3_XXS
  19: [50, 256], // IQ1_S
  20: [18, 32], // IQ4_NL
  21: [110, 256], // IQ3_S
  22: [82, 256], // IQ2_S
  23: [136, 256], // IQ4_XS
  24: [1, 1], // I8
  25: [2, 1], // I16
  26: [4, 1], // I32
  27: [8, 1], // I64
  28: [8, 1], // F64
  29: [56, 256], // IQ1_M
  30: [2, 1], // BF16
  34: [54, 256], // TQ1_0
  35: [66, 256], // TQ2_0
  39: [17, 32], // MXFP4
};

/** A tensor's size in bytes, from its type and dimensions; null for a type not known here. */
export function tensorBytes(t: GgufTensor): number | null {
  const block = BLOCKS[t.type];
  if (!block) return null;
  const values = t.dims.reduce((n, d) => n * d, 1);
  return Math.ceil(values / block[1]) * block[0];
}

/** Arrays longer than this are only counted (tokens, merges, scores). */
const KEEP_ARRAY = 64;
/** Strings longer than this are cut (a chat template is a few KB; nothing useful is longer). */
const KEEP_STRING = 256 * 1024;

const FIXED: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

/** Reads a file front to back through a buffer, a chunk at a time. */
class Reader {
  #fh: Awaited<ReturnType<typeof open>>;
  #buf = Buffer.alloc(0);
  #at = 0; // position in #buf
  #pos = 0; // position in the file of #buf's start
  #eof = false;

  constructor(fh: Awaited<ReturnType<typeof open>>) {
    this.#fh = fh;
  }

  async #need(n: number) {
    while (this.#buf.length - this.#at < n) {
      if (this.#eof) throw new Error("not a GGUF file (ends early)");
      const chunk = Buffer.alloc(Math.max(1 << 20, n));
      const { bytesRead } = await this.#fh.read(chunk, 0, chunk.length, this.#pos + this.#buf.length);
      if (bytesRead === 0) this.#eof = true;
      this.#pos += this.#at;
      this.#buf = Buffer.concat([this.#buf.subarray(this.#at), chunk.subarray(0, bytesRead)]);
      this.#at = 0;
    }
  }

  async bytes(n: number) {
    await this.#need(n);
    const b = this.#buf.subarray(this.#at, this.#at + n);
    this.#at += n;
    return b;
  }

  async skip(n: number) {
    const inBuf = this.#buf.length - this.#at;
    if (n <= inBuf) {
      this.#at += n;
      return;
    }
    // past what is buffered: jump in the file
    this.#pos += this.#buf.length + (n - inBuf);
    this.#buf = Buffer.alloc(0);
    this.#at = 0;
  }

  async u32() {
    return (await this.bytes(4)).readUInt32LE(0);
  }
  async u64() {
    return (await this.bytes(8)).readBigUInt64LE(0);
  }
  async len() {
    const n = await this.u64();
    if (n > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("not a GGUF file (bad length)");
    return Number(n);
  }
  async string(keep = KEEP_STRING) {
    const n = await this.len();
    if (n > keep) {
      const head = (await this.bytes(keep)).toString("utf8");
      await this.skip(n - keep);
      return head;
    }
    return (await this.bytes(n)).toString("utf8");
  }
}

async function scalar(r: Reader, type: number): Promise<GgufValue> {
  switch (type) {
    case 0:
      return (await r.bytes(1)).readUInt8(0);
    case 1:
      return (await r.bytes(1)).readInt8(0);
    case 2:
      return (await r.bytes(2)).readUInt16LE(0);
    case 3:
      return (await r.bytes(2)).readInt16LE(0);
    case 4:
      return r.u32();
    case 5:
      return (await r.bytes(4)).readInt32LE(0);
    case 6:
      return (await r.bytes(4)).readFloatLE(0);
    case 7:
      return (await r.bytes(1)).readUInt8(0) !== 0;
    case 8:
      return r.string();
    case 10: {
      const v = await r.u64();
      return v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : v;
    }
    case 11: {
      const v = (await r.bytes(8)).readBigInt64LE(0);
      return v <= BigInt(Number.MAX_SAFE_INTEGER) && v >= BigInt(Number.MIN_SAFE_INTEGER) ? Number(v) : v;
    }
    case 12:
      return (await r.bytes(8)).readDoubleLE(0);
    default:
      throw new Error(`not a GGUF file (value type ${type})`);
  }
}

async function value(r: Reader, type: number): Promise<GgufValue> {
  if (type !== 9) return scalar(r, type);
  const of = await r.u32();
  const n = await r.len();
  if (n > KEEP_ARRAY) {
    if (FIXED[of]) await r.skip(n * FIXED[of]);
    else if (of === 8) for (let i = 0; i < n; i++) await r.skip(await r.len());
    else for (let i = 0; i < n; i++) await value(r, of); // arrays of arrays: never seen, but valid
    return { arrayLength: n };
  }
  const out: GgufValue[] = [];
  for (let i = 0; i < n; i++) out.push(await value(r, of));
  return out;
}

/** The header of the .gguf at `path`; throws when it isn't one. */
export async function readGguf(path: string): Promise<GgufHeader> {
  const fh = await open(path, "r");
  try {
    const r = new Reader(fh);
    if ((await r.bytes(4)).toString("latin1") !== "GGUF") throw new Error("not a GGUF file");
    const version = await r.u32();
    if (version < 2) throw new Error(`GGUF version ${version} is too old`);
    const tensorCount = await r.len();
    const kvCount = await r.len();
    const meta: Record<string, GgufValue> = Object.create(null);
    for (let i = 0; i < kvCount; i++) {
      const key = await r.string();
      meta[key] = await value(r, await r.u32());
    }
    // the tensors' names, types and shapes follow (their data starts after them, aligned)
    let tensors: GgufTensor[] | null = [];
    try {
      for (let i = 0; i < tensorCount; i++) {
        const name = await r.string();
        const n = await r.u32();
        const dims: number[] = [];
        for (let d = 0; d < n; d++) dims.push(await r.len());
        const type = await r.u32();
        await r.u64(); // where its data is
        tensors.push({ name, type, dims });
      }
    } catch {
      tensors = null;
    }
    return { version, tensorCount, meta, tensors };
  } finally {
    await fh.close();
  }
}

/** Write a small .gguf (header only, no tensor data): for the tests, which need models without gigabytes.
 * `tensors`: listed after the metadata (a number: only counted, the list left out). */
export function writeGguf(
  meta: Record<string, string | number | boolean | string[] | number[] | boolean[]>,
  tensors: number | GgufTensor[] = 1,
): Buffer {
  const tensorCount = typeof tensors === "number" ? tensors : tensors.length;
  const parts: Buffer[] = [];
  const u32 = (n: number) => {
    const b = Buffer.alloc(4);
    b.writeUInt32LE(n);
    parts.push(b);
  };
  const u64 = (n: number) => {
    const b = Buffer.alloc(8);
    b.writeBigUInt64LE(BigInt(n));
    parts.push(b);
  };
  const str = (s: string) => {
    const b = Buffer.from(s, "utf8");
    u64(b.length);
    parts.push(b);
  };
  parts.push(Buffer.from("GGUF", "latin1"));
  u32(3);
  u64(tensorCount);
  u64(Object.keys(meta).length);
  for (const [k, v] of Object.entries(meta)) {
    str(k);
    if (Array.isArray(v)) {
      u32(9);
      const strings = v.some((x) => typeof x === "string");
      const bools = !strings && v.some((x) => typeof x === "boolean");
      u32(strings ? 8 : bools ? 7 : 5);
      u64(v.length);
      for (const x of v) {
        if (strings) str(String(x));
        else if (bools) parts.push(Buffer.from([x ? 1 : 0]));
        else {
          const b = Buffer.alloc(4);
          b.writeInt32LE(Number(x));
          parts.push(b);
        }
      }
    } else if (typeof v === "string") {
      u32(8);
      str(v);
    } else if (typeof v === "boolean") {
      u32(7);
      parts.push(Buffer.from([v ? 1 : 0]));
    } else if (!Number.isInteger(v)) {
      u32(6); // a 32-bit float
      const b = Buffer.alloc(4);
      b.writeFloatLE(v);
      parts.push(b);
    } else {
      u32(4);
      u32(v);
    }
  }
  if (typeof tensors !== "number")
    for (const t of tensors) {
      str(t.name);
      u32(t.dims.length);
      for (const d of t.dims) u64(d);
      u32(t.type);
      u64(0);
    }
  return Buffer.concat(parts);
}
