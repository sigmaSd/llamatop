import { fakeModel, scratch } from "./_env.ts";
import { symlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "vite-plus/test";
import { readGguf, writeGguf } from "../src/gguf.ts";
import { describe as describeModel, memoryEstimate, ModelFinder, quantOf } from "../src/models.ts";

test("gguf: values after a long token array are read, the array only counted", async () => {
  const dir = scratch("gguf-array");
  const tokens = Array.from({ length: 5000 }, (_, i) => `tok${i}`);
  writeFileSync(
    join(dir, "a.gguf"),
    writeGguf({ "general.architecture": "llama", "tokenizer.ggml.tokens": tokens, "llama.block_count": 32 }),
  );
  const h = await readGguf(join(dir, "a.gguf"));
  expect(h.meta["tokenizer.ggml.tokens"]).toEqual({ arrayLength: 5000 });
  expect(h.meta["llama.block_count"]).toBe(32);
  expect(h.tensorCount).toBe(1);
});

test("gguf: a file that isn't one is refused", async () => {
  const dir = scratch("gguf-bad");
  writeFileSync(join(dir, "x.gguf"), "hello, not a model");
  await expect(readGguf(join(dir, "x.gguf"))).rejects.toThrow(/not a GGUF/);
});

test("models: quantization from the file name first, the header's file type otherwise", () => {
  expect(quantOf("Qwen3.8-27B-UD-IQ4_XS.gguf", 30)).toBe("UD-IQ4_XS");
  expect(quantOf("gemma-4-26B_q4_0-it.gguf", 2)).toBe("Q4_0");
  expect(quantOf("model-00001-of-00003.gguf", 15)).toBe("Q4_K_M");
  expect(quantOf("mmproj-F16.gguf", 1)).toBe("F16");
});

test("models: models, projectors and adapters found; vocab files, split parts and duplicates left out", async () => {
  const dir = scratch("find");
  fakeModel(join(dir, "a", "Alpha-Q4_K_M.gguf"), { "general.name": "Alpha" });
  fakeModel(join(dir, "a", "mmproj-F16.gguf"), { "general.architecture": "clip", "general.type": "mmproj" });
  fakeModel(join(dir, "b", "ggml-vocab-llama.gguf"), { "general.type": "vocab" }, 0);
  fakeModel(join(dir, "b", "Big-Q8_0-00001-of-00002.gguf"));
  fakeModel(join(dir, "b", "Big-Q8_0-00002-of-00002.gguf"));
  fakeModel(join(dir, "b", "lora.gguf"), { "general.type": "adapter" });
  // Hugging Face's cache: a symlink to the same file is one model
  symlinkSync(join(dir, "a", "Alpha-Q4_K_M.gguf"), join(dir, "b", "alpha-link.gguf"));
  writeFileSync(join(dir, "b", "broken.gguf"), "nope");

  const models = await new ModelFinder().find([dir, join(dir, "does-not-exist")]);
  const byFile = Object.fromEntries(models.map((m) => [m.file, m]));
  expect(Object.keys(byFile).sort()).toEqual(
    ["Alpha-Q4_K_M.gguf", "Big-Q8_0-00001-of-00002.gguf", "lora.gguf", "mmproj-F16.gguf"].sort(),
  );
  expect(byFile["Alpha-Q4_K_M.gguf"].mmproj).toEqual([join(dir, "a", "mmproj-F16.gguf")]);
  expect(byFile["mmproj-F16.gguf"].kind).toBe("mmproj");
  expect(byFile["lora.gguf"].kind).toBe("adapter");
  const big = byFile["Big-Q8_0-00001-of-00002.gguf"];
  expect(big.parts).toBe(2);
  expect(big.quant).toBe("Q8_0");
});

test("models: the KV cache counts only attention layers, and sliding-window layers up to their window", async () => {
  const dir = scratch("kv");
  const hybrid = describeModel(
    "h.gguf",
    await readGguf(
      fakeModel(join(dir, "h.gguf"), {
        "general.architecture": "qwen35",
        "qwen35.block_count": 8,
        "qwen35.context_length": 8192,
        "qwen35.full_attention_interval": 4,
        "qwen35.attention.head_count": 8,
        "qwen35.attention.head_count_kv": 2,
        "qwen35.attention.key_length": 128,
        "qwen35.attention.value_length": 128,
      }),
    ),
    1000,
  )!;
  // 2 attention layers of 8, 2 KV heads × 128
  expect(hybrid.kvFull).toEqual({ k: 512, v: 512 });
  // f16: 2 bytes per element, K and V
  expect(memoryEstimate(hybrid, 1000, "f16", "f16", 300)).toEqual({
    weights: 1000,
    mmproj: 300,
    mtp: 0,
    tokenTable: 0,
    kv: 1000 * (512 * 2 + 512 * 2),
    total: 1300 + 1000 * (512 * 2 + 512 * 2),
    tokens: 1000,
  });
  expect(memoryEstimate(hybrid, 1000, "q8_0", "q8_0").kv).toBeLessThan(memoryEstimate(hybrid, 1000).kv);
  // no context set: the model's own
  expect(memoryEstimate(hybrid, 0).tokens).toBe(8192);
});

test("models: a looped model's KV cache counts every pass through its loop", async () => {
  const dir = scratch("kv-loop");
  // Inkling 2 Mini's header: 24 layers, every sixth full attention, the others a 1024-token window; layers 6 to 17
  // run 3 times
  const m = describeModel(
    "i.gguf",
    await readGguf(
      fakeModel(join(dir, "i.gguf"), {
        "general.architecture": "inkling2_loop",
        "inkling2_loop.block_count": 24,
        "inkling2_loop.attention.head_count": Array(24).fill(24),
        "inkling2_loop.attention.head_count_kv": Array(24).fill(8),
        "inkling2_loop.attention.key_length": 128,
        "inkling2_loop.attention.value_length": 128,
        "inkling2_loop.attention.key_length_swa": 128,
        "inkling2_loop.attention.value_length_swa": 128,
        "inkling2_loop.attention.sliding_window": 1024,
        "inkling2_loop.attention.sliding_window_pattern": Array.from({ length: 24 }, (_, i) => i % 6 !== 5),
        "inkling2_loop.loop.start": 6,
        "inkling2_loop.loop.end": 18,
        "inkling2_loop.loop.count": 3,
      }),
    ),
    1000,
  )!;
  // full attention: layers 5 and 23 once, 11 and 17 three times; windowed: 10 layers once, 10 three times
  expect(m.kvFull).toEqual({ k: 8 * 8 * 128, v: 8 * 8 * 128 });
  expect(m.kvSwa).toEqual({ k: 40 * 8 * 128, v: 40 * 8 * 128 });
  expect(m.looped).toBe(true);
  // 32768 tokens in f16: 1264 MiB, as llama.cpp counts it (1.2 GB), not 632
  expect(memoryEstimate(m, 32768).kv / 2 ** 20).toBe(1264);
});

test("models: a model's layers to guess ahead with (MTP) are read from its header", async () => {
  const { describe: describeModel } = await import("../src/models.ts");
  const header = (meta: Record<string, unknown>) =>
    ({ meta, tensorCount: 1 }) as unknown as Parameters<typeof describeModel>[1];
  expect(
    describeModel(
      "/m/q.gguf",
      header({ "general.architecture": "qwen35", "qwen35.nextn_predict_layers": 1 }),
      1,
    )?.mtp,
  ).toBe(1);
  expect(
    describeModel(
      "/m/g.gguf",
      header({ "general.architecture": "granite-switch", "granite-switch.nextn_predict_layers": 1 }),
      1,
    )?.mtp,
  ).toBe(0);
  expect(describeModel("/m/l.gguf", header({ "general.architecture": "llama" }), 1)?.mtp).toBe(0);
});

test("models: guessing ahead (MTP) adds a layer's weights and its own KV cache to the estimate", async () => {
  const { describe: describeModel, memoryEstimate } = await import("../src/models.ts");
  const header = (meta: Record<string, unknown>) =>
    ({ meta, tensorCount: 1 }) as unknown as Parameters<typeof describeModel>[1];
  const m = describeModel(
    "/m/q.gguf",
    header({
      "general.architecture": "qwen35",
      "qwen35.block_count": 65,
      "qwen35.embedding_length": 5120,
      "qwen35.attention.head_count": 24,
      "qwen35.attention.head_count_kv": 4,
      "qwen35.attention.key_length": 256,
      "qwen35.full_attention_interval": 4,
      "qwen35.nextn_predict_layers": 1,
    }),
    65 * 2 ** 28,
  )!;
  const without = memoryEstimate(m, 65536, "q8_0", "q8_0");
  const withMtp = memoryEstimate(m, 65536, "q8_0", "q8_0", 0, true);
  expect(without.mtp).toBe(0);
  // a layer (1/65 of the file) and 65536 tokens of one layer's cache (4 heads × 256 × K and V, q8_0)
  const cache = 65536 * 2 * 4 * 256 * (34 / 32);
  expect(withMtp.mtp).toBeCloseTo(2 ** 28 + cache, -3);
  expect(withMtp.total - without.total).toBeCloseTo(withMtp.mtp, -3);
});

test("models: a small Gemma's per-layer token table counts with the token table, kept in the computer's memory", async () => {
  const { describe: describeModel, memoryEstimate } = await import("../src/models.ts");
  // MedGemma 2 E4B's header: 262144 tokens, 2560 wide, and 256 more values for each of its 42 layers
  const m = describeModel(
    "/m/e4b.gguf",
    {
      meta: {
        "general.architecture": "gemma4",
        "gemma4.block_count": 42,
        "gemma4.embedding_length": 2560,
        "gemma4.embedding_length_per_layer_input": 256,
        "tokenizer.ggml.tokens": { arrayLength: 262144 },
      },
      tensorCount: 1,
    } as unknown as Parameters<typeof describeModel>[1],
    5.3e9,
  )!;
  expect(m.tokenTable).toBe(262144 * 2560);
  expect(m.layerTable).toBe(262144 * 256 * 42);
  // llama.cpp keeps 2730 MiB of it there in Q6_K (525 + 2205): the estimate, at 8 bits, is at least that
  expect(memoryEstimate(m, 32768).tokenTable / 2 ** 20).toBeGreaterThan(2730);
});
