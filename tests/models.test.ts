import { fakeModel, scratch } from "./_env.ts";
import { symlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "vite-plus/test";
import { readGguf, tensorBytes, writeGguf } from "../src/gguf.ts";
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
    disk: 0,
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

test("models: a draft model (DFlash, EAGLE-3) is a draft of the models next to it, never a model of its own", async () => {
  const dir = scratch("drafts");
  fakeModel(join(dir, "a", "Alpha-IQ3_XXS.gguf"), { "general.name": "Alpha" });
  fakeModel(join(dir, "a", "dflash-Alpha-Q4_K_M.gguf"), {
    "general.architecture": "dflash",
    "dflash.block_count": 5,
  });
  fakeModel(join(dir, "b", "Beta-Q4_K_M.gguf"), { "general.name": "Beta" });
  const models = await new ModelFinder().find([dir]);
  const byFile = Object.fromEntries(models.map((m) => [m.file, m]));
  expect(byFile["dflash-Alpha-Q4_K_M.gguf"].kind).toBe("draft");
  expect(byFile["Alpha-IQ3_XXS.gguf"].drafts).toEqual([join(dir, "a", "dflash-Alpha-Q4_K_M.gguf")]);
  expect(byFile["Beta-Q4_K_M.gguf"].drafts).toEqual([]);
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
  // no tensor list: guessed at 8 bits a value
  expect(m.tokenTable).toBe(Math.round(262144 * 2560 * (34 / 32)));
  expect(m.layerTable).toBe(Math.round(262144 * 256 * 42 * (34 / 32)));
  // llama.cpp keeps 2730 MiB of it there in Q6_K (525 + 2205): the estimate, at 8 bits, is at least that
  const est = memoryEstimate(m, 32768);
  expect(est.tokenTable / 2 ** 20).toBeGreaterThan(2730);
  // 2.7 GB: loaded, not read from the disk (unless asked)
  expect(est.disk).toBe(0);
  expect(memoryEstimate(m, 32768, "f16", "f16", 0, false, "on").disk).toBe(m.layerTable);
});

test("gguf: the tensor list is read, and a tensor's size from its type", async () => {
  const dir = scratch("gguf-tensors");
  // Qwen4's n-gram table in Unsloth's UD-Q4_K_XL: IQ4_NL (20), 128 values a row, 160 003 584 rows
  const engram = { name: "per_layer_token_embd.weight", type: 20, dims: [128, 160003584] };
  writeFileSync(join(dir, "t.gguf"), writeGguf({ "general.architecture": "llama" }, [engram]));
  const h = await readGguf(join(dir, "t.gguf"));
  expect(h.tensors).toEqual([engram]);
  expect(tensorBytes(engram)).toBe(11_520_258_048); // 11.5 GB, the file's size
  expect(tensorBytes({ name: "x", type: 999, dims: [1] })).toBeNull();
  // a header that ends before its tensors (counted, not listed)
  writeFileSync(join(dir, "c.gguf"), writeGguf({ "general.architecture": "llama" }, 3));
  expect((await readGguf(join(dir, "c.gguf"))).tensors).toBeNull();
});

test("models: Qwen4's n-gram table, alone in the last part, is measured, and read from the disk", async () => {
  const dir = scratch("qwen4");
  const meta = {
    "general.architecture": "qwen4exp",
    "qwen4exp.block_count": 41,
    "qwen4exp.context_length": 1048576,
    "qwen4exp.embedding_length": 2048,
    "qwen4exp.attention.head_count": 16,
    "qwen4exp.attention.head_count_kv": 2,
    "qwen4exp.attention.key_length": 256,
    "qwen4exp.attention.value_length": 256,
    "qwen4exp.nextn_predict_layers": 1,
    "qwen4exp.full_attention_interval": 4,
    // every fourth layer attention, and the last (the one that guesses ahead)
    "qwen4exp.attention.recurrent_layers": Array.from({ length: 41 }, (_, i) => i < 40 && (i + 1) % 4 !== 0),
    "qwen4exp.attention.compress_ratios": Array.from({ length: 41 }, (_, i) =>
      i === 40 || (i + 1) % 4 === 0 ? 4 : 0,
    ),
    "qwen4exp.attention.indexer.key_length": 128,
    "qwen4exp.embedding_length_per_layer_input": 128,
    "qwen4exp.ple.head_offsets": [0, 10000019],
    "qwen4exp.ple.head_vocab_sizes": [10000019, 10000079],
    // Qwen's own sampling settings, as Unsloth's files carry them (top_k a whole number: stored as one)
    "general.sampling.temp": 1.5,
    "general.sampling.top_p": 0.95,
    "general.sampling.top_k": 20,
  };
  const first = join(dir, "UD-Q4_K_XL", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
  fakeModel(first, meta, [{ name: "token_embd.weight", type: 20, dims: [2048, 248320] }]);
  const finder = new ModelFinder();
  // the last part not there yet (or left out for another table, --ple): its table guessed from the header
  let [m] = await finder.find([dir]);
  expect(m.tokenTable).toBe((2048 * 248320 * 18) / 32);
  expect(m.layerTable).toBe(Math.round(20000098 * 128 * (34 / 32)));
  writeFileSync(
    join(dir, "UD-Q4_K_XL", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
    writeGguf({ "split.no": 1 }, [{ name: "per_layer_token_embd.weight", type: 20, dims: [128, 160003584] }]),
  );
  [m] = await finder.find([dir]);
  expect(m.layerTable).toBe(11_520_258_048);
  // read as 32-bit floats (0.949999988), shown as written
  expect(m.sampling).toEqual({ temp: 1.5, topP: 0.95, topK: 20 });
  // 10 attention layers of the model's 40 (the 41st guesses ahead): 2 heads × 256, and the indexer's 2 × 128
  expect(m.kvFull).toEqual({ k: 10 * (512 + 256), v: 10 * 512 });
  // over 4 GiB: read from the disk as needed, so not in the memory it needs (but kept with the token tables,
  // as llama.cpp's memory table counts it)
  const size = 36e9;
  const est = memoryEstimate({ ...m, size }, 32768);
  expect(est.disk).toBe(m.layerTable);
  expect(est.weights).toBe(size - m.layerTable);
  expect(est.tokenTable).toBe(m.tokenTable + m.layerTable);
  expect(memoryEstimate({ ...m, size }, 32768, "f16", "f16", 0, false, "off").disk).toBe(0);
  // MTP: a layer's share of the layers, the tables left out
  const mtp = memoryEstimate({ ...m, size }, 0, "f16", "f16", 0, true).mtp;
  expect(mtp).toBeGreaterThan((size - est.tokenTable) / 41);
  expect(mtp).toBeLessThan(size / 41 + 1048576 * 2 * 512 * 2);
});

test("models: the thinking efforts a template lists for reasoning_effort are read from it", async () => {
  const { describe: describeModel } = await import("../src/models.ts");
  const header = (template: string) =>
    ({
      meta: { "general.architecture": "qwen4exp", "tokenizer.chat_template": template },
      tensorCount: 1,
    }) as unknown as Parameters<typeof describeModel>[1];
  const qwen4 =
    "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}" +
    "{{ raise_exception('Unsupported reasoning_effort=' ~ reasoning_effort ~ '.') }}{%- endif -%}";
  expect(describeModel("/m/q.gguf", header(qwen4), 1)?.efforts).toEqual(["xhigh", "high", "low", "off"]);
  // Muse Glimmer: the efforts are the keys of a map, and the one in the template's check is one of them
  const muse =
    "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}" +
    "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}" +
    "{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}" +
    "{{ raise_exception('Invalid reasoning_effort') }}{%- endif -%}";
  expect(describeModel("/m/m.gguf", header(muse), 1)?.efforts).toEqual(["low", "medium", "high", "xhigh"]);
  // gpt-oss style: the value is used as it is, any one taken
  expect(
    describeModel("/m/g.gguf", header("Reasoning: {{ reasoning_effort | default('medium') }}"), 1)?.efforts,
  ).toBeUndefined();

  // whether thinking can be turned off: the template reads enable_thinking (Qwen 3), or only thinks (R1)
  const qwen3 =
    "{%- if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>{%- endif %}";
  expect(describeModel("/m/q3.gguf", header(qwen3), 1)?.thinkingSwitch).toBe(true);
  expect(describeModel("/m/r1.gguf", header("<｜Assistant｜><think>\n"), 1)?.thinkingSwitch).toBe(false);
});

test("models: a voice is paired with its own mmproj, which is no eyes for the models beside it", async () => {
  const dir = scratch("voices");
  const sound = { "general.architecture": "clip", "clip.has_gen_audio_encoder": true };
  fakeModel(join(dir, "flat", "Chat-Q4_K_M.gguf"), { "general.name": "Chat" });
  fakeModel(join(dir, "flat", "mmproj-Chat-F16.gguf"), { "general.architecture": "clip" });
  fakeModel(join(dir, "flat", "Kokoro-F32.gguf"), { "general.name": "Kokoro" });
  fakeModel(join(dir, "flat", "mmproj-Kokoro-F16.gguf"), {
    ...sound,
    "general.name": "Kokoro",
    "general.languages": ["en"],
  });
  // one that chats and speaks stays a model; names that differ don't matter when it's alone
  fakeModel(join(dir, "alone", "Talker.gguf"), {
    "general.name": "Talker",
    "tokenizer.chat_template": "{{ x }}",
  });
  fakeModel(join(dir, "alone", "mmproj.gguf"), { ...sound, "general.name": "Other" });
  const found = await new ModelFinder().find([dir]);
  const get = (file: string) => found.find((m) => m.file === file)!;
  expect(get("Kokoro-F32.gguf").kind).toBe("voice");
  expect(get("Kokoro-F32.gguf").voice).toEqual({
    mmproj: join(dir, "flat", "mmproj-Kokoro-F16.gguf"),
    languages: ["en"],
  });
  expect(get("Chat-Q4_K_M.gguf").voice).toBeUndefined();
  expect(get("Chat-Q4_K_M.gguf").mmproj).toEqual([join(dir, "flat", "mmproj-Chat-F16.gguf")]);
  expect(get("Talker.gguf").kind).toBe("model");
  expect(get("Talker.gguf").voice).toEqual({ mmproj: join(dir, "alone", "mmproj.gguf"), languages: [] });
});
