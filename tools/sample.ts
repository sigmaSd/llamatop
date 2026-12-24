// Sample data for screenshots (README, release notes, website): a home folder with model files where people's
// usually are (GGUF headers only, their sizes made up: sparse files), a "llama.cpp checkout" whose llama-server
// is a stand-in (tools/sample-server.mjs), and llamatop's state with a few runs. Nothing of the user's is read:
// llamatop runs on it with HOME pointed there.
//   node tools/sample.ts <dir>
//   HOME=<dir>/home PATH=<dir>/home/llama.cpp/build/bin:$PATH node tools/dev.ts --state=<dir>/state
//   (or electron tools/screenshots.ts, which does both)

import { randomUUID } from "node:crypto";
import { chmodSync, copyFileSync, mkdirSync, rmSync, truncateSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { writeGguf } from "../src/gguf.ts";
import type { Run } from "../src/runs.ts";

const TEMPLATE_TOOLS_THINKING =
  "{% if tools %}<tools>{{ tools }}</tools>{% endif %}{% if enable_thinking %}<think>{% endif %}";

type Meta = Record<string, string | number | boolean | string[] | number[] | boolean[]>;

/** A model file: its header, then nothing, as long as the real one (a sparse file: no space used). */
function model(path: string, meta: Meta, size: number) {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, writeGguf(meta, 400));
  truncateSync(path, size);
}

const qwen = (name: string, layers: number, embedding: number, kv: number): Meta => ({
  "general.architecture": "qwen35",
  "general.name": name,
  "qwen35.context_length": 262144,
  "qwen35.block_count": layers,
  "qwen35.embedding_length": embedding,
  "qwen35.attention.head_count": 16,
  "qwen35.attention.head_count_kv": kv,
  "qwen35.attention.key_length": 256,
  "qwen35.full_attention_interval": 4,
  "qwen35.nextn_predict_layers": 1,
  "tokenizer.chat_template": TEMPLATE_TOOLS_THINKING,
});
const projector = (name: string): Meta => ({
  "general.architecture": "clip",
  "general.type": "mmproj",
  "general.name": name,
});

export function stage(dir: string) {
  rmSync(dir, { recursive: true, force: true });
  const home = join(dir, "home");
  const hub = join(
    home,
    ".cache",
    "huggingface",
    "hub",
    "models--unsloth--Qwen3.5-9B-GGUF",
    "snapshots",
    "4f1c2e9",
  );
  const lms = join(home, ".lmstudio", "models", "lmstudio-community", "gemma-4-26B-A4B-it-GGUF");
  const mine = join(home, "models");

  const files = {
    q9: join(hub, "Qwen3.5-9B-Q4_K_M.gguf"),
    q9eyes: join(hub, "mmproj-F16.gguf"),
    q27: join(mine, "Qwen3.8-27B-UD-IQ4_XS.gguf"),
    gemma: join(lms, "gemma-4-26B-A4B-it-Q4_K_M.gguf"),
    gemmaEyes: join(lms, "mmproj-model-f16.gguf"),
    gemmaDraft: join(lms, "dflash-gemma-4-26B-A4B-it-Q4_K_M.gguf"),
    small: join(mine, "Qwen3.5-4B-Q4_K_M.gguf"),
    speech: join(mine, "cohere-transcribe-2.0-Q4_K_M.gguf"),
  };
  model(files.q9, qwen("Qwen3.5 9B", 32, 4096, 4), 5_680_000_000);
  model(files.q9eyes, projector("Qwen3.5 9B vision"), 918_000_000);
  model(files.q27, qwen("Qwen3.8 27B", 64, 5120, 4), 14_400_000_000);
  model(files.small, qwen("Qwen3.5 4B", 32, 2560, 4), 2_740_000_000);
  model(
    files.gemma,
    {
      "general.architecture": "gemma4",
      "general.name": "Gemma 4 26B A4B",
      "gemma4.context_length": 131072,
      "gemma4.block_count": 30,
      "gemma4.embedding_length": 2816,
      "gemma4.attention.head_count": 16,
      "gemma4.attention.head_count_kv": 8,
      "gemma4.attention.key_length": 256,
      "gemma4.attention.sliding_window": 1024,
      "gemma4.attention.sliding_window_pattern": Array.from({ length: 30 }, (_, i) => (i + 1) % 6 !== 0),
      "tokenizer.chat_template": "{% if tools %}{{ tools }}{% endif %}",
    },
    16_200_000_000,
  );
  model(files.gemmaEyes, projector("Gemma 4 vision"), 1_190_000_000);
  model(
    files.gemmaDraft,
    { "general.architecture": "dflash", "general.name": "Gemma 4 26B A4B DFlash", "dflash.block_count": 5 },
    1_020_000_000,
  );
  model(
    files.speech,
    {
      "general.architecture": "cohere_v2",
      "general.name": "Cohere Transcribe 2.0",
      "general.languages": [
        "en",
        "fr",
        "de",
        "it",
        "es",
        "pt",
        "el",
        "nl",
        "pl",
        "zh",
        "ja",
        "ko",
        "vi",
        "ar",
      ],
      "stt.variant": "cohere-transcribe-2.0",
      "stt.capability.lang_detect": true,
    },
    1_404_711_296,
  );

  // a "llama.cpp checkout": its build/bin/llama-server is the stand-in
  const bin = join(home, "llama.cpp", "build", "bin");
  mkdirSync(bin, { recursive: true });
  const server = join(bin, "llama-server");
  copyFileSync(fileURLToPath(new URL("./sample-server.mjs", import.meta.url)), server);
  chmodSync(server, 0o755);
  const fit = join(bin, "llama-fit-params");
  copyFileSync(fileURLToPath(new URL("./sample-fit.mjs", import.meta.url)), fit);
  chmodSync(fit, 0o755);

  const run = (over: Partial<Run> & Pick<Run, "name" | "model">): Run => ({
    id: randomUUID(),
    mmproj: "",
    draft: "",
    loras: [],
    binary: "",
    options: { ctx: 32768 },
    extraArgs: "",
    env: {},
    onDemand: true,
    exclusive: false,
    clients: { pi: false, opencode: false },
    caps: { tools: true, reasoning: true },
    ...over,
  });
  const runs = [
    run({ name: "qwen3.5-9b", model: files.q9, mmproj: files.q9eyes, clients: { pi: true, opencode: true } }),
    run({
      name: "qwen3.5-9b-128k",
      model: files.q9,
      mmproj: files.q9eyes,
      options: { ctx: 131072, cacheK: "q8_0", cacheV: "q8_0" },
      clients: { pi: false, opencode: true },
    }),
    run({
      name: "qwen3.8-27b",
      model: files.q27,
      options: {
        ctx: 65536,
        cacheK: "q8_0",
        cacheV: "q8_0",
        device: "Vulkan0",
        mtp: "on",
        draftMax: 2,
        ngram: "ngram-mod",
        ngramMin: 12,
        ngramMax: 31,
        draftSampling: "probabilistic",
      },
      exclusive: true,
      clients: { pi: false, opencode: true },
    }),
    run({
      name: "gemma-4-26b",
      model: files.gemma,
      mmproj: files.gemmaEyes,
      draft: files.gemmaDraft,
      options: { ctx: 32768, ngram: "ngram-mod", draftMax: 7 },
      caps: { tools: true, reasoning: false },
    }),
    run({ name: "qwen3.5-4b", model: files.small, options: { ctx: 16384 }, onDemand: false }),
  ];
  const state = join(dir, "state");
  mkdirSync(state, { recursive: true });
  writeFileSync(join(state, "runs.json"), JSON.stringify(runs, null, 2));
  writeFileSync(
    join(state, "settings.json"),
    JSON.stringify(
      { binaries: [join(home, "llama.cpp")], gatewayPort: 9951, keepCardsAwake: true, diskCache: true },
      null,
      2,
    ),
  );
  // conversations kept on disk: files of a real size that take no room (sparse)
  mkdirSync(join(state, "conversations"), { recursive: true });
  for (const [i, mib] of [462, 652, 245].entries()) {
    const file = join(state, "conversations", `d593d4852cb61fb1-${String(i).repeat(32)}.cache`);
    writeFileSync(file, "");
    truncateSync(file, mib * 2 ** 20);
  }
  // pi and opencode, as if installed: llamatop writes its provider into their configs (in this home)
  mkdirSync(join(home, ".pi", "agent"), { recursive: true });
  mkdirSync(join(home, ".config", "opencode"), { recursive: true });
  return { home, state, bin, runs };
}

if (import.meta.main) {
  const dir = process.argv[2];
  if (!dir) {
    console.error("usage: node tools/sample.ts <dir>");
    process.exit(1);
  }
  const { home, state } = stage(dir);
  console.log(`HOME=${home} node tools/dev.ts --state=${state}`);
}
