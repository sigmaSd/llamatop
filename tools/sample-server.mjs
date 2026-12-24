#!/usr/bin/env node
// A stand-in llama-server for screenshots (tools/sample.ts): answers --version like a real build, writes a
// load log like one, says ready after a moment, and serves /metrics with plausible speeds. Loads nothing.

import { statSync } from "node:fs";
import { createServer } from "node:http";

const args = process.argv.slice(2);
if (args.includes("--help")) {
  console.log("--spec-type none,draft-simple,draft-mtp,ngram-simple   type of speculative decoding");
  console.log("-cdisk, --cache-disk PATH   directory of the disk prompt cache");
  process.exit(0);
}
if (args.includes("--list-devices")) {
  console.log("Available devices:");
  console.log("  Vulkan0: AMD Radeon RX 7600 XT (RADV NAVI33) (16368 MiB, 16312 MiB free)");
  console.log("  Vulkan1: AMD Radeon 780M Graphics (RADV PHOENIX) (15810 MiB, 14102 MiB free)");
  process.exit(0);
}
if (args.includes("--version")) {
  console.error("version: 1.1.0-dev (build 13020, commit 9a3f2c1)\nbuilt with GNU 15.2.1 for Linux x86_64");
  process.exit(0);
}
const arg = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : undefined;
};
const port = Number(arg("--port"));
const key = arg("--api-key");
const model = String(arg("-m") ?? "")
  .split("/")
  .pop();
const ctx = arg("-c") ?? "4096";
const started = Date.now();

// where it went, as llama-server -lv 4 says (llamatop's "Where it is"): the token table in RAM, the rest on the
// card up to 11.7 GB, any more in RAM too
const modelMiB = Math.round(statSync(String(arg("-m"))).size / 2 ** 20);
const onCard = Math.min(modelMiB - 400, 11980);
const ctxMiB = Math.round((Number(arg("-c") ?? 4096) / 1024) * 32);
const placement = [
  "load_tensors: loading model tensors, this can take a while... (load_mode = mmap)",
  `load_tensors: offloaded ${onCard < modelMiB - 400 ? 41 : 49}/49 layers to GPU`,
  `load_tensors:   CPU_Mapped model buffer size =  ${(modelMiB - onCard).toFixed(2)} MiB`,
  `load_tensors:      Vulkan0 model buffer size =  ${onCard.toFixed(2)} MiB`,
  `llama_kv_cache:    Vulkan0 KV buffer size =  ${ctxMiB.toFixed(2)} MiB`,
  "sched_reserve:    Vulkan0 compute buffer size =   612.00 MiB",
  "sched_reserve: Vulkan_Host compute buffer size =   84.00 MiB",
  ...(args.includes("--mmproj") ? ["load_hparams: model size:         876.00 MiB"] : []),
];
const log = [
  "ggml_vulkan: Found 1 Vulkan devices:",
  "ggml_vulkan: 0 = AMD Radeon RX 7600 XT (RADV NAVI33) (radv) | uma: 0 | fp16: 1 | bf16: 0 | warp size: 64",
  "build: 13020 (9a3f2c1) with GNU 15.2.1 for Linux x86_64",
  "system info: n_threads = 6, n_threads_batch = 6, total_threads = 12",
  `main: loading model`,
  `llama_model_loader: loaded meta data from ${model}`,
  "load_tensors: offloading output layer to GPU",
  ...placement,
  `llama_context: n_ctx         = ${ctx}`,
  "llama_context: flash_attn    = auto -> enabled",
  "llama_kv_cache: size = 1152.00 MiB, K (q8_0): 576.00 MiB, V (q8_0): 576.00 MiB",
  "main: model loaded",
  `main: server is listening on http://127.0.0.1:${port}`,
  "srv  update_slots: all slots are idle",
  "slot launch_slot_: id  0 | task 0 | processing task",
  "slot print_timing: id  0 | task 0 | prompt eval time =    1874.31 ms /  3912 tokens (    0.48 ms per token,  2087.17 tokens per second)",
  "slot print_timing: id  0 | task 0 |        eval time =   11023.66 ms /   412 tokens (   26.76 ms per token,    37.37 tokens per second)",
  "slot print_timing: id  0 | task 0 | draft acceptance = 0.90123 (  371 accepted /  412 generated), mean len =  3.71",
  "srv  update_slots: all slots are idle",
];
// SAMPLE_FA_OFF=1 (a run's environment): llama.cpp's warning when it turns flash attention off
if (process.env.SAMPLE_FA_OFF)
  log.splice(5, 0, "resolve_fused_ops: Flash Attention over K/V rows not supported, set to disabled");
log.forEach((line, i) => setTimeout(() => console.log(line), 40 * i));

createServer((req, res) => {
  if (req.headers.authorization !== `Bearer ${key}`) {
    res.writeHead(401);
    return res.end("{}");
  }
  if (req.url === "/health") {
    const ready = Date.now() - started > 600;
    res.writeHead(ready ? 200 : 503, { "content-type": "application/json" });
    return res.end(JSON.stringify({ status: ready ? "ok" : "loading model" }));
  }
  if (req.url === "/metrics") {
    res.writeHead(200);
    return res.end(
      "llamacpp:prompt_tokens_total 3912\nllamacpp:prompt_seconds_total 1.87431\n" +
        "llamacpp:tokens_predicted_total 412\nllamacpp:tokens_predicted_seconds_total 11.02366\n" +
        "llamacpp:requests_processing 0\n",
    );
  }
  // the speed test's requests (src/bench.ts): only llama.cpp's timings are read; made-up ones, by what's asked
  if (req.url === "/v1/chat/completions") {
    let body = "";
    req.on("data", (b) => (body += b));
    req.on("end", () => {
      const most = JSON.parse(body).max_tokens;
      const edit = most > 1000;
      const [words, tps] = edit ? [1012, 71.6] : [Math.min(most, 512), 58.3];
      const timings = {
        prompt_n: edit ? 1240 : 5310,
        prompt_ms: edit ? 1050 : 4490,
        predicted_n: words,
        predicted_ms: (words * 1000) / tps,
        draft_n: words / 2,
        draft_n_accepted: Math.round((words / 2) * (edit ? 0.94 : 0.71)),
      };
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.end(`data: ${JSON.stringify({ choices: [], timings })}\n\ndata: [DONE]\n\n`);
    });
    return;
  }
  res.writeHead(404);
  res.end("{}");
}).listen(port, "127.0.0.1");

process.on("SIGTERM", () => process.exit(0));
