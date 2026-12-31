#!/usr/bin/env node
// A stand-in for llama-server in the tests: takes the flags llamatop passes (--port, --api-key, -a), says
// "loading" (503 on /health) for a moment, then answers /v1/chat/completions with the alias it was given and
// the arguments it got — streamed as server-sent events when asked. FAKE_FAIL=1 makes it quit while loading;
// FAKE_SAVES=6000 makes it take that long to stop, then leave a conversation in its --cache-disk folder.

import { writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { join } from "node:path";

const args = process.argv.slice(2);
if (args.includes("--help")) {
  console.log("--spec-type none,ngram-simple   type of speculative decoding"); // no draft-mtp: this build can't
  console.log("--tts-voice VOICE   voice for audio generation");
  console.log("-cdisk, --cache-disk PATH   directory of the disk prompt cache");
  process.exit(0);
}
if (args.includes("--list-devices")) {
  console.log("Available devices:\n  Vulkan0: Fake GPU (16384 MiB, 16000 MiB free)");
  process.exit(0);
}
if (args.includes("--version")) {
  console.error("version: 9.9.9-fake (build 4242, commit abcdef1)\nbuilt with a test for testing");
  process.exit(0);
}
const arg = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : undefined;
};
const port = Number(arg("--port"));
const key = arg("--api-key");
const alias = arg("-a");
const started = Date.now();
let processing = 0; // the requests under way, for /metrics
console.log(`fake llama-server for ${alias} on ${port}`);
if (arg("-t") === "666") {
  console.error("error: this computer can't have that many threads (fake)"); // a setting that doesn't work
  process.exit(1);
}
if (process.env.FAKE_FAIL) {
  setTimeout(() => {
    console.error("error: failed to load model (fake)");
    process.exit(1);
  }, 100);
}

createServer((req, res) => {
  if (req.headers.authorization !== `Bearer ${key}`) {
    res.writeHead(401);
    return res.end("{}");
  }
  if (req.url === "/health") {
    const ready = Date.now() - started > 300;
    res.writeHead(ready ? 200 : 503, { "content-type": "application/json" });
    return res.end(JSON.stringify({ status: ready ? "ok" : "loading model" }));
  }
  if (req.url === "/metrics") {
    res.writeHead(200);
    // as llama-server build 12823 writes them (the per-interval *_tokens_seconds are 0 between requests)
    return res.end(
      "# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.\n" +
        "llamacpp:prompt_tokens_total 17110\nllamacpp:prompt_seconds_total 12.3643\n" +
        "llamacpp:tokens_predicted_total 573\nllamacpp:tokens_predicted_seconds_total 19.384\n" +
        "llamacpp:prompt_tokens_seconds 0\nllamacpp:predicted_tokens_seconds 0\n" +
        `llamacpp:requests_processing ${processing}\n`,
    );
  }
  processing++;
  res.on("close", () => processing--);
  let body = "";
  req.on("data", (c) => (body += c));
  req.on("end", () => {
    const json = body ? JSON.parse(body) : {};
    if (req.url === "/v1/audio/speech") {
      res.writeHead(200, { "content-type": "audio/wav" });
      return res.end(JSON.stringify({ pid: process.pid, args, input: json.input }));
    }
    const answer = {
      model: alias,
      args,
      env: process.env.FAKE_TAG ?? "",
      got: json.messages?.[0]?.content ?? "",
    };
    // the speed test's requests (src/bench.ts): progress, words, then llama.cpp's timings in the last event
    if (json.return_progress) {
      const words = Math.min(json.max_tokens, 400);
      const event = (o) => res.write(`data: ${JSON.stringify(o)}\n\n`);
      res.writeHead(200, { "content-type": "text/event-stream" });
      event({ prompt_progress: { total: 5000, processed: 2000 } });
      setTimeout(
        () => {
          event({ choices: [{ delta: { content: "word" } }] });
          event({
            choices: [{ delta: {}, finish_reason: "stop" }],
            timings: {
              prompt_n: 5000,
              prompt_ms: 10_000,
              predicted_n: words,
              predicted_ms: words * (arg("-ub") === "1024" ? 12.5 : 25), // a setting that helps
              ...(args.includes("--spec-type") ? { draft_n: 200, draft_n_accepted: 120 } : {}),
            },
          });
          res.end("data: [DONE]\n\n");
        },
        Number(process.env.FAKE_SLOW ?? 5),
      );
      return;
    }
    if (json.stream) {
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.write(`data: ${JSON.stringify({ part: 1, ...answer })}\n\n`);
      setTimeout(() => {
        res.write(`data: ${JSON.stringify({ part: 2 })}\n\n`);
        res.end("data: [DONE]\n\n");
      }, 50);
    } else {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify(answer));
    }
  });
}).listen(port, "127.0.0.1");

process.on("SIGTERM", () => {
  if (!process.env.FAKE_SAVES) process.exit(0);
  setTimeout(() => {
    writeFileSync(join(arg("--cache-disk"), "0123456789abcdef-0123456789abcdef.cache"), "x".repeat(2048));
    process.exit(0);
  }, Number(process.env.FAKE_SAVES));
});
