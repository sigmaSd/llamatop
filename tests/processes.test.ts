import { expect, test } from "vite-plus/test";
import { readLogLine, type Running } from "../src/processes.ts";

// llama-server's log (a Vulkan build, Qwen3.8 27B with MTP, November 2026): two answers at once, then one alone
const LOG = `0.08.152.292 W resolve_fused_ops: layer 3 is assigned to device Vulkan1 but Flash Attention over K/V rows is assigned to device CPU (usually due to missing support)
0.08.152.296 W resolve_fused_ops: Flash Attention over K/V rows not supported, set to disabled
0.09.458.968 I srv  server_run_i: model loaded
0.59.812.291 I slot print_timing: id  0 | task 0 | prompt eval time =   24985.78 ms /   905 tokens (   27.61 ms per token,    36.22 tokens per second)
0.59.812.294 I slot print_timing: id  0 | task 0 |        eval time =   25242.81 ms /    48 tokens (  537.08 ms per token,     1.86 tokens per second)
0.59.812.302 I slot print_timing: id  0 | task 0 | draft acceptance = 0.64583 (   31 accepted /    48 generated), mean len =  2.94
1.21.206.198 I slot print_timing: id  1 | task 44 | n_gen =    100, tg =  19.06 t/s, tg_3s =  19.25 t/s`;

const fresh = (): Pick<Running, "last" | "warnings"> => ({
  last: null,
  warnings: { flashAttnOff: false, kvRowsOff: false },
});

test("log: the last answer's speeds, MTP's kept guesses, one under way, and flash attention turned off", () => {
  const info = fresh();
  for (const line of LOG.split("\n")) readLogLine(line, info);
  // only the variant over K/V rows: flash attention itself is on
  expect(info.warnings).toEqual({ flashAttnOff: false, kvRowsOff: true });
  const off = fresh();
  readLogLine("0.05.842.347 W resolve_fused_ops: Flash Attention not supported, set to disabled", off);
  expect(off.warnings).toEqual({ flashAttnOff: true, kvRowsOff: false });
  // the last line: an answer under way, the finished one's figures kept
  expect(info.last).toEqual({ writing: 1.9, reading: 36.2, kept: 65, now: 19.1 });
  // it ends: its own figures, nothing under way
  readLogLine(
    "1.41.891.322 I slot print_timing: id  1 | task 44 | prompt eval time =   14960.11 ms /  1807 tokens (    8.28 ms per token,   120.79 tokens per second)",
    info,
  );
  readLogLine(
    "1.41.891.325 I slot print_timing: id  1 | task 44 |        eval time =   25879.29 ms /   536 tokens (   48.37 ms per token,    20.67 tokens per second)",
    info,
  );
  expect(info.last).toEqual({ writing: 20.7, reading: 120.8, kept: null, now: 0 });
  expect(readLogLine("0.00.574.548 I srv  init_listene: The UI is disabled", fresh())).toBe(false);
});

test("a server's launch: the same settings give the same key, any change another", async () => {
  const { launchKey } = await import("../src/processes.ts");
  const key = launchKey("/b/llama-server", ["-m", "/m.gguf", "-c", "4096"], { B: "2", A: "1" });
  expect(launchKey("/b/llama-server", ["-m", "/m.gguf", "-c", "4096"], { A: "1", B: "2" })).toBe(key);
  expect(launchKey("/b/llama-server", ["-m", "/m.gguf", "-c", "8192"], { A: "1", B: "2" })).not.toBe(key);
  expect(launchKey("/b/llama-server", ["-m", "/m.gguf", "-c", "4096"], { A: "1" })).not.toBe(key);
});
