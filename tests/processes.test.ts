import { expect, test } from "vite-plus/test";
import { join } from "node:path";
import { FAKE_SERVER, fakeModel, scratch } from "./_env.ts";
import { emptyPlacement, Processes, readLogLine, type Running } from "../src/processes.ts";
import type { Run } from "../src/runs.ts";

// llama-server's log (a Vulkan build, Qwen3.8 27B with MTP, November 2026): two answers at once, then one alone
const LOG = `0.08.152.292 W resolve_fused_ops: layer 3 is assigned to device Vulkan1 but Flash Attention over K/V rows is assigned to device CPU (usually due to missing support)
0.08.152.296 W resolve_fused_ops: Flash Attention over K/V rows not supported, set to disabled
0.09.458.968 I srv  server_run_i: model loaded
0.59.812.291 I slot print_timing: id  0 | task 0 | prompt eval time =   24985.78 ms /   905 tokens (   27.61 ms per token,    36.22 tokens per second)
0.59.812.294 I slot print_timing: id  0 | task 0 |        eval time =   25242.81 ms /    48 tokens (  537.08 ms per token,     1.86 tokens per second)
0.59.812.302 I slot print_timing: id  0 | task 0 | draft acceptance = 0.64583 (   31 accepted /    48 generated), mean len =  2.94
1.21.206.198 I slot print_timing: id  1 | task 44 | n_gen =    100, tg =  19.06 t/s, tg_3s =  19.25 t/s`;

const fresh = (): Pick<Running, "last" | "warnings" | "placement"> => ({
  last: null,
  warnings: { flashAttnOff: false, kvRowsOff: false },
  placement: emptyPlacement(),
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

test("log: where a running server put things, per buffer type (llama-server -lv 4, Qwen3.5 4B next to another model)", () => {
  const info = fresh();
  const log = `load_tensors: loading model tensors, this can take a while... (load_mode = mmap)
load_tensors: offloaded 29/33 layers to GPU
load_tensors:   CPU_Mapped model buffer size =   772.43 MiB
load_tensors:      Vulkan1 model buffer size =  2328.39 MiB
llama_kv_cache:        CPU KV buffer size =    16.00 MiB
llama_kv_cache:    Vulkan1 KV buffer size =   112.00 MiB
llama_memory_recurrent:    Vulkan1 RS buffer size =    43.97 MiB
sched_reserve:    Vulkan1 compute buffer size =    94.67 MiB
sched_reserve: Vulkan_Host compute buffer size =    30.13 MiB
load_hparams: model size:         876.00 MiB
alloc_compute_meta:    Vulkan1 compute buffer size =   12.50 MiB`;
  for (const line of log.split("\n")) readLogLine(`0.01.000.000 I ${line}`, info);
  expect(info.placement).toEqual({
    layers: { on: 29, of: 33 },
    model: { CPU_Mapped: 772.43, Vulkan1: 2328.39 },
    context: { CPU: 16, Vulkan1: 155.97 },
    compute: { Vulkan1: 107.17, Vulkan_Host: 30.13 },
    cache: {},
    vision: 876,
  });
  // a new load (--fit's trial, or a restart) starts afresh
  readLogLine("load_tensors: loading model tensors, this can take a while...", info);
  expect(info.placement.model).toEqual({});
});

test("log: a mixture of experts' expert cache on the card (--moe-cache-mib, Qwen4 35B-A3B on ROCm), apart from its context", () => {
  const info = fresh();
  const log = `load_tensors: loading model tensors, this can take a while... (load_mode = none)
load_tensors:        ROCm0 model buffer size =  8294.21 MiB
llama_kv_cache:        ROCm0 KV buffer size =   573.75 MiB
llama_moe_cache:      ROCm0 MoE cache size =  4096.00 MiB for 10956.25 MiB of host experts, 0% of the misses on the CPU
sched_reserve:      ROCm0 compute buffer size =  2355.02 MiB`;
  for (const line of log.split("\n")) readLogLine(`0.01.000.000 I ${line}`, info);
  expect(info.placement.cache).toEqual({ ROCm0: 4096 });
  expect(info.placement.context).toEqual({ ROCm0: 573.75 });
  // a new load starts afresh
  readLogLine("load_tensors: loading model tensors, this can take a while...", info);
  expect(info.placement.cache).toEqual({});
});

test("log: a drafter (-md) adds to the model it guesses for, and buffers said again count once (Muse Glimmer, DFlash)", () => {
  const info = fresh();
  const log = `srv    load_model: loading model '/m/Muse.gguf'
load_tensors: loading model tensors, this can take a while... (load_mode = none)
load_tensors: offloaded 53/53 layers to GPU
load_tensors:      Vulkan1 model buffer size = 12727.30 MiB
llama_kv_cache:    Vulkan1 KV buffer size =   221.00 MiB
sched_reserve:    Vulkan1 compute buffer size =   193.52 MiB
common_speculative_init_result: loading draft model '/m/dflash.gguf'
load_tensors: loading model tensors, this can take a while... (load_mode = none)
load_tensors: offloaded 6/6 layers to GPU
load_tensors:      Vulkan1 model buffer size =  1685.21 MiB
llama_kv_cache:    Vulkan1 KV buffer size =    26.56 MiB
sched_reserve:    Vulkan1 compute buffer size =   420.65 MiB
load_hparams: model size:         1960.04 MiB
sched_reserve:    Vulkan1 compute buffer size =   420.65 MiB
sched_reserve:    Vulkan1 compute buffer size =   420.65 MiB`;
  for (const line of log.split("\n")) readLogLine(`0.01.000.000 I ${line}`, info);
  expect(info.placement.layers).toEqual({ on: 53, of: 53 });
  expect(info.placement.model.Vulkan1).toBeCloseTo(12727.3 + 1685.21);
  expect(info.placement.context.Vulkan1).toBeCloseTo(221 + 26.56);
  expect(info.placement.compute.Vulkan1).toBeCloseTo(193.52 + 420.65);
  expect(info.placement.vision).toBe(1960.04);
});

test.skipIf(process.platform === "win32")(
  "a run started twice at once gets one server, and stopping everything stops it",
  async () => {
    const dir = scratch("start-twice");
    const model = join(dir, "a.gguf");
    fakeModel(model, { "general.name": "Model A", "llama.block_count": 5 });
    const run: Run = {
      id: "a",
      name: "a",
      model,
      mmproj: "",
      draft: "",
      loras: [],
      binary: "",
      options: { ctx: 8192 },
      extraArgs: "",
      env: {},
      onDemand: false,
      exclusive: false,
      clients: { pi: false, opencode: false },
      caps: { tools: false, reasoning: false },
    };
    const processes = new Processes(join(dir, "pids.json"), () => {});
    const [one, two] = await Promise.all([
      processes.start(run, FAKE_SERVER),
      processes.start(run, FAKE_SERVER),
    ]);
    expect(two.pid).toBe(one.pid);
    await processes.stopAll();
    expect(() => process.kill(one.pid, 0)).toThrow(); // gone
  },
);
