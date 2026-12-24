import { expect, test } from "vite-plus/test";
import {
  CACHE_RAM_FLOOR,
  cacheRamDefault,
  cleanEnv,
  cleanName,
  cleanOptions,
  commandLine,
  lazyMode,
  loadMode,
  mapped,
  nameFor,
  ownCacheRam,
  picturesElsewhere,
  type Run,
  runArgs,
  splitArgs,
} from "../src/runs.ts";

const run = (over: Partial<Run> = {}): Run => ({
  id: "r1",
  name: "qwen-64k",
  model: "/m/Qwen.gguf",
  mmproj: "",
  draft: "",
  loras: [],
  binary: "",
  options: {},
  extraArgs: "",
  env: {},
  onDemand: true,
  exclusive: false,
  clients: { pi: false, opencode: false },
  caps: { tools: true, reasoning: true },
  ...over,
});

test("runs: only the options set are passed, in the form's order, then the extra arguments", () => {
  const r = run({
    mmproj: "/m/mmproj.gguf",
    options: { cacheV: "q8_0", ctx: 65536, flashAttn: "on", mlock: true, jinja: "off" },
    extraArgs: `--override-kv "tokenizer.ggml.add_bos_token=bool:false" -sm 'row'`,
  });
  expect(runArgs(r)).toEqual([
    "-m",
    "/m/Qwen.gguf",
    "--mmproj",
    "/m/mmproj.gguf",
    "-a",
    "qwen-64k",
    "-c",
    "65536",
    "-ctv",
    "q8_0",
    "--mlock",
    "-fa",
    "on",
    "--no-jinja",
    "--override-kv",
    "tokenizer.ggml.add_bos_token=bool:false",
    "-sm",
    "row",
  ]);
});

test("runs: the command shown can be pasted in a shell", () => {
  const r = run({
    env: { HIP_VISIBLE_DEVICES: "0" },
    options: { templateKwargs: '{"enable_thinking":false}' },
  });
  expect(commandLine(r, "/opt/llama.cpp/build/bin/llama-server")).toBe(
    `HIP_VISIBLE_DEVICES=0 /opt/llama.cpp/build/bin/llama-server -m /m/Qwen.gguf -a qwen-64k --chat-template-kwargs '{"enable_thinking":false}'`,
  );
});

test("runs: extra arguments split like a shell would, an open quote refused", () => {
  expect(splitArgs(`a "b c" 'd e' f\\ g ""`)).toEqual(["a", "b c", "d e", "f g", ""]);
  expect(() => splitArgs(`--x "open`)).toThrow(/not closed/);
});

test("runs: options checked as typed; unknown keys and empty values dropped", () => {
  expect(cleanOptions({ ctx: "4096", cacheK: "q4_0", nope: 1, temp: "", swaFull: true })).toEqual({
    ctx: 4096,
    cacheK: "q4_0",
    swaFull: true,
  });
  expect(() => cleanOptions({ ctx: "lots" })).toThrow(/not a number/);
  expect(() => cleanOptions({ cacheK: "q3" })).toThrow(/not one of/);
  expect(() => cleanEnv({ "BAD NAME": "x" })).toThrow(/not a variable name/);
});

test("runs: names are ids clients can send; a new run's name is free", () => {
  expect(cleanName(" Qwen 3.8 (27B) ")).toBe("Qwen-3.8-27B");
  expect(nameFor("/m/Big-Q8_0-00001-of-00002.gguf", new Set(["Big-Q8_0"]))).toBe("Big-Q8_0-2");
});

test("runs: guessing ahead (MTP) is on by itself when the model and build can, and as the option says", () => {
  const args = (over: Partial<Run>, can: { mtp?: boolean }) => runArgs(run(over), can).join(" ");
  expect(args({}, { mtp: true })).toContain("--spec-type draft-mtp");
  expect(args({}, { mtp: false })).not.toContain("--spec-type");
  expect(args({ options: { mtp: "off" } }, { mtp: true })).toContain("--spec-type none");
  expect(args({ options: { mtp: "on" } }, {})).toContain("--spec-type draft-mtp");
  // guesses from repeats: beside MTP in the same --spec-type, or alone
  expect(args({ options: { ngram: "ngram-mod" } }, { mtp: true })).toContain(
    "--spec-type draft-mtp,ngram-mod",
  );
  expect(args({ options: { mtp: "off", ngram: "ngram-mod" } }, { mtp: true })).toContain(
    "--spec-type ngram-mod",
  );
  expect(args({ options: { ngram: "ngram-mod" } }, {}).match(/--spec-type/g)).toHaveLength(1);
  // how long a guess is: ngram-mod's flags, passed when it's the one that guesses, picked or typed
  const lengths = { ngramMin: 12, ngramMax: 31 };
  const flags = "--spec-ngram-mod-n-min 12 --spec-ngram-mod-n-max 31";
  expect(args({ options: { ngram: "ngram-mod", ...lengths } }, {})).toContain(flags);
  expect(args({ options: { ngram: "ngram-simple", ...lengths } }, {})).not.toContain("ngram-mod");
  expect(args({ options: lengths }, {})).not.toContain("ngram-mod");
  expect(args({ options: lengths, extraArgs: "--spec-type draft-mtp,ngram-mod" }, {})).toContain(flags);
  expect(
    args({ options: { ngram: "ngram-mod", ...lengths }, extraArgs: "--spec-type ngram-simple" }, {}),
  ).not.toContain("--spec-ngram-mod");
  // typed in the extra arguments: theirs, not added twice
  expect(args({ extraArgs: "--spec-type ngram-simple" }, { mtp: true }).match(/--spec-type/g)).toHaveLength(
    1,
  );
});

test("runs: a draft model guesses in place of MTP, with its own type and the model's context precision", () => {
  const args = (over: Partial<Run>, can: { mtp?: boolean; draft?: string }) =>
    runArgs(run(over), can).join(" ");
  const draft = "/m/dflash-Qwen-Q4_K_M.gguf";
  const both = args(
    { draft, options: { cacheK: "q8_0", cacheV: "q8_0", ngram: "ngram-mod" } },
    { mtp: true, draft: "draft-dflash" },
  );
  expect(both).toContain(`-md ${draft}`);
  expect(both).toContain("-ctkd q8_0 -ctvd q8_0");
  // MTP left at auto stays off beside a draft
  expect(both).toContain("--spec-type draft-dflash,ngram-mod");
  // a draft whose type llamatop doesn't know: llama.cpp's DFlash driver, which reads the draft's head
  expect(args({ draft }, {})).toContain("--spec-type draft-dflash");
  // the draft's context typed in the extra arguments: theirs
  expect(
    args({ draft, options: { cacheK: "q8_0" }, extraArgs: "-ctkd f16" }, {}).match(/-ctkd/g),
  ).toHaveLength(1);
  expect(args({}, { mtp: true })).not.toContain("-md");
  // MTP's context too: llama.cpp gives it the draft's precision
  expect(args({ options: { cacheK: "q8_0", cacheV: "q8_0" } }, { mtp: true })).toContain(
    "-ctkd q8_0 -ctvd q8_0",
  );
  expect(args({ options: { cacheK: "q8_0", mtp: "off" } }, { mtp: true })).not.toContain("-ctkd");
});

test("runs: pictures read off the model's cards: on the processor, or a card its list leaves out", () => {
  const off = (options: Run["options"], extraArgs = "") => picturesElsewhere(run({ options, extraArgs }));
  expect(off({})).toBe(false);
  expect(off({ mmprojDevice: "none" })).toBe(true);
  expect(off({}, "--no-mmproj-offload")).toBe(true);
  expect(off({ device: "Vulkan1", mmprojDevice: "Vulkan0" })).toBe(true);
  expect(off({ device: "Vulkan0,Vulkan1", mmprojDevice: "Vulkan0" })).toBe(false);
  // no list of cards: llama.cpp may use them all
  expect(off({ mmprojDevice: "Vulkan0" })).toBe(false);
});

test("runs: the cards and how guesses are picked are plain flags", () => {
  const args = runArgs(
    run({ options: { device: "Vulkan1", mmprojDevice: "Vulkan0", draftSampling: "probabilistic" } }),
  ).join(" ");
  expect(args).toContain("-dev Vulkan1");
  expect(args).toContain("-mmdev Vulkan0");
  expect(args).toContain("--spec-draft-sampling probabilistic");
});

test("runs: the load mode, the form's or typed (the last said); a file not mapped has no table read from the disk", () => {
  expect([loadMode(run()), mapped(run()), lazyMode(run())]).toEqual(["auto", true, "auto"]);
  const none = run({ options: { loadMode: "none", lazy: "on" } });
  expect([loadMode(none), mapped(none), lazyMode(none)]).toEqual(["none", false, "off"]);
  expect(loadMode(run({ options: { loadMode: "none" }, extraArgs: "-lm mmap" }))).toBe("mmap");
  expect(mapped(run({ extraArgs: "--no-mmap" }))).toBe(false);
  expect(mapped(run({ options: { loadMode: "mmap+mlock" } }))).toBe(true);
});

test("runs: saved conversations get what the computer's memory leaves once the run is in it", () => {
  const ram = 30807; // MiB: a 32 GB computer
  // Qwen4 35B-A3B IQ4_XS on a 16 GB card, as measured: 12.4 GB of experts and the 11 GB n-gram table in the
  // computer's memory, and its compute buffer there (145 MiB, as llama-fit-params gives it)
  const qwen4 = 12698 + 11264 + 145;
  expect(cacheRamDefault(ram, qwen4)).toBe(1580);
  // a 4B model on the card (tests/fit.test.ts: its token table and a compute buffer left in the computer's memory)
  expect(cacheRamDefault(ram, 497 + 276)).toBe(8192);
  // a tight computer: a little left gets the least, none left turns the cache off
  expect(cacheRamDefault(16000, 10700)).toBe(CACHE_RAM_FLOOR);
  expect(cacheRamDefault(16000, 12000)).toBe(0);
  expect(cacheRamDefault(8192, 0)).toBe(3072);
});

test("runs: the figure worked out is passed unless the run sets its own, in the form or typed", () => {
  const args = (over: Partial<Run>) => runArgs(run(over), { cacheRam: 1580 }).join(" ");
  expect(args({})).toContain("--cache-ram 1580");
  expect(runArgs(run()).join(" ")).not.toContain("--cache-ram");
  // their own value, 0 (none) included
  expect(args({ options: { cacheRam: 4096 } })).toContain("--cache-ram 4096");
  expect(args({ options: { cacheRam: 0 } }).match(/--cache-ram \S+/g)).toEqual(["--cache-ram 0"]);
  expect(args({ extraArgs: "-cram -1" })).not.toContain("--cache-ram");
  expect(args({ extraArgs: "--cache-ram 2048" }).match(/--cache-ram/g)).toHaveLength(1);
  expect([ownCacheRam(run()), ownCacheRam(run({ options: { cacheRam: 0 } }))]).toEqual([false, true]);
  // a run saved before the option: none of its own, so it gets the figure
  expect(cleanOptions({ cacheRam: "" })).toEqual({});
  expect(cleanOptions({ cacheRam: "0" })).toEqual({ cacheRam: 0 });
});

test("runs: conversations on disk go in Settings' folder, unless the run has its own or keeps none in memory", () => {
  const disk = { dir: "/state/conversations", mib: 4096 };
  const args = (over: Partial<Run>, can = {}) =>
    runArgs(run(over), { disk, cacheRam: 1580, ...can }).join(" ");
  expect(args({})).toMatch(
    /--cache-ram 1580 --cache-disk \/state\/conversations --cache-disk-max-size 4096$/,
  );
  expect(runArgs(run(), { cacheRam: 1580 }).join(" ")).not.toContain("--cache-disk");
  expect(args({ extraArgs: "-cdisk /mine" })).not.toContain("--cache-disk");
  expect(args({ extraArgs: "--cache-disk /mine" }).match(/--cache-disk \S+/g)).toEqual([
    "--cache-disk /mine",
  ]);
  // llama.cpp ignores it without the memory cache, with a warning
  expect(args({}, { cacheRam: 0 })).not.toContain("--cache-disk");
  expect(args({ options: { cacheRam: 0 } })).not.toContain("--cache-disk");
  expect(args({ extraArgs: "-cram 0" })).not.toContain("--cache-disk");
  expect(args({ options: { cacheRam: 0 }, extraArgs: "-cram 512" })).toContain("--cache-disk /state");
});
