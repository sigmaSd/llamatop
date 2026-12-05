import { expect, test } from "vite-plus/test";
import {
  cleanEnv,
  cleanName,
  cleanOptions,
  commandLine,
  lazyMode,
  loadMode,
  mapped,
  nameFor,
  type Run,
  runArgs,
  splitArgs,
} from "../src/runs.ts";

const run = (over: Partial<Run> = {}): Run => ({
  id: "r1",
  name: "qwen-64k",
  model: "/m/Qwen.gguf",
  mmproj: "",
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
  // typed in the extra arguments: theirs, not added twice
  expect(args({ extraArgs: "--spec-type ngram-simple" }, { mtp: true }).match(/--spec-type/g)).toHaveLength(
    1,
  );
});

test("runs: the load mode, the form's or typed (the last said); a file not mapped has no table read from the disk", () => {
  expect([loadMode(run()), mapped(run()), lazyMode(run())]).toEqual(["auto", true, "auto"]);
  const none = run({ options: { loadMode: "none", lazy: "on" } });
  expect([loadMode(none), mapped(none), lazyMode(none)]).toEqual(["none", false, "off"]);
  expect(loadMode(run({ options: { loadMode: "none" }, extraArgs: "-lm mmap" }))).toBe("mmap");
  expect(mapped(run({ extraArgs: "--no-mmap" }))).toBe(false);
  expect(mapped(run({ options: { loadMode: "mmap+mlock" } }))).toBe(true);
});
