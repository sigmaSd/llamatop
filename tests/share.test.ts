import { execFileSync } from "node:child_process";
import { appendFileSync, copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { join } from "node:path";
import { expect, test } from "vite-plus/test";
import { FAKE_SERVER, fakeModel, scratch } from "./_env.ts";
import { measure, median, TEST, thinkingOff } from "../src/bench.ts";
import { readStat, watchGaps, watchProcesses } from "../src/busy.ts";
import { BENCHES } from "../src/benches.ts";
import { checkRecord, type SharedRun, SITE } from "../src/record.ts";
import { Core, UserError } from "../src/core.ts";
import { type Run, runArgs } from "../src/runs.ts";
import {
  buildRepo,
  buildTag,
  byUse,
  fingerprint,
  hubRepo,
  inLlamaCpp,
  runtimeOf,
  sendUrl,
  sharedId,
  sortArgs,
  toRun,
  visionApart,
} from "../src/share.ts";

// Windows can't start the stand-in llama-server, a Node script, as a program (tests/gateway.test.ts)
const spawns = test.skipIf(process.platform === "win32");

const RECORD: SharedRun = {
  v: 1,
  test: 1,
  app: "0.1.21",
  at: "2026-12-21",
  model: {
    file: "Fake-Q4_K_M.gguf",
    size: 100,
    hash: "0123456789abcdef",
    title: "Fake",
    quant: "Q4_K_M",
    arch: "llama",
  },
  loras: [],
  flags: {
    "-c": "32768",
    "-ngl": "99",
    "--fit": "off",
    "-ctk": "q8_0",
    "--spec-type": "draft-mtp,ngram-mod",
  },
  env: { GGML_VK_RM_KQ: "4" },
  vision: false,
  leftOut: [],
  context: 32768,
  build: { number: 4242, commit: "abcdef1", backend: "Vulkan" },
  computer: { cards: [{ name: "Fake GPU", mib: 16384 }], cpu: "A processor", ramGB: 32, os: "Linux 7.3 x64" },
  memory: { card: 12000, host: 500 },
  results: {
    read: { tokens: 5000, tps: 500 },
    write: { tokens: 400, tps: 40, kept: 60 },
    edit: { tokens: 900, tps: 80.5, kept: null },
  },
};

test("sharing: only known tuning flags with values they take; paths, keys and names of cards stay here", () => {
  const s = sortArgs(
    [
      ..."-m /home/me/m.gguf -a mine --ctx-size 4096 -c 8192 -dev Vulkan1 --mlock --temp 0.5 -ts 3,1".split(
        " ",
      ),
      ..."-md /home/me/draft.gguf --lora /home/me/l.gguf --spec-draft-ngl 99 --ple /home/me/t.gguf".split(
        " ",
      ),
      ..."--api-key secret --rpc 10.0.0.2:50052 -ctk /etc/passwd --spec-draft-p-min 0.8".split(" "),
    ],
    {
      GGML_VK_RM_KQ: "4",
      GGML_VK_VISIBLE_DEVICES: "1", // which card: the record says it its own way, as for -dev
      LLAMA_API_KEY: "secret",
      LLAMA_MTP_DRAFT_VOCAB: "/home/me/vocab.txt",
      GGML_VK_NAME: "me",
    },
  );
  // the last one said, under its usual name
  expect(s.flags).toEqual({
    "-c": "8192",
    "--mlock": "",
    "-ts": "3,1",
    "-ngld": "99",
    "--spec-draft-p-min": "0.8",
  });
  expect(s.env).toEqual({ GGML_VK_RM_KQ: "4" });
  expect(s.draft).toBe("/home/me/draft.gguf");
  expect(s.loras).toEqual(["/home/me/l.gguf"]);
  expect(s.leftOut.sort()).toEqual(
    ["--ple", "--rpc", "-ctk", "GGML_VK_NAME", "LLAMA_API_KEY", "LLAMA_MTP_DRAFT_VOCAB"].sort(),
  );
  expect(JSON.stringify([s.flags, s.env, s.leftOut])).not.toMatch(/\/home|secret|passwd|10\.0/);
});

test("a record: kept as it is when right; refused with the reason when anything in it isn't", () => {
  expect(checkRecord(structuredClone(RECORD))).toEqual(RECORD);
  const wrong = (change: (r: Record<string, any>) => void) => {
    const r = structuredClone(RECORD) as Record<string, any>;
    change(r);
    return () => checkRecord(r);
  };
  expect(wrong((r) => (r.flags["--host"] = "0.0.0.0"))).toThrow("--host is not a flag that's shared");
  expect(wrong((r) => (r.flags["-c"] = "1; rm -rf"))).toThrow("-c doesn't take");
  expect(wrong((r) => (r.flags = JSON.parse('{"__proto__":"x"}')))).toThrow("not a flag that's shared");
  expect(wrong((r) => (r.flags["constructor"] = "x"))).toThrow("not a flag that's shared");
  expect(wrong((r) => (r.env.LD_PRELOAD = "1"))).toThrow("LD_PRELOAD");
  expect(wrong((r) => (r.model.file = "../../x.gguf"))).toThrow("without its folder");
  expect(wrong((r) => (r.model.title = "<img src=x>"))).toThrow("plain text");
  expect(wrong((r) => (r.model.repo = "../x"))).toThrow("owner/name");
  expect(wrong((r) => (r.results.write.tps = 1e9))).toThrow("not between");
  expect(wrong((r) => (r.note = "hello"))).toThrow('"note" has no place');
  expect(wrong((r) => delete r.computer)).toThrow("computer: missing");
  expect(wrong((r) => (r.at = "2026-13-45"))).toThrow("not a day");
  expect(wrong((r) => (r.build.tag = "v1 <b>"))).toThrow("build.tag");
  expect(wrong((r) => (r.busy = 101))).toThrow("not between");
  // what makes it possible to do again, when it's known
  const full = structuredClone(RECORD);
  Object.assign(full.build, { repo: "someone/valinor", tag: "v1.1.1", runtime: "ROCm 10.2.0" });
  full.busy = 3;
  full.flags["--moe-cache"] = "off";
  expect(checkRecord(structuredClone(full))).toEqual(full);
  expect(() => checkRecord("text")).toThrow("the record: missing");
});

test("a shared run used here: its flags are the run's options, what the form lacks extra arguments", () => {
  const got = toRun(RECORD);
  expect(got.options).toEqual({
    ctx: 32768,
    ngl: "99",
    fit: "off",
    cacheK: "q8_0",
    mtp: "on",
    ngram: "ngram-mod",
  });
  expect(got.extraArgs).toBe("");
  expect(got.env).toEqual({ GGML_VK_RM_KQ: "4" });
  // a draft model: the run's draft, its type said by its file; what the form lacks, extra arguments
  const other = {
    ...RECORD,
    flags: {
      "-ctk": "q8_0",
      "-ctkd": "q8_0",
      "--spec-type": "draft-dflash2,ngram-mod",
      "-ngld": "99",
      "-kvu": "",
    },
  };
  const drafted = toRun(other, { draft: "/my models/d.gguf" });
  expect(drafted.draft).toBe("/my models/d.gguf");
  expect(drafted.options).toMatchObject({ mtp: "off", ngram: "ngram-mod" });
  expect(drafted.extraArgs).toBe("-ngld 99 -kvu");
  // without the draft file, its type stays as it was
  expect(toRun(other).extraArgs).toBe("--spec-type draft-dflash2,ngram-mod -ngld 99 -kvu");
  // the guess lengths have their fields
  const short = { "--spec-ngram-mod-n-min": "12", "--spec-ngram-mod-n-max": "31" };
  const shorter = toRun({ ...RECORD, flags: { ...RECORD.flags, ...short } });
  expect(shorter.options).toMatchObject({ ngram: "ngram-mod", ngramMin: 12, ngramMax: 31 });
  expect(shorter.extraArgs).toBe("");
  // the draft's context as precise as the model's: the run's own, not an extra argument
  expect(toRun({ ...RECORD, flags: { "-ctk": "q8_0", "-ctkd": "f16" } }).extraArgs).toBe("-ctkd f16");
  // a smaller card: llama.cpp decides what fits
  expect(toRun(RECORD, {}, true).options).not.toHaveProperty("ngl");
  expect(toRun(RECORD, {}, true).options).not.toHaveProperty("fit");
  // it didn't guess ahead: nor does this one
  expect(toRun({ ...RECORD, flags: {} }).options).toEqual({ mtp: "off" });
  // there and back
  const run = { ...got, model: "/m.gguf", mmproj: "", name: "x" } as unknown as Run;
  // (with MTP's context as precise as the model's)
  expect(sortArgs(runArgs(run)).flags).toEqual({ ...RECORD.flags, "-ctkd": "q8_0" });
});

test("the address that sends a run: the GitHub form filled in, or empty when the record is too long for it", () => {
  const { url, full } = sendUrl(RECORD, 7500);
  expect(full).toBe(true);
  const q = new URL(url).searchParams;
  expect(q.get("template")).toBe("run.yml");
  expect(q.get("title")).toBe("Run: Fake-Q4_K_M on Fake GPU");
  expect(checkRecord(JSON.parse(q.get("record")!))).toEqual(RECORD);
  const short = sendUrl(RECORD, 2000);
  expect(short.full).toBe(url.length <= 2000);
  expect(sendUrl(RECORD, 500)).toEqual({ url: expect.not.stringContaining("record="), full: false });
});

test("what's pasted to use a shared run: its page, its file or its id; no other site", () => {
  expect(sharedId(` ${SITE}#run=0123456789ab `)).toBe("0123456789ab");
  expect(sharedId(`${SITE}runs/0123456789ab.json`)).toBe("0123456789ab");
  expect(sharedId("0123456789ab")).toBe("0123456789ab");
  expect(sharedId("https://evil.example/#run=0123456789ab")).toBeNull();
  expect(sharedId(`${SITE}#run=../../x`)).toBeNull();
});

test("a file's fingerprint: the same for a copy, another for a change; its Hugging Face repository from its path", async () => {
  const dir = scratch("fingerprint");
  const a = fakeModel(join(dir, "a.gguf"));
  copyFileSync(a, join(dir, "b.gguf"));
  expect(await fingerprint(join(dir, "b.gguf"))).toBe(await fingerprint(a));
  appendFileSync(join(dir, "b.gguf"), "x");
  expect(await fingerprint(join(dir, "b.gguf"))).not.toBe(await fingerprint(a));
  expect(hubRepo("/h/.cache/huggingface/hub/models--IFM--K2-Horizon-7B-GGUF/snapshots/7a/K2.gguf")).toBe(
    "IFM/K2-Horizon-7B-GGUF",
  );
  expect(hubRepo("/h/models/K2.gguf")).toBeUndefined();
});

test("a vision model on a card of its own: said without the card's name here, and put on this computer's other card", () => {
  const s = sortArgs(["-dev", "Vulkan1", "-mmdev", "Vulkan0", "-devd", "Vulkan0"]);
  expect(s.visionOn).toBe("Vulkan0");
  expect(s.leftOut).toEqual(["-devd"]);

  const igpu = { name: "Vulkan0", label: "AMD Radeon 760M Graphics (RADV PHOENIX)", mib: 32000 };
  const card = { name: "Vulkan1", label: "AMD Radeon RX 7600 XT (RADV NAVI33)", mib: 16368 };
  const arc = { name: "SYCL0", label: "Intel(R) Arc(TM) A770 Graphics", mib: 15473 };
  const uhd = { name: "SYCL1", label: "Intel(R) UHD Graphics 770", mib: 30000 };
  expect(byUse([igpu, card])[0]).toBe(card);
  expect(byUse([uhd, arc])[0]).toBe(arc);
  expect(visionApart([igpu, card])).toBe("Vulkan0");
  expect(visionApart([card])).toBe("none");
  expect(visionApart([])).toBe("none");
});

test("the test: one conversation about the code, read once; then two files; nothing is asked twice", async () => {
  const asked: string[] = [];
  const questions: string[] = [];
  const talks: { messages: { role: string; content: string }[]; cached: boolean }[] = [];
  const server = createServer(async (req, res) => {
    let body = "";
    for await (const part of req) body += part;
    const { messages, max_tokens, cache_prompt } = JSON.parse(body);
    const file = max_tokens > 1000;
    if (file) asked.push(JSON.stringify(messages));
    else questions.push(JSON.stringify(messages));
    if (!file) talks.push({ messages, cached: cache_prompt });
    // the second file: three times the words, in the same time
    const timings = {
      // a follow-up reads only what's new, slower: it doesn't count
      prompt_n: cache_prompt ? 40 : 1000,
      prompt_ms: 1000,
      predicted_n: file ? 300 * (asked.length * 2 - 1) : 100,
      // the first answer's slower: a third one is asked, and the middle one counts
      predicted_ms: file ? 4000 : questions.length === 2 ? 4000 : 2000,
      draft_n: 200,
      draft_n_accepted: file ? 100 * asked.length : 50,
    };
    const delta = (d: object) => `data: ${JSON.stringify({ choices: [{ delta: d }] })}\n\n`;
    // the second answer is all thinking
    const words =
      questions.length === 3 ? { reasoning_content: "Hmm" } : { content: `Answer ${questions.length}` };
    res.end(
      `${delta({ role: "assistant", content: null })}${delta(words)}data: ${JSON.stringify({ choices: [], timings })}\n\n`,
    );
  });
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  try {
    const results = await measure({ port: (server.address() as AddressInfo).port, key: "k" });
    expect(asked.length).toBe(2);
    expect(new Set(asked).size).toBe(2);
    expect(questions.length).toBe(4); // "Say hi." first
    expect(new Set(questions).size).toBe(4);
    expect(talks.map((t) => t.cached)).toEqual([false, false, true, true]);
    expect(talks[3].messages.map((m) => m.role)).toEqual([
      "system",
      "user",
      "assistant",
      "user",
      "assistant",
      "user",
    ]);
    expect(talks[3].messages.filter((m) => m.role === "assistant").map((m) => m.content)).toEqual([
      "Answer 2",
      "Hmm",
    ]);
    expect(results).toEqual({
      read: { tokens: 1000, tps: 1000 },
      write: { tokens: 100, tps: 50, kept: 25 },
      edit: { tokens: 600, tps: 150, kept: 75 },
    });
  } finally {
    server.close();
  }
});

test("a build's repository: the remote that has its commit, llama.cpp's own first, none for a commit of one's own", async () => {
  const dir = scratch("checkout");
  const git = (...args: string[]) =>
    execFileSync("git", ["-C", dir, "-c", "user.name=t", "-c", "user.email=t@t", ...args], {
      encoding: "utf8",
    }).trim();
  const commit = () => {
    git("commit", "-q", "--allow-empty", "--no-verify", "-m", "x");
    return git("rev-parse", "HEAD");
  };
  git("init", "-q");
  git("remote", "add", "origin", "https://github.com/someone/llama.cpp.git");
  git("remote", "add", "up", "git@github.com:ggml-org/llama.cpp.git");
  git("remote", "add", "mine", "https://git.example/me/llama.cpp.git");
  const upstream = commit();
  for (const r of ["up/master", "origin/fast"]) git("update-ref", `refs/remotes/${r}`, upstream);
  const forked = commit();
  git("update-ref", "refs/remotes/origin/fast", forked);
  git("update-ref", "refs/remotes/mine/x", forked);
  const own = commit();
  const server = join(dir, "llama-server");
  writeFileSync(server, "");
  expect(await buildRepo(server, upstream.slice(0, 9))).toBe("ggml-org/llama.cpp");
  expect(await buildRepo(server, forked.slice(0, 9))).toBe("someone/llama.cpp");
  expect(await buildRepo(server, own.slice(0, 9))).toBeUndefined();
  expect(await buildRepo(server, "")).toBeUndefined();
  // a fork that goes by another name is one by its files; another project isn't
  git("remote", "add", "valinor", "https://github.com/someone/valinor.git");
  git("update-ref", "refs/remotes/valinor/main", own);
  expect(await buildRepo(server, own.slice(0, 9))).toBeUndefined();
  mkdirSync(join(dir, "include"));
  writeFileSync(join(dir, "include", "llama.h"), "");
  git("add", "include/llama.h");
  const named = commit();
  git("update-ref", "refs/remotes/valinor/main", named);
  expect(await buildRepo(server, named.slice(0, 9))).toBe("someone/valinor");
  // a checkout of one tag: no branch has it, the repository's tags do
  git("update-ref", "-d", "refs/remotes/valinor/main");
  const tags = async (repo: string) => (repo === "someone/valinor" ? `${named}\trefs/tags/v1` : "");
  expect(await buildRepo(server, named.slice(0, 9), tags)).toBeUndefined(); // not a tag here: nothing's asked
  git("tag", "v1", named);
  expect(await buildRepo(server, named.slice(0, 9), tags)).toBe("someone/valinor");
  expect(await buildRepo(server, named.slice(0, 9), async () => "")).toBeUndefined(); // the tag is only here
});

test("a build's tag: the one its repository has for that commit, a version's first", async () => {
  const [one, two] = ["a".repeat(40), "b".repeat(40)];
  const list = async () =>
    [
      `${one}\trefs/tags/nightly`,
      `${one}\trefs/tags/v1.1.1`,
      `${"c".repeat(40)}\trefs/tags/v2`,
      `${two}\trefs/tags/v2^{}`,
      `${"d".repeat(40)}\trefs/tags/$(x)`,
    ].join("\n");
  expect(await buildTag("a/b", one.slice(0, 7), list)).toBe("v1.1.1");
  expect(await buildTag("a/b", two.slice(0, 9), list)).toBe("v2");
  expect(await buildTag("a/b", "ddddddd", list)).toBeUndefined();
  expect(await buildTag("a/b", "eeeeeee", list)).toBeUndefined();
  expect(await buildTag("a/b", "", list)).toBeUndefined();
  expect(await buildTag("a/b", one, async () => "")).toBeUndefined(); // GitHub can't be reached
});

test("a build in no checkout is llama.cpp's own only when its commit is in master there", async () => {
  const says = (status: string, code = 200) =>
    (async () => new Response(JSON.stringify({ status }), { status: code })) as unknown as typeof fetch;
  expect(await inLlamaCpp("d2413cefa", says("behind"))).toBe(true);
  expect(await inLlamaCpp("d2413cefa", says("identical"))).toBe(true);
  expect(await inLlamaCpp("d2413cefa", says("diverged"))).toBe(false); // a fork's
  expect(await inLlamaCpp("d2413cefa", says("", 404))).toBe(false);
  expect(await inLlamaCpp("../x", says("behind"))).toBe(false);
  const down = (async () => {
    throw new Error("offline");
  }) as unknown as typeof fetch;
  expect(await inLlamaCpp("d2413cefa", down)).toBe(false);
});

// read from /proc: Linux only
test.skipIf(process.platform === "win32")(
  "the ROCm a server uses: its own version file, else its HIP library's; none on another backend",
  async () => {
    const dir = scratch("rocm");
    mkdirSync(join(dir, ".info"));
    mkdirSync(join(dir, "lib"));
    const maps = join(dir, "maps");
    writeFileSync(maps, `7f00-7f01 r-xp 0 00:1f 1 ${dir}/lib/libamdhip64.so.7.17.26434-0000000\n`);
    expect(await runtimeOf(1, maps)).toBe("HIP 7.17");
    writeFileSync(join(dir, ".info", "version"), "10.2.0-81\n");
    expect(await runtimeOf(1, maps)).toBe("ROCm 10.2.0");
    writeFileSync(maps, "7f00-7f01 r-xp 0 00:1f 1 /usr/lib64/libvulkan.so.1\n");
    expect(await runtimeOf(1, maps)).toBeUndefined();
    expect(await runtimeOf(1, join(dir, "nothing"))).toBeUndefined();
  },
);

test("what else the computer does: the processor's use, less the server's own, and the program that took the most", async () => {
  expect(readStat("12 (a (b) c) S 1 2 3 4 5 6 7 8 9 10 30 12 0 0 20")).toEqual({ name: "a (b) c", ms: 420 });
  expect(readStat("")).toBeUndefined();
  const proc = scratch("proc");
  const program = (pid: number, ticks: number, command: string) => {
    mkdirSync(join(proc, String(pid)), { recursive: true });
    writeFileSync(
      join(proc, String(pid), "stat"),
      `${pid} (MainThread) S 1 2 3 4 5 6 7 8 9 10 ${ticks} 0 0 0 20`,
    );
    writeFileSync(join(proc, String(pid), "cmdline"), `${command}\0--flag\0`);
  };
  let used = 0;
  let idle = 0;
  const times = () => [{ user: used, nice: 0, sys: 0, idle, irq: 0 }];
  const watch = watchProcesses([1], { proc, times, every: 60_000 });
  expect(watch.busy()).toBeUndefined();
  // ten seconds of processor: the server took 5 s, others 2 s, the most a compiler that wasn't there before
  program(1, 1000, "/x/llama-server");
  program(2, 9000, "/usr/bin/editor");
  await watch.before();
  program(1, 1500, "/x/llama-server");
  program(2, 9040, "/usr/bin/editor");
  program(3, 160, "/usr/lib/cc1plus");
  used += 7000;
  idle += 3000;
  await watch.after();
  expect(watch.busy()).toEqual({ percent: 20, by: "cc1plus" });
  // a quiet request after it: the busiest one is what's said
  await watch.before();
  idle += 10_000;
  await watch.after();
  expect(watch.busy()).toEqual({ percent: 20, by: "cc1plus" });
});

test("what else the computer does, without a list of processes: its use between the requests", async () => {
  // one processor of two busy each time it's looked at
  let n = 0;
  const times = () => {
    n += 100;
    const at = { user: 0, nice: 0, sys: 0, idle: 0, irq: 0 };
    return [
      { ...at, user: n },
      { ...at, idle: n },
    ];
  };
  const watch = watchGaps({ times, ms: 1 });
  expect(watch.busy()).toBeUndefined();
  await watch.before();
  await watch.after();
  expect(watch.busy()).toEqual({ percent: 50, by: "" });
});

test("the test's middle value, and the least thinking a model allows", () => {
  expect(median([3, 1])).toBe(2);
  expect(median([9, 1, 2])).toBe(2);
  expect(thinkingOff({ thinkingSwitch: true, efforts: ["xhigh", "low", "off"] })).toEqual({
    enable_thinking: false,
    reasoning_effort: "off",
  });
  expect(thinkingOff({ efforts: ["high", "low"] })).toEqual({ reasoning_effort: "low" });
  expect(thinkingOff({})).toEqual({});
});

/** A core of its own with two fake models, their folder, and the stand-in llama-server. */
async function core(name: string) {
  const dir = scratch(name);
  fakeModel(join(dir, "models", "a.gguf"), { "general.name": "Model A" });
  fakeModel(join(dir, "models", "b.gguf"), { "general.name": "Model B", "llama.block_count": 5 });
  const c = new Core(join(dir, "state"));
  c.watch = () => watchGaps({ ms: 5 });
  c.isLlamaCpp = async () => false;
  c.appVersion = "1.2.3";
  c.settings.folders = [join(dir, "models")];
  c.settings.defaultBinary = FAKE_SERVER;
  c.settings.binaries = [FAKE_SERVER];
  await c.scan();
  const model = (file: string) => c.models.find((m) => m.file === file)!.path;
  return { c, a: c.createRun(model("a.gguf")), b: c.createRun(model("b.gguf")) };
}

spawns(
  "measuring a run: alone, the one that was up is up again after; its record can be shared, and used",
  async () => {
    const { c, a, b } = await core("measure");
    try {
      await c.startRun(b.id);
      c.updateRun(a.id, { options: { ctx: 14336, ngram: "ngram-simple" }, extraArgs: "--foo /home/me/x" });
      const steps = new Set<string>();
      c.onChange(() => c.bench && steps.add(c.bench.what));
      const work = c.benchRun(a.id);
      // nothing else runs meanwhile
      await expect(c.startRun(b.id)).rejects.toThrow("being measured");
      await expect(c.ensure(b.name)).rejects.toThrow("measuring");
      await expect(c.benchRun(b.id)).rejects.toThrow("already");
      await work;
      expect(c.bench).toBeNull();
      expect(c.processes.get(a.id)?.phase).toBe("stopped");
      await c.startRun(b.id); // under way already: waits for it
      expect(c.processes.get(b.id)?.phase).toBe("ready");

      const view = c.state().runs.find((r) => r.id === a.id)!;
      expect(view.bench?.changed).toBe(false);
      expect(view.bench?.why).toBe("");
      const r = view.bench!.record!;
      expect(r.results).toEqual({
        read: { tokens: 5000, tps: 500 },
        write: { tokens: 400, tps: 40, kept: 60 },
        edit: { tokens: 400, tps: 40, kept: 60 },
      });
      expect(r.flags).toEqual({ "-c": "14336", "--spec-type": "ngram-simple" });
      expect(r.leftOut).toEqual(["--foo"]);
      expect(r.app).toBe("1.2.3");
      expect(r.build).toMatchObject({ number: 4242, commit: "abcdef1" });
      expect(r.busy).toBeTypeOf("number");
      expect(JSON.stringify(r)).not.toContain("/home");

      expect(() => c.shareRun(a.id, "not a repo")).toThrow("owner/name");
      const { url, json } = c.shareRun(a.id, "https://huggingface.co/someone/Model-A-GGUF");
      expect(url).toContain("github.com/sigmaSd/llamatop-runs/issues/new");
      const sent = checkRecord(JSON.parse(json));
      expect(sent.model.repo).toBe("someone/Model-A-GGUF");

      // someone with the same file makes a run of it
      const made = await c.useShared("0123456789ab", async () => sent);
      const run = c.run(made.id);
      expect(run.model).toBe(a.model);
      expect(run.options).toEqual({ ctx: 14336, ngram: "ngram-simple", mtp: "off" });
      expect(made.notes.join()).toContain("--foo");
      // without the file: which one, and where from
      const lost = { ...sent, model: { ...sent.model, file: "c.gguf", hash: "f".repeat(16) } };
      await expect(c.useShared("0123456789ab", async () => lost)).rejects.toThrow(
        "You don't have c.gguf (huggingface.co/someone/Model-A-GGUF)",
      );
      await expect(c.useShared("https://example.com", async () => sent)).rejects.toThrow(UserError);

      // measured with an older test: said so, not shared, and measured again before anything's compared with it
      const file = join(c.dir, "bench.json");
      const kept = JSON.parse(readFileSync(file, "utf8"));
      expect(kept[a.id].test).toBe(TEST);
      expect(view.bench).toMatchObject({ test: TEST, oldTest: false });
      expect(c.measuredAsIs(c.run(a.id))).not.toBeNull();
      delete kept[a.id].test; // as kept before there was a second one
      writeFileSync(file, JSON.stringify(kept));
      const later = new Core(c.dir);
      await later.scan();
      expect(later.state().runs.find((x) => x.id === a.id)!.bench).toMatchObject({ test: 1, oldTest: true });
      expect(() => later.shareRun(a.id)).toThrow(
        `Measured with Bench V1, and the current one is V${TEST}: measure it again`,
      );
      expect(later.measuredAsIs(later.run(a.id))).toBeNull();

      // changed since: said so
      c.updateRun(a.id, { options: { ctx: 16384 } });
      expect(c.state().runs.find((x) => x.id === a.id)!.bench?.changed).toBe(true);
    } finally {
      await c.stop();
    }
  },
);

spawns(
  "measuring: too little context is said at once; cancelled, nothing is kept and the run is stopped",
  async () => {
    const { c, a } = await core("measure-cancel");
    try {
      c.updateRun(a.id, { options: { ctx: 4096 } });
      await expect(c.beginBench(a.id)).rejects.toThrow("needs 14336 tokens of context");
      c.updateRun(a.id, { options: { ctx: 14336 }, env: { FAKE_SLOW: "5000" } });
      await c.beginBench(a.id);
      while (c.bench?.step !== 1) await new Promise((r) => setTimeout(r, 20));
      c.cancelBench();
      // said once the run is stopped, a little after `bench` is cleared
      while (c.bench || !c.benchError.error) await new Promise((r) => setTimeout(r, 20));
      expect(c.benchError).toEqual({ runId: a.id, error: "Measuring cancelled" });
      expect(c.state().runs[0].bench).toBeNull();
      expect(c.processes.live()).toEqual([]);
    } finally {
      await c.stop();
    }
  },
);

test("every bench is described, in order; the last one is the test", () => {
  expect(BENCHES.map((b) => b.version)).toEqual(BENCHES.map((_, i) => i + 1));
  expect(TEST).toBe(BENCHES.length);
});
