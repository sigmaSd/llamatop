// An agent finding the best settings (src/search.ts), asked as it asks: over the gateway's address, with the skill's key
// file (src/skill.ts), and the stand-in llama-server, twice as fast at writing with -ub 1024.

import { FAKE_SERVER, fakeModel, HOME, scratch } from "./_env.ts";
import { existsSync, lstatSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "vite-plus/test";
import { watchGaps } from "../src/busy.ts";
import { Core } from "../src/core.ts";
import type { Binary } from "../src/binaries.ts";
import { changed, versus } from "../src/search.ts";
import * as skill from "../src/skill.ts";

// Windows can't start the stand-in llama-server, a Node script, as a program (tests/gateway.test.ts)
const spawns = test.skipIf(process.platform === "win32");

async function setup(name: string) {
  const dir = scratch(name);
  fakeModel(join(dir, "models", "a.gguf"), { "general.name": "Model A" });
  fakeModel(join(dir, "models", "b.gguf"), { "general.name": "Model B" });
  mkdirSync(join(dir, "state"));
  writeFileSync(
    join(dir, "state", "settings.json"),
    JSON.stringify({
      folders: [join(dir, "models")],
      gatewayPort: 0,
      gatewayKey: "gw-key",
      defaultBinary: FAKE_SERVER,
      binaries: [FAKE_SERVER],
      configPaths: { pi: join(dir, "pi", "models.json"), opencode: join(dir, "opencode", "opencode.json") },
    }),
  );
  const core = new Core(join(dir, "state"));
  core.watch = () => watchGaps({ ms: 5 });
  core.isLlamaCpp = async () => false;
  await core.init();
  core.sharedRuns = async () => [];
  const run = core.createRun(core.models.find((m) => m.file === "a.gguf")!.path);
  const ask = async (what: string, body?: unknown, key = "gw-key") => {
    const r = await fetch(`http://127.0.0.1:${core.gateway!.port}/llamatop/${what}`, {
      headers: { authorization: `Bearer ${key}` },
      ...(body === undefined ? {} : { method: "POST", body: JSON.stringify(body) }),
    });
    return { status: r.status, text: await r.text() };
  };
  return { core, run, ask, dir };
}

test("a change: options about speed and memory only, with values they take", async () => {
  const { core, run } = await setup("search-change");
  // not core.binaries: Windows can't start the stand-in to find out it's a build
  const builds = [{ path: FAKE_SERVER, ok: true }] as Binary[];
  try {
    const change = (c: Record<string, unknown>) => changed(run, c, builds).options;
    expect(change({ ubatch: 1024 })).toEqual({ ...run.options, ubatch: 1024 });
    expect(change({ ctx: null })).toEqual({ parallel: 1 });
    expect(run.options.ctx).toBe(16384); // the run itself isn't touched
    expect(() => change({ temp: 0 })).toThrow('"temp" is not an option to try');
    expect(() => change({ ple: "/etc/passwd" })).toThrow("not an option");
    expect(() => change({ extraArgs: "--host 0.0.0.0" })).toThrow("not an option");
    expect(() => change({ cacheK: "q4_0" })).toThrow("one of f16, bf16, q8_0");
    expect(() => change({ ubatch: "a lot" })).toThrow("a whole number");
    expect(() => change({ device: "--host" })).toThrow("device");
    expect(() => change({ build: "/bin/sh" })).toThrow("build: not one of");
    // typed in the run's extra arguments, which win: the try would change nothing
    const typed = { ...run, extraArgs: "--spec-type ngram-simple" };
    expect(() => changed(typed, { mtp: "off" })).toThrow("passes --spec-type itself");
    // the guess lengths are ngram-mod's: with another kind, the try would change nothing
    expect(change({ ngram: "ngram-mod", ngramMin: 12, ngramMax: 31 })).toMatchObject({
      ngramMin: 12,
      ngramMax: 31,
    });
    expect(() => change({ ngramMax: 31 })).toThrow("only ngram-mod uses it");
    expect(() => change({ ngram: "ngram-simple", ngramMin: 12 })).toThrow("only ngram-mod uses it");
    expect(change({ ngramMax: null })).toEqual(run.options);
    expect(changed(run, { build: FAKE_SERVER }, builds).binary).toBe(FAKE_SERVER);
  } finally {
    await core.stop();
  }
});

test("a run's settings on another model: another quant, run the same way", async () => {
  const { core, run, ask } = await setup("search-other-model");
  try {
    core.updateRun(run.id, { options: { ...run.options, ubatch: 1024 }, extraArgs: "--spec-draft-n-max 4" });
    const runs = JSON.stringify(core.runs);
    const saved = await ask("save", { run: "a", model: "b.gguf", name: "b like a" });
    expect(saved.text).toContain("Saved as a new run: b-like-a.");
    const a = core.runs.find((r) => r.name === "a")!;
    const b = core.runs.find((r) => r.name === "b-like-a")!;
    expect(b.model).toBe(core.models.find((m) => m.file === "b.gguf")!.path);
    expect(b.id).not.toBe(a.id);
    expect(b.options).toEqual(a.options);
    expect(b.extraArgs).toBe("--spec-draft-n-max 4");
    expect(JSON.stringify(core.runs.filter((r) => r.id !== b.id))).toBe(runs); // run a stays as it was
    expect((await ask("save", { run: "a", model: "z.gguf", name: "z" })).text).toContain(
      'no model file "z.gguf"',
    );
  } finally {
    await core.stop();
  }
});

test("a difference under 5% is no difference", () => {
  expect(versus(104.9, 100)).toBe("same");
  expect(versus(98, 100)).toBe("same");
  expect(versus(150, 100)).toBe("+50%");
  expect(versus(50, 100)).toBe("-50%");
});

spawns("a search: tries copies, compares them, and saves the winner with its figures", async () => {
  const { core, run, ask, dir } = await setup("search");
  try {
    expect((await ask("status", undefined, "wrong")).status).toBe(401);
    const status = await ask("status");
    expect(status.text).toContain("- a\n  model: a.gguf");
    expect(status.text).toContain("Models with no run yet:\n- b.gguf");
    expect((await ask("options")).text).toContain("- ubatch (number; unset: 512)");
    expect((await ask("result")).status).toBe(400);

    // what's wrong with the asking is said before anything is stopped
    await core.startRun(run.id);
    expect((await ask("try", { run: "a", tries: [{ temp: 1 }] })).text).toContain("Error: ");
    expect((await ask("try", { run: "z", tries: [] })).text).toContain('no run named "z". They are: a');
    expect((await ask("try", { run: "a", tries: [{ ctx: 512 }] })).text).toContain("needs 14336 tokens");
    expect((await ask("try", { run: "a", tries: [{ mtp: "on" }] })).text).toContain(
      "no layer to guess ahead",
    );
    expect(core.processes.live()).toHaveLength(1);

    const runs = JSON.stringify(core.runs);
    const work = ask("try", { run: "a", tries: [{ ubatch: 1024 }, { threads: 666 }, { batch: 4096 }] });
    while (!core.search) await new Promise((r) => setTimeout(r, 10));
    expect(core.state().search).toMatchObject({ name: "a", total: 4 });
    // the agent's own model: its next request waits for the end, then it's loaded again
    const next = core.ensure("a").then((p) => ({ p, ended: core.search!.endedAt }));
    const { text } = await work;
    expect(text).toContain("0 as it is: reads 500, writes 40, rewrites 40 tok/s");
    expect(text).toMatch(
      /1 \{"ubatch":1024\}: reads 500, writes 80, .*\(same, \+100%, \+100% against as it is\)/,
    );
    expect(text).toMatch(/2 \{"threads":666\}: FAILED, .*can't have that many threads/);
    expect(text).toMatch(/3 \{"batch":4096\}: .*\(same, same, same/);
    expect(text).toContain('reading 0 (as it is), writing 1 ({"ubatch":1024})');
    expect((await ask("result")).text).toContain(text.split("\n").slice(1).join("\n"));
    const { p, ended } = await next;
    expect(p.phase).toBe("ready");
    expect(ended).toBeGreaterThan(0);

    // a third search of the same model is told it's enough
    expect(text).not.toContain("which is enough");
    // the same settings again: known already, not measured again
    const { search: again, done } = core.beginSearch(run, [{ ubatch: 1024 }]);
    expect(again.tries.map((t) => t.results?.write.tps)).toEqual([40, 80]);
    await done;
    expect((await ask("try", { run: "a", tries: [] })).text).toContain(
      "round 3 for this model, which is enough",
    );
    await core.startRun(run.id);

    // nothing of the user's changed; the run's own page has its figures now, and no try is left behind
    expect(JSON.stringify(core.runs)).toBe(runs);
    expect(core.measuredAsIs(run)?.results.write.tps).toBe(40);
    expect(core.processes.all().map((x) => x.runId)).toEqual([run.id]);

    const saved = await ask("save", { run: "a", name: "a fast", options: { ubatch: 1024 } });
    expect(saved.text).toContain("Saved as a new run: a-fast.");
    expect(saved.text).toContain("has the figures");
    const kept = core.runs.find((r) => r.name === "a-fast")!;
    expect(kept.options.ubatch).toBe(1024);
    const view = core.state().runs.find((r) => r.id === kept.id)!;
    expect(view.bench).toMatchObject({ changed: false, results: { write: { tps: 80 } } });
    expect(view.bench!.record!.flags["-ub"]).toBe("1024");
    // the same name again: another one, never over the first
    expect((await ask("save", { model: "b.gguf", name: "a-fast" })).text).toContain("a-fast-2");
    expect(existsSync(join(dir, "state", "agent.curl"))).toBe(false); // the skill wasn't asked for
  } finally {
    await core.stop();
  }
});

spawns("a search: cancelled, the rest isn't tried and the run that was up is up again", async () => {
  const { core, run, ask } = await setup("search-cancel");
  try {
    core.updateRun(run.id, { env: { FAKE_SLOW: "3000" } });
    await core.startRun(run.id);
    const work = ask("try", { run: "a", tries: [{ ubatch: 1024 }] });
    while (core.bench?.step !== 1) await new Promise((r) => setTimeout(r, 20));
    expect((await ask("cancel", {})).text).toContain("Cancelled.");
    const { text } = await work;
    expect(text).toContain("0 as it is: FAILED, cancelled");
    expect(text).toContain('1 {"ubatch":1024}: not tried');
    expect(text).toContain("Nothing could be measured.");
    expect((await core.startRun(run.id)).phase).toBe("ready");
  } finally {
    await core.stop();
  }
});

test("the skill: installed for the agents, its key in a file of its own, followed, and taken away", () => {
  const dir = scratch("skill");
  const file = join(HOME, ".agents", "skills", "llamatop", "SKILL.md");
  const claude = join(HOME, ".claude", "skills", "llamatop");
  mkdirSync(join(HOME, ".claude"), { recursive: true });
  try {
    expect(skill.installed(dir)).toBe("no");
    skill.install(dir, 9931, "secret-key");
    expect(skill.installed(dir)).toBe("yes");
    const text = readFileSync(file, "utf8");
    expect(text).not.toContain("secret-key");
    expect(text).toContain(`-K "${join(dir, "agent.curl")}" http://127.0.0.1:9931/llamatop/status`);
    expect(readFileSync(join(claude, "SKILL.md"), "utf8")).toBe(text);
    if (process.platform !== "win32") {
      expect(lstatSync(claude).isSymbolicLink()).toBe(true);
      expect(statSync(join(dir, "agent.curl")).mode & 0o777).toBe(0o600);
    }
    skill.install(dir, 9999, "secret-key");
    expect(readFileSync(file, "utf8")).toContain(":9999/");
    // another llamatop's (a test's, another state folder's) or someone's own: left alone
    expect(skill.installed(scratch("skill-other"))).toBe("other");
    expect(() => skill.install(scratch("skill-other"), 1, "k")).toThrow("move it away");
    skill.remove(dir);
    expect(existsSync(file) || existsSync(claude) || existsSync(join(dir, "agent.curl"))).toBe(false);
  } finally {
    rmSync(join(HOME, ".claude"), { recursive: true, force: true });
    rmSync(join(HOME, ".agents"), { recursive: true, force: true });
  }
});
