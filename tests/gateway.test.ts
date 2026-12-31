// The gateway end to end, with tests/fake-llama-server.mjs standing in for llama.cpp: runs started on request,
// requests routed by "model", streams passed through, the exclusive rule, and every process stopped at the end.

import { FAKE_SERVER, fakeModel, scratch } from "./_env.ts";
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { expect, test } from "vite-plus/test";
import { Core } from "../src/core.ts";
import { Processes } from "../src/processes.ts";

// these start the stand-in llama-server, a Node script: Windows can't start one as a program (spawn EFTYPE),
// where a real llama-server.exe starts fine
const spawns = test.skipIf(process.platform === "win32");

/** A gateway's runs with no voice among them. */
const noVoice = {
  voice: () => null,
  speak: () => Promise.reject(new Error("no voice")),
  speaking: () => {},
};

async function setup(name: string) {
  const dir = scratch(name);
  const models = join(dir, "models");
  fakeModel(join(models, "Alpha-Q4_K_M.gguf"));
  fakeModel(join(models, "Beta-Q8_0.gguf"));
  // the gateway on a free port (0), the fake llama-server as the default build
  const state = join(dir, "state");
  mkdirSync(state);
  writeFileSync(
    join(state, "settings.json"),
    JSON.stringify({
      folders: [models],
      gatewayPort: 0,
      gatewayKey: "gw-key",
      defaultBinary: FAKE_SERVER,
      configPaths: { pi: join(dir, "pi", "models.json"), opencode: join(dir, "opencode", "opencode.json") },
    }),
  );
  const fresh = new Core(state);
  await fresh.init();
  const alpha = fresh.createRun(fresh.models.find((m) => m.file.startsWith("Alpha"))!.path);
  const beta = fresh.createRun(fresh.models.find((m) => m.file.startsWith("Beta"))!.path);
  const url = fresh.gatewayUrl();
  const ask = (body: unknown, key = "gw-key") =>
    fetch(`${url}/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${key}` },
      body: JSON.stringify(body),
    });
  return { core: fresh, alpha, beta, url, ask, dir };
}

test("gateway: the runs are listed, and only with the key", async () => {
  const { core, url } = await setup("gw-list");
  try {
    const none = await fetch(`${url}/models`);
    expect(none.status).toBe(401);
    const r = await fetch(`${url}/models`, { headers: { authorization: "Bearer gw-key" } });
    const list = (await r.json()) as { data: { id: string }[] };
    expect(list.data.map((m) => m.id)).toEqual(["Alpha-Q4_K_M", "Beta-Q8_0"]);
    // a web page can't use it, even with the key
    const page = await fetch(`${url}/models`, {
      headers: { authorization: "Bearer gw-key", origin: "https://evil.example" },
    });
    expect(page.status).toBe(403);
  } finally {
    await core.stop();
  }
});

spawns("gateway: a run started on request is stopped by /models/unload, with the key", async () => {
  const { core, alpha, ask, url } = await setup("gw-unload");
  try {
    expect((await ask({ model: "Alpha-Q4_K_M", messages: [{ role: "user", content: "hi" }] })).status).toBe(
      200,
    );
    expect(core.processes.get(alpha.id)?.phase).toBe("ready");
    const unload = (body: unknown, key = "gw-key") =>
      fetch(`${url}/models/unload`, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: `Bearer ${key}` },
        body: JSON.stringify(body),
      });
    expect((await unload({ model: "Alpha-Q4_K_M" }, "wrong")).status).toBe(401);
    expect(core.processes.get(alpha.id)?.phase).toBe("ready");
    expect((await unload({ model: "Nope" })).status).toBe(404);
    expect((await unload({})).status).toBe(400);
    const r = await unload({ model: "Alpha-Q4_K_M" });
    expect(await r.json()).toEqual({ success: true });
    expect(core.processes.get(alpha.id)?.phase).toBe("stopped");
    // already stopped: nothing to do, still fine
    expect((await unload({ model: "Alpha-Q4_K_M" })).status).toBe(200);
  } finally {
    await core.stop();
  }
});

spawns(
  "gateway: a request starts its run, reaches it with the run's flags and env, and streams back",
  async () => {
    const { core, alpha, ask } = await setup("gw-route");
    try {
      core.updateRun(alpha.id, { options: { ctx: 4096 }, env: { FAKE_TAG: "hello" } });
      const r = await ask({ model: "Alpha-Q4_K_M", messages: [{ role: "user", content: "hi" }] });
      expect(r.status).toBe(200);
      const body = (await r.json()) as { model: string; args: string[]; env: string; got: string };
      expect(body.model).toBe("Alpha-Q4_K_M");
      expect(body.args).toContain("4096");
      expect(body.env).toBe("hello");
      expect(body.got).toBe("hi");
      expect(core.processes.get(alpha.id)?.phase).toBe("ready");
      // its speed, from /metrics (read every 3 s)
      await new Promise((r) => setTimeout(r, 3500));
      expect(core.processes.get(alpha.id)?.speed).toEqual({ prompt: 1383.8, predicted: 29.6, busy: 0 }); // nothing under way

      const s = await ask({ model: "Alpha-Q4_K_M", stream: true, messages: [] });
      expect(s.headers.get("content-type")).toContain("text/event-stream");
      const text = await s.text();
      expect(text).toContain('"part":1');
      expect(text).toContain("[DONE]");
    } finally {
      await core.stop();
    }
  },
);

spawns("a run's speed is kept once it stops, over its starts with the same settings", async () => {
  const { core, alpha, dir } = await setup("gw-speed");
  const state = join(dir, "state");
  try {
    expect(core.state().runs[0].speed).toBeNull();
    // stopped before /metrics was read (every 3 s): the stop reads it
    await core.startRun(alpha.id);
    await core.processes.stop(alpha.id);
  } finally {
    await core.stop();
  }
  const again = new Core(state);
  const speed = () => again.state().runs.find((r) => r.id === alpha.id)!.speed;
  expect(speed()).toMatchObject({ writing: 29.6, reading: 1383.8, changed: false });
  expect(JSON.parse(readFileSync(join(state, "speeds.json"), "utf8"))[alpha.id].totals.written).toEqual({
    tokens: 573,
    seconds: 19.384,
  });
  // other settings: the figure says so, and a start with them begins afresh
  again.updateRun(alpha.id, { options: { ctx: 4096 } });
  expect(speed()?.changed).toBe(true);
  try {
    await again.startRun(alpha.id);
    await again.processes.stop(alpha.id);
  } finally {
    await again.stop();
  }
  expect(JSON.parse(readFileSync(join(state, "speeds.json"), "utf8"))[alpha.id].totals.written.tokens).toBe(
    573,
  );
  expect(speed()?.changed).toBe(false);
  await again.deleteRun(alpha.id);
  expect(JSON.parse(readFileSync(join(state, "speeds.json"), "utf8"))[alpha.id]).toBeUndefined();
});

test("gateway: unknown runs and runs not started on request say so", async () => {
  const { core, beta, ask } = await setup("gw-errors");
  try {
    const unknown = await ask({ model: "nope" });
    expect(unknown.status).toBe(404);
    expect(((await unknown.json()) as { error: { message: string } }).error.message).toMatch(/no run named/);
    core.updateRun(beta.id, { onDemand: false });
    const off = await ask({ model: "Beta-Q8_0" });
    expect(off.status).toBe(503);
    expect(core.processes.get(beta.id)).toBeUndefined();
  } finally {
    await core.stop();
  }
});

test.skipIf(process.platform !== "linux")(
  "processes: servers a crashed llamatop left running are stopped at the next start",
  async () => {
    const { core, alpha } = await setup("gw-reap");
    const left = await core.startRun(alpha.id);
    // a crash: nothing stops it, the next llamatop finds it in pids.json (and only by its key)
    const next = new Processes(join(core.dir, "pids.json"), () => {});
    expect(next.reap()).toBe(1);
    await new Promise((r) => setTimeout(r, 300));
    expect(() => process.kill(left.pid, 0)).toThrow();
    await core.stop();
  },
);

spawns("gateway: one run at a time (the default) stops the run up when another is asked for", async () => {
  const { core, alpha, beta, ask } = await setup("gw-one-run");
  try {
    expect(core.settings.oneRun).toBe(true);
    await core.startRun(alpha.id);
    expect((await ask({ model: "Beta-Q8_0" })).status).toBe(200);
    expect(core.processes.get(alpha.id)?.phase).toBe("stopped");
    expect(core.processes.get(beta.id)?.phase).toBe("ready");

    await core.setSettings({ oneRun: false }); // turned off: runs share the card
    expect((await ask({ model: "Alpha-Q4_K_M" })).status).toBe(200);
    expect(
      core.processes
        .live()
        .map((p) => p.runId)
        .sort(),
    ).toEqual([alpha.id, beta.id].sort());
  } finally {
    await core.stop();
  }
  expect(core.processes.live()).toEqual([]);
});

spawns(
  "gateway: a run started on request stops after 15 unused minutes (the default), and the next request starts it again",
  async () => {
    const { core, alpha, beta, ask } = await setup("gw-idle");
    try {
      await core.setSettings({ oneRun: false });
      expect(core.settings.unloadAfter).toBe(15);
      expect((await ask({ model: "Alpha-Q4_K_M" })).status).toBe(200);
      await core.startRun(beta.id);
      core.updateRun(beta.id, { onDemand: false }); // started for good: stays
      const later = Date.now() + 16 * 60_000;

      await core.unloadIdle(Date.now() + 14 * 60_000);
      expect(core.processes.get(alpha.id)?.phase).toBe("ready");
      await core.unloadIdle(later);
      expect(core.processes.get(alpha.id)?.phase).toBe("stopped");
      expect(core.processes.get(beta.id)?.phase).toBe("ready");

      expect((await ask({ model: "Alpha-Q4_K_M" })).status).toBe(200);
      await core.setSettings({ unloadAfter: 0 }); // never
      await core.unloadIdle(later + 60 * 60_000);
      expect(core.processes.get(alpha.id)?.phase).toBe("ready");
      await expect(core.setSettings({ unloadAfter: -1 })).rejects.toThrow(/whole number/);
    } finally {
      await core.stop();
    }
    expect(core.processes.live()).toEqual([]);
  },
);

spawns(
  "gateway: a request given up while its run starts doesn't keep the run from stopping unused",
  async () => {
    const { core, alpha, url } = await setup("gw-gone");
    try {
      const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));
      // the client leaves (Stop, a dropped phone) while the run is still loading
      const leave = new AbortController();
      const asked = fetch(`${url}/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer gw-key" },
        body: JSON.stringify({ model: "Alpha-Q4_K_M" }),
        signal: leave.signal,
      }).catch(() => null);
      while (core.processes.get(alpha.id)?.phase !== "loading") await wait(10);
      leave.abort();
      await asked;
      while (core.processes.get(alpha.id)?.phase !== "ready") await wait(10);
      await wait(100); // the gateway goes on once the run is up
      await core.unloadIdle(Date.now() + 16 * 60_000);
      expect(core.processes.get(alpha.id)?.phase).toBe("stopped");
    } finally {
      await core.stop();
    }
    expect(core.processes.live()).toEqual([]);
  },
);

spawns("gateway: an exclusive run stops the others; a server that fails to load says why", async () => {
  const { core, alpha, beta, ask } = await setup("gw-exclusive");
  try {
    await core.setSettings({ oneRun: false }); // the run's own flag, not the setting
    await core.startRun(alpha.id);
    core.updateRun(beta.id, { exclusive: true });
    expect((await ask({ model: "Beta-Q8_0" })).status).toBe(200);
    expect(core.processes.get(alpha.id)?.phase).toBe("stopped");
    expect(core.processes.get(beta.id)?.phase).toBe("ready");

    core.updateRun(alpha.id, { env: { FAKE_FAIL: "1" } });
    await expect(core.startRun(alpha.id)).rejects.toThrow(/failed to load model/);
    expect(core.processes.get(beta.id)?.phase).toBe("stopped"); // starting anything stops the exclusive one
  } finally {
    await core.stop();
  }
  expect(core.processes.live()).toEqual([]);
});

test("clients: a run turned on is in pi's config at once, and the config follows every change", async () => {
  const { core, alpha, dir } = await setup("clients-sync");
  const pi = join(dir, "pi", "models.json");
  type Pi = {
    providers: Record<
      string,
      { baseUrl: string; apiKey: string; models: { id: string; contextWindow?: number }[] }
    >;
  };
  const read = () => JSON.parse(readFileSync(pi, "utf8")) as Pi;
  try {
    expect(existsSync(pi)).toBe(false); // nothing turned on: nothing written
    core.updateRun(alpha.id, { clients: { pi: true } });
    expect(read().providers.llamatop).toMatchObject({ baseUrl: core.gatewayUrl(), apiKey: "gw-key" });
    expect(read().providers.llamatop.models.map((m) => m.id)).toEqual(["Alpha-Q4_K_M"]);
    expect(existsSync(join(dir, "opencode", "opencode.json"))).toBe(false); // not turned on there
    expect(core.clients.pi).toMatchObject({ listed: ["Alpha-Q4_K_M"], error: "" });

    core.updateRun(alpha.id, { name: "alpha-8k", options: { ctx: 8192 } });
    expect(read().providers.llamatop.models).toMatchObject([{ id: "alpha-8k", contextWindow: 8192 }]);

    // a renamed provider leaves nothing behind under the old name
    await core.setSettings({ providerId: "local" });
    expect(Object.keys(read().providers)).toEqual(["local"]);

    await core.deleteRun(alpha.id);
    expect(read().providers).toEqual({});
  } finally {
    await core.stop();
  }
});

test("runs: a new run gets the default context (32K), or its model's own when that is smaller", async () => {
  const { core, alpha, dir } = await setup("default-context");
  try {
    expect(alpha.options.ctx).toBe(16384); // the fake models were trained on 16384
    expect(alpha.options.parallel).toBe(1); // one request at a time, not llama.cpp's four
    fakeModel(join(dir, "models", "Long-Q4_K_M.gguf"), { "llama.context_length": 262144 });
    await core.scan();
    const long = core.createRun(core.models.find((m) => m.file.startsWith("Long"))!.path);
    expect(long.options.ctx).toBe(32768);
    await core.setSettings({ defaultContext: 65536 });
    expect(core.duplicateRun(long.id).options.ctx).toBe(32768); // a copy keeps its own
    expect(core.createRun(long.model).options.ctx).toBe(65536);
    await expect(core.setSettings({ defaultContext: 10 })).rejects.toThrow(/512 or more/);
  } finally {
    await core.stop();
  }
});

test("runs: a new run is listed in pi and opencode when they're installed, never made up for one that isn't", async () => {
  const { core, alpha } = await setup("installed-clients");
  try {
    const folder = (c: "pi" | "opencode") => dirname(core.configPath(c));
    rmSync(folder("pi"), { recursive: true, force: true });
    mkdirSync(folder("opencode"), { recursive: true });
    expect(core.createRun(alpha.model).clients).toEqual({ pi: false, opencode: true });
    mkdirSync(folder("pi"), { recursive: true });
    expect(core.duplicateRun(alpha.id).clients).toEqual({ pi: true, opencode: true });
  } finally {
    await core.stop();
  }
});

test("runs: dragged into another order, kept in it; an order that isn't of the same runs is refused", async () => {
  const { core, alpha, beta } = await setup("reorder");
  try {
    expect(core.runs.map((r) => r.id)).toEqual([alpha.id, beta.id]);
    core.reorderRuns([beta.id, alpha.id]);
    expect(core.runs.map((r) => r.id)).toEqual([beta.id, alpha.id]);
    expect(new Core(core.dir).runs.map((r) => r.id)).toEqual([beta.id, alpha.id]); // saved
    expect(() => core.reorderRuns([beta.id])).toThrow(/changed meanwhile/);
    expect(() => core.reorderRuns([beta.id, beta.id])).toThrow(/changed meanwhile/);
  } finally {
    await core.stop();
  }
});

// 127.0.0.2 stands in for the tailnet's address: another address of this computer, which Linux answers on
// (macOS and Windows don't, without setting it up)
test.skipIf(process.platform !== "linux")(
  "gateway: on the tailnet, requests to its address or name only, and always with a key",
  async () => {
    const { startGateway } = await import("../src/gateway.ts");
    let key = "gw-key";
    const runs = {
      list: () => [{ name: "Alpha", ready: false, context: 0 }],
      ensure: () => Promise.reject(new Error("not here")),
      only: () => null,
      used: () => {},
      done: () => {},
      unload: () => Promise.resolve(),
      speech: () => null,
      transcribe: () => Promise.reject(new Error("no speech model")),
      ...noVoice,
    };
    const gw = await startGateway(runs, {
      port: 0,
      key: () => key,
      tailnet: { addresses: ["127.0.0.2"], hosts: ["127.0.0.2", "pc.tail1234.ts.net", "pc"] },
    });
    // node's fetch won't set Host: http.request does
    const { request } = await import("node:http");
    const get = (at: string, host: string, auth = "Bearer gw-key") =>
      new Promise<number>((resolve, reject) => {
        const r = request(
          {
            host: at,
            port: gw.port,
            path: "/v1/models",
            headers: { host: `${host}:${gw.port}`, authorization: auth },
          },
          (res) => {
            res.resume();
            resolve(res.statusCode ?? 0);
          },
        );
        r.on("error", reject);
        r.end();
      });
    try {
      expect(await get("127.0.0.2", "127.0.0.2")).toBe(200);
      expect(await get("127.0.0.2", "pc.tail1234.ts.net")).toBe(200);
      expect(await get("127.0.0.2", "PC")).toBe(200);
      expect(await get("127.0.0.1", "127.0.0.1")).toBe(200);
      expect(await get("127.0.0.2", "evil.example")).toBe(403);
      expect(await get("127.0.0.2", "127.0.0.2", "Bearer wrong")).toBe(401);
      // no key set: this computer still gets in, the tailnet doesn't
      key = "";
      expect(await get("127.0.0.1", "127.0.0.1", "")).toBe(200);
      expect(await get("127.0.0.2", "127.0.0.2", "")).toBe(401);
    } finally {
      await gw.close();
    }
  },
);

// 127.0.0.3-5 stand in for three devices on the tailnet (the request's source address), the fake tailscale
// command saying whose each is
test.skipIf(process.platform !== "linux")(
  'gateway: with "Your own devices don\'t need the key", your own devices get in without one',
  async () => {
    const { startGateway } = await import("../src/gateway.ts");
    const { Peers } = await import("@sigmasd/tailnet");
    const { createServer, request } = await import("node:http");
    const ME = 7953;
    const owners: Record<string, { User: number; Tags?: string[] }> = {
      "127.0.0.3": { User: ME }, // your laptop
      "127.0.0.4": { User: 42 }, // someone else's, shared into your tailnet
      "127.0.0.5": { User: ME, Tags: ["tag:server"] },
    };
    let answering = true;
    const tailscale = (args: string[]) => {
      const n = owners[args[2]];
      if (!answering) return Promise.reject(new Error("tailscaled isn't running"));
      return n
        ? Promise.resolve(JSON.stringify({ Node: { ...n, Name: "laptop.tail1234.ts.net." } }))
        : Promise.reject(new Error("peer not found"));
    };
    // a stand-in run, to see which device the gateway says used it
    const upstream = createServer((_req, res) => res.end("{}"));
    await new Promise<void>((r) => upstream.listen(0, "127.0.0.1", () => r()));
    const used: (string | undefined)[] = [];
    let own = true;
    const runs = {
      list: () => [{ name: "Alpha", ready: true, context: 0 }],
      ensure: () =>
        Promise.resolve({
          name: "Alpha",
          port: (upstream.address() as { port: number }).port,
          key: "k",
        } as never),
      only: () => null,
      used: (_: string, by?: string) => void used.push(by),
      done: () => {},
      unload: () => Promise.resolve(),
      speech: () => null,
      transcribe: () => Promise.reject(new Error("no speech model")),
      ...noVoice,
    };
    const peers = new Peers(tailscale, ME);
    const gw = await startGateway(runs, {
      port: 0,
      key: () => "gw-key",
      tailnet: { addresses: ["127.0.0.2"], hosts: ["127.0.0.2", "pc"], peers, ownDevices: () => own },
    });
    const call = (from: string, auth = "", path = "/v1/models") =>
      new Promise<number>((resolve, reject) => {
        const r = request(
          {
            host: "127.0.0.2",
            localAddress: from,
            port: gw.port,
            path,
            method: path === "/v1/models" ? "GET" : "POST",
            headers: {
              host: `pc:${gw.port}`,
              "content-type": "application/json",
              ...(auth ? { authorization: auth } : {}),
            },
          },
          (res) => {
            res.resume();
            res.on("end", () => resolve(res.statusCode ?? 0));
          },
        );
        r.on("error", reject);
        r.end(path === "/v1/models" ? undefined : JSON.stringify({ model: "Alpha" }));
      });
    try {
      expect(await call("127.0.0.3")).toBe(200);
      expect(await call("127.0.0.4")).toBe(401);
      expect(await call("127.0.0.5")).toBe(401);
      expect(await call("127.0.0.3", "Bearer wrong")).toBe(401); // a stale key shows
      expect(await call("127.0.0.3", "Bearer gw-key")).toBe(200);
      expect(await call("127.0.0.4", "Bearer gw-key")).toBe(200);
      // a request to a run says which device it came from
      expect(await call("127.0.0.3", "", "/v1/chat/completions")).toBe(200);
      expect(await call("127.0.0.4", "Bearer gw-key", "/v1/chat/completions")).toBe(200);
      expect(used).toEqual(["laptop", undefined]);
      // the setting off: the key again, as before
      own = false;
      expect(await call("127.0.0.3")).toBe(401);
      // Tailscale not answering: nobody is known, so the key is needed (a fresh gateway: answers are kept)
      own = true;
      answering = false;
      await gw.close();
      const gw2 = await startGateway(runs, {
        port: gw.port,
        key: () => "gw-key",
        tailnet: {
          addresses: ["127.0.0.2"],
          hosts: ["127.0.0.2", "pc"],
          peers: new Peers(tailscale, ME),
          ownDevices: () => own,
        },
      });
      try {
        expect(await call("127.0.0.3")).toBe(401);
      } finally {
        await gw2.close();
      }
    } finally {
      await gw.close();
      upstream.close();
    }
  },
);

test("gateway: speech to text takes a multipart recording and answers with its words", async () => {
  const { startGateway } = await import("../src/gateway.ts");
  const heard: { bytes: number; type: string; language?: string }[] = [];
  let speech: { name: string } | null = { name: "cohere-transcribe-2.0-Q4_K_M" };
  const runs = {
    list: () => [
      {
        name: "Alpha",
        ready: true,
        context: 4096,
        efforts: ["xhigh", "high", "low", "off"],
        thinkingSwitch: true,
      },
    ],
    ensure: () => Promise.reject(new Error("not here")),
    only: () => null,
    used: () => {},
    done: () => {},
    unload: () => Promise.resolve(),
    speech: () => speech,
    transcribe: (audio: Uint8Array, type: string, language?: string) => {
      heard.push({ bytes: audio.length, type, ...(language ? { language } : {}) });
      return Promise.resolve("hello there");
    },
    ...noVoice,
  };
  const gw = await startGateway(runs, { port: 0, key: () => "gw-key" });
  const base = `http://127.0.0.1:${gw.port}/v1`;
  const auth = { authorization: "Bearer gw-key" };
  const send = (form: FormData, headers: Record<string, string> = auth) =>
    fetch(`${base}/audio/transcriptions`, { method: "POST", headers, body: form });
  const recording = () => {
    const form = new FormData();
    form.append("file", new Blob([new Uint8Array(44)], { type: "audio/wav" }), "say.wav");
    return form;
  };
  try {
    const models = (await (await fetch(`${base}/models`, { headers: auth })).json()) as {
      data: { id: string; meta: { kind: string; efforts?: string[]; enable_thinking?: boolean } }[];
    };
    // a run's efforts (its template's, for reasoning_effort) are listed least to most: Llama Chat offers them
    // and whether its template reads enable_thinking (its thinking can be turned off)
    expect(models.data.map((m) => [m.id, m.meta.kind, m.meta.efforts, m.meta.enable_thinking])).toEqual([
      ["Alpha", "chat", ["off", "low", "high", "xhigh"], true],
      ["cohere-transcribe-2.0-Q4_K_M", "transcribe", undefined, undefined],
    ]);

    let r = await send(recording());
    expect(r.status).toBe(200);
    expect(await r.json()).toEqual({ text: "hello there" });
    const withLanguage = recording();
    withLanguage.append("language", "ar");
    withLanguage.append("response_format", "text");
    r = await send(withLanguage);
    expect(await r.text()).toBe("hello there");
    expect(heard).toEqual([
      { bytes: 44, type: "audio/wav" },
      { bytes: 44, type: "audio/wav", language: "ar" },
    ]);

    expect((await send(recording(), {})).status).toBe(401);
    const empty = new FormData();
    empty.append("language", "en");
    expect((await send(empty)).status).toBe(400);

    speech = null;
    const listed = (await (await fetch(`${base}/models`, { headers: auth })).json()) as { data: unknown[] };
    expect(listed.data).toHaveLength(1);
  } finally {
    await gw.close();
  }
});

spawns(
  "gateway: a voice reads text aloud beside the runs, on the processor, and stops once unused",
  async () => {
    const { core, alpha, ask, url, dir } = await setup("gw-voice");
    const auth = { authorization: "Bearer gw-key" };
    const say = (body: unknown, headers: Record<string, string> = auth) =>
      fetch(`${url}/audio/speech`, { method: "POST", headers, body: JSON.stringify(body) });
    const listed = async () =>
      ((await (await fetch(`${url}/models`, { headers: auth })).json()) as { data: unknown[] }).data;
    type Said = { pid: number; args: string[]; input: string };
    try {
      expect((await say({ input: "Hi" })).status).toBe(404); // no voice yet
      const folder = join(dir, "models", "kokoro");
      fakeModel(join(folder, "Kokoro-82M-F32.gguf"), { "general.name": "Kokoro-82M" });
      fakeModel(join(folder, "mmproj-Kokoro-82M-F16.gguf"), {
        "general.architecture": "clip",
        "general.name": "Kokoro-82M",
        "general.languages": ["en"],
        "clip.has_gen_audio_encoder": true,
      });
      await core.scan();
      expect((await listed()).at(-1)).toMatchObject({
        id: "Kokoro-82M-F32",
        architecture: { output_modalities: ["audio"] },
        meta: { kind: "speak", ready: false, languages: ["en"] },
      });
      expect((await say({ input: "Hi" }, {})).status).toBe(401);

      expect((await ask({ model: alpha.name })).status).toBe(200);
      // two at once, by its name and OpenAI's: one server for both
      const both = await Promise.all([
        say({ model: "Kokoro-82M-F32", input: "One." }),
        say({ model: "tts-1", input: "Two." }),
      ]);
      expect(both.map((r) => [r.status, r.headers.get("content-type")])).toEqual([
        [200, "audio/wav"],
        [200, "audio/wav"],
      ]);
      const [one, two] = (await Promise.all(both.map((r) => r.json()))) as Said[];
      expect([one.input, two.input, one.pid === two.pid]).toEqual(["One.", "Two.", true]);
      const command = one.args.join(" ");
      expect(command).toContain(`--mmproj ${join(folder, "mmproj-Kokoro-82M-F16.gguf")}`);
      expect(command).toContain("-dev none -mmdev none");
      // the run is still up, though one run at a time is on, and the voice is in none of the runs' lists
      expect(core.processes.live().map((p) => p.name)).toEqual([alpha.name]);
      expect(core.state().voice).toMatchObject({ phase: "ready", can: true });

      await core.unloadIdle(Date.now() + 9 * 60_000);
      expect(core.state().voice?.phase).toBe("ready");
      await core.unloadIdle(Date.now() + 11 * 60_000);
      expect(core.state().voice?.phase).toBe(null);
      expect((await say({ input: "Again." })).status).toBe(200);

      await core.setSettings({ voiceModel: "off" });
      expect(await listed()).toHaveLength(2);
      expect((await say({ input: "Hi" })).status).toBe(404);
    } finally {
      await core.stop();
    }
    expect(core.voice.phase()).toBe(null);
  },
);

spawns(
  "gateway: conversations are kept on disk once Settings says so, but not while measuring, and a run gets the time to save them",
  async () => {
    const { core, alpha, ask, dir } = await setup("gw-disk");
    const kept = join(dir, "state", "conversations");
    const command = () => core.log(alpha.id, 0).lines[0];
    try {
      expect(core.settings.diskCache).toBe(false); // it writes what's said to the disk: asked for, never by itself
      expect((await ask({ model: alpha.name })).status).toBe(200);
      expect(command()).not.toContain("--cache-disk");
      expect(existsSync(kept)).toBe(false);

      await core.setSettings({ diskCache: true, diskCacheGB: 2 });
      await expect(core.setSettings({ diskCacheGB: 0.5 })).rejects.toThrow(/whole number of GB/);
      const status = () => core.state().runs.find((r) => r.id === alpha.id)!;
      expect(status().status?.changed).toBe(false); // the run's own settings, and its measured speed, are the same
      expect(status().command).toContain(`--cache-disk ${kept} --cache-disk-max-size 2048`);
      await core.stopRun(alpha.id);
      core.updateRun(alpha.id, { env: { FAKE_SAVES: "5500" } });
      expect((await ask({ model: alpha.name })).status).toBe(200);
      expect(command()).toContain(`--cache-disk ${kept} --cache-disk-max-size 2048`);
      expect(statSync(kept).mode & 0o777).toBe(0o700);

      // longer than the 5 seconds a server gets to stop otherwise
      await core.stopRun(alpha.id);
      expect(core.state().kept).toEqual({ dir: kept, files: 1, size: 2048 });
      writeFileSync(join(kept, "notes.txt"), "not llama.cpp's");
      core.clearConversations();
      expect(readdirSync(kept)).toEqual(["notes.txt"]);
      expect(core.state().kept.files).toBe(0);
    } finally {
      core.updateRun(alpha.id, { env: {} });
      await core.stop();
    }
  },
  20_000,
);

spawns(
  "gateway: a run up when it's measured is measured without the disk, then up with it again",
  async () => {
    const { core, alpha } = await setup("gw-disk-bench");
    const seen: string[] = [];
    const start = core.processes.start.bind(core.processes);
    core.processes.start = async (...a) => {
      seen.push(a[2]?.can?.disk ? "disk" : "none");
      return start(...a);
    };
    try {
      await core.setSettings({ diskCache: true });
      await core.startRun(alpha.id);
      await core.benchRun(alpha.id);
      await core.startRun(alpha.id); // waits for the start under way
      expect(seen.slice(0, 3)).toEqual(["disk", "none", "disk"]);
      expect(core.processes.get(alpha.id)?.phase).toBe("ready");
    } finally {
      await core.stop();
    }
  },
  20_000,
);
