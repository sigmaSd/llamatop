// The gateway's signs of life (src/gateway.ts keepAlive), with a small server standing in for a run's llama-server:
// slow to start, slow to say its first word, and told when the one who asked is gone.

import "./_env.ts";
import { createServer, type ServerResponse } from "node:http";
import { expect, test } from "vite-plus/test";
import { GatewayError, startGateway, type GatewayRuns } from "../src/gateway.ts";
import type { Running } from "../src/processes.ts";

const wait = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

async function setup(o: { start?: number; fail?: string; say: (res: ServerResponse) => unknown }) {
  const seen = { asked: 0, gone: 0, under: 0 };
  const run = createServer((req, res) => {
    seen.asked++;
    res.on("close", () => void (res.writableFinished || seen.gone++));
    req.resume().on("end", () => void o.say(res));
  });
  await new Promise<void>((r) => run.listen(0, "127.0.0.1", r));
  const port = (run.address() as { port: number }).port;
  const runs: GatewayRuns = {
    list: () => [{ name: "m", ready: true, context: 1 }],
    async ensure() {
      await wait(o.start ?? 0);
      if (o.fail) throw new GatewayError(503, o.fail);
      return { name: "m", port, key: "k" } as unknown as Running;
    },
    only: () => null,
    used: () => void seen.under++,
    done: () => void seen.under--,
    unload: async () => {},
    speech: () => null,
    transcribe: async () => "",
    voice: () => null,
    speak: async () => {
      throw new GatewayError(404, "no voice");
    },
    speaking: () => {},
  };
  const gateway = await startGateway(runs, { port: 0, key: () => "", beat: 40 });
  const url = `http://127.0.0.1:${gateway.port}/v1`;
  const ask = (id?: string, signal?: AbortSignal) =>
    fetch(`${url}/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json", ...(id ? { "x-heartbeat": id } : {}) },
      body: '{"model":"m","stream":true}',
      signal,
    });
  const stop = async () => {
    await gateway.close();
    run.closeAllConnections();
    run.close();
  };
  return { ask, seen, stop, url };
}

const stream = (res: ServerResponse) => res.writeHead(200, { "content-type": "text/event-stream" });

test("heartbeat: signs of life come while the run starts and thinks, between events, and only when asked for", async () => {
  const { ask, stop, url } = await setup({
    start: 150,
    async say(res) {
      stream(res);
      await wait(150);
      res.write('data: {"a"'); // half an event: no comment may split it
      await wait(150);
      res.write(":1}\n\n");
      await wait(150);
      res.end("data: [DONE]\n\n");
    },
  });
  try {
    const list = (await (await fetch(`${url}/models`)).json()) as { data: { meta: { heartbeat: number } }[] };
    expect(list.data[0].meta.heartbeat).toBe(0.04);
    const text = await (await ask("one")).text();
    expect(text).toContain('data: {"a":1}\n\n');
    expect(text.split('data: {"a"')[0].split(": still here\n\n").length).toBeGreaterThan(4);
    expect(text.split(":1}\n\n")[1]).toMatch(/^(: still here\n\n)+data: \[DONE\]\n\n$/);
    expect(await (await ask()).text()).toBe('data: {"a":1}\n\ndata: [DONE]\n\n');
  } finally {
    await stop();
  }
});

test("heartbeat: what goes wrong keeps its status when it's said at once, and goes in the stream later", async () => {
  const refuse = (res: ServerResponse) =>
    res.writeHead(400, { "content-type": "application/json" }).end('{"error":{"message":"too long"}}');
  const quick = await setup({ say: refuse });
  const slow = await setup({ start: 150, say: refuse });
  const failing = await setup({ start: 150, fail: "no memory left", say: refuse });
  try {
    expect((await quick.ask("one")).status).toBe(400);
    const r = await slow.ask("one");
    expect(r.status).toBe(200);
    expect(await r.text()).toContain(
      'data: {"error":{"message":"too long","type":"llamatop","code":400}}\n\n',
    );
    expect(await (await failing.ask("one")).text()).toContain('"message":"no memory left"');
  } finally {
    await Promise.all([quick.stop(), slow.stop(), failing.stop()]);
  }
});

test("heartbeat: asked again with the same id, the one before is ended, and frees the run", async () => {
  let answers = 0;
  const { ask, seen, stop } = await setup({
    say(res) {
      stream(res);
      if (++answers === 3) res.end("data: [DONE]\n\n"); // the first two never end by themselves
    },
  });
  try {
    const first = (await ask("one")).text().catch(() => "ended");
    const other = (await ask("two")).text().catch(() => "ended");
    while (seen.asked < 2) await wait(10);
    expect(await (await ask("one")).text()).toContain("[DONE]");
    expect(await first).toBe("ended");
    for (let i = 0; i < 200 && (!seen.gone || seen.under > 1); i++) await wait(10); // (a slow Mac takes its time)
    await wait(60);
    expect(seen.gone).toBe(1); // its generation was stopped; the other request goes on
    expect(seen.under).toBe(1);
    void other;
  } finally {
    await stop();
  }
});
