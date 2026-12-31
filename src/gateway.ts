// The gateway: one OpenAI-compatible address (127.0.0.1:9931 by default) for every run, so pi and opencode
// need one provider whatever runs exist. A request names its run in the body's "model" (the run's name); the
// gateway hands it to that run's llama-server, with the run's own key, and streams the answer back as it comes
// (server-sent events included). A run that isn't started is started first when it's marked "start on
// request" (src/core.ts ensure). GET /v1/models lists the runs; POST /models/unload {"model": name} stops one
// (llama.cpp's router has the same), so a client that started a run on request can give its memory back.
// POST /v1/audio/transcriptions (OpenAI's: multipart with `file`, and `language` if known) writes down speech with
// the speech model (src/speech.ts), listed in /v1/models with meta.kind "transcribe"; POST /v1/audio/speech reads text
// aloud with the voice model (src/voice.ts), listed with meta.kind "speak" and its languages. /llamatop/… is for agents finding the
// best settings for this computer (src/search.ts), from this computer only.
//
// Signs of life: a model can take minutes to load or to read a long chat, and a phone can't tell that from a
// connection that died. A streamed chat request with an `x-heartbeat: <id>` header (Llama Chat's; the id is the
// client's own, random) gets a comment line every few seconds while nothing else comes, from before the run is even
// up; once one was sent, what goes wrong is said in the stream, as the status is gone. Silence then means a lost
// connection: the client asks again with the same id, which ends the request before it, or that one would keep
// the run busy writing to nobody. /v1/models says it's there (meta.heartbeat, in seconds).
//
// Who may use it: requests addressed to 127.0.0.1 / localhost on its port only (no DNS rebinding from a web
// page), carrying the gateway's key (Authorization: Bearer, written into pi's and opencode's configs). No
// CORS headers: a web page can't read its answers either. When the user lets their tailnet in (src/tailnet.ts),
// the gateway also listens on this computer's tailnet addresses and takes requests addressed to them or to its
// MagicDNS name; those need the key, even when the user has none set, unless the user lets their own devices in
// without it ("Your own devices don't need the key"): then a request with no key from a device of the same
// Tailscale user as this computer, not tagged, gets in (`tailscale whois`, @sigmasd/tailnet's Peers). A key
// sent anyway must be the right one, so a stale key shows.

import { timingSafeEqual } from "node:crypto";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { Readable } from "node:stream";
import type { Device } from "@sigmasd/tailnet";
import type { Running } from "./processes.ts";
import type { AgentRequest } from "./search.ts";

export interface GatewayRuns {
  /**
   * The runs' names, whether each is up, and the efforts its model's template takes (for /v1/models: Llama Chat
   * offers them).
   */
  list(): { name: string; ready: boolean; context: number; efforts?: string[]; thinkingSwitch?: boolean }[];
  /** The running server for `name`, started if need be; throws a GatewayError when it can't be had. */
  ensure(name: string): Promise<Running>;
  /** The one run up, when a request names none (GET /props, /slots…). */
  only(): Running | null;
  /** A request to `name` begins (used; `by` the device of yours it came from over the tailnet) and ends (done). */
  used(name: string, by?: string): void;
  done(name: string, by?: string): void;
  /** Stops the run named; throws a GatewayError when there's none of that name. */
  unload(name: string): Promise<void>;
  /** What an agent asks at /llamatop/… (src/search.ts): text, written as it comes; throws what's wrong with the asking. */
  agent?(req: AgentRequest): Promise<void>;
  /** The speech model, when there's one (its id in /v1/models). */
  speech(): { name: string } | null;
  /** The words in a recording; throws a GatewayError when there's no speech model. */
  transcribe(audio: Uint8Array, type: string, language?: string): Promise<string>;
  /** The voice model, when there's one (its id in /v1/models) and whether it's up. */
  voice(): { name: string; ready: boolean; languages: string[] } | null;
  /** Its server, started if need be; throws a GatewayError when there's no voice model. */
  speak(): Promise<Running>;
  /** A text it reads begins, and ends. */
  speaking(on: boolean): void;
}

/** Efforts least to most, as acp-chat's gateway lists them; others after, as the template gave them. */
const EFFORTS = ["off", "none", "minimal", "low", "medium", "high", "xhigh", "max"];
function ordered(efforts: string[]): string[] {
  const rank = (e: string) => (EFFORTS.includes(e) ? EFFORTS.indexOf(e) : EFFORTS.length);
  return [...efforts].sort((a, b) => rank(a) - rank(b));
}

export class GatewayError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

const HOSTS = ["127.0.0.1", "localhost", "[::1]"];
const BODY_LIMIT = 256 << 20; // images and long prompts, base64: big, but not unbounded
/** Headers not passed on: hop-by-hop ones, the client's key (each run has its own), and the host. */
const DROP = new Set([
  "host",
  "connection",
  "keep-alive",
  "transfer-encoding",
  "upgrade",
  "authorization",
  "x-api-key",
  "content-length",
  "proxy-connection",
]);

function readBody(req: IncomingMessage): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let n = 0;
    req.on("data", (c: Buffer) => {
      n += c.length;
      if (n > BODY_LIMIT) {
        reject(new GatewayError(413, "request too large"));
        req.destroy();
      } else chunks.push(c);
    });
    req.on("end", () => resolve(Buffer.concat(chunks)));
    req.on("error", reject);
  });
}

const same = (a: string, b: string) => {
  const x = Buffer.from(a),
    y = Buffer.from(b);
  return x.length === y.length && timingSafeEqual(x, y);
};

/** The key a client sent: `Authorization: Bearer <key>` (OpenAI's way) or `x-api-key`. */
function sentKey(req: IncomingMessage): string {
  const auth = req.headers.authorization ?? "";
  if (/^bearer /i.test(auth)) return auth.slice(7).trim();
  const x = req.headers["x-api-key"];
  return typeof x === "string" ? x : "";
}

/** The answers that get signs of life. */
const beating = new WeakSet<ServerResponse>();

function error(res: ServerResponse, status: number, message: string) {
  if (res.headersSent) {
    if (!beating.has(res) || res.destroyed) return res.destroy();
    res.end(`data: ${JSON.stringify({ error: { message, type: "llamatop", code: status } })}\n\n`);
    return;
  }
  res.writeHead(status, { "content-type": "application/json" });
  // OpenAI's error shape: clients show `message`
  res.end(JSON.stringify({ error: { message, type: "llamatop", code: status } }));
}

export interface Gateway {
  port: number;
  close(): Promise<void>;
}

export async function startGateway(
  runs: GatewayRuns,
  opts: {
    port: number;
    key: () => string;
    /** How often a sign of life is sent, in milliseconds. */
    beat?: number;
    /**
     * The tailnet's addresses to listen on too, and the names requests to them may carry; `peers` says which of
     * the user's devices a request comes from (null: unknown, without the tailscale command), and
     * `ownDevices` whether those may come without the key.
     */
    tailnet?: {
      addresses: string[];
      hosts: string[];
      peers?: { device(address: string | undefined): Promise<Device | null> } | null;
      ownDevices?: () => boolean;
    };
  },
): Promise<Gateway> {
  let port = opts.port;
  const beat = opts.beat ?? 5000;
  /** The requests with signs of life under way, by their id. */
  const living = new Map<string, ServerResponse>();

  /** Sends signs of life on `res` until it ends; the function it gives is told each piece of the answer. */
  function keepAlive(id: string, res: ServerResponse): (piece: Buffer) => void {
    living.get(id)?.destroy(); // asked again: nobody reads that one any more
    living.set(id, res);
    beating.add(res);
    let between = true; // two events, where a comment may go
    const timer = setInterval(() => {
      if (res.destroyed || res.writableEnded || res.writableNeedDrain || !between) return;
      if (!res.headersSent)
        res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
      res.write(": still here\n\n");
    }, beat);
    res.on("close", () => {
      clearInterval(timer);
      if (living.get(id) === res) living.delete(id);
    });
    return (piece) => void (between = piece.at(-1) === 10 && piece.at(-2) === 10);
  }

  const hosts = [...HOSTS, ...(opts.tailnet?.hosts ?? [])].map((h) => h.toLowerCase());
  const loopback = (req: IncomingMessage) =>
    ["127.0.0.1", "::1", "::ffff:127.0.0.1"].includes(req.socket.localAddress ?? "");

  async function answer(req: IncomingMessage, res: ServerResponse) {
    const host = (req.headers.host ?? "").toLowerCase();
    if (!hosts.some((h) => host === `${h}:${port}`)) return error(res, 403, "refused (address)");
    if (req.headers.origin) return error(res, 403, "refused (web pages may not use llamatop)");
    const key = opts.key();
    const sent = sentKey(req);
    // which of the user's devices asks, over the tailnet (kept a few minutes per address)
    const device = loopback(req)
      ? null
      : ((await opts.tailnet?.peers?.device(req.socket.remoteAddress)) ?? null);
    const owner = device !== null && !sent && opts.tailnet?.ownDevices?.() === true;
    if (!owner) {
      if (!key && !loopback(req))
        return error(res, 401, "set an API key to use llamatop from another device");
      if (key && !same(sent, key))
        return error(res, 401, "wrong or missing API key (see llamatop's Settings)");
    }

    const url = new URL(req.url ?? "/", "http://x");
    const path = url.pathname;
    if (req.method === "GET" && (path === "/v1/models" || path === "/models")) {
      const chat = runs.list().map((r) => ({
        id: r.name,
        object: "model",
        owned_by: "llamatop",
        created: 0,
        meta: {
          kind: "chat",
          ready: r.ready,
          n_ctx: r.context,
          heartbeat: beat / 1000,
          // as acp-chat's gateway lists its agents' (Llama Chat offers them)
          ...(r.efforts?.length ? { efforts: ordered(r.efforts) } : {}),
          // its template reads chat_template_kwargs.enable_thinking: Llama Chat offers to turn thinking off
          ...(r.thinkingSwitch ? { enable_thinking: true } : {}),
        },
      }));
      const sp = runs.speech();
      const speech = sp
        ? [
            {
              id: sp.name,
              object: "model",
              owned_by: "llamatop",
              created: 0,
              meta: { kind: "transcribe", ready: true },
            },
          ]
        : [];
      const vo = runs.voice();
      const voice = vo
        ? [
            {
              id: vo.name,
              object: "model",
              owned_by: "llamatop",
              created: 0,
              // as llama-server says it of a model that gives sound only
              architecture: { input_modalities: ["text"], output_modalities: ["audio"] },
              meta: {
                kind: "speak",
                ready: vo.ready,
                ...(vo.languages.length ? { languages: vo.languages } : {}),
              },
            },
          ]
        : [];
      res.writeHead(200, { "content-type": "application/json" });
      return res.end(JSON.stringify({ object: "list", data: [...chat, ...speech, ...voice] }));
    }
    if (req.method === "POST" && (path === "/v1/models/unload" || path === "/models/unload")) {
      let name: unknown;
      try {
        name = (JSON.parse((await readBody(req)).toString("utf8")) as { model?: unknown }).model;
      } catch {
        /* said below */
      }
      if (typeof name !== "string" || !name) throw new GatewayError(400, 'say which run in "model"');
      await runs.unload(name);
      res.writeHead(200, { "content-type": "application/json" });
      return res.end('{"success":true}');
    }
    if (req.method === "POST" && (path === "/v1/audio/transcriptions" || path === "/audio/transcriptions")) {
      const type = req.headers["content-type"] ?? "";
      if (!type.startsWith("multipart/form-data"))
        throw new GatewayError(400, "send multipart/form-data with a file");
      let form: FormData;
      try {
        form = await new Response(new Uint8Array(await readBody(req)), {
          headers: { "content-type": type },
        }).formData();
      } catch {
        throw new GatewayError(400, "unreadable multipart body");
      }
      const file = form.get("file");
      if (!(file instanceof Blob) || !file.size) throw new GatewayError(400, 'no recording in "file"');
      const language = form.get("language");
      let text: string;
      try {
        text = await runs.transcribe(
          new Uint8Array(await file.arrayBuffer()),
          file.type,
          typeof language === "string" && language && language !== "auto" ? language : undefined,
        );
      } catch (e) {
        if (e instanceof GatewayError) throw e;
        throw new GatewayError(422, (e as Error).message); // the engine couldn't: a bad recording, no ffmpeg…
      }
      if (form.get("response_format") === "text") {
        res.writeHead(200, { "content-type": "text/plain; charset=utf-8" });
        return res.end(text);
      }
      res.writeHead(200, { "content-type": "application/json" });
      return res.end(JSON.stringify({ text }));
    }
    if (req.method === "GET" && path === "/health") {
      res.writeHead(200, { "content-type": "application/json" });
      return res.end('{"status":"ok"}');
    }

    if (path === "/llamatop" || path.startsWith("/llamatop/")) {
      if (!loopback(req) || !runs.agent) return error(res, 403, "only from the computer llamatop runs on");
      const text = { "content-type": "text/plain; charset=utf-8", "cache-control": "no-store" };
      const write = (line: string) => {
        if (res.closed) return; // it gave up waiting: what was begun goes on (GET /llamatop/result)
        if (!res.headersSent) res.writeHead(200, text);
        res.write(`${line}\n`);
      };
      try {
        const sent = req.method === "POST" ? (await readBody(req)).toString("utf8") : "";
        await runs.agent({
          method: req.method ?? "GET",
          name: path.slice("/llamatop/".length),
          query: url.searchParams,
          body: sent,
          write,
        });
      } catch (e) {
        // plain words: a model reads them, and tries again
        if (!res.headersSent) res.writeHead(e instanceof GatewayError ? e.status : 400, text);
        if (!res.closed) res.write(`Error: ${(e as Error).message}\n`);
      }
      return res.end();
    }

    const id = req.headers["x-heartbeat"];
    // (from here on, before its body is in: a photo can take a phone a while to send)
    const passed =
      req.method === "POST" && path.endsWith("/chat/completions") && typeof id === "string" && id
        ? keepAlive(id, res)
        : null;

    const body = req.method === "GET" || req.method === "HEAD" ? Buffer.alloc(0) : await readBody(req);
    let name = url.searchParams.get("model") ?? "";
    if (!name && body.length && (req.headers["content-type"] ?? "").includes("json")) {
      try {
        const m = (JSON.parse(body.toString("utf8")) as { model?: unknown }).model;
        if (typeof m === "string") name = m;
      } catch {
        /* not JSON after all: the run's server will say so */
      }
    }
    let target: Running | null;
    // text to read aloud goes to the voice, whatever model it names (OpenAI's clients say "tts-1"), unless it's a run
    const aloud =
      req.method === "POST" &&
      (path === "/v1/audio/speech" || path === "/audio/speech") &&
      !runs.list().some((r) => r.name === name);
    if (aloud) target = await runs.speak();
    else if (name) target = await runs.ensure(name);
    else {
      target = runs.only();
      if (!target) throw new GatewayError(400, 'say which run in "model" (several or none are running)');
    }
    const running = target;
    // the client gave up while the run started (Stop, a dropped phone): nothing to ask, and nothing left
    // counted as under way, which would keep the run from ever stopping unused
    if (res.closed) return;
    const by = device?.name || undefined;
    if (aloud) runs.speaking(true);
    else runs.used(running.name, by);
    res.on("close", () => (aloud ? runs.speaking(false) : runs.done(running.name, by)));

    const headers = new Headers();
    for (const [k, v] of Object.entries(req.headers)) {
      if (DROP.has(k) || v === undefined) continue;
      headers.set(k, Array.isArray(v) ? v.join(", ") : v);
    }
    headers.set("authorization", `Bearer ${target.key}`);
    const abort = new AbortController();
    res.on("close", () => abort.abort()); // the client went away: stop generating
    const upstream = await fetch(`http://127.0.0.1:${target.port}${path}${url.search}`, {
      method: req.method,
      headers,
      body: body.length ? new Uint8Array(body) : undefined,
      signal: abort.signal,
    });
    const out: Record<string, string> = {};
    upstream.headers.forEach((v, k) => {
      if (!DROP.has(k) && k !== "content-encoding") out[k] = v;
    });
    if (res.headersSent) {
      // a sign of life went first: a refusal goes as an event, on one line
      if (!(upstream.headers.get("content-type") ?? "").includes("event-stream")) {
        const said = await upstream.text();
        let message = said;
        try {
          message = (JSON.parse(said) as { error?: { message?: string } }).error?.message ?? said;
        } catch {
          /* not JSON: as it is */
        }
        return error(res, upstream.status, message);
      }
    } else res.writeHead(upstream.status, out);
    if (!upstream.body) return res.end();
    const stream = Readable.fromWeb(upstream.body as import("node:stream/web").ReadableStream);
    stream.on("error", () => res.destroy());
    if (passed) stream.on("data", passed);
    stream.pipe(res);
  }

  const serve = () =>
    createServer((req, res) => {
      answer(req, res).catch((e: Error) => {
        if (e.name === "AbortError") return res.destroy();
        error(res, e instanceof GatewayError ? e.status : 502, e.message);
      });
    });
  const listen = (server: Server, at: string, p: number) =>
    new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(p, at, () => resolve());
    });
  const close = (server: Server) =>
    new Promise<void>((r) => {
      server.close(() => r());
      server.closeAllConnections();
    });
  const servers: Server[] = [serve()];
  await listen(servers[0], "127.0.0.1", opts.port);
  const a = servers[0].address();
  port = typeof a === "object" && a ? a.port : opts.port;
  // the tailnet's addresses on the same port: a phone uses the address pi and opencode use, by another name
  try {
    for (const at of opts.tailnet?.addresses ?? []) {
      const s = serve();
      await listen(s, at, port);
      servers.push(s);
    }
  } catch (e) {
    await Promise.all(servers.map(close));
    throw e;
  }
  return { port, close: async () => void (await Promise.all(servers.map(close))) };
}
