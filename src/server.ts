// The window's way in: a small HTTP server on 127.0.0.1 (a random port) serving the built page (app/ui/dist),
// a JSON API and a stream of change notices. Only llamatop's own window can use it: it carries a secret cookie
// that the shell sets (src/guard.ts; --dev prints a link that sets it in a normal browser). Changes come only
// as POSTs with an X-Llamatop header from the same origin, so no web page can make them. As in Tandem.
// pi and opencode never come through here: they use the gateway (src/gateway.ts).

import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { extname, join, normalize, resolve, sep } from "node:path";
import type { Client } from "./clients.ts";
import { type Core, UserError } from "./core.ts";
import { CSP, guard, newSecret } from "./guard.ts";

const TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".json": "application/json",
  ".woff2": "font/woff2",
};

export interface Served {
  origin: string;
  secret: string;
  close: () => void;
}

function readBody(req: IncomingMessage, limit = 1 << 20): Promise<Buffer> {
  return new Promise((resolveBody, reject) => {
    const chunks: Buffer[] = [];
    let n = 0;
    req.on("data", (c: Buffer) => {
      n += c.length;
      if (n > limit) {
        reject(new Error("too large"));
        req.destroy();
      } else chunks.push(c);
    });
    req.on("end", () => resolveBody(Buffer.concat(chunks)));
    req.on("error", reject);
  });
}

const client = (v: unknown): Client => (v === "opencode" ? "opencode" : "pi");

/** What the window may ask, by name: POST /api/<name> with a JSON body. */
function actions(core: Core): Record<string, (b: Record<string, unknown>) => unknown> {
  const str = (v: unknown) => (typeof v === "string" ? v : "");
  return {
    scan: () => core.scan(),
    "run-create": (b) => ({ id: core.createRun(str(b.model)).id }),
    "run-duplicate": (b) => ({ id: core.duplicateRun(str(b.id)).id }),
    "run-update": (b) => core.updateRun(str(b.id), (b.patch ?? {}) as Record<string, unknown>),
    "run-delete": (b) => core.deleteRun(str(b.id)),
    "runs-order": (b) => core.reorderRuns(Array.isArray(b.ids) ? b.ids.map(str) : []),
    // not waited for: loading takes a while, and the window follows it through the change notices
    "run-start": (b) => void core.startRun(str(b.id)).catch(() => {}),
    "run-stop": (b) => core.stopRun(str(b.id)),
    "run-fit": (b) => core.fit(str(b.id)),
    // not waited for either: it takes minutes. An error is kept for the window (state().benchError)
    "run-bench": (b) => core.beginBench(str(b.id)),
    "bench-cancel": () => core.cancelBench(),
    "run-share": (b) => core.shareRun(str(b.id), str(b.repo)),
    "run-from-shared": (b) => core.useShared(str(b.link)),
    skill: (b) => core.setSkill(b.on === true),
    "client-remove-provider": (b) => core.removeProvider(client(b.client), str(b.id)),
    settings: (b) => core.setSettings(b),
    "conversations-clear": () => core.clearConversations(),
    "cards-allow": () => core.allowCards(),
    // not waited for: the window follows the download through the change notices
    "llamacpp-get": () => void core.getLlamaCpp(),
    "llamacpp-check": () => core.checkLlamaCpp(),
    "folder-add": (b) => core.addFolder(str(b.path)),
    "folder-remove": (b) => core.removeFolder(str(b.path)),
    "binary-add": (b) => core.addBinary(str(b.path)),
    "binary-remove": (b) => core.removeBinary(str(b.path)),
    "choose-folder": async (b) => ({
      path: (await core.shell.chooseFolder?.(str(b.title) || "Choose a folder")) ?? null,
    }),
    "choose-file": async (b) => ({
      path: (await core.shell.chooseFile?.(str(b.title) || "Choose a file")) ?? null,
    }),
  };
}

export async function serve(core: Core, uiDir: string, wantPort = 0): Promise<Served> {
  const secret = newSecret();
  let port = 0;
  const api = actions(core);
  const streams = new Set<ServerResponse>();

  const send = (res: ServerResponse, code: number, body: unknown, type = "application/json") => {
    res.writeHead(code, { "content-type": type, "cache-control": "no-store" });
    res.end(typeof body === "string" ? body : body === undefined ? "{}" : JSON.stringify(body));
  };

  const off = core.onChange(() => {
    for (const res of streams) res.write("data: changed\n\n");
  });
  const beat = setInterval(() => {
    for (const res of streams) res.write(": still here\n\n");
  }, 25_000);
  beat.unref?.();

  const server = createServer((req, res) => {
    void (async () => {
      const refused = guard(req, secret, port);
      if (refused) {
        res.writeHead(refused.status, refused.headers);
        return res.end(refused.body);
      }
      const url = new URL(req.url ?? "/", "http://x");
      const path = decodeURIComponent(url.pathname);

      if (path.startsWith("/api/")) {
        const name = path.slice(5);
        if (req.method === "GET") {
          if (name === "state") return send(res, 200, core.state());
          if (name === "log")
            return send(
              res,
              200,
              core.log(url.searchParams.get("id") ?? "", Number(url.searchParams.get("since")) || 0),
            );
          if (name === "events") {
            res.writeHead(200, {
              "content-type": "text/event-stream",
              "cache-control": "no-store",
              connection: "keep-alive",
            });
            res.write("data: changed\n\n");
            streams.add(res);
            req.on("close", () => streams.delete(res));
            return;
          }
          return send(res, 404, { error: "not found" });
        }
        const run = api[name];
        if (req.method !== "POST" || !run) return send(res, 404, { error: "not found" });
        if (req.headers["x-llamatop"] !== "1") return send(res, 403, { error: "refused" });
        const text = (await readBody(req)).toString("utf8");
        const body = text ? (JSON.parse(text) as Record<string, unknown>) : {};
        return send(res, 200, (await run(body)) ?? {});
      }

      if (req.method !== "GET" && req.method !== "HEAD") return send(res, 405, { error: "not allowed" });
      const root = resolve(uiDir);
      const file = normalize(join(root, path === "/" ? "index.html" : path));
      if (file !== root && !file.startsWith(root + sep)) return send(res, 403, { error: "refused" });
      if (!existsSync(file) || !statSync(file).isFile()) return send(res, 404, "Not found", "text/plain");
      res.writeHead(200, {
        "content-type": TYPES[extname(file)] ?? "application/octet-stream",
        "content-security-policy": CSP,
        "x-content-type-options": "nosniff",
        // the page's scripts have their content in their name: kept; the page itself is always read again
        "cache-control": path.startsWith("/assets/") ? "max-age=31536000, immutable" : "no-store",
      });
      createReadStream(file).pipe(res);
    })().catch((e: Error) => {
      if (res.headersSent) return res.destroy();
      const mine = e instanceof UserError;
      if (!mine) console.error(e);
      send(res, mine ? 400 : 500, { error: e.message });
    });
  });

  await new Promise<void>((done, reject) => {
    server.once("error", reject);
    server.listen(wantPort, "127.0.0.1", done);
  });
  const addr = server.address();
  port = typeof addr === "object" && addr ? addr.port : wantPort;
  return {
    origin: `http://127.0.0.1:${port}`,
    secret,
    close() {
      off();
      clearInterval(beat);
      for (const res of streams) res.end();
      server.close();
      server.closeAllConnections();
    },
  };
}
