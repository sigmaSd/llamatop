// The llama.cpp builds: `llama-server` on the PATH, and the ones the user adds in Settings (a file, or a
// llama.cpp checkout, where build/bin/llama-server is looked for). Each is asked its version once (per file
// change): `llama-server --version` prints "version: 1.1.0-dev (build 12823, commit 3ab385146)" and the
// compiler line, on stderr.

import { spawn } from "node:child_process";
import { accessSync, constants, statSync } from "node:fs";
import { delimiter, join } from "node:path";

export interface Binary {
  path: string;
  /** "build 12823 (3ab385146)", or what went wrong asking. */
  version: string;
  ok: boolean;
  fromPath: boolean;
}

const runnable = (p: string) => {
  try {
    accessSync(p, constants.X_OK);
    return statSync(p).isFile();
  } catch {
    return false;
  }
};

/** `llama-server` as the PATH finds it, or null. */
export function onPath(env = process.env): string | null {
  for (const dir of (env.PATH ?? "").split(delimiter)) {
    if (!dir) continue;
    const p = join(dir, process.platform === "win32" ? "llama-server.exe" : "llama-server");
    if (runnable(p)) return p;
  }
  return null;
}

/** The binary a user-given path means: the file itself, or a checkout's build/bin/llama-server. */
export function resolveBinary(path: string): string {
  if (runnable(path)) return path;
  for (const sub of ["build/bin/llama-server", "bin/llama-server", "llama-server"]) {
    const p = join(path, sub);
    if (runnable(p)) return p;
  }
  return path;
}

/** What `--version` says, short. */
export function parseVersion(out: string): string {
  const m = out.match(/version:\s*(\S+)\s*\(build\s+(\d+),\s*commit\s+(\w+)\)/);
  if (m) return `build ${m[2]} (${m[3]})`;
  return out.trim().split("\n")[0]?.slice(0, 80) ?? "";
}

function askVersion(path: string): Promise<{ ok: boolean; version: string }> {
  return new Promise((resolve) => {
    let out = "";
    let child;
    try {
      child = spawn(path, ["--version"], { stdio: ["ignore", "pipe", "pipe"] });
    } catch (e) {
      return resolve({ ok: false, version: (e as Error).message });
    }
    const timer = setTimeout(() => child.kill("SIGKILL"), 5000);
    child.stdout.on("data", (b: Buffer) => (out += b));
    child.stderr.on("data", (b: Buffer) => (out += b));
    child.on("error", (e) => {
      clearTimeout(timer);
      resolve({ ok: false, version: e.message });
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      const version = parseVersion(out);
      resolve({ ok: code === 0 || /version:/.test(out), version: version || `exited with ${code}` });
    });
  });
}

/** Asks each binary its version, remembering the answers by path and modification time. */
export class Binaries {
  #known = new Map<string, { mtime: number; ok: boolean; version: string }>();

  async list(extra: string[]): Promise<Binary[]> {
    const found = onPath();
    const paths = [...new Set([...(found ? [found] : []), ...extra.map(resolveBinary)])];
    const out: Binary[] = [];
    for (const path of paths) {
      let mtime = -1;
      try {
        mtime = statSync(path).mtimeMs;
      } catch {
        out.push({ path, version: "not found", ok: false, fromPath: false });
        continue;
      }
      let k = this.#known.get(path);
      if (!k || k.mtime !== mtime) {
        k = { mtime, ...(await askVersion(path)) };
        this.#known.set(path, k);
      }
      out.push({ path, version: k.version, ok: k.ok, fromPath: path === found });
    }
    return out;
  }
}
