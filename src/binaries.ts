// The llama.cpp builds: `llama-server` on the PATH, and the ones the user adds in Settings (a file, or a
// llama.cpp checkout, where build/bin/llama-server is looked for). Each is asked its version once (per file
// change): `llama-server --version` prints "version: 1.1.0-dev (build 12823, commit 3ab385146)" and the
// compiler line, on stderr. Its `--help` says whether it can guess ahead with a model's own layer for it (MTP:
// `--spec-type draft-mtp`).

import { spawn } from "node:child_process";
import { accessSync, constants, statSync } from "node:fs";
import { delimiter, join } from "node:path";

export interface Binary {
  path: string;
  /** "build 12823 (3ab385146)", or what went wrong asking. */
  version: string;
  ok: boolean;
  fromPath: boolean;
  /** It takes --spec-type draft-mtp (a model with the layer for it then writes about twice as fast). */
  mtp: boolean;
  /** llamatop downloaded it (src/llamacpp.ts). */
  downloaded?: boolean;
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

/** What `path args` prints (stdout and stderr), its exit code, or why it couldn't run. */
function ask(path: string, args: string[]): Promise<{ out: string; code: number | null; error: string }> {
  return new Promise((resolve) => {
    let out = "";
    let child;
    try {
      child = spawn(path, args, { stdio: ["ignore", "pipe", "pipe"] });
    } catch (e) {
      return resolve({ out, code: null, error: (e as Error).message });
    }
    const timer = setTimeout(() => child.kill("SIGKILL"), 5000);
    child.stdout.on("data", (b: Buffer) => (out += b));
    child.stderr.on("data", (b: Buffer) => (out += b));
    child.on("error", (e) => {
      clearTimeout(timer);
      resolve({ out, code: null, error: e.message });
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      resolve({ out, code, error: "" });
    });
  });
}

async function askVersion(path: string): Promise<{ ok: boolean; version: string; mtp: boolean }> {
  const v = await ask(path, ["--version"]);
  if (v.error) return { ok: false, version: v.error, mtp: false };
  const ok = v.code === 0 || /version:/.test(v.out);
  const help = ok ? await ask(path, ["--help"]) : null;
  return {
    ok,
    version: parseVersion(v.out) || `exited with ${v.code}`,
    mtp: !!help && /--spec-type/.test(help.out) && help.out.includes("draft-mtp"),
  };
}

/** Asks each binary its version, remembering the answers by path and modification time. */
export class Binaries {
  #known = new Map<string, { mtime: number; ok: boolean; version: string; mtp: boolean }>();

  async list(extra: string[]): Promise<Binary[]> {
    const found = onPath();
    const paths = [...new Set([...(found ? [found] : []), ...extra.map(resolveBinary)])];
    const out: Binary[] = [];
    for (const path of paths) {
      let mtime = -1;
      try {
        mtime = statSync(path).mtimeMs;
      } catch {
        out.push({ path, version: "not found", ok: false, fromPath: false, mtp: false });
        continue;
      }
      let k = this.#known.get(path);
      if (!k || k.mtime !== mtime) {
        k = { mtime, ...(await askVersion(path)) };
        this.#known.set(path, k);
      }
      out.push({ path, version: k.version, ok: k.ok, fromPath: path === found, mtp: k.mtp });
    }
    return out;
  }
}
