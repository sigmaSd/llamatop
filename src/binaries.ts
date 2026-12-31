// The llama.cpp builds: `llama-server` on the PATH, and the ones the user adds in Settings (a file, or a
// llama.cpp checkout, where build/bin/llama-server is looked for). Each is asked its version once (per file
// change): `llama-server --version` prints "version: 1.1.0-dev (build 12823, commit 3ab385146)" and the
// compiler line, on stderr. Its `--help` says whether it can guess ahead with a model's own layer for it (MTP:
// `--spec-type draft-mtp`), whether it can keep conversations on disk (`--cache-disk`), and whether it can speak (`--tts-voice`). The cards it can use (`--list-devices`) are asked apart, for the builds runs use, once per
// file change and llamatop start: listing them starts every card's driver, which wakes a sleeping card.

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
  /** It takes --cache-disk: conversations kept on disk, read back after a restart. */
  diskCache: boolean;
  /** Its server reads text aloud (/v1/audio/speech, since November 2026; --tts-voice came with it). */
  speaks: boolean;
  /** llamatop downloaded it (src/llamacpp.ts). */
  downloaded?: boolean;
}

/** What a build says of itself. */
type About = Pick<Binary, "ok" | "version" | "mtp" | "diskCache" | "speaks">;

export const runnable = (p: string) => {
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

/** A card a build can use, as `--list-devices` names it: "Vulkan1", "AMD Radeon RX 7600 XT (RADV NAVI33)", its
 * memory in MiB. */
export interface Card {
  name: string;
  label: string;
  mib: number;
}

/** The cards in `llama-server --list-devices`'s output: "  Vulkan1: AMD Radeon RX 7600 XT (RADV NAVI33) (16368
 * MiB, 325 MiB free)", one a line after "Available devices:". */
export function parseDevices(out: string): Card[] {
  const cards: Card[] = [];
  for (const line of out.split("\n")) {
    const m = line.match(/^\s+([\w.-]+):\s+(.+?)\s+\((\d+) MiB, \d+ MiB free\)\s*$/);
    if (m) cards.push({ name: m[1], label: m[2], mib: Number(m[3]) });
  }
  return cards;
}

/** What `path args` prints (stdout and stderr), its exit code, or why it couldn't run. */
function ask(
  path: string,
  args: string[],
  timeout = 5000,
): Promise<{ out: string; code: number | null; error: string }> {
  return new Promise((resolve) => {
    let out = "";
    let child;
    try {
      child = spawn(path, args, { stdio: ["ignore", "pipe", "pipe"] });
    } catch (e) {
      return resolve({ out, code: null, error: (e as Error).message });
    }
    const timer = setTimeout(() => child.kill("SIGKILL"), timeout);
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

async function askVersion(path: string): Promise<About> {
  const v = await ask(path, ["--version"]);
  if (v.error) return { ok: false, version: v.error, mtp: false, diskCache: false, speaks: false };
  const ok = v.code === 0 || /version:/.test(v.out);
  const help = ok ? await ask(path, ["--help"]) : null;
  return {
    ok,
    version: parseVersion(v.out) || `exited with ${v.code}`,
    mtp: !!help && /--spec-type/.test(help.out) && help.out.includes("draft-mtp"),
    diskCache: !!help && /--cache-disk\b/.test(help.out),
    speaks: !!help && /--tts-voice\b/.test(help.out),
  };
}

/** Asks each binary its version, remembering the answers by path and modification time. */
export class Binaries {
  #known = new Map<string, About & { mtime: number }>();
  #cards = new Map<string, { mtime: number; cards: Card[] | null }>();
  #asking = new Map<string, Promise<void>>();

  /**
   * What a build a run names says of itself (version, MTP), when it's not one of list()'s (a run can name any
   * file): as last asked, null when the file isn't there, undefined while it's being asked; `asked` is called once
   * the answer is in. The answers are list()'s own, by path and modification time.
   */
  about(path: string, asked: () => void): About | null | undefined {
    let mtime = -1;
    try {
      mtime = statSync(path).mtimeMs;
    } catch {
      return null;
    }
    const k = this.#known.get(path);
    if (k && k.mtime === mtime) return k;
    const key = `version:${path}`;
    if (!this.#asking.has(key)) {
      const job = askVersion(path).then((v) => {
        this.#known.set(path, { mtime, ...v });
        this.#asking.delete(key);
        asked();
      });
      this.#asking.set(key, job);
    }
    return undefined;
  }

  /** Resolves once `path` has answered what about() asked it. */
  async asked(path: string) {
    await this.#asking.get(`version:${path}`);
  }

  /**
   * The cards `path` can use, as last asked: null when it couldn't say (it didn't run, or listed none), undefined
   * when not asked yet for this file; then it is asked, and `asked` is called once the answer is in.
   */
  cards(path: string, asked: () => void): Card[] | null | undefined {
    let mtime = -1;
    try {
      mtime = statSync(path).mtimeMs;
    } catch {
      return null;
    }
    const k = this.#cards.get(path);
    if (k && k.mtime === mtime) return k.cards;
    if (!this.#asking.has(path)) {
      const job = ask(path, ["--list-devices"], 30_000).then((r) => {
        const cards = r.error ? [] : parseDevices(r.out);
        this.#cards.set(path, { mtime, cards: cards.length ? cards : null });
        this.#asking.delete(path);
        asked();
      });
      this.#asking.set(path, job);
    }
    return undefined;
  }

  async list(extra: string[]): Promise<Binary[]> {
    const found = onPath();
    const paths = [...new Set([...(found ? [found] : []), ...extra.map(resolveBinary)])];
    const out: Binary[] = [];
    for (const path of paths) {
      let mtime = -1;
      try {
        mtime = statSync(path).mtimeMs;
      } catch {
        out.push({
          path,
          version: "not found",
          ok: false,
          fromPath: false,
          mtp: false,
          diskCache: false,
          speaks: false,
        });
        continue;
      }
      let k = this.#known.get(path);
      if (!k || k.mtime !== mtime) {
        k = { mtime, ...(await askVersion(path)) };
        this.#known.set(path, k);
      }
      const { mtime: _, ...about } = k;
      out.push({ path, ...about, fromPath: path === found });
    }
    return out;
  }
}
