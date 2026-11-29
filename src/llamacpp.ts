// llama.cpp from its GitHub releases, for whoever has none: the newest build (llama.cpp's "bNNNNN" releases,
// several a day) for this system (Vulkan on Linux and Windows, Metal on macOS), downloaded (resuming after an
// interruption), checked against the SHA-256 GitHub publishes for the file, and unpacked into llamatop's own
// folder. A build the user already has (on the PATH, or added in Settings) comes first: this one is used only
// when none is there, or when picked. As Inktyset gets its engine (hand2tex's src/components.ts).
//
//   <dir>/<tag>/…/llama-server      the build, as its archive lays it out (with llama-fit-params beside it)
//   <dir>/current.json             { tag, server }: the one to use
//   <dir>/downloads/<file>.part     a download under way

import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { createReadStream, createWriteStream, existsSync, readFileSync } from "node:fs";
import { chmod, mkdir, readdir, rename, rm, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";

export const RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20";

/** The file of a build release for this system, by the end of its name. */
const ASSETS: Record<string, string> = {
  "linux-x64": "-bin-ubuntu-vulkan-x64.tar.gz",
  "linux-arm64": "-bin-ubuntu-vulkan-arm64.tar.gz",
  "win32-x64": "-bin-win-vulkan-x64.zip",
  "win32-arm64": "-bin-win-vulkan-arm64.zip",
  "darwin-arm64": "-bin-macos-arm64.tar.gz",
  "darwin-x64": "-bin-macos-x64.tar.gz",
};

export const PLATFORM = `${process.platform}-${process.arch}`;
/** llama.cpp publishes a build for this system. */
export const supported = (platform = PLATFORM) => platform in ASSETS;

export interface Build {
  /** The release: "b12847". */
  tag: string;
  file: string;
  url: string;
  size: number;
  sha256: string;
}

interface Release {
  tag_name: string;
  draft?: boolean;
  assets: { name: string; size: number; browser_download_url: string; digest?: string | null }[];
}

/** The newest build release with a file for `platform` (and its checksum), from GitHub's release list. */
export function pickBuild(releases: Release[], platform = PLATFORM): Build | null {
  const suffix = ASSETS[platform];
  if (!suffix) return null;
  for (const r of releases) {
    if (r.draft || !/^b\d+$/.test(r.tag_name)) continue; // "v1.1.0" holds only a pointer file
    const a = r.assets.find((x) => x.name.endsWith(suffix));
    const sha256 = a?.digest?.startsWith("sha256:") ? a.digest.slice(7) : "";
    if (a && sha256)
      return { tag: r.tag_name, file: a.name, url: a.browser_download_url, size: a.size, sha256 };
  }
  return null;
}

/** Asks GitHub for the newest build for this system. */
export async function latestBuild(signal?: AbortSignal): Promise<Build | null> {
  const r = await fetch(RELEASES, { headers: { accept: "application/vnd.github+json" }, signal });
  if (!r.ok) throw new Error(`GitHub answered ${r.status} ${r.statusText}`);
  return pickBuild((await r.json()) as Release[]);
}

/** The build llamatop got before, if it's still there. */
export function installed(dir: string): { tag: string; server: string } | null {
  try {
    const c = JSON.parse(readFileSync(join(dir, "current.json"), "utf8")) as { tag: string; server: string };
    return c.tag && existsSync(c.server) ? c : null;
  } catch {
    return null;
  }
}

const exe = (name: string) => (process.platform === "win32" ? `${name}.exe` : name);

/** A file inside an unpacked build, found by name (archives nest it differently per system). */
async function findFile(dir: string, name: string): Promise<string | null> {
  for (const entry of await readdir(dir, { withFileTypes: true, recursive: true })) {
    if (entry.isFile() && entry.name === name) return join(entry.parentPath, entry.name);
  }
  return null;
}

async function sha256Of(path: string): Promise<string> {
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(path, { highWaterMark: 4 << 20 })) hash.update(chunk as Buffer);
  return hash.digest("hex");
}

export interface Progress {
  phase: "download" | "verify" | "unpack";
  done: number;
  total: number;
}

/**
 * Download `build` (resuming a partial file), check it, unpack it into <dir>/<tag>/ and make it the current
 * one; older builds are removed (one in use stays where Windows won't let go of it). Returns its llama-server.
 */
export async function install(
  dir: string,
  build: Build,
  onProgress: (p: Progress) => void,
  signal: AbortSignal,
): Promise<string> {
  const downloads = join(dir, "downloads");
  await mkdir(downloads, { recursive: true });
  const part = join(downloads, `${build.file}.part`);
  await fetchResuming(
    build,
    part,
    (done) => onProgress({ phase: "download", done, total: build.size }),
    signal,
  );
  onProgress({ phase: "verify", done: build.size, total: build.size });
  if ((await sha256Of(part)) !== build.sha256) {
    await rm(part, { force: true });
    throw new Error(`${build.file} arrived damaged (its checksum doesn't match): try again`);
  }
  onProgress({ phase: "unpack", done: build.size, total: build.size });
  const into = join(dir, build.tag);
  const tmp = `${into}.unpacking`;
  await rm(tmp, { recursive: true, force: true });
  await mkdir(tmp, { recursive: true });
  // tar unpacks .tar.gz everywhere, and .zip too on Windows and macOS (bsdtar)
  await new Promise<void>((resolve, reject) =>
    execFile("tar", ["-xf", part, "-C", tmp], (e, _out, err) =>
      e ? reject(new Error(`Could not unpack ${build.file}: ${String(err).trim() || e.message}`)) : resolve(),
    ),
  );
  if (process.platform !== "win32") {
    for (const name of ["llama-server", "llama-fit-params", "llama-cli", "llama-bench"]) {
      const bin = await findFile(tmp, name);
      if (bin) await chmod(bin, 0o755);
    }
  }
  await rm(into, { recursive: true, force: true });
  await rename(tmp, into);
  await rm(part, { force: true });
  const server = await findFile(into, exe("llama-server"));
  if (!server) throw new Error(`${build.file} has no llama-server in it`);
  await writeFile(join(dir, "current.json"), `${JSON.stringify({ tag: build.tag, server })}\n`);
  for (const e of await readdir(dir, { withFileTypes: true })) {
    if (e.isDirectory() && /^b\d+$/.test(e.name) && e.name !== build.tag)
      await rm(join(dir, e.name), { recursive: true, force: true }).catch(() => {});
  }
  return server;
}

async function fetchResuming(f: Build, part: string, onBytes: (n: number) => void, signal: AbortSignal) {
  for (let attempt = 0; ; attempt++) {
    const have = existsSync(part) ? (await stat(part)).size : 0;
    if (have === f.size) return onBytes(have);
    if (have > f.size) await rm(part);
    try {
      const res = await fetch(f.url, { headers: have ? { Range: `bytes=${have}-` } : {}, signal });
      if (!res.ok || !res.body) throw new Error(`${res.status} ${res.statusText}`);
      const resumed = res.status === 206;
      const out = createWriteStream(part, { flags: resumed ? "a" : "w" });
      let got = resumed ? have : 0;
      onBytes(got);
      for await (const chunk of res.body as unknown as AsyncIterable<Uint8Array>) {
        if (!out.write(chunk)) await new Promise<void>((r) => out.once("drain", () => r()));
        got += chunk.length;
        onBytes(got);
      }
      await new Promise<void>((resolve, reject) =>
        out.end((e?: Error | null) => (e ? reject(e) : resolve())),
      );
      if (got === f.size) return;
      throw new Error("the connection closed early");
    } catch (e) {
      if (signal.aborted) throw new Error("Download stopped", { cause: e });
      if (attempt >= 5)
        throw new Error(`Could not download ${f.file}: ${(e as Error).message}`, { cause: e });
      await new Promise((r) => setTimeout(r, 2000 * (attempt + 1))); // then resume where it stopped
    }
  }
}
