// Speech to text's engine for the desktop app (src/speech.ts): acp-chat's speech-worker.mjs (given to Core as
// `speechWorker`: shell/electron/main.ts), and the packages it imports, which can't be bundled as they load native libraries:
// transcribe-cpp, koffi (its FFI), and each one's prebuilt package for the system (@transcribe-cpp/<tuple>,
// @koromix/koffi-<platform>-<arch>), where Node finds them from the worker: node_modules beside it.
//
//   dist/speech/<platform>-<arch>/speech-worker.mjs
//   dist/speech/<platform>-<arch>/node_modules/   one folder per system whose native packages pnpm installed:
//                                                 builder.yml copies the one it builds for into the package
//                                                 (dist/speech/, unpacked from the archive); `vp run dev`
//                                                 from the checkout uses this computer's
//
// pnpm installs only this computer's native packages; for another, `pnpm install --cpu=x64 --cpu=arm64`
// (macOS in CI: one runner builds both), and name the systems that must be there:
//   node tools/speech-modules.ts darwin-arm64 darwin-x64      (default: this computer's)

import { copyFileSync, cpSync, existsSync, readFileSync, realpathSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("../", import.meta.url));
const DIST = join(ROOT, "dist");

type Manifest = {
  name: string;
  version: string;
  os?: string[];
  cpu?: string[];
  optionalDependencies?: Record<string, string>;
};

const manifest = (dir: string) => JSON.parse(readFileSync(join(dir, "package.json"), "utf8")) as Manifest;

/** The folder of package `name` as Node finds it from `from` (node_modules upward), or null. */
function packageDir(name: string, from: string): string | null {
  for (let dir = from; ; dir = dirname(dir)) {
    const candidate = join(dir, "node_modules", name);
    if (existsSync(join(candidate, "package.json"))) return realpathSync(candidate);
    if (dirname(dir) === dir) return null;
  }
}

/** A package's native ones that are installed, by "<platform>-<arch>" (from their own os and cpu). */
function natives(dir: string): Map<string, string> {
  const found = new Map<string, string>();
  for (const name of Object.keys(manifest(dir).optionalDependencies ?? {})) {
    const native = packageDir(name, dir);
    if (!native) continue;
    const { os = [], cpu = [] } = manifest(native);
    for (const system of os) for (const arch of cpu) found.set(`${system}-${arch}`, native);
  }
  return found;
}

const acpChat = packageDir("@sigmasd/acp-chat", ROOT);
// llamatop's own dependency: acp-chat only names it as an optional peer
const transcribe = packageDir("transcribe-cpp", ROOT);
const koffi = transcribe && packageDir("koffi", transcribe);
if (!acpChat || !transcribe || !koffi) {
  console.error("speech-modules: transcribe-cpp or koffi isn't installed (pnpm install)");
  process.exit(1);
}

rmSync(join(DIST, "speech"), { recursive: true, force: true });

const libraries = natives(transcribe);
const ffi = natives(koffi);
const here = `${process.platform}-${process.arch}`;
const systems: string[] = [];
for (const [system, library] of libraries) {
  const binding = ffi.get(system);
  if (!binding) continue;
  const modules = join(DIST, "speech", system, "node_modules");
  const copy = (from: string, name: string, skip: string[] = []) =>
    cpSync(from, join(modules, name), {
      recursive: true,
      dereference: true,
      filter: (source) => !skip.includes(source.slice(from.length + 1)),
    });
  copy(transcribe, "transcribe-cpp", ["scripts"]);
  // its documentation, and the headers and sources it builds from: not what runs
  copy(koffi, "koffi", ["doc", "vendor", "cnoke.cjs"]);
  copy(binding, manifest(binding).name);
  copy(library, manifest(library).name);
  copyFileSync(join(acpChat, "dist", "speech-worker.mjs"), join(DIST, "speech", system, "speech-worker.mjs"));
  systems.push(system);
}
const wanted = process.argv.length > 2 ? process.argv.slice(2) : [here];
const missing = wanted.filter((system) => !systems.includes(system));
if (missing.length) {
  console.error(`speech-modules: no native packages for ${missing.join(", ")} (pnpm install --cpu=…)`);
  process.exit(1);
}
console.log(
  `speech-modules: acp-chat ${manifest(acpChat).version}'s worker, transcribe-cpp ${manifest(transcribe).version}, koffi ${manifest(koffi).version} for ${systems.join(", ")} (dist/speech)`,
);
