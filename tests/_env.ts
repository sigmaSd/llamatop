// Imported first by every test that touches files: a scratch folder per test worker, under node_modules/.cache,
// so tests never read or write the real settings, models or pi's / opencode's configs.

import { chmodSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { type GgufTensor, writeGguf } from "../src/gguf.ts";

// fileURLToPath, not .pathname: on Windows that gives "/D:/…"
const base = fileURLToPath(new URL("../node_modules/.cache/llamatop-tests/", import.meta.url));
export const TMP = `${base}worker-${process.env.VITEST_POOL_ID ?? 0}`;

// A home folder of the tests' own: llamatop writes pi's and opencode's configs (~/.pi, ~/.config/opencode) as
// runs change, and looks for models in ~/.cache and ~/models — never the real ones from a test.
export const HOME = join(TMP, "home");
rmSync(HOME, { recursive: true, force: true });
mkdirSync(HOME, { recursive: true });
process.env.HOME = HOME;
process.env.USERPROFILE = HOME; // where Windows looks (os.homedir())

/** The stand-in llama-server (tests/fake-llama-server.mjs), runnable. */
export const FAKE_SERVER = fileURLToPath(new URL("./fake-llama-server.mjs", import.meta.url));
chmodSync(FAKE_SERVER, 0o755);

/** A fresh, empty folder for one test. */
export function scratch(name: string) {
  const dir = join(TMP, name);
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  return dir;
}

/** A small model file: a GGUF header saying what it is, no weights. */
export function fakeModel(
  path: string,
  meta: Record<string, string | number | boolean | string[] | number[] | boolean[]> = {},
  tensors: number | GgufTensor[] = 1,
) {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(
    path,
    writeGguf(
      {
        "general.architecture": "llama",
        "general.name": "Fake",
        "llama.context_length": 16384,
        "llama.block_count": 4,
        "llama.embedding_length": 256,
        "llama.attention.head_count": 4,
        "llama.attention.head_count_kv": 2,
        ...meta,
      },
      tensors,
    ),
  );
  return path;
}
