// Handing runs to the coding agents: pi (~/.pi/agent/models.json) and opencode (~/.config/opencode/
// opencode.json). Each gets one provider of llamatop's own ("llamatop" unless changed in Settings) pointing at
// the gateway, listing the runs marked for it, written as soon as the runs change (src/core.ts syncClients).
// Only that provider is written: the file's other contents, its comments and its layout stay as they are
// (jsonc-parser edits the text in place). The file as it was before llamatop first changed it is kept next to it
// (<file>.llamatop-backup).
//
// Providers of the user's own that also point at the gateway are reported (they list models by hand, often
// stale ones), and can be removed.

import { existsSync, mkdirSync, readFileSync, renameSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { applyEdits, type FormattingOptions, modify, parse, type ParseError } from "jsonc-parser";
import type { ModelFile } from "./models.ts";
import type { Run } from "./runs.ts";

export type Client = "pi" | "opencode";
export const CLIENTS: Client[] = ["pi", "opencode"];

export function defaultConfigPath(client: Client, home = homedir()): string {
  if (client === "pi") return join(home, ".pi", "agent", "models.json");
  const dir = join(home, ".config", "opencode");
  return existsSync(join(dir, "opencode.jsonc")) ? join(dir, "opencode.jsonc") : join(dir, "opencode.json");
}

export interface Gateway {
  url: string; // http://127.0.0.1:9931/v1
  key: string;
}

/** What clients are told about a run: its context, whether it sees images, thinks, calls tools. */
export interface RunFacts {
  run: Run;
  model: ModelFile | undefined;
}

const context = ({ run, model }: RunFacts) => Number(run.options.ctx) || model?.contextLength || 0;

/** pi's provider: https://github.com/earendil-works/pi docs/models-configuration.md */
function piProvider(runs: RunFacts[], gw: Gateway) {
  return {
    baseUrl: gw.url,
    api: "openai-completions",
    apiKey: gw.key,
    models: runs.map((f) => ({
      id: f.run.name,
      name: `${f.run.name} (llamatop)`,
      input: f.run.mmproj ? ["text", "image"] : ["text"],
      ...(f.run.caps.reasoning ? { reasoning: true } : {}),
      ...(f.run.caps.reasoning && f.model?.efforts
        ? { thinkingLevelMap: thinkingLevels(f.model.efforts) }
        : {}),
      // pi asks for 16 384 tokens of output by default: more than a small context holds
      ...(context(f) ? { contextWindow: context(f), maxTokens: Math.min(16384, context(f)) } : {}),
    })),
  };
}

/**
 * pi's thinking levels for a model whose template names its efforts: the ones it takes, sent as they are, and the
 * others hidden, so pi never asks for one llama-server refuses (pi's default, medium, isn't one of Qwen4's).
 */
function thinkingLevels(efforts: string[]) {
  const has = (l: string) => efforts.includes(l);
  return {
    ...(has("off") ? { off: "off" } : has("none") ? { off: "none" } : {}),
    ...Object.fromEntries(
      (["minimal", "low", "medium", "high", "xhigh", "max"] as const).map((l) => [l, has(l) ? l : null]),
    ),
  };
}

/** opencode's provider, through the AI SDK's OpenAI-compatible package. */
function opencodeProvider(runs: RunFacts[], gw: Gateway) {
  return {
    npm: "@ai-sdk/openai-compatible",
    name: "llamatop",
    options: { baseURL: gw.url, apiKey: gw.key },
    models: Object.fromEntries(
      runs.map((f) => [
        f.run.name,
        {
          name: `${f.run.name} (llamatop)`,
          ...(f.run.caps.reasoning ? { reasoning: true } : {}),
          ...(f.run.caps.tools ? { tool_call: true } : {}),
          ...(f.run.mmproj
            ? { attachment: true, modalities: { input: ["text", "image"], output: ["text"] } }
            : {}),
          ...(context(f) ? { limit: { context: context(f), output: Math.min(32768, context(f)) } } : {}),
        },
      ]),
    ),
  };
}

const ROOT: Record<Client, string> = { pi: "providers", opencode: "provider" };

export interface ClientPlan {
  client: Client;
  path: string;
  exists: boolean;
  /** The file's text now, and as it would be. */
  before: string;
  after: string;
  changed: boolean;
  /** Runs listed. */
  runs: string[];
  /** The user's own providers pointing at the gateway's port, with their model ids. */
  others: { id: string; models: string[] }[];
  error: string;
}

const FORMAT: FormattingOptions = { insertSpaces: true, tabSize: 2, eol: "\n" };

function detectFormat(text: string): FormattingOptions {
  const indent = text.match(/\n([ \t]+)"/)?.[1] ?? "  ";
  return indent.startsWith("\t") ? { ...FORMAT, insertSpaces: false } : { ...FORMAT, tabSize: indent.length };
}

/** What writing `client`'s config would change. */
export function planClient(
  client: Client,
  path: string,
  providerId: string,
  runs: RunFacts[],
  gw: Gateway,
): ClientPlan {
  const exists = existsSync(path);
  const before = exists ? readFileSync(path, "utf8") : "";
  const plan: ClientPlan = {
    client,
    path,
    exists,
    before,
    after: before,
    changed: false,
    runs: runs.map((r) => r.run.name),
    others: [],
    error: "",
  };
  const errors: ParseError[] = [];
  const doc = (before.trim() ? parse(before, errors, { allowTrailingComma: true }) : {}) as Record<
    string,
    unknown
  > | null;
  if (errors.length || !doc || typeof doc !== "object") {
    plan.error = `${path} is not valid JSON: fix it by hand first`;
    return plan;
  }
  const port = new URL(gw.url).port;
  const providers = (doc[ROOT[client]] ?? {}) as Record<string, Record<string, unknown>>;
  for (const [id, p] of Object.entries(providers)) {
    if (id === providerId || !p || typeof p !== "object") continue;
    const url = String(p.baseUrl ?? (p.options as Record<string, unknown> | undefined)?.baseURL ?? "");
    if (!/^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])/.test(url) || !url.includes(`:${port}`)) continue;
    const models = p.models;
    plan.others.push({
      id,
      models: Array.isArray(models)
        ? models.map((m) => String((m as { id?: unknown }).id ?? ""))
        : Object.keys((models as object | undefined) ?? {}),
    });
  }
  const value = runs.length
    ? client === "pi"
      ? piProvider(runs, gw)
      : opencodeProvider(runs, gw)
    : undefined;
  // nothing to list and nothing of ours there: the file stays as it is (and isn't made)
  if (!value && providers[providerId] === undefined) return plan;
  const base = before.trim()
    ? before
    : client === "opencode"
      ? '{\n  "$schema": "https://opencode.ai/config.json"\n}\n'
      : "{}\n";
  const edits = modify(base, [ROOT[client], providerId], value, { formattingOptions: detectFormat(base) });
  plan.after = applyEdits(base, edits);
  plan.changed = plan.after !== before;
  return plan;
}

/** `text` with the provider `id` taken out (one of the user's own, made stale by llamatop's). */
export function withoutProvider(client: Client, text: string, id: string): string {
  const doc = parse(text, [], { allowTrailingComma: true }) as Record<
    string,
    Record<string, unknown> | undefined
  > | null;
  if (!doc || typeof doc !== "object" || doc[ROOT[client]]?.[id] === undefined) return text; // not there
  return applyEdits(
    text,
    modify(text, [ROOT[client], id], undefined, { formattingOptions: detectFormat(text) }),
  );
}

/**
 * Write `text` to `path` through a temporary file. The first time llamatop changes a file, the file as it was is
 * kept as <path>.llamatop-backup — never overwritten after: later writes only change llamatop's own provider, and
 * a backup of llamatop's previous write would be worth nothing.
 */
export function writeConfig(path: string, text: string) {
  let mode = 0o644;
  mkdirSync(dirname(path), { recursive: true }); // pi or opencode may never have run here
  if (existsSync(path)) {
    mode = statSync(path).mode & 0o777;
    const backup = `${path}.llamatop-backup`;
    if (!existsSync(backup)) writeFileSync(backup, readFileSync(path), { mode });
  }
  const tmp = `${path}.llamatop-${process.pid}`;
  writeFileSync(tmp, text, { mode });
  renameSync(tmp, path);
}
