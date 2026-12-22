import { scratch } from "./_env.ts";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parse } from "jsonc-parser";
import { expect, test } from "vite-plus/test";
import { planClient, withoutProvider, writeConfig } from "../src/clients.ts";
import type { ModelFile } from "../src/models.ts";
import type { Run } from "../src/runs.ts";

const gw = { url: "http://127.0.0.1:9931/v1", key: "k3y" };
const run = (name: string, over: Partial<Run> = {}): Run => ({
  id: name,
  name,
  model: "/m/x.gguf",
  mmproj: "",
  draft: "",
  loras: [],
  binary: "",
  options: { ctx: 32768 },
  extraArgs: "",
  env: {},
  onDemand: true,
  exclusive: false,
  clients: { pi: true, opencode: true },
  caps: { tools: true, reasoning: true },
  ...over,
});

const OPENCODE = `{
  "$schema": "https://opencode.ai/config.json",
  // my plugins
  "plugin": ["/home/me/plugin"],
  "provider": {
    "llamacpp": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:9931/v1" },
      "models": { "old-model.gguf": { "name": "Old" } }
    },
    "cerebras": { "models": {} }
  }
}
`;

test("clients: opencode gets llamatop's provider; comments, other providers and layout stay", () => {
  const dir = scratch("opencode");
  const path = join(dir, "opencode.json");
  writeFileSync(path, OPENCODE);
  const plan = planClient(
    "opencode",
    path,
    "llamatop",
    [{ run: run("qwen-64k", { mmproj: "/m/p.gguf" }), model: undefined }],
    gw,
  );
  expect(plan.changed).toBe(true);
  expect(plan.after).toContain("// my plugins");
  expect(plan.after.startsWith(OPENCODE.split('"cerebras"')[0])).toBe(true);
  const doc = parse(plan.after) as {
    provider: Record<string, { options: unknown; models: Record<string, unknown> }>;
  };
  expect(Object.keys(doc.provider)).toEqual(["llamacpp", "cerebras", "llamatop"]);
  expect(doc.provider.llamatop.options).toEqual({ baseURL: gw.url, apiKey: "k3y" });
  expect(doc.provider.llamatop.models["qwen-64k"]).toEqual({
    name: "qwen-64k (llamatop)",
    reasoning: true,
    tool_call: true,
    attachment: true,
    modalities: { input: ["text", "image"], output: ["text"] },
    limit: { context: 32768, output: 32768 },
  });
  // the user's own provider on the gateway's port is pointed out, with its (stale) models
  expect(plan.others).toEqual([{ id: "llamacpp", models: ["old-model.gguf"] }]);
  const cleaned = withoutProvider("opencode", plan.after, "llamacpp");
  expect(Object.keys((parse(cleaned) as { provider: object }).provider)).toEqual(["cerebras", "llamatop"]);
});

test("clients: pi's models.json is made when missing; no runs left removes the provider", () => {
  const dir = scratch("pi");
  const path = join(dir, "models.json");
  const plan = planClient("pi", path, "llamatop", [{ run: run("a"), model: undefined }], gw);
  expect(plan.exists).toBe(false);
  expect(parse(plan.after)).toEqual({
    providers: {
      llamatop: {
        baseUrl: gw.url,
        api: "openai-completions",
        apiKey: "k3y",
        models: [
          {
            id: "a",
            name: "a (llamatop)",
            input: ["text"],
            reasoning: true,
            contextWindow: 32768,
            maxTokens: 16384,
          },
        ],
      },
    },
  });
  writeConfig(path, plan.after);
  expect(existsSync(`${path}.llamatop-backup`)).toBe(false); // nothing was there to keep
  const empty = planClient("pi", path, "llamatop", [], gw);
  expect(parse(empty.after)).toEqual({ providers: {} });
  writeConfig(path, empty.after);
  expect(readFileSync(`${path}.llamatop-backup`, "utf8")).toBe(plan.after);
  // later writes keep that first backup: the file as it was before llamatop changed it
  writeConfig(path, "{}\n");
  expect(readFileSync(`${path}.llamatop-backup`, "utf8")).toBe(plan.after);
});

test("clients: a config that isn't valid JSON is left alone", () => {
  const dir = scratch("bad");
  writeFileSync(join(dir, "models.json"), "{ nope");
  const plan = planClient("pi", join(dir, "models.json"), "llamatop", [], gw);
  expect(plan.error).toMatch(/not valid JSON/);
  expect(plan.changed).toBe(false);
});

test("clients: pi offers only the thinking levels a model's template takes (Qwen4 has no medium)", () => {
  const qwen4 = { efforts: ["xhigh", "high", "low", "off"] } as ModelFile;
  const plan = planClient(
    "pi",
    join(scratch("pi-levels"), "models.json"),
    "llamatop",
    [
      { run: run("qwen4"), model: qwen4 },
      { run: run("other"), model: {} as ModelFile }, // its template takes any effort: pi's own levels
    ],
    gw,
  );
  const [q, o] = (parse(plan.after) as { providers: { llamatop: { models: Record<string, unknown>[] } } })
    .providers.llamatop.models;
  expect(q.thinkingLevelMap).toEqual({
    off: "off",
    minimal: null,
    low: "low",
    medium: null,
    high: "high",
    xhigh: "xhigh",
    max: null,
  });
  expect(o.thinkingLevelMap).toBeUndefined();
});
