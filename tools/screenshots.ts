// Screenshots of llamatop for the README, the release notes and the website: Electron offscreen (no window
// shown), light and dark, at 2× for sharp text, on sample data (tools/sample.ts: made-up models, a stand-in
// llama.cpp build), never the user's own. The scratch folder's path is shown as /home/alex.
//   TMPDIR=~/dev/tmp npx electron tools/screenshots.ts [out-dir]      (default docs/screenshots)
// Edit SHOTS for the release at hand. No top-level await before the app is ready: Electron would hang.

import { app, BrowserWindow, nativeTheme } from "electron";
import { type ChildProcess, spawn } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { stage } from "./sample.ts";

interface Shot {
  name: string;
  /** The view to open (app/ui/main.ts View), by run name for a run. */
  view: { kind: string; run?: string; model?: string };
  theme: "light" | "dark";
  /** Runs started first (by name). */
  start?: string[];
  /** The run measured first (its speed test), and its Share panel opened. */
  measure?: boolean;
  share?: boolean;
  /** Scroll the main column to the element matching this selector. */
  scrollTo?: string;
  /** Where the element goes: the top (default) or the middle. */
  block?: "start" | "center";
  /** The window's width for this one (WIDTH otherwise). */
  width?: number;
  /** The run page's sections open in it (app/ui/main.ts section), by key; none by default. */
  open?: string[];
}
const SHOTS: Shot[] = [
  { name: "run-dark", view: { kind: "run", run: "qwen3.5-9b" }, theme: "dark", start: ["qwen3.5-9b"] },
  { name: "run-light", view: { kind: "run", run: "qwen3.5-9b" }, theme: "light" },
  { name: "fit-dark", view: { kind: "run", run: "qwen3.8-27b" }, theme: "dark" },
  { name: "fit-light", view: { kind: "run", run: "qwen3.8-27b" }, theme: "light" },
  {
    name: "sections-dark",
    view: { kind: "run", run: "qwen3.8-27b" },
    theme: "dark",
  },
  {
    name: "speech-model-dark",
    view: { kind: "model", model: "cohere-transcribe-2.0-Q4_K_M.gguf" },
    theme: "dark",
  },
  {
    name: "wide-dark",
    view: { kind: "run", run: "qwen3.5-9b" },
    theme: "dark",
    start: ["qwen3.5-9b"],
    open: ["speed"],
  },
  {
    name: "sections-light",
    view: { kind: "run", run: "qwen3.8-27b" },
    theme: "light",
  },
  { name: "memory-dark", view: { kind: "run", run: "gemma-4-26b" }, theme: "dark", scrollTo: "#memory" },
  {
    name: "where-dark",
    view: { kind: "run", run: "qwen3.5-9b" },
    theme: "dark",
    scrollTo: "#memory",
    block: "center",
  },
  { name: "cards-dark", view: { kind: "settings" }, theme: "dark", scrollTo: '[data-f="keep-awake"]' },
  {
    name: "builds-dark",
    view: { kind: "settings" },
    theme: "dark",
    scrollTo: 'input[name="default-binary"]',
    block: "center",
  },
  {
    name: "speech-dark",
    view: { kind: "settings" },
    theme: "dark",
    scrollTo: '[data-f="speech-model"]',
    block: "center",
  },
  {
    name: "one-run-dark",
    view: { kind: "settings" },
    theme: "dark",
    scrollTo: '[data-f="one-run"]',
    block: "center",
  },
  {
    name: "unload-after-dark",
    view: { kind: "settings" },
    theme: "dark",
    scrollTo: '[data-f="unload-after"]',
    block: "center",
  },
  {
    name: "conversations-dark",
    view: { kind: "settings" },
    theme: "dark",
    scrollTo: '[data-f="disk-cache"]',
    block: "center",
  },
  {
    name: "conversations-light",
    view: { kind: "settings" },
    theme: "light",
    scrollTo: '[data-f="disk-cache"]',
    block: "center",
  },
  {
    name: "skill-dark",
    view: { kind: "settings" },
    theme: "dark",
    scrollTo: '[data-f="skill"]',
    block: "center",
  },
  {
    name: "log-dark",
    view: { kind: "run", run: "qwen3.5-9b" },
    theme: "dark",
    start: ["qwen3.5-9b"],
    scrollTo: "#log",
    block: "center",
  },
  {
    name: "draft-dark",
    view: { kind: "run", run: "gemma-4-26b" },
    theme: "dark",
    scrollTo: ".card.guess",
    block: "center",
    open: ["model", "speed"],
  },
  {
    name: "draft-model-light",
    view: { kind: "run", run: "gemma-4-26b" },
    theme: "light",
    open: ["model"],
  },
  {
    name: "guesses-dark",
    view: { kind: "run", run: "qwen3.8-27b" },
    theme: "dark",
    scrollTo: ".card.guess",
    block: "center",
    open: ["speed"],
  },
  {
    name: "guesses-light",
    view: { kind: "run", run: "qwen3.8-27b" },
    theme: "light",
    scrollTo: ".card.guess",
    block: "center",
    open: ["speed"],
  },
  {
    name: "speed-dark",
    view: { kind: "run", run: "qwen3.5-9b" },
    theme: "dark",
    measure: true,
    scrollTo: '[data-f="bench"]',
    block: "center",
  },
  {
    name: "share-dark",
    view: { kind: "run", run: "qwen3.5-9b" },
    theme: "dark",
    share: true,
    scrollTo: ".log.share",
    block: "center",
  },
  {
    name: "cards-pick-dark",
    view: { kind: "run", run: "qwen3.8-27b" },
    theme: "dark",
    scrollTo: ".card.cards",
    block: "center",
    open: ["memory"],
  },
];
const WIDTH = 1600,
  HEIGHT = 800,
  ZOOM = 2;
const SAMPLE_HOME = "/home/alex";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const out = process.argv.slice(2).find((a) => !a.startsWith("-")) ?? join(ROOT, "docs", "screenshots");
const dir = join(tmpdir(), "llamatop-sample");
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** llamatop (tools/dev.ts) on the sample data; resolves with the link it prints. */
function startLlamatop(
  home: string,
  state: string,
  bin: string,
): Promise<{ link: string; child: ChildProcess }> {
  const pkg = JSON.parse(readFileSync(join(ROOT, "package.json"), "utf8")) as { version: string };
  const child = spawn(
    "node",
    [join(ROOT, "tools", "dev.ts"), `--state=${state}`, `--version=${pkg.version}`],
    {
      // its HOME and PATH: the sample's models and build, not the user's
      env: {
        ...process.env,
        HOME: home,
        PATH: [bin, dirname(process.execPath), "/usr/bin", "/bin"].join(delimiter),
      },
      stdio: ["ignore", "pipe", "inherit"],
    },
  );
  return new Promise((resolve, reject) => {
    child.once("exit", (code) => reject(new Error(`tools/dev.ts exited (${code})`)));
    child.stdout?.on("data", (b: Buffer) => {
      const m = /llamatop: (\S+)/.exec(b.toString());
      if (m) resolve({ link: m[1], child });
    });
  });
}

async function main() {
  const { home, state, bin } = stage(dir);
  const { link, child } = await startLlamatop(home, state, bin);
  try {
    mkdirSync(out, { recursive: true });
    const win = new BrowserWindow({
      show: false,
      width: WIDTH * ZOOM,
      height: HEIGHT * ZOOM,
      webPreferences: { offscreen: true, zoomFactor: ZOOM, sandbox: true, contextIsolation: true },
    });
    win.setContentSize(WIDTH * ZOOM, HEIGHT * ZOOM); // the constructor clamps the size to the screen's
    await win.loadURL(link); // the ?k= key becomes the guard's cookie in this session
    const origin = new URL(link).origin;
    const js = <T>(code: string) => win.webContents.executeJavaScript(code) as Promise<T>;
    const runs = await js<{ id: string; name: string }[]>(
      `fetch("/api/state").then((r) => r.json()).then((s) => s.runs)`,
    );
    const models = await js<{ path: string; file: string }[]>(
      `fetch("/api/state").then((r) => r.json()).then((s) => s.models)`,
    );
    const id = (name: string) => runs.find((r) => r.name === name)?.id;

    for (const shot of SHOTS) {
      for (const name of shot.start ?? []) {
        await js(
          `fetch("/api/run-start", { method: "POST", headers: { "content-type": "application/json", "x-llamatop": "1" }, body: JSON.stringify({ id: ${JSON.stringify(id(name))} }) })`,
        );
        await sleep(2500); // loaded, its log written, a speed read from /metrics
      }
      if (shot.measure)
        await js(`(async () => {
          const headers = { "content-type": "application/json", "x-llamatop": "1" };
          await fetch("/api/run-bench", { method: "POST", headers, body: JSON.stringify({ id: ${JSON.stringify(id(shot.view.run ?? ""))} }) });
          do await new Promise((r) => setTimeout(r, 500));
          while ((await (await fetch("/api/state")).json()).bench);
        })()`);
      win.setContentSize((shot.width ?? WIDTH) * ZOOM, HEIGHT * ZOOM);
      nativeTheme.themeSource = shot.theme; // the page's prefers-color-scheme
      const view = shot.view.run
        ? { kind: "run", id: id(shot.view.run) }
        : shot.view.model
          ? { kind: "model", path: models.find((m) => m.file === shot.view.model)?.path }
          : { kind: shot.view.kind };
      await js(`sessionStorage.setItem("view", ${JSON.stringify(JSON.stringify(view))})`);
      const opened = shot.view.run && shot.open ? { [id(shot.view.run)!]: shot.open } : {};
      await js(`localStorage.setItem("opened", ${JSON.stringify(JSON.stringify(opened))})`);
      await win.loadURL(`${origin}/`);
      await sleep(2000); // the state read, the fit asked, transitions settled
      if (shot.share) await js(`document.querySelector('[data-f="share"]')?.click()`);
      if (shot.scrollTo)
        await js(
          `document.querySelector(${JSON.stringify(shot.scrollTo)})?.scrollIntoView({ block: ${JSON.stringify(shot.block ?? "start")} })`,
        );
      // the scratch folder's path, as a reader's home folder
      await js(`(() => {
        const from = ${JSON.stringify(home)}, to = ${JSON.stringify(SAMPLE_HOME)}, short = ${JSON.stringify(home.replace(process.env.HOME ?? "", "~"))};
        const own = ${JSON.stringify(state.replace(process.env.HOME ?? "", "~"))}; // llamatop's files, beside the sample's home
        const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        for (let n; (n = w.nextNode()); )
          n.nodeValue = n.nodeValue.replaceAll(from, to).replaceAll(short, "~").replaceAll(own, "~/.config/llamatop/state");
        for (const i of document.querySelectorAll("input, textarea, option")) {
          if (i.value) i.value = i.value.replaceAll(from, to);
          if (i.placeholder) i.placeholder = i.placeholder.replaceAll(from, to).replaceAll(short, "~");
        }
      })()`);
      await sleep(300);
      const image = await win.webContents.capturePage();
      const file = join(out, `${shot.name}.png`);
      writeFileSync(file, image.toPNG());
      console.log(file);
    }
  } finally {
    child.kill("SIGTERM");
  }
  app.quit();
}

app
  .whenReady()
  .then(main)
  .catch((e: Error) => {
    console.error(e);
    app.exit(1);
  });
