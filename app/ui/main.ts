// The window: one page showing what llamatop's core says (src/core.ts state(), through src/server.ts) and
// sending it the user's changes. No state of its own beyond which screen is open and what is being typed:
// after each change notice it reads the state again and redraws — the main column only when no field there
// has the focus (the live parts — status, speed, the start/stop button — are redrawn either way).
//
// Screens: a run (its model, build, flags, environment, clients, the command, its log), a model (what its
// header says, its runs), a new run (pick a model), settings, and pi / opencode (the change to their configs,
// shown before it's written).

import "./desktop.ts";
import type { Core } from "../../src/core.ts";
import { BENCHES, benchName } from "../../src/benches.ts";
import type { Fit } from "../../src/fit.ts";
import {
  CACHE_RAM_FLOOR,
  CACHE_RAM_HEADROOM,
  CACHE_RAM_MAX,
  OPTIONS,
  type Option,
  splitArgs,
} from "../../src/runs.ts";
import { isHostBuffer } from "../../src/processes.ts";
import { SITE } from "../../src/record.ts";
import { encode } from "uqr";

type State = ReturnType<Core["state"]>;
type RunView = State["runs"][number];
type ModelView = State["models"][number];
type Kid = Node | string | null | undefined | false;
type View =
  | { kind: "home" }
  | { kind: "run"; id: string }
  | { kind: "model"; path: string }
  | { kind: "new" }
  | { kind: "settings" }
  | { kind: "clients" };

// ------------------------------------------------------------------ small helpers

/** Build an element: h("button", { class: "go", onclick }, "Start"). */
function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Record<string, unknown> | null,
  ...kids: Kid[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props ?? {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v as EventListener);
    else if (k === "class") el.className = String(v);
    else if (k === "value") (el as unknown as HTMLInputElement).value = String(v);
    else if (k === "checked") (el as unknown as HTMLInputElement).checked = !!v;
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const kid of kids) if (kid !== null && kid !== undefined && kid !== false) el.append(kid);
  return el;
}

const ICONS: Record<string, string> = {
  play: '<path d="M7 5v14l11-7z"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="1.5"/>',
  chevron: '<path d="m9 6 6 6-6 6"/>',
  copy: '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a1 1 0 0 1 1-1h10"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  trash: '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>',
  dup: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M4 16V6a2 2 0 0 1 2-2h10"/>',
  gear: '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/>',
  refresh: '<path d="M20 11a8 8 0 0 0-14.7-4.4M4 4v4h4M4 13a8 8 0 0 0 14.7 4.4M20 20v-4h-4"/>',
  folder: '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
  file: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>',
  gauge: '<path d="M4.5 18a9 9 0 1 1 15 0M12 13l4-4"/>',
  share: '<path d="M12 15V4M8 8l4-4 4 4M5 13v5a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-5"/>',
  link: '<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/>',
};
function icon(name: string) {
  const span = document.createElement("span");
  span.style.display = "inline-flex";
  span.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${ICONS[name] ?? ""}</svg>`; // our own markup only
  return span;
}

/** Bytes in binary GB, as memory is sold (a "16 GB" card is 16384 MiB), files included so the figures add up. */
const GB = (n: number) =>
  n >= 2 ** 30 ? `${(n / 2 ** 30).toFixed(1)} GB` : `${n > 0 ? Math.max(1, Math.round(n / 2 ** 20)) : 0} MB`;
/** llama-fit-params's MiB, the same way. */
const mib = (n: number) => GB(n * 2 ** 20);
const tokens = (n: number) => n.toLocaleString("en-US");
const stem = (file: string) => file.replace(/-\d{5}-of-\d{5}\.gguf$/i, "").replace(/\.gguf$/i, "");
const shortPath = (p: string) => p.replace(/^\/home\/[^/]+/, "~");

async function get<T>(path: string): Promise<T> {
  const r = await fetch(path);
  const body = (await r.json()) as T & { error?: string };
  if (!r.ok) throw new Error(body.error ?? r.statusText);
  return body;
}
async function post<T = unknown>(name: string, body: unknown = {}): Promise<T> {
  const r = await fetch(`/api/${name}`, {
    method: "POST",
    headers: { "content-type": "application/json", "x-llamatop": "1" },
    body: JSON.stringify(body),
  });
  const out = (await r.json()) as T & { error?: string };
  if (!r.ok) throw new Error(out.error ?? r.statusText);
  return out;
}

let toastTimer: ReturnType<typeof setTimeout> | undefined;
function toast(text: string, bad = false) {
  const el = document.getElementById("toast")!;
  el.textContent = text;
  el.className = bad ? "bad" : "";
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), bad ? 6000 : 2500);
}
/** Do `work`; its error, if any, shown in a toast; then the state read again. */
async function act(work: () => Promise<unknown>, done?: string) {
  try {
    await work();
    if (done) toast(done);
  } catch (e) {
    toast((e as Error).message, true);
  }
  await refresh(true);
}
async function copy(text: string, what = "Copied") {
  try {
    await navigator.clipboard.writeText(text);
    toast(what);
  } catch (e) {
    toast(`Could not copy: ${(e as Error).message}`, true);
  }
}

// ------------------------------------------------------------------ state

let state: State | null = null;
let view: View = { kind: "home" };
try {
  view = (JSON.parse(sessionStorage.getItem("view") ?? "null") as View | null) ?? view;
} catch {
  /* a fresh window */
}
function go(v: View) {
  view = v;
  try {
    sessionStorage.setItem("view", JSON.stringify(v));
  } catch {
    /* not worth failing for */
  }
  renderSide();
  renderMain();
  document.getElementById("main")!.scrollTop = 0;
}

async function refresh(force = false) {
  try {
    state = await get<State>("/api/state");
  } catch (e) {
    toast(`llamatop isn't answering: ${(e as Error).message}`, true);
    return;
  }
  const t = state.settings.theme;
  if (t === "auto") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = t;
  renderTop();
  renderSide();
  const main = document.getElementById("main")!;
  const busy = main.contains(document.activeElement) && document.activeElement?.matches("input, select");
  if (force || !busy) renderMain();
  else renderLive();
}

let refreshTimer: ReturnType<typeof setTimeout> | undefined;
const events = new EventSource("/api/events");
events.onmessage = () => {
  clearTimeout(refreshTimer);
  refreshTimer = setTimeout(() => void refresh(), 80);
};

// ------------------------------------------------------------------ top bar and side

function renderTop() {
  if (!state) return;
  document.getElementById("version")!.textContent = state.version;
  const gw = document.getElementById("gateway") as HTMLButtonElement;
  gw.replaceChildren(
    h("span", { class: `dot ${state.gateway.up ? "ready" : "failed"}` }),
    state.gateway.up ? `127.0.0.1:${state.gateway.port}` : "Gateway off",
  );
  gw.className = `chip ghost${state.gateway.up ? "" : " bad"}`;
  gw.onclick = () => go({ kind: "settings" });
  const scan = document.getElementById("rescan") as HTMLButtonElement;
  scan.replaceChildren(icon("refresh"), state.scanning ? "Looking…" : "");
  scan.disabled = state.scanning;
  scan.onclick = () => act(() => post("scan"));
  const s = document.getElementById("settings-button") as HTMLButtonElement;
  s.replaceChildren(icon("gear"));
  s.title = "Settings";
  s.onclick = () => go({ kind: "settings" });
}

function phaseOf(run: RunView) {
  return run.status?.phase ?? "stopped";
}

/** The run being dragged in the sidebar: the sidebar isn't redrawn meanwhile (a redraw would cancel the drag). */
let draggedRun: string | null = null;

/** Move the run `id` before (or after) the run `target`, and save the order. */
function moveRun(id: string, target: string, after: boolean) {
  const ids = state!.runs.map((r) => r.id).filter((x) => x !== id);
  const at = ids.indexOf(target);
  if (at < 0) return;
  ids.splice(after ? at + 1 : at, 0, id);
  if (ids.join() === state!.runs.map((r) => r.id).join()) return; // dropped where it was
  void act(() => post("runs-order", { ids }));
}

function renderSide() {
  if (!state || draggedRun) return;
  const side = document.getElementById("side")!;
  const clearMarks = () =>
    side
      .querySelectorAll(".drop-before, .drop-after")
      .forEach((el) => el.classList.remove("drop-before", "drop-after"));
  const runs = state.runs.map((run, i) => {
    const model = state!.models.find((m) => m.path === run.model);
    // where a dragged run would land on this one: before it in its top half, after it in its bottom half
    const half = (e: DragEvent) => {
      const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
      return e.clientY > r.top + r.height / 2;
    };
    return h(
      "button",
      {
        class: `item${view.kind === "run" && view.id === run.id ? " on" : ""}`,
        onclick: () => go({ kind: "run", id: run.id }),
        title: `${run.status?.error || run.command}\n\nDrag (or Alt+↑/↓) to reorder`,
        draggable: "true",
        "data-run": run.id,
        ondragstart: (e: DragEvent) => {
          draggedRun = run.id;
          e.dataTransfer?.setData("text/x-llamatop-run", run.id);
          if (e.dataTransfer) e.dataTransfer.effectAllowed = "move";
          (e.currentTarget as HTMLElement).classList.add("dragging");
        },
        ondragover: (e: DragEvent) => {
          if (!draggedRun || draggedRun === run.id) return;
          e.preventDefault();
          const after = half(e);
          clearMarks();
          (e.currentTarget as HTMLElement).classList.add(after ? "drop-after" : "drop-before");
        },
        ondrop: (e: DragEvent) => {
          if (!draggedRun || draggedRun === run.id) return;
          e.preventDefault();
          const id = draggedRun;
          draggedRun = null;
          moveRun(id, run.id, half(e));
        },
        ondragend: () => {
          draggedRun = null;
          renderSide(); // the redraws held back while dragging
        },
        onkeydown: (e: KeyboardEvent) => {
          if (!e.altKey || (e.key !== "ArrowUp" && e.key !== "ArrowDown")) return;
          e.preventDefault();
          const next = state!.runs[i + (e.key === "ArrowUp" ? -1 : 1)];
          if (next) moveRun(run.id, next.id, e.key === "ArrowDown");
        },
      },
      h("span", { class: `dot ${phaseOf(run)}` }),
      h(
        "span",
        { class: "grow" },
        h("span", { class: "name" }, run.name),
        h(
          "span",
          { class: "sub" },
          run.missing
            ? "model missing"
            : `${model?.quant ?? ""} · ${run.context ? `${tokens(run.context)} ctx` : ""}`,
          // the answer under way, else the last one (what's felt), else the average since it started, else its
          // average over the earlier starts (kept while it's stopped, to remember how fast it is)
          ((tps) => (tps ? ` · ${tps} tok/s` : ""))(
            (run.status?.phase === "ready" &&
              (run.status.last?.now || run.status.last?.writing || run.status.speed.predicted)) ||
              run.speed?.writing,
          ),
        ),
      ),
    );
  });
  // the models, then the speech models (speech to text, src/speech.ts) and the voices (src/voice.ts): not runs, one
  // of each in use
  const models = [
    ...state.models.filter((m) => m.kind === "model"),
    ...state.models.filter((m) => m.kind === "speech"),
    ...state.models.filter((m) => m.kind === "voice"),
  ].map((m) => {
    const n = state!.runs.filter((r) => r.model === m.path).length;
    const what =
      m.kind === "speech"
        ? `speech · ${m.quant} · ${GB(m.size)}${state!.speech?.path === m.path ? " · in use" : ""}`
        : m.kind === "voice"
          ? `voice · ${m.quant} · ${GB(m.size)}${state!.voice?.path === m.path ? " · in use" : ""}`
          : `${m.quant} · ${GB(m.size)}${m.voice ? " · speaks" : m.mmproj.length ? " · vision" : ""}${n ? ` · ${n} run${n > 1 ? "s" : ""}` : ""}`;
    return h(
      "button",
      {
        class: `item${view.kind === "model" && view.path === m.path ? " on" : ""}`,
        onclick: () => go({ kind: "model", path: m.path }),
        title: m.path,
      },
      h(
        "span",
        { class: "grow" },
        h("span", { class: "name" }, stem(m.file)),
        h("span", { class: "sub" }, what),
      ),
    );
  });
  // a run that had the focus keeps it through the redraw (Alt+arrow moves it again)
  const focused = (document.activeElement as HTMLElement | null)?.dataset?.run;
  const search = state.search;
  side.replaceChildren(
    // an agent's search (src/search.ts) stops the runs for a while: said wherever the user is, with the way out
    ...(search
      ? [
          h(
            "div",
            { class: "card", style: "margin-bottom: 12px" },
            h("div", null, "An agent is trying settings"),
            h("div", { class: "sub" }, `${search.name}: ${search.done} of ${search.total} measured`),
            h(
              "button",
              { class: "small", style: "margin-top: 8px", onclick: () => act(() => post("bench-cancel")) },
              "Cancel",
            ),
          ),
        ]
      : []),
    h(
      "div",
      { class: "side-head" },
      h("h2", null, "Runs"),
      h(
        "button",
        { class: "small ghost", onclick: () => go({ kind: "new" }), title: "New run" },
        icon("plus"),
        "New",
      ),
    ),
    ...(runs.length
      ? runs
      : [h("p", { class: "sub", style: "padding: 4px 8px" }, "None yet: pick a model below.")]),
    h("div", { class: "side-head", style: "margin-top: 14px" }, h("h2", null, `Models (${models.length})`)),
    ...(models.length
      ? models
      : [
          h(
            "p",
            { class: "sub", style: "padding: 4px 8px" },
            state.scanning ? "Looking…" : "None found: add a folder in Settings.",
          ),
        ]),
  );
  // without scrolling to it: a redraw (each change makes one) mustn't pull the list back to it
  if (focused)
    side.querySelector<HTMLElement>(`[data-run="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
}

// ------------------------------------------------------------------ the main column

/** Redraw the main column, keeping the focused field (and where its cursor was). */
function renderMain() {
  if (!state) return;
  const main = document.getElementById("main")!;
  const focused = document.activeElement as HTMLInputElement | null;
  const key = main.contains(focused) ? focused?.dataset.f : undefined;
  const sel =
    key && focused && "selectionStart" in focused ? [focused.selectionStart, focused.selectionEnd] : null;
  const scroll = main.scrollTop;
  const sideScroll = main.querySelector(".runside")?.scrollTop ?? 0;
  let content: Node;
  if (view.kind === "run") {
    const run = state.runs.find((r) => r.id === (view as { id: string }).id);
    content = run ? runView(run) : homeView();
  } else if (view.kind === "model") {
    const m = state.models.find((x) => x.path === (view as { path: string }).path);
    content = m ? modelView(m) : homeView();
  } else if (view.kind === "new") content = newView();
  else if (view.kind === "settings") content = settingsView();
  else if (view.kind === "clients") content = clientsView();
  else content = homeView();
  main.replaceChildren(content);
  main.classList.toggle("wide", view.kind === "run");
  main.scrollTop = scroll;
  const side = main.querySelector(".runside");
  if (side) side.scrollTop = sideScroll;
  if (key) {
    const el = main.querySelector<HTMLInputElement>(`[data-f="${CSS.escape(key)}"]`);
    if (el) {
      // where it is, not scrolled to: the page is redrawn as its log grows, and that pulled the window back
      // down to a focused button (Copy, above the log) while it was being scrolled up
      el.focus({ preventScroll: true });
      if (sel && el.setSelectionRange && el.type === "text") el.setSelectionRange(sel[0], sel[1]);
    }
  }
  followLog();
}

/** Only the parts that change on their own (status, speed): while the user is typing elsewhere. */
function renderLive() {
  if (!state || view.kind !== "run") return;
  const run = state.runs.find((r) => r.id === (view as { id: string }).id);
  const live = document.getElementById("live");
  if (run && live) live.replaceWith(liveView(run));
  followLog();
}

function homeView() {
  const s = state!;
  const ready = s.runs.filter((r) => phaseOf(r) === "ready").length;
  return h(
    "div",
    { class: "empty" },
    h("h1", null, s.runs.length ? `${s.runs.length} runs, ${ready} running` : "No runs yet"),
    h(
      "p",
      null,
      s.runs.length
        ? "Pick one on the left."
        : "A run is a model with the build and flags to start it with. Make one from a model.",
    ),
    h(
      "p",
      { style: "margin-top: 14px" },
      h("button", { class: "go", onclick: () => go({ kind: "new" }) }, icon("plus"), "New run"),
    ),
    h(
      "p",
      { class: "sub", style: "margin-top: 14px" },
      "What runs well on your card? See ",
      h("a", { href: SITE, target: "_blank" }, "what others measured"),
      ".",
    ),
    // first start: llama.cpp on its way, or why it isn't
    s.llamacpp.job || (s.llamacpp.error && !s.binaries.some((b) => b.ok))
      ? h("div", { class: "card", style: "margin-top: 24px; text-align: left" }, ...llamaCppStatus())
      : null,
  );
}

/** llama.cpp being downloaded (src/llamacpp.ts): how far, or what went wrong. */
function llamaCppStatus(): Kid[] {
  const l = state!.llamacpp;
  if (l.job) {
    const { phase, done, total } = l.job;
    const what =
      phase === "download"
        ? total
          ? `Downloading llama.cpp ${l.latest}: ${GB(done)} of ${GB(total)}`
          : "Asking GitHub for llama.cpp's newest build…"
        : phase === "verify"
          ? "Checking the download…"
          : "Unpacking…";
    return [
      h("p", { style: "margin: 0 0 8px" }, what),
      h(
        "div",
        { class: "bar" },
        h("span", {
          style: `width: ${total ? Math.round((done / total) * 100) : 0}%; background: var(--accent)`,
        }),
      ),
    ];
  }
  if (l.error)
    return [
      h(
        "p",
        { class: "note warn row", style: "margin: 0" },
        h("span", { class: "grow" }, l.error),
        h("button", { onclick: () => act(() => post("llamacpp-get")) }, "Try again"),
      ),
    ];
  return [];
}

/** Settings → llama.cpp builds: the build llamatop downloads from llama.cpp's releases, and its updates. */
function llamaCppCard() {
  const s = state!;
  const l = s.llamacpp;
  if (!l.supported) return null;
  const newer = l.latest && l.latest !== l.tag;
  const lead = l.tag
    ? newer
      ? `llamatop's llama.cpp is ${l.tag}; ${l.latest} is out.`
      : l.latest
        ? `llamatop's llama.cpp is ${l.tag}, the newest.`
        : `llamatop's llama.cpp is ${l.tag}.`
    : "llamatop can download llama.cpp's newest build for this system (Vulkan, or Metal on a Mac), checked before use.";
  return h(
    "div",
    { class: "card", style: "margin-top: 10px" },
    ...(l.job || l.error
      ? llamaCppStatus()
      : [
          h(
            "div",
            { class: "row" },
            h("span", { class: "grow" }, lead),
            !l.tag
              ? h("button", { class: "go", onclick: () => act(() => post("llamacpp-get")) }, "Get llama.cpp")
              : newer
                ? h(
                    "button",
                    { class: "go", onclick: () => act(() => post("llamacpp-get")) },
                    `Update to ${l.latest}`,
                  )
                : h(
                    "button",
                    { onclick: () => act(() => post("llamacpp-check")) },
                    icon("refresh"),
                    "Look for a newer one",
                  ),
          ),
          h(
            "p",
            { class: "sub", style: "margin: 6px 0 0" },
            "From github.com/ggml-org/llama.cpp. A build you added, or one on the PATH, comes first.",
          ),
        ]),
  );
}

function newView() {
  const models = state!.models.filter((m) => m.kind === "model");
  return h(
    "div",
    null,
    h("h1", null, "New run"),
    h(
      "p",
      { class: "sub", style: "margin: 4px 0 14px" },
      "Pick the model it starts. Everything else can be changed after.",
    ),
    models.length ? fromShared() : null,
    models.length
      ? h(
          "div",
          { class: "card list" },
          ...models.map((m) =>
            h(
              "div",
              { class: "line" },
              h(
                "div",
                { class: "grow" },
                h("div", null, stem(m.file)),
                h(
                  "div",
                  { class: "sub" },
                  `${m.arch} · ${m.quant} · ${GB(m.size)} · ${tokens(m.contextLength)} ctx · ${shortPath(m.dir)}`,
                ),
              ),
              h("button", { class: "small", onclick: () => newRun(m.path) }, icon("plus"), "Run it"),
            ),
          ),
        )
      : h("p", { class: "note" }, "No models found. Add the folder they are in, in Settings."),
  );
}

/** A run like one someone shared (github.com/sigmaSd/llamatop-runs): its link pasted. */
function fromShared() {
  const field = h("input", {
    type: "text",
    "data-f": "shared",
    placeholder: `${SITE}#run=…`,
    onkeydown: (e: KeyboardEvent) => e.key === "Enter" && use(),
  });
  const use = () => {
    const link = field.value.trim();
    if (!link) return field.focus();
    void act(async () => {
      const { id, notes } = await post<{ id: string; notes: string[] }>("run-from-shared", { link });
      sharedNotes.set(id, notes);
      field.value = "";
      await refresh(true);
      go({ kind: "run", id });
    });
  };
  return h(
    "div",
    { class: "card", style: "margin-bottom: 12px" },
    h("h3", { style: "margin-top: 0" }, "From a shared run"),
    h(
      "p",
      { class: "sub", style: "margin: 4px 0 10px" },
      "Settings people measured on their cards are on ",
      h("a", { href: SITE, target: "_blank" }, "the shared runs' site"),
      ". Paste a run's link to use its settings with your copy of the model.",
    ),
    h("div", { class: "row" }, field, h("button", { onclick: use }, "Use it")),
  );
}
/** What isn't the same here as where a shared run was measured, by the run made from it: until the window closes. */
const sharedNotes = new Map<string, string[]>();

async function newRun(model: string) {
  try {
    const { id } = await post<{ id: string }>("run-create", { model });
    await refresh(true);
    go({ kind: "run", id });
  } catch (e) {
    toast((e as Error).message, true);
  }
}

/** The sampling options by the names their fields have. */
const SAMPLING_NAMES: Record<string, string> = {
  temp: "temperature",
  topP: "top-p",
  topK: "top-k",
  minP: "min-p",
  repeatPenalty: "repeat penalty",
};

/**
 * When ffmpeg isn't installed (src/ffmpeg.ts): speech to text can't read a recording without it, so how to install it
 * on this system, and a button to look again once it is.
 */
function ffmpegNote() {
  const f = state!.ffmpeg;
  if (f.path) return null;
  const command = f.install.includes(" ffmpeg") ? f.install : null;
  return h(
    "div",
    { class: "note warn", "data-f": "ffmpeg-missing" },
    h(
      "p",
      { style: "margin: 0 0 8px" },
      "Speech to text needs ffmpeg, which isn't installed: it turns a recording into what the model reads. ",
      command ? "Install it with:" : `Install ${f.install}.`,
    ),
    h(
      "div",
      { class: "command" },
      command ? h("code", null, command) : null,
      command
        ? h(
            "button",
            { class: "small", title: "Copy", onclick: () => copy(command, "Command copied") },
            icon("copy"),
          )
        : null,
      h("button", { class: "small", "data-f": "ffmpeg-check", onclick: () => refresh(true) }, "Check again"),
    ),
  );
}

/**
 * A speech model's page: not a run (transcribe.cpp runs it, not llama-server: src/speech.ts), so no New run; whether
 * it's the one /v1/audio/transcriptions uses, and the language it's told when the app names none.
 */
function speechModelView(m: ModelView) {
  const s = state!;
  const used = s.speech?.path === m.path;
  const languages = m.speech?.languages ?? [];
  const fact = (k: string, v: Kid) => [h("dt", null, k), h("dd", null, v)];
  return h(
    "div",
    null,
    h("div", { class: "head" }, h("h1", { class: "grow selectable" }, stem(m.file))),
    h("p", { class: "sub", style: "margin-top: 4px" }, `${m.title} · speech to text`),
    h("h2", null, "Speech to text"),
    h(
      "div",
      { class: "card" },
      sw(
        "Use it for speech to text",
        used
          ? `Apps send recordings to the gateway's /v1/audio/transcriptions (OpenAI's), as model "${s.speech!.name}", with the API key.`
          : s.speech
            ? `${s.speech.title} is used now: one speech model at a time.`
            : "No speech model is used now.",
        used,
        "speech-use",
        (on) => act(() => post("settings", { speechModel: on ? m.path : "off" })),
      ),
      used ? ffmpegNote() : null,
      used
        ? h(
            "label",
            { class: "field", style: "margin-top: 12px; max-width: 320px" },
            h("span", null, "Language when the app names none"),
            h("input", {
              type: "text",
              "data-f": "speech-language",
              placeholder: m.speech?.detects ? "the model tells" : (languages[0] ?? "en"),
              value: s.settings.speechLanguage,
              onchange: (e: Event) =>
                act(() => post("settings", { speechLanguage: (e.target as HTMLInputElement).value })),
            }),
          )
        : null,
      h(
        "p",
        { class: "sub", style: "margin-bottom: 0" },
        `Runs on the processor, so the graphics cards stay the runs'. Loaded on the first request, unloaded after 10 idle minutes.${s.ffmpeg.path ? ` Reads recordings with ${s.ffmpeg.path}.` : ""}`,
      ),
    ),
    h("h2", null, "What its header says"),
    h(
      "dl",
      { class: "facts card" },
      ...fact("Architecture", m.arch),
      ...fact("Quantization", m.quant),
      ...fact("Size", `${GB(m.size)}${m.parts > 1 ? ` in ${m.parts} parts` : ""}`),
      ...fact(
        "Languages",
        `${languages.join(", ") || "not said"}${m.speech?.detects ? "; tells which one it hears" : ""}`,
      ),
      ...fact("File", h("span", { class: "mono" }, m.path)),
    ),
  );
}

/** What a voice needs to know: where apps send text, or that no build can run it. */
function voiceNote() {
  const v = state!.voice;
  if (!v) return null;
  return v.can
    ? h(
        "p",
        { class: "sub", style: "margin-bottom: 0" },
        `Apps send text to the gateway's /v1/audio/speech (OpenAI's), as model "${v.name}", with the API key.`,
      )
    : h(
        "p",
        { class: "note warn", "data-f": "voice-build", style: "margin-bottom: 0" },
        "None of your llama.cpp builds can read aloud: it needs one from November 2026 or later.",
      );
}

const VOICE_RUNS =
  "Runs on the processor, beside the runs, so the graphics cards stay theirs. Started by the first request, stopped after 10 idle minutes.";

/** A voice's page: not a run (src/voice.ts), so no New run; whether it's the one /v1/audio/speech reads with. */
function voiceView(m: ModelView) {
  const s = state!;
  const used = s.voice?.path === m.path;
  const fact = (k: string, v: Kid) => [h("dt", null, k), h("dd", null, v)];
  return h(
    "div",
    null,
    h("div", { class: "head" }, h("h1", { class: "grow selectable" }, stem(m.file))),
    h("p", { class: "sub", style: "margin-top: 4px" }, `${m.title} · reads aloud`),
    h("h2", null, "Reading aloud"),
    h(
      "div",
      { class: "card" },
      sw(
        "Use it to read aloud",
        used
          ? "Llama Chat can read its answers with it."
          : s.voice
            ? `${s.voice.title} is used now: one voice at a time.`
            : "No voice is used now.",
        used,
        "voice-use",
        (on) => act(() => post("settings", { voiceModel: on ? m.path : "off" })),
      ),
      used ? voiceNote() : null,
      h("p", { class: "sub", style: "margin-bottom: 0" }, VOICE_RUNS),
    ),
    h("h2", null, "What its header says"),
    h(
      "dl",
      { class: "facts card" },
      ...fact("Architecture", m.arch),
      ...fact("Quantization", m.quant),
      ...fact("Size", GB(m.size)),
      ...fact("Languages", m.voice?.languages.join(", ") || "not said"),
      ...fact("File", h("span", { class: "mono" }, m.path)),
      ...fact("Sound", h("span", { class: "mono" }, m.voice?.mmproj ?? "")),
    ),
  );
}

function modelView(m: ModelView) {
  if (m.kind === "voice") return voiceView(m);
  if (m.kind === "speech") return speechModelView(m);
  const runs = state!.runs.filter((r) => r.model === m.path);
  const fact = (k: string, v: Kid) => [h("dt", null, k), h("dd", null, v)];
  return h(
    "div",
    null,
    h(
      "div",
      { class: "head" },
      h("h1", { class: "grow selectable" }, stem(m.file)),
      h("button", { class: "go", onclick: () => newRun(m.path) }, icon("plus"), "New run"),
    ),
    h("p", { class: "sub", style: "margin-top: 4px" }, m.title),
    h("h2", null, "What its header says"),
    h(
      "dl",
      { class: "facts card" },
      ...fact("Architecture", m.arch),
      ...fact("Quantization", m.quant),
      ...fact("Size", `${GB(m.size)}${m.parts > 1 ? ` in ${m.parts} parts` : ""}`),
      ...fact("Context", m.contextLength ? `${tokens(m.contextLength)} tokens` : "not said"),
      ...fact("Layers", String(m.layers)),
      ...fact(
        "Chat template",
        [m.tools ? "tool calls" : "", m.reasoning ? "thinking" : ""].filter(Boolean).join(", ") || "plain",
      ),
      ...fact(
        "Vision",
        m.mmproj.length ? m.mmproj.map((p) => p.split("/").at(-1)).join(", ") : "no mmproj next to it",
      ),
      ...(Object.keys(m.sampling ?? {}).length
        ? fact(
            "Sampling",
            `${Object.entries(m.sampling)
              .map(([k, v]) => `${SAMPLING_NAMES[k] ?? k} ${v}`)
              .join(", ")} (its maker's: a run uses them unless it sets its own)`,
          )
        : []),
      ...fact("File", h("span", { class: "mono" }, m.path)),
    ),
    h("h2", null, `Runs of it (${runs.length})`),
    runs.length
      ? h(
          "div",
          { class: "card list" },
          ...runs.map((r) =>
            h(
              "div",
              { class: "line" },
              h("span", { class: `dot ${phaseOf(r)}` }),
              h(
                "button",
                {
                  class: "ghost grow",
                  style: "justify-content: start",
                  onclick: () => go({ kind: "run", id: r.id }),
                },
                r.name,
              ),
              h("span", { class: "sub" }, r.context ? `${tokens(r.context)} ctx` : ""),
            ),
          ),
        )
      : h("p", { class: "sub" }, "None yet."),
  );
}

// ------------------------------------------------------------------ a run

function update(run: RunView, patch: Record<string, unknown>) {
  return act(() => post("run-update", { id: run.id, patch }));
}

function liveView(run: RunView) {
  const st = run.status;
  const phase = phaseOf(run);
  const label: Record<string, string> = {
    stopped: "Stopped",
    loading: "Loading…",
    ready: "Running",
    stopping: "Stopping…",
    failed: "Failed",
  };
  const up = phase === "loading" || phase === "ready";
  const guesses = run.guesses; // MTP, as src/runs.ts runArgs decides it
  let line: Kid = h(
    "span",
    { class: "sub" },
    run.onDemand ? "Starts when pi or opencode asks for it." : "Not started.",
    run.speed
      ? ` Writes ${run.speed.writing} tok/s and reads ${run.speed.reading} tok/s on average${run.speed.changed ? ", with its settings before they changed" : ""}.`
      : "",
  );
  if (st && phase === "ready") {
    line = h(
      "span",
      { class: "sub" },
      `On port ${st.port} · loaded in ${((st.readyAt - st.startedAt) / 1000).toFixed(1)} s`,
      st.last?.now
        ? ` · writing ${st.last.now} tok/s now`
        : st.last?.writing
          ? ` · last answer: ${st.last.writing} tok/s writing, ${st.last.reading} tok/s reading its prompt`
          : st.speed.predicted
            ? ` · on average ${st.speed.predicted} tok/s writing, ${st.speed.prompt} tok/s reading`
            : "",
      st.last?.kept != null ? ` · MTP kept ${st.last.kept}% of its guesses` : "",
      st.speed.busy > 1
        ? ` · ${st.speed.busy} answers at once (each slower)`
        : st.speed.busy
          ? " · answering"
          : "",
      run.usedBy.length ? ` · used by ${run.usedBy.join(", ")}` : "",
    );
  } else if (st && phase === "loading") {
    line = h("span", { class: "sub" }, `Loading for ${Math.round((Date.now() - st.startedAt) / 1000)} s…`);
  } else if (st && phase === "failed") line = h("span", { class: "error" }, st.error);
  return h(
    "div",
    { id: "live" },
    h(
      "div",
      { class: "row" },
      h("span", { class: `pill ${phase}` }, h("span", { class: `dot ${phase}` }), label[phase] ?? phase),
      guesses || run.draft
        ? h(
            "span",
            {
              class: "pill mtp",
              title: run.draft
                ? "A draft model guesses a block of words ahead, and the model checks them at once: faster (Speed → Guessing ahead)"
                : "Guesses a few words ahead with the model's own layer for it, and checks them at once: faster, up to twice (Speed → Guess ahead)",
            },
            run.draft ? "draft" : "MTP",
          )
        : null,
      h("span", { class: "grow" }),
      up
        ? h("button", { onclick: () => act(() => post("run-stop", { id: run.id })) }, icon("stop"), "Stop")
        : h(
            "button",
            {
              class: "go",
              disabled: run.missing,
              onclick: () => act(() => post("run-start", { id: run.id })),
            },
            icon("play"),
            "Start",
          ),
    ),
    h("div", { class: "status-line" }, line),
    // settings changed since it started: they apply when it starts again
    up && st?.changed
      ? h(
          "p",
          { class: "note row", style: "margin-top: 8px" },
          h(
            "span",
            { class: "grow" },
            "Changed since it started: the new settings apply when it starts again.",
          ),
          h(
            "button",
            {
              "data-f": "restart",
              onclick: () =>
                act(async () => {
                  await post("run-stop", { id: run.id });
                  await post("run-start", { id: run.id });
                }),
            },
            icon("refresh"),
            "Restart",
          ),
        )
      : null,
    st && up && st.warnings?.flashAttnOff
      ? h(
          "p",
          { class: "note warn", style: "margin-top: 8px" },
          "Flash attention is off: llama.cpp found no support for it on this card for this model (its log: “Flash Attention not supported, set to disabled”), so attention is slower, more so as a conversation grows.",
        )
      : null,
  );
}

function optionField(run: RunView, o: Option) {
  const v = run.options[o.key];
  // the model's own value, which llama.cpp uses when the field is empty (Qwen4: temperature 1.0, top-k 20)
  const own = run.defaults?.[o.key];
  // saved conversations: llamatop's figure for the run when it sets none (src/runs.ts cacheRamDefault)
  const worked = o.key === "cacheRam" ? run.cacheRam : null;
  const placeholder = worked ? String(worked.mib) : own !== undefined ? String(own) : o.placeholder;
  const save = (value: unknown) => {
    const options: Record<string, unknown> = { ...run.options, [o.key]: value };
    void update(run, { options });
  };
  if (o.kind === "switch") {
    return h(
      "label",
      { class: "switch", title: `${o.help}\n${o.flag}` },
      h("input", {
        type: "checkbox",
        "data-f": `o-${o.key}`,
        checked: v === true,
        onchange: (e: Event) => save((e.target as HTMLInputElement).checked),
      }),
      h("span", null, o.label, h("small", { class: "one" }, o.help)),
    );
  }
  let input: HTMLElement;
  if (o.kind === "choice") {
    input = h(
      "select",
      { "data-f": `o-${o.key}`, onchange: (e: Event) => save((e.target as HTMLSelectElement).value) },
      h("option", { value: "" }, `default (${placeholder ?? "llama.cpp's"})`),
      ...o.choices!.map((c) => h("option", { value: c, selected: v === c }, c)),
    );
  } else {
    input = h("input", {
      type: "text",
      inputmode: o.kind === "number" ? "decimal" : undefined,
      "data-f": `o-${o.key}`,
      class: o.kind === "text" ? "mono" : undefined,
      value: v ?? "",
      placeholder: placeholder ?? "",
      onchange: (e: Event) => save((e.target as HTMLInputElement).value.trim()),
    });
  }
  const help = [
    o.help,
    own !== undefined ? "Empty: the model's own, from its file" : "",
    worked ? cacheRamNote(worked) : "",
  ].filter(Boolean);
  // the help shows while the field is being changed (style.css .field:focus-within), and as its tooltip
  return h(
    "label",
    { class: isSet(v) ? "field set" : "field", title: [help.join(". "), o.flag].filter(Boolean).join("\n") },
    h("span", null, o.label),
    input,
    help.length ? h("small", null, help.join(". ")) : null,
  );
}

/** Runs whose "Share" panel is open. */
const sharing = new Set<string>();

/** A run's speed in llamatop's test (src/bench.ts), and sharing it. */
function benchView(run: RunView): Kid[] {
  const s = state!;
  const now = s.bench?.runId === run.id ? s.bench : null;
  const b = run.bench;
  const failed = s.benchError.runId === run.id ? s.benchError.error : "";
  const start = () => act(() => post("run-bench", { id: run.id }));
  const row = (what: string, r: { tokens: number; tps: number; kept?: number | null }, title: string) =>
    h(
      "tr",
      { title },
      h("td", null, what),
      h("td", { class: "num" }, `${r.tps} tok/s`),
      h("td", { class: "sub" }, r.kept != null ? `${r.kept}% of guesses kept` : `${tokens(r.tokens)} tokens`),
    );
  return [
    h("h2", null, "Speed test"),
    now
      ? h(
          "div",
          { class: "card" },
          h(
            "div",
            { class: "row" },
            h("span", { class: "grow" }, `${now.what}… (${Math.min(now.step, now.steps)} of ${now.steps})`),
            h("button", { class: "small", onclick: () => act(() => post("bench-cancel")) }, "Cancel"),
          ),
          h("progress", { value: now.step, max: now.steps, class: "bench" }),
          h("p", { class: "sub" }, "Requests from pi, opencode and your devices are refused meanwhile."),
        )
      : null,
    failed && !now ? h("p", { class: "note warn", style: "margin-bottom: 8px" }, failed) : null,
    b && !now
      ? h(
          "table",
          { class: "bench" },
          h(
            "tbody",
            null,
            row("Reading a prompt", b.results.read, "A 10 000-token prompt of code"),
            row(
              "Writing an answer",
              b.results.write,
              "Answers about that code, up to 512 tokens each, in one conversation",
            ),
            row(
              "Rewriting a file",
              b.results.edit,
              "Two files of about 70 lines written back, each with a small change",
            ),
          ),
        )
      : null,
    b?.oldTest && !now
      ? h(
          "p",
          { class: "note", style: "margin-top: 8px" },
          `Measured with ${benchName(b.test)}. The current one is V${BENCHES.at(-1)!.version}, and their speeds don't compare. Measure again to compare or share it.`,
        )
      : null,
    b?.busy && !now
      ? h(
          "p",
          { class: "note warn", style: "margin-top: 8px" },
          `The computer was busy during the test: other programs used up to ${b.busy}% of the processor${b.busyBy ? ` (${b.busyBy} the most)` : ""}, so these speeds may be too low. Measure again when it's quiet.`,
        )
      : null,
    now
      ? null
      : h(
          "div",
          { class: "row", style: "margin-top: 8px" },
          h(
            "button",
            {
              "data-f": "bench",
              disabled: run.missing || !!s.bench,
              title:
                "Runs a fixed test on this run alone, a few minutes: other runs are stopped, and started again after",
              onclick: start,
            },
            icon("gauge"),
            b ? "Measure again" : "Measure",
          ),
          b && !b.oldTest
            ? h(
                "button",
                {
                  "data-f": "share",
                  "aria-expanded": String(sharing.has(run.id)),
                  onclick: () => {
                    if (!sharing.delete(run.id)) sharing.add(run.id);
                    renderMain();
                  },
                },
                icon("share"),
                "Share…",
              )
            : null,
          h(
            "span",
            { class: "sub grow" },
            b
              ? `${benchName(b.test)}, ${new Date(b.at).toLocaleDateString()}${b.changed ? ", with its settings before they changed" : ""}`
              : "The same test for every run, a few minutes: compare settings, or share the result.",
          ),
        ),
    b && !b.oldTest && !now && sharing.has(run.id) ? shareView(run, b) : null,
    h(
      "p",
      { class: "sub", style: "margin-top: 8px" },
      "Compare with ",
      h("a", { "data-f": "others", href: SITE, target: "_blank" }, "what others measured"),
      " on their cards.",
    ),
  ];
}

/** Exactly what sharing sends, then the way to GitHub: llamatop sends nothing itself. */
function shareView(run: RunView, b: NonNullable<RunView["bench"]>) {
  const r = b.record;
  if (!r) return h("p", { class: "note warn", style: "margin-top: 8px" }, `It can't be shared: ${b.why}`);
  const from = h("input", {
    type: "text",
    "data-f": "share-repo",
    value: r.model.repo ?? "",
    placeholder: "owner/name on Hugging Face (optional)",
  });
  const send = () =>
    act(async () => {
      const out = await post<{ url: string; full: boolean; json: string }>("run-share", {
        id: run.id,
        repo: from.value,
      });
      if (!out.full) await navigator.clipboard.writeText(out.json);
      window.open(out.url);
      toast(out.full ? "Check it on GitHub, then Create" : "Copied: paste it in the form on GitHub");
    });
  return h(
    "div",
    { class: "card", style: "margin-top: 8px" },
    h(
      "p",
      null,
      "This opens a form on GitHub with the text below, public under your GitHub name once you press Create there. Nothing is sent before.",
    ),
    h(
      "label",
      { class: "field", style: "margin: 10px 0" },
      h("span", null, "Where others can get the model"),
      from,
    ),
    r.leftOut.length
      ? h(
          "p",
          { class: "note", style: "margin-bottom: 8px" },
          `Not shared, only named (a path, or not a speed setting llamatop knows): ${r.leftOut.join(", ")}`,
        )
      : null,
    b.busy
      ? h(
          "p",
          { class: "note", style: "margin-bottom: 8px" },
          "The site will mark it as not a clean run, since the computer was busy during the test. Measured again when it's quiet, it won't be.",
        )
      : null,
    h("pre", { class: "log share" }, JSON.stringify(r, null, 2)),
    h(
      "div",
      { class: "row", style: "margin-top: 8px" },
      h("button", { class: "go", onclick: send }, icon("share"), "Open the form on GitHub"),
    ),
  );
}

/** An option the run sets (its flag passed), not left to llama.cpp. */
const isSet = (v: unknown) => v !== undefined && v !== null && v !== "" && v !== false;

/** The open sections of each run's page, by run id: kept for next time (this window's storage). */
const opened: Record<string, string[]> = (() => {
  try {
    return (JSON.parse(localStorage.getItem("opened") ?? "{}") as Record<string, string[]>) ?? {};
  } catch {
    return {};
  }
})();
/** Sections showing all their options, not only those set, by run and section; until the section is folded. */
const showAll = new Set<string>();
/** Fields a section has shown since it was opened: they stay while it's open, even emptied. */
const shown = new Map<string, Set<string>>();

/**
 * One section of a run's page: a heading that folds it, with what's set in it in one line, so the whole run reads at
 * a glance and only the part being changed takes room.
 */
function section(run: RunView, key: string, title: string, summary: string, ...body: Kid[]) {
  const open = opened[run.id]?.includes(key) ?? false;
  const box = h(
    "section",
    { class: open ? "sec open" : "sec" },
    h(
      "h2",
      null,
      h(
        "button",
        {
          type: "button",
          "data-f": `sec-${key}`,
          "aria-expanded": String(open),
          onclick: () => {
            const now = !box.classList.contains("open");
            const list = (opened[run.id] ?? []).filter((k) => k !== key);
            opened[run.id] = now ? [...list, key] : list;
            if (!opened[run.id].length) delete opened[run.id];
            localStorage.setItem("opened", JSON.stringify(opened));
            if (!now) {
              showAll.delete(`${run.id}:${key}`);
              shown.delete(`${run.id}:${key}`);
            }
            renderMain();
          },
        },
        h("span", { class: "name" }, title),
        h("span", { class: "sum" }, summary),
        icon("chevron"),
      ),
    ),
    open ? h("div", { class: "body" }, ...body) : null,
  );
  return box;
}

/** Fields always shown in their section, set or not: the ones most runs change. */
const KEY_FIELDS = new Set(["ctx", "device", "reasoning", "temp"]);

/** A section's option fields: those the run sets and the key ones, the rest behind Show all. */
function optionFields(run: RunView, key: string, list: Option[]) {
  const id = `${run.id}:${key}`;
  const all = showAll.has(id);
  const seen = shown.get(id) ?? new Set<string>();
  const show = list.filter(
    (o) => all || isSet(run.options[o.key]) || KEY_FIELDS.has(o.key) || seen.has(o.key),
  );
  for (const o of show) seen.add(o.key);
  shown.set(id, seen);
  const hidden = list.length - show.length;
  return [
    show.length ? h("div", { class: "grid" }, ...show.map((o) => optionField(run, o))) : null,
    hidden || all
      ? h(
          "button",
          {
            type: "button",
            class: "more",
            "data-f": `all-${key}`,
            onclick: () => {
              if (all) {
                showAll.delete(id);
                shown.delete(id);
              } else showAll.add(id);
              renderMain();
            },
          },
          all ? "Show only the ones set" : `Show all ${list.length} options`,
        )
      : null,
  ];
}

/** What a set option says in a section's summary line. */
function brief(o: Option, v: unknown) {
  if (o.kind === "switch") return o.label.toLowerCase();
  if (o.key === "ctx") return `${Number(v).toLocaleString("en")} ctx`;
  if (o.key === "device") return v === "none" ? "no card" : String(v);
  if (o.key === "cacheK" || o.key === "cacheV") return `${o.key === "cacheK" ? "K" : "V"} ${String(v)}`;
  return `${o.label.replace(/ \(.*\)$/, "").toLowerCase()} ${String(v)}`;
}

/** ngram-mod's shortest or longest guess: the run's, else llama.cpp's own. */
const guessLimit = (run: RunView, key: "ngramMin" | "ngramMax") =>
  Number(run.options[key] ?? option(key).placeholder);

/** Speed's guessing ahead in a few words, as guessBlock shows it. */
function guessBrief(run: RunView) {
  const auto = run.options.mtp === undefined || run.options.mtp === "auto";
  const kind = String(run.options.ngram ?? "");
  const mtpOn = run.options.mtp === "on" || (auto && run.mtp && !run.draft);
  const guesser = run.draft ? "draft" : mtpOn ? "MTP" : "";
  if (!guesser && !kind) return "no guessing";
  const { ngramMin, ngramMax } = run.options;
  const length =
    kind === "ngram-mod" && (isSet(ngramMin) || isSet(ngramMax))
      ? ` ${guessLimit(run, "ngramMin")}–${guessLimit(run, "ngramMax")}`
      : "";
  const repeats = kind + length;
  const parts = [guesser && kind ? `${guesser} + ${repeats}` : guesser || repeats];
  if (guesser && isSet(run.options.draftMax)) parts.push(`${String(run.options.draftMax)} ahead`);
  if (isSet(run.options.draftSampling)) parts.push(String(run.options.draftSampling));
  return parts.join(", ");
}

/** A section's summary: what the run sets in it, or what it leaves to llama.cpp. */
function optionsBrief(run: RunView, list: Option[], none: string) {
  const set = list.filter((o) => isSet(run.options[o.key])).map((o) => brief(o, run.options[o.key]));
  return set.length ? set.join(" · ") : none;
}

/** The fields drawn in the guessing-ahead block (guessBlock), not in Speed's grid. */
const GUESS = new Set(["mtp", "draftMax", "ngram", "ngramMin", "ngramMax", "draftSampling"]);
const option = (key: string) => OPTIONS.find((o) => o.key === key)!;
type GuessMode = "off" | "mtp" | "rep" | "both" | "draft";
const GUESS_MODES: [GuessMode, string, string][] = [
  ["off", "Off", "Each word is written one at a time."],
  [
    "mtp",
    "Model (MTP)",
    "The model's guessing layer guesses a few words and checks them at once: faster (Qwen 3.8 27B twice, Qwen4 1.3×), a little more card memory.",
  ],
  // "mtp" with a draft model as the guesser (guessBlock)
  [
    "draft",
    "Model",
    "A small draft model guesses a block of words and the model checks them at once: faster, the draft's size more card memory.",
  ],
  [
    "rep",
    "Repeats",
    "Guesses the next words from what the conversation already said (code, files read back): no card memory needed.",
  ],
  ["both", "Both", "The model's guesses, and guesses from repeats where the conversation repeats itself."],
];
/** The modes the control shows: "draft" is "mtp" told apart, not a button of its own. */
const GUESS_BUTTONS = GUESS_MODES.filter(([m]) => m !== "draft");

/**
 * Speed's guessing ahead, as one choice: off, the model's guesses, repeats (an n-gram type), or both, the one
 * --spec-type src/runs.ts runArgs passes; then only the fields that choice uses. The model guesses with its own layer
 * (MTP) or with a draft model next to it (DFlash, EAGLE-3), picked under "Guessed by" when it has one. MTP left at
 * auto (a run never set) shows as it runs: on when the model and build can, and there's no draft.
 */
function guessBlock(run: RunView) {
  const auto = run.options.mtp === undefined || run.options.mtp === "auto";
  const kind = String(run.options.ngram ?? "");
  const drafts = [...(state!.models.find((m) => m.path === run.model)?.drafts ?? [])];
  if (run.draft && !drafts.includes(run.draft)) drafts.push(run.draft);
  const mtpOn = run.options.mtp === "on" || (auto && run.mtp && !run.draft);
  const guesses = mtpOn || !!run.draft;
  const mode: GuessMode = guesses ? (kind ? "both" : "mtp") : kind ? "rep" : "off";
  const usesModel = mode === "mtp" || mode === "both";
  const usesMtp = usesModel && !run.draft;
  const usesRepeats = mode === "rep" || mode === "both";
  const pick = (m: GuessMode) => {
    const model = m === "mtp" || m === "both";
    // the model's guesser: the one it has, else its own layer when it has one, else its first draft
    const draft = !model ? "" : guesses ? run.draft : run.mtp || !drafts.length ? "" : drafts[0];
    const options: Record<string, unknown> = {
      ...run.options,
      mtp: model && !draft ? "on" : "off",
      ngram: m === "rep" || m === "both" ? kind || "ngram-mod" : "",
    };
    void update(run, { options, draft });
  };
  const notes = [GUESS_MODES.find(([m]) => m === (mode === "mtp" && run.draft ? "draft" : mode))![2]];
  if (usesMtp && auto) notes.push("On by itself: the model and the build have the layer for it.");
  let typed = false;
  try {
    typed = splitArgs(run.extraArgs).includes("--spec-type");
  } catch {
    // an unclosed quote: saving the extra args says so
  }
  const ngram = option("ngram");
  return h(
    "div",
    { class: "card guess" },
    h("span", { class: "title" }, "Guessing ahead"),
    h(
      "div",
      { class: "seg", role: "group", "aria-label": "Guessing ahead" },
      ...GUESS_BUTTONS.map(([m, label]) =>
        h(
          "button",
          {
            type: "button",
            class: m === mode ? "on" : undefined,
            "data-f": `guess-${m}`,
            onclick: () => pick(m),
          },
          m === "mtp" && drafts.length ? "Model" : label,
        ),
      ),
    ),
    h("small", null, notes.join(" ")),
    usesMtp && !run.mtp && run.buildKnown
      ? h(
          "p",
          { class: "note warn" },
          "llamatop finds no guessing layer in this model, or this build can't use it: the run may not start with MTP on.",
        )
      : null,
    typed
      ? h(
          "p",
          { class: "note warn" },
          "--spec-type is typed in Anything else below: that one is passed, not this choice.",
        )
      : null,
    mode === "off"
      ? null
      : h(
          "div",
          { class: "grid" },
          usesModel && drafts.length
            ? h(
                "label",
                { class: "field set", title: "-md" },
                h("span", null, "Guessed by"),
                h(
                  "select",
                  {
                    "data-f": "draft",
                    onchange: (e: Event) => {
                      const v = (e.target as HTMLSelectElement).value;
                      void update(run, { options: { ...run.options, mtp: v ? "off" : "on" }, draft: v });
                    },
                  },
                  run.mtp || !run.draft
                    ? h("option", { value: "", selected: !run.draft }, "its own layer (MTP)")
                    : null,
                  ...drafts.map((d) =>
                    h("option", { value: d, selected: d === run.draft }, stem(d.split("/").at(-1)!)),
                  ),
                ),
                h("small", null, "A draft model is a small file of its own, next to the model."),
              )
            : null,
          usesModel ? optionField(run, option("draftMax")) : null,
          usesRepeats
            ? h(
                "label",
                { class: "field set", title: ngram.flag },
                h("span", null, "Kind of repeats"),
                h(
                  "select",
                  {
                    "data-f": "o-ngram",
                    onchange: (e: Event) =>
                      update(run, {
                        options: { ...run.options, ngram: (e.target as HTMLSelectElement).value },
                      }),
                  },
                  ...ngram.choices!.map((c) => h("option", { value: c, selected: kind === c }, c)),
                ),
                h("small", null, "How repeats are found; mod suits most."),
              )
            : null,
          usesRepeats && kind === "ngram-mod" ? optionField(run, option("ngramMin")) : null,
          usesRepeats && kind === "ngram-mod" ? optionField(run, option("ngramMax")) : null,
          optionField(run, option("draftSampling")),
        ),
    usesRepeats && kind === "ngram-mod" && guessLimit(run, "ngramMin") > guessLimit(run, "ngramMax")
      ? h(
          "p",
          { class: "note warn" },
          `The shortest guess (${guessLimit(run, "ngramMin")}) is above the longest (${guessLimit(run, "ngramMax")}): only guesses of the full ${guessLimit(run, "ngramMax")} are tried. Lower the shortest or raise the longest.`,
        )
      : null,
  );
}

/**
 * Where the vision model reads pictures (-mmdev), beside the Vision field: the model's cards (llama.cpp's own), one of
 * the cards the build lists, or the processor. Another card than the model's (the computer's own graphics) leaves the
 * model that much more of its card.
 */
function picturesField(run: RunView) {
  const o = option("mmprojDevice");
  if (!run.cards) return optionField(run, o);
  const value = String(run.options.mmprojDevice ?? "");
  const known = value === "" || value === "none" || run.cards.some((c) => c.name === value);
  return h(
    "label",
    { class: `field${value ? " set" : ""}`, title: o.flag },
    h("span", null, o.label),
    h(
      "select",
      {
        "data-f": "o-mmprojDevice",
        onchange: (e: Event) =>
          update(run, { options: { ...run.options, mmprojDevice: (e.target as HTMLSelectElement).value } }),
      },
      h("option", { value: "", selected: value === "" }, "the model's cards"),
      ...run.cards.map((c) =>
        h("option", { value: c.name, selected: c.name === value }, `${c.name} · ${c.label}`),
      ),
      h("option", { value: "none", selected: value === "none" }, "the processor"),
      known ? null : h("option", { value, selected: true }, `${value} (not listed by this build)`),
    ),
    h("small", null, "Another card than the model's leaves it that much more memory."),
  );
}

/**
 * Memory's cards, as boxes to tick from what the run's build lists (`--list-devices`, src/binaries.ts): none
 * ticked, llama.cpp uses them all; "The computer only" is -dev none. A card the build doesn't list stays shown,
 * ticked, until it's unticked.
 */
function cardsBlock(run: RunView, cards: NonNullable<RunView["cards"]>) {
  const value = String(run.options.device ?? "");
  const chosen = value
    .split(",")
    .map((n) => n.trim())
    .filter(Boolean);
  const save = (next: string[]) => update(run, { options: { ...run.options, device: next.join(",") } });
  const toggle = (name: string, on: boolean) =>
    save(on ? [...chosen.filter((n) => n !== "none"), name] : chosen.filter((n) => n !== name));
  const box = (name: string, label: Kid, detail: string) =>
    h(
      "label",
      { class: "pick" },
      h("input", {
        type: "checkbox",
        "data-f": `card-${name}`,
        checked: chosen.includes(name),
        onchange: (e: Event) => toggle(name, (e.target as HTMLInputElement).checked),
      }),
      h("span", null, h("strong", null, name), " ", label, h("small", null, detail)),
    );
  const unknown = chosen.filter((n) => n !== "none" && !cards.some((c) => c.name === n));
  return h(
    "div",
    { class: "card cards", title: option("device").flag },
    h("span", { class: "title" }, "Cards"),
    ...cards.map((c) => box(c.name, c.label, ` · ${mib(c.mib)}`)),
    ...unknown.map((n) => box(n, "", " · not listed by this build")),
    h(
      "label",
      { class: "pick" },
      h("input", {
        type: "checkbox",
        "data-f": "card-none",
        checked: chosen.includes("none"),
        onchange: (e: Event) => save((e.target as HTMLInputElement).checked ? ["none"] : []),
      }),
      h("span", null, "The computer only", h("small", null, " · no card: slow, but leaves the cards free")),
    ),
    h(
      "small",
      null,
      chosen.length
        ? "Only the ticked ones are used."
        : "None ticked: llama.cpp uses them all. Listed once by this build (asking wakes the cards).",
    ),
  );
}

/** Where the run's figure for saved conversations comes from, in a line. */
function cacheRamNote(c: NonNullable<RunView["cacheRam"]>) {
  const from =
    `of the computer's ${mib(c.ram)}, once the run takes ${mib(c.run)} and ${mib(CACHE_RAM_HEADROOM)} is kept for ` +
    `everything else${c.from === "model" ? " (all of the model counted until llama.cpp says what goes on the card)" : ""}`;
  if (c.mib === 0) return `Empty: 0 (none), as nothing is left ${from}`;
  if (c.mib >= CACHE_RAM_MAX) return `Empty: ${c.mib}, llama.cpp's own, as that much is left ${from}`;
  if (c.mib <= CACHE_RAM_FLOOR) return `Empty: ${c.mib}, the least it gets, as little is left ${from}`;
  return `Empty: ${c.mib}, what's left ${from}`;
}

const blankEnv = new Map<string, number>(); // rows added but not filled in yet, per run

function envEditor(run: RunView) {
  const saved = Object.entries(run.env);
  const blanks = blankEnv.get(run.id) ?? 0;
  const rows: [string, string][] = [
    ...saved,
    ...Array.from({ length: blanks }, (): [string, string] => ["", ""]),
  ];
  const collect = () => {
    const env: Record<string, string> = {};
    document.querySelectorAll<HTMLDivElement>(".env-row").forEach((row) => {
      const [k, v] = row.querySelectorAll("input");
      if (k.value.trim()) env[k.value.trim()] = v.value;
    });
    // rows still without a name stay on screen
    blankEnv.set(
      run.id,
      [...document.querySelectorAll<HTMLDivElement>(".env-row")].filter(
        (r) => !r.querySelector("input")!.value.trim(),
      ).length,
    );
    void update(run, { env });
  };
  return h(
    "div",
    null,
    ...rows.map(([k, v], i) =>
      h(
        "div",
        { class: "env-row" },
        h("input", {
          type: "text",
          class: "mono",
          "data-f": `env-k-${i}`,
          value: k,
          placeholder: "NAME",
          onchange: collect,
        }),
        h("input", {
          type: "text",
          class: "mono",
          "data-f": `env-v-${i}`,
          value: v,
          placeholder: "value",
          onchange: collect,
        }),
        h(
          "button",
          {
            class: "ghost small",
            title: "Remove",
            onclick: () => {
              if (!k) {
                blankEnv.set(run.id, Math.max(0, blanks - 1));
                renderMain();
              } else {
                const env = { ...run.env };
                delete env[k];
                void update(run, { env });
              }
            },
          },
          icon("trash"),
        ),
      ),
    ),
    h(
      "button",
      {
        class: "small",
        onclick: () => {
          blankEnv.set(run.id, blanks + 1);
          renderMain();
          document.querySelector<HTMLInputElement>(`[data-f="env-k-${rows.length}"]`)?.focus();
        },
      },
      icon("plus"),
      "Add a variable",
    ),
  );
}

function sw(label: string, help: string, checked: boolean, f: string, onchange: (on: boolean) => void) {
  return h(
    "label",
    { class: "switch" },
    h("input", {
      type: "checkbox",
      "data-f": f,
      checked,
      onchange: (e: Event) => onchange((e.target as HTMLInputElement).checked),
    }),
    h("span", null, label, help ? h("small", null, help) : null),
  );
}

function runView(run: RunView) {
  const s = state!;
  const model = s.models.find((m) => m.path === run.model);
  const models = s.models.filter((m) => m.kind === "model");
  const mmprojs = s.models.filter((m) => m.kind === "mmproj");
  const adapters = s.models.filter((m) => m.kind === "adapter");
  const near = new Set(model?.mmproj ?? []);
  mmprojs.sort((a, b) => Number(near.has(b.path)) - Number(near.has(a.path)));

  const groups = [...new Set(OPTIONS.map((o) => o.group))];

  // two columns where the window is wide (style.css .runpage): what's changed on the left, what it does (memory,
  // command, log) on the right, staying in view while the left one scrolls; one column, in that order, otherwise
  return h(
    "div",
    { class: "runpage" },
    h(
      "div",
      { class: "runcol" },
      h(
        "div",
        { class: "head" },
        h("input", {
          type: "text",
          class: "title",
          "data-f": "name",
          value: run.name,
          title: "The run's name: the model id pi and opencode ask for",
          onchange: (e: Event) => update(run, { name: (e.target as HTMLInputElement).value }),
        }),
        h(
          "button",
          {
            class: "ghost",
            title: "Duplicate: the same run under another name",
            onclick: () => duplicate(run),
          },
          icon("dup"),
          "Duplicate",
        ),
        h(
          "button",
          {
            class: "ghost danger",
            title: "Delete this run (the model file stays)",
            onclick: () => {
              if (!confirm(`Delete the run "${run.name}"? The model file stays where it is.`)) return;
              void act(() => post("run-delete", { id: run.id })).then(() => go({ kind: "home" }));
            },
          },
          icon("trash"),
        ),
      ),
      liveView(run),
      ...(sharedNotes.get(run.id) ?? []).map((n) => h("p", { class: "note", style: "margin-top: 8px" }, n)),

      section(
        run,
        "model",
        "Model",
        [
          model ? stem(model.file) : `missing: ${shortPath(run.model)}`,
          run.mmproj
            ? isSet(run.options.mmprojDevice)
              ? `vision on ${run.options.mmprojDevice === "none" ? "the processor" : String(run.options.mmprojDevice)}`
              : "vision"
            : "",
          run.loras.length ? `${run.loras.length} LoRA` : "",
          run.binary ? shortPath(run.binary).split("/").slice(-2).join("/") : "default build",
        ]
          .filter(Boolean)
          .join(" · "),
        h(
          "div",
          { class: "grid two" },
          h(
            "label",
            { class: "field" },
            h("span", null, "Model file"),
            h(
              "select",
              {
                "data-f": "model",
                onchange: (e: Event) => update(run, { model: (e.target as HTMLSelectElement).value }),
              },
              run.missing
                ? h("option", { value: run.model, selected: true }, `missing: ${shortPath(run.model)}`)
                : null,
              ...models.map((m) =>
                h(
                  "option",
                  { value: m.path, selected: m.path === run.model },
                  `${stem(m.file)} · ${GB(m.size)}`,
                ),
              ),
            ),
          ),
          h(
            "label",
            { class: "field" },
            h("span", null, "Vision (mmproj)"),
            h(
              "select",
              {
                "data-f": "mmproj",
                onchange: (e: Event) => update(run, { mmproj: (e.target as HTMLSelectElement).value }),
              },
              h("option", { value: "" }, "none"),
              ...mmprojs.map((m) =>
                h(
                  "option",
                  { value: m.path, selected: m.path === run.mmproj },
                  `${near.has(m.path) ? "" : "elsewhere: "}${m.file} (${m.title})`,
                ),
              ),
            ),
          ),
          run.mmproj ? picturesField(run) : null,
          h(
            "label",
            { class: "field" },
            h("span", null, "llama.cpp build"),
            h(
              "select",
              {
                "data-f": "binary",
                onchange: (e: Event) => update(run, { binary: (e.target as HTMLSelectElement).value }),
              },
              h("option", { value: "" }, `default: ${shortPath(s.defaultBinary)}`),
              ...s.binaries.map((b) =>
                h(
                  "option",
                  { value: b.path, selected: b.path === run.binary },
                  `${shortPath(b.path)} — ${b.version}`,
                ),
              ),
              run.binary && !s.binaries.some((b) => b.path === run.binary)
                ? h(
                    "option",
                    { value: run.binary, selected: true },
                    `${shortPath(run.binary)} (not in Settings)`,
                  )
                : null,
            ),
          ),
        ),
        adapters.length
          ? h(
              "div",
              { class: "field", style: "margin-top: 10px" },
              h("span", null, "LoRA adapters"),
              ...adapters.map((a) =>
                sw(a.file, shortPath(a.dir), run.loras.includes(a.path), `lora-${a.path}`, (on) =>
                  update(run, { loras: on ? [...run.loras, a.path] : run.loras.filter((l) => l !== a.path) }),
                ),
              ),
            )
          : null,
      ),

      ...groups.map((g) => {
        const list = OPTIONS.filter(
          (o) =>
            o.group === g &&
            !GUESS.has(o.key) &&
            o.key !== "mmprojDevice" &&
            !(o.key === "device" && run.cards),
        );
        const none =
          g === "Sampling" && run.defaults && Object.keys(run.defaults).length
            ? "the model's own"
            : g === "Chat"
              ? "the chat template's"
              : "llama.cpp's own";
        const summary =
          g === "Speed"
            ? [guessBrief(run), optionsBrief(run, list, "")].filter(Boolean).join(" · ")
            : g === "Memory" && run.cards
              ? optionsBrief(
                  run,
                  OPTIONS.filter((o) => o.group === g),
                  none,
                )
              : optionsBrief(run, list, none);
        return section(
          run,
          g.toLowerCase(),
          g,
          summary,
          g === "Memory" && run.cards ? cardsBlock(run, run.cards) : null,
          g === "Speed" ? guessBlock(run) : null,
          ...optionFields(run, g.toLowerCase(), list),
        );
      }),

      section(
        run,
        "more",
        "More",
        [
          run.onDemand ? "starts on request" : "started by hand",
          run.exclusive ? "exclusive" : "",
          run.clients.pi && run.clients.opencode
            ? "in pi and opencode"
            : run.clients.pi
              ? "in pi"
              : run.clients.opencode
                ? "in opencode"
                : "in neither pi nor opencode",
          run.extraArgs.trim() ? "extra arguments" : "",
          Object.keys(run.env).length ? `${Object.keys(run.env).length} environment` : "",
        ]
          .filter(Boolean)
          .join(" · "),
        h("h3", null, "Anything else"),
        h(
          "label",
          { class: "field" },
          h("span", null, "Extra arguments (as in a shell)"),
          h("input", {
            type: "text",
            class: "mono",
            "data-f": "extra",
            value: run.extraArgs,
            placeholder: "--override-kv tokenizer.ggml.add_bos_token=bool:false",
            onchange: (e: Event) => update(run, { extraArgs: (e.target as HTMLInputElement).value }),
          }),
        ),
        h(
          "div",
          { class: "field", style: "margin-top: 10px" },
          h("span", null, "Environment"),
          envEditor(run),
        ),

        h("h3", null, "When it runs"),
        h(
          "div",
          { class: "grid two" },
          sw(
            "Start on request",
            "When pi or opencode asks for it through the gateway",
            run.onDemand,
            "onDemand",
            (on) => update(run, { onDemand: on }),
          ),
          sw(
            "Exclusive",
            s.settings.oneRun
              ? "Every run stops the others already: One run at a time is on in Settings"
              : "Stops the other runs when it starts (big models that don't fit together)",
            run.exclusive,
            "exclusive",
            (on) => update(run, { exclusive: on }),
          ),
        ),

        h("h3", null, "pi and opencode"),
        h(
          "div",
          { class: "grid two" },
          sw("In pi", `As ${s.settings.providerId}/${run.name}`, run.clients.pi, "c-pi", (on) =>
            update(run, { clients: { pi: on } }),
          ),
          sw(
            "In opencode",
            `As ${s.settings.providerId}/${run.name}`,
            run.clients.opencode,
            "c-opencode",
            (on) => update(run, { clients: { opencode: on } }),
          ),
          sw(
            "Calls tools",
            "Told to clients (guessed from the chat template)",
            run.caps.tools,
            "cap-tools",
            (on) => update(run, { caps: { tools: on } }),
          ),
          sw(
            "Thinks",
            "Told to clients (guessed from the chat template)",
            run.caps.reasoning,
            "cap-reasoning",
            (on) => update(run, { caps: { reasoning: on } }),
          ),
        ),
        clientStatus(run),
      ),
    ),
    h(
      "div",
      { class: "runside" },
      h("h2", null, "Memory use"),
      memoryView(run),

      ...benchView(run),

      h("h2", null, "Command"),
      h(
        "div",
        { class: "command" },
        h("code", null, run.command),
        h(
          "button",
          { class: "small", title: "Copy", onclick: () => copy(run.command, "Command copied") },
          icon("copy"),
        ),
      ),
      h(
        "p",
        { class: "sub", style: "margin-top: 4px" },
        "llamatop adds --host, --port and --api-key when it starts it.",
      ),

      ...(run.status
        ? [
            h(
              "div",
              { class: "row", style: "align-items: baseline" },
              h("h2", { class: "grow" }, "Log"),
              // the whole log as it is now (its server key is already out of it: src/processes.ts)
              h(
                "button",
                {
                  class: "ghost small",
                  "data-f": "copy-log",
                  title: "Copy the whole log",
                  onclick: () => copy(logs.get(run.id)?.text ?? "", "Log copied"),
                },
                icon("copy"),
                "Copy",
              ),
            ),
            h("pre", { class: "log", id: "log" }, logs.get(run.id)?.text ?? ""),
          ]
        : []),
    ),
  );
}

// ------------------------------------------------------------------ memory: the estimate, then llama.cpp's own

type FitAnswer = { fit: Fit | null; why: string; busy: string[]; self: boolean };
/** llama.cpp's answer per run, for the run as it was asked about (its command, environment, what else runs). */
const fits = new Map<string, { key: string; answer: FitAnswer | null }>();
let fitTimer: ReturnType<typeof setTimeout> | undefined;

function fitKey(run: RunView) {
  // what holds the cards now, this run included: a start or a stop asks llama.cpp again
  const live = state!.runs
    .filter((r) => ["loading", "ready", "stopping"].includes(phaseOf(r)))
    .map((r) => `${r.id}:${phaseOf(r)}`);
  return JSON.stringify([run.command, run.env, run.mmproj, live]);
}

/** Ask where the run would go, a moment after the form stops changing (it takes about a second). */
function askFit(run: RunView, key: string) {
  clearTimeout(fitTimer);
  fitTimer = setTimeout(async () => {
    let answer: FitAnswer;
    try {
      answer = await post<FitAnswer>("run-fit", { id: run.id });
    } catch (e) {
      answer = { fit: null, why: (e as Error).message, busy: [], self: false };
    }
    fits.set(run.id, { key, answer });
    // only the memory part is redrawn: the user may be typing elsewhere
    const current = state?.runs.find((r) => r.id === run.id);
    const el = document.getElementById("memory");
    if (current && el && view.kind === "run" && view.id === run.id) el.replaceWith(memoryView(current));
  }, 400);
}

/** A bar of parts on a whole, with its legend. */
/**
 * The model's split between the cards and the computer's memory, as llama.cpp would load it: a bar when a real
 * part of it stays off the cards (every word then waits on the processor for that part), else one line. A few
 * hundred MB in the computer's memory is normal: llama.cpp keeps the token table there. `tokenTable` (MiB): all the
 * token tables; `disk` (MiB): the part of them read from the disk as needed (src/models.ts Estimate), which
 * llama.cpp counts with the computer's memory but which isn't held there. `cache` (MiB): the expert cache on the
 * cards (--moe-cache-mib). A mixture of experts whose experts stay there (layers with experts in the computer's
 * memory, or an expert cache) is said as such: each word uses only a few experts, so that part costs far less speed
 * than its share says (Qwen4 35B-A3B: 36% of it there, 48 tokens a second on a 16 GB card).
 */
function hostView(f: Fit, tokenTable: number, disk: number, cache = 0): Kid[] {
  const onCards = f.devices.reduce((n, d) => n + d.model, 0);
  const off = f.host.model;
  const whole = onCards + off;
  const fromDisk = Math.min(disk, off);
  // a looped model: its file's layers, and llama.cpp's count with each pass through the loop
  const passes = f.layers?.passes ? ` (${f.layers.passes} with its loop's passes)` : "";
  const layers = f.layers
    ? f.layers.partial
      ? ` ${f.layers.total} layers on the card${passes}, ${f.layers.partial} of them with experts in the computer's memory.`
      : ` ${f.layers.total} layers on the card${passes}.`
    : "";
  const rest = `context ${mib(f.host.context)}, compute ${mib(f.host.compute)}`;
  if (!f.devices.length)
    return [
      h(
        "p",
        { class: "sub", style: "margin-top: 6px" },
        fromDisk > 0
          ? `Computer's memory: model ${mib(off - fromDisk)}, ${rest}. Read from the disk as needed: the big table, ${mib(fromDisk)}.`
          : `Computer's memory: model ${mib(off)}, ${rest}.`,
      ),
    ];
  /** The token tables (`total` MiB of them) in words: the one kept in memory, and the one read from the disk. */
  const tables = (total: number) => {
    const kept = Math.max(0, total - fromDisk);
    if (!fromDisk) return `the token tables (${mib(total)}, always there, a row read per word)`;
    if (kept < 1)
      return `the big table (${mib(fromDisk)}, read from the disk as needed, a row read per word)`;
    return `the token table (${mib(kept)}, kept in memory) and the big table (${mib(fromDisk)}, read from the disk as needed), a row of each read per word`;
  };
  // the token tables alone: on the card, as far as speed goes. Their size from the header when known (with room for
  // llama.cpp's rounding), else a guess: under 1 GB and a tenth of the model
  const tableOnly = tokenTable > 0 ? off <= tokenTable + 64 : off < 1024 && off < whole * 0.1;
  if (tableOnly)
    return [
      h(
        "p",
        { class: "sub", style: "margin-top: 6px" },
        off > 0
          ? `All of the model's layers on the card.${layers} Computer's side: ${tables(off)}, ${rest}.`
          : `All of the model on the card.${layers} Computer's memory: ${rest}.`,
      ),
    ];
  // what costs speed: the model in the computer's memory beyond the token tables
  const real = tokenTable > 0 ? Math.max(0, off - tokenTable) : off;
  const pct = (real / whole) * 100;
  const share = pct < 1 ? "under 1%" : `${Math.round(pct)}%`;
  const beside = tokenTable > 0 && off > real ? `, besides ${tables(off - real)}` : "";
  const experts = cache > 0 || !!f.layers?.partial;
  return [
    h(
      "p",
      { style: "margin-top: 10px" },
      h(
        "b",
        null,
        `The model: ${mib(onCards)} on the card, ${mib(off - fromDisk)} in the computer's memory` +
          (fromDisk > 0 ? `, ${mib(fromDisk)} read from the disk as needed` : ""),
      ),
    ),
    ...bar(
      [
        ["model", "on the card", onCards],
        ["host", "in the computer's memory", off - fromDisk],
        ["disk", "read from the disk", fromDisk],
      ],
      whole,
    ),
    experts
      ? h(
          "p",
          { class: "note" },
          `${mib(real)} of the model (${share}) stays in the computer's memory${beside}: its experts. Each word uses only a few of them, so the processor's part of every word is small${cache > 0 ? `, and the expert cache keeps the most used ones on the card (${mib(cache)})` : ""}: it writes slower than on the card alone, but far less than this share says.${layers} Computer's memory also holds ${rest}.`,
        )
      : h(
          "p",
          { class: "note warn" },
          `${mib(real)} of the model (${share}) stays in the computer's memory${beside}: every word waits on the processor for that part, so it writes ${pct >= 5 ? "much " : ""}slower than on the card alone.${layers} Computer's memory also holds ${rest}.`,
        ),
  ];
}

/**
 * Where a running run really is, from its server's log (src/processes.ts Placement): each card's share of the
 * model, context and compute, and how much of the model stays in the computer's memory beyond the token table.
 */
function placementView(run: RunView, est: RunView["memory"]): Kid[] {
  const p = run.status?.placement;
  const has = (r: Record<string, number> | undefined) => !!r && Object.keys(r).length > 0;
  if (!p || !has(p.model))
    return [
      h(
        "p",
        { class: "sub working" },
        run.status?.phase === "loading"
          ? "Loading: shown once it has loaded."
          : "Its log doesn't say (it was started by an older llamatop, or with a verbosity of its own): restart it to see.",
      ),
    ];
  const MiB = 2 ** 20;
  const names = [...new Set([...Object.keys(p.model), ...Object.keys(p.context), ...Object.keys(p.compute)])];
  const cards = names.filter((n) => !isHostBuffer(n));
  const hostSum = (r: Record<string, number>) =>
    Object.entries(r).reduce((n, [k, v]) => n + (isHostBuffer(k) ? v : 0), 0);
  // the card's size, from llama.cpp's last plan for this run if there is one (else the bar is what it uses)
  const planned = fits.get(run.id)?.answer?.fit?.devices ?? [];
  const devices = cards.map((name, i) => ({
    name,
    total: planned.find((d) => d.name.startsWith(name))?.total ?? 0,
    free: 0,
    model: p.model[name] ?? 0,
    context: p.context[name] ?? 0,
    compute: p.compute[name] ?? 0,
    cache: p.cache?.[name] ?? 0, // (none from an older llamatop's reading of the log)
    vision: i === 0 && run.mmproj ? p.vision : 0, // on the first card unless --no-mmproj-offload
  }));
  const cache = devices.reduce((n, d) => n + d.cache, 0);
  const fitLike = {
    devices,
    host: { model: hostSum(p.model), context: hostSum(p.context), compute: hostSum(p.compute) },
    layers: null,
  } as unknown as Fit;
  const layers = p.layers ? `${p.layers.on} of ${p.layers.of} layers on the card. ` : "";
  return [
    ...devices.flatMap((d) => {
      const parts: [string, string, number][] = [
        ["model", "model", d.model],
        ["context", "context", d.context],
        ["scratch", "compute", d.compute],
        ["vision", "vision", d.vision],
        ["cache", "expert cache", d.cache],
      ];
      const used = parts.reduce((n, [, , x]) => n + x, 0);
      return [
        h(
          "p",
          { style: "margin-top: 10px" },
          h("b", null, d.total ? `${d.name}: ${mib(used)} of ${mib(d.total)}` : `${d.name}: ${mib(used)}`),
          h("span", { class: "sub" }, " · from its log"),
        ),
        ...bar(parts, d.total || used),
      ];
    }),
    cards.length
      ? null
      : h("p", { style: "margin-top: 10px" }, "No graphics card: all of it in the computer's memory."),
    layers ? h("p", { class: "sub", style: "margin-top: 6px" }, layers.trim()) : null,
    ...hostView(fitLike, (est?.tokenTable ?? 0) / MiB, (est?.disk ?? 0) / MiB, cache),
    loadNote(run, fitLike, (est?.tokenTable ?? 0) / MiB, (est?.disk ?? 0) / MiB),
  ];
}

/**
 * A model mapped from its file with a real part of it in the computer's memory (beyond the token tables): when
 * memory runs short the system drops pages of it and reads them again from the disk, and every word waits with
 * the card idle (a stall of minutes, Qwen4 with opencode). Load mode none holds it instead: offered when that,
 * the tables read from the disk included (none can't read them from it), leaves 8 GB of the computer's memory.
 */
function loadNote(run: RunView, f: Fit, tokenTable: number, disk: number): Kid {
  if (!run.mapped || !f.devices.length) return null;
  const off = f.host.model;
  const real = tokenTable > 0 ? off - tokenTable : off;
  if (real < 1024) return null;
  const need = off + f.host.context + f.host.compute;
  const ram = state!.ram / 2 ** 20;
  if (need + 8192 > ram) return null;
  return h(
    "div",
    { class: "note row" },
    h(
      "span",
      { class: "grow" },
      `The model is mapped from its file (Load the model: auto): the system can drop the ${mib(real)} of it kept in the computer's memory when memory runs short, then read it again from the disk while the card waits. With none it's held: ${mib(need)} of the computer's ${mib(ram)}${disk > 0 ? `, the ${mib(Math.min(disk, off))} table included, since it can't be read from the disk then` : ""}.`,
    ),
    h(
      "button",
      { class: "small", onclick: () => update(run, { options: { ...run.options, loadMode: "none" } }) },
      "Use none",
    ),
  );
}

/**
 * What --fit would change, in words: when the run as asked fits the card but not with the margin --fit keeps free
 * (1 GB by default), that's said, with what to free or how to lower the margin; MTP's part (not in llama.cpp's
 * figures) is counted too.
 */
function fitNote(run: RunView, f: Fit, mtp: number): Kid {
  const asked = f.asked.map((d, i) => ({ need: d.self + f.vision + (i === 0 ? mtp : 0), free: d.free }));
  const fitsBare = asked.length > 0 && asked.every((d) => d.need <= d.free);
  const short = asked.length ? Math.max(0, asked[0].need - asked[0].free) : 0;
  if (!f.changed) {
    // llama.cpp left it as asked, but without MTP: with it, it may not fit (or not with the margin)
    if (mtp && short > 0)
      return h(
        "p",
        { class: "note warn" },
        run.draft
          ? `With its draft model it's ${mib(short)} over the card: take the draft off, or free that much.`
          : `With guessing ahead (MTP) it's ${mib(short)} over the card: turn MTP off, or free that much.`,
      );
    return null;
  }
  // in words (one -ot pattern per layer is unreadable), the options themselves a click away
  const fitted = f.fittedWords || f.fitted;
  const copyFitted = h(
    "button",
    {
      class: "small inline",
      "data-f": "copy-fitted",
      title: "Copy the options llama.cpp would use",
      onclick: () => copy(f.fitted, "Options copied"),
    },
    icon("copy"),
    "Options",
  );
  if (fitsBare && f.margin) {
    const room = Math.max(0, asked[0].free - asked[0].need);
    return h(
      "div",
      { class: "note warn" },
      h(
        "p",
        { style: "margin: 0" },
        `It fits the card, but not with llama.cpp's ${mib(f.margin)} margin: --fit keeps that much free, so it moves ${mib(f.reduced || f.margin - room)} to the computer's memory (`,
        fitted,
        "). ",
        copyFitted,
      ),
      h(
        "p",
        { style: "margin: 6px 0 0" },
        run.mmproj && f.vision >= (f.reduced || f.margin - room)
          ? `Free ${mib(f.reduced || f.margin - room)}: no vision would do it (${mib(f.vision)}). Or lower the margin (Fit margin, below; 0: none).`
          : `Free that much (a smaller context${String(run.options.cacheK ?? "f16") === "f16" ? ", a q8_0 cache" : ""}), or lower the margin (Fit margin, below; 0: none).`,
      ),
    );
  }
  const extra = [f.vision ? "vision" : "", mtp ? (run.draft ? "the draft" : "MTP") : ""]
    .filter(Boolean)
    .join(" and ");
  return h(
    "div",
    { class: "note warn" },
    h(
      "p",
      { style: "margin: 0" },
      asked.length
        ? `Doesn't fit as asked: it needs ${mib(asked[0].need)} of the card's ${mib(asked[0].free)} free${extra ? ` (${extra} included, which llama.cpp's --fit doesn't count)` : ""}. --fit would start it with `
        : "Doesn't fit as asked: llama.cpp's --fit would start it with ",
      fitted,
      ". ",
      copyFitted,
    ),
    short
      ? h(
          "p",
          { style: "margin: 6px 0 0" },
          `To keep all of it on the card, free ${mib(short + (f.margin || 0))} with the margin, ${mib(short)} without: ${[
            run.mmproj ? `no vision (${mib(f.vision)})` : "",
            mtp ? (run.draft ? "no draft" : "MTP off") : "",
            "a smaller context",
            String(run.options.cacheK ?? "f16") === "f16" ? "a q8_0 cache" : "",
          ]
            .filter(Boolean)
            .join(", ")}.`,
        )
      : null,
  );
}

function bar(parts: [string, string, number][], whole: number, over = false) {
  const pct = (n: number) => `${Math.max(0, Math.min(100, (n / whole) * 100)).toFixed(1)}%`;
  return [
    h(
      "div",
      { class: `bar${over ? " over" : ""}` },
      ...parts.map(([k, , n]) => h("span", { class: k, style: `width:${pct(n)}` })),
    ),
    h(
      "p",
      { class: "legend sub" },
      ...parts
        .filter(([, , n]) => n > 0)
        .map(([k, label, n]) => h("span", null, h("i", { class: k }), `${label} ${mib(n)}`)),
    ),
  ];
}

/**
 * A run with no context size takes its model's whole context (often 262 144 tokens: gigabytes of KV cache, all
 * of it in the computer's memory once the card sleeps). Said, with the default one click away.
 */
function unsizedNote(run: RunView, modelTokens: number) {
  const want = Math.min(state!.settings.defaultContext, modelTokens || Infinity);
  if (run.options.ctx || modelTokens <= want) return null;
  return h(
    "div",
    { class: "note warn row" },
    h(
      "span",
      { class: "grow" },
      `No context size set: llama.cpp takes the model's full ${tokens(modelTokens)} tokens. pi and opencode work well with far less.`,
    ),
    h(
      "button",
      { class: "small", onclick: () => update(run, { options: { ...run.options, ctx: want } }) },
      `Use ${tokens(want)}`,
    ),
  );
}

function memoryView(run: RunView) {
  const est = run.memory;
  const MiB = 2 ** 20;
  const estimate = est
    ? h(
        "div",
        null,
        h(
          "p",
          null,
          h("b", null, `About ${GB(est.total)}`),
          h(
            "span",
            { class: "sub" },
            ` from the model's header, for ${tokens(est.tokens)} tokens${run.options.ctx ? "" : " (its full context: none set)"}`,
          ),
        ),
        est.disk
          ? h(
              "p",
              { class: "sub" },
              `Besides ${GB(est.disk)} of the model's table read from the disk as needed (Memory → Read big tables from disk), not counted.`,
            )
          : null,
        ...bar(
          [
            ["model", "model", est.weights / MiB],
            ["context", "context", est.kv / MiB],
            ["vision", "vision", est.mmproj / MiB],
            ["mtp", run.draft ? "draft" : "MTP", est.mtp / MiB],
          ],
          est.total / MiB,
        ),
        unsizedNote(run, est.tokens),
      )
    : h("p", { class: "sub" }, "The model file is missing.");

  // running: where it really is, from its own log, instead of a plan made with its memory already taken
  const st = run.status;
  if (st && (st.phase === "loading" || st.phase === "ready"))
    return h(
      "div",
      { class: "card", id: "memory" },
      estimate,
      h("div", { class: "fit" }, h("p", { class: "fit-title" }, "Where it is"), ...placementView(run, est)),
    );

  const had = fits.get(run.id);
  const key = fitKey(run);
  if (!run.missing && had?.key !== key) askFit(run, key);
  const a = had?.answer;
  let layout: Kid;
  if (run.missing) layout = null;
  else if (!a || had?.key !== key)
    layout = h("p", { class: "sub working" }, "Asking llama.cpp where it would go…");
  else if (!a.fit) layout = h("p", { class: "sub" }, `${a.why}: only the estimate above.`);
  else {
    const f = a.fit;
    // the expert cache asked for (--moe-cache-mib): llama-fit-params counts it in the first card's context when
    // experts stay in the computer's memory (Qwen4 35B-A3B: 4.5 GB of "context" for 4 GB of cache), so it's shown
    // apart from it there; less than that (a smaller cache, as small as the experts it would hold): left in it
    const asked = Number(run.options.moeCache) || 0;
    const cacheOf = (i: number, d: { context: number }) =>
      i === 0 && asked > 0 && d.context > asked ? asked : 0;
    layout = h(
      "div",
      null,
      ...f.devices.flatMap((d, i) => {
        const parts: [string, string, number][] = [
          ["model", "model", d.model],
          ["context", "context", d.context - cacheOf(i, d)],
          ["scratch", "compute", d.compute],
          ["vision", "vision", f.vision],
          ["cache", "expert cache", cacheOf(i, d)],
          // llama-fit-params takes neither --spec-type nor -md: MTP's or the draft's part is llamatop's estimate, on
          // the first card
          ["mtp", run.draft ? "draft (estimate)" : "MTP (estimate)", i === 0 ? (est?.mtp ?? 0) / MiB : 0],
        ];
        const used = parts.reduce((n, [, , x]) => n + x, 0);
        return [
          h(
            "p",
            { style: "margin-top: 10px" },
            h("b", null, `${d.name}: ${mib(used)} of ${mib(d.total)}`),
            h("span", { class: "sub" }, ` · ${mib(d.free)} free now`),
          ),
          ...bar(parts, d.total, used > d.free),
        ];
      }),
      f.devices.length
        ? null
        : h("p", { style: "margin-top: 10px" }, "No graphics card: all of it in the computer's memory."),
      ...hostView(
        f,
        (est?.tokenTable ?? 0) / MiB,
        (est?.disk ?? 0) / MiB,
        f.devices[0] ? cacheOf(0, f.devices[0]) : 0,
      ),
      loadNote(run, f, (est?.tokenTable ?? 0) / MiB, (est?.disk ?? 0) / MiB),
      fitNote(run, f, (est?.mtp ?? 0) / MiB),
      a.self
        ? h(
            "p",
            { class: "note" },
            "This run is running: llama.cpp counts the memory it holds as taken, so this is where it would go next to itself. Stop it to see its own layout.",
          )
        : null,
      a.busy.length
        ? h(
            "p",
            { class: "note" },
            `${a.busy.join(", ")} ${a.busy.length > 1 ? "are" : "is"} loaded: the free memory doesn't count what ${a.busy.length > 1 ? "they hold" : "it holds"}.`,
          )
        : null,
      f.problem ? h("p", { class: "error" }, f.problem) : null,
    );
  }
  return h(
    "div",
    { class: "card", id: "memory" },
    estimate,
    h("div", { class: "fit" }, h("p", { class: "fit-title" }, "Where llama.cpp would put it"), layout),
  );
}

async function duplicate(run: RunView) {
  try {
    const { id } = await post<{ id: string }>("run-duplicate", { id: run.id });
    await refresh(true);
    go({ kind: "run", id });
    toast("Duplicated: change what you want to try");
  } catch (e) {
    toast((e as Error).message, true);
  }
}

// the log of the run shown: read in pieces, kept per run so a redraw doesn't lose it
const logs = new Map<string, { seq: number; text: string }>();
/** Runs whose log was scrolled up to read, and where: not pulled down to the newest lines. The others follow them. */
const logReading = new Map<string, number>();
let logTimer: ReturnType<typeof setInterval> | undefined;
function followLog() {
  clearInterval(logTimer);
  const shown = document.getElementById("log");
  if (view.kind !== "run" || !shown) return;
  const id = view.id;
  // a log drawn again (each change redraws the page) starts at its top: back where it was read, or the end
  const toEnd = (pre: HTMLElement) => {
    pre.scrollTop = logReading.get(id) ?? pre.scrollHeight;
  };
  toEnd(shown);
  shown.addEventListener("scroll", () => {
    const atEnd = shown.scrollHeight - shown.scrollTop - shown.clientHeight < 30;
    if (atEnd) logReading.delete(id);
    else logReading.set(id, shown.scrollTop);
  });
  const pull = async () => {
    const have = logs.get(id) ?? { seq: 0, text: "" };
    let got;
    try {
      got = await get<{ lines: string[]; seq: number }>(
        `/api/log?id=${encodeURIComponent(id)}&since=${have.seq}`,
      );
    } catch {
      return;
    }
    if (got.seq < have.seq) have.text = ""; // started again: a new log
    if (got.lines.length) have.text = (have.text + got.lines.join("\n") + "\n").slice(-400_000);
    have.seq = got.seq;
    logs.set(id, have);
    const pre = document.getElementById("log");
    if (!pre) return;
    if (pre.textContent !== have.text) pre.textContent = have.text;
    toEnd(pre);
  };
  void pull();
  logTimer = setInterval(() => void pull(), 1000);
}

// ------------------------------------------------------------------ settings

function addRow(
  placeholder: string,
  f: string,
  add: (v: string) => Promise<unknown>,
  choose?: () => Promise<string | null>,
) {
  const input = h("input", { type: "text", class: "mono", "data-f": f, placeholder });
  const submit = () => {
    const v = input.value.trim();
    if (v) void act(() => add(v));
  };
  input.addEventListener("keydown", (e) => e.key === "Enter" && submit());
  return h(
    "div",
    { class: "row", style: "margin-top: 8px" },
    input,
    h("button", { onclick: submit }, "Add"),
    choose
      ? h(
          "button",
          {
            onclick: async () => {
              const p = await choose();
              if (p) void act(() => add(p));
            },
          },
          "Choose…",
        )
      : null,
  );
}

function settingsView() {
  const s = state!;
  const gw = s.gateway;
  // the user's own devices get in without the key: the QR code carries only the address
  const keyless = !!gw.tailnet?.owners && s.settings.ownDevices;
  const chooseFolder = async () =>
    (await post<{ path: string | null }>("choose-folder", { title: "A folder with models" })).path;
  const chooseFile = async () =>
    (await post<{ path: string | null }>("choose-file", { title: "llama-server, or a llama.cpp checkout" }))
      .path;
  return h(
    "div",
    null,
    h("h1", null, "Settings"),

    h("h2", null, "Model folders"),
    h(
      "div",
      { class: "card list" },
      ...s.commonFolders.map((f) =>
        h(
          "div",
          { class: "line" },
          icon("folder"),
          h("span", { class: "grow mono" }, shortPath(f)),
          h("span", { class: "sub" }, "usual place"),
        ),
      ),
      ...s.settings.folders.map((f) =>
        h(
          "div",
          { class: "line" },
          icon("folder"),
          h("span", { class: "grow mono" }, shortPath(f)),
          h(
            "button",
            {
              class: "ghost small",
              title: "Stop looking here",
              onclick: () => act(() => post("folder-remove", { path: f })),
            },
            icon("trash"),
          ),
        ),
      ),
    ),
    h("p", { class: "sub", style: "margin-top: 6px" }, "Each folder is looked through four levels deep."),
    addRow("~/dev/models", "add-folder", (path) => post("folder-add", { path }), chooseFolder),

    h("h2", null, "llama.cpp builds"),
    h(
      "div",
      { class: "card list" },
      ...(s.binaries.length
        ? s.binaries.map((b) =>
            h(
              "div",
              { class: "line" },
              h("input", {
                type: "radio",
                name: "default-binary",
                title: "The build runs use unless they say otherwise",
                checked: (s.settings.defaultBinary || s.defaultBinary) === b.path,
                onchange: () => act(() => post("settings", { defaultBinary: b.path })),
              }),
              h(
                "span",
                { class: "grow" },
                h("div", { class: "mono" }, shortPath(b.path)),
                h(
                  "div",
                  { class: b.ok ? "sub" : "sub error" },
                  `${b.version}${b.fromPath ? " · on the PATH" : ""}${b.downloaded ? " · downloaded by llamatop" : ""}`,
                ),
              ),
              b.fromPath || b.downloaded
                ? null
                : h(
                    "button",
                    {
                      class: "ghost small",
                      title: "Forget this build",
                      onclick: () => act(() => post("binary-remove", { path: b.path })),
                    },
                    icon("trash"),
                  ),
            ),
          )
        : [
            h(
              "div",
              { class: "line sub" },
              "No llama-server on the PATH: get llama.cpp below, or add a build.",
            ),
          ]),
    ),
    llamaCppCard(),
    h(
      "p",
      { class: "sub", style: "margin-top: 6px" },
      "A llama-server file, or a llama.cpp checkout (its build/bin/llama-server). The selected one is the default.",
    ),
    addRow("~/dev/lab/llama.cpp", "add-binary", (path) => post("binary-add", { path }), chooseFile),

    h("h2", null, "Gateway"),
    h(
      "div",
      { class: "card" },
      gw.error ? h("p", { class: "note warn", style: "margin-top: 0" }, gw.error) : null,
      h(
        "div",
        { class: "grid two" },
        h(
          "label",
          { class: "field" },
          h("span", null, "Port"),
          h("input", {
            type: "text",
            inputmode: "numeric",
            "data-f": "port",
            value: s.settings.gatewayPort,
            onchange: (e: Event) =>
              act(() => post("settings", { gatewayPort: Number((e.target as HTMLInputElement).value) })),
          }),
          h("small", null, "pi and opencode connect here; changing it means writing their configs again."),
        ),
        h(
          "div",
          { class: "field" },
          h("span", null, "Address"),
          h(
            "div",
            { class: "row" },
            h("code", { class: "mono grow selectable" }, gw.url),
            h("button", { class: "small", onclick: () => copy(gw.url) }, icon("copy")),
          ),
        ),
        h(
          "div",
          { class: "field" },
          h("span", null, "API key"),
          h(
            "div",
            { class: "row" },
            h("code", { class: "mono grow" }, `${gw.key.slice(0, 4)}…${gw.key.slice(-4)}`),
            h(
              "button",
              { class: "small", title: "Copy", onclick: () => copy(gw.key, "Key copied") },
              icon("copy"),
            ),
            h(
              "button",
              {
                class: "small",
                onclick: () => {
                  if (
                    confirm(
                      "Make a new key? pi and opencode stop working until their configs are written again.",
                    )
                  )
                    void act(() => post("settings", { newGatewayKey: true }), "New key made");
                },
              },
              "New key",
            ),
          ),
        ),
      ),
      sw(
        "Reachable from your tailnet",
        "Your other devices on Tailscale (a phone, a laptop) can use the runs at the address below, with the API key. Only your own devices are on a tailnet, and Tailscale encrypts what goes between them.",
        s.settings.tailnet,
        "tailnet",
        (v) => act(() => post("settings", { tailnet: v })),
      ),
      gw.tailnet
        ? sw(
            "Your own devices don't need the key",
            gw.tailnet.owners
              ? "A device of the same Tailscale user as this computer gets in without the API key: the app there needs only the address. Devices someone else shared into your tailnet, and tagged ones, still need it; a key sent anyway must be the right one."
              : "Needs the tailscale command, which isn't answering on this computer: until it does, every device needs the key.",
            s.settings.ownDevices,
            "ownDevices",
            (v) => act(() => post("settings", { ownDevices: v })),
          )
        : null,
      gw.tailnet
        ? gw.tailnet.url
          ? h(
              "div",
              { class: "field" },
              h("span", null, "Address on your tailnet"),
              h(
                "div",
                { class: "row" },
                h("code", { class: "mono grow selectable" }, gw.tailnet.url),
                h("button", { class: "small", onclick: () => copy(gw.tailnet!.url) }, icon("copy")),
              ),
              h(
                "small",
                null,
                keyless
                  ? "In the app on your other device: an OpenAI-compatible provider with this address, and no key. Scan the code with its camera to copy it."
                  : "In the app on the other device: an OpenAI-compatible provider with this address and the API key. Scan the codes with its camera to copy them.",
              ),
              qrShown
                ? h(
                    "div",
                    {
                      class: "row",
                      style: "gap: 24px; margin-top: 10px; align-items: start; flex-wrap: wrap",
                    },
                    qr(gw.tailnet.url, "Address"),
                    keyless ? null : qr(gw.key, "API key"),
                    h("button", { class: "small", onclick: () => ((qrShown = false), renderMain()) }, "Hide"),
                  )
                : h(
                    "button",
                    {
                      class: "small",
                      "data-f": "tailnet-qr",
                      style: "margin-top: 8px; justify-self: start",
                      onclick: () => ((qrShown = true), renderMain()),
                    },
                    keyless ? "Show QR code" : "Show QR codes",
                  ),
            )
          : h(
              "p",
              { class: "note warn" },
              "Tailscale isn't up on this computer: start it, and the address shows here.",
            )
        : null,
    ),

    speechSettings(),
    voiceSettings(),

    h("h2", null, "pi and opencode"),
    h(
      "div",
      { class: "card" },
      h(
        "div",
        { class: "grid two" },
        h(
          "label",
          { class: "field" },
          h("span", null, "Provider id"),
          h("input", {
            type: "text",
            class: "mono",
            "data-f": "provider",
            value: s.settings.providerId,
            onchange: (e: Event) =>
              act(() => post("settings", { providerId: (e.target as HTMLInputElement).value })),
          }),
          h("small", null, "Models show up as <provider>/<run name>. llamatop writes only this provider."),
        ),
        h("span", null),
        ...(["pi", "opencode"] as const).map((c) =>
          h(
            "label",
            { class: "field" },
            h("span", null, `${c}'s config`),
            h("input", {
              type: "text",
              class: "mono",
              "data-f": `path-${c}`,
              value: s.settings.configPaths[c],
              placeholder: shortPath(s.configPaths[c]),
              onchange: (e: Event) =>
                act(() => post("settings", { configPaths: { [c]: (e.target as HTMLInputElement).value } })),
            }),
          ),
        ),
      ),
      h(
        "p",
        { style: "margin-top: 12px" },
        h("button", { onclick: () => go({ kind: "clients" }) }, icon("file"), "Their configs…"),
      ),
    ),

    h("h2", null, "Let an agent find the best settings"),
    h(
      "div",
      { class: "card" },
      h(
        "label",
        { class: "switch" },
        h("input", {
          type: "checkbox",
          "data-f": "skill",
          checked: s.skill === "yes",
          disabled: s.skill === "other",
          onchange: (e: Event) => act(() => post("skill", { on: (e.target as HTMLInputElement).checked })),
        }),
        h(
          "span",
          null,
          "The llamatop skill",
          h(
            "small",
            null,
            s.skill === "other"
              ? "Another skill named llamatop is in ~/.agents/skills: move it away to use this one."
              : 'For Claude Code, Codex, pi, opencode and others. Ask one: "find the fastest llamatop settings for my model". It measures them here, saves only new runs, and never changes yours.',
          ),
        ),
      ),
    ),

    h("h2", null, "New runs"),
    h(
      "label",
      { class: "field", style: "max-width: 240px" },
      h("span", null, "Context size"),
      h("input", {
        type: "text",
        inputmode: "numeric",
        "data-f": "default-context",
        value: s.settings.defaultContext,
        onchange: (e: Event) =>
          act(() => post("settings", { defaultContext: Number((e.target as HTMLInputElement).value) })),
      }),
      h(
        "small",
        null,
        "Tokens a new run starts with (less when its model was trained on less). Runs already made keep theirs.",
      ),
    ),

    h("h2", null, "Running"),
    h(
      "div",
      { class: "card" },
      sw(
        "One run at a time",
        "Starting a run, here or on request through the gateway, stops the others first, so two models never fight over a card's memory. An app still answering on the stopped run loses its answer.",
        s.settings.oneRun,
        "one-run",
        (v) => act(() => post("settings", { oneRun: v })),
      ),
    ),
    h(
      "label",
      { class: "field", style: "max-width: 240px; margin-top: 12px" },
      h("span", null, "Stop unused runs after (minutes)"),
      h("input", {
        type: "text",
        inputmode: "numeric",
        "data-f": "unload-after",
        value: s.settings.unloadAfter,
        onchange: (e: Event) =>
          act(() => post("settings", { unloadAfter: Number((e.target as HTMLInputElement).value) })),
      }),
      h(
        "small",
        null,
        "A run started on request stops once nobody has used it for this long, so its card can power down; the next request starts it again. 0: never.",
      ),
    ),

    conversationsSettings(),

    cardsSettings(),

    h("h2", null, "Look"),
    h(
      "label",
      { class: "field", style: "max-width: 240px" },
      h("span", null, "Theme"),
      h(
        "select",
        {
          "data-f": "theme",
          onchange: (e: Event) =>
            act(() => post("settings", { theme: (e.target as HTMLSelectElement).value })),
        },
        ...(["auto", "light", "dark"] as const).map((t) =>
          h("option", { value: t, selected: s.settings.theme === t }, t === "auto" ? "as the system" : t),
        ),
      ),
    ),

    h("h2", null, "About"),
    h(
      "p",
      { class: "sub" },
      `llamatop ${s.version}. Runs llama.cpp's llama-server; downloads nothing but llama.cpp itself, when you have none.`,
    ),
  );
}

/** Settings → Conversations on disk: llama.cpp's --cache-disk for every run whose build has it (src/runs.ts runArgs). */
function conversationsSettings() {
  const s = state!;
  const { dir, files, size } = s.kept;
  const on = s.settings.diskCache;
  const old = s.runs.filter((r) => r.diskCache === false).map((r) => r.name);
  return h(
    "div",
    null,
    h("h2", null, "Conversations on disk"),
    h(
      "div",
      { class: "card" },
      sw(
        "Keep conversations on disk",
        "A run that stops saves what it has read, so when it starts again a long conversation goes on within seconds instead of being read all over. What you said to your models is then in files on this computer, not encrypted. Takes effect the next time each run starts.",
        on,
        "disk-cache",
        (v) => act(() => post("settings", { diskCache: v })),
      ),
      on
        ? h(
            "label",
            { class: "field", style: "max-width: 240px; margin-top: 12px" },
            h("span", null, "At most (GB)"),
            h("input", {
              type: "text",
              inputmode: "numeric",
              "data-f": "disk-cache-gb",
              value: s.settings.diskCacheGB,
              onchange: (e: Event) =>
                act(() => post("settings", { diskCacheGB: Number((e.target as HTMLInputElement).value) })),
            }),
            h("small", null, "For all runs together. The ones unused for longest are deleted to make room."),
          )
        : null,
      on && old.length
        ? h(
            "p",
            { class: "sub", style: "margin-bottom: 0" },
            `Not for ${old.length > 3 ? `${old.length} of the runs` : old.join(", ")}: their llama.cpp build can't (it needs --cache-disk).`,
          )
        : null,
      on || files
        ? h(
            "div",
            { class: "row", style: "margin-top: 12px" },
            h(
              "span",
              { class: "grow sub" },
              files
                ? `${files} saved, ${GB(size)}, in ${shortPath(dir)}`
                : `None saved yet. They go in ${shortPath(dir)}`,
            ),
            files
              ? h(
                  "button",
                  {
                    "data-f": "disk-cache-clear",
                    onclick: () => {
                      if (
                        confirm(
                          "Delete the conversations saved on disk? The apps keep theirs: a model only has to read them again. A loaded run saves its own again when it stops.",
                        )
                      )
                        void act(() => post("conversations-clear", {}), "Deleted");
                    },
                  },
                  "Delete them…",
                )
              : null,
          )
        : null,
    ),
  );
}

/** Settings → Speech to text: the speech model the gateway's /v1/audio/transcriptions runs (src/speech.ts). */
function speechSettings() {
  const s = state!;
  const found = s.models.filter((m) => m.kind === "speech");
  const chosen = s.speech;
  const want = s.settings.speechModel;
  return h(
    "div",
    null,
    h("h2", null, "Speech to text"),
    h(
      "div",
      { class: "card" },
      found.length
        ? h(
            "div",
            { class: "grid two" },
            h(
              "label",
              { class: "field" },
              h("span", null, "Model"),
              h(
                "select",
                {
                  "data-f": "speech-model",
                  onchange: (e: Event) =>
                    act(() => post("settings", { speechModel: (e.target as HTMLSelectElement).value })),
                },
                h("option", { value: "", selected: want === "" }, `The first found (${found[0].title})`),
                ...found.map((m) =>
                  h("option", { value: m.path, selected: want === m.path }, `${m.title} · ${m.quant}`),
                ),
                h("option", { value: "off", selected: want === "off" }, "Off"),
              ),
              h(
                "small",
                null,
                `Runs on the processor, so the graphics cards stay the runs'. Loaded on the first request, unloaded after 10 idle minutes.${s.ffmpeg.path ? ` Reads recordings with ${s.ffmpeg.path}.` : ""}`,
              ),
            ),
            h(
              "label",
              { class: "field" },
              h("span", null, "Language when the app names none"),
              h("input", {
                type: "text",
                "data-f": "speech-language",
                placeholder: chosen?.detects ? "the model tells" : (chosen?.languages[0] ?? "en"),
                value: s.settings.speechLanguage,
                onchange: (e: Event) =>
                  act(() => post("settings", { speechLanguage: (e.target as HTMLInputElement).value })),
              }),
              h(
                "small",
                null,
                chosen
                  ? `${chosen.title} knows ${chosen.languages.join(", ") || "its languages"}${chosen.detects ? ", and tells which one it hears" : ""}.`
                  : "",
              ),
            ),
          )
        : h(
            "p",
            { class: "sub", style: "margin: 0" },
            "No speech model found: put a transcribe.cpp model (a GGUF from huggingface.co/handy-computer, such as Cohere Transcribe) in one of the model folders.",
          ),
      chosen ? ffmpegNote() : null,
      chosen
        ? h(
            "p",
            { class: "sub", style: "margin-bottom: 0" },
            `Apps send recordings to the gateway's /v1/audio/transcriptions (OpenAI's), as model "${chosen.name}", with the API key.`,
          )
        : null,
    ),
  );
}

/** Settings → Reading aloud: the voice the gateway's /v1/audio/speech reads with (src/voice.ts). */
function voiceSettings() {
  const s = state!;
  const found = s.models.filter((m) => m.voice);
  const first = found.find((m) => m.kind === "voice");
  const want = s.settings.voiceModel;
  return h(
    "div",
    null,
    h("h2", null, "Reading aloud"),
    h(
      "div",
      { class: "card" },
      found.length
        ? h(
            "label",
            { class: "field" },
            h("span", null, "Voice"),
            h(
              "select",
              {
                "data-f": "voice-model",
                onchange: (e: Event) =>
                  act(() => post("settings", { voiceModel: (e.target as HTMLSelectElement).value })),
              },
              h(
                "option",
                { value: "", selected: want === "" },
                first ? `The first found (${first.title})` : "None",
              ),
              ...found.map((m) =>
                h("option", { value: m.path, selected: want === m.path }, `${m.title} · ${m.quant}`),
              ),
              h("option", { value: "off", selected: want === "off" }, "Off"),
            ),
            h("small", null, VOICE_RUNS),
          )
        : h(
            "p",
            { class: "sub", style: "margin: 0" },
            "No voice found: put one llama.cpp can run (such as Kokoro, huggingface.co/ggml-org/Kokoro-82M-GGUF: the model and its mmproj) in a folder of its own, in one of the model folders.",
          ),
      voiceNote(),
    ),
  );
}

/** "Allow…" was clicked: the script it runs is shown, waiting for "Run it". */
let allowShown = false;

/** Settings → Gateway: the QR codes for another device are shown (they carry the key). */
let qrShown = false;

/** A QR code of `text`, dark on white whatever the theme (a camera needs the contrast), with its quiet zone. */
function qr(text: string, label: string) {
  const { data, size } = encode(text, { ecc: "M", border: 4 });
  const scale = Math.max(3, Math.floor(200 / size));
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size * scale;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", label);
  canvas.style.borderRadius = "6px";
  const g = canvas.getContext("2d")!;
  g.fillStyle = "#fff";
  g.fillRect(0, 0, canvas.width, canvas.height);
  g.fillStyle = "#000";
  data.forEach((row, y) => row.forEach((dark, x) => dark && g.fillRect(x * scale, y * scale, scale, scale)));
  return h(
    "figure",
    { class: "qr", style: "margin: 0; display: grid; gap: 6px; justify-items: center" },
    canvas,
    h("figcaption", { class: "sub" }, label),
  );
}

/** Settings → Graphics cards: kept awake while a model runs (src/awake.ts). */
function cardsSettings() {
  const s = state!;
  const { list, holding, error } = s.cards;
  if (!list.length) return null; // no card that powers down when idle: nothing to keep awake
  const on = s.settings.keepCardsAwake;
  const allowed = list.every((c) => c.writable || c.control === "on");
  return h(
    "div",
    null,
    h("h2", null, "Graphics cards"),
    h(
      "div",
      { class: "card" },
      sw(
        "Keep them awake while a model runs",
        "A card that powers down when idle first copies what it holds (the model) into the computer's memory, and back on the next request: a slow answer, and when memory is short, programs are killed to make room.",
        on,
        "keep-awake",
        (v) => act(() => post("settings", { keepCardsAwake: v })),
      ),
      h(
        "div",
        { class: "list", style: "margin-top: 10px" },
        ...list.map((c) =>
          h(
            "div",
            { class: "line" },
            h("span", { class: "grow mono" }, `${c.vendor} ${c.address}`),
            h(
              "span",
              { class: "sub" },
              `${c.screen ? "screen · " : ""}${c.control === "on" ? "kept awake" : c.status === "suspended" ? "powered down" : "powers down when idle"}`,
            ),
          ),
        ),
      ),
      on && !allowed && !allowShown
        ? h(
            "p",
            { class: "note warn row" },
            h(
              "span",
              { class: "grow" },
              "llamatop may not change their power saving yet: allowing it adds a udev rule that hands it over (asks for your password, once).",
            ),
            h(
              "button",
              { "data-f": "cards-allow", onclick: () => ((allowShown = true), renderMain()) },
              "Allow…",
            ),
          )
        : null,
      on && !allowed && allowShown
        ? h(
            "div",
            { class: "note warn" },
            h(
              "p",
              { style: "margin: 0 0 8px" },
              "Allowing runs this as root (your system asks for your password). Nothing else:",
            ),
            h("pre", { class: "log", style: "height: auto" }, s.cards.allowScript),
            h(
              "p",
              { class: "sub", style: "margin: 8px 0" },
              "It writes a udev rule that, at every start, hands each graphics card's power/control file to you, and hands them over now. Undo it by deleting that file.",
            ),
            h(
              "div",
              { class: "row" },
              h(
                "button",
                {
                  class: "go",
                  "data-f": "cards-allow-run",
                  onclick: () =>
                    act(async () => {
                      await post("cards-allow");
                      allowShown = false;
                    }, "Allowed"),
                },
                "Run it…",
              ),
              h("button", { onclick: () => ((allowShown = false), renderMain()) }, "Cancel"),
            ),
          )
        : null,
      error && allowed ? h("p", { class: "note warn" }, error) : null,
      on && holding ? h("p", { class: "note" }, "Kept awake now: a model is running.") : null,
    ),
  );
}

// ------------------------------------------------------------------ pi and opencode: written as runs change

/** Under a run's switches: where it is listed now, or why it couldn't be. */
function clientStatus(run: RunView) {
  const s = state!;
  const lines = (["pi", "opencode"] as const)
    .filter((c) => run.clients[c])
    .map((c) => {
      const st = s.clients[c];
      if (st.error) return h("p", { class: "error" }, `${c}: ${st.error}`);
      return h(
        "p",
        { class: "sub" },
        `In ${c}'s ${shortPath(st.path)}: pick ${s.settings.providerId}/${run.name} there.`,
      );
    });
  return h(
    "div",
    { style: "margin-top: 8px" },
    ...(lines.length
      ? lines
      : [
          h(
            "p",
            { class: "sub" },
            "Turned on, a run is written into that tool's config at once, and kept up to date.",
          ),
        ]),
    h(
      "p",
      { style: "margin-top: 8px" },
      h("button", { class: "small", onclick: () => go({ kind: "clients" }) }, icon("file"), "Their configs…"),
    ),
  );
}

function clientsView() {
  const s = state!;
  return h(
    "div",
    null,
    h("h1", null, "pi and opencode"),
    h(
      "p",
      { class: "sub", style: "margin: 4px 0 6px" },
      `Each gets a provider "${s.settings.providerId}" pointing at the gateway, listing the runs turned on for it, written as soon as runs change. Nothing else in the file is touched; the file as it was before llamatop first changed it is kept as <file>.llamatop-backup.`,
    ),
    ...(["pi", "opencode"] as const).map((c) => clientView(c)),
  );
}

function clientView(c: "pi" | "opencode") {
  const st = state!.clients[c];
  return h(
    "div",
    null,
    h("h2", null, c),
    h(
      "div",
      { class: "card" },
      h("p", { class: "mono" }, shortPath(st.path || state!.configPaths[c])),
      h(
        "p",
        { class: "sub", style: "margin-top: 4px" },
        st.listed.length
          ? `Lists ${st.listed.join(", ")}.`
          : "No run is turned on for it: llamatop's provider isn't in it.",
      ),
      st.error ? h("p", { class: "note warn" }, st.error) : null,
      ...st.others.map((o) =>
        h(
          "div",
          { class: "note warn row" },
          h(
            "span",
            { class: "grow" },
            `Your provider "${o.id}" also points at the gateway's port, with models of its own${o.models.length ? ` (${o.models.slice(0, 4).join(", ")}${o.models.length > 4 ? "…" : ""})` : ""}. They reach llamatop only if a run has the same name.`,
          ),
          h(
            "button",
            {
              class: "small",
              onclick: () => {
                if (
                  confirm(
                    `Remove the provider "${o.id}" from ${shortPath(st.path)}? The file before llamatop's first change is kept as a backup.`,
                  )
                )
                  void act(
                    () => post("client-remove-provider", { client: c, id: o.id }),
                    `"${o.id}" removed`,
                  );
              },
            },
            "Remove it",
          ),
        ),
      ),
    ),
  );
}

void refresh(true);
