// llamatop in Electron. The main process runs llamatop itself (src/core.ts: the runs, their llama-servers,
// the gateway) and the small server its window talks to (src/server.ts). All the Electron code is in this
// folder; the rest of llamatop doesn't know it's there. As in Tandem's shell/electron/main.ts.
//
// Closing the window quits, and quitting stops every llama-server first (the user's choice: models don't
// outlive the app).
//
//   --dev        print a link that opens the window's page in a normal browser (for testing)
//   --no-window  start without opening the window (testing; stop it with Ctrl+C)
// LLAMATOP_USERDATA moves the app's own files (testing: never the real settings, runs and window place).

import { app, type BrowserWindow, dialog, Menu, nativeTheme, session } from "electron";
import { createWriteStream, mkdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { Core, type Theme } from "../../src/core.ts";
import { cookieName } from "../../src/guard.ts";
import { serve } from "../../src/server.ts";
import { appMenu } from "./menu.ts";
import { openWindow } from "./windows.ts";

/** The application's files: the checkout, or the package (this file is dist/app/electron.mjs in both). */
const APP_DIR = fileURLToPath(new URL("../../", import.meta.url));
const DEV = process.argv.includes("--dev");
const NO_WINDOW = process.argv.includes("--no-window");
const ICON = join(APP_DIR, "app", "icon.png");
/**
 * Speech to text's engine (acp-chat's speech-worker.mjs) and the native packages it loads, in node_modules beside
 * it: the package carries its system's, unpacked from the archive (builder.yml); the checkout has one folder per
 * system (tools/speech-modules.ts).
 */
const SPEECH = app.isPackaged
  ? join(APP_DIR.replace(/app\.asar([\\/])/, "app.asar.unpacked$1"), "dist", "speech")
  : join(APP_DIR, "dist", "speech", `${process.platform}-${process.arch}`);

if (process.env.LLAMATOP_USERDATA) app.setPath("userData", process.env.LLAMATOP_USERDATA);
// Chromium's own log lines: only fatal ones in the package (on GNOME's Wayland it writes one every few frames)
if (app.isPackaged) app.commandLine.appendSwitch("log-level", "3");

let mainWindow: BrowserWindow | null = null;
let quitting = false;
let stopped = false;

/**
 * The main process's output, kept for when something goes wrong (userData/journal.log, restarted past 5 MB):
 * a desktop app's stderr goes nowhere anyone looks. Still printed too, from a terminal. The llama-servers'
 * own output is in the window (each run's log), not here.
 */
function journal() {
  const path = join(app.getPath("userData"), "journal.log");
  let big = false;
  try {
    big = statSync(path).size > 5_000_000;
  } catch {
    /* none yet */
  }
  mkdirSync(app.getPath("userData"), { recursive: true });
  const out = createWriteStream(path, { flags: big ? "w" : "a" });
  out.write(`\n--- ${new Date().toISOString()} llamatop ${app.getVersion()}\n`);
  for (const level of ["log", "warn", "error"] as const) {
    const print = console[level].bind(console);
    console[level] = (...args: unknown[]) => {
      out.write(`${args.map((a) => (a instanceof Error ? (a.stack ?? a.message) : String(a))).join(" ")}\n`);
      print(...args);
    };
  }
}

const themeSource = (theme: Theme) => (theme === "auto" ? "system" : theme);

async function main() {
  journal();
  Menu.setApplicationMenu(appMenu());
  const ses = session.defaultSession;
  const allowed = new Set(["clipboard-sanitized-write"]);
  ses.setPermissionRequestHandler((_wc, permission, done) => done(allowed.has(permission)));
  ses.setPermissionCheckHandler((_wc, permission) => allowed.has(permission));

  const core = new Core(join(app.getPath("userData"), "state"), {
    speechWorker: join(SPEECH, "speech-worker.mjs"),
  });
  core.appVersion = app.getVersion();
  core.autoGetLlamaCpp = true; // no llama-server anywhere: llama.cpp's own build is downloaded (src/llamacpp.ts)
  const pick = async (title: string, properties: ("openDirectory" | "openFile" | "showHiddenFiles")[]) => {
    const options = { title, defaultPath: app.getPath("home"), properties };
    const r = mainWindow
      ? await dialog.showOpenDialog(mainWindow, options)
      : await dialog.showOpenDialog(options);
    return r.canceled ? null : (r.filePaths[0] ?? null);
  };
  core.shell = {
    chooseFolder: (title) => pick(title, ["openDirectory", "showHiddenFiles"]),
    chooseFile: (title) => pick(title, ["openFile", "showHiddenFiles"]),
    setTheme: (theme) => (nativeTheme.themeSource = themeSource(theme)),
  };
  nativeTheme.themeSource = themeSource(core.settings.theme);
  await core.init();

  const served = await serve(core, join(APP_DIR, "app", "ui", "dist"));
  await ses.cookies.set({
    url: served.origin,
    name: cookieName(Number(new URL(served.origin).port)),
    value: served.secret,
    httpOnly: true,
    sameSite: "strict",
  });

  // quitting waits for the llama-servers to stop (asked, then killed after 5 s): none is left behind
  app.on("before-quit", (e) => {
    quitting = true;
    if (stopped) return;
    e.preventDefault();
    void core.stop().finally(() => {
      stopped = true;
      served.close();
      app.quit();
    });
  });
  for (const signal of ["SIGINT", "SIGTERM"] as const) process.on(signal, () => app.quit());

  const createWindow = () => {
    const win = openWindow(served.origin, ICON);
    win.on("closed", () => {
      mainWindow = null;
      if (!quitting) app.quit();
    });
    return win;
  };
  app.on("second-instance", () => {
    // opened again while quitting (the servers take a few seconds to stop): open again once this one is gone,
    // from the AppImage itself when it is one (the running files are inside it, unmounted on exit)
    if (quitting) {
      const image = process.env.APPIMAGE;
      app.relaunch(image ? { execPath: image, args: process.argv.slice(1) } : undefined);
      return;
    }
    if (!mainWindow) mainWindow = createWindow();
    if (mainWindow.isMinimized()) mainWindow.restore();
    mainWindow.show();
    mainWindow.focus();
  });
  if (DEV) console.log(`llamatop: ${served.origin}/?k=${served.secret}`);
  if (!NO_WINDOW) mainWindow = createWindow();
}

// one llamatop: a second launch brings the first forward (two would fight over the gateway's port)
if (!app.requestSingleInstanceLock()) app.quit();
else {
  app.on("window-all-closed", () => {
    if (!NO_WINDOW) app.quit();
  });
  app
    .whenReady()
    .then(main)
    .catch((e: Error) => {
      console.error(e);
      dialog.showErrorBox("llamatop", `llamatop could not start: ${e.message}`);
      app.exit(1);
    });
}
