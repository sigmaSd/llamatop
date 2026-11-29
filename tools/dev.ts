// llamatop without Electron, for trying the window in a browser and for tests by hand:
//   node tools/dev.ts --state=<folder> [--port=8787] [--version=x.y.z]
// starts the core (its own files in <folder>, never the real ones: but pi's and opencode's configs are still
// the real ones unless changed in Settings) and the window's server, and prints a link that opens the page.
// What needs the desktop shell (the folder dialog) does nothing here: type the path instead. `vp build`
// first: the page is served from app/ui/dist. Ctrl+C stops every llama-server it started.

import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { Core } from "../src/core.ts";
import { serve } from "../src/server.ts";

const arg = (name: string) =>
  process.argv
    .find((a) => a.startsWith(`--${name}=`))
    ?.split("=")
    .slice(1)
    .join("=");
const root = fileURLToPath(new URL("..", import.meta.url));
const state = arg("state");
if (!state) {
  console.error("usage: node tools/dev.ts --state=<folder> [--port=8787]");
  process.exit(1);
}

const core = new Core(state);
core.appVersion = arg("version") ?? "dev"; // --version=1.2.3: as a release shows it (screenshots)
await core.init();
const served = await serve(core, join(root, "app", "ui", "dist"), Number(arg("port") ?? 0));
console.log(`llamatop: ${served.origin}/?k=${served.secret}`);
console.log(`gateway: ${core.gatewayUrl()}${core.gatewayError ? ` (${core.gatewayError})` : ""}`);
const quit = () => {
  served.close();
  void core.stop().finally(() => process.exit(0));
};
process.on("SIGINT", quit);
process.on("SIGTERM", quit);
