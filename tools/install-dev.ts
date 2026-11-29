// Make the llamatop in the desktop menu run this checkout (`vp run install-dev`), for working on it: every launch
// rebuilds the window and the Electron entry (well under a second) and starts Electron on the source, so what
// opens is always the code as it is now. A build that fails keeps the last one.
//   ~/.local/bin/llamatop                         the launcher (a shell script)
//   ~/.local/share/applications/llamatop.desktop  the menu entry, pointing at it
// `vp run install-app` puts the installed AppImage back. The app's own files (~/.config/llamatop) are shared by
// both and not touched; llama-servers it starts stop with it as usual.

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { chmod, copyFile, mkdir, rm, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const home = process.env.HOME!;
const root = fileURLToPath(new URL("..", import.meta.url)).replace(/\/$/, "");
const bin = `${home}/.local/bin/llamatop`;
const desktop = `${home}/.local/share/applications/llamatop.desktop`;
const iconDir = `${home}/.local/share/icons/hicolor/scalable/apps`;

await mkdir(`${home}/.local/bin`, { recursive: true });
await rm(bin).catch(() => {}); // the AppImage's symlink
await writeFile(
  bin,
  `#!/bin/sh
# llamatop from the checkout at ${root} (written by its tools/install-dev.ts;
# \`vp run install-app\` there puts the AppImage back)
cd "${root}" || exit 1
log="\${XDG_STATE_HOME:-$HOME/.local/state}/llamatop-dev-build.log"
mkdir -p "$(dirname "$log")"
# the page and the Electron entry as the source is now; on failure the last build stays (see the log)
{ node_modules/.bin/vp build && node_modules/.bin/vp pack; } > "$log" 2>&1
exec node_modules/.bin/electron . "$@"
`,
);
await chmod(bin, 0o755);

await mkdir(iconDir, { recursive: true });
await copyFile(`${root}/app/icon.svg`, `${iconDir}/llamatop.svg`);
// GNOME reads the icon theme's cache, not the folder: with a cache there (written by an earlier install), a
// new icon stays invisible until the cache is written again. Only an existing cache is refreshed: making one
// could hide icons other apps install later (as in tools/install.ts).
const hicolor = `${home}/.local/share/icons/hicolor`;
if (existsSync(`${hicolor}/icon-theme.cache`)) {
  spawnSync("gtk-update-icon-cache", ["-f", "-t", hicolor], { stdio: "ignore" });
}
await mkdir(`${home}/.local/share/applications`, { recursive: true });
await writeFile(
  desktop,
  `[Desktop Entry]
Type=Application
Name=llamatop
Comment=Run your GGUF models with llama.cpp
Exec=${bin} %U
Icon=llamatop
Terminal=false
StartupWMClass=llamatop
Categories=Development;
`,
);
console.log(`llamatop in the menu now runs ${root}:\n  ${bin}\n  ${desktop}`);
