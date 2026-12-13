// ffmpeg, which speech to text needs (src/speech.ts: it turns a recording into the 16 kHz samples a speech model
// reads). Not bundled: found on the PATH, or where the usual installers put it, which an app started from the
// dock or the menu may not have on its PATH (Homebrew's folders on macOS, winget's links on Windows); when it
// isn't there, the window says how to install it on this system.

import { readFileSync } from "node:fs";
import { delimiter, join } from "node:path";
import { runnable } from "./binaries.ts";

/** Folders looked in after the PATH. */
function usual(env: NodeJS.ProcessEnv, platform: NodeJS.Platform): string[] {
  if (platform === "darwin") return ["/opt/homebrew/bin", "/usr/local/bin", "/opt/local/bin"];
  if (platform === "win32")
    return [
      env.LOCALAPPDATA ? join(env.LOCALAPPDATA, "Microsoft", "WinGet", "Links") : "",
      env.ProgramFiles ? join(env.ProgramFiles, "ffmpeg", "bin") : "",
      "C:\\ffmpeg\\bin",
      env.USERPROFILE ? join(env.USERPROFILE, "scoop", "shims") : "",
      env.ChocolateyInstall ? join(env.ChocolateyInstall, "bin") : "",
    ];
  return ["/usr/bin", "/usr/local/bin", "/snap/bin"];
}

/** Where ffmpeg is: the PATH's, else one of the usual folders; null when it isn't installed. */
export function findFfmpeg(env = process.env, platform = process.platform): string | null {
  const name = platform === "win32" ? "ffmpeg.exe" : "ffmpeg";
  for (const dir of [...(env.PATH ?? "").split(delimiter), ...usual(env, platform)]) {
    if (!dir) continue;
    const p = join(dir, name);
    if (runnable(p)) return p;
  }
  return null;
}

/** The command that installs ffmpeg here: by system, and on Linux by distribution (/etc/os-release). */
export function installCommand(platform = process.platform, osRelease = readOsRelease()): string {
  if (platform === "darwin") return "brew install ffmpeg";
  if (platform === "win32") return "winget install ffmpeg";
  const ids = [osRelease.ID, ...(osRelease.ID_LIKE ?? "").split(/\s+/)].filter(Boolean);
  if (ids.includes("fedora") || ids.includes("rhel")) return "sudo dnf install ffmpeg-free";
  if (ids.includes("debian") || ids.includes("ubuntu")) return "sudo apt install ffmpeg";
  if (ids.includes("arch")) return "sudo pacman -S ffmpeg";
  if (ids.some((i) => i.startsWith("opensuse") || i === "suse")) return "sudo zypper install ffmpeg";
  return "your system's ffmpeg package";
}

/** /etc/os-release's KEY=value lines (quotes off); empty when there's none. */
export function parseOsRelease(text: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const line of text.split("\n")) {
    const m = line.match(/^([A-Z_]+)=(.*)$/);
    if (m) out[m[1]] = m[2].replace(/^["']|["']$/g, "");
  }
  return out;
}

function readOsRelease(): Record<string, string> {
  try {
    return parseOsRelease(readFileSync("/etc/os-release", "utf8"));
  } catch {
    return {};
  }
}

/** findFfmpeg, asked again at most every few seconds: the window's state reads it at every change. */
export class Ffmpeg {
  #at = 0;
  #path: string | null = null;
  readonly install = installCommand();
  path(): string | null {
    if (Date.now() - this.#at > 3000) {
      this.#path = findFfmpeg();
      this.#at = Date.now();
    }
    return this.#path;
  }
}
