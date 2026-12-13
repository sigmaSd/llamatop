import { chmodSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "vite-plus/test";
import { findFfmpeg, installCommand, parseOsRelease } from "../src/ffmpeg.ts";
import { HOME } from "./_env.ts";

test("ffmpeg: found on the PATH, else not, where the usual folders don't have it either", () => {
  const dir = join(HOME, "ffmpeg-bin");
  mkdirSync(dir, { recursive: true });
  const exe = join(dir, "ffmpeg");
  writeFileSync(exe, "#!/bin/sh\n");
  chmodSync(exe, 0o755);
  expect(findFfmpeg({ PATH: dir }, "linux")).toBe(exe);
  // macOS's usual folders are Homebrew's: none of them has it here
  expect(findFfmpeg({ PATH: join(HOME, "nowhere") }, "darwin")).toBeNull();
});

test("ffmpeg: the install command, by system and distribution", () => {
  const fedora = parseOsRelease('NAME="Fedora Linux"\nID=fedora\nVERSION_ID=45\n');
  expect(fedora.ID).toBe("fedora");
  expect(installCommand("linux", fedora)).toBe("sudo dnf install ffmpeg-free");
  expect(installCommand("linux", parseOsRelease('ID=pop\nID_LIKE="ubuntu debian"\n'))).toBe(
    "sudo apt install ffmpeg",
  );
  expect(installCommand("linux", parseOsRelease("ID=endeavouros\nID_LIKE=arch\n"))).toBe(
    "sudo pacman -S ffmpeg",
  );
  expect(installCommand("linux", parseOsRelease('ID="opensuse-tumbleweed"\n'))).toBe(
    "sudo zypper install ffmpeg",
  );
  expect(installCommand("linux", {})).toBe("your system's ffmpeg package");
  expect(installCommand("darwin", {})).toBe("brew install ffmpeg");
  expect(installCommand("win32", {})).toBe("winget install ffmpeg");
});
