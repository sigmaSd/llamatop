// Keeping the graphics cards awake while a model runs.
//
// A card that isn't drawing a screen powers itself down after a few seconds without work (runtime power
// management: amdgpu's default is 5 s). Its memory loses power with it, so the driver first copies all it holds —
// a loaded model and its KV cache, many gigabytes — into the computer's memory, and back on the next request.
// Between two requests that is a slow first token; when the computer's memory is short, the kernel kills
// programs to make room (it did: an RX 7600 XT holding a Vulkan llama-server's model, 31 GB of RAM and 16 GB of
// swap full). A CUDA or ROCm program keeps its card awake; a Vulkan one doesn't.
//
// So while a run is loading or ready, llamatop writes "on" into each card's power/control ("don't power down")
// and puts back what was there when the last run stops. Those files belong to root: llamatop asks once, through
// pkexec, for a udev rule that hands them to the user (and hands them over at once). What it changed is written
// to a file as it changes them, so that after a crash the next launch puts them back.

import { execFile } from "node:child_process";
import { accessSync, constants, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { userInfo } from "node:os";
import { join } from "node:path";

export const PCI = "/sys/bus/pci/devices";
export const RULE_FILE = "/etc/udev/rules.d/70-llamatop-gpu-power.rules";

const VENDORS: Record<string, string> = { "0x1002": "AMD", "0x10de": "NVIDIA", "0x8086": "Intel" };

export interface Card {
  /** The PCI address, as in lspci: 0000:03:00.0 */
  address: string;
  vendor: string;
  /** "auto": powers down when idle; "on": kept awake. */
  control: string;
  /** "active", "suspended" (powered down)… */
  status: string;
  /** It's the card the computer started its screen on (boot_vga). */
  screen: boolean;
  /** llamatop may write its power/control (the udev rule handed it over). */
  writable: boolean;
}

const read = (path: string) => {
  try {
    return readFileSync(path, "utf8").trim();
  } catch {
    return "";
  }
};

/** The graphics cards (PCI display class 0x03) that power down when idle, or could. */
export function findCards(root = PCI): Card[] {
  let names: string[];
  try {
    names = readdirSync(root);
  } catch {
    return []; // not Linux
  }
  const cards: Card[] = [];
  for (const address of names.sort()) {
    const dir = join(root, address);
    if (!read(join(dir, "class")).startsWith("0x03")) continue;
    const control = read(join(dir, "power/control"));
    const status = read(join(dir, "power/runtime_status"));
    if (!control || !status || status === "unsupported") continue;
    let writable = true;
    try {
      accessSync(join(dir, "power/control"), constants.W_OK);
    } catch {
      writable = false;
    }
    const vendor = read(join(dir, "vendor"));
    cards.push({
      address,
      vendor: VENDORS[vendor] ?? vendor,
      control,
      status,
      screen: read(join(dir, "boot_vga")) === "1",
      writable,
    });
  }
  return cards;
}

/** The udev rule that hands each graphics card's power/control to the user `uid`, at every start. */
export function udevRule(uid: number) {
  return [
    "# llamatop: lets the user switch graphics cards' power saving (keeps them awake while a model runs)",
    `ACTION=="add", SUBSYSTEM=="pci", ATTR{class}=="0x03*", TEST=="power/control", RUN+="/bin/chown ${uid} /sys%p/power/control"`,
    "",
  ].join("\n");
}

export class Awake {
  #root: string;
  #file: string;
  /** The cards llamatop set to "on", and what they were. */
  #held = new Map<string, string>();
  error = "";

  /** `file`: where what llamatop changed is kept until it's put back (its state folder's awake.json). */
  constructor(file: string, root = PCI) {
    this.#file = file;
    this.#root = root;
  }

  get holding() {
    return this.#held.size > 0;
  }

  cards() {
    return findCards(this.#root);
  }

  #write(address: string, value: string) {
    writeFileSync(join(this.#root, address, "power/control"), value);
  }

  #save() {
    try {
      if (this.#held.size) writeFileSync(this.#file, JSON.stringify(Object.fromEntries(this.#held)));
      else rmSync(this.#file, { force: true });
    } catch {
      /* the cards are put back at the end either way; only a crash would leave them on */
    }
  }

  /** Put back what a crashed llamatop left kept awake. */
  recover() {
    let left: Record<string, string> = {};
    try {
      left = JSON.parse(readFileSync(this.#file, "utf8")) as typeof left;
    } catch {
      return;
    }
    for (const [address, was] of Object.entries(left)) this.#held.set(address, was);
    this.hold(false);
  }

  /** Keep the cards awake (true) or let them power down again as they did before (false). */
  hold(on: boolean) {
    this.error = "";
    if (on) {
      for (const card of this.cards()) {
        if (this.#held.has(card.address) || card.control === "on") continue; // already awake: not ours to undo
        if (!card.writable) {
          this.error = "llamatop may not change the cards' power saving yet";
          continue;
        }
        try {
          this.#write(card.address, "on");
          this.#held.set(card.address, card.control);
        } catch (e) {
          this.error = (e as Error).message;
        }
      }
    } else {
      for (const [address, was] of this.#held) {
        try {
          this.#write(address, was);
        } catch {
          /* the card is gone, or no longer ours: nothing to put back */
        }
        this.#held.delete(address);
      }
    }
    this.#save();
  }

  /**
   * What "Allow" runs as root, word for word: the window shows this very text before asking for the password.
   * Writes the udev rule, and hands the cards' files over now too (the rule acts at the next start).
   */
  allowScript(uid = userInfo().uid) {
    const files = this.cards()
      .map((c) => join(this.#root, c.address, "power/control"))
      .filter((f) => /^\/sys\/bus\/pci\/devices\/[\w:.]+\/power\/control$/.test(f));
    return [
      "set -e",
      `cat > ${RULE_FILE} <<'EOF'`,
      udevRule(uid).trimEnd(),
      "EOF",
      ...files.map((f) => `chown ${uid} ${f}`),
      "",
    ].join("\n");
  }

  /**
   * Run allowScript() through pkexec (the system's password dialog). Resolves when done; rejects with the
   * reason when refused.
   */
  allow(uid = userInfo().uid): Promise<void> {
    const script = this.allowScript(uid);
    return new Promise((resolve, reject) => {
      execFile("pkexec", ["/bin/sh", "-c", script], (err, _out, stderr) => {
        if (!err) return resolve();
        // pkexec: 126 the dialog was dismissed, 127 not authorized
        const code = (err as { code?: number | string }).code;
        reject(
          new Error(
            code === 126 || code === 127
              ? "Not allowed (the password dialog was closed)"
              : stderr.trim() || err.message,
          ),
        );
      });
    });
  }
}
