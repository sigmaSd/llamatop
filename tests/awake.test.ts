import { scratch } from "./_env.ts";
import { chmodSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "vite-plus/test";

// a fake /sys has folders named like 0000:03:00.0, which Windows refuses (":"); the cards are Linux's anyway
const linux = test.skipIf(process.platform === "win32");
import { Awake, findCards, udevRule } from "../src/awake.ts";

/** A /sys/bus/pci/devices of a test's own: a sleeping card, a screen's card, a network card, a card without power management. */
function sys(name: string) {
  const root = scratch(name);
  const device = (address: string, files: Record<string, string>) => {
    mkdirSync(join(root, address, "power"), { recursive: true });
    for (const [f, v] of Object.entries(files)) writeFileSync(join(root, address, f), `${v}\n`);
  };
  device("0000:03:00.0", {
    class: "0x030000",
    vendor: "0x1002",
    "power/control": "auto",
    "power/runtime_status": "suspended",
  });
  device("0000:08:00.0", {
    class: "0x030000",
    vendor: "0x1002",
    boot_vga: "1",
    "power/control": "auto",
    "power/runtime_status": "active",
  });
  device("0000:05:00.0", {
    class: "0x020000",
    vendor: "0x10ec",
    "power/control": "auto",
    "power/runtime_status": "active",
  });
  device("0000:09:00.0", {
    class: "0x038000",
    vendor: "0x10de",
    "power/control": "on",
    "power/runtime_status": "unsupported",
  });
  const control = (address: string) => readFileSync(join(root, address, "power/control"), "utf8").trim();
  return { root, control, file: join(root, "awake.json") };
}

linux("finds the graphics cards that power down when idle", () => {
  const { root } = sys("awake-find");
  const cards = findCards(root);
  expect(cards.map((c) => c.address)).toEqual(["0000:03:00.0", "0000:08:00.0"]);
  expect(cards[0]).toMatchObject({
    vendor: "AMD",
    control: "auto",
    status: "suspended",
    screen: false,
    writable: true,
  });
  expect(cards[1].screen).toBe(true);
  expect(findCards(join(root, "nothing-here"))).toEqual([]);
});

linux("holds the cards awake, and puts back what they were", () => {
  const { root, control, file } = sys("awake-hold");
  writeFileSync(join(root, "0000:08:00.0/power/control"), "on\n"); // the user's own: not llamatop's to undo
  const awake = new Awake(file, root);
  awake.hold(true);
  expect(control("0000:03:00.0")).toBe("on");
  expect(awake.holding).toBe(true);
  expect(JSON.parse(readFileSync(file, "utf8"))).toEqual({ "0000:03:00.0": "auto" });
  awake.hold(false);
  expect(control("0000:03:00.0")).toBe("auto");
  expect(control("0000:08:00.0")).toBe("on");
  expect(awake.holding).toBe(false);
  expect(existsSync(file)).toBe(false);
});

linux("after a crash, the next start puts the cards back", () => {
  const { root, control, file } = sys("awake-recover");
  new Awake(file, root).hold(true); // and never let go
  expect(control("0000:03:00.0")).toBe("on");
  new Awake(file, root).recover();
  expect(control("0000:03:00.0")).toBe("auto");
  expect(existsSync(file)).toBe(false);
});

linux("a card llamatop may not change is said, not thrown", () => {
  const { root, control, file } = sys("awake-denied");
  chmodSync(join(root, "0000:03:00.0/power/control"), 0o444);
  const awake = new Awake(file, root);
  expect(findCards(root)[0].writable).toBe(false);
  awake.hold(true);
  expect(awake.error).toMatch(/may not change/);
  expect(control("0000:03:00.0")).toBe("auto");
  expect(control("0000:08:00.0")).toBe("on"); // the other one, it may
});

test("what Allow runs as root: the rule, and chown of the cards found, nothing else", () => {
  const awake = new Awake("/nowhere/awake.json", "/sys/bus/pci/devices");
  // the real /sys: its cards, if any (none in CI), are the only files handed over
  const script = awake.allowScript(1000);
  expect(script).toContain(
    `cat > /etc/udev/rules.d/70-llamatop-gpu-power.rules <<'EOF'\n${udevRule(1000).trimEnd()}\nEOF\n`,
  );
  const chowns = script.split("\n").filter((l) => l.startsWith("chown"));
  expect(chowns).toEqual(
    awake.cards().map((c) => `chown 1000 /sys/bus/pci/devices/${c.address}/power/control`),
  );
  expect(script.split("\n").filter((l) => l && !l.startsWith("chown"))).toHaveLength(5); // set -e, cat, 2 rule lines, EOF
});

test("the udev rule hands power/control of display-class devices to the user", () => {
  const rule = udevRule(1000);
  expect(rule).toContain('ATTR{class}=="0x03*"');
  expect(rule).toContain('RUN+="/bin/chown 1000 /sys%p/power/control"');
});
