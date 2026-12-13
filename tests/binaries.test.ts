import { expect, test } from "vite-plus/test";
import { Binaries, parseDevices } from "../src/binaries.ts";
import { FAKE_SERVER } from "./_env.ts";

test("builds: the cards --list-devices names, Vulkan's and ROCm's", () => {
  const vulkan = `ggml_vulkan: Found 2 Vulkan devices:
Available devices:
  Vulkan0: AMD Radeon 760M Graphics (RADV PHOENIX) (15810 MiB, 13202 MiB free)
  Vulkan1: AMD Radeon RX 7600 XT (RADV NAVI33) (16368 MiB, 325 MiB free)
`;
  expect(parseDevices(vulkan)).toEqual([
    { name: "Vulkan0", label: "AMD Radeon 760M Graphics (RADV PHOENIX)", mib: 15810 },
    { name: "Vulkan1", label: "AMD Radeon RX 7600 XT (RADV NAVI33)", mib: 16368 },
  ]);
  expect(
    parseDevices("Available devices:\n  ROCm0: AMD Radeon RX 7600 XT (16368 MiB, 16332 MiB free)\n"),
  ).toEqual([{ name: "ROCm0", label: "AMD Radeon RX 7600 XT", mib: 16368 }]);
  expect(parseDevices("error: unknown argument: --list-devices")).toEqual([]);
});

// runs the stand-in .mjs as a program: not on Windows (as tests/gateway.test.ts)
test.skipIf(process.platform === "win32")(
  "builds: one a run names but Settings doesn't is asked too, and its cards",
  async () => {
    const builds = new Binaries();
    let asked = 0;
    const done = () => new Promise<void>((r) => setTimeout(r, 1500));
    expect(builds.about(FAKE_SERVER, () => asked++)).toBeUndefined(); // being asked
    expect(builds.cards(FAKE_SERVER, () => asked++)).toBeUndefined();
    await done();
    expect(asked).toBe(2);
    expect(builds.about(FAKE_SERVER, () => asked++)).toEqual(
      expect.objectContaining({ ok: true, version: "build 4242 (abcdef1)", mtp: false }),
    );
    expect(builds.cards(FAKE_SERVER, () => asked++)).toEqual([
      { name: "Vulkan0", label: "Fake GPU", mib: 16384 },
    ]);
    expect(builds.about("/nowhere/llama-server", () => asked++)).toBeNull();
    expect(asked).toBe(2); // remembered, not asked again
  },
);
