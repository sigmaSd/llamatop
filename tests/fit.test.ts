import { expect, test } from "vite-plus/test";
import { knownArgs, parseFit, parseHelp } from "../src/fit.ts";

// llama-fit-params -lv 4 (build 12823), Qwen3.5-4B Q4_K_M at 262144 tokens on a 16 GB RX 7600 XT: it fits
const FITS = `0.00.690.669 I common_params_fit_impl: getting device memory data for initial parameters:
0.00.955.830 I common_memory_breakdown_print: | memory breakdown [MiB]                 | total    free     self   model   context   compute    unaccounted |
0.00.955.833 I common_memory_breakdown_print: |   - Vulkan1 (RX 7600 XT (RADV NAVI33)) | 16368 = 16343 + (11606 =  2603 +    8242 +     761) +      -11581 |
0.00.955.833 I common_memory_breakdown_print: |   - Host                               |                    773 =   497 +       0 +     276                |
0.00.988.417 I common_params_fit_impl: projected to use 11606 MiB of device memory vs. 16343 MiB of free device memory
0.00.988.421 I common_params_fit_impl: will leave 4736 >= 1024 MiB of free device memory, no changes needed
0.00.988.422 I common_fit_params: successfully fit params to free device memory`;

// Inkling 2 Mini UD-Q4_K_XL, too big for the card: its first table, then the layout --fit chose (from Inktyset)
const MOVED = `0.00.387.443 I common_memory_breakdown_print: | memory breakdown [MiB]                 | total    free     self   model   context   compute    unaccounted |
0.00.387.445 I common_memory_breakdown_print: |   - Vulkan1 (RX 7600 XT (RADV NAVI33)) | 16368 = 16343 + (18427 = 16332 +     627 +    1467) +      -18402 |
0.00.387.446 I common_memory_breakdown_print: |   - Host                               |                   469 =   469 +       0 +      49                |
0.00.417.535 I common_params_fit_impl: cannot meet free memory target of 1024 MiB, need to reduce device memory by 3108 MiB
0.04.019.827 I common_memory_breakdown_print: | memory breakdown [MiB]                 | total    free     self   model   context   compute    unaccounted |
0.04.019.830 I common_memory_breakdown_print: |   - Vulkan1 (RX 7600 XT (RADV NAVI33)) | 16368 = 16343 + (14985 = 12889 +     627 +    1467) +      -14960 |
0.04.019.830 I common_memory_breakdown_print: |   - Host                               |                   3961 =  3911 +       0 +      49                |
0.04.054.739 I common_params_fit_impl:   - Vulkan1 (AMD Radeon RX 7600 XT (RADV NAVI33)): 49 layers (29 overflowing),  14985 MiB used,   1357 MiB free
0.04.054.744 I common_fit_params: successfully fit params to free device memory`;

test("fit: a model that fits as asked, part by part", () => {
  const fit = parseFit(FITS, "-c 262144 -ngl -1\n");
  expect(fit.devices).toEqual([
    {
      name: "Vulkan1 (RX 7600 XT (RADV NAVI33))",
      total: 16368,
      free: 16343,
      model: 2603,
      context: 8242,
      compute: 761,
    },
  ]);
  expect(fit.host).toEqual({ model: 497, context: 0, compute: 276 });
  expect(fit.layers).toBeNull();
  expect(fit.changed).toBe(false);
  expect(fit.fitted).toBe("-c 262144 -ngl -1");
});

test("fit: a model --fit had to move, the layout it chose (the last table)", () => {
  const fit = parseFit(MOVED, '-c 12288 -ngl 49 -ot "blk\\.20\\.ffn_down.*=CPU"');
  expect(fit.devices[0]).toMatchObject({ model: 12889, context: 627, compute: 1467 });
  expect(fit.host).toEqual({ model: 3911, context: 0, compute: 49 });
  expect(fit.layers).toEqual({ total: 49, partial: 29 });
  expect(fit.changed).toBe(true);
  expect(fit.fittedWords).toBe(
    "12,288 tokens of context, 49 layers on the card, part of layer 20's in the computer's memory",
  );
  expect(
    parseFit("0.1 W common_fit_params: failed to fit params to free device memory, abort", "").problem,
  ).toBe("common_fit_params: failed to fit params to free device memory, abort");
});

test("fit: the layers on the card are its table's, not -ngl's (which counts Qwen4's MTP layer too)", () => {
  // Qwen4 35B-A3B on a 16 GB card, MTP not loaded: llama-fit-params's last table says 41 layers, it prints -ngl 42
  const log = `0.02.772.774 I common_memory_breakdown_print: | memory breakdown [MiB]                 | total    free     self   model   context   compute    unaccounted |
0.02.772.775 I common_memory_breakdown_print: |   - ROCm0 (AMD Radeon RX 7600 XT)      | 16368 = 16185 + (15038 = 13617 +     863 +     516) +      -14855 |
0.02.772.776 I common_memory_breakdown_print: |   - Host                               |                 16340 = 16312 +       0 +      28                |
0.02.772.777 I common_params_fit_impl:   - ROCm0 (AMD Radeon RX 7600 XT): 41 layers (13 overflowing),  15038 MiB used,   1147 MiB free`;
  const fit = parseFit(log, '-c 32768 -ngl 42 -ot "blk\\.28\\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU"');
  expect(fit.layers).toEqual({ total: 41, partial: 13 });
  expect(fit.fittedWords).toBe(
    "32,768 tokens of context, 41 layers on the card, the experts of layer 28 in the computer's memory",
  );
});

test("fit: --fit's options in words, an -ot pattern per layer as layer ranges", async () => {
  const { fittedInWords } = await import("../src/fit.ts");
  const ot = (n: number) => `blk\\.${n}\\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU`;
  // Inkling 2 Mini on a 16 GB card, as llama-fit-params printed it
  const inkling = `-c 32768 -ngl 49 -ot "blk\\.22\\.ffn_down.*=CPU,${Array.from({ length: 26 }, (_, i) => ot(23 + i)).join(",")}"`;
  expect(fittedInWords(inkling)).toBe(
    "32,768 tokens of context, 49 layers on the card, the experts of layers 23–48 and part of layer 22's in the computer's memory",
  );
  expect(fittedInWords("-c 262144 -ngl -1")).toBe("262,144 tokens of context, every layer on the card");
  expect(fittedInWords(`-ngl 40 -ot "${ot(3)},${ot(5)},${ot(6)},blk\\.9\\.ffn_down.*=Vulkan1" -ts 1,1`)).toBe(
    "40 layers on the card, the experts of layers 3 and 5–6 in the computer's memory, part of layer 9's on Vulkan1, -ts 1,1",
  );
});

test("fit: a looped model's passes past its file's layers are neither said nor counted", async () => {
  const { fittedInWords, withBlocks } = await import("../src/fit.ts");
  const ot = (n: number) => `blk\\.${n}\\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU`;
  // Inkling 2 Mini (24 layers, 49 with its loop's passes) with a q8_0 cache: only layer 23's down experts move
  const fitted = `-c 32768 -ngl 49 -ot "blk\\.23\\.ffn_down.*=CPU,${Array.from({ length: 25 }, (_, i) => ot(24 + i)).join(",")}"`;
  expect(fittedInWords(fitted, 24)).toBe(
    "32,768 tokens of context, every layer on the card, part of layer 23's in the computer's memory",
  );
  const fit = { ...parseFit(MOVED, fitted), layers: { total: 49, partial: 26 } };
  expect(withBlocks(fit, 24).layers).toEqual({ total: 24, partial: 1, passes: 49 });
  // a model that isn't looped: llama.cpp's own counts (its layers and the output one)
  expect(withBlocks({ ...fit, layers: { total: 49, partial: 29 } }, 48).layers).toEqual({
    total: 49,
    partial: 29,
  });
  expect(withBlocks(fit, 0)).toBe(fit);
});

test("fit: only the options llama-fit-params knows are passed, negative values kept", () => {
  const flags = parseHelp(`-m,    --model FNAME                    model path to load
-c,    --ctx-size N                     size of the prompt context
-ngl,  --gpu-layers, --n-gpu-layers N   max. number of layers to store in VRAM
-fa,   --flash-attn [on|off|auto]       set Flash Attention use
--mlock                                 force system to keep model in RAM
-ctk,  --cache-type-k TYPE              KV cache data type for K`);
  expect(flags.get("--n-gpu-layers")).toBe("value");
  expect(flags.get("-fa")).toBe("optional");
  expect(flags.get("--mlock")).toBe("none");
  const args = [
    "-m",
    "/m/x.gguf",
    "--mmproj",
    "/m/p.gguf",
    "-a",
    "x",
    "-c",
    "8192",
    "-ngl",
    "-1",
    "-fa",
    "on",
    "--jinja",
    "--mlock",
    "--temp",
    "0.7",
    "-ctk",
    "q8_0",
  ];
  expect(knownArgs(args, flags)).toEqual([
    "-m",
    "/m/x.gguf",
    "-c",
    "8192",
    "-ngl",
    "-1",
    "-fa",
    "on",
    "--mlock",
    "-ctk",
    "q8_0",
  ]);
});

test("fit: the margin --fit keeps, what it moved, and the run as asked (the first table)", () => {
  const fits = parseFit(FITS, "-c 262144 -ngl -1\n");
  expect(fits).toMatchObject({ margin: 1024, reduced: 0, asked: [{ self: 2603 + 8242 + 761, free: 16343 }] });
  const moved = parseFit(MOVED, "-c 12288 -ngl 49");
  expect(moved).toMatchObject({
    margin: 1024,
    reduced: 3108,
    asked: [{ self: 16332 + 627 + 1467, free: 16343 }],
  });
});

test("fit: weights re-laid out for the processor (a CPU_REPACK row) count in the computer's memory", () => {
  // Gemma 4 26B-A4B Q4_0 on the RX 7600 XT, build 12849: 4 GB of it on the CPU although no layer had to move
  const fit = parseFit(
    `0.01.034.612 I common_memory_breakdown_print: | memory breakdown [MiB]                 | total    free     self   model   context   compute    unaccounted |
0.01.034.615 I common_memory_breakdown_print: |   - Vulkan1 (RX 7600 XT (RADV NAVI33)) | 16368 = 16343 + (10659 =  9671 +     851 +     137) +      -10634 |
0.01.034.616 I common_memory_breakdown_print: |   - Host                               |                    709 =   577 +       0 +     131                |
0.01.034.616 I common_memory_breakdown_print: |   - CPU_REPACK                         |                   4083 =  4083 +       0 +       0                |
0.01.110.155 I common_params_fit_impl: will leave 5683 >= 1024 MiB of free device memory, no changes needed`,
    "-c 65536 -ngl -1",
  );
  expect(fit.host).toEqual({ model: 577 + 4083, context: 0, compute: 131 });
  expect(fit.changed).toBe(false);
});
