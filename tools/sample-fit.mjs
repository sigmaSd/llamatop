#!/usr/bin/env node
// A stand-in llama-fit-params for screenshots (tools/sample.ts): answers --help with the options it takes, and
// prints the memory tables the real one does (-lv 4, src/fit.ts reads them) for a 16 GB card, from the model
// file's size and the context asked for. When the run doesn't fit, it moves layers' experts to the computer's
// memory, as --fit does.

import { statSync } from "node:fs";

const args = process.argv.slice(2);
if (args.includes("--help")) {
  console.log(`-m,    --model FNAME                    model path to load
-c,    --ctx-size N                     size of the prompt context
-ngl,  --gpu-layers, --n-gpu-layers N   max. number of layers to store in VRAM
-ctk,  --cache-type-k TYPE              KV cache data type for K
-ctv,  --cache-type-v TYPE              KV cache data type for V
-fa,   --flash-attn [on|off|auto]       set Flash Attention use
-fitt, --fit-target MiB0,MiB1          target margin per device for --fit
-lv,   --verbosity N                    log verbosity`);
  process.exit(0);
}
const arg = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : undefined;
};
const ctx = Number(arg("-c") ?? 4096);
const q8 = arg("-ctk") === "q8_0";
const model = Math.round(statSync(String(arg("-m"))).size / 2 ** 20);
const context = Math.round((ctx / 1024) * (model > 10000 ? 64 : 32) * (q8 ? 0.53 : 1));
const compute = model > 10000 ? 1100 : 640;
const TOTAL = 16368,
  FREE = 16343,
  MARGIN = Number(arg("-fitt") ?? 1024),
  TARGET = FREE - MARGIN;
const CARD = "Vulkan0 (RX 7600 XT (RADV NAVI33))";
const pad = (n, w) => String(n).padStart(w);
const table = (onCard, onHost) => [
  "0.00.955.830 I common_memory_breakdown_print: | memory breakdown [MiB]                 | total    free     self   model   context   compute    unaccounted |",
  `0.00.955.833 I common_memory_breakdown_print: |   - ${CARD} | ${TOTAL} = ${FREE} + (${pad(onCard + context + compute, 5)} = ${pad(onCard, 5)} + ${pad(context, 7)} + ${pad(compute, 7)}) +      0 |`,
  `0.00.955.833 I common_memory_breakdown_print: |   - Host                               |                   ${pad(onHost + 250, 5)} = ${pad(onHost, 5)} +       0 +     250                |`,
];
const log = [...table(model, 0)];
const need = model + context + compute;
if (need <= TARGET) {
  log.push(
    `0.00.988.417 I common_params_fit_impl: projected to use ${need} MiB of device memory vs. ${FREE} MiB of free device memory`,
  );
  log.push(
    `0.00.988.421 I common_params_fit_impl: will leave ${FREE - need} >= ${MARGIN} MiB of free device memory, no changes needed`,
  );
  log.push("0.00.988.422 I common_fit_params: successfully fit params to free device memory");
  console.error(log.join("\n"));
  console.log(`-c ${ctx} -ngl -1`);
} else {
  const moved = need - TARGET + 200;
  const layers = 64,
    overflowing = Math.min(layers, Math.ceil((moved / model) * layers * 1.6));
  log.push(
    `0.00.417.535 I common_params_fit_impl: cannot meet free memory target of ${MARGIN} MiB, need to reduce device memory by ${need - TARGET} MiB`,
  );
  log.push(...table(model - moved, moved));
  log.push(
    `0.04.054.739 I common_params_fit_impl:   - Vulkan0 (AMD Radeon RX 7600 XT (RADV NAVI33)): ${layers} layers (${overflowing} overflowing),  ${need - moved} MiB used,   ${FREE - need + moved} MiB free`,
  );
  log.push("0.04.054.744 I common_fit_params: successfully fit params to free device memory");
  console.error(log.join("\n"));
  // as the real one prints it: the last layers' experts in RAM, one -ot pattern each, part of the one before
  const first = layers - overflowing;
  const ot = [`blk\\.${first - 1}\\.ffn_down.*=CPU`];
  for (let i = first; i < layers; i++) ot.push(`blk\\.${i}\\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU`);
  console.log(`-c ${ctx} -ngl ${layers + 1} -ot "${ot.join(",")}"`);
}
