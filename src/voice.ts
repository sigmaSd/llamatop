// Reading aloud for the gateway's /v1/audio/speech (src/gateway.ts): a voice model found on disk (a GGUF with an mmproj
// that makes sound, such as Kokoro; src/models.ts `voice`), run by a llama-server of its own, beside the runs': it isn't
// one, so it takes no part in "one run at a time" and never stops a model that's answering. On the processor, not a
// graphics card: the cards are the runs'. Started by the first request, stopped after 10 idle minutes.

import type { ModelFile } from "./models.ts";
import { Processes, type Running, launchKey } from "./processes.ts";
import { type Run, runArgs } from "./runs.ts";

/** Minutes it may sit unused (as the speech to text's model, src/speech.ts). */
const IDLE = 10;
const ID = "voice";

/** The voice as a run: what its llama-server is started with. */
export function voiceRun(model: ModelFile, name: string): Run {
  return {
    id: ID,
    name,
    model: model.path,
    mmproj: model.voice?.mmproj ?? "",
    draft: "",
    loras: [],
    binary: "",
    options: {},
    // no card for either part; one text at a time, each its own: nothing to keep between them
    extraArgs: "-dev none -mmdev none -np 1 --cache-ram 0",
    env: {},
    onDemand: true,
    exclusive: false,
    clients: { pi: false, opencode: false },
    caps: { tools: false, reasoning: false },
  };
}

export class Voice {
  readonly #processes: Processes;
  #busy = 0;
  #lastUsed = 0;
  #starting: Promise<unknown> = Promise.resolve();

  /** `pidFile`: where its process is written down, for the launch after a crash. */
  constructor(pidFile: string, changed: () => void) {
    this.#processes = new Processes(pidFile, changed);
  }

  reap() {
    return this.#processes.reap();
  }

  /** "loading", "ready"…, or null when it isn't up. */
  phase() {
    return this.#processes.live()[0]?.phase ?? null;
  }

  /** The voice's server, started if need be; another model's or build's is stopped first. Throws when it can't start. */
  async up(model: ModelFile, name: string, binary: string): Promise<Running> {
    const run = voiceRun(model, name);
    const wanted = launchKey(binary, runArgs(run), run.env);
    // one after the other: two requests at once must not each start a server, or stop the other's
    const turn = this.#starting.then(async () => {
      const now = this.#processes.live()[0];
      if (now && now.launched !== wanted) await this.#processes.stop(ID);
      return this.#processes.start(run, binary, { timeoutMs: 2 * 60_000 });
    });
    this.#starting = turn.catch(() => {});
    return turn;
  }

  /** A request begins, and ends. */
  used() {
    this.#busy++;
    this.#lastUsed = Date.now();
  }
  done() {
    this.#busy--;
    this.#lastUsed = Date.now();
  }

  /** Stops it when it has been unused for a while. */
  async unloadIdle(now = Date.now()) {
    const p = this.#processes.live()[0];
    if (p?.phase !== "ready" || this.#busy) return;
    if (now - Math.max(p.readyAt, this.#lastUsed) >= IDLE * 60_000) await this.stop();
  }

  async stop() {
    await this.#processes.stop(ID);
  }

  /** Stopped for good, with llamatop. */
  close() {
    return this.#processes.stopAll();
  }
}
