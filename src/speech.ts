// Speech to text for the gateway's /v1/audio/transcriptions (src/gateway.ts): a speech model found on disk
// (transcribe.cpp's GGUF: Cohere Transcribe, Whisper, Parakeet…; src/models.ts kind "speech"), run by acp-chat's
// engine (speech(): transcribe.cpp in a process of its own, the model loaded on the first request and unloaded
// after 10 idle minutes; ffmpeg turns the recording into the 16 kHz samples the model reads). On the processor,
// not a graphics card: the cards are the runs'.
//
// A model that tells which language it hears (stt.capability.lang_detect) is asked without one when the request
// and Settings name none; one that can't is told Settings' language, else its first.

import { speech, type Speech } from "@sigmasd/acp-chat";
import type { ModelFile } from "./models.ts";

export class SpeechToText {
  #engine: Speech | null = null;
  #for = "";
  readonly #worker: string | undefined;
  readonly #log: ((line: string) => void) | undefined;

  /** `worker`: acp-chat's speech-worker.mjs where the package has it (the desktop app); else beside acp-chat. */
  constructor(options: { worker?: string; log?: (line: string) => void } = {}) {
    this.#worker = options.worker;
    this.#log = options.log;
  }

  /**
   * The words in `audio` (a recording ffmpeg can read: WAV, webm…), in `language` if given ("en", "ar"…); `ffmpeg`
   * is where it is (src/ffmpeg.ts).
   */
  transcribe(
    model: ModelFile,
    ffmpeg: string,
    fallback: string,
    audio: Uint8Array,
    type: string,
    language?: string,
  ) {
    const key = `${model.path}\n${fallback}\n${ffmpeg}`;
    if (key !== this.#for) this.close();
    this.#for = key;
    if (!this.#engine) {
      const languages = model.speech?.languages ?? [];
      // the fallback first: without a language and a model that can't tell, speech() takes the first
      const order = [...new Set([fallback, ...languages].filter(Boolean))];
      this.#engine = speech({
        languageModels: Object.fromEntries(order.map((l) => [l, model.path])),
        ...(model.speech?.detects || !order.length ? { model: model.path } : {}),
        ...(fallback ? { language: fallback } : {}),
        backend: "cpu",
        ffmpeg,
        ...(this.#worker ? { worker: this.#worker } : {}),
        ...(this.#log ? { log: this.#log } : {}),
      });
    }
    return this.#engine(audio, type, language ? { language } : {});
  }

  close() {
    this.#engine?.close();
    this.#engine = null;
    this.#for = "";
  }
}
