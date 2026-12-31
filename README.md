# llamatop

**Your GGUF models, run with llama.cpp, at one local address.** llamatop finds the models already on your disk,
starts each in a *run* of its own (the model, the llama.cpp build, its flags), and hands them to pi or opencode.

**[Download](https://sigmasd.github.io/llamatop/)** · Linux (AppImage, .deb, .rpm) · Windows and macOS builds
are made too, but **untested**: [tell us how they do](https://github.com/sigmaSd/llamatop/issues).

**[What runs well on your card?](https://sigmasd.github.io/llamatop-runs/)** · Search the runs people measured and
shared with llamatop.

![A running model in llamatop: its speed, and where llama.cpp would put it in the graphics card's memory](docs/screenshots/run-dark.png)

*A running model, its speed, and where llama.cpp would put it on the card (sample data).*

## What it does

- **Models are found, not managed**: the `.gguf` files in llama.cpp's and Hugging Face's download caches,
  `~/.lmstudio/models`, `~/models`, and any folder you add. Each file's header says what it is (model, vision
  projector, LoRA adapter), its context length, its quantization, and roughly how much memory a run of it needs.
- **Runs** are what you start: a model plus everything that changes how it behaves: the llama.cpp build, its
  flags (a form for the common ones, a field for the rest), its environment. The same model can be in many runs:
  duplicate one, change the context size or the build, and keep both.
- **Guesses ahead (MTP)**: a model with the layer for it (Qwen 3.5, 3.8) guesses a few words ahead and checks
  them at once, about twice the writing speed, turned on by itself when your llama.cpp build can (or on/off per
  run).
- **Will it fit?** Before you start a run, llama.cpp itself (`llama-fit-params`, beside `llama-server` in its
  builds) says what each graphics card would hold, what stays in the computer's memory, and what `--fit` would
  change to make it fit.
- **Measure it, share it**: the same speed test for every run (reading, writing, rewriting a file), to compare your
  settings. Share a result and it's on [llamatop runs](https://sigmasd.github.io/llamatop-runs/), a site to search
  what runs well on which card; paste a run's link into New run to use its settings yourself.
- **Let an agent find the best settings**: turn on the llamatop skill (Settings) and ask Claude Code, Codex, pi or
  opencode for the fastest settings for a model. It measures them on your computer and saves the best as a new run.
- **One address for every run**: a gateway on `127.0.0.1:9931/v1` (OpenAI-compatible) hands each request to the
  run named in its `model`, starting it first if it's set to start on request, and `POST /models/unload {"model": …}` stops one.
  One run at a time (the default): starting one stops the others, so two models never fight over the card. Turn on **Reachable from your
  tailnet** (Settings → Gateway) and your other devices on [Tailscale](https://tailscale.com), a phone or a
  laptop, can use it too, at this computer's tailnet name and with the gateway's key (Settings shows both as QR
  codes to scan). With **Your own devices don't need the key**, your own devices need only the address.
- **Speech to text**: with a [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) model in a
  model folder (Cohere Transcribe, Whisper, Parakeet…), the gateway also writes down recordings:
  `POST /v1/audio/transcriptions` as OpenAI's (multipart, `file` and `language` if known), answered
  `{"text": …}`. It runs on the processor, leaving the graphics cards to the runs, and needs ffmpeg.
- **Reading aloud**: with a voice llama.cpp can run (Kokoro…) in a model folder, the gateway speaks too:
  `POST /v1/audio/speech` as OpenAI's, answered with a WAV. Also on the processor, beside the runs.
- **pi and opencode**: turn a run on for either and it's in its config at once, kept up to date as you change
  the run. llamatop writes only its own `llamatop` provider into `~/.pi/agent/models.json` or
  `~/.config/opencode/opencode.json`; the rest of the file stays as it was, and the file from before llamatop
  first changed it is kept as `<file>.llamatop-backup`.
- **Long conversations without the wait**: turn on **Keep conversations on disk** (Settings) and a run started again
  goes on where it was instead of reading everything again.
- **Graphics cards kept awake while a model runs** (Linux): a card that powers down when idle first copies the
  model it holds into the computer's memory, and back on the next request: a slow answer, and when memory is
  short, programs killed to make room. Allowing it once adds a udev rule; llamatop shows the script before it
  asks for your password.

Closing llamatop stops every model it started. **No llama.cpp yet?** On first start llamatop downloads llama.cpp's
newest build for your system (Vulkan on Linux and Windows, Metal on macOS) from its GitHub releases, checks it
against the published SHA-256, and offers updates in Settings. A build of your own (on your `PATH`, any
`llama-server`, or a llama.cpp checkout, for CUDA or ROCm) comes first. It downloads nothing else: bring your
own models.

![A model too big for the card: what --fit would change to make it fit](docs/screenshots/fit-dark.png)

*A model too big for the card as asked: llama.cpp's `--fit` would keep 15 layers' experts in the computer's
memory (sample data).*

## Install

From the [website](https://sigmasd.github.io/llamatop/) or the
[latest release](https://github.com/sigmaSd/llamatop/releases/latest):

- **Linux**: the AppImage (make it executable and run it), or the .deb / .rpm.
- **Windows**: the setup .exe. Not signed: Windows asks before running it. *Untested.*
- **macOS**: the .dmg (Apple chips or Intel). Not signed: open it once with right-click → Open. *Untested.*

llamatop doesn't update itself yet: a new version is on the releases page.

## Running it from this checkout

```sh
vp install
vp run dev          # build and start the app from this checkout
vp run install-app  # build the AppImage and install it for this user (Linux)
```

`node tools/dev.ts --state=<folder>` runs it without Electron and prints a link for a browser.

## Developing

`vp lint`, `vp test`. The tests start a stand-in llama-server (`tests/fake-llama-server.mjs`), never a real
model. Screenshots: `TMPDIR=~/dev/tmp npx electron tools/screenshots.ts` (sample data from `tools/sample.ts`).
Releases: `docs/releases/v<version>.md` (hand-written notes), then a `v<version>` tag. See AGENTS.md.

## License

[GPL-3.0-or-later](LICENSE).
