# llamatop

A desktop app for running GGUF models with llama.cpp.

- **Models** are found, not managed: the `.gguf` files in llama.cpp's and Hugging Face's download caches,
  `~/.lmstudio/models`, `~/models`, and any folder you add. Each file's header says what it is (model, mmproj,
  LoRA adapter), its context length, its quantization, and roughly how much memory a run of it needs.
- **Runs** are what you start: a model plus everything that changes how it behaves — the llama.cpp build,
  its flags (a form for the common ones, a field for the rest), its environment. The same model can be in
  many runs: duplicate one, change the context size or the build, and keep both.
- **One address for every run**: a gateway on `127.0.0.1:9931/v1` (OpenAI-compatible) hands each request to
  the run named in its `model`, starting it first if it's set to start on request. An *exclusive* run stops
  the others, for models that don't fit together.
- **pi and opencode**: turn a run on for either and it's in its config at once, kept up to date as you
  change the run: llamatop writes a `llamatop` provider into `~/.pi/agent/models.json` or
  `~/.config/opencode/opencode.json` — only that provider; the rest of the file stays as it was, and the file
  from before llamatop first changed it is kept as `<file>.llamatop-backup`.

Closing llamatop stops every model it started.

## Running it

```sh
vp install
vp run dev          # build and start the app from this checkout
vp run install-app  # build the AppImage and install it for this user (Linux)
```

`node tools/dev.ts --state=<folder>` runs it without Electron and prints a link for a browser.

## Developing

`vp lint`, `vp test`. The tests start a stand-in llama-server (`tests/fake-llama-server.mjs`), never a real
model. See AGENTS.md.
