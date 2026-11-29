- Don't format code (no `vp check --fix`, no `vp fmt`): the pre-commit hook does it. Check with `vp lint` and `vp test`.
- Heavy commands run capped, or the machine runs out of memory and everything is killed:
  `systemd-run --user --scope --quiet -p MemoryMax=3G -p MemorySwapMax=0 vp lint`.
- Test the app with its own files moved aside, never on the real ones:
  `node tools/dev.ts --state=<dir>` starts llamatop without Electron and prints a link that opens the window's
  page in a browser; `LLAMATOP_USERDATA=<dir> electron . --dev --no-window` does the same inside Electron.
  Both write pi's and opencode's configs as runs change (Settings → their configs): point those elsewhere in
  the state's settings.json first ("configPaths"). Tests use a home folder of their own (tests/_env.ts).
- Temporary files go in ~/dev/tmp, never /tmp.
- `src/` has no Electron in it (node:* and web standards only): everything Electron is in `shell/electron/`.
- The words a run is made of: a **model** is a .gguf found on disk (never edited); a **run** is a model plus a
  llama.cpp binary, its flags and environment — anything that changes how it behaves. Runs are what the user
  starts, stops, and hands to pi or opencode (by the run's name, the model id those tools see).
