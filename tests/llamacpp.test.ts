import { expect, test } from "vite-plus/test";
import { pickBuild, supported } from "../src/llamacpp.ts";

const asset = (name: string, digest: string | null = `sha256:${"a".repeat(64)}`) => ({
  name,
  size: 100,
  browser_download_url: `https://github.com/ggml-org/llama.cpp/releases/download/x/${name}`,
  digest,
});

// as GitHub lists them (newest first): "v1.1.0" holds only a pointer file, builds are "bNNNNN"
const RELEASES = [
  { tag_name: "v1.1.0", assets: [asset("nightly-tag.txt")] },
  { tag_name: "b12848", draft: true, assets: [asset("llama-b12848-bin-ubuntu-vulkan-x64.tar.gz")] },
  {
    tag_name: "b12847",
    assets: [
      asset("llama-b12847-bin-ubuntu-x64.tar.gz"),
      asset("llama-b12847-bin-ubuntu-vulkan-x64.tar.gz"),
      asset("llama-b12847-bin-win-vulkan-x64.zip", null), // no checksum: not taken
      asset("llama-b12847-bin-macos-arm64.tar.gz"),
    ],
  },
  { tag_name: "b12846", assets: [asset("llama-b12846-bin-win-vulkan-x64.zip")] },
];

test("llama.cpp: the newest build release with this system's file and its checksum", () => {
  expect(pickBuild(RELEASES, "linux-x64")).toEqual({
    tag: "b12847",
    file: "llama-b12847-bin-ubuntu-vulkan-x64.tar.gz",
    url: "https://github.com/ggml-org/llama.cpp/releases/download/x/llama-b12847-bin-ubuntu-vulkan-x64.tar.gz",
    size: 100,
    sha256: "a".repeat(64),
  });
  expect(pickBuild(RELEASES, "darwin-arm64")?.file).toBe("llama-b12847-bin-macos-arm64.tar.gz");
  // b12847's Windows file has no checksum: the next build that has one
  expect(pickBuild(RELEASES, "win32-x64")?.tag).toBe("b12846");
  expect(pickBuild(RELEASES, "freebsd-x64")).toBeNull();
  expect(supported("freebsd-x64")).toBe(false);
});
