import { existsSync, readFileSync } from "node:fs";
import { expect, test } from "vite-plus/test";
import { releaseNotes, splitNotes } from "../tools/release-notes.ts";

const pkg = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8")) as {
  version: string;
};

test("this version has its release notes, written before it is tagged", () => {
  const file = new URL(`../docs/releases/v${pkg.version}.md`, import.meta.url);
  expect(existsSync(file)).toBe(true);
  expect(splitNotes(readFileSync(file, "utf8")).title).toMatch(
    new RegExp(`^llamatop ${pkg.version.replaceAll(".", "\\.")}: `),
  );
});

test("release notes: the title apart, images linked where GitHub's release page can show them, then where to download", () => {
  const notes = releaseNotes("# llamatop 1.2.3: New\n\n## New\n\n![A screen](images/x.jpg)\n", "v1.2.3");
  expect(notes).not.toContain("# llamatop 1.2.3");
  expect(notes).toContain(
    "](https://raw.githubusercontent.com/sigmaSd/llamatop/v1.2.3/docs/releases/images/x.jpg)",
  );
  expect(notes).toContain("Download for your system");
  expect(() => splitNotes("## no title")).toThrow();
});
