// A release's notes, as GitHub shows them: docs/releases/<tag>.md, written by hand for the people who use the
// app, with its images (docs/releases/images/, linked relatively so they show in the repository too) linked at
// `ref` so they show on the release page, then where to download. The file's first line, "# <title>", is the
// release's title ("llamatop 0.1.0: …"), not part of its body.
//   node tools/release-notes.ts <tag> [ref]      the body; ref: where the images are (default: the tag itself)
//   node tools/release-notes.ts --title <tag>    the title
// Fails when the notes are missing: a release is not made without them (.github/workflows/release.yml).

import { readFileSync } from "node:fs";

const REPO = "sigmaSd/llamatop";
const DOWNLOAD = "https://sigmasd.github.io/llamatop/";

/** The title (the first line, "# …") and the rest. */
export function splitNotes(markdown: string): { title: string; body: string } {
  const m = markdown.trimStart().match(/^# (.+?)\r?\n/); // \r\n: checked out on Windows
  if (!m) throw new Error('release notes start with "# <title>"');
  return { title: m[1].trim(), body: markdown.trimStart().slice(m[0].length).trim() };
}

export function releaseNotes(markdown: string, ref: string): string {
  const raw = `https://raw.githubusercontent.com/${REPO}/${ref}/docs/releases/images/`;
  return `${splitNotes(markdown).body.replace(/\]\(images\//g, `](${raw}`)}

---

**Download for your system:** ${DOWNLOAD} (or pick a file below).
`;
}

if (import.meta.main) {
  const args = process.argv.slice(2);
  const titleOnly = args[0] === "--title";
  const [tag, ref = tag] = titleOnly ? args.slice(1) : args;
  if (!tag) {
    console.error("usage: node tools/release-notes.ts [--title] <tag> [ref]");
    process.exit(1);
  }
  let markdown: string;
  try {
    markdown = readFileSync(new URL(`../docs/releases/${tag}.md`, import.meta.url), "utf8");
  } catch {
    console.error(`no release notes for ${tag}: write docs/releases/${tag}.md first`);
    process.exit(1);
  }
  process.stdout.write(titleOnly ? `${splitNotes(markdown).title}\n` : releaseNotes(markdown, ref));
}
