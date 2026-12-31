// The versions of the speed test (src/bench.ts), and what each one measures. llamatop measures with the last one and
// shares only its figures; two versions' figures don't compare.
//
// This file is the same in both repositories (a test there compares them, side by side in one folder): llamatop-runs
// shows it as its explanation of each bench. A change to the test starts here, with a new entry.

export interface BenchVersion {
  version: number;
  /** The llamatop that first had it: its src/bench.ts, at that tag, is the bench. */
  since: string;
  date: string;
  /** The three speeds it gives, and what each one is of. */
  read: string;
  write: string;
  edit: string;
  /** Why it isn't the one before. */
  why: string;
}

export const BENCHES: BenchVersion[] = [
  {
    version: 1,
    since: "0.1.21",
    date: "2026-12-21",
    read: "A prompt of about 5,000 tokens of code",
    write: "An answer about that code, up to 512 tokens. The same question is asked twice",
    edit: "A file of 77 lines written back with a small change. The same file is asked for twice",
    why: "The first one. Its rewriting speed is too high for setups that guess from repeats: the second time, they copy their own first answer.",
  },
  {
    version: 2,
    since: "0.1.31",
    date: "2026-12-25",
    read: "A prompt of about 5,000 tokens of code, as in V1",
    write: "Answers about that code, up to 512 tokens each. A different question each time",
    edit: "Two different files, each written back with a small change",
    why: "Nothing is asked twice, so nothing can be copied from an earlier answer.",
  },
  {
    version: 3,
    since: "0.1.32",
    date: "2026-12-25",
    read: "A prompt of about 10,000 tokens of code, read once",
    write: "Answers about that code, up to 512 tokens each, in one conversation",
    edit: "Two different files, each written back with a small change, as in V2",
    why: "It writes as an agent does, with a real conversation behind it, where some setups slow down.",
  },
];

/** What a version is called, in llamatop and on the site. */
export const benchName = (version: number) => `Bench V${version}`;
