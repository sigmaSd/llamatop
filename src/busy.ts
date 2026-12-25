// What else the computer does while a run is measured (src/bench.ts): a build or a video being made takes the processor
// and the memory the model needs, and the figures come out low with nothing to show why.
//
// On Linux the processor's counters are read around each request, less what the server and llamatop took themselves
// (/proc), and every process now and then in between, for the name of the one that took the most. Elsewhere there's no
// such list to read cheaply: the processor is looked at between the requests, when the server has nothing to do.

import { readdir, readFile } from "node:fs/promises";
import { cpus } from "node:os";
import { basename } from "node:path";

/** Above this (%), what else runs shows in the figures. */
export const BUSY = 15;

export interface Watch {
  /** Around each request that counts. */
  before(): Promise<void>;
  after(): Promise<void>;
  /** How much of the processor others used, in %, in the request where they used the most, and the program that took the
   * most of it ("": no telling). Undefined when nothing was seen. */
  busy(): { percent: number; by: string } | undefined;
}

type Times = { user: number; nice: number; sys: number; idle: number; irq: number };

/** The processor's time so far, in ms: in use, and all of it. */
function total(times: Times[]) {
  let used = 0;
  let all = 0;
  for (const t of times) {
    const u = t.user + t.nice + t.sys + t.irq;
    used += u;
    all += u + t.idle;
  }
  return { used, all };
}

const percentOf = (part: number, all: number) => Math.min(100, Math.max(0, Math.round((part / all) * 100)));
const now = () => cpus().map((c) => c.times);

/** /proc/<pid>/stat: the program's name, and the processor time it took so far, in ms (Linux counts it in hundredths). */
export function readStat(text: string): { name: string; ms: number } | undefined {
  const end = text.lastIndexOf(")"); // the name is in brackets, and may have some of its own
  const rest = text.slice(end + 2).split(" ");
  const ms = (Number(rest[11]) + Number(rest[12])) * 10;
  return end > 0 && Number.isFinite(ms) ? { name: text.slice(text.indexOf("(") + 1, end), ms } : undefined;
}

/** What the others do beside `own` (process ids). `proc`, `times` and `every` (ms): a test gives its own. */
export function watchProcesses(own: number[], { proc = "/proc", times = now, every = 1000 } = {}): Watch {
  let start: { used: number; all: number; own: number } | undefined;
  let seen = new Map<string, number>();
  let took = new Map<string, number>();
  let timer: NodeJS.Timeout | undefined;
  let scanning: Promise<void> = Promise.resolve();
  let worst: { percent: number; by: string } | undefined;
  const mine = new Set(own.map(String));

  const stat = async (pid: string) => readStat(await readFile(`${proc}/${pid}/stat`, "utf8").catch(() => ""));
  const ownTime = async () => (await Promise.all([...mine].map(stat))).reduce((n, s) => n + (s?.ms ?? 0), 0);
  /** Its command's name: what it calls itself may be a thread's ("MainThread"), and is cut at 15 letters. */
  const nameOf = async (pid: string, name: string) => {
    const line = await readFile(`${proc}/${pid}/cmdline`, "utf8").catch(() => "");
    return basename(line.split("\0")[0].split(" ")[0]) || name;
  };
  const scan = async (first: boolean) => {
    const pids = (await readdir(proc).catch(() => [])).filter((p) => /^\d+$/.test(p) && !mine.has(p));
    const next = new Map<string, number>();
    for (const pid of pids) {
      const s = await stat(pid);
      if (!s) continue;
      next.set(pid, s.ms);
      const more = s.ms - (seen.get(pid) ?? 0); // one that wasn't there: all it took is since the last look
      if (first || more < 50) continue;
      const name = await nameOf(pid, s.name);
      took.set(name, (took.get(name) ?? 0) + more);
    }
    seen = next;
  };

  return {
    async before() {
      took = new Map();
      await scan(true);
      start = { ...total(times()), own: await ownTime() };
      timer = setInterval(() => {
        scanning = scanning.then(() => scan(false)).catch(() => {});
      }, every);
      timer.unref?.();
    },
    async after() {
      clearInterval(timer);
      if (!start) return;
      const end = { ...total(times()), own: await ownTime() };
      await scanning;
      await scan(false);
      const all = end.all - start.all;
      const others = end.used - start.used - (end.own - start.own);
      start = undefined;
      if (all <= 0) return;
      const percent = percentOf(others, all);
      if (worst && worst.percent >= percent) return;
      worst = { percent, by: [...took].sort((a, b) => b[1] - a[1])[0]?.[0] ?? "" };
    },
    busy: () => worst,
  };
}

/** The processor's use between the requests, `ms` each time, after the server's own threads settled. */
export function watchGaps({ times = now, ms = 500 } = {}): Watch {
  const wait = (n: number) => new Promise((r) => setTimeout(r, n));
  let used = 0;
  let all = 0;
  const look = async () => {
    await wait(ms / 5);
    const a = total(times());
    await wait(ms);
    const b = total(times());
    used += b.used - a.used;
    all += b.all - a.all;
  };
  return {
    before: look,
    after: look,
    busy: () => (all > 0 ? { percent: percentOf(used, all), by: "" } : undefined),
  };
}
