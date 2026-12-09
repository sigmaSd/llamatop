// This computer on the user's tailnet (Tailscale): its addresses, from the network interfaces (100.64.0.0/10,
// Tailscale's IPv4 range, and fd7a:115c:a1e0::/48, its IPv6 one), and its MagicDNS name, from
// `tailscale status --json` when the tailscale command is there. The gateway listens on these addresses too
// when the user lets their tailnet in (Settings → Gateway), so a phone on the same tailnet can use the runs;
// only the user's own devices are on a tailnet, and Tailscale encrypts what goes between them.

import { execFile } from "node:child_process";
import { networkInterfaces } from "node:os";

export interface Tailnet {
  /** The addresses to listen on, IPv4 first. */
  addresses: string[];
  /** The names a request may be addressed to: the addresses, and the MagicDNS name, full and short. */
  hosts: string[];
  /** The name to give clients ("pc.tailnet.ts.net"), else the IPv4 address; "" when Tailscale isn't up. */
  name: string;
}

const isTailnet = (family: string, address: string) => {
  if (family === "IPv4") {
    const [a, b] = address.split(".").map(Number);
    return a === 100 && b >= 64 && b < 128;
  }
  return address.toLowerCase().startsWith("fd7a:115c:a1e0:");
};

/** The tailnet's addresses on this computer's interfaces, IPv4 first. */
export function tailnetAddresses(): string[] {
  const out: string[] = [];
  for (const list of Object.values(networkInterfaces()))
    for (const a of list ?? []) if (!a.internal && isTailnet(a.family, a.address)) out.push(a.address);
  return [...new Set(out)].sort((a, b) => Number(a.includes(":")) - Number(b.includes(":")));
}

/** The MagicDNS name, without its final dot; "" without the tailscale command or MagicDNS. */
function dnsName(): Promise<string> {
  return new Promise((resolve) => {
    execFile("tailscale", ["status", "--json", "--peers=false"], { timeout: 3000 }, (err, out) => {
      if (err) return resolve("");
      try {
        resolve(
          String((JSON.parse(out) as { Self?: { DNSName?: string } }).Self?.DNSName ?? "").replace(/\.$/, ""),
        );
      } catch {
        resolve("");
      }
    });
  });
}

/** How a host is written in a Host header: IPv6 in brackets. */
const hostForm = (a: string) => (a.includes(":") ? `[${a}]` : a);

export async function findTailnet(): Promise<Tailnet> {
  const addresses = tailnetAddresses();
  if (!addresses.length) return { addresses, hosts: [], name: "" };
  const dns = await dnsName();
  const hosts = addresses.map(hostForm);
  if (dns) hosts.push(dns, dns.split(".")[0]);
  return { addresses, hosts, name: dns || hostForm(addresses[0]) };
}
