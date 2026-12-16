// This computer on the user's tailnet (Tailscale): its addresses, from the network interfaces (100.64.0.0/10,
// Tailscale's IPv4 range, and fd7a:115c:a1e0::/48, its IPv6 one), and its MagicDNS name, from
// `tailscale status --json` when the tailscale command is there (@sigmasd/tailnet). The gateway listens on these
// addresses too when the user lets their tailnet in (Settings → Gateway), so a phone on the same tailnet can use
// the runs; Tailscale encrypts what goes between them. With "Your own devices don't need the key", `peers` tells
// the user's own devices (same Tailscale user, not tagged) from devices shared in by someone else.

import { networkInterfaces } from "node:os";
import { cliTailscale, Peers, type Self, self, type TailscaleRunner } from "@sigmasd/tailnet";

export interface Tailnet {
  /** The addresses to listen on, IPv4 first. */
  addresses: string[];
  /** The names a request may be addressed to: the addresses, and the MagicDNS name, full and short. */
  hosts: string[];
  /** The name to give clients ("pc.tailnet.ts.net"), else the IPv4 address; "" when Tailscale isn't up. */
  name: string;
  /** Which of the user's devices an address is (`tailscale whois`); null without the tailscale command. */
  peers: Peers | null;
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

/** How a host is written in a Host header: IPv6 in brackets. */
const hostForm = (a: string) => (a.includes(":") ? `[${a}]` : a);

/**
 * Where this computer is on the tailnet. From `tailscale status` when the command answers (@sigmasd/tailnet's
 * `self`): the addresses, the MagicDNS name and the Tailscale user, whose other devices `peers` recognises.
 * Without the command (an app store build of Tailscale): the interfaces' addresses only, no name, no peers.
 */
export async function findTailnet(run: TailscaleRunner = cliTailscale): Promise<Tailnet> {
  const addresses = tailnetAddresses();
  if (!addresses.length) return { addresses, hosts: [], name: "", peers: null };
  let me: Self | null = null;
  try {
    me = await self(run);
  } catch {
    /* no tailscale command, or it isn't answering: the addresses are enough to listen */
  }
  if (!me) return { addresses, hosts: addresses.map(hostForm), name: hostForm(addresses[0]), peers: null };
  // the interfaces' addresses, which the listener can take; the names Tailscale gives
  const at = me.ips.filter((ip) => addresses.includes(ip));
  const listenOn = at.length ? at : addresses;
  return {
    addresses: listenOn,
    hosts: [...listenOn.map(hostForm), me.dnsName, me.name],
    name: me.dnsName,
    peers: new Peers(run, me.user),
  };
}
