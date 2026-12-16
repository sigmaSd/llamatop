# Your own devices don't need the key

With "Reachable from your tailnet" on, the gateway also listens on this computer's tailnet addresses, and those
requests always need the key (src/gateway.ts). So every client on every device needs the address and the key
typed in: Llama Chat on the phone, Inktyset, acp-chat's apps on the laptop and the office PC. Tailscale already
knows whose device a request comes from; helix-top lets the user's own devices in on that alone. Proposed on
2026-12-10; built on 2026-12-16 with @sigmasd/tailnet (linked from ~/dev/tailnet until it's on npm), the QR
code and "used by" with it. Not tried from the phone yet.

**The setting.** Settings → Gateway, under "Reachable from your tailnet": "Your own devices don't need the key",
off by default. On: a request on the tailnet listener from a device of the same Tailscale user as this computer,
and not tagged, is let in without the key (`Peers.allowed` from `@sigmasd/tailnet`, see
[helix-top's plan](../../../helix-top/docs/plans/tailnet-package.md), checked before the key, kept a few minutes
per address). Anything else still needs the key: devices shared in by someone else, tagged devices, the
computer itself (loopback, as today). The Host and no-web-pages rules stay as they are.

**What it changes.** The phone needs only the address (Llama Chat: the key field can stay empty); acp-chat finds
the gateway on the tailnet and needs nothing typed. A client that sends a key anyway (pi, opencode) works as
before, right or wrong key aside: a wrong key from your own device is still refused, so a stale key shows.

**With it, from the Tailscale list (already in todo.md):** the QR code in Settings → Gateway carries the address,
and the key only when the setting is off; "used by <device>" next to a run another device is using (whois gives
the device's name).

**Moving src/tailnet.ts onto the package:** `self()` replaces `findTailnet` (the MagicDNS name and addresses);
the listener stays the gateway's own (it already handles the two kinds of request), only the peer check is new.

**Tests** (fake `tailscale`): setting on, own device and no key → answered; tagged or someone else's device → 401;
own device and a wrong key → 401; setting off → 401 as today; Tailscale not answering → the key is needed.
