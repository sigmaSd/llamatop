// The download links, from the latest GitHub release: one list per system, and the main button set to the
// visitor's own system. Without JavaScript (or if GitHub can't be reached), the links go to the releases page.
(async () => {
  const REPO = "sigmaSd/llamatop";
  const esc = (s) =>
    String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  let release;
  try {
    const r = await fetch(`https://api.github.com/repos/${REPO}/releases/latest`, {
      headers: { accept: "application/vnd.github+json" },
    });
    if (!r.ok) return;
    release = await r.json();
  } catch {
    return;
  }
  const assets = release.assets || [];
  const find = (re) => assets.find((a) => re.test(a.name));
  const mb = (a) => `${Math.round(a.size / 1e6)} MB`;
  const files = {
    linux: [
      ["AppImage (any distribution)", find(/\.AppImage$/)],
      [".deb (Debian, Ubuntu)", find(/\.deb$/)],
      [".rpm (Fedora, openSUSE)", find(/\.rpm$/)],
    ],
    windows: [["Installer (.exe)", find(/setup\.exe$/)]],
    mac: [
      ["Apple chips (.dmg)", find(/arm64\.dmg$/)],
      ["Intel (.dmg)", find(/(x64|x86_64)\.dmg$/) || find(/^(?!.*arm64).*\.dmg$/)],
    ],
  };
  for (const [os, list] of Object.entries(files)) {
    const html = list
      .filter(([, a]) => a)
      .map(
        ([label, a]) =>
          `<a class="button" href="${esc(a.browser_download_url)}">${esc(label)}<small>${esc(mb(a))}</small></a>`,
      )
      .join("");
    if (html) document.getElementById(`dl-${os}`).innerHTML = html;
  }
  const date = new Date(release.published_at).toLocaleDateString("en", { dateStyle: "long" });
  document.getElementById("version").innerHTML =
    `Version ${esc(release.tag_name.replace(/^v/, ""))}, ${esc(date)} · <a href="${esc(release.html_url)}">What's new</a>`;

  // the main button: this visitor's system
  const ua = navigator.userAgent;
  const os = /Windows/.test(ua) ? "windows" : /Mac/.test(ua) ? "mac" : /Linux|X11/.test(ua) ? "linux" : null;
  const first = os && files[os].find(([, a]) => a);
  if (first) {
    const name = { linux: "Linux", windows: "Windows", mac: "macOS" }[os];
    const button = document.getElementById("primary");
    button.href = first[1].browser_download_url;
    button.textContent = `Download for ${name}`;
    document.getElementById("primaryNote").innerHTML =
      `${esc(first[0])} · ${esc(mb(first[1]))}${os === "linux" ? "" : " · untested"} · <a href="#download">Other systems</a>`;
  }
})();
