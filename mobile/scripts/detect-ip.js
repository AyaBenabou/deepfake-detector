/**
 * Détecte automatiquement l'adresse IPv4 LAN du PC hébergeant le backend FastAPI
 * et écrit src/serverHost.js (utilisé comme fallback sur APK standalone sans Metro).
 */
const dgram = require("dgram");
const fs = require("fs");
const os = require("os");
const path = require("path");

const API_PORT = 8000;
const OUT_FILE = path.resolve(__dirname, "..", "src", "serverHost.js");

function getFallbackInterfaceIp() {
  const ifaces = os.networkInterfaces();
  const candidates = [];
  for (const [name, addrs] of Object.entries(ifaces)) {
    const low = name.toLowerCase();
    const isVirtual =
      low.includes("vethernet") ||
      low.includes("wsl") ||
      low.includes("hyper-v") ||
      low.includes("virtualbox") ||
      low.includes("vmware") ||
      low.includes("docker");
    for (const a of addrs || []) {
      if (a.family !== "IPv4" || a.internal) continue;
      if (a.address.startsWith("169.254.") || a.address.startsWith("127.")) continue;
      if (a.address.startsWith("192.168.56.")) continue;
      candidates.push({ address: a.address, isVirtual, isWifi: low.includes("wi-fi") || low.includes("wlan") });
    }
  }
  candidates.sort((x, y) => (x.isVirtual - y.isVirtual) || (y.isWifi - x.isWifi));
  return candidates[0]?.address || "127.0.0.1";
}

function detectLanIp() {
  return new Promise((resolve) => {
    const socket = dgram.createSocket("udp4");
    let settled = false;
    const finish = (ip) => {
      if (settled) return;
      settled = true;
      try { socket.close(); } catch {}
      resolve(ip);
    };
    socket.on("error", () => finish(getFallbackInterfaceIp()));
    try {
      socket.connect(80, "1.1.1.1", () => {
        const addr = socket.address()?.address;
        if (addr && addr !== "0.0.0.0" && !addr.startsWith("127.")) {
          finish(addr);
        } else {
          finish(getFallbackInterfaceIp());
        }
      });
    } catch {
      finish(getFallbackInterfaceIp());
    }
    setTimeout(() => finish(getFallbackInterfaceIp()), 500);
  });
}

detectLanIp().then((ip) => {
  const content =
    `// Généré automatiquement par scripts/detect-ip.js (ne pas éditer à la main)\n` +
    `export const FALLBACK_LAN_HOST = "${ip}";\n` +
    `export const API_PORT = ${API_PORT};\n`;
  fs.mkdirSync(path.dirname(OUT_FILE), { recursive: true });
  fs.writeFileSync(OUT_FILE, content, "utf8");
  console.log(`[detect-ip] IP LAN auto-détectée : http://${ip}:${API_PORT}`);
});
