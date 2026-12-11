import { spawn } from "node:child_process";
import { chromium } from "playwright-core";
const PORT = 4201;
const server = spawn("npx", ["vite", "preview", "--port", String(PORT), "--strictPort"], {
  stdio: "ignore",
  detached: true,
});
try {
  for (let i = 0; i < 50; i++) {
    try {
      if ((await fetch(`http://localhost:${PORT}/`)).ok) break;
    } catch {
      /* not up */
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  const browser = await chromium.launch({ executablePath: "/usr/bin/google-chrome" });
  const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
  page.on("pageerror", (e) => console.log("[pageerror]", e.message));
  page.on("console", (m) => {
    if (m.type() === "error") console.log("[console]", m.text());
  });
  await page.goto(`http://localhost:${PORT}/${process.argv[2] ?? ""}`);
  await page.waitForTimeout(3000);
  console.log("status:", await page.textContent("#status"));
  console.log("stats:", (await page.textContent("#tok-stats")).replace(/\s+/g, " "));
  console.log("tokens:", (await page.textContent("#token-strip")).replace(/\s+/g, " ").slice(0, 300));
  await page.screenshot({ path: "/tmp/lx-tok.png", fullPage: true });
  await browser.close();
} finally {
  try {
    process.kill(-server.pid);
  } catch {
    /* gone */
  }
}
