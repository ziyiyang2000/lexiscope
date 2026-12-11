// Captures README screenshots from a production build: npm run build && npm run screenshots
// Uses the system Chrome (set CHROME_PATH to override).
import { spawn } from "node:child_process";
import { chromium } from "playwright-core";

const PORT = 4188;
const server = spawn("npx", ["vite", "preview", "--port", String(PORT), "--strictPort"], {
  stdio: "ignore",
  detached: true,
});
const base = `http://localhost:${PORT}/`;

async function waitForServer() {
  for (let i = 0; i < 50; i++) {
    try {
      if ((await fetch(base)).ok) return;
    } catch {
      /* not up yet */
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error("preview server did not start");
}

async function capture(browser, { query = "", path, viewport = { width: 1440, height: 960 }, mobile = false, setup }) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1, isMobile: mobile, hasTouch: mobile });
  page.on("pageerror", (e) => console.log("[pageerror]", e.message));
  await page.goto(base + query);
  await page.waitForTimeout(3500);
  if (setup) await setup(page);
  // Sticky headers are painted at the wrong offset in full-page captures, so pin the top bar statically.
  if (!mobile) await page.addStyleTag({ content: ".topbar{position:static !important}" });
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(300);
  await page.screenshot({ path, fullPage: !mobile });
  console.log("wrote", path);
  await page.close();
}

try {
  await waitForServer();
  const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH ?? "/usr/bin/google-chrome" });
  await capture(browser, {
    path: "docs/tokenizer.png",
    setup: async (page) => {
      await page.click("#merge-play");
      await page.waitForTimeout(900);
      await page.click("#merge-play");
    },
  });
  await capture(browser, {
    query: "?tab=model&prompt=The%20language%20model%20predicts%20the%20next%20token",
    path: "docs/model.png",
  });
  await capture(browser, {
    query: "?tab=generate",
    path: "docs/generation.png",
    setup: async (page) => {
      await page.click("#gen-run");
      await page.waitForTimeout(8000);
    },
  });
  await capture(browser, {
    query:
      "?lang=zh&text=%E5%A4%A7%E8%AF%AD%E8%A8%80%E6%A8%A1%E5%9E%8B%E9%80%9A%E8%BF%87%E6%B3%A8%E6%84%8F%E5%8A%9B%E6%9C%BA%E5%88%B6%E7%90%86%E8%A7%A3%E4%B8%8A%E4%B8%8B%E6%96%87%E3%80%82",
    path: "docs/tokenizer-zh.png",
  });
  await capture(browser, { path: "docs/mobile.png", viewport: { width: 390, height: 844 }, mobile: true });
  await browser.close();
} finally {
  try {
    process.kill(-server.pid);
  } catch {
    /* already exited */
  }
}
