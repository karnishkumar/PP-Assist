/**
 * Capture the interface screenshots used in the dissertation, from the real app.
 *
 * Drives a headless Google Chrome over the DevTools Protocol with no npm
 * dependencies (Node 21+ ships a global `WebSocket`). It types into the real
 * textarea, waits for the real `/analyze` round trip, and clicks the real Send
 * button, so every image is the running system rather than a mock-up.
 *
 * Prerequisites: `scripts/run_backend.sh` on :8000 and `scripts/run_frontend.sh`
 * on :5173, and Google Chrome installed.
 *
 *     node scripts/capture_screenshots.mjs [--out docs/figures] [--keep-db]
 *
 * The demonstration query contains NO real personal data. Every value is drawn
 * from a reserved or synthetic range for the same reason the corpus generator
 * uses them: RFC 2606 (`example.co.uk`), Ofcom's never-allocated `07700 900xxx`
 * drama range, and a synthetic NI number in the published format. A screenshot
 * is published; a real value in one could not be withdrawn.
 */

import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { argv, exit } from "node:process";

const CHROME =
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const PORT = 9333;
const APP = "http://localhost:5173";
const VIEWPORT = { width: 1440, height: 1040 };

/** The query typed into the interface. Synthetic and reserved-range values only. */
const DEMO_QUERY =
  "Please draft a reply to the complaint from Claire Robson, born 26 July 1968, " +
  "who lives at Studio 60J, Sophie Fields, Nicholasstad E2S 4TQ. Her email is " +
  "claire.robson@example.co.uk and her mobile is 07700 900412. Her National " +
  "Insurance number is SM768154C, and the claim concerns treatment for " +
  "hypertension at Whitfield and Sons costing GBP 12,480.50.";

const outFlag = argv.indexOf("--out");
const OUT = outFlag === -1 ? "docs/figures" : argv[outFlag + 1];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------------------------------------------------------------------------
// A minimal CDP client: one websocket, monotonic ids, promise per command.
// ---------------------------------------------------------------------------

class CDP {
  constructor(ws) {
    this.ws = ws;
    this.id = 0;
    this.pending = new Map();
    ws.addEventListener("message", (event) => {
      const msg = JSON.parse(event.data);
      if (msg.id !== undefined && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        msg.error ? reject(new Error(JSON.stringify(msg.error))) : resolve(msg.result);
      }
    });
  }

  send(method, params = {}) {
    const id = ++this.id;
    this.ws.send(JSON.stringify({ id, method, params }));
    return new Promise((resolve, reject) => this.pending.set(id, { resolve, reject }));
  }

  /** Evaluate an expression in the page and return its value. */
  async evaluate(expression) {
    const { result } = await this.send("Runtime.evaluate", {
      expression,
      returnByValue: true,
      awaitPromise: true,
    });
    return result.value;
  }

  /** Poll `expression` until it is truthy, or give up. */
  async waitFor(expression, { timeout = 20000, interval = 200, label = expression } = {}) {
    const deadline = Date.now() + timeout;
    while (Date.now() < deadline) {
      if (await this.evaluate(expression)) return true;
      await sleep(interval);
    }
    throw new Error(`timed out waiting for: ${label}`);
  }

  /** Write a full-page PNG, growing the capture beyond the viewport. */
  async shot(name) {
    const { contentSize } = await this.send("Page.getLayoutMetrics");
    const height = Math.min(Math.ceil(contentSize.height), 4000);
    const { data } = await this.send("Page.captureScreenshot", {
      format: "png",
      captureBeyondViewport: true,
      clip: {
        x: 0,
        y: 0,
        width: Math.ceil(contentSize.width),
        height,
        scale: 1,
      },
    });
    const path = `${OUT}/${name}.png`;
    writeFileSync(path, Buffer.from(data, "base64"));
    console.log(`wrote ${path}  (${Math.ceil(contentSize.width)}x${height})`);
  }
}

/** Set a React-controlled field's value so React observes the change. */
const setFieldScript = (selector, value) => `
  (() => {
    const el = document.querySelector(${JSON.stringify(selector)});
    if (!el) return false;
    const proto = el instanceof HTMLTextAreaElement
      ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, "value").set.call(el, ${JSON.stringify(value)});
    el.dispatchEvent(new Event("input", { bubbles: true }));
    return true;
  })()`;

/** Click the first element whose visible text matches. */
const clickByTextScript = (tag, text) => `
  (() => {
    const wanted = ${JSON.stringify(text)};
    const el = [...document.querySelectorAll(${JSON.stringify(tag)})]
      .find((n) => (n.textContent || "").trim().includes(wanted));
    if (!el) return false;
    el.click();
    return true;
  })()`;

async function main() {
  mkdirSync(OUT, { recursive: true });

  const chrome = spawn(CHROME, [
    "--headless=new",
    `--remote-debugging-port=${PORT}`,
    `--window-size=${VIEWPORT.width},${VIEWPORT.height}`,
    "--user-data-dir=/tmp/ppassist-shots-profile",
    "--hide-scrollbars",
    "--force-device-scale-factor=2",
    "--no-first-run",
    "--no-default-browser-check",
    APP,
  ]);
  chrome.stderr.on("data", () => {});

  // Wait for the debugging endpoint, then attach to the page target.
  let target = null;
  for (let i = 0; i < 60 && target === null; i++) {
    await sleep(300);
    try {
      const targets = await (await fetch(`http://127.0.0.1:${PORT}/json`)).json();
      target = targets.find((t) => t.type === "page" && t.url.includes("5173")) ?? null;
    } catch {
      /* not up yet */
    }
  }
  if (target === null) throw new Error("Chrome did not expose a page target");

  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener("open", r, { once: true }));
  const cdp = new CDP(ws);

  await cdp.send("Page.enable");
  await cdp.send("Runtime.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    ...VIEWPORT,
    deviceScaleFactor: 2,
    mobile: false,
  });

  // A previous run leaves an enrolled participant behind in web storage, and the
  // consent gate correctly does not show twice. Clear it so the first screenshot
  // is the genuine first-run experience rather than a state only this script
  // could produce.
  await cdp.evaluate(`(() => { localStorage.clear(); sessionStorage.clear(); return true; })()`);
  await cdp.send("Page.reload", { ignoreCache: true });
  await sleep(1500);

  // -- 1. Consent gate ------------------------------------------------------
  await cdp.waitFor(`!!document.querySelector(".consent__agree input")`, {
    label: "consent gate",
  });
  await sleep(600);
  await cdp.shot("shot_1_consent_gate");

  // -- 2. Empty interface ---------------------------------------------------
  await cdp.evaluate(`document.querySelector(".consent__agree input").click()`);
  await sleep(200);
  await cdp.evaluate(clickByTextScript("button", "I consent"));
  await cdp.waitFor(`!!document.querySelector("#query")`, { label: "composer" });
  await sleep(1200);
  await cdp.shot("shot_2_empty_interface");

  // -- 3. Live analysis, protected -----------------------------------------
  await cdp.evaluate(setFieldScript("#query", DEMO_QUERY));
  await cdp.waitFor(`document.querySelectorAll(".mark").length > 3`, {
    label: "span highlights",
    timeout: 30000,
  });
  await sleep(2500);
  await cdp.shot("shot_3_live_analysis");

  // -- 4. A span selected: per-entity explanation and the strategy chips ----
  await cdp.evaluate(`
    (() => {
      const marks = [...document.querySelectorAll(".mark")];
      const target = marks.find((m) => (m.textContent || "").includes("Studio")) ?? marks[0];
      if (!target) return false;
      target.click();
      return true;
    })()`);
  await sleep(1500);
  await cdp.shot("shot_4_span_review");

  // -- 5. Send to the real model -------------------------------------------
  await cdp.evaluate(clickByTextScript("button", "Send sanitized query"));
  await cdp.waitFor(`!!document.querySelector(".response__text")`, {
    label: "model response",
    timeout: 240000,
  });
  await sleep(1500);
  await cdp.shot("shot_5_protected_response");

  // -- 6. The transparency panel, expanded ---------------------------------
  const opened = await cdp.evaluate(`
    (() => {
      const details = document.querySelector("details.protection");
      if (!details) return false;
      details.open = true;
      return true;
    })()`);
  if (opened) {
    await sleep(900);
    await cdp.shot("shot_6_protection_detail");
  } else {
    console.log("note: protection panel not found; skipped shot 6");
  }

  // -- 7. Baseline condition ------------------------------------------------
  const toggled = await cdp.evaluate(`
    (() => {
      const label = [...document.querySelectorAll(".toggle__option")]
        .find((n) => (n.textContent || "").includes("Baseline"));
      const input = label?.querySelector("input");
      if (!input) return false;
      input.click();
      return true;
    })()`);
  if (toggled) {
    await sleep(2500);
    await cdp.shot("shot_7_baseline_condition");
  } else {
    console.log("note: baseline toggle not found; skipped shot 7");
  }

  ws.close();
  chrome.kill("SIGTERM");
}

main().catch((err) => {
  console.error(err);
  exit(1);
});
