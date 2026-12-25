// The page in a browser, with the API replaced: node tests/page.mjs SITE (SITE is the output of deploy/build_static.py;
// needs Playwright, PLAYWRIGHT may name its folder)
import assert from "node:assert/strict";
import { execSync } from "node:child_process";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { extname, join, resolve } from "node:path";

const root = resolve(process.argv[2] ?? "_site");
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT ?? join(execSync("npm root -g").toString().trim(), "playwright"));
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml" };
const server = createServer(async (req, res) => {
  const path = new URL(req.url, "http://x").pathname.replace(/\/$/, "/index.html");
  const body = await readFile(join(root, path)).catch(() => null);
  res.writeHead(body ? 200 : 404, { "content-type": types[extname(path)] ?? "application/octet-stream" }).end(body);
}).listen(0);
await new Promise((ok) => server.once("listening", ok));
const home = `http://localhost:${server.address().port}/`;
const replay = JSON.parse(await readFile(join(root, "static/replay.json"), "utf8"));
const browser = await chromium.launch();

/** A page whose calls to the API get `answer(path, request)`; `outside` lists them. */
async function open(options = {}, answer = () => ({ json: {} })) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: "reduce", ...options });
  const page = await context.newPage(), outside = [], errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.route((url) => url.hostname !== "localhost", (route) => {
    const path = new URL(route.request().url()).pathname;
    outside.push(path);
    return route.fulfill({ headers: { "access-control-allow-origin": "*", "access-control-allow-headers": "*" }, ...answer(path, route.request()) });
  });
  await page.goto(home);
  await page.waitForFunction(() => document.querySelector("#samples button") && document.querySelector(".receipt:not([aria-busy]) .cite"));
  return { page, outside, errors, close: () => context.close() };
}
const spoken = (events) => events.map((e) => `event: ${e.event}\ndata: ${JSON.stringify(e.data)}\n\n`).join("");
const stream = (path) => (path.endsWith("/ask") ? { contentType: "text/event-stream", body: spoken(replay.events) } : { json: {} });
const tests = {
  async "a finished answer is there at once, in one screen, without calling the server"() {
    for (const viewport of [{ width: 1440, height: 900 }, { width: 2560, height: 1355 }]) {
      const { page, outside, errors, close } = await open({ viewport });
      const look = await page.evaluate(() => {
        const seen = [...document.querySelectorAll("body *")].filter((e) => e.offsetParent && !e.children.length && e.textContent.trim());
        const floor = document.querySelector(".foot").getBoundingClientRect().top;
        return {
          sizes: [...new Set(seen.map((e) => parseFloat(getComputedStyle(e).fontSize)))],
          scrolls: document.documentElement.scrollHeight - innerHeight,
          below: [".receipt__a", ".receipt__grounds", "#metrics", "#sources .source__text mark"].filter((q) => !(document.querySelector(q)?.getBoundingClientRect().bottom <= floor)),
        };
      });
      assert.ok(Math.max(...look.sizes) <= 20 && look.sizes.length <= 5, `type sizes ${look.sizes}`);
      assert.deepEqual([look.scrolls, look.below], [0, []], "question, answer, steps and the cited line are seen together");
      assert.match(await page.locator(".receipt__head").innerText(), /Lượt đã ghi ngày 22\/12\/2026/);
      assert.deepEqual([outside, errors], [[], []]);
      await close();
    }
  },
  async "an answer stands beside its article, with the line it rests on marked"() {
    const { page, outside, errors, close } = await open({}, stream);
    await page.fill("#question", replay.question);
    await page.click("#ask-btn");
    await page.waitForSelector(".receipt:not([data-replay]):not([aria-busy]) .cite");
    assert.ok(outside.some((p) => p.endsWith("/ask")));
    assert.equal(await page.locator("#sources > .source").count(), 1);
    assert.equal(await page.locator("#sources details .source").count(), 4);
    assert.equal(await page.locator("#sources > .source mark").count(), 1);
    assert.match(await page.locator("#sources > .source mark").innerText(), /^2\. Không quá 60 ngày/);
    await page.hover(".receipt__a .cite");
    assert.equal(await page.locator("#src-S1.is-linked").count(), 1);
    await page.click("#new-btn");
    assert.equal(await page.locator(".receipt, .source").count(), 0);
    assert.deepEqual(errors, []);
    await close();
  },
  async "the recorded run can be watched step by step"() {
    const { page, outside, errors, close } = await open();
    await page.click("#replay-btn");
    await page.waitForSelector(".receipt[data-replay]:not([aria-busy]) .cite");
    assert.equal(await page.locator(".receipt").count(), 1);
    assert.equal(await page.locator('.stage[data-state="done"], .stage[data-state="summary"]').count(), 4);
    assert.deepEqual([outside, errors], [[], []]);
    await close();
  },
  async "a click on a block looks inside that document, and what is found is lit"() {
    let asked = null;
    const found = Object.values(replay.events.at(-1).data.sources);
    const { page, errors, close } = await open({}, (path, request) => {
      if (path.endsWith("/search")) asked = new URL(request.url()).searchParams.get("document");
      return { json: { results: found.map((s) => ({ ...s, score: 0.5 })), timing: {}, documents: [] } };
    });
    await page.click("#tab-tra-cuu");
    await page.waitForFunction(() => document.querySelectorAll("#years span").length > 3);
    const box = await page.locator("#mosaic").boundingBox();
    await page.mouse.move(box.x + box.width * 0.9, box.y + box.height - 12);
    assert.match(await page.locator("#tag").innerText(), /2025[\s\S]*Điều/);
    await page.mouse.click(box.x + box.width * 0.9, box.y + box.height - 12);
    const name = await page.inputValue("#doc");
    assert.match(name, /2025/);
    const red = () => page.$eval("#mosaic", (c) => {
      const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
      let n = 0;
      for (let i = 0; i < d.length; i += 4) n += d[i] === 155 && d[i + 1] === 28 && d[i + 2] === 28;
      return n;
    });
    assert.equal(await red(), 0);
    await page.fill("#q", "xử phạt");
    await page.click("#search-btn");
    await page.waitForSelector("#search-results .source");
    assert.equal(asked, name);
    assert.equal(await page.locator("#search-results .source").count(), found.length);
    await page.waitForTimeout(100);
    assert.ok((await red()) > 50, "the documents found are lit");
    assert.deepEqual(errors, []);
    await close();
  },
  async "a refusal is told and the page stays usable"() {
    const { page, errors, close } = await open({}, (path) => (path.endsWith("/ask") ? { status: 429, json: { message: "Bạn đã hỏi quá nhiều." } } : { json: {} }));
    await page.fill("#question", "Tuổi nghỉ hưu?");
    await page.click("#ask-btn");
    await page.waitForSelector(".receipt--error");
    assert.match(await page.locator(".receipt--error").innerText(), /hỏi quá nhiều/);
    assert.ok(await page.locator("#ask-btn").isEnabled());
    assert.deepEqual(errors, []);
    await close();
  },
  async "nothing is wider than a phone"() {
    const { page, errors, close } = await open({ viewport: { width: 360, height: 740 }, hasTouch: true, isMobile: true });
    for (const id of ["hoi-dap", "tra-cuu", "danh-gia", "kien-truc"]) {
      await page.click(`#tab-${id}`);
      await page.waitForTimeout(150);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 360, id);
    }
    assert.deepEqual(errors, []);
    await close();
  },
};
let failed = 0;
await Promise.all(Object.entries(tests).map(async ([name, run]) => {
  try {
    await run();
    console.log(`ok   ${name}`);
  } catch (e) {
    failed += 1;
    console.log(`FAIL ${name}\n${e.message}`);
  }
}));
await browser.close();
server.close();
process.exit(failed ? 1 : 0);
