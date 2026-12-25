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
  await page.waitForFunction(() => document.querySelectorAll("#years span").length > 3 && document.querySelector("#samples button"));
  return { page, outside, errors, close: () => context.close() };
}
const spoken = (events) => events.map((e) => `event: ${e.event}\ndata: ${JSON.stringify(e.data)}\n\n`).join("");
const stream = (path) => (path.endsWith("/ask") ? { contentType: "text/event-stream", body: spoken(replay.events) } : { json: {} });
/** Colour of the mosaic at the middle of a document's piece, found by hovering over the wall. */
const pixel = (page, x, y) =>
  page.$eval("#mosaic", (c, [x, y]) => [...c.getContext("2d").getImageData((x * c.width) / c.clientWidth, (y * c.height) / c.clientHeight, 1, 1).data], [x, y]);

const tests = {
  async "opening the page lays the whole corpus without calling the server"() {
    const { page, outside, errors, close } = await open();
    const box = await page.locator("#mosaic").boundingBox();
    assert.ok(box.y + box.height < 900, "the years fit in the first screen");
    await page.mouse.move(box.x + box.width * 0.9, box.y + box.height - 12);
    assert.match(await page.locator("#tag").innerText(), /2025[\s\S]*Điều/);
    assert.deepEqual([outside, errors], [[], []]);
    await close();
  },
  async "an answer lights its document and ties it to the cited article"() {
    const { page, outside, errors, close } = await open({}, stream);
    await page.fill("#question", replay.question);
    await page.click("#ask-btn");
    await page.waitForSelector(".receipt__a .cite");
    assert.ok(outside.some((p) => p.endsWith("/ask")));
    assert.equal(await page.locator("#sources > .source").count(), 1);
    assert.equal(await page.locator("#sources details .source").count(), 4);
    const paths = page.locator('#threads path[data-thread="S1"]');
    assert.equal(await paths.count(), 3);
    const [, x, y] = /^M([\d.]+) ([\d.]+)V/.exec(await paths.first().getAttribute("d")).map(Number);
    const at = await page.$eval("#mosaic", (c) => { const b = c.getBoundingClientRect(); return [b.left, b.top + scrollY]; });
    assert.deepEqual(await pixel(page, x - at[0], y - at[1]), [255, 255, 255, 255]);
    await page.hover(".receipt__a .cite");
    assert.equal(await page.locator("#threads path.is-on").count(), 3);
    await page.click("#new-btn");
    assert.equal(await page.locator("#threads path").count(), 0);
    assert.ok(await page.locator("#reading").isHidden());
    assert.deepEqual(errors, []);
    await close();
  },
  async "a click on a piece looks inside that document"() {
    let asked = null;
    const { page, errors, close } = await open({}, (path, request) => {
      if (path.endsWith("/search")) asked = new URL(request.url()).searchParams.get("document");
      return { json: { results: [], timing: {}, documents: [] } };
    });
    const box = await page.locator("#mosaic").boundingBox();
    await page.mouse.click(box.x + box.width * 0.9, box.y + box.height - 12);
    const name = await page.inputValue("#doc");
    assert.match(name, /2025/);
    assert.ok(await page.locator("#ask-form").isHidden());
    await page.fill("#q", "xử phạt");
    await page.click("#search-btn");
    await page.waitForFunction(() => document.querySelector("#search-results").textContent.trim());
    assert.equal(asked, name);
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
