import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { lay, squarify } from "../web/mosaic.js";

const wall = JSON.parse(await readFile(new URL("../web/wall.json", import.meta.url), "utf8"));
const meta = JSON.parse(await readFile(new URL("../web/meta.json", import.meta.url), "utf8"));

test("the wall holds the published corpus", () => {
  assert.equal(wall.name.length, meta.documents);
  assert.equal(wall.articles.reduce((a, b) => a + b, 0), meta.articles);
  assert.equal(wall.day.at(-1).split("-").reverse().join("/"), meta.newest);
  for (const key of ["id", "title", "day", "status"]) assert.equal(wall[key].length, meta.documents, key);
  assert.deepEqual(wall.day, [...wall.day].sort());
  for (const [old, later] of Object.entries(wall.changed_by)) for (const j of later) assert.ok(j > +old);
});

test("areas are in proportion and nothing overlaps", () => {
  const sizes = [40, 20, 12, 9, 9, 5, 3, 1, 1], cells = squarify(sizes, 3, 0, 50, 20);
  cells.forEach(([, , w, h], i) => assert.ok(Math.abs(w * h - sizes[i] * 10) < 1e-6));
  cells.forEach((a, i) => cells.slice(i + 1).forEach((b) => assert.ok(a[0] + a[2] <= b[0] + 1e-6 || b[0] + b[2] <= a[0] + 1e-6 || a[1] + a[3] <= b[1] + 1e-6 || b[1] + b[3] <= a[1] + 1e-6)));
});

test("an article takes the same area in every year, and the years fill the width", () => {
  const { places, columns } = lay(wall.day.map((d) => +d.slice(0, 4)), wall.articles, 1400, 420);
  const per = places.map(([, , w, h], i) => (w * h) / wall.articles[i]);
  assert.ok(Math.max(...per) / Math.min(...per) < 1.001);
  const last = columns.at(-1);
  assert.ok(Math.abs(last.x + last.w - 1400) < 1e-6);
  assert.ok(Math.abs(Math.max(...columns.map((c) => c.h)) - 420) < 1e-6);
});
