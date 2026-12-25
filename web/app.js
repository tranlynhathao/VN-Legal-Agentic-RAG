// Hỏi luật: page behaviour. No framework; the agent's steps arrive as server-sent events.
import { createMosaic } from "./mosaic.js";

// On the server the API shares the page's origin. The static copy on GitHub Pages names the API's origin in
// <html data-api>, loads its fixed content from files next to the page, and wakes the server only on demand.
const API = document.documentElement.dataset.api || "";
const STATIC = API !== "";
const URLS = {
  meta: STATIC ? "meta.json" : "/api/meta",
  report: STATIC ? "report.json" : "/api/report",
  architecture: STATIC ? "architecture.json" : "/api/architecture",
  ask: `${API}/api/ask`,
  search: `${API}/api/search`,
  health: `${API}/api/health`,
  mcp: `${API || location.origin}/mcp/`,
};
const COLD_START_MS = 2500;
// one real run, recorded from the live API and replayed at its own pace: no server call, no cold start
const REPLAY_URL = new URL("./replay.json", import.meta.url).href;
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const wait = (ms) => new Promise((ok) => setTimeout(ok, ms));

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) =>
  String(s ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const nf = new Intl.NumberFormat("vi-VN");
const seconds = (ms) =>
  `${(ms / 1000).toLocaleString("vi-VN", { minimumFractionDigits: 1, maximumFractionDigits: 1 })} giây`;

const STATUS = {
  "Còn hiệu lực": "ok",
  "Hết hiệu lực một phần": "changed",
  "Chưa có hiệu lực": "pending",
};
const FLAG_TEXT = {
  no_citations: "Câu trả lời không dẫn căn cứ nào; hãy đối chiếu các Điều bên cạnh trước khi dùng.",
  unknown_citations: "Mô hình dẫn mã căn cứ không có trong kết quả tra cứu; các mã đó đã bị gỡ khỏi câu trả lời.",
  suspicious_source:
    "Một Điều tra được có đoạn giống chỉ dẫn cho máy; nội dung đó được coi là dữ liệu và không được làm theo.",
  input_blocked: "Câu hỏi có dấu hiệu yêu cầu thay đổi chỉ dẫn của hệ thống nên không được xử lý.",
  output_blocked: "Câu trả lời bị chặn vì có dấu hiệu làm lộ chỉ dẫn nội bộ.",
};

// ------------------------------------------------------------------ tabs
const TABS = ["hoi-dap", "tra-cuu", "danh-gia", "kien-truc"];
const loaded = new Set();

function showTab(id, focus = false) {
  if (!TABS.includes(id)) id = "hoi-dap";
  for (const t of TABS) {
    const tab = $(`#tab-${t}`);
    const on = t === id;
    tab.setAttribute("aria-selected", String(on));
    tab.tabIndex = on ? 0 : -1;
    $(`#view-${t}`).hidden = !on;
    if (on && focus) tab.focus();
  }
  $("#ask-form").hidden = id !== "hoi-dap";
  $("#search-form").hidden = id !== "tra-cuu";
  $("#cover").classList.toggle("is-low", id !== "hoi-dap" && id !== "tra-cuu");
  wall?.light(id === "hoi-dap" ? litBy.ask : id === "tra-cuu" ? litBy.search : []);
  drawThreads();
  if (id === "danh-gia" && !loaded.has(id)) loadDoc(URLS.report, "#report", id);
  if (id === "kien-truc" && !loaded.has(id)) loadDoc(URLS.architecture, "#architecture", id);
}

async function loadDoc(url, target, id) {
  loaded.add(id);
  try {
    const res = await fetch(url);
    const { html } = await res.json();
    $(target).innerHTML = html || '<p class="empty">Chưa có nội dung.</p>';
  } catch {
    loaded.delete(id);
    $(target).innerHTML = '<p class="empty">Không tải được nội dung. Hãy tải lại trang.</p>';
  }
}

$$('[role="tab"]').forEach((tab, i, all) => {
  tab.addEventListener("click", (e) => {
    e.preventDefault();
    const id = tab.getAttribute("href").slice(1);
    history.replaceState(null, "", `#${id}`);
    showTab(id);
  });
  tab.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const next = all[(i + step + all.length) % all.length];
    history.replaceState(null, "", next.getAttribute("href"));
    showTab(next.getAttribute("href").slice(1), true);
  });
});
window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));

// ------------------------------------------------------------------ meta
// ------------------------------------------------------------------ the mosaic of all documents
let wall = null;
const litBy = { ask: [], search: [] };
const threads = $("#threads"), tag = $("#tag");
async function loadWall() {
  let data;
  try {
    data = await (await fetch(new URL("./wall.json", import.meta.url))).json();
  } catch {
    return; // the page works without its picture
  }
  const canvas = $("#mosaic"), words = Object.keys(STATUS);
  let touched = -1;
  canvas.addEventListener("laid", (e) => {
    const columns = [...e.detail].reverse();
    let last = Infinity;
    const marked = columns.filter((c, k) => {
      const x = c.x + c.w / 2;
      if (last - x < 46 || (c.year % 5 && k < columns.length - 1)) return false;
      last = x;
      return true;
    });
    $("#years").innerHTML = marked.map((c) => `<span style="left:${(c.x + c.w / 2).toFixed(1)}px">${c.year}</span>`).join("");
    drawThreads();
  });
  wall = createMosaic(canvas, data, {
    height: (w) => (w < 700 ? w * 0.72 : Math.min(470, w * 0.34)),
    onHover(i, at) {
      tag.hidden = i < 0;
      if (i < 0) return;
      const later = (data.changed_by[i] ?? []).length;
      const facts = [data.day[i].split("-").reverse().join("/"), `${nf.format(data.articles[i])} Điều`, words[data.status[i]]];
      if (later) facts.push(`${later} văn bản sau đã sửa đổi, thay thế hoặc bãi bỏ một phần`);
      const same = data.title[i].replace(" số ", " ").toLowerCase() === data.name[i].toLowerCase();
      tag.innerHTML = `<b>${esc(data.name[i])}</b> ${same ? "" : esc(data.title[i])}<span>${esc(facts.join(" · "))}</span>`;
      // later documents always lie to the right, so on a wide page the tag stands to the left of the arcs
      const w = tag.offsetWidth, h = tag.offsetHeight, beside = at.x > w + 40;
      const left = beside ? at.x - w - 28 : Math.max(0, Math.min(canvas.clientWidth - w, at.x - w / 2));
      const top = beside ? Math.min(canvas.clientHeight - h, at.y - h / 2) : at.y - h - 24;
      tag.style.transform = `translate(${left}px, ${top}px)`;
    },
  });
  // a click looks inside that document; a finger first sees which one it is
  canvas.addEventListener("click", (e) => {
    const i = wall.pick(e.offsetX, e.offsetY), known = e.pointerType === "mouse" || i === touched;
    touched = i;
    if (i < 0 || !known) return;
    $("#doc").value = data.name[i];
    history.replaceState(null, "", "#tra-cuu");
    showTab("tra-cuu");
    $("#q").focus();
  });
}

/** A thread from each cited document's piece down to its article, and from each citation in the answer across to it. */
function drawThreads() {
  const r = RESULTS[shownNo], card = (id) => $(`#src-${id} .source__id`);
  if (!wall || !r || $("#view-hoi-dap").hidden || innerWidth <= 1000) {
    threads.innerHTML = "";
    return;
  }
  const page = document.body.getBoundingClientRect(), edge = $("#cover").getBoundingClientRect().bottom - page.top;
  const at = (el) => {
    const b = el.getBoundingClientRect();
    return { l: b.left - page.left, r: b.right - page.left, t: b.top - page.top, b: b.bottom - page.top };
  };
  const picture = at($("#mosaic")), gutter = at($("#sources")).l - 26, lines = [];
  [...r.cited].filter(card).forEach((id, k) => {
    const c = at(card(id)), x = (c.l + c.r) / 2, y = (c.t + c.b) / 2;
    const p = wall.at({ id: r.sources[id].doc_id, name: r.sources[id].document });
    if (p) {
      const px = picture.l + p.x;
      lines.push(`<path class="over" data-thread="${id}" d="M${px} ${picture.t + p.y}V${edge}"/>`);
      if (k === 0) lines.push(`<path data-thread="${id}" d="M${px} ${edge}V${edge + 18}H${x}V${c.t}"/>`);
      else lines.push(`<path data-thread="${id}" d="M${px} ${edge}V${edge + 18 + k * 7}H${gutter + 14 - k * 5}V${y - 6}H${c.l}"/>`);
    }
    for (const mark of $$(`.receipt[data-no="${shownNo}"] .receipt__a [data-cite="${id}"]`)) {
      const m = at(mark);
      lines.push(`<path data-thread="${id}" d="M${m.l} ${m.b + 1}H${gutter - k * 6}V${y}H${c.l}"/>`);
    }
  });
  threads.setAttribute("width", page.width);
  threads.setAttribute("height", document.documentElement.scrollHeight);
  threads.innerHTML = lines.join("");
}
new ResizeObserver(() => drawThreads()).observe($("#main"));

let META = { examples: [], model: null };
async function loadMeta() {
  try {
    META = await (await fetch(URLS.meta)).json();
  } catch {
    return;
  }
  $('[data-fact="documents"]').textContent = nf.format(META.documents);
  $('[data-fact="articles"]').textContent = nf.format(META.articles);
  if (META.newest) $('[data-fact="newest"]').textContent = META.newest;
  $("#samples").innerHTML = META.examples
    .map((q) => `<li><button type="button" data-sample="${esc(q)}">${esc(q)}</button></li>`)
    .join("");
  $("#rerank").checked = !!META.rerank_default;
  $("#mcp-config").textContent = JSON.stringify({ mcpServers: { "vn-legal": { url: URLS.mcp } } }, null, 2);
  if (!STATIC && !META.model) {
    $("#question-help").textContent =
      "Bản demo này chưa được cấu hình mô hình ngôn ngữ: câu hỏi chỉ được dùng để tìm các Điều liên quan nhất.";
  }
}

// ------------------------------------------------------------------ answer rendering
function inline(text) {
  return esc(text)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(
      /\[(S\d+)\]/g,
      (_, id) => `<a class="cite num" href="#src-${id}" data-cite="${id}" aria-label="Căn cứ ${id}">${id}</a>`,
    );
}

function renderAnswer(text) {
  const blocks = String(text || "")
    .trim()
    .split(/\n{2,}/);
  return blocks
    .map((block) => {
      const lines = block.split("\n");
      if (lines.every((l) => /^\s*[-*•]\s+/.test(l))) {
        return `<ul>${lines.map((l) => `<li>${inline(l.replace(/^\s*[-*•]\s+/, ""))}</li>`).join("")}</ul>`;
      }
      if (lines.every((l) => /^\s*\d+[.)]\s+/.test(l))) {
        return `<ol>${lines.map((l) => `<li>${inline(l.replace(/^\s*\d+[.)]\s+/, ""))}</li>`).join("")}</ol>`;
      }
      const cls = /^Thông tin chỉ để tham khảo/.test(block) ? ' class="disclaimer"' : "";
      return `<p${cls}>${lines.map(inline).join("<br>")}</p>`;
    })
    .join("");
}

// "điểm c khoản 7 Điều 7 Nghị định 168/2024/NĐ-CP. [S4]": the clauses, points and articles named before each citation belong to it
function citedClauses(answer) {
  const out = {};
  for (const para of String(answer || "").split(/\n+/)) {
    let pending = [];
    let pendingNamed = [];
    for (const sentence of para.split(/(?<=[.!?;])\s+/)) {
      const refs = [...sentence.matchAll(/(?:điểm\s+([a-zđ])\s*,?\s*)?khoản\s+(\d+)/gi)].map((m) => ({
        point: m[1],
        clause: m[2],
      }));
      const named = [...sentence.matchAll(/Điều\s+(\d+)\b[^[\n]{0,80}?(\d+\/\d{4}\/[\wĐđ-]+)/g)].map((m) => ({
        article: m[1],
        number: m[2],
      }));
      pending.push(...refs);
      pendingNamed.push(...named);
      const ids = [...sentence.matchAll(/\[(S\d+)\]/g)].map((m) => m[1]);
      if (!ids.length) continue;
      for (const id of ids) {
        out[id] ||= { refs: [], named: [] };
        out[id].refs.push(...pending);
        out[id].named.push(...pendingNamed);
      }
      pending = [];
      pendingNamed = [];
    }
  }
  return out;
}

// the cited clauses of an article, each with its lead-in line; the cited point marked
function clauseText(text, refs) {
  const lines = text.split("\n");
  const clauses = new Map();
  for (const { clause, point } of refs) {
    const start = lines.findIndex((l) => l.startsWith(`${clause}. `));
    if (start < 0) continue;
    let end = lines.findIndex((l, i) => i > start && /^\d+\.\s/.test(l));
    if (end < 0) end = lines.length;
    const entry = clauses.get(clause) || { start, end, points: new Set() };
    if (point) entry.points.add(point.toLowerCase());
    clauses.set(clause, entry);
  }
  if (!clauses.size) return null;
  return [...clauses.values()]
    .sort((a, b) => a.start - b.start)
    .map(({ start, end, points }) =>
      lines
        .slice(start, end)
        .map((l) => {
          const p = /^([a-zđ])\)\s/.exec(l)?.[1];
          return p && points.has(p) ? `<mark>${esc(l)}</mark>` : esc(l);
        })
        .join("\n"),
    )
    .join("\n…\n");
}

function excerptOf(s, refs) {
  const text = s.text || "";
  const cited = refs?.length ? clauseText(text, refs) : null;
  if (cited) return { html: cited, label: "Khoản được dẫn" };
  if (text.length <= 1500 || !s.excerpt) return { html: esc(text.slice(0, 1500)) };
  return { html: esc(`… ${s.excerpt.slice(0, 1500)} …`) };
}

function sourceCard(id, s, { cited = null, score = false, refs = null } = {}) {
  const excerpt = excerptOf(s, refs);
  const kind = STATUS[s.status] || "pending";
  const changes = (s.changes || [])
    .map(
      (c) =>
        `<li>${esc(c.relation[0].toUpperCase() + c.relation.slice(1))} <b>${esc(c.number || c.document)}</b>${c.issued ? ` <span class="num">(${esc(c.issued)})</span>` : ""}</li>`,
    )
    .join("");
  const state = cited === null ? "" : cited ? " is-cited" : " is-uncited";
  const label = `<span class="source__id num">${esc(id)}</span>`;
  return `<article class="source${state}" id="src-${esc(id.replace("#", "r"))}" tabindex="-1">
    <div class="source__head">${label}<span class="source__ref">${esc(s.ref)}</span>
      <span class="stamp stamp--${kind}" title="Hiệu lực của cả văn bản, theo dữ liệu nguồn">${esc(s.status || "Chưa rõ")}</span>
      ${score ? `<span class="score num">điểm ${Number(s.score).toLocaleString("vi-VN", { minimumFractionDigits: 3, maximumFractionDigits: 3 })}</span>` : ""}</div>
    <p class="source__title">${esc(s.title)}</p>
    ${changes ? `<p class="source__scope">Hiệu lực và các thay đổi là của cả văn bản, theo dữ liệu nguồn:</p><ul class="source__changes">${changes}</ul>` : ""}
    ${excerpt.label ? `<p class="source__label">${excerpt.label}</p>` : ""}
    <div class="source__text">${excerpt.html}</div>
    <button class="source__more" type="button" aria-expanded="false">Xem thêm trích đoạn</button>
    ${s.issued ? `<p class="source__foot">Văn bản ban hành ngày <span class="num">${esc(s.issued)}</span></p>` : ""}
  </article>`;
}

function bindCards(root) {
  $$(".source", root).forEach((card) => {
    const text = $(".source__text", card);
    const btn = $(".source__more", card);
    if (!btn || btn.dataset.bound || card.closest("details:not([open])")) return; // folded away: nothing to measure yet
    btn.dataset.bound = 1;
    if (text.scrollHeight <= text.clientHeight + 4) {
      btn.remove();
      text.classList.add("is-open");
      return;
    }
    btn.addEventListener("click", () => {
      const open = text.classList.toggle("is-open");
      btn.setAttribute("aria-expanded", String(open));
      btn.textContent = open ? "Thu gọn" : "Xem thêm trích đoạn";
    });
  });
}

// an article the answer names in words ("Điều 7 Nghị định 168/2024/NĐ-CP") even without its [S#]
function named(answer, s) {
  const number = (s.document.match(/\d+\/\d{4}\/[\wĐđ-]+/) || [])[0];
  return !!number && answer.includes(number) && new RegExp(`Điều\\s+${s.article}(?!\\d)`).test(answer);
}

// the answer names an article for [S#] that is not the article behind S#
function mismatches(sources, info) {
  const out = {};
  for (const [id, { named }] of Object.entries(info)) {
    const s = sources[id];
    if (!s || !named.length) continue;
    if (!named.some((n) => n.article === s.article && s.document.includes(n.number))) out[id] = named[0];
  }
  return out;
}

// every receipt keeps the sources it was answered from; the side column shows one receipt's sources at a time
const RESULTS = {};
let shownNo = null, latestNo = null;
function showSourcesOf(no) {
  const r = RESULTS[no];
  if (!r) return;
  shownNo = no;
  renderSources(r.sources, r.cited, r.info, r.answer, r.wrong);
  litBy.ask = Object.entries(r.sources)
    .filter(([id]) => !r.cited.size || r.cited.has(id))
    .map(([, x]) => ({ id: x.doc_id, name: x.document }));
  wall?.light(litBy.ask);
  drawThreads();
}

function renderSources(sources, cited, info = {}, answer = "", wrong = {}) {
  const ids = Object.keys(sources);
  const rank = (id) => (cited.has(id) ? 0 : named(answer, sources[id]) ? 1 : 2);
  const order = [...ids].sort((a, b) => rank(a) - rank(b));
  const box = $("#sources");
  $("#sources-count").textContent = ids.length ? `(${ids.length})` : "";
  const card = (id) =>
    sourceCard(id, sources[id], { cited: cited.size ? cited.has(id) : null, refs: wrong[id] ? null : info[id]?.refs });
  const first = order.filter((id) => !cited.size || rank(id) < 2), rest = order.filter((id) => !first.includes(id));
  const others = rest.length
    ? `<details><summary>${rest.length} Điều khác đã tra, không dẫn trong câu trả lời</summary>${rest.map(card).join("")}</details>`
    : "";
  box.innerHTML = ids.length
    ? first.map(card).join("") + others
    : '<p class="empty">Không có Điều luật nào được dùng cho câu hỏi này.</p>';
  bindCards(box);
  $("details", box)?.addEventListener("toggle", (e) => bindCards(e.target));
}

// a citation in an older receipt brings back that receipt's sources before pointing at the card
function ownSources(a) {
  // citations in the process panel describe the newest answer
  const no = a.closest(".receipt")?.dataset.no ?? latestNo;
  if (no && no !== shownNo) showSourcesOf(no);
}
document.addEventListener("click", (e) => {
  const a = e.target.closest("[data-cite]");
  if (!a) return;
  e.preventDefault();
  ownSources(a);
  const card = $(`#src-${a.dataset.cite}`);
  if (!card) return;
  const fold = card.closest("details");
  if (fold) fold.open = true;
  card.scrollIntoView({
    block: "nearest",
    behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
  });
  card.focus({ preventScroll: true });
  card.classList.remove("is-flash");
  void card.offsetWidth;
  card.classList.add("is-flash");
  setTimeout(() => card.classList.remove("is-flash"), 1600);
});

// pointing at or focusing a citation marks its card, when that card belongs to the receipt shown beside it
function linkCard(a) {
  if (a) ownSources(a);
  const card = a ? $(`#src-${a.dataset.cite}`) : null;
  $$(".source.is-linked").forEach((c) => c !== card && c.classList.remove("is-linked"));
  card?.classList.add("is-linked");
  for (const p of threads.children) p.classList.toggle("is-on", !!a && p.dataset.thread === a.dataset.cite);
}
document.addEventListener("pointerover", (e) => linkCard(e.target.closest("[data-cite]")));
document.addEventListener("focusin", (e) => linkCard(e.target.closest("[data-cite]")));
document.addEventListener("focusout", () => linkCard(null));

// ------------------------------------------------------------------ process stages
const stageEl = (name) => $(`.stage[data-stage="${name}"]`);
function setStage(name, state, time) {
  const el = stageEl(name);
  el.dataset.state = state;
  if (time !== undefined) $(".stage__time", el).textContent = time === null ? "" : seconds(time);
}
const spent = { search: 0, validity: 0 };
function addTime(name, ms) {
  spent[name] += ms || 0;
  $(".stage__time", stageEl(name)).textContent = seconds(spent[name]);
}
function logStage(name, html) {
  $(".stage__log", stageEl(name)).insertAdjacentHTML("beforeend", `<li>${html}</li>`);
}
function resetProcess() {
  spent.search = 0;
  spent.validity = 0;
  $("#process").dataset.run = "1";
  for (const el of $$(".stage")) {
    el.dataset.state = "idle";
    $(".stage__time", el).textContent = "";
    $(".stage__log", el).innerHTML = "";
  }
  $("#metrics").hidden = true;
}

function describeTool(step) {
  const a = step.args || {};
  const found = (step.results || []).length;
  const ms = `<span class="ms num">${seconds(step.ms)}</span>`;
  if (step.name === "search_law") {
    const where = a.document ? ` trong ${esc(a.document)}` : "";
    return `<span class="verb">Tìm</span><span class="what">“${esc(a.query)}”${where} → <span class="num">${found}</span> Điều</span>${ms}`;
  }
  if (step.name === "get_article") {
    return `<span class="verb">Đọc</span><span class="what">Điều ${esc(a.article)} ${esc(a.document)}${found ? "" : ' <span class="warn">không tìm thấy</span>'}</span>${ms}`;
  }
  if (step.name === "document_status") {
    return `<span class="verb">Kiểm tra</span><span class="what">${esc(a.document)}</span>${ms}`;
  }
  return `<span class="verb">${esc(step.name)}</span><span class="what"></span>${ms}`;
}

// ------------------------------------------------------------------ ask
const form = $("#ask-form");
const box = $("#question");
const askBtn = $("#ask-btn");
let slipNo = 1;
let thread = [];
let busy = false;

function receiptHead(replay) {
  if (replay) {
    const day = replay.recorded.split("-").reverse().join("/");
    return `<p class="receipt__head">Phát lại lượt ghi ngày ${day}</p>`;
  }
  const now = new Date();
  const time = now.toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" });
  const date = now.toLocaleDateString("vi-VN");
  return `<p class="receipt__head">${time}, ngày ${date}</p>`;
}

// the events of a live answer, as the server streams them
async function* streamEvents(res) {
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    let cut;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const chunk = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      const event = /^event: (.+)$/m.exec(chunk)?.[1];
      const data = JSON.parse(/^data: (.*)$/m.exec(chunk)?.[1] || "null");
      if (event) yield { event, data };
    }
  }
}

// the events of the recorded run, at the gaps they arrived with
async function* replayEvents(rec) {
  let prev = 0;
  for (const e of rec.events) {
    await wait(reduced.matches ? 0 : e.t - prev);
    prev = e.t;
    yield e;
  }
}

function setBusy(on, replay = false) {
  busy = on;
  askBtn.setAttribute("aria-busy", String(on && !replay));
  askBtn.disabled = on;
  askBtn.querySelector("span").textContent = on && !replay ? "Đang xử lý…" : "Gửi câu hỏi";
  $("#new-btn").disabled = on;
  const rb = $("#replay-btn");
  rb.disabled = on;
  rb.setAttribute("aria-busy", String(on && replay));
  rb.querySelector("span").textContent = on && replay ? "Đang phát lại…" : "Xem lại một lượt đã ghi";
}

function showError(msg) {
  const err = $("#question-error");
  err.textContent = msg;
  err.hidden = !msg;
  box.setAttribute("aria-invalid", msg ? "true" : "false");
}

async function ask(question, replay = null) {
  if (busy) return;
  question = question.trim();
  if (!question) {
    showError("Hãy nhập nội dung câu hỏi.");
    box.focus();
    return;
  }
  showError("");
  $("#samples").hidden = true;
  $("#reading").hidden = false;
  setBusy(true, !!replay);
  resetProcess();
  const t0 = performance.now();
  const elapsed = () => performance.now() - t0;
  setStage("receive", "active");

  const no = slipNo++;
  const receipt = document.createElement("article");
  receipt.className = "receipt";
  receipt.dataset.no = String(no);
  if (replay) receipt.dataset.replay = "1";
  receipt.setAttribute("aria-busy", "true");
  receipt.innerHTML = `${receiptHead(replay)}<h3 class="receipt__q" tabindex="-1">${esc(question)}</h3>
    <div class="receipt__a"><p class="receipt__pending"><span>Đang tiếp nhận câu hỏi…</span></p></div>`;
  $("#receipts").prepend(receipt);
  litBy.ask = [];
  wall?.light([]);
  shownNo = null;
  $("#sources").innerHTML = "";
  $("#sources-count").textContent = "";
  drawThreads();
  // keep the pieces in view while the search lights them, with the answer right under the wall
  const above = innerHeight * (innerWidth > 1000 ? 0.46 : 0.3);
  scrollTo({ top: $("#main").getBoundingClientRect().top + scrollY - above, behavior: reduced.matches ? "auto" : "smooth" });
  const label = $(".receipt__pending span", receipt);
  const pending = () => ({
    set textContent(t) {
      label.textContent = replay ? `Phát lại: ${t.charAt(0).toLowerCase()}${t.slice(1)}` : t;
    },
  });
  $("#process-tag").hidden = !replay;
  if (replay) {
    pending().textContent = "Tiếp nhận câu hỏi…";
    $(".receipt__q", receipt).focus({ preventScroll: true });
  }
  let received = false;
  let searched = false;
  // a sleeping server takes about half a minute to start; say so instead of looking stuck
  const coldStart = replay
    ? null
    : setTimeout(() => {
        if (!received) pending().textContent = "Máy chủ đang khởi động, lần đầu mất khoảng 30 giây…";
      }, COLD_START_MS);
  const markReceived = () => {
    if (received) return;
    received = true;
    clearTimeout(coldStart);
    setStage("receive", "done");
    logStage(
      "receive",
      '<span class="verb">Hợp lệ</span><span class="what">Câu hỏi được chuyển cho agent</span><span></span>',
    );
  };

  let events;
  if (replay) {
    events = replayEvents(replay);
  } else {
    let res;
    try {
      res = await fetch(URLS.ask, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history: thread.slice(-6) }),
      });
    } catch {
      return fail(receipt, "Không kết nối được tới máy chủ. Kiểm tra mạng rồi gửi lại.");
    }
    if (res.status === 429) {
      const body = await res.json().catch(() => ({}));
      setStage("receive", "warn", elapsed());
      return fail(receipt, body.message || "Bạn đã hỏi quá nhiều trong thời gian ngắn. Hãy thử lại sau.");
    }
    if (!res.ok || !res.body) {
      return fail(receipt, "Máy chủ không xử lý được câu hỏi. Hãy thử lại sau ít phút.");
    }
    events = streamEvents(res);
  }

  try {
  for await (const { event, data } of events) {
    if (event === "received") {
      markReceived();
      setStage("search", "active");
      pending().textContent = "Agent đang chọn cách tra cứu…";
    } else if (event === "step") {
      markReceived();
      if (data.type === "llm") {
        if (data.tool_calls) {
          addTime("search", data.ms);
          pending().textContent = "Agent đang tra cứu văn bản…";
        } else {
          if (searched) setStage("search", "done");
          setStage("answer", "active", data.ms);
          pending().textContent = "Đang kiểm tra trích dẫn…";
        }
      } else if (data.type === "tool") {
        const stage = data.name === "document_status" ? "validity" : "search";
        if (stage === "validity") setStage("validity", "active");
        else searched = true;
        addTime(stage, data.ms);
        const found = (data.results ?? []).map((ref) => ({ name: String(ref).replace(/^Điều\s+\S+\s+/, "") }));
        litBy.ask.push(...found);
        wall?.light(found, true);
        logStage(stage, describeTool(data));
      }
    } else if (event === "result") {
      finish(receipt, question, data, replay ? data.latency_ms : elapsed());
    } else if (event === "error") {
      fail(receipt, data.message);
    }
  }
  } catch {
    return fail(receipt, "Kết nối với máy chủ bị gián đoạn hoặc dữ liệu trả về không đọc được. Hãy gửi lại câu hỏi.");
  }
  if (receipt.hasAttribute("aria-busy")) return fail(receipt, "Máy chủ ngắt kết nối trước khi trả lời. Hãy gửi lại câu hỏi.");
  setBusy(false);
  return !receipt.classList.contains("receipt--error");
}

function finish(receipt, question, r, ms) {
  const info = citedClauses(r.answer);
  const wrong = mismatches(r.sources, info);
  const blocked = r.flags.some((f) => f.startsWith("input_blocked"));
  if (blocked) {
    setStage("receive", "warn", ms);
    ["search", "validity", "answer"].forEach((s) => setStage(s, "skipped", null));
  } else {
    if (stageEl("receive").dataset.state !== "done") setStage("receive", "done");
    setStage("search", $(".stage__log", stageEl("search")).children.length ? "done" : "skipped");
    // validity: summarise the status of every article used
    const counts = {};
    Object.values(r.sources).forEach((s) => (counts[s.status] = (counts[s.status] || 0) + 1));
    const changed = Object.values(r.sources).filter((s) => (s.changes || []).length).length;
    Object.entries(counts).forEach(([status, n]) =>
      logStage(
        "validity",
        `<span class="verb verb--plain">${esc(status)}</span><span class="what"><span class="num">${n}</span> Điều thuộc văn bản có trạng thái này</span><span></span>`,
      ),
    );
    if (changed)
      logStage(
        "validity",
        `<span class="verb warn">Đã thay đổi</span><span class="what"><span class="num">${changed}</span> Điều thuộc văn bản đã được sửa đổi, thay thế hoặc bãi bỏ một phần</span><span></span>`,
      );
    const checked = $(".stage__log", stageEl("validity")).children.length > Object.keys(counts).length + (changed ? 1 : 0);
    if (Object.keys(counts).length && !checked)
      logStage(
        "validity",
        '<span class="verb verb--plain">Nguồn</span><span class="what">Tóm tắt từ trạng thái hiệu lực đi kèm kết quả tra cứu; lượt này agent không gọi công cụ kiểm tra hiệu lực riêng</span><span></span>',
      );
    setStage("validity", !Object.keys(counts).length ? "skipped" : checked ? "done" : "summary");
    const cited = r.citations?.cited || [];
    const warn = r.flags.length > 0 || Object.keys(wrong).length > 0;
    logStage(
      "answer",
      cited.length
        ? `<span class="verb">Dẫn</span><span class="what">${cited.map((c) => `<a class="cite num" href="#src-${c}" data-cite="${c}">${c}</a>`).join(" ")}, mọi mã đều có trong kết quả tra cứu</span><span></span>`
        : '<span class="verb warn">Không dẫn</span><span class="what">Câu trả lời không dẫn căn cứ</span><span></span>',
    );
    for (const [id, n] of Object.entries(wrong))
      logStage(
        "answer",
        `<span class="verb warn">Lệch mã</span><span class="what">${esc(id)} là ${esc(r.sources[id].ref)}, không phải Điều ${esc(n.article)} ${esc(n.number)}</span><span></span>`,
      );
    setStage("answer", warn ? "warn" : "done");
  }

  const flags = r.flags.map((f) => FLAG_TEXT[f.split(":")[0]]).filter(Boolean);
  for (const [id, n] of Object.entries(wrong)) {
    flags.push(
      `Câu trả lời ghi Điều ${n.article} ${n.number} nhưng gắn mã ${id}, là ${r.sources[id].ref}. Hãy đối chiếu đúng văn bản trước khi dùng.`,
    );
  }
  receipt.removeAttribute("aria-busy");
  const body = $(".receipt__a", receipt);
  body.innerHTML = renderAnswer(r.answer || "Không có câu trả lời.");
  const disclaimer = $(".disclaimer", body);
  const grounds = (r.citations?.cited || []).filter((id) => r.sources[id]);
  if (grounds.length)
    receipt.insertAdjacentHTML(
      "beforeend",
      `<div class="receipt__grounds"><h4 class="grounds__title">Căn cứ đã dẫn</h4><ul class="grounds">${grounds
        .map((id) => {
          const s = r.sources[id];
          const n = new Set((s.changes || []).map((c) => c.number || c.document)).size;
          // the status in the data is the containing document's, not the article's: say so on the receipt
          return `<li><a class="cite num" href="#src-${esc(id)}" data-cite="${esc(id)}">${esc(id)}</a><span class="grounds__ref">${esc(s.ref)}<small>Trạng thái hiệu lực ghi kèm là của cả văn bản${n ? `; ${n} văn bản khác đã sửa đổi, thay thế hoặc bãi bỏ một phần văn bản này` : ""}</small></span><span class="stamp stamp--${STATUS[s.status] || "pending"}" title="Hiệu lực của cả văn bản, theo dữ liệu nguồn">${esc(s.status || "Chưa rõ")}</span></li>`;
        })
        .join("")}</ul></div>`,
    );
  if (flags.length)
    receipt.insertAdjacentHTML(
      "beforeend",
      `<div class="receipt__flags" role="note">${flags.map(esc).join("<br>")}</div>`,
    );
  if (disclaimer) {
    disclaimer.classList.add("receipt__foot");
    receipt.append(disclaimer);
  }

  const m = $("#metrics");
  m.hidden = false;
  $('[data-metric="latency"]', m).textContent = seconds(r.latency_ms);
  $("#latency-label").textContent = "Xử lý trên máy chủ";
  $('[data-metric="calls"]', m).textContent = nf.format(r.usage.llm_calls || 0);
  $('[data-metric="tokens"]', m).textContent =
    `${nf.format(r.usage.prompt_tokens || 0)} / ${nf.format(r.usage.completion_tokens || 0)}`;

  latestNo = receipt.dataset.no;
  RESULTS[receipt.dataset.no] = { sources: r.sources, cited: new Set(r.citations?.cited || []), info, answer: r.answer || "", wrong };
  showSourcesOf(receipt.dataset.no);
  if (!receipt.dataset.replay) thread.push({ role: "user", content: question }, { role: "assistant", content: r.answer || "" });
  $("#new-btn").hidden = false;
}

function fail(receipt, message) {
  receipt.classList.add("receipt--error");
  receipt.removeAttribute("aria-busy");
  $(".receipt__a", receipt).innerHTML = `<p>${esc(message)}</p>`;
  for (const el of $$(".stage")) if (el.dataset.state === "active") el.dataset.state = "warn";
  setBusy(false);
  $("#samples").hidden = false;
  return false;
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = box.value;
  ask(q).then((ok) => {
    if (ok) box.value = "";
  });
});
box.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    form.requestSubmit();
  }
});
box.addEventListener("input", () => {
  if (box.value.trim()) showError("");
});
$("#samples").addEventListener("click", (e) => {
  const b = e.target.closest("[data-sample]");
  if (!b) return;
  box.value = b.dataset.sample;
  form.requestSubmit();
});
let REPLAY = null;
$("#replay-btn").addEventListener("click", async () => {
  if (busy) return;
  try {
    REPLAY ||= await (await fetch(REPLAY_URL)).json();
  } catch {
    showError("Không tải được lượt ghi. Hãy tải lại trang.");
    return;
  }
  ask(REPLAY.question, REPLAY);
});
$("#new-btn").addEventListener("click", () => {
  thread = [];
  for (const k of Object.keys(RESULTS)) delete RESULTS[k];
  shownNo = latestNo = null;
  $("#process-tag").hidden = true;
  $("#receipts").innerHTML = "";
  resetProcess();
  delete $("#process").dataset.run;
  $("#sources").innerHTML = "";
  $("#reading").hidden = true;
  litBy.ask = [];
  wall?.light([]);
  drawThreads();
  $("#sources-count").textContent = "";
  $("#new-btn").hidden = true;
  $("#samples").hidden = false;
  box.focus();
});

// ------------------------------------------------------------------ lookup
$("#search-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("#q").value.trim();
  const out = $("#search-results");
  const timing = $("#search-timing");
  if (!q) {
    $("#q").focus();
    timing.textContent = "Hãy nhập nội dung cần tìm.";
    return;
  }
  const btn = $("#search-btn");
  const rerank = $("#rerank").checked;
  btn.setAttribute("aria-busy", "true");
  btn.disabled = true;
  btn.querySelector("span").textContent = rerank ? "Đang tìm và xếp hạng lại…" : "Đang tìm…";
  const coldStart = setTimeout(() => {
    timing.textContent = "Máy chủ đang khởi động, lần đầu mất khoảng 30 giây…";
  }, COLD_START_MS);
  timing.textContent = "";
  try {
    const params = new URLSearchParams({ q, document: $("#doc").value.trim(), rerank: String(rerank) });
    const data = await (await fetch(`${URLS.search}?${params}`)).json();
    if (data.error === "document_not_found") {
      out.innerHTML =
        '<p class="empty">Không tìm thấy văn bản khớp với tên hay số hiệu đã nhập. Hãy thử “Bộ luật Lao động” hoặc “168/2024/NĐ-CP”.</p>';
    } else if (!data.results.length) {
      out.innerHTML = '<p class="empty">Không có Điều nào phù hợp. Hãy diễn đạt lại bằng từ ngữ của văn bản luật.</p>';
    } else {
      out.innerHTML = data.results.map((s, i) => sourceCard(`#${i + 1}`, s, { score: true })).join("");
      bindCards(out);
      litBy.search = data.results.map((x) => ({ id: x.doc_id, name: x.document }));
      wall?.light(litBy.search);
      const names = {
        embed: "mã hoá câu hỏi",
        dense: "tìm vector",
        bm25: "BM25",
        fuse: "gộp RRF",
        rerank: "xếp hạng lại",
        total: "tổng",
      };
      const parts = Object.entries(data.timing).map(
        ([k, v]) => `${names[k.replace("_ms", "")] || k} ${nf.format(Math.round(v))} ms`,
      );
      timing.textContent = `${data.results.length} Điều · ${parts.join(" · ")}`;
    }
  } catch {
    out.innerHTML = '<p class="empty">Không kết nối được tới máy chủ. Hãy thử lại.</p>';
  } finally {
    clearTimeout(coldStart);
    if (timing.textContent.startsWith("Máy chủ đang khởi động")) timing.textContent = "";
    btn.removeAttribute("aria-busy");
    btn.disabled = false;
    btn.querySelector("span").textContent = "Tìm điều luật";
  }
});

// ------------------------------------------------------------------ copy MCP config
$("#copy-mcp").addEventListener("click", async (e) => {
  const btn = e.currentTarget;
  try {
    await navigator.clipboard.writeText($("#mcp-config").textContent);
    btn.textContent = "Đã sao chép";
  } catch {
    btn.textContent = "Hãy chọn và sao chép thủ công";
  }
  setTimeout(() => (btn.textContent = "Sao chép"), 2000);
});

// wake the server when a visitor starts to use a form, not when the page opens: bots and link previews cost nothing
let woken = !STATIC;
function wake() {
  if (woken) return;
  woken = true;
  fetch(URLS.health).catch(() => (woken = false));
}
for (const el of [box, $("#q"), $("#doc")]) {
  el.addEventListener("focus", wake);
  el.addEventListener("input", wake);
}
$("#samples").addEventListener("pointerover", wake, { once: true });

loadMeta();
loadWall();
showTab(location.hash.slice(1));
