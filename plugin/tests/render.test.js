// Render tests for the plugin's result lists, without Obsidian.
//
// `similarity` is a cosine; rows the server found by full text (retrieved_by
// includes "fts") or through the link graph score low on it by design. These
// tests pin what the side panel, the Related panel and the chat context picker
// show for such rows, and that vector-only rows group exactly as before.
//
//   node --test plugin/tests/
//
// MAIN_JS=<path> runs the same tests against another copy of main.js (used to
// show the tests fail on the previous version).

const test = require("node:test");
const assert = require("node:assert/strict");
const Module = require("node:module");
const fs = require("node:fs");
const path = require("node:path");

// --- a tiny stand-in for Obsidian's DOM helpers ---------------------------------
class El {
  constructor(tag = "div", opts = {}) {
    this.tag = tag;
    this.cls = opts.cls || "";
    this.text = opts.text || "";
    this.attr = opts.attr || {};
    this.children = [];
    this.style = {};
    this.checked = false;
  }
  _add(tag, opts) { const c = new El(tag, opts || {}); this.children.push(c); return c; }
  createDiv(opts) { return this._add("div", opts); }
  createSpan(opts) { return this._add("span", opts); }
  createEl(tag, opts) { return this._add(tag, opts); }
  empty() { this.children = []; this.text = ""; }
  setText(s) { this.text = s; }
  addEventListener() {}
  all() { return [this, ...this.children.flatMap((c) => c.all())]; }
  find(cls) { return this.all().filter((e) => e.cls.split(" ").includes(cls)); }
}

class Base { constructor() {} }
const obsidianStub = {
  Plugin: Base, ItemView: Base, WorkspaceLeaf: Base, Setting: Base, PluginSettingTab: Base,
  Modal: Base, MarkdownRenderer: { render: async () => {} },
  requestUrl: async () => ({ json: globalThis.__fixture }),
};

function loadMain() {
  const file = path.resolve(process.env.MAIN_JS || path.join(__dirname, "..", "main.js"));
  let src = fs.readFileSync(file, "utf8");
  if (!src.includes("module.exports._internals")) {
    // An older main.js exported only the plugin class; reach the views the same way.
    src += "\nmodule.exports._internals = { VaultSearchView, VaultContextView, VaultChatView };\n";
  }
  const m = new Module(file, module);
  m.filename = file;
  m.paths = Module._nodeModulePaths(path.dirname(file));
  const origLoad = Module._load;
  Module._load = (req, parent, isMain) => (req === "obsidian" ? obsidianStub : origLoad(req, parent, isMain));
  try { m._compile(src, file); } finally { Module._load = origLoad; }
  return m.exports._internals;
}

const I = loadMain();

// --- fixture: the shape /api/search and /api/similar return ---------------------
const VEC_HIGH = { note: "Close", file: "a/Close.md", section: "", folder: "a", similarity: 0.82, retrieved_by: ["vector"], vector_rank: 1 };
const VEC_MID = { note: "Middle", file: "a/Middle.md", section: "", folder: "a", similarity: 0.61, retrieved_by: ["vector"], vector_rank: 2 };
const VEC_LOW = { note: "Far", file: "a/Far.md", section: "", folder: "a", similarity: 0.31, retrieved_by: ["vector"], vector_rank: 3 };
const FTS_ONLY = { note: "Dantrolene dosing", file: "a/D.md", section: "Dose", folder: "a", similarity: 0.21, retrieved_by: ["fts"], fts_rank: 1 };
const BOTH_LOW = { note: "Both low", file: "a/B.md", section: "", folder: "a", similarity: 0.45, retrieved_by: ["vector", "fts"], vector_rank: 9, fts_rank: 2 };
const OLD_SERVER = { note: "Old", file: "a/Old.md", section: "", folder: "a", similarity: 0.3 };  // no retrieved_by
const GRAPH_LOW = { note: "Linked", file: "a/L.md", section: "", folder: "a", similarity: 0.24, retrieved_by: ["graph"], graph_rank: 1 };
const GRAPH_EMPTY = { note: "Attachment", file: "a/x.pdf", section: "", folder: "a", similarity: 0.0, retrieved_by: ["graph"], graph_rank: 2 };

function renderInto(View, results) {
  const view = Object.create(View.prototype);
  view.resultsEl = new El();
  view.showStatus = (msg) => view.resultsEl.createDiv({ cls: "vault-search-status", text: msg });
  view.renderResults(results);
  return view.resultsEl;
}

function shown(root) {
  // [heading, [note, badge|""]...] in display order
  const out = [];
  for (const c of root.children) {
    if (c.cls === "vault-search-group-heading") out.push(c.text);
    else if (c.cls === "vault-search-status") out.push("STATUS: " + c.text);
    else if (c.cls === "vault-search-result") {
      const name = c.find("vault-search-note-name")[0].text;
      const badge = (c.find("vault-search-badge")[0] || {}).text || "";
      out.push(badge ? `${name} [${badge}]` : name);
    }
  }
  return out;
}

for (const [label, viewName] of [["side panel", "VaultSearchView"], ["Related panel", "VaultContextView"]]) {
  test(`${label}: a full-text hit below 0.5 is shown and marked as full text`, () => {
    const out = shown(renderInto(I[viewName], [VEC_HIGH, FTS_ONLY, VEC_LOW]));
    assert.ok(out.includes("Dantrolene dosing [full text]"), JSON.stringify(out));
    assert.ok(out.some((s) => s.startsWith("Full-text matches (1)")), JSON.stringify(out));
    assert.ok(!out.includes("Far"), "a vector row below 0.5 stays hidden");
  });

  test(`${label}: a row both legs found keeps the exemption`, () => {
    const out = shown(renderInto(I[viewName], [BOTH_LOW]));
    assert.deepEqual(out, ["Full-text matches (1)", "Both low [full text]"]);
  });

  test(`${label}: vector-only rows group exactly as before`, () => {
    const out = shown(renderInto(I[viewName], [VEC_HIGH, VEC_MID, VEC_LOW, OLD_SERVER]));
    assert.deepEqual(out, ["Primary matches (1)", "Close", "Other matches (1)", "Middle"]);
    const none = shown(renderInto(I[viewName], [VEC_LOW, OLD_SERVER]));
    assert.deepEqual(none, ["STATUS: No results with similarity ≥ 0.50"]);
  });
}

test("Related panel: a linked note with content is shown in its own group; an empty one is not", () => {
  const out = shown(renderInto(I.VaultContextView, [VEC_HIGH, GRAPH_LOW, GRAPH_EMPTY]));
  assert.deepEqual(out, ["Primary matches (1)", "Close", "Linked notes (1)", "Linked [link]"]);
  const empty = shown(renderInto(I.VaultContextView, [GRAPH_EMPTY]));
  assert.deepEqual(empty, ["STATUS: No results with similarity ≥ 0.50"]);
});

test("chat context picker lists the full-text hit, unticked, with its badge", async () => {
  const view = Object.create(I.VaultChatView.prototype);
  view.chatInput = { value: "dantrolene dose" };
  view.contextPickerEl = new El();
  view.selectedNotes = new Map();
  view.plugin = { settings: { apiUrl: "http://x", apiKey: "" } };
  view.addSystemMessage = () => {};
  globalThis.__fixture = { results: [VEC_HIGH, VEC_MID, VEC_LOW, FTS_ONLY, OLD_SERVER] };
  await view.searchContext();
  const names = view.contextPickerEl.find("vault-chat-picker-name").map((e) => e.text);
  assert.deepEqual(names, ["Close", "Middle", "Dantrolene dosing"]);
  assert.equal(view.selectedNotes.get("Close").selected, true);
  assert.equal(view.selectedNotes.get("Middle").selected, false);
  assert.equal(view.selectedNotes.get("Dantrolene dosing").selected, false);
  const rows = view.contextPickerEl.find("vault-chat-picker-row");
  const ftsRow = rows.find((r) => r.find("vault-chat-picker-name")[0].text === "Dantrolene dosing");
  assert.equal(ftsRow.find("vault-search-badge")[0].text, "full text");
});

// --- "Re-index current note" status line ----------------------------------------
async function reindexWith(reply) {
  const view = Object.create(I.VaultContextView.prototype);
  view.app = { workspace: { getActiveFile: () => ({ path: "a/Close.md", basename: "Close" }) } };
  view.plugin = { settings: { apiUrl: "http://x", apiKey: "" } };
  view.reindexBtn = { disabled: false };
  const status = [];
  view.updateStatus = (text, state = "done") => status.push([text, state]);
  let refreshes = 0;
  view.fetchAndRender = () => { refreshes += 1; };
  const { requestUrl } = obsidianStub;
  const { setTimeout: realSetTimeout } = globalThis;
  obsidianStub.requestUrl = reply;
  globalThis.setTimeout = (fn) => fn();
  try {
    // main.js destructures requestUrl when it loads, so load it again with this reply.
    const View = loadMain().VaultContextView;
    await View.prototype.reindexCurrentNote.call(view);
  } finally {
    obsidianStub.requestUrl = requestUrl;
    globalThis.setTimeout = realSetTimeout;
  }
  return { last: status.at(-1), refreshes, disabled: view.reindexBtn.disabled };
}

test("re-index answered queued: says it has started, no chunk count, message stays", async () => {
  const out = await reindexWith(async () => ({ json: { status: "queued", note: "Close" } }));
  assert.deepEqual(out, {
    last: ["Update started; the note will be searchable a bit later", "done"],
    refreshes: 0,
    disabled: false,
  });
  assert.equal(I.I18N["zh-TW"].indexQueued, "已開始更新，稍後才搜得到");
});

test("re-index answered ok: reports the chunk count and refreshes, as before", async () => {
  const out = await reindexWith(async () => ({ json: { status: "ok", note: "Close", chunks: 3 } }));
  assert.deepEqual(out, { last: ["Indexed: Close (3 chunks)", "done"], refreshes: 1, disabled: false });
});

test("re-index failed: the error is shown", async () => {
  const out = await reindexWith(async () => { throw new Error("Request failed, status 500"); });
  assert.deepEqual(out, {
    last: ["Index failed: Request failed, status 500", "error"],
    refreshes: 0,
    disabled: false,
  });
});
