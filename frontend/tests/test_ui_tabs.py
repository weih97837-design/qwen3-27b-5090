"""The status page's 對話 tab (frontend/ui/index.html) and the chat page's memory and clearing (frontend/ui/chat.html).

The node runs execute the real code between the markers in the pages: the pure tab choice (tab-select), and the drafts
and clear actions (memory) against a fake localStorage, with the page's own save and load helpers around them."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

UI = Path(__file__).resolve().parents[1] / "ui"
INDEX = (UI / "index.html").read_text(encoding="utf-8")
CHAT = (UI / "chat.html").read_text(encoding="utf-8")
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def between(text, begin, end):
    m = re.search(re.escape(begin) + r"(.*?)" + re.escape(end), text, re.S)
    assert m, begin
    return m.group(1)


# ------------------------------------------------------------ status page: static

def test_tablist_has_the_two_tabs():
    tl = re.search(r'<div class="tablist" role="tablist"[^>]*>(.*?)</div>', INDEX, re.S).group(1)
    tabs = re.findall(r'<button\b[^>]*role="tab"[^>]*>(.*?)</button>', tl, re.S)
    assert [t.strip() for t in tabs] == ["監控", "對話"]
    assert 'aria-selected="true"' in tl and 'aria-selected="false"' in tl


def test_chat_iframe_is_lazy_and_keeps_its_data_src():
    frame = re.search(r'<iframe\b[^>]*id="chat-frame"[^>]*>', INDEX).group(0)
    assert 'data-src="/chat?embed=1"' in frame
    assert not re.search(r"\ssrc\s*=", frame)  # no src in the static HTML: set on the first open only


def test_cards_are_in_the_monitor_panel():
    assert INDEX.index('id="tab-monitor"') < INDEX.index('id="launch"') < INDEX.index('id="tab-chat"')


def test_storage_key_and_hash_names():
    assert '"q27.ui.tab"' in INDEX
    assert '"#" + name' in INDEX  # the hash is #monitor or #chat
    assert "history.replaceState" in INDEX
    assert 'TABS = ["monitor", "chat"]' in INDEX


def test_theme_follows_the_browser_in_both_pages():
    # Neither page has a manual switch: the iframe's own prefers-color-scheme rules match the parent's.
    for page in (INDEX, CHAT):
        assert "prefers-color-scheme: dark" in page
    assert 'data-theme="dark"' not in between(INDEX, "<script>", "</script>")  # the script sets no theme


def test_clear_button_posts_to_the_frame_with_the_origin():
    assert 'id="chat-clear"' in INDEX
    assert 'postMessage({ type: "clear", scope: "conversation" }, location.origin)' in INDEX


# ------------------------------------------------------------ status page: node

def run_node(tmp_path, name, code):
    f = tmp_path / name
    f.write_text(code, encoding="utf-8")
    r = subprocess.run([NODE, str(f)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[:1500]
    return json.loads(r.stdout)


@needs_node
def test_tab_choice(tmp_path):
    block = between(INDEX, "/* tab-select:begin */", "/* tab-select:end */")
    code = block + """
const out = {};
out.hashBeatsStorage = chooseTab("#chat", "monitor");
out.hashMonitor = chooseTab("#monitor", "chat");
out.storageBeatsDefault = chooseTab("", "chat");
out.default = chooseTab("", "monitor");
out.noneDefault = chooseTab("", null);
out.invalidHashFallsToStorage = chooseTab("#bogus", "chat");
out.invalidBothMonitor = chooseTab("#bogus", "nope");
out.hashWithoutSign = chooseTab("chat", "monitor");
globalThis.localStorage = { getItem() { throw new Error("denied"); }, setItem() { throw new Error("quota"); } };
out.storageThrowingRead = storedTab();
let threw = false;
try { rememberTab("chat"); } catch (e) { threw = true; }
out.storageThrowingWriteSurvived = !threw;
globalThis.localStorage = { getItem: () => "chat", setItem() {} };
out.storedRead = storedTab();
console.log(JSON.stringify(out));
"""
    got = run_node(tmp_path, "tabs.js", code)
    assert got == {
        "hashBeatsStorage": "chat", "hashMonitor": "monitor", "storageBeatsDefault": "chat", "default": "monitor",
        "noneDefault": "monitor", "invalidHashFallsToStorage": "chat", "invalidBothMonitor": "monitor",
        "hashWithoutSign": "chat", "storageThrowingRead": None, "storageThrowingWriteSurvived": True,
        "storedRead": "chat",
    }


# ------------------------------------------------------------ chat page: static

def test_embed_mode_and_its_hidden_parts():
    assert 'get("embed") === "1"' in CHAT
    assert ".embed header h1, .embed #stats { display: none; }" in CHAT
    assert 'classList.add("embed")' in CHAT


def test_memory_keys_and_draft_handling():
    assert 'const DRAFT = KEY + ".d.";' in CHAT
    assert 'CURRENT = KEY + ".current"' in CHAT  # the last-opened conversation id (restored on load)
    assert 'PREF = "q27chat.prefs"' in CHAT  # the model settings (restored on load)
    assert "setTimeout(flushDraft, 300)" in CHAT
    assert 'window.addEventListener("pagehide", flushDraft);' in CHAT


def test_clear_buttons_and_message_handler_are_static():
    assert 'id="clearconv"' in CHAT and "清除這個對話的所有訊息" in CHAT
    assert '$("clear").onclick = () => clearAll();' in CHAT
    assert '$("clearconv").onclick = () => clearConversation();' in CHAT
    handler = between(CHAT, 'window.addEventListener("message", (e) => {', "});")
    assert "e.origin !== location.origin" in handler
    assert 'e.data.type !== "clear" || e.data.scope !== "conversation"' in handler
    assert "clearConversation();" in handler  # the same function as the button


# ------------------------------------------------------------ chat page: node

RUNNER = r"""
const vm = require("vm"), fs = require("fs");
const code = fs.readFileSync(process.argv[2], "utf8");

// A page context with a fake localStorage: the stored keys are its own enumerable properties.
function fresh(opts) {
  const log = [], ls = {};
  Object.defineProperties(ls, {
    getItem: { value(k) { if (opts.throws) throw new Error("denied"); return Object.prototype.hasOwnProperty.call(ls, k) ? ls[k] : null; } },
    setItem: { value(k, v) { if (opts.throws) throw new Error("quota"); log.push("set " + k); ls[k] = String(v); } },
    removeItem: { value(k) { if (opts.throws) throw new Error("denied"); log.push("remove " + k); delete ls[k]; } },
  });
  const sb = { localStorage: ls, location: { pathname: "/chat", search: "", origin: "http://h" }, URLSearchParams, JSON,
    Object, Array, Map, String, Date, Math, setTimeout, clearTimeout, asked: [], log,
    confirm(msg) { sb.asked.push(msg); return opts.answer; } };
  vm.createContext(sb);
  vm.runInContext(code, sb);
  return sb;
}
const ev = (sb, expr) => JSON.parse(vm.runInContext("JSON.stringify(" + expr + ")", sb));
const SEED = `
  store.convs = [
    { id: "a", title: "A", created: 1, updated: 2, messages: [{ role: "user", content: "hi" }] },
    { id: "b", title: "B", created: 1, updated: 1, messages: [{ role: "user", content: "yo" }] }];
  for (const c of store.convs) setItem(CONV + c.id, JSON.stringify(c));
  setItem(PREF, JSON.stringify({ temp: "0.5" }));
  store.current = "a"; setCurrent("a");
  draftId = "a"; input.value = "unsent"; setItem(DRAFT + "a", JSON.stringify("unsent"));
  setItem(DRAFT + "b", JSON.stringify("b draft")); setItem("q27.ui.tab", "chat");
  busy = { ctrl: { abort() { log.push("abort"); } }, conv: store.convs[0] };
  log.length = 0;
`;
const snap = (sb) => JSON.stringify(Object.keys(sb.localStorage).sort().map((k) => [k, sb.localStorage[k]]));
const out = {};

// 1. confirm declined: nothing changes, the reply keeps streaming
{
  const sb = fresh({ answer: false }); vm.runInContext(SEED, sb);
  const before = snap(sb);
  out.declinedConvReturn = ev(sb, "clearConversation()");
  out.declinedConvStorageSame = snap(sb) === before;
  out.declinedConvMessages = ev(sb, "store.convs.find((c) => c.id === 'a').messages.length");
  out.declinedConvBusyKept = ev(sb, "busy !== null");
  out.declinedConvAborts = sb.log.filter((x) => x === "abort").length;
  out.declinedAllReturn = ev(sb, "clearAll()");
  out.declinedAllStorageSame = snap(sb) === before;
  out.asked = sb.asked;
}
// 2. confirm accepted with a reply streaming: aborted before anything is written; the entry stays, empty
{
  const sb = fresh({ answer: true }); vm.runInContext(SEED, sb);
  out.clearConvReturn = ev(sb, "clearConversation()");
  out.clearConvFirstEvent = sb.log[0];
  out.clearConvKeys = ev(sb, "Object.keys(localStorage).filter((k) => k.startsWith(CONV)).sort()");
  out.clearConvEntry = ev(sb, "JSON.parse(localStorage.getItem(CONV + 'a'))");
  out.clearConvDraftA = ev(sb, "localStorage.getItem(DRAFT + 'a')");
  out.clearConvDraftB = ev(sb, "localStorage.getItem(DRAFT + 'b')");
  out.clearConvPrefsKept = ev(sb, "localStorage.getItem(PREF)");
  out.clearConvCurrent = ev(sb, "localStorage.getItem(CURRENT)");
  out.clearConvBusy = ev(sb, "busy");
  out.clearConvInput = ev(sb, "input.value");
  out.clearConvTabKept = ev(sb, "localStorage.getItem('q27.ui.tab')");
}
// 3. clear all, confirm accepted: every conversation, draft and the last key go; one empty conversation starts
{
  const sb = fresh({ answer: true }); vm.runInContext(SEED, sb);
  out.clearAllReturn = ev(sb, "clearAll()");
  out.clearAllConvCount = ev(sb, "Object.keys(localStorage).filter((k) => k.startsWith(CONV)).length");
  out.clearAllDrafts = ev(sb, "Object.keys(localStorage).filter((k) => k.startsWith(DRAFT))");
  out.clearAllCurrentMatches = ev(sb, "JSON.parse(localStorage.getItem(CURRENT)) === store.current && store.convs.length");
  out.clearAllFirstMessages = ev(sb, "store.convs[0].messages.length");
  out.clearAllPrefsKept = ev(sb, "localStorage.getItem(PREF)");
  out.clearAllTabKept = ev(sb, "localStorage.getItem('q27.ui.tab')");
  out.clearAllAbortFirst = sb.log[0];
}
// 4. storage throwing from the start: the page carries on
{
  const sb = fresh({ answer: true, throws: true });
  let err = null;
  try {
    vm.runInContext("store.convs = [{ id: 'a', title: 'A', created: 1, updated: 1, messages: [{ role: 'user', content: 'x' }] }]; store.current = 'a'; busy = null; input.value = 'z';", sb);
    vm.runInContext("clearConversation(); clearAll(); scheduleDraft(); flushDraft(); dropDraft('a'); syncDraft();", sb);
  } catch (e) { err = String(e); }
  out.throwingErr = err;
  out.throwingStillOpen = ev(sb, "store.convs.length");
}
// 5. the draft: saved 300 ms after the last keystroke, and kept when another conversation is shown
(async () => {
  const sb = fresh({ answer: true }); vm.runInContext(SEED, sb);
  vm.runInContext("input.value = 'typed'; scheduleDraft();", sb);
  out.draftNotYet = ev(sb, "localStorage.getItem(DRAFT + 'a')");
  await new Promise((r) => setTimeout(r, 450));
  out.draftAfterDebounce = ev(sb, "localStorage.getItem(DRAFT + 'a')");
  vm.runInContext("input.value = 'typed in a'; scheduleDraft(); store.current = 'b'; syncDraft();", sb);
  out.switchShowsB = ev(sb, "input.value");
  out.switchSavedA = ev(sb, "localStorage.getItem(DRAFT + 'a')");
  out.switchDraftId = ev(sb, "draftId");
  console.log(JSON.stringify(out));
})();
"""
PRELUDE = """
let renders = 0;
const input = { value: "", addEventListener() {} };
let attach = [];
let busy = null;
function render() { renders++; }
function renderAtt() {} function autosize() {} function ctxHint() {}
"""


def chat_code():
    # The page's storage and conversation helpers (from its constants to the Markdown section), then the stubs of what
    # is not under test, then the page's memory section (drafts and clearing) as it is.
    region = "const KEY = " + between(CHAT, "const KEY = ", "// ------------------------------------------------------------ Markdown")
    assert region.count("let store = openStore();") == 1
    region = region.replace("let store = openStore();", "let store = { convs: [], current: null };")
    return region + PRELUDE + between(CHAT, "/* memory:begin */", "/* memory:end */")


@needs_node
def test_clear_and_draft_logic(tmp_path):
    (tmp_path / "chat_code.js").write_text(chat_code(), encoding="utf-8")
    runner = tmp_path / "runner.js"
    runner.write_text(RUNNER, encoding="utf-8")
    r = subprocess.run([NODE, str(runner), str(tmp_path / "chat_code.js")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[:1500]
    got = json.loads(r.stdout)

    # confirm declined: nothing is written, the reply keeps streaming
    assert got["declinedConvReturn"] is False and got["declinedConvStorageSame"] is True
    assert got["declinedConvMessages"] == 1 and got["declinedConvBusyKept"] is True and got["declinedConvAborts"] == 0
    assert got["declinedAllReturn"] is False and got["declinedAllStorageSame"] is True
    assert got["asked"] == ["清除這個對話的所有訊息？", "清除所有對話與草稿？此瀏覽器上的對話將無法復原"]

    # confirm accepted: the stream is aborted before anything is written
    assert got["clearConvReturn"] is True
    assert got["clearConvFirstEvent"] == "abort"
    assert got["clearConvKeys"] == ["q27chat.v1.c.a", "q27chat.v1.c.b"]  # the entries stay
    assert got["clearConvEntry"]["messages"] == [] and got["clearConvEntry"]["title"] == "New chat"
    assert got["clearConvDraftA"] is None  # the draft of this conversation goes
    assert got["clearConvDraftB"] == json.dumps("b draft")  # the others stay
    assert json.loads(got["clearConvPrefsKept"]) == {"temp": "0.5"}
    assert got["clearConvCurrent"] == json.dumps("a")
    assert got["clearConvBusy"] is None and got["clearConvInput"] == ""
    assert got["clearConvTabKept"] == "chat"  # the status page's key is not a chat key

    # clear all: every conversation, draft and the last key go; one empty conversation starts
    assert got["clearAllReturn"] is True
    assert got["clearAllConvCount"] == 1
    assert got["clearAllDrafts"] == []
    assert got["clearAllCurrentMatches"] == 1
    assert got["clearAllFirstMessages"] == 0
    assert json.loads(got["clearAllPrefsKept"]) == {"temp": "0.5"}
    assert got["clearAllTabKept"] == "chat"
    assert got["clearAllAbortFirst"] == "abort"

    # storage throwing: no error reaches the page
    assert got["throwingErr"] is None and got["throwingStillOpen"] == 1

    # drafts: written 300 ms after the last keystroke, and kept when another conversation is shown
    assert got["draftNotYet"] == json.dumps("unsent")
    assert got["draftAfterDebounce"] == json.dumps("typed")
    assert got["switchShowsB"] == "b draft"
    assert got["switchSavedA"] == json.dumps("typed in a")
    assert got["switchDraftId"] == "b"


# ------------------------------------------------------------ server: /ui embeds /chat (same origin)

def test_chat_is_frameable_by_the_status_page():
    # The 對話 tab embeds /chat from the same origin: no frame-blocking header may be sent for it.
    server = (Path(__file__).resolve().parents[1] / "server.py").read_text(encoding="utf-8")
    assert "X-Frame-Options" not in server
    assert "frame-ancestors" not in server
    assert 'path in ("/ui", "/chat")' in server  # both still served
