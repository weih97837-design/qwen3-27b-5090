"""The live zero-hit view (tools/zero_hit.py, fed by stats.HUB.finished; GET /admin/zero_hits; /metrics; the status page). The worker's
finish fields are checked on a real Scheduler with a fake engine (test_request_trace.sched). No GPU, no engine process."""

import array
import http.client
import json
import pathlib
import shutil
import subprocess
import sys
import threading
import time
import types

import pytest

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "tools"))

import request_trace as rt  # noqa: E402
import server  # noqa: E402
import trace_http  # noqa: E402
import stats  # noqa: E402
import zero_hit  # noqa: E402
from test_agent_id import IM, req  # noqa: E402
from test_request_trace import sched  # noqa: E402

LONG = [IM] + list(range(100, 4200))  # 4201 tokens: 16 full blocks, so h15 exists
LONG2 = LONG[:4096] + [IM] + list(range(9000, 9100))  # shares the first 4096 tokens with LONG
SHORT = [IM] + list(range(100, 300))


def zh_of(prompt, agent, begun, cached=0, restore=None, tier=None, pos=None, est=None):
    """The worker's "zh" info for a request with this prompt, as begin() builds it (the head hashes of its prompt)."""
    h = rt.head_hashes(array.array("i", prompt).tobytes())
    return {"agent": agent, "begun": begun, "prompt_tokens": len(prompt), "cached": cached, "h0": h[0] if h else None,
            "h15": h[15] if len(h) >= 16 else None, "restore": restore, "restore_tier": tier, "restore_pos": pos, **(est or {})}


@pytest.fixture
def live(monkeypatch):
    """A fresh live view, on (ZERO_HIT_STATS and REQUEST_TRACE_HTTP unset); REQUEST_TRACE stays 0 as in conftest."""
    monkeypatch.delenv("ZERO_HIT_STATS", raising=False)
    monkeypatch.delenv("REQUEST_TRACE_HTTP", raising=False)
    view = zero_hit.Live(time.time())
    monkeypatch.setattr(stats, "ZERO", view)
    return view


@pytest.fixture
def base(live):
    srv = server.HTTPServer(("127.0.0.1", 0), server.Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def engine_stub(monkeypatch):
    """server.Handler.srv for /metrics: only the engine's metrics dict."""
    srv = types.SimpleNamespace(engine=types.SimpleNamespace(metrics={"q27:requests_total": 3}))
    monkeypatch.setattr(server.Handler, "srv", srv)
    return srv


def get(base, path):
    c = http.client.HTTPConnection(base[len("http://"):], timeout=30)
    c.request("GET", path)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def observe(view, prompt, agent, begun, cached=0):
    return view.observe(zero_hit.from_head(zh_of(prompt, agent, begun, cached)))


# ------------------------------------------------------------------ the endpoint

def test_endpoint_is_on_by_default_and_has_every_reason(base):
    code, data = get(base, "/admin/zero_hits")
    import json
    j = json.loads(data)
    assert code == 200
    assert set(j) >= {"window_s", "since_ts", "threshold_tokens", "totals", "recent", "agents_top"}
    assert set(j["totals"]) == set(zero_hit.REASONS) and j["threshold_tokens"] == 4096
    assert all(v == {"count": 0, "tokens": 0} for v in j["totals"].values())


def test_endpoint_works_with_the_request_trace_off(base, monkeypatch):
    monkeypatch.setenv("REQUEST_TRACE", "0")  # (conftest's setting; the view does not depend on the trace files)
    assert get(base, "/admin/zero_hits")[0] == 200


def test_endpoint_follows_the_two_switches(base, monkeypatch):
    for v in ("0", "off", "FALSE", "no", "none", ""):
        monkeypatch.setenv("ZERO_HIT_STATS", v)
        code, data = get(base, "/admin/zero_hits")
        assert code == 404 and b"ZERO_HIT_STATS=0" in data, v
    monkeypatch.setenv("ZERO_HIT_STATS", "1")
    assert get(base, "/admin/zero_hits")[0] == 200
    monkeypatch.delenv("ZERO_HIT_STATS")
    monkeypatch.setenv("REQUEST_TRACE_HTTP", "0")
    code, data = get(base, "/admin/zero_hits")
    assert code == 404 and b"REQUEST_TRACE_HTTP=0" in data


def test_since_keeps_only_the_recent_entries_after_it(base, live):
    for i, ts in enumerate((1000.0, 2000.0, 3000.0)):
        observe(live, LONG2 if i else LONG, f"a{i}", ts)
    import json
    j = json.loads(get(base, "/admin/zero_hits")[1])
    assert [e["ts"] for e in j["recent"]] == [1000.0, 2000.0, 3000.0]
    j = json.loads(get(base, "/admin/zero_hits?since=1500")[1])
    assert [e["ts"] for e in j["recent"]] == [2000.0, 3000.0]
    assert get(base, "/admin/zero_hits?since=nope")[0] == 400


def test_recent_entries_have_the_documented_fields(base, live):
    observe(live, LONG, "a", 1000.0)
    import json
    e = json.loads(get(base, "/admin/zero_hits")[1])["recent"][0]
    assert set(e) == {"ts", "agent", "prompt_tokens", "reason", "gap_s", "earlier_age_s", "restore", "restore_tier", "restore_pos",
                      "est_load_s", "est_recompute_s", "shared_tokens", "shared_with", "shared_age_s", "shared_tokens_pct"}
    assert e["prompt_tokens"] == len(LONG) and e["agent"] == "a"


def test_a_broken_record_never_raises_into_the_reader(monkeypatch, live):
    monkeypatch.setattr(stats, "ZERO", live)
    stats.zero_hit_start({})  # (a broken message: the reader thread must keep going)
    assert live.snapshot(now=1.0)["totals"]["first_seen"]["count"] == 0


# ------------------------------------------------------------------ the feed: the engine's start message (stats.zero_hit_start)

def test_a_started_request_is_counted_once_with_the_documented_fields(live):
    stats.zero_hit_start(zh_of(LONG, "a/s1", 1000.0))
    snap = live.snapshot(now=1000.0)
    assert snap["totals"]["window_start"]["count"] == 1  # the view started at 'now' here, so the first request is the window's
    e = snap["recent"][0]
    assert e["agent"] == "a/s1" and e["prompt_tokens"] == len(LONG) and e["restore"] is None


def test_a_hit_or_a_short_prompt_is_not_zero_hit(live):
    stats.zero_hit_start(zh_of(LONG, "a", 1000.0, cached=4096))
    stats.zero_hit_start(zh_of(SHORT, "a", 1001.0))
    assert sum(v["count"] for v in live.snapshot(now=1.0)["totals"].values()) == 0


def test_the_view_off_means_no_counting(live, monkeypatch):
    monkeypatch.setenv("ZERO_HIT_STATS", "0")
    stats.zero_hit_start(zh_of(LONG, "a", 1000.0))
    assert sum(v["count"] for v in live.snapshot(now=1.0)["totals"].values()) == 0


def test_the_view_shows_a_returned_agent_and_an_evicted_one(live):
    observe(live, LONG, "a", 1000.0)
    assert observe(live, LONG2, "a", 1100.0)["reason"] == "evicted_or_missed"
    r = observe(live, LONG, "a", 1100.0 + 601)
    assert r["reason"] == "agent_returned_after_gap" and r["gap_s"] == 601.0


def test_the_later_begun_request_is_the_one_that_shares_and_since_keeps_begin_order(live):
    """Fed in begin order (the "start" messages): the request that began later shares with the earlier one, and "recent" is in that
    same order, so ?since=<the last ts a poller saw> never skips an entry that began before it."""
    observe(live, LONG, "a", 100.0)
    r2 = observe(live, LONG2, "a", 150.0)
    assert r2["reason"] == "evicted_or_missed" and r2["earlier_age_s"] == 50.0
    assert [e["ts"] for e in live.snapshot(now=200.0)["recent"]] == [100.0, 150.0]
    assert [e["ts"] for e in live.snapshot(since=100.0, now=200.0)["recent"]] == [150.0]


# ------------------------------------------------------------------ /metrics

def test_metrics_lists_every_reason_with_zeros(base, engine_stub, live):
    _, data = get(base, "/metrics")
    text = data.decode()
    for r in zero_hit.REASONS:
        assert f'q27:zero_hit_requests_total{{reason="{r}"}} 0' in text
        assert f'q27:zero_hit_tokens_total{{reason="{r}"}} 0' in text
    assert "q27:requests_total 3" in text  # the engine's own series stay


def test_metrics_counts_follow_the_view(base, engine_stub, live):
    observe(live, LONG, "a", 1000.0)
    text = get(base, "/metrics")[1].decode()
    assert f'q27:zero_hit_requests_total{{reason="window_start"}} 1' in text
    assert f'q27:zero_hit_tokens_total{{reason="window_start"}} {len(LONG)}' in text


def test_metrics_have_no_zero_hit_series_when_the_view_is_off(base, engine_stub, live, monkeypatch):
    monkeypatch.setenv("ZERO_HIT_STATS", "0")
    assert "zero_hit" not in get(base, "/metrics")[1].decode()


# ------------------------------------------------------------------ the engine side: the zh info of finish()

class Sent(list):
    """The messages a worker sends (send(*msg) records each as a tuple)."""


def test_begin_sends_zh_with_start_and_a_request_that_never_began_sends_none(tmp_path):
    s = sched(tmp_path, env=False)
    sent = Sent()
    s.send = lambda *a, **k: sent.append(a)
    s.submit("r1", req(LONG, agent_id="manager/task-9"))
    r = s.by_id["r1"]
    s.begin(r)
    start = [a for a in sent if a[0] == "start"]
    assert len(start) == 1
    zh = start[0][2]["zh"]
    assert zh["agent"] == "manager/task-9" and zh["begun"] == r.begun and zh["prompt_tokens"] == len(LONG)
    assert zh["cached"] == start[0][2]["cached"] == r.cached
    assert zh["h0"] == rt.block_chain(LONG)[0][0] and zh["h15"] == rt.block_chain(LONG)[0][15]
    assert zh["restore"] == r.restore_outcome and zh["restore_tier"] == r.restore_tier
    s.finish(r, "stop", save=False)
    assert "zh" not in [a for a in sent if a[0] == "done"][0][3]  # (done carries no zero-hit fields)


def test_a_request_cancelled_while_queued_sends_no_start(tmp_path):
    s = sched(tmp_path, env=False)
    sent = Sent()
    s.send = lambda *a, **k: sent.append(a)
    s.submit("r1", req(LONG, agent_id="manager/task-9"))
    s.finish(s.by_id["r1"], "cancelled", save=False)  # never began: no start, so no req in the trace either
    assert not [a for a in sent if a[0] == "start"]


def test_the_view_has_no_engine_dependency_beyond_the_start_message(tmp_path, monkeypatch):
    monkeypatch.setattr(stats, "ZERO", None)
    with pytest.raises(trace_http.TraceError) as e:
        stats.zero_hits_json("/admin/zero_hits")
    assert e.value.code == 404 and "not in this build" in str(e.value)


def test_the_package_copies_the_module_the_view_imports():
    """scripts/windows/package.ps1 ships the app's tools/zero_hit.py (frontend/stats.py imports it from ../tools)."""
    text = (HERE.parents[2] / "scripts" / "windows" / "package.ps1").read_text(encoding="utf-8")
    assert 'Copy-Item tools\\zero_hit.py "$app\\tools\\"' in text


# ------------------------------------------------------------------ the status page

def test_the_status_page_has_the_card_and_its_script_parses(tmp_path):
    html = (HERE.parents[1] / "ui" / "index.html").read_text(encoding="utf-8")
    assert 'id="zh-sec"' in html and 'id="zh-body"' in html and "loadZeroHits" in html
    assert "/admin/zero_hits" in html and "setInterval(loadZeroHits" in html
    for name in zero_hit.REASONS:
        assert f'["{name}"' in html, name  # (the card names every reason, in its ZH list)
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    import re
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert scripts
    f = tmp_path / "zh_check.js"
    f.write_text(max(scripts, key=len), encoding="utf-8")
    r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


# ------------------------------------------------------------------ restore_declined: the engine found the entry and did not use it

def test_a_declined_restore_is_restore_declined_in_the_view_and_its_recent_entry(live):
    stats.zero_hit_start(zh_of(LONG, "a/s1", 1000.0, restore="not_worth_loading", tier="ssd", pos=len(LONG)))
    stats.zero_hit_start(zh_of(LONG2, "b/s1", 1001.0, restore="no_kv_room", tier="ram", pos=len(LONG2)))
    snap = live.snapshot(now=1002.0)
    assert snap["totals"]["restore_declined"] == {"count": 2, "tokens": len(LONG) + len(LONG2)}
    assert snap["totals"]["window_start"]["count"] == 0      # the engine's evidence beats the window start
    e = snap["recent"][0]
    assert e["reason"] == "restore_declined" and e["restore"] == "not_worth_loading" and e["restore_tier"] == "ssd"
    assert e["restore_pos"] == len(LONG) and e["est_load_s"] is None   # (no numbers sent: none in this message)


def test_the_decision_numbers_and_the_match_length_reach_the_recent_entry(live):
    stats.zero_hit_start(zh_of(LONG, "a/s1", 1000.0, restore="not_worth_loading", tier="ssd", pos=len(LONG),
                               est={"est_load_s": 0.18, "est_recompute_s": 0.001}))
    e = live.snapshot(now=1001.0)["recent"][0]
    assert (e["restore_pos"], e["est_load_s"], e["est_recompute_s"]) == (len(LONG), 0.18, 0.001)


def test_a_small_declined_match_is_not_restore_declined(live):
    """The real case: a 704-token SSD match the engine rightly declined: it falls to the normal order (here: window_start)."""
    stats.zero_hit_start(zh_of(LONG, "a", 1000.0, restore="not_worth_loading", tier="ssd", pos=704))
    stats.zero_hit_start(zh_of(LONG2, "a", 1001.0, restore="not_worth_loading", tier="ssd", pos=None))
    snap = live.snapshot(now=1002.0)
    assert snap["totals"]["restore_declined"]["count"] == 0
    assert snap["totals"]["evicted_or_missed"]["count"] == 1   # LONG2 shares LONG's prefix; the unknown-length one is not declined


def test_no_match_and_a_success_are_not_restore_declined(live):
    stats.zero_hit_start(zh_of(LONG, "a", 1000.0, restore="no_match", tier="ssd", pos=len(LONG)))
    stats.zero_hit_start(zh_of(LONG2, "b", 1001.0, restore="restored", tier="ram", pos=len(LONG)))
    stats.zero_hit_start(zh_of(LONG, "c", 1002.0, restore="not_worth_loading", tier=None))
    assert live.snapshot(now=1003.0)["totals"]["restore_declined"]["count"] == 0


def test_metrics_count_the_restore_declined_reason(base, engine_stub, live):
    stats.zero_hit_start(zh_of(LONG, "a", 1000.0, restore="not_worth_loading", tier="ssd", pos=len(LONG)))
    text = get(base, "/metrics")[1].decode()
    assert 'q27:zero_hit_requests_total{reason="restore_declined"} 1' in text
    assert f'q27:zero_hit_tokens_total{{reason="restore_declined"}} {len(LONG)}' in text


def test_the_json_lists_restore_lost_then_restore_declined_first(base, live):
    stats.zero_hit_start(zh_of(LONG, "a", 1000.0, restore="chunk_missing", tier="ssd", pos=len(LONG)))
    j = json.loads(get(base, "/admin/zero_hits")[1])
    assert list(j["totals"])[:2] == ["restore_lost", "restore_declined"] and j["totals"]["restore_declined"]["count"] == 1


def test_the_status_card_shows_restore_lost_then_restore_declined_first_with_its_explanation():
    html = (HERE.parents[1] / "ui" / "index.html").read_text(encoding="utf-8")
    assert html.index('["restore_lost"') < html.index('["restore_declined"') < html.index('["first_seen"')
    assert "載回後遺失：存檔已載回 GPU，但請求開始前被擠掉，只好重算（KV 池太滿，請求等太久）" in html
    assert "找到存檔但沒載入：引擎在 RAM／SSD 找到符合的存檔（>= 4096 token），卻判定不值得載入或沒空間（看還原結果）" in html


def test_every_engine_restore_outcome_is_classified_on_purpose():
    """Each name the engine can report is either declined (restore_declined) or deliberately not: a new outcome name fails here
    until someone decides which it is (tools/zero_hit.py DECLINED)."""
    import worker
    not_declined = {"matched", "started", "joined", "restored", "restored_lost", "sync_restored", "no_match", "not_checked"}
    names = set(worker.RESTORE_OUTCOMES) | set(worker.RESTORE_NONE_OUTCOMES)
    assert zero_hit.DECLINED <= names
    assert names == set(zero_hit.DECLINED) | not_declined, sorted(names ^ (set(zero_hit.DECLINED) | not_declined))


# ------------------------------------------------------------------ restore_lost: the checkpoint was loaded and lost before the begin

def test_a_lost_restore_is_restore_lost_in_the_view_its_recent_entry_and_the_metrics(base, engine_stub, live):
    stats.zero_hit_start(zh_of(LONG, "a/s1", 1000.0, restore="restored", tier="ram", pos=len(LONG)))
    snap = live.snapshot(now=1001.0)
    assert snap["totals"]["restore_lost"] == {"count": 1, "tokens": len(LONG)}
    assert snap["totals"]["restore_declined"]["count"] == 0
    e = snap["recent"][0]
    assert e["reason"] == "restore_lost" and e["restore"] == "restored" and e["restore_tier"] == "ram" and e["restore_pos"] == len(LONG)
    text = get(base, "/metrics")[1].decode()
    assert 'q27:zero_hit_requests_total{reason="restore_lost"} 1' in text
    assert f'q27:zero_hit_tokens_total{{reason="restore_lost"}} {len(LONG)}' in text


def test_a_restored_entry_that_was_used_is_not_a_zero_hit_at_all(live):
    stats.zero_hit_start(zh_of(LONG, "a/s1", 1000.0, cached=len(LONG), restore="restored", tier="ram", pos=len(LONG)))
    assert live.snapshot(now=1001.0)["totals"]["restore_lost"]["count"] == 0
