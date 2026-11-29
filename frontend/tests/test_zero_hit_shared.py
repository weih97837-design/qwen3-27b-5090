"""The shared-prefix depth in the live view: the engine's full chain at begin (worker.py, request_trace.chain_bytes), the feed into the
server's view (stats.zero_hit_start), GET /admin/zero_hits ("shared" and the recent entries' fields), the status card's text. The worker
side runs on the real Scheduler with a fake engine (test_request_trace.sched), no GPU."""

import array
import http.client
import json
import pathlib
import re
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
import stats  # noqa: E402
import zero_hit  # noqa: E402
from test_agent_id import req  # noqa: E402
from test_request_trace import sched  # noqa: E402
from test_zero_hits import LONG, LONG2, SHORT, get, zh_of  # noqa: E402

LONG3 = LONG[:4096] + [LONG[0]] + list(range(7000, 7500))  # shares 16 blocks with LONG, then differs (a 4K-token prefix)


def zh_chain(prompt, agent, begun, cached=0):
    """The worker's "zh" info with the full chain (as begin() builds it for a long prompt)."""
    z = zh_of(prompt, agent, begun, cached)
    z["chain"] = rt.chain_bytes(array.array("i", prompt).tobytes())
    return z


@pytest.fixture
def live(monkeypatch):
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


class Sent(list):
    pass


# ------------------------------------------------------------------ the engine: the start message

def test_begin_sends_the_packed_chain_of_a_long_prompt_only(tmp_path):
    s = sched(tmp_path, env=False)
    sent = Sent()
    s.send = lambda *a, **k: sent.append(a)
    s.submit("r1", req(LONG, agent_id="a/s1"))
    r = s.by_id["r1"]
    s.begin(r)
    zh = [a for a in sent if a[0] == "start"][0][2]["zh"]
    assert zh["chain"] == rt.chain_bytes(array.array("i", LONG).tobytes())
    assert len(zh["chain"]) == 8 * 16 and zh["h0"] == zh["chain"][:8].hex()   # 4201 tokens: 16 blocks, the same first hash
    assert zh["h15"] == zh["chain"][8 * 15:8 * 16].hex()
    s.finish(r, "stop", save=False)
    sent.clear()
    s.submit("r2", req(SHORT, agent_id="a/s1"))
    r2 = s.by_id["r2"]
    s.begin(r2)
    zh2 = [a for a in sent if a[0] == "start"][0][2]["zh"]
    assert "chain" not in zh2 and zh2["h0"] is None              # 201 tokens: no full block, and no chain (as before)
    s.finish(r2, "stop", save=False)


def test_the_engine_and_the_view_agree_on_the_long_prompt_constant():
    assert rt.CHAIN_MIN_TOKENS == zero_hit.THRESHOLD and rt.CHAIN_BLOCKS == zero_hit.CHAIN_BLOCKS


# ------------------------------------------------------------------ the feed: the server's view

def test_the_feed_gives_the_shared_depth_of_each_zero_hit_request(live):
    stats.zero_hit_start(zh_chain(LONG, "a/s1", 1000.0))
    stats.zero_hit_start(zh_chain(LONG2, "b/s1", 1100.0))
    stats.zero_hit_start(zh_chain(LONG3, "b/s1", 1150.0))
    rec = live.snapshot(now=1200.0)["recent"]
    assert [e["shared_tokens"] for e in rec] == [0, 4096, 4096]
    assert rec[1]["shared_with"] == "other_agent" and rec[1]["shared_age_s"] == 100.0
    assert rec[1]["shared_tokens_pct"] == round(4096 / len(LONG2), 4)
    # LONG3 shares 16 blocks with LONG (other agent, 1000 s) and with LONG2 (same agent b, 50 s before): the tie goes to the same agent
    assert rec[2]["shared_with"] == "same_agent" and rec[2]["shared_age_s"] == 50.0


def test_the_feed_without_a_chain_gives_none_and_keeps_the_reasons(live):
    stats.zero_hit_start(zh_of(LONG, "a", 1000.0))
    stats.zero_hit_start(zh_of(LONG2, "a", 1100.0))
    rec = live.snapshot(now=1200.0)["recent"]
    assert rec[1]["reason"] == "evicted_or_missed"
    assert (rec[1]["shared_tokens"], rec[1]["shared_with"], rec[1]["shared_age_s"], rec[1]["shared_tokens_pct"]) == (None,) * 4


def test_the_feed_of_a_request_that_is_not_zero_hit_adds_no_recent_entry_but_its_chain_is_history(live):
    stats.zero_hit_start(zh_chain(LONG, "a", 1000.0, cached=4096))      # a hit: not in the view
    stats.zero_hit_start(zh_chain(LONG2, "b", 1100.0))
    rec = live.snapshot(now=1200.0)["recent"]
    assert len(rec) == 1 and rec[0]["shared_tokens"] == 4096 and rec[0]["shared_with"] == "other_agent"


# ------------------------------------------------------------------ the endpoint

def test_the_endpoint_has_the_shared_fields_per_entry_and_per_reason(base, live):
    stats.zero_hit_start(zh_chain(LONG, "a", 1000.0))
    stats.zero_hit_start(zh_chain(LONG2, "a", 1100.0))
    j = json.loads(get(base, "/admin/zero_hits")[1])
    e = j["recent"][1]
    assert set(e) >= {"shared_tokens", "shared_with", "shared_age_s", "shared_tokens_pct"}
    assert (e["shared_tokens"], e["shared_with"], e["shared_age_s"]) == (4096, "same_agent", 100.0)
    assert j["shared"]["evicted_or_missed"] == {"median_shared_tokens": 4096, "savable_tokens": 4096}
    assert j["shared"]["first_seen"]["savable_tokens"] is None and set(j["shared"]) == set(zero_hit.REASONS)


def test_the_endpoint_without_chains_still_works(base, live):
    stats.zero_hit_start(zh_of(LONG, "a", 1000.0))
    j = json.loads(get(base, "/admin/zero_hits")[1])
    assert j["recent"][0]["shared_tokens"] is None
    assert j["shared"]["window_start"] == {"median_shared_tokens": None, "savable_tokens": None}


# ------------------------------------------------------------------ the status card

def test_the_status_card_explains_the_shared_prefix_and_shows_it_per_line():
    html = (HERE.parents[1] / "ui" / "index.html").read_text(encoding="utf-8")
    assert "共用前綴 = 與最像的前一個請求相同的開頭長度（以 256 token 為單位）；分岔位置就是之後內容開始不同的 token 位置" in html
    assert "function zhShared(e)" in html and "無共用" in html
    assert 'e.shared_with === "same_agent" ? "同 agent" : "其他 agent"' in html


def test_the_status_script_with_the_shared_text_parses(tmp_path):
    html = (HERE.parents[1] / "ui" / "index.html").read_text(encoding="utf-8")
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    f = tmp_path / "zh_shared_check.js"
    f.write_text(max(scripts, key=len), encoding="utf-8")
    r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
