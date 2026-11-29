"""The prefill speed the restore decisions use (worker.Scheduler.prefill_speed; PREFILL_TPS_CLAMP): the raw measured value is
kept as prefill_tps, the decisions use it within 0.25 .. 3 x PREFILL_TPS_DEFAULT, and the record, the gauges and the status page
show both. The fake engine of test_restore.py; no GPU."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import worker  # noqa: E402
from test_restore import GB, Eng, ram_match, sched, seq  # noqa: E402

LO, HI = worker.PREFILL_TPS_DEFAULT * worker.PREFILL_TPS_CLAMP[0], worker.PREFILL_TPS_DEFAULT * worker.PREFILL_TPS_CLAMP[1]
HERE = pathlib.Path(__file__).resolve().parent


def with_raw(raw, **kw):
    s = sched(Eng(**kw))
    s.prefill_tps = raw
    return s


def test_the_clamp_has_the_documented_range():
    assert (LO, HI) == (2_000.0, 24_000.0) and worker.PREFILL_TPS_DEFAULT == 8_000.0


def test_both_ends_are_clamped_and_the_raw_value_is_kept():
    assert with_raw(150_000.0).prefill_speed() == (24_000.0, 150_000.0)
    assert with_raw(500.0).prefill_speed() == (2_000.0, 500.0)
    assert with_raw(None).prefill_speed() == (8_000.0, None)
    assert with_raw(16_384.0).prefill_speed() == (16_384.0, 16_384.0)  # inside the range: used as measured


def test_the_speed_is_clamped_where_the_recompute_time_is_computed():
    assert with_raw(150_000.0).est_recompute_s(12_288) == 12_288 / 24_000.0
    assert with_raw(500.0).est_recompute_s(12_288) == 12_288 / 2_000.0
    assert with_raw(None).est_recompute_s(8_000) == 1.0


def test_measure_prefill_still_stores_the_raw_smoothed_speed():
    s = with_raw(None)
    s.measure_prefill(8192, 0.5)  # 16,384 tok/s raw
    assert s.prefill_tps == 16_384 and s.prefill_speed()[0] == 16_384
    s.measure_prefill(8192, 0.001)  # 8.2M tok/s raw: smoothed in, used clamped
    assert s.prefill_tps > 1_000_000 and s.prefill_speed() == (HI, s.prefill_tps)


def test_the_owner_case_flips_to_worth_loading_at_the_clamped_speed():
    """12,288 tokens in RAM, load ~0.07 s: at a raw 150,000 tok/s the recompute (0.08 s) looked cheaper; clamped it is 0.51 s."""
    m = ram_match(pos=12_288, nbytes=int(0.02 * 40 * GB), on_disk=False)  # 0.8 GB at the pinned 40 GB/s + 0.05 s = 0.07 s
    s = with_raw(150_000.0)
    s.restore_pinned = True
    assert abs(s.est_load_s(m) - 0.07) < 1e-9
    assert s.worth_loading(m)
    s.prefill_tps = 500.0  # (raw below the floor: used 2,000 tok/s, recompute 6 s: still worth)
    assert s.worth_loading(m)


def test_a_100k_ssd_match_at_1_6_gbps_is_worth_loading_at_the_clamped_speed():
    """Load ~1.3 s; recompute 4.17 s at 24,000 tok/s (0.8 x = 3.3 s: worth), 0.67 s at the raw 150,000 tok/s (not worth)."""
    m = ram_match(pos=100_000, nbytes=int(2.0 * GB), on_disk=True)
    s = with_raw(150_000.0)
    s.restore_bw = {"ssd": 1.6 * GB}
    assert abs(s.est_load_s(m) - 1.30) < 0.01
    assert s.worth_loading(m)
    s.prefill_tps = None  # (unmeasured: the default 8,000 tok/s, 12.5 s to compute)
    assert s.worth_loading(m)
    # the old, unclamped decision at the raw 150,000 tok/s: 0.8 x 0.67 s = 0.53 s < 1.3 s load, so it was declined
    assert worker.RESTORE_MARGIN * (100_000 / 150_000.0) < s.est_load_s(m)


def test_the_decision_outcome_follows_the_clamp_through_admission():
    m = ram_match(pos=100_000, nbytes=int(2.0 * GB), on_disk=True)
    eng = Eng(match=m, begin=2)
    s = sched(eng)
    s.restore_bw, s.prefill_tps = {"ssd": 1.6 * GB}, 150_000.0
    a = seq("a")
    s.waiting.append(a)
    s.admit_waiting()
    assert eng.begin_calls == [7] and a.restoring is not None  # worth loading at the clamped 24,000 tok/s: started
    assert s.m['q27:restore_decisions_total{tier="ssd",outcome="started"}'] == 1
    assert s.m['q27:restore_decisions_total{tier="ssd",outcome="not_worth_loading"}'] == 0


def test_the_not_worth_record_keeps_the_used_and_the_raw_speed():
    s = with_raw(150_000.0)
    m = ram_match(pos=1_000, nbytes=3 * GB, on_disk=True)  # 1 s to load against 0.04 s to compute at 24,000 tok/s: not worth
    s.note_not_worth("ssd", m, None)
    w = s.restore_decisions()["not_worth"]["ssd"]
    assert w["last"]["prefill_tps"] == 24_000.0 and w["last"]["prefill_tps_raw"] == 150_000.0
    assert w["recompute_s"] == 1_000 / 24_000.0
    rd = s.restore_decisions()
    assert rd["prefill_tps"] == 24_000.0 and rd["prefill_tps_raw"] == 150_000.0


def test_an_unmeasured_speed_records_the_default_and_no_raw_value():
    s = with_raw(None)
    s.note_not_worth("ram", ram_match(pos=1_000, nbytes=3 * GB), None)
    assert s.restore_decisions()["not_worth"]["ram"]["last"]["prefill_tps"] == 8_000.0
    assert s.restore_decisions()["prefill_tps_raw"] is None


def test_the_gauges_are_exported_with_the_used_and_the_raw_speed():
    s = with_raw(150_000.0)
    s.engine.cache_stats = lambda: {"free_pages": 0, "checkpoint_only_pages": 0, "checkpoints": 0, "evicted": 0}
    s.clock, s.share, s.engine_seqs, s.tiers = worker.EngineClock(), 1.0, 4, None
    s.client_metrics = lambda: {}
    m = s.metrics()
    assert m["q27:prefill_tps_used"] == 24_000.0 and m["q27:prefill_tps_raw"] == 150_000.0
    s.prefill_tps = None
    m = s.metrics()
    assert m["q27:prefill_tps_used"] == 8_000.0 and m["q27:prefill_tps_raw"] == 0.0  # (0: not measured yet)


def test_the_status_page_shows_the_used_speed_and_the_raw_one_when_clamped():
    html = (HERE.parents[0] / "ui" / "index.html").read_text(encoding="utf-8")
    assert "function prefillLine(used, raw)" in html
    assert "`預填速度 ${fmtRate(used)} tok/s`" in html
    assert "（實測 ${fmtRate(raw)}，已限制範圍）" in html
    assert "（尚未實測，用預設值）" in html
    assert "rd.prefill_tps_raw" in html and "Math.abs(raw - used) > 0.2 * raw" in html


def test_the_status_line_text_for_the_clamped_unmeasured_and_the_20_percent_cases():
    """Runs the page's prefillLine (with its fmtRate) in node: clamped (raw > 20% off the used value), unmeasured, and exactly 20% off
    (no note)."""
    import re
    import shutil
    import subprocess
    import tempfile
    if shutil.which("node") is None:
        import pytest
        pytest.skip("node is not installed")
    html = (HERE.parents[0] / "ui" / "index.html").read_text(encoding="utf-8")
    fmt = re.search(r"const fmtRate = .*?;\n", html).group(0)
    fn = re.search(r"function prefillLine\(used, raw\) \{.*?\n\}\n", html, re.S).group(0)
    script = fmt + fn + ("for (const [u, r] of [[24000, 150000], [8000, null], [24000, 20000]])"
                         " console.log(prefillLine(u, r));")
    with tempfile.TemporaryDirectory() as d:  # (the script is written to a fresh directory of its own)
        path = pathlib.Path(d) / "check.js"
        path.write_text(script, encoding="utf-8")
        out = subprocess.run(["node", str(path)], capture_output=True, text=True, timeout=60).stdout.splitlines()
    assert out == ["預填速度 24.00K tok/s（實測 150.00K，已限制範圍）", "預填速度 8.00K tok/s（尚未實測，用預設值）",
                   "預填速度 24.00K tok/s"]
