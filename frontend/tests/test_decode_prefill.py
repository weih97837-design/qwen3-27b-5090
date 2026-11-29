"""Decode speed while a prefill runs (worker Scheduler.count_decode, the stats window's decode_speeds, the status page's rows).
Real decode_turn / batch_turn with a stub engine that emits one token per step: no GPU."""

import collections
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import stats  # noqa: E402
import worker  # noqa: E402

HTML = (pathlib.Path(__file__).resolve().parents[1] / "ui" / "index.html").read_text(encoding="utf-8")
SERIES = ("q27:decode_tokens_total", "q27:decode_seconds_total", "q27:decode_stream_seconds_total")


class Eng:
    """One token per forward step; a batched step gives one token to each lane."""

    def __init__(self):
        self.steps = 0

    def forward_sample(self, ids, *a, **k):
        self.steps += 1
        time.sleep(0.002)
        return 7

    def spec_step_lanes(self, lanes):
        self.steps += 1
        time.sleep(0.002)
        return [[7] for _ in lanes]

    def last_lane_block(self, z):
        return 1

    def logprobs(self, *a):
        return None


class Conn:
    def poll(self, *a):
        return True  # (a message is waiting: each turn ends after one step)

    def send(self, *a):
        pass


def sched():
    s = object.__new__(worker.Scheduler)
    s.engine, s.conn, s.spec, s.draft_block = Eng(), Conn(), False, 0
    s.alive, s.waiting, s.m = [], collections.deque(), collections.Counter()
    s.cur, s.credit, s.quantum, s.returns = None, 0.0, 0.05, collections.deque()
    s.rates = {}
    s.load = lambda q: None
    s.restore_due = lambda: False
    s.report = lambda force=False: None
    s.emit = lambda q, toks, lp=None: q.out.extend(toks)
    s.clock = worker.EngineClock()
    return s


def stream(rid, phase=worker.DECODE, last_run=0.0):
    q = worker.Seq(rid, {"ids": [1, 2, 3], "max_new": 1000, "temperature": 1.0, "top_k": 20, "top_p": 0.95}, 0.0)
    q.phase, q.started, q.out, q.last_run = phase, True, [5], last_run
    return q


def series(s, during):
    return {k: s.m[f'{k}{{during_prefill="{during}"}}'] for k in SERIES}


def test_a_decode_turn_without_a_prefill_counts_solo(monkeypatch):
    s = sched()
    q = stream("a")
    s.alive = [q]
    s.decode_turn(q)
    assert len(q.out) == 2 and q.decode_tokens == 1
    assert series(s, "1") == dict.fromkeys(SERIES, 0)
    sol = series(s, "0")
    assert sol["q27:decode_tokens_total"] == 1 and sol["q27:decode_seconds_total"] > 0
    assert sol["q27:decode_stream_seconds_total"] == sol["q27:decode_seconds_total"]  # one stream
    assert q.decode_tokens_in_prefill == 0 and q.decode_wait_in_prefill_s == 0.0 and q.decode_s_in_prefill == 0.0


def test_a_decode_turn_with_a_prefill_counts_during_and_the_wait(monkeypatch):
    s = sched()
    q = stream("a", last_run=time.time() - 0.5)  # its previous turn ended 0.5 s ago
    p = stream("p", phase=worker.PREFILL)
    s.alive = [q, p]
    s.decode_turn(q)
    dur = series(s, "1")
    assert dur["q27:decode_tokens_total"] == 1 and dur["q27:decode_seconds_total"] > 0
    assert dur["q27:decode_stream_seconds_total"] == dur["q27:decode_seconds_total"]
    assert series(s, "0") == dict.fromkeys(SERIES, 0)
    assert 0.5 <= s.m["q27:decode_wait_during_prefill_seconds_total"] < 0.6
    assert q.decode_tokens_in_prefill == 1 and q.decode_s_in_prefill == dur["q27:decode_seconds_total"]
    assert abs(q.decode_wait_in_prefill_s - s.m["q27:decode_wait_during_prefill_seconds_total"]) < 1e-9


def test_a_stream_that_never_ran_has_no_wait(monkeypatch):
    s = sched()
    q = stream("a", last_run=0.0)
    s.alive = [q, stream("p", phase=worker.PREFILL)]
    s.decode_turn(q)
    assert q.decode_wait_in_prefill_s == 0.0 and s.m["q27:decode_wait_during_prefill_seconds_total"] == 0.0


def test_a_batched_turn_counts_each_stream(monkeypatch):
    s = sched()
    seqs = [stream("a", last_run=time.time() - 0.3), stream("b", last_run=time.time() - 0.3)]
    s.alive = seqs + [stream("p", phase=worker.PREFILL)]
    s.batch_turn(seqs)
    dur = series(s, "1")
    assert dur["q27:decode_tokens_total"] == 2  # one token each
    assert abs(dur["q27:decode_stream_seconds_total"] - 2 * dur["q27:decode_seconds_total"]) < 1e-9
    assert all(q.decode_tokens_in_prefill == 1 for q in seqs)
    assert all(q.decode_s_in_prefill == dur["q27:decode_seconds_total"] for q in seqs)
    assert 0.6 <= s.m["q27:decode_wait_during_prefill_seconds_total"] < 0.8  # two streams, 0.3 s each


def test_a_batched_turn_without_a_prefill_is_solo_time(monkeypatch):
    s = sched()
    seqs = [stream("a"), stream("b")]
    s.alive = seqs
    s.batch_turn(seqs)
    assert series(s, "1") == dict.fromkeys(SERIES, 0)
    sol = series(s, "0")
    assert sol["q27:decode_tokens_total"] == 2 and abs(sol["q27:decode_stream_seconds_total"] - 2 * sol["q27:decode_seconds_total"]) < 1e-9
    assert s.m["q27:decode_wait_during_prefill_seconds_total"] == 0


def test_metrics_names_and_zero_series_are_there():
    s = sched()
    s.tiers, s.max_seqs, s.engine_seqs, s.blocked = None, 2, 2, None
    s.engine.cache_stats = lambda: {"free_pages": 1, "checkpoint_only_pages": 0, "checkpoints": 0, "evicted": 0}
    s.engine.device_memory = lambda: {}
    s.last_active, s.backup_done, s.spec = 0.0, True, False
    m = s.metrics()
    for name in SERIES:
        for p in ("1", "0"):
            assert f'{name}{{during_prefill="{p}"}}' in m
    assert 'q27:decode_wait_during_prefill_seconds_total' in m and 'q27:prefill_turn_seconds_total' in m
    assert m['q27:decode_tokens_total{during_prefill="0"}'] == 0


def test_the_stats_window_turns_the_counters_into_per_stream_speeds():
    """The engine time snapshot carries the decode counters; the window's difference gives the speeds (None without data)."""
    hub = stats.Hub()

    def snap(wall, dec):
        d = dict.fromkeys(stats.DECODE_KEYS, 0.0)
        d.update(dec)
        return {"t": time.time(), "seqs": [], "cache": None, "device": {"free_at_start": 1, "total": 2}, "running": 0,
                "waiting": 0, "blocked": None, "target_seqs": 1,
                "engine_time": {"wall": wall, "seconds": {k: 0.0 for k in ("prefill", "decode", "restore", "spill", "media",
                                                                              "idle", "other")}, "decode": d}}
    hub.set_snapshot(snap(10, {}))
    # 20 s later: 100 tokens in 4 s of one stream while a prefill ran; 300 tokens in 10 s of one stream without one
    hub.set_snapshot(snap(30, {"tokens_1": 100.0, "seconds_1": 4.0, "stream_seconds_1": 8.0, "wait_1": 4.0,
                               "tokens_0": 300.0, "seconds_0": 10.0, "stream_seconds_0": 20.0}))
    d = hub.tick()["engine_time"]["recent"]["decode"]
    assert d["during"]["per_stream_tps"] == 100 / 8 and d["solo"]["per_stream_tps"] == 300 / 20
    assert d["during"]["streams"] == 2.0 and d["during"]["wait_tps"] == 100 / 12
    assert abs(d["ratio_pct"] - (100 / 8) / (300 / 20) * 100) < 1e-9

    empty = stats.decode_speeds({k: 0.0 for k in stats.DECODE_KEYS})
    assert empty["during"]["per_stream_tps"] is None and empty["solo"]["per_stream_tps"] is None
    assert empty["ratio_pct"] is None and empty["during"]["streams"] is None


def test_an_old_snapshot_without_decode_counters_shows_no_data():
    hub = stats.Hub()
    old = {"t": time.time(), "seqs": [], "cache": None, "device": {"free_at_start": 1, "total": 2}, "running": 0,
           "waiting": 0, "blocked": None, "target_seqs": 1,
           "engine_time": {"wall": 5.0, "seconds": {"decode": 5.0, "prefill": 0.0, "restore": 0.0, "spill": 0.0, "media": 0.0,
                                                    "idle": 0.0, "other": 0.0}}}
    hub.set_snapshot(old)
    hub.set_snapshot(dict(old, engine_time=dict(old["engine_time"], wall=9.0)))
    d = hub.tick()["engine_time"]["total"]["decode"]
    assert d["during"]["per_stream_tps"] is None and d["ratio_pct"] is None


def test_the_status_page_has_the_decode_rows():
    for text in ("預填期間每條串流解碼速度", "條平均）", "無預填時每條串流解碼速度", "預填期間 / 平常 = ", 'id="et-pf"',
                 "drawDecodeSplit(w);", "預填期間含等待"):
        assert text in HTML, text
    assert 'const tps = (v) => v == null ? "–" : v.toFixed(1);' in HTML
