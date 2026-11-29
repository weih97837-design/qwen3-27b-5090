"""Restore deferral (worker.Scheduler.maybe_restore / admit_reason): a request the admission would hold even with its restored prefix
counted gets no background restore, so no checkpoint is held in the engine while it waits for room. The check is not consumed (it
is made again after RESTORE_DEFER_RECHECK) and nothing but the q27:restore_deferred_total{reason} counter is recorded. With the fake engine
of test_restore.py. No GPU."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import worker  # noqa: E402
from test_restore import GB, Clock, Eng, ram_match, sched, seq  # noqa: E402


def pool(free):
    return {"free_pages": free, "checkpoint_only_pages": 0, "park_pages": 171, "checkpoints": 0, "evicted": 0}


def busy(free, pos=10_000, begin=1):
    """A scheduler with one running request and a waiting one (20,000 tokens) whose RAM match covers `pos` tokens. KV admission on:
    with `free` pages the newcomer's remaining prompt (20,000 - pos tokens) does not fit next to the runner unless free is large."""
    eng = Eng(match=ram_match(pos=pos, nbytes=GB), begin=begin)
    eng.cache_stats = lambda: pool(free)
    s = sched(eng)
    s.admit_kv = True
    run = seq("r", n=64)
    run.started, run.fed = True, 64
    s.alive = [run]
    a = seq("a", n=20_000)
    s.waiting.append(a)
    return eng, s, a, run


def clock(monkeypatch):
    clk = Clock()
    monkeypatch.setattr(worker.time, "time", clk)
    return clk


def test_a_request_the_admission_holds_starts_no_restore(monkeypatch):
    clock(monkeypatch)
    eng, s, a, run = busy(free=100)
    s.admit_waiting()
    assert eng.begin_calls == [] and not s.restores and a.restoring is None
    assert a.restore_checked is False and list(s.waiting) == [a] and s.alive == [run] and s.blocked == "kv"
    assert s.m['q27:restore_deferred_total{reason="kv"}'] == 1
    # nothing decided yet: no match counted, no start, no outcome on the request
    assert not any(k.startswith("q27:restore_decisions_total") for k in s.m) and a.restore_outcome is None


def test_once_room_appears_the_restore_starts(monkeypatch):
    clk = clock(monkeypatch)
    eng, s, a, run = busy(free=100)
    s.admit_waiting()
    eng.cache_stats = lambda: pool(10_000)
    clk.t += worker.RESTORE_DEFER_RECHECK
    s.admit_waiting()
    assert eng.begin_calls == [7] and a.restoring is not None and a.restore_outcome == "started"
    assert s.m['q27:restore_decisions_total{tier="ram",outcome="started"}'] == 1
    assert s.m['q27:restore_decisions_total{tier="ram",outcome="matched"}'] == 1
    assert s.m['q27:restore_deferred_total{reason="kv"}'] == 1  # (counted once for the stay)


def test_the_helper_touches_no_bookkeeping(monkeypatch):
    clock(monkeypatch)
    eng, s, a, run = busy(free=100)
    s.admit_waiting()
    before = (s.held_until, s.blocked, dict(s.m), list(s.conn.sent), a.held, a.held_reason, s.restore_counts, s.restores,
              a.restore_defer_reason, a.restore_checked, eng.match_calls[:], len(s.waiting), len(s.alive))
    assert s.admit_reason(a, cached=10_000) == "kv" and s.admit_reason(a, cached=0) == "kv"
    assert s.admit_reason(a) == "kv"
    after = (s.held_until, s.blocked, dict(s.m), list(s.conn.sent), a.held, a.held_reason, s.restore_counts, s.restores,
             a.restore_defer_reason, a.restore_checked, eng.match_calls[:], len(s.waiting), len(s.alive))
    assert before == after
    # with nothing running the first request always starts
    s.alive = []
    assert s.admit_reason(a, cached=0) is None
    # the speed reason is told apart from kv
    s.alive, s.admit_kv, s.min_tps = [run], False, 50.0
    s.rates = {1: (100, 1.0), 2: (100, 10.0)}  # 2 requests decoding: 10 tok/s each, below the minimum
    assert s.admit_reason(a, cached=0) == "speed"


def test_admit_keeps_its_bookkeeping_through_the_helper(monkeypatch):
    clock(monkeypatch)
    eng, s, a, run = busy(free=100)
    assert s.admit(a) is False
    assert s.blocked == "kv" and a.held and a.held_reason == "kv" and s.m['q27:admission_waits_total{reason="kv"}'] == 1
    assert s.held_until[0] is a


def test_a_deferred_request_is_checked_again_only_after_adimit_recheck(monkeypatch):
    clk = clock(monkeypatch)
    eng, s, a, run = busy(free=100)
    s.admit_waiting()
    checks = len(eng.match_calls)
    for _ in range(200):  # the same instant: the scheduler loop runs many times
        s.admit_waiting()
    assert len(eng.match_calls) == checks  # no spill_match (and no cache_stats from the restore check) in between
    clk.t += worker.RESTORE_DEFER_RECHECK / 2
    s.admit_waiting()
    assert len(eng.match_calls) == checks
    clk.t += worker.RESTORE_DEFER_RECHECK / 2
    s.admit_waiting()
    assert len(eng.match_calls) == checks + 1  # checked again once the interval is over
    assert s.m['q27:restore_deferred_total{reason="kv"}'] == 1  # still one stay, one reason


def test_the_reason_changing_is_counted_again(monkeypatch):
    clk = clock(monkeypatch)
    eng, s, a, run = busy(free=100)
    s.admit_waiting()
    s.admit_kv = False
    s.min_tps = 50.0
    s.rates = {1: (100, 1.0), 2: (100, 10.0)}  # now only the speed rule holds it
    clk.t += worker.RESTORE_DEFER_RECHECK
    s.admit_waiting()
    assert s.m['q27:restore_deferred_total{reason="kv"}'] == 1 and s.m['q27:restore_deferred_total{reason="speed"}'] == 1


def test_a_request_with_no_match_is_not_deferred(monkeypatch):
    clock(monkeypatch)
    eng, s, a, run = busy(free=100)
    eng.match = None
    s.admit_waiting()
    assert a.restore_checked is True and s.m['q27:restore_decisions_total{tier="none",outcome="no_match"}'] == 1
    assert not any(k.startswith("q27:restore_deferred_total") for k in s.m)


def test_a_joined_request_is_not_joined_while_it_would_be_held(monkeypatch):
    """Race: a second request for an entry that is already loading. Joining keeps the checkpoint held for it too, so a request the
    admission would hold does not join; it joins when the admission lets it in while the load is still going. (A load that ended
    meanwhile is started again for it, as a new request for a RAM entry always was: a known cost, not changed here.)"""
    clk = clock(monkeypatch)
    eng, s, a, run = busy(free=10**6)
    s.admit_waiting()  # a starts the restore (room)
    assert a.restoring is not None and eng.begin_calls == [7]
    eng.cache_stats = lambda: pool(100)  # the pool fills up while it loads
    b = seq("b", n=20_000)
    s.waiting.append(b)
    clk.t += worker.RESTORE_DEFER_RECHECK
    s.admit_waiting()
    assert b.restoring is None and b not in s.alive and eng.begin_calls == [7]
    assert s.m['q27:restore_deferred_total{reason="kv"}'] == 1
    # the room is back while a's load is still going: b joins it (no second restore of the entry)
    eng.cache_stats = lambda: pool(10**6)
    clk.t += worker.RESTORE_DEFER_RECHECK
    s.admit_waiting()
    assert eng.begin_calls == [7] and b.restoring is not None and s.m['q27:restore_decisions_total{tier="ram",outcome="joined"}'] == 1
    assert s.m['q27:restore_deferred_total{reason="kv"}'] == 1


def test_unchanged_when_room_is_free(monkeypatch):
    clock(monkeypatch)
    eng, s, a, run = busy(free=10**6)
    s.admit_waiting()
    assert eng.begin_calls == [7] and a.restoring is not None  # started as before
    assert not any(k.startswith("q27:restore_deferred_total") for k in s.m)
