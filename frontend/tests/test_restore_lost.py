"""restored_lost (worker.Scheduler.begin / note_lost): a checkpoint the engine restored for a request (restore "restored") that its
prefix_begin did not use (the pool evicted it while the request waited for admission) is counted once, with the tokens that were
loaded for nothing; the request keeps "restored" as its outcome (the trace and the live zero-hit view). With the fake engine of
test_restore.py. No GPU."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import worker  # noqa: E402
from test_restore import GB, Eng, ram_match, sched, seq  # noqa: E402

INCIDENT = 84_721  # the owner's trace: a restored checkpoint of this many tokens, cached 0 at the begin


def lost_key():
    return 'q27:restore_decisions_total{tier="ram",outcome="restored_lost"}'


def restored_request(prefix_cached, pos=INCIDENT, n=84_767, ended="restored"):
    """A request whose restore of `pos` tokens ended (`ended`), admitted, and begun with prefix_begin giving `prefix_cached`."""
    class Lossy(Eng):
        def prefix_begin(self, ids, at=(), spec=False):
            self.sync.append("prefix_begin")
            return prefix_cached

    eng = Lossy(match=ram_match(pos=pos, nbytes=GB), begin=1)
    s = sched(eng)
    a = seq("a", n=n)
    s.waiting.append(a)
    s.admit_waiting()  # starts the restore (room is free)
    assert a.restoring is not None
    eng.finished = [(7, ended == "restored")]
    s.poll_restores()
    assert a.restoring is None and a.restore_outcome == ended
    s.alive.append(s.waiting.popleft())  # admitted
    s.begin(a)
    return s, a


def test_the_incident_is_counted_as_restored_lost_with_its_tokens():
    s, a = restored_request(prefix_cached=0)
    assert s.m[lost_key()] == 1
    assert s.m["q27:restore_lost_tokens_total"] == INCIDENT
    assert s.restore_decisions()["lost_tokens"] == INCIDENT
    assert s.m['q27:restore_decisions_total{tier="ram",outcome="restored"}'] == 1  # the restore itself did finish
    # the request keeps "restored" (the trace, the live zero-hit view), not "restored_lost"
    assert a.restore_outcome == "restored" and a.restore_tier == "ram" and a.restore_match == INCIDENT
    assert a.cached == 0 and a.restore_id is None and a.restore_pos == 0  # (released by begin, as before)


def test_the_live_start_message_says_restored_with_the_match_length():
    s, a = restored_request(prefix_cached=0)
    start = [m for m in s.conn.sent if m[0] == "start"][-1]
    zh = start[2]["zh"]
    assert zh["restore"] == "restored" and zh["restore_tier"] == "ram" and zh["restore_pos"] == INCIDENT and zh["cached"] == 0


def test_boundary_pos_minus_64_is_not_lost_and_pos_minus_65_is_lost():
    s, _ = restored_request(prefix_cached=INCIDENT - 64)
    assert s.m[lost_key()] == 0 and s.m["q27:restore_lost_tokens_total"] == 0
    s, _ = restored_request(prefix_cached=INCIDENT - 65)
    assert s.m[lost_key()] == 1 and s.m["q27:restore_lost_tokens_total"] == 65


def test_a_fully_used_restore_is_not_lost():
    s, a = restored_request(prefix_cached=INCIDENT)
    assert s.m[lost_key()] == 0 and s.m["q27:restore_lost_tokens_total"] == 0 and a.restore_outcome == "restored"


def test_a_failed_restore_and_no_restore_are_not_lost():
    s, _ = restored_request(prefix_cached=0, ended="failed")
    assert s.m[lost_key()] == 0 and s.m["q27:restore_lost_tokens_total"] == 0
    s2 = sched(Eng(match=None))
    b = seq("b", n=84_767)
    s2.waiting.append(b)
    s2.admit_waiting()  # (no match: admitted as usual, nothing to restore)
    assert b.restoring is None and s2.alive == [b]
    s2.begin(b)
    assert s2.m[lost_key()] == 0 and s2.m["q27:restore_lost_tokens_total"] == 0


def test_counted_once_at_the_first_begin_only():
    s, a = restored_request(prefix_cached=0)
    s.begin(a)  # (a later begin of the same request, e.g. after a preemption: not a second loss)
    assert s.m[lost_key()] == 1 and s.m["q27:restore_lost_tokens_total"] == INCIDENT


def test_a_failing_counter_never_changes_the_begin():
    s = sched(Eng(match=None))
    s.restore_counts = object()  # (the decision counters fail: note_restore swallows it)
    c = seq("c", n=84_767)
    c.restore_outcome, c.restore_pos, c.restore_id, c.restore_tier = "restored", INCIDENT, 7, "ram"
    s.note_lost(c, 0, INCIDENT)  # must not raise
    s.alive.append(c)
    s.begin(c)  # begin still starts the request as usual
    assert c.started and c.cached == 0


def test_restored_lost_is_a_begin_outcome_outside_the_per_check_decisions():
    assert "restored_lost" in worker.RESTORE_OUTCOMES
    assert "restored_lost" not in worker.RESTORE_DECISIONS and "restored_lost" not in worker.RESTORE_ENDS
    snap = sched(Eng(match=None)).restore_decisions()
    assert "restored_lost" in snap["outcomes"] and snap["lost_tokens"] == 0
