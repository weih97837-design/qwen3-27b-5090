"""The shared-prefix depth (tools/zero_hit.py shared_tokens): synthetic chains (0, 1, 15, 16 and 600 blocks), the same-agent and
other-agent preference, the bounded candidate search (checked against a brute-force search), the ring bound and the memory, the
offline summary and its renderer, and old traces without a chain. No engine, no server."""

import array
import json
import os
import pathlib
import random
import sys

import pytest

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))                # tools
sys.path.insert(0, str(HERE.parents[2] / "frontend"))   # request_trace (chain_bytes, block_chain)

import request_trace as rt  # noqa: E402
import trace_summary  # noqa: E402
import zero_hit as zh  # noqa: E402

BLOCK = zh.BLOCK


def ids(seed, n):
    r = random.Random(seed)
    return [r.randrange(1, 150000) for _ in range(n)]


def chain(prompt):
    return rt.chain_bytes(array.array("i", prompt).tobytes())


def rec(ts, agent, prompt, cached=0):
    """A normalized record as from_req makes it (the trace's own block list)."""
    blocks = rt.block_chain(None, data=array.array("i", prompt).tobytes())[0]
    return zh.from_req({"t": "req", "ts": ts, "agent": agent, "prompt_tokens": len(prompt), "cached": cached, "blocks": blocks})


def synth(ts, agent, blob, prompt=5000):
    """A record with a given packed chain (no real prompt: for the ring and the search)."""
    return {"ts": float(ts), "agent": agent, "prompt_tokens": prompt, "cached": 0, "h0": blob[:8].hex() if blob else None,
            "h15": None, "restore": None, "restore_tier": None, "restore_pos": None, "chain": blob}


A = ids(1, 6000)                       # the base prompt
B = A[:4096] + ids(2, 1904)            # shares exactly 16 blocks (4096 tokens) with A
C = A[:4095] + ids(3, 1905)            # shares 15 full blocks and 255 tokens of the 16th: 15 blocks = 3840
D = A[:256] + ids(4, 5744)             # shares exactly one block
E = ids(5, 5000)                       # nothing in common
G = ids(7, 160000)
H = G[:600 * BLOCK] + ids(8, 1000)     # shares 600 blocks (153,600 tokens) with G


def shared_of(c, record):
    return c.feed_full(record)[1]


# ------------------------------------------------------------------ the packed chain and the common prefix

def test_chain_bytes_is_the_block_chain_packed_and_capped():
    for n in (4096, 4201, 300, 262144 + 999):
        p = ids(n, n)
        hexes = rt.block_chain(p)[0]
        packed = chain(p)
        assert len(packed) == 8 * min(len(hexes), rt.CHAIN_BLOCKS)
        assert [packed[i:i + 8].hex() for i in range(0, len(packed), 8)] == hexes[:rt.CHAIN_BLOCKS]


def test_the_chain_constants_agree_with_the_engine_side():
    assert rt.CHAIN_MIN_TOKENS == zh.THRESHOLD and rt.CHAIN_BLOCKS == zh.CHAIN_BLOCKS == 1024


def test_common_blocks_matches_an_element_wise_scan():
    r = random.Random(5)
    for _ in range(300):
        n = r.randrange(0, 40)
        base = [bytes([r.randrange(2)]) * 8 for _ in range(n)]
        other = base[:r.randrange(0, n + 1)] + [bytes([r.randrange(2, 4)]) * 8 for _ in range(r.randrange(0, 40))]
        a, b = b"".join(base), b"".join(other)
        naive = 0
        for x, y in zip(base, other):
            if x != y:
                break
            naive += 1
        assert zh.common_blocks(a, b) == naive


def test_common_blocks_of_empty_and_unequal_lengths():
    assert zh.common_blocks(b"", b"x" * 8) == 0 and zh.common_blocks(b"x" * 8, b"x" * 8) == 1
    assert zh.common_blocks(b"x" * 24, b"x" * 8) == 1


# ------------------------------------------------------------------ the shared depth: 0, 1, 15, 16 and 600 blocks

def test_the_first_request_shares_nothing():
    c = zh.Classifier(window_start=0)
    assert shared_of(c, rec(1000, "a", A)) == {"shared_tokens": 0, "shared_with": "none", "shared_age_s": None,
                                               "shared_tokens_pct": 0.0}


def test_no_common_block_is_zero_with_an_age_of_none():
    c = zh.Classifier(window_start=0)
    c.feed_full(rec(1000, "a", A))
    s = shared_of(c, rec(1100, "a", E))
    assert (s["shared_tokens"], s["shared_with"], s["shared_age_s"]) == (0, "none", None)


def test_exactly_one_block_shared_is_256_tokens():
    c = zh.Classifier(window_start=0)
    c.feed_full(rec(1000, "a", A))
    s = shared_of(c, rec(1100, "a", D))
    assert s["shared_tokens"] == BLOCK and s["shared_with"] == "same_agent" and s["shared_age_s"] == 100.0
    assert s["shared_tokens_pct"] == round(BLOCK / len(D), 4)


def test_sixteen_blocks_are_4096_and_fifteen_blocks_are_3840():
    c = zh.Classifier(window_start=0)
    c.feed_full(rec(1000, "a", A))
    assert shared_of(c, rec(1100, "a", B))["shared_tokens"] == 4096
    c2 = zh.Classifier(window_start=0)
    c2.feed_full(rec(1000, "a", A))
    assert shared_of(c2, rec(1100, "a", C))["shared_tokens"] == 3840   # 255 tokens of the 16th block do not count


def test_six_hundred_blocks_shared_is_153600_tokens():
    c = zh.Classifier(window_start=0)
    c.feed_full(rec(1000, "a", G))
    s = shared_of(c, rec(1010, "b", H))
    assert s["shared_tokens"] == 600 * BLOCK == 153600 and s["shared_with"] == "other_agent"
    assert s["shared_tokens_pct"] == round(153600 / len(H), 4) and s["shared_age_s"] == 10.0


def test_the_shared_depth_is_the_same_for_a_zero_hit_request_and_a_hit_is_not_classified():
    c = zh.Classifier(window_start=0)
    assert c.feed_full(rec(1000, "a", A, cached=4096)) == (None, None)  # a hit: no classification, no shared depth
    assert c.feed_full(rec(1100, "a", B, cached=0))[1]["shared_tokens"] == 4096   # but it is history


def test_a_record_without_a_chain_gives_none_everywhere():
    c = zh.Classifier(window_start=0)
    c.feed_full(synth(1000, "a", chain(A)))
    row, s = c.feed_full({"ts": 1100.0, "agent": "a", "prompt_tokens": 5000, "cached": 0, "h0": None, "h15": None,
                          "restore": None, "restore_tier": None, "restore_pos": None})
    assert row is not None and s == {"shared_tokens": None, "shared_with": None, "shared_age_s": None, "shared_tokens_pct": None}


# ------------------------------------------------------------------ same agent or other agent: the longest wins, ties go to the same

def test_the_longest_common_prefix_wins_even_from_another_agent():
    c = zh.Classifier(window_start=0)
    c.feed_full(rec(1000, "a", A[:5 * BLOCK] + ids(20, 2000)))     # same agent, 5 blocks
    c.feed_full(rec(1050, "x", A[:10 * BLOCK] + ids(21, 2000)))    # other agent, 10 blocks
    s = shared_of(c, rec(1100, "a", A[:10 * BLOCK] + ids(22, 2000)))
    assert (s["shared_tokens"], s["shared_with"], s["shared_age_s"]) == (10 * BLOCK, "other_agent", 50.0)


def test_a_tie_prefers_the_same_agent_even_when_the_other_is_more_recent():
    c = zh.Classifier(window_start=0)
    c.feed_full(rec(1000, "a", A[:10 * BLOCK] + ids(30, 2000)))    # same agent, 10 blocks, older
    c.feed_full(rec(1050, "x", A[:10 * BLOCK] + ids(31, 2000)))    # other agent, 10 blocks, newer
    s = shared_of(c, rec(1100, "a", A[:10 * BLOCK] + ids(32, 2000)))
    assert (s["shared_tokens"], s["shared_with"], s["shared_age_s"]) == (10 * BLOCK, "same_agent", 100.0)


def test_a_tie_between_two_of_the_same_kind_prefers_the_more_recent():
    c = zh.Classifier(window_start=0)
    c.feed_full(rec(1000, "x", A[:3 * BLOCK] + ids(40, 4000)))
    c.feed_full(rec(1050, "y", A[:3 * BLOCK] + ids(41, 4000)))
    s = shared_of(c, rec(1100, "z", A[:3 * BLOCK] + ids(42, 4000)))
    assert (s["shared_with"], s["shared_age_s"]) == ("other_agent", 50.0)


def test_the_same_agent_is_searched_even_without_the_same_first_block():
    """A request whose first block is new is still compared with its own agent's recent requests (their first block differs too, so
    the result is 0 here), and with nothing else."""
    c = zh.Classifier(window_start=0)
    c.feed_full(rec(1000, "a", E))
    assert shared_of(c, rec(1100, "a", A))["shared_tokens"] == 0


# ------------------------------------------------------------------ the bounds: the ring, the candidates, the memory

def test_the_ring_keeps_only_full_cap_chains_and_the_candidate_maps_stay_within_their_limits():
    c = zh.Classifier(window_start=0, full_cap=5)
    for i in range(30):
        c.feed_full(synth(1000 + i, f"a{i % 3}", chain(ids(100 + i, 4 * BLOCK))))
    assert len(c.ring) == 5 and len(c.by_h0) <= 5
    assert all(len(d) <= zh.CAND_AGENT for d in c.by_agent.values()) and sum(len(d) for d in c.by_agent.values()) <= 5


def test_an_earlier_chain_that_left_the_ring_is_not_compared_any_more():
    c = zh.Classifier(window_start=0, full_cap=1)
    c.feed_full(rec(1000, "a", A))
    c.feed_full(rec(1001, "z", ids(99, 5000)))                       # pushes A's chain out of the ring
    assert shared_of(c, rec(1002, "b", B))["shared_tokens"] == 0     # (A is out: nothing shared is found)
    assert shared_of(c, rec(1003, "b", B))["shared_tokens"] == 23 * BLOCK  # (B itself is in the ring now: 6000 tokens = 23 blocks)


def test_the_candidates_are_the_last_eight_of_the_agent_and_the_last_32_with_the_same_first_block():
    c = zh.Classifier(window_start=0, full_cap=512)
    old = A[:16 * BLOCK] + ids(50, 100)                              # the only one with 16 shared blocks: 40 requests ago
    c.feed_full(rec(1000, "old", old))
    for i in range(40):                                              # 40 later requests share only the first block
        c.feed_full(rec(1001 + i, f"n{i}", A[:BLOCK] + ids(60 + i, 4000)))
    s = shared_of(c, rec(2000, "q", A[:16 * BLOCK] + ids(99, 100)))
    assert s["shared_tokens"] == BLOCK                               # (beyond the 32 most recent with that first block)
    c2 = zh.Classifier(window_start=0, full_cap=512)
    c2.feed_full(rec(1000, "old", old))
    for i in range(31):
        c2.feed_full(rec(1001 + i, f"n{i}", A[:BLOCK] + ids(60 + i, 4000)))
    assert shared_of(c2, rec(2000, "q", A[:16 * BLOCK] + ids(99, 100)))["shared_tokens"] == 16 * BLOCK


def test_memory_of_the_ring_is_about_three_kilobytes_per_long_request():
    c = zh.Classifier(window_start=0)
    for i in range(zh.FULL_CAP + 88):
        c.feed_full(synth(1000 + i, f"ag{i % 50}", os.urandom(8 * 400)))   # 400 blocks (about 100K tokens) each
    assert len(c.ring) == zh.FULL_CAP == 512
    total = sum(len(e["chain"]) for e in c.ring)
    assert total == 512 * 8 * 400                                  # about 1.6 MB of chains (the bound: 512 x 8 KB = 4 MB)
    assert total <= 2 * 1024 * 1024


def test_random_histories_agree_with_a_brute_force_search():
    """The bounded candidate search finds the same best prefix as a search over every request of the ring, with the rules of the
    candidate set (the same agent's last CAND_AGENT and the last CAND_H0 with the same first block)."""
    r = random.Random(11)
    firsts = [os.urandom(8), os.urandom(8)]
    for trial in range(25):
        c = zh.Classifier(window_start=0, full_cap=r.randrange(3, 40))
        for i in range(r.randrange(20, 120)):
            k = r.randrange(0, 6)
            blob = firsts[r.randrange(2)] + b"".join(bytes([r.randrange(3)]) * 8 for _ in range(k))
            blob += os.urandom(8 * r.randrange(0, 4))
            ag = f"g{r.randrange(4)}"
            ts = 1000.0 + i
            ring = list(c.ring)
            cands = [e for e in ring if e["agent"] == ag][-zh.CAND_AGENT:]
            cands += [e for e in ring if e["chain"][:8] == blob[:8]][-zh.CAND_H0:]
            want = None
            for e in {id(e): e for e in cands}.values():
                key = (zh.common_blocks(blob, e["chain"]), e["agent"] == ag, e["seq"])
                want = key if want is None or key > want else want
            got = shared_of(c, synth(ts, ag, blob))
            if want is None or want[0] == 0:
                assert got["shared_tokens"] == 0, trial
            else:
                assert got["shared_tokens"] == want[0] * BLOCK, trial
                assert got["shared_with"] == ("same_agent" if want[1] else "other_agent"), trial


# ------------------------------------------------------------------ the offline path: the trace's blocks, summaries, the renderer

def test_from_req_keeps_the_packed_chain_and_an_old_trace_has_none():
    r = rec(1000, "a", A)
    assert r["chain"] == chain(A)[:8 * len(rt.block_chain(A)[0])]
    old = zh.from_req({"t": "req", "ts": 1, "agent": "a", "prompt_tokens": 5000, "cached": 0, "blocks": []})
    assert "chain" not in old
    assert zh.from_req({"t": "req", "ts": 1, "agent": "a", "prompt_tokens": 5000, "cached": 0})["h0"] is None


def test_from_req_caps_the_chain_at_1024_blocks():
    big = {"t": "req", "ts": 1, "agent": "a", "prompt_tokens": 300000, "cached": 0,
           "blocks": ["00" * 8] * 1100}
    assert len(zh.from_req(big)["chain"]) == 8 * 1024


def test_the_offline_summary_gives_shares_medians_savable_tokens_and_example_fields():
    recs = [rec(1000, "a", A), rec(1100, "a", B), rec(1200, "b", C, cached=0), rec(2000, "c", E)]
    z = zh.summarize(recs, window_start=0)
    assert z["full_cap"] == zh.OFFLINE_FULL_CAP
    assert z["reasons"]["other"]["count"] == 1                       # C: its 16th block differs, so it is not "evicted"
    assert z["reasons"]["other"]["median_shared_tokens"] == 3840 and z["reasons"]["other"]["savable_tokens"] is None
    evicted = z["reasons"]["evicted_or_missed"]
    assert evicted["count"] == 1 and evicted["median_shared_tokens"] == 4096 and evicted["savable_tokens"] == 4096
    assert z["reasons"]["first_seen"]["savable_tokens"] is None
    ex = z["examples"]["evicted_or_missed"]
    assert [x["shared_tokens"] for x in ex] == [4096] and ex[0]["shared_with"] == "same_agent"
    assert set(ex[0]) >= {"shared_age_s", "shared_tokens_pct", "shared_with", "shared_tokens"}


def test_the_offline_summary_treats_a_trace_without_chains_as_none():
    recs = [zh.from_req({"t": "req", "ts": 1000 + i, "agent": f"a{i}", "prompt_tokens": 5000, "cached": 0}) for i in range(3)]
    z = zh.summarize(recs, window_start=0)
    assert z["zero_hit"] == 3
    assert z["reasons"]["window_start"]["median_shared_tokens"] is None


def test_median_shared_tokens_of_a_reason_is_the_median_of_its_requests():
    """H shares 600 blocks with G (evicted: the same 16th block), and G3 shares 100 blocks with G: the median is (153600 + 25600) / 2."""
    G3 = G[:100 * BLOCK] + ids(12, 5000)
    z = zh.summarize([rec(1000, "a", G), rec(1010, "b", H), rec(1020, "c", G3)], window_start=0)
    ev = z["reasons"]["evicted_or_missed"]
    assert ev["count"] == 2 and ev["median_shared_tokens"] == (153600 + 25600) / 2
    assert ev["savable_tokens"] == 153600 + 25600


def test_live_and_offline_agree_on_the_shared_depth_fields():
    recs = [rec(1000, "a", A), rec(1100, "a", B), rec(1200, "b", C), rec(1300, "b", H)]
    cls = zh.Classifier(window_start=1000)
    want = [cls.feed_full(r)[1] for r in recs]
    live = zh.Live(1000.0)
    for r in recs:
        live.observe(r)
    got = live.snapshot(now=1300.0)["recent"]
    assert [{k: e[k] for k in want[0]} for e in got] == want          # the same numbers, every zero-hit request
    assert [e["shared_tokens"] for e in got] == [0, 4096, 3840, 0]
    assert live.snapshot(now=1.0)["shared"]["evicted_or_missed"] == {
        "median_shared_tokens": 4096, "savable_tokens": 4096}
    assert live.snapshot(now=1.0)["shared"]["other"] == {"median_shared_tokens": 3840, "savable_tokens": None}


def test_trace_summary_prints_and_emits_the_shared_depth(tmp_path, capsys):
    p = tmp_path / "trace-q27-1.jsonl"
    lines = [{"t": "hdr", "version": 1, "block_tokens": BLOCK, "ts": 1000.0}]
    for ts, ag, prompt in ((1000.0, "a", A), (1100.0, "a", B)):
        lines.append({"t": "req", "ts": ts, "agent": ag, "prompt_tokens": len(prompt), "cached": 0, "reusable": 0,
                      "blocks": rt.block_chain(None, data=array.array("i", prompt).tobytes())[0], "restore": "not_checked"})
    lines.append({"t": "req", "ts": 1200.0, "agent": "old", "prompt_tokens": 5000, "cached": 0, "reusable": 0})  # (no blocks)
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    assert trace_summary.main(["--json", str(p)]) == 0
    j = json.loads(capsys.readouterr().out)
    ev = j["zero_hit"]["reasons"]["evicted_or_missed"]
    assert ev["median_shared_tokens"] == 4096 and ev["savable_tokens"] == 4096
    assert j["zero_hit"]["examples"]["evicted_or_missed"][0]["shared_tokens"] == 4096
    assert trace_summary.main([str(p)]) == 0
    out = capsys.readouterr().out
    assert "共用前綴" in out and "可省" in out and "共用前綴 token" in out
