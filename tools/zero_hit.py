"""Zero-hit requests: a prompt of at least THRESHOLD tokens whose prefix cache hit nothing (cached == 0), and why (docs/request-trace.md,
"零命中請求").

Shared by tools/trace_summary.py (offline: the req events of a trace, in time order) and the server (live: frontend/stats.py feeds
every request that began, with its first block hashes, when it finishes). Stdlib only, no engine.

Each zero-hit request gets exactly one reason, evaluated in this order:
  restore_lost              the engine loaded a spilled (RAM or SSD) checkpoint covering >= THRESHOLD tokens of this prompt (restore
                            "restored"), and the request still began without it (cached < restore_pos - LOST_SLACK): the checkpoint was
                            evicted while the request waited for admission. Evaluated first: it is the most actionable case
  restore_declined          the engine found a spilled (RAM or SSD) entry covering >= THRESHOLD tokens of this prompt and did not use
                            it: the restore outcome is one of DECLINED (not_worth_loading, no_kv_room, ...). A match shorter than
                            THRESHOLD (a tiny one the engine rightly declined) or an unknown match length is not this reason. The
                            engine's evidence beats the history guesses below, and it holds in the window start too
  first_seen                the agent has no earlier request in the window and its first block hash was never seen there
  agent_returned_after_gap  the agent's previous request is more than GAP_S seconds earlier
  diverged_early            the agent's previous request is within GAP_S, but none of the agent's earlier requests shares a
                            THRESHOLD-token prefix with this one (the prompt changed at the start)
  evicted_or_missed         an earlier request shares a THRESHOLD-token prefix, yet nothing was cached: the cache failed
  other                     none of the above
window_start: a would-be first_seen within the first WINDOW_S seconds of the window. The history before the window is unknown, so
that is counted apart and not as first_seen.

Prefixes are compared with the chained block hashes (request_trace.block_chain, BLOCK tokens per block): a prefix of THRESHOLD tokens
is the same as its PREFIX_BLOCKS-th chain hash being equal, because each chain hash covers everything before it. Nothing else is
needed, so a record keeps only: agent, first block hash (h0), PREFIX_BLOCKS-th block hash (h15), prompt length, cached tokens, time.

Shared depth (shared_tokens): how far a zero-hit prompt agrees with its most similar earlier request, to the token position where
they diverge (rounded down to BLOCK). The engine sends the full chain (8 bytes a block, CHAIN_BLOCKS at most) of every prompt of
THRESHOLD tokens or more; the classifier keeps those of the last `full_cap` such requests (FULL_CAP live, OFFLINE_FULL_CAP offline) and
compares the zero-hit one with its candidates: the same agent's last CAND_AGENT and up to CAND_H0 requests with the same first block.
The longest common prefix wins; a tie goes to the same agent, then to the more recent one. Chains are chained hashes, so "block k
equal" means "the first k blocks equal" and the common prefix is found by binary search (common_blocks). A record without a chain
(an old trace, a short prompt) gets None for these fields.

Memory and time per request are bounded: the classifier keeps the last `cap` requests (hashes only), one last-seen time per agent
(LRU, agent_cap), and is O(1) per request. A request whose earlier sharing request left that window is classified without it.
"""

import collections
import threading

BLOCK = 256                      # tokens per block hash (request_trace.BLOCK)
THRESHOLD = 4096                 # "a long prompt" and "a shared prefix" in tokens
PREFIX_BLOCKS = THRESHOLD // BLOCK
BIG = 16384                      # the subset of very long prompts (trace_summary's long_zero_hit_share uses this)
GAP_S = 600.0                    # an agent's gap that makes it a returning one
WINDOW_S = 300.0                 # the start of a window whose earlier history is unknown
CAP = 4096                       # requests kept by the live classifier (the server)
OFFLINE_CAP = 65536              # requests kept by trace_summary (a whole trace is read, so it looks further back)
AGENT_CAP = 4096                 # agents with a last-seen time kept (LRU)
RING = 200                       # zero-hit requests kept by the live view
EXAMPLES = 10                    # examples per reason in the offline summary
TOP_AGENTS = 10                  # agents in the live agents_top
# Restore outcomes (frontend/worker.py RESTORE_OUTCOMES) that mean "the entry was found and not used". Not here: no_match / not_checked
# (no entry), matched / started / joined (still in progress when the request began), restored (used, or lost: restore_lost),
# sync_restored (used), restored_lost (the begin-time counter: the request keeps "restored").
DECLINED = frozenset(("not_worth_loading", "no_kv_room", "spill_room_refused", "skipped_busy", "chunk_missing", "damaged",
                      "begin_refused", "lookup_failed", "failed", "timed_out"))
TIERS = ("ram", "ssd")
LOST_SLACK = 64                  # tokens: a restored checkpoint used all but this much (less than a page) is not lost (PAGE of worker.py)
REASONS = ("restore_lost", "restore_declined", "first_seen", "agent_returned_after_gap", "diverged_early", "evicted_or_missed", "other", "window_start")
CHAIN_BLOCKS = 1024              # the chain kept per request (request_trace.CHAIN_BLOCKS: 262,144 tokens)
FULL_CAP = 512                   # live: the requests with a full chain kept for the shared-depth search (about 3 KB each)
OFFLINE_FULL_CAP = 2048          # trace_summary: the same, over a whole trace
CAND_AGENT = 8                   # the same agent's last requests compared for the shared depth
CAND_H0 = 32                     # requests with the same first block compared (the most recent)
SHARED_NONE = {"shared_tokens": None, "shared_with": None, "shared_age_s": None, "shared_tokens_pct": None}
OFF = ("0", "off", "false", "no", "none")  # the ZERO_HIT_STATS values that turn the live view off (as REQUEST_TRACE, any case)


def enabled(env):
    """The live view (ZERO_HIT_STATS) is on unless the value is an off value or empty (request_trace.resolve_target's rule)."""
    v = env.get("ZERO_HIT_STATS")
    if v is None:
        return True
    return v.strip().lower() not in ("",) + OFF


def from_req(r):
    """The record of a trace "req" event (None for other events). Missing or short block lists give None hashes; the chain ("chain",
    packed 8 B a block) is kept only when the event has its blocks."""
    if r.get("t") != "req":
        return None
    blocks = r.get("blocks") or []
    return {"ts": float(r["ts"]), "agent": r.get("agent"), "prompt_tokens": int(r.get("prompt_tokens") or 0),
            "cached": r.get("cached"), "h0": blocks[0] if blocks else None,
            "h15": blocks[PREFIX_BLOCKS - 1] if len(blocks) >= PREFIX_BLOCKS else None,
            "restore": r.get("restore"), "restore_tier": r.get("restore_tier"), **_extra(r), **_chain_of(blocks)}


def _chain_of(blocks):
    """{"chain": packed bytes} from a trace's hex block list (the first CHAIN_BLOCKS); {} when there is none."""
    if not blocks:
        return {}
    return {"chain": bytes.fromhex("".join(blocks[:CHAIN_BLOCKS]))}


def common_blocks(a, b):
    """The number of leading blocks two packed chains share (8 bytes a block). Chained hashes: block k equal implies blocks 0..k equal,
    so the equal-prefix test is monotone and a binary search finds the first difference."""
    n = min(len(a), len(b)) // 8
    if n == 0 or a[:8] != b[:8]:
        return 0
    lo, hi = 1, n                       # lo blocks are known equal
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:8 * mid] == b[:8 * mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def lost(rec):
    """True when a checkpoint the engine restored for this request (restore "restored", tier ram or ssd, covering >= THRESHOLD tokens:
    restore_pos) was not used by its prefix_begin: cached < restore_pos - LOST_SLACK (restore_pos and cached must be known)."""
    pos, cached = rec.get("restore_pos"), rec.get("cached")
    return (rec.get("restore_tier") in TIERS and rec.get("restore") == "restored"
            and isinstance(pos, int) and not isinstance(pos, bool) and pos >= THRESHOLD
            and isinstance(cached, int) and not isinstance(cached, bool) and cached < pos - LOST_SLACK)


def declined(rec):
    """True when the engine found an entry (tier ram or ssd) covering >= THRESHOLD tokens (restore_pos: the match's length, None when
    unknown) and its restore outcome is a declined one (DECLINED)."""
    pos = rec.get("restore_pos")
    return (rec.get("restore_tier") in TIERS and rec.get("restore") in DECLINED
            and isinstance(pos, int) and not isinstance(pos, bool) and pos >= THRESHOLD)


EXTRA = ("restore_pos", "est_load_s", "est_recompute_s")  # the matched length and the decision numbers, when known (None else)


def _extra(r):
    return {k: r.get(k) for k in EXTRA}


def _row(reason, gap=None, earlier=None):
    return {"reason": reason, "gap_s": None if gap is None else round(gap, 3),
            "earlier_age_s": None if earlier is None else round(earlier, 3)}


def _dec(c, k):
    c[k] -= 1
    if c[k] <= 0:
        del c[k]


class Classifier:
    """Feed records in time order (feed returns the classification of a zero-hit request, else None; it always records the request
    as history). feed_full also returns the shared depth of a zero-hit request (a dict: shared_tokens, shared_with, shared_age_s,
    shared_tokens_pct; None when it is not a zero-hit request). window_start: the start of the window (default: the first record's
    ts). full_cap: the requests with a full chain kept for the shared-depth search."""

    def __init__(self, window_start=None, cap=CAP, agent_cap=AGENT_CAP, gap_s=GAP_S, window_s=WINDOW_S, full_cap=FULL_CAP):
        self.t0, self.cap, self.agent_cap, self.gap_s, self.window_s = window_start, cap, agent_cap, gap_s, window_s
        self.hist = collections.deque()                  # (agent, h0, h15) of the last `cap` requests
        self.h0 = collections.Counter()                  # h0 -> requests in hist
        self.h15 = {}                                    # h15 -> [requests in hist, last ts]
        self.pair = collections.Counter()                # (agent, h15) -> requests in hist
        self.last = collections.OrderedDict()            # agent -> ts of its last request (LRU, agent_cap)
        # the full chains of the last `full_cap` requests with a prompt of THRESHOLD tokens or more (entries: dicts, ring order):
        # by_agent / by_h0 hold references to the newest CAND_AGENT / CAND_H0 of them (each is the ring's oldest-first suffix, so an
        # entry leaving the ring is always the front of its deque, when it is in one)
        self.full_cap, self.seq = full_cap, 0
        self.ring = collections.deque()
        self.by_agent = {}
        self.by_h0 = {}

    def feed(self, rec):
        return self.feed_full(rec)[0]

    def feed_full(self, rec):
        """(the reason row of a zero-hit request or None, its shared depth or None): see the class doc."""
        if self.t0 is None:
            self.t0 = rec["ts"]
        out = shared = None
        if rec.get("cached") == 0 and rec["prompt_tokens"] >= THRESHOLD:
            out = self._classify(rec)
            if out is not None:
                shared = self._shared(rec)
        self._add(rec)
        return out, shared

    def _shared(self, rec):
        """The longest common prefix of the chain with the candidates (the same agent's recent long requests and those with the same
        first block), ties to the same agent, then to the more recent. Never raises on a record without a chain (all None)."""
        blob = rec.get("chain")
        if not blob or self.full_cap < 1:
            return dict(SHARED_NONE)
        ag = rec["agent"]
        cands, seen = [], set()
        for e in list(self.by_agent.get(ag, ())) + list(self.by_h0.get(blob[:8], ())):
            if e["seq"] not in seen:
                seen.add(e["seq"])
                cands.append(e)
        best, key = None, None
        for e in cands:
            k = (common_blocks(blob, e["chain"]), e["agent"] == ag, e["seq"])
            if key is None or k > key:
                best, key = e, k
        n = key[0] if key else 0
        p = rec["prompt_tokens"]
        if not n:
            return {"shared_tokens": 0, "shared_with": "none", "shared_age_s": None, "shared_tokens_pct": 0.0 if p else None}
        shared = n * BLOCK
        return {"shared_tokens": shared, "shared_with": "same_agent" if best["agent"] == ag else "other_agent",
                "shared_age_s": round(max(0.0, rec["ts"] - best["ts"]), 3), "shared_tokens_pct": round(shared / p, 4) if p else None}

    def _add_chain(self, rec):
        blob = rec.get("chain")
        if not blob or rec["prompt_tokens"] < THRESHOLD or self.full_cap < 1:
            return
        e = {"seq": self.seq, "agent": rec["agent"], "ts": rec["ts"], "chain": blob}
        self.seq += 1
        self.ring.append(e)
        self.by_agent.setdefault(rec["agent"], collections.deque(maxlen=CAND_AGENT)).append(e)
        self.by_h0.setdefault(blob[:8], collections.deque(maxlen=CAND_H0)).append(e)
        if len(self.ring) > self.full_cap:
            old = self.ring.popleft()
            for index, k in ((self.by_agent, old["agent"]), (self.by_h0, old["chain"][:8])):
                d = index.get(k)
                if d is not None:
                    if d and d[0] is old:
                        d.popleft()
                    if not d:
                        del index[k]

    def _classify(self, rec):
        ts, ag, h0, h15 = rec["ts"], rec["agent"], rec["h0"], rec["h15"]
        prev = self.last.get(ag)
        if lost(rec):  # (the engine loaded it and the request still lost it before its begin: the most actionable reason)
            return _row("restore_lost", None if prev is None else max(0.0, ts - prev))
        if declined(rec):  # (the engine's own evidence first: it found the entry and did not load it)
            return _row("restore_declined", None if prev is None else max(0.0, ts - prev))
        if prev is None and (h0 is None or not self.h0.get(h0)):
            return _row("window_start" if ts - self.t0 < self.window_s else "first_seen")
        gap = None
        if prev is not None:
            gap = max(0.0, ts - prev)
            if ts - prev > self.gap_s:
                return _row("agent_returned_after_gap", gap)
            if h15 is None or not self.pair.get((ag, h15)):
                return _row("diverged_early", gap)
        m = self.h15.get(h15) if h15 is not None else None
        if m is not None and m[0] > 0:
            return _row("evicted_or_missed", gap, max(0.0, ts - m[1]))
        return _row("other", gap)

    def _add(self, rec):
        ts, ag, h0, h15 = rec["ts"], rec["agent"], rec["h0"], rec["h15"]
        self._add_chain(rec)
        self.hist.append((ag, h0, h15))
        if h0 is not None:
            self.h0[h0] += 1
        if h15 is not None:
            self.pair[(ag, h15)] += 1
            m = self.h15.get(h15)
            if m is None:
                self.h15[h15] = [1, ts]
            else:
                m[0] += 1
                m[1] = max(m[1], ts)
        prev = self.last.get(ag)
        self.last[ag] = ts if prev is None else max(prev, ts)
        self.last.move_to_end(ag)
        if len(self.last) > self.agent_cap:
            self.last.popitem(last=False)
        while len(self.hist) > self.cap:
            a, o, f = self.hist.popleft()
            if o is not None:
                _dec(self.h0, o)
            if f is not None:
                _dec(self.pair, (a, f))
                m = self.h15[f]
                m[0] -= 1
                if m[0] <= 0:
                    del self.h15[f]


def from_head(zh):
    """The record of a request from the engine's "zh" info (frontend/worker.py, sent with "start" at begin): the agent, the begin
    time, the prompt length, the cached tokens, its first and PREFIX_BLOCKS-th block hashes, and the restore decision. "chain" (the
    packed full chain, bytes) only when the engine sent one (a prompt of THRESHOLD tokens or more)."""
    chain = zh.get("chain")
    return {"ts": zh["begun"], "agent": zh["agent"], "prompt_tokens": int(zh.get("prompt_tokens") or 0), "cached": zh.get("cached"),
            "h0": zh.get("h0"), "h15": zh.get("h15"), "restore": zh.get("restore"), "restore_tier": zh.get("restore_tier"),
            **_extra(zh), **({"chain": bytes(chain)} if isinstance(chain, (bytes, bytearray)) and chain else {})}


SAVABLE = ("restore_declined", "evicted_or_missed")  # the reasons whose shared depth is tokens a checkpoint there could have saved


def shared_summary(counter, reason, savable):
    """The per-reason shared-depth numbers: the median shared_tokens (None when none is known) and, for SAVABLE reasons, the sum of
    shared_tokens (savable_tokens; None for the others)."""
    return {"median_shared_tokens": median_of(counter), "savable_tokens": savable if reason in SAVABLE else None}


class Live:
    """The server's rolling view: counts per reason since `since_ts`, the last RING zero-hit requests, the agents with most zero-hit
    requests, and the shared depth per reason. Thread-safe (the stats reader thread writes, HTTP handler threads read). Stores no
    prompt text."""

    def __init__(self, since_ts, cap=CAP, ring=RING, full_cap=FULL_CAP):
        self.lock = threading.Lock()
        self.since_ts = since_ts
        self.cls = Classifier(window_start=since_ts, cap=cap, full_cap=full_cap)
        self.totals = {r: [0, 0] for r in REASONS}       # reason -> [count, prompt tokens]
        self.recent = collections.deque(maxlen=ring)
        self.agents = collections.OrderedDict()          # agent -> [count, prompt tokens] (LRU, AGENT_CAP)
        self.shared = {r: collections.Counter() for r in REASONS}  # reason -> shared_tokens -> count (keys <= CHAIN_BLOCKS + 1)
        self.savable = {r: 0 for r in REASONS}           # reason -> sum of shared_tokens (SAVABLE reasons)

    def observe(self, rec):
        with self.lock:
            res, sh = self.cls.feed_full(rec)
            if res is None:
                return None
            r = res["reason"]
            t = self.totals[r]
            t[0] += 1
            t[1] += rec["prompt_tokens"]
            if sh["shared_tokens"] is not None:
                self.shared[r][sh["shared_tokens"]] += 1
                if r in SAVABLE:
                    self.savable[r] += sh["shared_tokens"]
            a = self.agents.setdefault(rec["agent"], [0, 0])
            a[0] += 1
            a[1] += rec["prompt_tokens"]
            self.agents.move_to_end(rec["agent"])
            if len(self.agents) > AGENT_CAP:
                self.agents.popitem(last=False)
            self.recent.append({"ts": rec["ts"], "agent": rec["agent"], "prompt_tokens": rec["prompt_tokens"], **res,
                                "restore": rec["restore"], "restore_tier": rec["restore_tier"], **_extra(rec), **sh})
            return res

    def snapshot(self, since=None, now=0.0):
        with self.lock:
            recent = [dict(e) for e in self.recent if since is None or e["ts"] > since]
            totals = {r: {"count": c, "tokens": t} for r, (c, t) in self.totals.items()}
            shared = {r: shared_summary(self.shared[r], r, self.savable[r]) for r in REASONS}
            top = sorted(self.agents.items(), key=lambda kv: (-kv[1][0], kv[0]))[:TOP_AGENTS]
        return {"window_s": round(max(0.0, now - self.since_ts), 1), "since_ts": self.since_ts, "threshold_tokens": THRESHOLD,
                "totals": totals, "shared": shared, "recent": recent,
                "agents_top": [{"agent": a, "count": c, "tokens": t} for a, (c, t) in top]}

    def metrics(self):
        with self.lock:
            out = {}
            for r, (c, t) in self.totals.items():
                out[f'q27:zero_hit_requests_total{{reason="{r}"}}'] = c
                out[f'q27:zero_hit_tokens_total{{reason="{r}"}}'] = t
        return out


def median_of(counter):
    """The median of the values of a Counter (value -> count), the mean of the two middle values when even; None when empty."""
    n = sum(counter.values())
    if not n:
        return None
    lo, hi = (n - 1) // 2, n // 2
    seen, lo_v = 0, None
    for v in sorted(counter):
        c = counter[v]
        if lo_v is None and lo < seen + c:
            lo_v = v
        if hi < seen + c:
            return (lo_v + v) / 2
        seen += c


def summarize(records, window_start=None, cap=OFFLINE_CAP, full_cap=OFFLINE_FULL_CAP):
    """The offline summary of normalized records (from_req) in time order: per reason count, share of the zero-hit requests, prompt
    tokens, median prompt length, the top agents, the restore decisions, and up to EXAMPLES examples of the restore_declined,
    evicted_or_missed and agent_returned_after_gap ones (numbers and ids only)."""
    cls = Classifier(window_start=window_start, cap=cap, full_cap=full_cap)
    st = {r: {"count": 0, "tokens": 0, "lengths": collections.Counter(), "agents": collections.Counter(),
              "restore": collections.Counter(), "over_gap": 0, "big": 0, "shared": collections.Counter(), "savable": 0}
          for r in REASONS}
    examples = {"restore_declined": [], "evicted_or_missed": [], "agent_returned_after_gap": []}
    long_n = big_n = zero = zero_big = n = 0
    for rec in records:
        n += 1
        p = rec["prompt_tokens"]
        long_n += p >= THRESHOLD
        big_n += p >= BIG
        res, sh = cls.feed_full(rec)
        if res is None:
            continue
        r = res["reason"]
        s = st[r]
        zero += 1
        s["count"] += 1
        s["tokens"] += p
        s["lengths"][p] += 1
        s["agents"][rec["agent"]] += 1
        s["restore"][f"{rec.get('restore_tier') or 'none'} {rec.get('restore') or 'none'}"] += 1
        if (res["earlier_age_s"] or 0) > GAP_S:
            s["over_gap"] += 1
        if p >= BIG:
            s["big"] += 1
            zero_big += 1
        if sh["shared_tokens"] is not None:
            s["shared"][sh["shared_tokens"]] += 1
            if r in SAVABLE:
                s["savable"] += sh["shared_tokens"]
        if r in examples and len(examples[r]) < EXAMPLES:
            examples[r].append({"ts": rec["ts"], "agent": rec["agent"], "prompt_tokens": p,
                                "gap_s": res["earlier_age_s"] if r == "evicted_or_missed" else res["gap_s"],
                                "restore": rec.get("restore"), "restore_tier": rec.get("restore_tier"),
                                "restore_pos": rec.get("restore_pos"), **sh})
    reasons = {}
    for r in REASONS:
        s = st[r]
        reasons[r] = {"count": s["count"], "share": s["count"] / zero if zero else None, "tokens": s["tokens"],
                      "median_prompt": median_of(s["lengths"]), "agents": s["agents"].most_common(5),
                      "restore": dict(s["restore"].most_common()), "over_gap": s["over_gap"], "big": s["big"],
                      **shared_summary(s["shared"], r, s["savable"])}
    return {"threshold_tokens": THRESHOLD, "big_tokens": BIG, "cap": cap, "full_cap": full_cap, "window_start": cls.t0,
            "requests": n,
            "long": long_n, "zero_hit": zero, "zero_hit_share": zero / long_n if long_n else None,
            "big": big_n, "zero_hit_big": zero_big, "zero_hit_big_share": zero_big / big_n if big_n else None,
            "reasons": reasons, "examples": examples}
