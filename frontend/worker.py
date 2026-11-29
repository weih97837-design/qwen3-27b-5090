"""Engine process (Phase 6): owns libq27 and schedules the requests (docs/architecture.md §10).

The API server (server.py) starts this in its own process and talks to it over a multiprocessing pipe,
so a crash of the engine (a CUDA error) leaves the server up: it answers 503 and starts a new engine.

Scheduling: up to MAX_SEQS requests run at once (the rest wait in arrival order). They take turns on the
GPU: the engine parks the running sequence's state in a device area and resumes another one (~0.5 ms,
Model::seq_swap), so a turn is a prefill chunk or a few decode steps. Prefills go first (shortest rest
first: a short warm turn of an agent is not stuck behind a long cold prompt), but each second of prefill
gives the decoding requests DECODE_SHARE seconds, so their output does not stop during a long prompt.
Decoding requests take turns of SCHED_QUANTUM_MS, or with BATCH_DECODE (P6-10, speculative decoding) step
together: one batched step drafts and verifies all of them (Model::spec_step_lanes; each gets the tokens
it would get alone), so the GEMMs read the weights once for up to MAX_SEQS requests. When the KV pool runs
out, the latest request (the one that ran out, if it is the latest) is suspended to the prefix cache (its
state becomes a checkpoint, its pages go back) and goes back to the head of the queue.

Admission (P7-14): the engine has room for MAX_SEQS requests (parking areas, lanes); how many run is decided
while it runs. A waiting request starts only while fewer than the target (max_seqs, MAX_SEQS at the start,
set by /admin/concurrency) run, the KV pool has room for it (ADMIT_KV: free pages and pages only checkpoints
hold cover the rest of every running prompt, KV_RESERVE_TOKENS of output for each request, and one more
parking area), and one more request would not slow each one below MIN_SEQ_TPS (measured tok/s per request
for each number of requests decoding together). With nothing running, the first waiting request always
starts. A request waiting for room rather than one suspended later keeps its turn and its KV.

Delay hits (SPILL_ASYNC_PROMOTE=1, off by default; docs/tiered-cache.md): when a waiting request's prompt matches a
checkpoint the tiered cache holds in host RAM or on the SSD, the engine restores it in the background
(Engine.spill_restore_begin) and the request waits in state "restoring" (keeping its place in the queue) while the
requests behind it are admitted and the engine goes on. Each loop iteration polls the restores; a finished one makes the
request admissible, and its prefix_begin hits the restored checkpoint. A restore is started only when loading is clearly
faster than computing the prompt again (RESTORE_MARGIN), and only when the admission would let the request in with the
restored prefix counted (admit_reason): a checkpoint is not held in the engine while the request still waits for room (the
request stays queued without a restore, counted as restore_deferred_total, and is checked again after RESTORE_DEFER_RECHECK). After
RESTORE_TIMEOUT_S the request stops waiting. A checkpoint restored for a request that still lost it before its prefix_begin
(the pool filled up meanwhile: the prefix_begin recomputed it) is counted as restored_lost, with the tokens it wasted.

Messages (pickled tuples). In: ("submit", rid, request), ("cancel", rid), ("config", changes, n), ("stop",).
Out: ("ready", info), ("start", rid, info), ("tok", rid, [ids][, logprobs: per id (logprob, [(id, logprob)])]), ("done", rid, finish, info),
("prefilled", rid, info: the prompt side of "done"'s info after a prefill ends, for a request a stop string ends),
("error", rid, message[, HTTP status: 400 for an image or video that cannot be decoded]), ("metrics", dict), ("config", settings, n: the change answered, or None),
("memory", the pools: once after "ready"), ("stats", snapshot: the requests, KV pool and device memory, every STATS_INTERVAL s while busy),
("event", rid, kind, text: an admission wait, a preemption, an engine error).
"""

import array
import collections
import ctypes
import os
import random
import sys
import time
import traceback

import agent as agents  # (the frontend dir is on sys.path)
import cache_policy
import request_trace

PREFILL, DECODE = "prefill", "decode"
AGENT_NOTES = 4096    # checkpoint fingerprints kept for Scheduler.agent_of_ids
AGENT_STATS = max(16, int(os.environ.get("AGENT_STATS", "1024") or 1024))  # agents the per-agent counters keep (the least recently seen go first; ~200 bytes each)
CLIENT_STATS = 256    # clients (machines) the per-client counters keep (the least recently seen go first)
PAGE = 64  # tokens of a KV page (kernels.h kPageTokens)
ADMIT_RECHECK = 0.05  # s between checks of a request kept waiting by the admission
RESTORE_DEFER_RECHECK = 0.25  # s between the restore checks of a deferred request (each is a spill_match over the whole prompt: a restore takes
                              # ~0.1-0.5 s, so a coarser check costs the request nothing, and the engine loop is not kept busy by it)
ACTIVE_WINDOW_S = 1.5  # s after a PREFILL sequence last ran a chunk that the stats UI still shows it as active (a decoding one is always active)
RATE_WINDOW = 10.0    # s of decoding the measured tok/s per request averages over
SHARE_MIN = 128      # tokens a sibling's prefix must reach past what the cache holds for a newcomer to wait for it
STATS_INTERVAL = 0.5  # s between stats snapshots (the stats UI) while requests run
STATS_IDLE = 5.0      # s between them while idle

# ---- delay-hit scheduling (SPILL_ASYNC_PROMOTE): when loading a spilled checkpoint beats computing it again
RESTORE_TIMEOUT_S = 30.0   # a request waits at most this long for its checkpoint, then it is admitted (prefix_begin falls back)
RESTORE_MARGIN = 0.8       # restore only if the estimated load time is below this fraction of the recompute time
RESTORE_OVERHEAD_S = 0.05  # fixed cost of a restore: thread start, slot and page allocation, the polls that notice the end
# Load speeds in bytes/s until measured. The measurements are the engine's own pure timings (spill_stats: h2d_* = the host ->
# device copy of an async restore, ssd_read_* = the SSD file reads; learn_speeds), never the wall time of a restore: the
# scheduler polls only between engine steps, so wall time reads far below the real speed. A RAM entry is a host -> device copy
# (pinned memory is about twice as fast as pageable); an SSD entry is a file read plus that copy.
RESTORE_BW_RAM_PINNED, RESTORE_BW_RAM_PAGEABLE, RESTORE_BW_SSD = 40e9, 12e9, 3e9
RESTORE_BW_CLAMP = (0.25, 4.0)  # a measurement counts within these multiples of the default (a stalled loop must not lock restores out)
RESTORE_BW_SMOOTH = 0.3         # weight of a new measurement
RESTORE_BW_MIN_SAMPLE = 512 << 20  # bytes a counter must have moved since the last measurement before it teaches a speed
# Prompt tokens/s until a prefill chunk was measured: docs/architecture.md measures 11,295 tok/s at 19K and 5,875 tok/s at
# 194K context; this is in between and leans toward loading.
PREFILL_TPS_DEFAULT = 8000.0
PREFILL_TPS_SMOOTH = 0.2        # weight of a new prefill chunk's speed
# The speed the restore decisions use is the measured one within these multiples of the default (2,000 .. 16,000 tok/s). The
# chunk timing can run ahead of the GPU: prompt_chunks syncs before each chunk but not after the last one (nor do chunk and
# save_checkpoint), so a call can return before its kernels finish; a reading of 150,000 tok/s was seen for a 27B model on
# one RTX 5090 (about 5 to 20K real). The clamp bounds that error to 0.25x .. 3x of the default; prefill_tps stays raw.
PREFILL_TPS_CLAMP = (0.25, 2.0)
RESTORE_POLL_S = 0.005          # the loop's wait for a message while only restores are pending
# Restore decisions (q27:restore_decisions_total{tier,outcome}, the stats snapshot's "restore_decisions", the trace's req.restore;
# docs/tiered-cache.md "還原決策計數"). tier: where the matched entry is ("ram" / "ssd"), "none" when there is no entry.
#   per check (maybe_restore, once per stay in the queue): matched, then exactly one of the decisions below (matched == their sum)
#   per started restore (its record): restored, failed or timed_out (started == their sum + those still loading)
#   at the first prefix_begin: sync_restored (prefix_begin itself promoted a tier entry: no async restore was waited for)
RESTORE_DECISIONS = ("started", "joined", "not_worth_loading", "no_kv_room", "spill_room_refused", "skipped_busy", "chunk_missing",
                     "damaged", "begin_refused", "lookup_failed")
RESTORE_ENDS = ("restored", "failed", "timed_out")
# restored_lost: a request whose restore finished ("restored") but whose prefix_begin reused less than the restored prefix (the
# checkpoint was evicted while the request waited for admission): counted once at its first begin, next to sync_restored. It is not
# a per-check decision (matched != sum without it), and the request keeps "restored" as its own outcome (the trace, the zero-hit view).
RESTORE_OUTCOMES = ("matched",) + RESTORE_DECISIONS + RESTORE_ENDS + ("sync_restored", "restored_lost")
RESTORE_NONE_OUTCOMES = ("no_match", "not_checked", "lookup_failed")  # tier "none": no entry / the request was never checked
RESTORE_TIERS = ("ram", "ssd")
# The engine's spill_restore_begin refusal counters (spill_stats) -> the decision they mean (a begin that returned 0; checked in order)
RESTORE_REFUSALS = (("restore_refused_room", "spill_room_refused"), ("restore_refused_busy", "skipped_busy"),
                    ("restore_dropped_missing", "chunk_missing"), ("restore_failed", "damaged"))


ENGINE_TIME_KINDS = ("prefill", "decode", "restore", "spill", "media", "idle", "other")
# Decode during a prefill (Scheduler.count_decode): the labelled series, and the wait seconds (no label).
DECODE_PREFILL_SERIES = tuple(f'q27:decode_{name}_total{{during_prefill="{p}"}}' for name in ("tokens", "seconds", "stream_seconds")
                              for p in ("1", "0")) + ("q27:decode_wait_during_prefill_seconds_total", "q27:prefill_turn_seconds_total")


class EngineClock:
    """Where the engine loop's wall-clock time goes (status page 引擎時間分配). Cumulative seconds per kind:
    prefill / decode (a turn, less what ran inside it), restore (a synchronous tier restore in prefix_begin), spill (the
    tier policy's tick and the idle backups), media (image / video encode) and idle (waiting for a message or a restore);
    `other` is the rest of the wall time (admission, polling, sending), so the kinds sum to the time since the start.
    Not measurable from here: KV page writes and checkpoint saves the engine does inside a prefill or decode call (they
    stay in prefill / decode). Costs two time reads per turn."""

    def __init__(self):
        self.t0 = time.perf_counter()
        self.sec = dict.fromkeys(ENGINE_TIME_KINDS[:-1], 0.0)
        self.kind = None      # the turn in progress
        self.t_turn = 0.0
        self.inner = 0.0      # seconds of other kinds inside the turn in progress

    def add(self, kind, dt):
        """dt seconds of `kind` (inside a turn they leave the turn's own share)."""
        if dt > 0:
            self.sec[kind] += dt
            if self.kind is not None:
                self.inner += dt

    def enter(self, kind):
        self.kind, self.t_turn, self.inner = kind, time.perf_counter(), 0.0

    def leave(self):
        if self.kind is not None:
            self.sec[self.kind] += max(0.0, time.perf_counter() - self.t_turn - self.inner)
            self.kind = None

    def snapshot(self):
        """{"wall": s, "seconds": {kind: s}} including the turn in progress (a long single decode turn shows up while it runs)."""
        now = time.perf_counter()
        sec = dict(self.sec)
        if self.kind is not None:
            sec[self.kind] += max(0.0, now - self.t_turn - self.inner)
        wall = now - self.t0
        sec["other"] = max(0.0, wall - sum(sec.values()))
        return {"wall": wall, "seconds": sec}


class NullClock:
    """The clock of a Scheduler built without __init__ (tests): measures nothing."""

    def add(self, kind, dt):
        pass

    def enter(self, kind):
        pass

    def leave(self):
        pass

    def snapshot(self):
        return None


def step_ms(n):
    """Time of a batched step for n requests (short contexts, gdnfp4 + KV nvfp4, P7-11: 12.40 / 13.76 / 16.39 /
    21.99 ms for 1 / 2 / 4 / 8): scales a measured rate per request to a number of requests not measured yet."""
    return 11.1 + 1.36 * n


class ImageError(Exception):
    """An image or video of the request cannot be decoded (the client's error: 400)."""


VOCAB = 248320  # rows of the engine's embedding table (kVocab)


def log(msg):
    print(f"[sched] {msg}", file=sys.stderr, flush=True)


def _env_flag(name):
    """An engine switch as capi.cc reads it: atoi(value) != 0."""
    try:
        return int(os.environ.get(name) or 0) != 0
    except ValueError:
        return False


def _env_float(name):
    try:
        return float(os.environ.get(name))
    except (TypeError, ValueError):
        return None


class Seq:
    """A request: its prompt, sampling settings, progress and place in the engine."""

    def __init__(self, rid, req, now):
        self.rid = rid
        self.prompt = list(req["ids"])
        self.max_new = req["max_new"]
        self.temperature, self.top_k, self.top_p = req["temperature"], req["top_k"], req["top_p"]
        self.min_p = req.get("min_p", 0.0)
        self.presence, self.frequency = req.get("presence_penalty", 0.0), req.get("frequency_penalty", 0.0)
        self.logprobs = req.get("logprobs", -1)  # top logprobs per token (0..20; -1: none)
        # logit_bias ({token id: value}), min_tokens (the end-of-sequence ids are banned until that many tokens are
        # out) and ignore_eos (they are ordinary tokens): the engine's logit bias (Engine.bias_set) and its steps.
        self.bias = {int(k): float(v) for k, v in (req.get("logit_bias") or {}).items()}
        self.min_tokens, self.ignore_eos = req.get("min_tokens", 0), bool(req.get("ignore_eos"))
        self.rng = random.Random(req.get("seed"))
        # (spans [(start, gh, gw)], [source per span], [(encoded video, plan)]) or None: server.py Images.prepare
        self.images = req.get("images")
        self.decoding = {}       # image index -> Future of its pixels (imageproc.rgb), ("video", k) -> of the
        #                          video's frames (videoproc.frames), started on arrival
        self.arrival = now
        self.out = []            # generated tokens (EOS excluded)
        self.eng_ids = self.prompt  # what the engine runs (prompt + earlier output after a preemption)
        # Forced output (tool_choice): (token id, ids) continues the output with ids after that token (the end of the
        # reasoning); with no token id, the output starts with them. unsent: forced tokens the server has not got yet
        # (they go out with the next generated ones).
        self.force, self.unsent = req.get("force"), []
        if self.force is not None and self.force[0] is None:
            self.out, self.force = list(self.force[1]), None
            self.eng_ids, self.unsent = self.prompt + self.out, list(self.out)
        # Structured output: the llguidance grammar, and the token after which it applies (the end of the
        # reasoning; None: from the start). matcher: made on arrival (Scheduler.submit); gm: the same once the grammar
        # applies (every output token after that goes through it, and the engine masks the logits by it).
        self.grammar, self.grammar_after = req.get("grammar"), req.get("grammar_after")
        self.matcher = self.gm = None
        self.started = False     # prefix_begin done (the engine holds its state: running or parked)
        self.area = None         # parking area while parked
        self.phase = PREFILL
        self.fed = 0             # tokens of eng_ids the engine has run
        self.est_cached = 0      # expected cache hit (to order prefills before they start)
        self.at = []             # checkpoint positions of the prompt
        self.cached = None       # tokens restored by the first prefix_begin
        self.reusable = 0
        self.best = (0, None)    # (longest common prefix with a recent prompt + output, that history entry)
        self.reusable_from = None  # "same" / "other" / "none": whose history entry that prefix comes from (request trace)
        self.diverged_at = None  # where the prompt left that entry although both go on (Scheduler.divergence)
        self.last_run = 0.0
        self.first_token = None
        self.preempted = 0
        self.dead = False
        self.share_with, self.share_len = None, 0  # an earlier request still computing a prefix this one shares
        self.held = False        # kept waiting by the admission (counted once)
        self.held_reason = None  # why: "kv" (room in the KV pool) or "speed" (MIN_SEQ_TPS), shown in the stats rows
        self._bytes = None
        self.begun = None        # time of the first prefix_begin
        self.restoring = None    # the restore record this request waits for (Scheduler.maybe_restore), or None
        self.restore_checked = False  # spill_match asked for this stay in the queue
        self.restore_id = None   # the spilled entry whose restore it waited for (engine.spill_release after begin)
        self.restore_defer_until = 0.0  # maybe_restore: no re-check of a deferred request before this time (RESTORE_DEFER_RECHECK)
        self.restore_defer_reason = None  # why it was deferred last (restore_deferred_total counts a stay once per reason)
        self.restore_pos = 0     # tokens of its prompt that entry covers (their pages are counted in its need, not as room)
        self.trace_src = None    # where its async restore loaded from ("ram" / "ssd"; the request trace)
        self.restore_outcome = None  # the last restore decision for it (RESTORE_OUTCOMES / RESTORE_NONE_OUTCOMES; the trace's req.restore)
        self.head = None             # the chained hashes of its first 16 blocks (begin; request_trace.head_hashes; the zero-hit view)
        self.chain = None            # the packed full chain (request_trace.chain_bytes) of a prompt >= CHAIN_MIN_TOKENS (begin)
        self.restore_tier = None     # the tier of the entry that decision was about ("ram" / "ssd"; None: no entry)
        self.restore_match = None    # tokens the matched spilled entry covers (its "pos"; None: no match): the zero-hit view's test
        self.restore_est = None      # {"est_load_s", "est_recompute_s"} of a match judged not worth loading (else None)
        self.no_sync = False     # recompute chosen over loading: prefix_begin must not promote a spilled match itself
        self.computed = 0        # prompt tokens prefilled (not restored from the cache)
        self.prefill_s = self.decode_s = 0.0  # time in its prefill turns / decode turns (a batched turn counts for each)
        # Decode during a prefill (count_decode; the trace's done event and docs/request-trace.md): tokens of its decode turns,
        # those made while a prefill was active, the wall time of those turns, and the gaps it waited for its next turn then.
        self.decode_tokens = self.decode_tokens_in_prefill = 0
        self.decode_s_in_prefill = self.decode_wait_in_prefill_s = 0.0
        self.steps = 0           # decode steps (speculative: verify steps)
        self.drafted = self.draft_accepted = 0  # draft tokens verified, and those accepted (as llama.cpp counts them)
        # The client's X-Agent-Id / "user" (full id: "agent/session"), or the auto:<hash> of the prompt's opening
        # (Scheduler.submit); agent is the fairness key, the part before the first "/".
        self.agent_id = req.get("agent_id") or None
        self.agent = agents.agent_of(self.agent_id)
        self.client = req.get("client") or "unknown"  # the machine (server.py EngineClient.submit; counting only)
        self.marks = [0, 0, 0]   # end of the first message, starts of the last message and the generation prompt

    @property
    def biased(self):
        return bool(self.bias) or self.min_tokens > 0

    def rest(self):
        return len(self.eng_ids) - (self.fed if self.started else self.est_cached)

    def ids_bytes(self):
        if self._bytes is None or len(self._bytes) != 4 * len(self.eng_ids):
            self._bytes = array.array("i", self.eng_ids).tobytes()
        return self._bytes


def media_end(prompt, lo, hi, vision_end=None):
    """The position after the last media placeholder (an id >= VOCAB: an image or a pair of video frames) in
    prompt[lo:hi], with the vision-end token that closes the span when it follows; 0 without media. Everything of the
    media is before this position, the text after it (the question) is not."""
    j = next((i for i in range(hi - 1, lo - 1, -1) if prompt[i] >= VOCAB), -1)
    if j < 0:
        return 0
    return j + 2 if vision_end is not None and j + 1 < hi and prompt[j + 1] == vision_end else j + 1


def plan_checkpoints(prompt, reusable, im_start, user, breaks, vision_end=None):
    """Checkpoints of a prompt (docs/architecture.md §9): the end of the first message (the shared system prompt
    and tools), the starts of the last message and of the generation prompt (a retried request, or a
    client that rewrites the last turn), and where the prompt leaves the longest earlier sequence (a
    prefix shared inside a message), and, in a final user message, the end of its last image or video (the next
    question about the same media shares all of it: no pair past the cached prefix is decoded, encoded or
    prefilled again) and after its last blank line (a document followed by a question: the next question about it
    shares the document). The end of the generation is saved after it."""
    starts = [i for i, t in enumerate(prompt) if t == im_start]
    at = set(starts[1:2] + starts[-2:])
    if len(starts) >= 2 and starts[-2] + 1 < len(prompt) and prompt[starts[-2] + 1] == user:
        # (positions are rounded down to 64 in the engine: the generation prompt's start can land past the end of
        # the document and miss a follow-up question that differs only after it)
        g = starts[-1] // 64 * 64

        def add(pos):
            # (a new position must keep more than 64 tokens from the other planned positions, our sibling share's
            # `reusable` included: a chunk of <= 64 tokens between two checkpoints takes the decode GEMMs)
            r = pos // 64 * 64
            others = [q // 64 * 64 for q in at | ({reusable} if reusable > 0 else set()) if q != starts[-1]]
            if pos and 0 < r < g and all(abs(r - q) > 64 for q in others):
                if g - r <= 64:  # (one block apart: a chunk of 64 tokens would take the decode GEMMs)
                    at.discard(starts[-1])
                at.add(pos)

        add(media_end(prompt, starts[-2], starts[-1], vision_end))
        add(next((i + 1 for i in range(starts[-1] - 1, starts[-2], -1) if prompt[i] in breaks), 0))
    if reusable > 0:
        at.add(reusable)
    return sorted(at)


class Scheduler:
    clock = NullClock()  # (__init__ makes the real EngineClock)
    # (class defaults: a Scheduler made without __init__, as some tests do, has no tiers and no backup state)
    tiers = None
    share = 1.5  # DECODE_SHARE (live: configure())
    dec_tok = None  # the plain tokenizer of the divergence log (made with the first divergence)
    returns = ()  # (video loans to give back; __init__ makes the deque)
    user = None  # the id of "user" and the ids of blank-line tokens (checkpoints: after the last blank line of a final user message)
    breaks = frozenset()
    vision_end = None  # the id of <|vision_end|> (checkpoints: the end of a media span)
    last_active = 0.0
    backup_done = False
    trace = None      # request_trace.Recorder (REQUEST_TRACE; None: off)
    history_agents = None  # the agent of each history entry (parallel to self.history; None: not kept, e.g. a test's bare Scheduler)
    pin_full = False  # the engine's pinned spill pool is full / off (SPILL_PINNED_GIB; poll)
    # Delay hits (SPILL_ASYNC_PROMOTE): off unless the engine was started with it and has the calls.
    async_promote = False
    restores = None       # spilled entry id -> record {"t0", "bytes", "on_disk", "seqs", "late"} while it loads
    restore_bw = None     # kind ("ram" / "ssd") -> measured bytes/s
    restore_seen = None   # kind -> (bytes, ns) of the engine's counters at the last measurement (learn_speeds)
    restore_pinned = False
    prefill_tps = None    # measured prompt tokens/s (smoothed)
    restore_released = 0  # requests a poll released (count, for the logs and tests)
    restore_completed = 0  # restores a poll saw end (any outcome; _guarded retries a KvFull turn when it grew)
    last_restore_poll = 0.0
    last_poll_error = 0.0  # (monotonic) when a failing restore poll was last logged
    restore_counts = None  # (tier, outcome) -> n: the restore decisions (note_restore)
    restore_not_worth = None  # tier -> {"n", "bytes", "load_s", "recompute_s", "last"}: the numbers of the not_worth_loading ones

    def __init__(self, conn, cfg):
        from q27lib import Engine, KvFull
        from tiercache import ssd_off_env  # (the frontend dir is on sys.path)

        self.conn, self.cfg, self.KvFull = conn, cfg, KvFull
        for k, v in cfg.get("env", {}).items():  # (the start settings, launch.py; None: unset)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        # SSD tier off (SPILL_SSD_GIB=0 set explicitly): the engine gets SPILL_DIR="" and drops the victims of a full RAM tier instead of
        # writing files the policy would delete (docs/tiered-cache.md). Before the engine is made: it reads SPILL_DIR then.
        ssd_off_env(os.environ)
        # CACHE_POLICY always explicit for the engine: its own C++ default is legacy, the server's is smart (launch.tier_env passes it; this
        # covers an engine started by any other path, so the engine and TierPolicy.from_env never disagree)
        os.environ["CACHE_POLICY"] = cache_policy.policy_of(os.environ.get("CACHE_POLICY"))
        self.engine = Engine(cfg["model"], max_tokens=cfg["max_tokens"], prefill_chunk=cfg["prefill_chunk"],
                             kv_dtype=cfg["kv_dtype"], draft=cfg.get("draft"))
        from tiercache import TierPolicy  # (tiered cache: SPILL_RAM_GIB; the frontend dir is on sys.path)
        self.tiers = TierPolicy.from_env(self.engine, log)
        if self.tiers is not None:
            self.tiers.start()
        self.spec = cfg.get("draft") is not None and self.engine.has_draft
        self.restores, self.restore_bw, self.restore_seen = {}, {}, {}
        self.async_promote = (self.tiers is not None and getattr(self.engine, "has_spill_async", False)
                              and _env_flag("SPILL_ASYNC_PROMOTE"))
        self.restore_pinned = (_env_float("SPILL_PINNED_GIB") or 0.0) > 0
        if self.async_promote:
            log("delay hits: spilled checkpoints are restored in the background (SPILL_ASYNC_PROMOTE=1)")
        # Draft tokens are reported for chains (the block's rows but the first; DSpine's single steps: 7 or 15 by the
        # adaptive width, batched steps 7). Several paths verify a tree: not reported.
        self.draft_block = 7 if int(os.environ.get("Q27_SPEC_PATHS") or 1) <= 1 else 0
        self.engine_seqs = max(1, min(cfg["max_seqs"], self.engine.park_slots + 1))
        self.max_seqs = self.engine_seqs  # the target number of running requests (<= engine_seqs)
        self.admit_kv, self.kv_reserve, self.min_tps = True, 4096, 0.0
        self.configure({k: cfg[k] for k in ("target_seqs", "admit_kv", "kv_reserve", "min_seq_tps") if k in cfg})
        self.rates = {}          # n -> [tokens per request, seconds] with n requests decoding together (decayed sums)
        self.blocked = None      # why the first waiting request waits ("kv", "speed") or None
        self.held_until = (None, 0.0)  # (request, time): skip checking it again until then
        self.batch = self.spec and cfg.get("batch_decode", True) and self.engine.max_lanes > 1
        self.chunk = cfg["prefill_chunk"]
        self.quantum = cfg["quantum_ms"] / 1000.0
        self.eos = set(cfg["eos"])
        self.im_start = cfg["im_start"]
        self.user = cfg.get("user")
        self.breaks = frozenset(cfg.get("breaks", ()))
        self.vision_end = cfg.get("vision_end")
        self.waiting = collections.deque()
        self.alive = []          # admitted, unfinished
        self.slot_lanes = {}     # rid -> UI lane (1-based) in the last stats snapshot (slot_rows keeps lanes still)
        self.by_id = {}
        self.cur = None          # the sequence in the engine's working state (may be finished)
        self.credit = 0.0        # decode time owed to decoding requests by the prefills (DECODE_SHARE)
        self.configure({"decode_share": cfg["decode_share"]})  # (live: /admin/concurrency)
        self.history = collections.deque(maxlen=64)  # recent sequences (prompt + output) as int32 bytes
        self.history_agents = collections.deque(maxlen=64)  # their agents (Request.agent), for the trace's reusable_from
        self.decoder = None      # threads that decode images (prefetch)
        # Loans of KV pool memory for decoding videos on NVDEC (Engine.kv_lend: the driver allocates the decoder's
        # surfaces outside the engine's pools), made and returned on this thread; a decoder thread queues its loan
        # here when it is done.
        self.returns = collections.deque()
        self.m = collections.Counter()
        self.clock = EngineClock()
        self.last_metrics = self.last_stats = 0.0
        self.cache_full = False  # every state slot of the prefix cache allocated (poll)
        self.lltok = None        # llguidance's tokenizer (structured output; made with the first grammar)
        self.last_active = time.monotonic()  # the idle backup (touch, backup_due)
        try:  # (REQUEST_TRACE: docs/request-trace.md; on by default, request_trace.resolve_target)
            pool = int(self.engine.cache_stats().get("pool_pages") or 0)
            self.trace = request_trace.from_env(os.environ, {"PREFILL_CHUNK": cfg["prefill_chunk"], "MAX_SEQS": cfg["max_seqs"],
                                                             "kv_pool_pages": pool, "kv_pool_tokens": pool * PAGE}, log)
        except Exception as e:  # noqa: BLE001
            log(f"request trace: not started ({e})")

    # ------------------------------------------------------------ messages

    def send(self, *msg):
        self.conn.send(msg)

    def poll(self, block, wait=STATS_IDLE):
        self.unlend()
        # Idle: allocate the prefix cache's state slots one by one (not at startup, so the engine is ready sooner),
        # then wake up now and then for a stats snapshot (wait seconds at most: less when a backup is due).
        if block and not self.cache_full:
            self.cache_full = self.engine.cache_grow(1) == 0
            block = self.cache_full
        # Same for the pinned pool of the tiered cache (SPILL_PINNED_GIB, off by default): one slab per idle pass, since
        # pinning is slow (other CUDA calls wait) and must never happen under load.
        if block and not self.pin_full:
            self.pin_full = self.grow_pinned() == 0
            block = self.pin_full
        if block and wait > 0:
            self.conn.poll(RESTORE_POLL_S if self.restores else wait)  # (restores pending: never a long wait)
        while self.conn.poll(0):
            msg = self.conn.recv()
            if msg[0] == "submit":
                self.submit(msg[1], msg[2])
            elif msg[0] == "cancel":
                self.cancel(msg[1])
            elif msg[0] == "config":
                self.configure(msg[1])
                self.send("config", self.settings(), msg[2])
            elif msg[0] == "stop":
                self.flush_on_stop()
                raise SystemExit(0)

    def grow_pinned(self):
        """Pins one more slab of the engine's spill pool; 0 when it is full or off, the engine predates it, or it failed."""
        if self.tiers is None or not hasattr(self.engine, "spill_grow_pinned"):
            return 0
        try:
            return self.engine.spill_grow_pinned(1)
        except Exception as e:  # noqa: BLE001 - the pool is an optimisation: the entries stay pageable
            log(f"pinned spill pool: {e}")
            return 0

    def touch(self):
        """Activity (a request in or out, a turn): the idle clock restarts and the idle backup starts over."""
        self.last_active = time.monotonic()
        self.backup_done = False

    def backup_ready(self):
        """Whether the idle backup may run at all now: tiers on, not exhausted, the engine can back up, and idle."""
        t = self.tiers
        return (t is not None and t.backup_idle_s > 0 and not self.backup_done and not self.alive and not self.waiting
                and hasattr(self.engine, "spill_backup_one"))

    def backup_due(self):
        return self.backup_ready() and time.monotonic() - self.last_active >= self.tiers.backup_idle_s

    def backup_wait(self):
        """Seconds the idle wait may last before a backup is due (STATS_IDLE when none is coming)."""
        if not self.backup_ready():
            return STATS_IDLE
        return min(STATS_IDLE, max(0.0, self.tiers.backup_idle_s - (time.monotonic() - self.last_active)))

    def backup_one(self):
        """One idle backup: one of the next VRAM_BACKUP_VICTIMS checkpoints the pool would evict, if it has no RAM copy, is
        copied to RAM, and stays in VRAM (the checkpoints that are not about to leave are not copied: the RAM tier
        keeps its room for what the pool really gives up). False when there is nothing left or it failed; the backup
        then waits for the next activity."""
        try:
            if self.engine.spill_backup_one(self.tiers.backup_victims):
                return True
            log("idle backup: the checkpoints next to be evicted are backed up")
        except Exception as e:  # noqa: BLE001 - the backup must not stop the engine
            log(f"idle backup: {e}")
        self.backup_done = True
        return False

    def flush_on_stop(self):
        """On a stop (idle unload, restart, shutdown): the VRAM checkpoints without a RAM copy are backed up, then the
        RAM entries are written to SSD, within SPILL_FLUSH_ON_STOP_S (at most half of it for the backups, which take
        0.3-1 s each). Only with an SSD directory: nothing else survives the stop. Never raises."""
        t = self.tiers
        if t is None or t.directory is None or t.flush_on_stop_s <= 0:
            return
        t0 = time.monotonic()
        try:
            if hasattr(self.engine, "spill_backup_one"):
                backed = 0
                while time.monotonic() - t0 < t.flush_on_stop_s / 2 and self.engine.spill_backup_one():
                    backed += 1
                log(f"stop: backed up {backed} VRAM checkpoints")
            t.flush(max(0.0, t.flush_on_stop_s - (time.monotonic() - t0)))
        except Exception as e:  # noqa: BLE001 - the stop must go on
            log(f"stop flush: {e}")

    def submit(self, rid, req):
        self.touch()
        # (the server checks the request; a malformed one that gets past it fails alone, not the engine)
        try:
            s = Seq(rid, req, time.time())
            array.array("i", s.prompt)  # (integers that fit int32)
            # (an image's positions hold ids above the vocabulary: image_tokens.image_token_ids)
            if s.prompt and (min(s.prompt) < 0 or (max(s.prompt) >= VOCAB and not s.images)):
                raise ValueError(f"a prompt token id is out of the vocabulary (0..{VOCAB - 1})")
        except (TypeError, ValueError, KeyError, OverflowError) as e:
            self.send("error", rid, f"bad request: {e}", 400)
            return
        if s.grammar is not None:
            try:
                s.matcher = self.matcher(s.grammar)
            except ValueError as e:
                self.send("error", rid, str(e), 400)
                return
            s.gm = s.matcher if s.grammar_after is None else None
            self.m["q27:structured_requests_total"] += 1
        if (why := self.never_fits(s)):
            self.send("error", rid, why, 400)
            return
        s.best = self.best_history(s.prompt)  # (and where it diverges: the log in begin)
        s.reusable = max(0, min(s.best[0], len(s.prompt) - 1))
        # Requests that arrive together (an agent and its sub-agents) often share a long prefix (the system
        # prompt and tools) that no checkpoint holds yet: the later one waits until the earlier one has run
        # past it (with a checkpoint planned there) instead of computing it again.
        p = array.array("i", s.prompt).tobytes()
        cands = []
        for o in list(self.alive) + list(self.waiting):
            n = lcp_bytes(p, array.array("i", o.eng_ids).tobytes())
            n = min(n, len(s.prompt) - 1) // 64 * 64
            if n > s.reusable + SHARE_MIN and not (o.started and o.fed >= n):
                cands.append((n, o))
        # Longest share first (the later request on a tie); when the engine refuses a sibling that already started, the
        # next one is tried. A sibling that has not begun gets the position with its other checkpoints (prefix_begin);
        # one that is part-way through its prompt needs the engine to plan it now. Without that checkpoint there is
        # nothing to wait for (the newcomer would only get the first message's), so it does not share with that one.
        for n, o in sorted(reversed(cands), key=lambda c: -c[0]):
            if o.started and not self.plan_sibling_checkpoint(o, n):
                continue
            if not o.started:
                mark = getattr(self.engine, "share_mark", None)
                if mark is not None:  # (the engine keeps it from eviction until the newcomer has used it)
                    try:
                        mark(n)
                    except Exception as e:  # noqa: BLE001 - a sharing hint must not stop the request
                        log(f"{o.rid}: share mark at {n} failed: {e}")
            s.share_with, s.share_len = o, n
            o.at = sorted(set(o.at) | {n})  # (also for a later restart of o)
            s.reusable = n
            break
        s.at = self.checkpoints(s.prompt, s.reusable)
        # (stats: where the first message ends, the last message and the generation prompt start)
        starts = [i for i, t in enumerate(s.prompt) if t == self.im_start]
        s.marks = (starts[1:2] or [0]) + (starts[-2:-1] or [0]) + (starts[-1:] or [0])
        if s.agent_id is None:  # (no id from the client: the hash of the system prompt and first user message)
            s.agent_id = agents.auto_id(s.prompt, self.im_start)
            s.agent = s.agent_id
        s.reusable_from = request_trace.reusable_from(s.best[0], s.prompt, self.history, self.history_agents, s.agent)
        self.note_checkpoints(s, s.prompt, s.at)
        s.est_cached = s.reusable
        if s.images:
            self.prefetch(s)
        self.by_id[rid] = s
        self.waiting.append(s)
        self.m["q27:requests_total"] += 1
        self.client_count(s, "submit")

    def never_fits(self, s):
        """Why request s cannot run even alone (the message of its HTTP 400), or None: its prompt and the output the
        admission reserves (min(max_tokens, kv_reserve)) take more pages than the whole KV pool has. The server's
        context check (MAX_TOKENS, lowered to what the pool holds) normally keeps such a request out; this catches a
        pool smaller than the context (KV_POOL_TOKENS set low, MIN_KV_TOKENS) and a prompt of long videos, which the
        admission would otherwise run and suspend again and again, or keep waiting at the head of the queue."""
        try:
            # (pool_pages includes the parking areas: alone, a request has them, they are lent to the KV cache while unused)
            pool = int(self.engine.cache_stats().get("pool_pages") or 0)
        except Exception:  # noqa: BLE001 - no statistics: the admission decides, as before
            return None
        # (one ceiling over the whole length; a verify block writes up to kSpecBlock = 16 positions past the committed length)
        need = -(-(len(s.prompt) + min(s.max_new, self.kv_reserve) + 16) // PAGE)
        if not pool or need <= pool:
            return None
        media = sum(gh * gw for _, gh, gw in s.images[0]) if s.images else 0
        return (f"the request needs {need * PAGE:,} tokens of KV cache ({len(s.prompt):,} of prompt"
                + (f", {media:,} of them images and video" if media else "")
                + f", and the output) but the KV pool holds {pool * PAGE:,}: shorten the prompt"
                + (" (cut the video, lower its fps, or set VIDEO_MAX_TOKENS lower)" if media else ""))

    def note_checkpoints(self, s, ids, positions):
        """(The tiered cache's retention does not use this: the engine tags each checkpoint with its agent, set_owner / agent.owner_id.)
        Remembers that request s's agent saved (or is about to save) checkpoints of ids at these positions: a bounded
        dict (the last AGENT_NOTES) from agents.prefix_fingerprint(ids, pos) to the agent. A later change that evicts
        per agent asks agent_of_ids(ids, pos) for a checkpoint or spilled entry it holds. The latest writer wins when
        two agents save the same prefix; a fingerprint is cheap (first 4096 tokens + last 64 + pos), not exact."""
        notes = self.__dict__.setdefault("agent_notes", collections.OrderedDict())
        for pos in positions:
            k = agents.prefix_fingerprint(ids, pos)
            notes[k] = s.agent
            notes.move_to_end(k)
        while len(notes) > AGENT_NOTES:
            notes.popitem(last=False)

    def agent_of_ids(self, ids, pos=None):
        """The agent that saved a checkpoint covering ids[:pos] (pos: all of ids), or None when unknown (never noted,
        or dropped from the bounded dict)."""
        return self.__dict__.get("agent_notes", {}).get(agents.prefix_fingerprint(ids, len(ids) if pos is None else pos))

    def client_count(self, s, event, **kw):
        """Per-client counters (frontend/clients.py; counting only, nothing here limits or orders a request): a bounded
        table (CLIENT_STATS, the least recently seen go first). event: "submit" (arrival), "begin" (the prefill starts:
        prompt, cached, wait, media) or "finish" (reason, out)."""
        tot = self.__dict__.setdefault("client_totals", collections.OrderedDict())
        now = time.time()
        t = tot.get(s.client)
        if t is None:
            t = tot[s.client] = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "output_tokens": 0,
                                 "media_tokens": 0, "errors": 0, "cancelled": 0, "wait_s": 0.0, "wait_n": 0,
                                 "first_seen": now, "last_seen": now}
            while len(tot) > CLIENT_STATS:
                tot.popitem(last=False)
        tot.move_to_end(s.client)
        t["last_seen"] = now
        if event == "submit":
            t["requests"] += 1
        elif event == "begin":
            t["prompt_tokens"] += kw["prompt"]
            t["cached_tokens"] += kw["cached"]
            t["media_tokens"] += kw["media"]
            t["wait_s"] += kw["wait"]
            t["wait_n"] += 1
        elif event == "finish":
            t["output_tokens"] += kw["out"]
            if kw["reason"] == "error":
                t["errors"] += 1
            elif kw["reason"] == "cancelled":
                t["cancelled"] += 1

    def client_metrics(self):
        """The per-client series of /metrics (labelled q27:client_*; at most CLIENT_STATS clients)."""
        from clients import label
        live = {}
        for s in self.alive + list(self.waiting):
            if not s.dead:
                live.setdefault(s.client, [0, 0])[0 if s in self.alive else 1] += 1
        out = {}
        for c, t in self.__dict__.get("client_totals", {}).items():
            lb = f'{{client="{label(c)}"}}'
            run, wait = live.get(c, (0, 0))
            out.update({f"q27:client_requests_total{lb}": t["requests"], f"q27:client_running{lb}": run,
                        f"q27:client_waiting{lb}": wait, f"q27:client_prompt_tokens_total{lb}": t["prompt_tokens"],
                        f"q27:client_cached_tokens_total{lb}": t["cached_tokens"],
                        f"q27:client_output_tokens_total{lb}": t["output_tokens"],
                        f"q27:client_media_tokens_total{lb}": t["media_tokens"],
                        f"q27:client_errors_total{lb}": t["errors"], f"q27:client_cancelled_total{lb}": t["cancelled"],
                        f"q27:client_queue_wait_seconds_total{lb}": t["wait_s"],
                        f"q27:client_queue_wait_count{lb}": t["wait_n"]})
        return out

    def agent_count(self, s, prompt, cached):
        """Per-agent totals for the stats block (once per request, when its prefill begins)."""
        tot = self.__dict__.setdefault("agent_totals", collections.OrderedDict())
        t = tot.get(s.agent)
        if t is None:
            t = tot[s.agent] = {"requests": 0, "hit_requests": 0, "prompt_tokens": 0, "cached_tokens": 0}
            while len(tot) > AGENT_STATS:
                tot.popitem(last=False)
        tot.move_to_end(s.agent)
        t["requests"] += 1
        t["hit_requests"] += 1 if cached else 0
        t["prompt_tokens"] += prompt
        t["cached_tokens"] += cached

    def plan_sibling_checkpoint(self, o, n):
        """Asks the engine for a checkpoint at n in the already running (or parked) request o, which has not run
        past n. False when it cannot: o is not in the engine, it is too close to n or to the end of its prompt (a
        chunk of <= 64 tokens would not match an uncut prefill bit for bit), or the engine has no such call."""
        if o.dead or o.phase != PREFILL or o.fed >= n or len(o.eng_ids) - n <= 64:
            return False
        area = -1 if o is self.cur else o.area
        add = getattr(self.engine, "add_checkpoint_at", None)
        if add is None or area is None:
            return False
        try:
            return bool(add(area, n))
        except Exception as e:  # noqa: BLE001 - a sharing hint must not stop the request
            log(f"{o.rid}: checkpoint at {n} not planned: {e}")
            return False

    def matcher(self, grammar):
        """An llguidance matcher of a grammar (structured output); ValueError when it cannot be used."""
        import llguidance

        if self.lltok is None:
            t0 = time.time()
            words = self.engine.mask_row(0)[1] * 8  # (the engine's mask rows: one bit per token of its vocabulary)
            self.lltok = llguidance.LLTokenizer(self.cfg["tokenizer"], n_vocab=words, eos_token=sorted(self.eos))
            log(f"grammar tokenizer ready ({time.time() - t0:.2f} s)")
        m = llguidance.LLMatcher(self.lltok, grammar, log_level=0)
        if m.is_error():
            raise ValueError(f"the output format cannot be used: {m.get_error()}")
        return m

    def prefetch(self, s):
        """Starts decoding the images and videos that lie past the reusable prefix, which begin() will likely
        encode, on threads while the request waits (those inside the prefix are decoded only if the cache misses
        them)."""
        if self.decoder is None:
            from concurrent.futures import ThreadPoolExecutor

            self.decoder = ThreadPoolExecutor(2, thread_name_prefix="image")
        spans, srcs, _ = s.images
        for i, ((start, gh, gw), src) in enumerate(zip(spans, srcs)):
            if start + gh * gw > s.reusable:
                key = i if src[0] == "image" else ("video", src[1])
                if key not in s.decoding:  # (a video: from its first pair past the prefix on)
                    g = src[2] if src[0] == "video" else 0
                    sessions, loan = self.lend(s, key, g)
                    f = self.decoder.submit(self.decode, s, key, sessions, g)
                    if loan >= 0:
                        f.add_done_callback(lambda _, loan=loan: self.returns.append(loan))  # (cancelled too)
                    f.first_pair = g
                    s.decoding[key] = f

    def lend(self, s, key, g=0):
        """(sessions, loan): the parallel decoders for video `key` from its pair g on and a loan of KV pool memory
        covering what they take (-1: none; an image, or a pool that cannot spare it: then one decoder, the memory
        taken beyond the budget)."""
        if not isinstance(key, tuple):
            return 0, -1
        import videoproc

        raw, plan = s.images[2][key[1]]
        plan = videoproc.tail(plan, g)
        try:
            need, sessions = videoproc.memory(raw, plan)
        except ValueError:  # (the decode reports it)
            return 0, -1
        loan = self.engine.kv_lend(need)
        if loan < 0 and sessions > 1:
            need, sessions = videoproc.memory(raw, plan, 1)
            loan = self.engine.kv_lend(need)
        if loan < 0:
            log(f"{s.rid}: decoding a video with {need / 2**20:.0f} MiB of device memory not lent by the KV pool")
        return sessions, loan

    def unlend(self):
        while self.returns:
            self.engine.kv_unlend(self.returns.popleft())

    @staticmethod
    def decode(s, key, sessions=0, g=0):
        """The pixels of image `key` (imageproc.rgb) or the frames of video ("video", k) from its pair g on
        (videoproc.frames; only the samples from the closed key frame before them are decoded)."""
        spans, srcs, videos = s.images
        if isinstance(key, tuple):
            import videoproc

            raw, plan = videos[key[1]]
            return videoproc.frames(raw, videoproc.tail(plan, g), sessions=sessions)
        import imageproc

        _, raw, size, _ = srcs[key]
        return imageproc.rgb(raw, size)

    def drop_decoding(self, s):
        for f in s.decoding.values():
            f.cancel()
        s.decoding.clear()

    def cancel(self, rid):
        s = self.by_id.get(rid)
        if s is None:
            return
        if s in self.waiting:
            self.waiting.remove(s)
        self.finish(s, "cancelled")

    def configure(self, c):
        """Admission settings (cfg at the start, then /admin/concurrency); values are clamped to valid ones."""
        if c.get("target_seqs") is not None:
            self.max_seqs = max(1, min(int(c["target_seqs"]), self.engine_seqs))
        if c.get("admit_kv") is not None:
            self.admit_kv = bool(c["admit_kv"])
        if c.get("kv_reserve") is not None:
            self.kv_reserve = max(0, int(c["kv_reserve"]))
        if c.get("min_seq_tps") is not None:
            self.min_tps = max(0.0, float(c["min_seq_tps"]))
        if c.get("decode_share") is not None:
            x = float(c["decode_share"])
            if x == x:  # (NaN: unchanged)
                self.share = min(max(x, 0.0), 10.0)
                # the decode time already owed was earned at the old share: at most one second of prefill's worth
                self.credit = min(getattr(self, "credit", 0.0), self.share)

    def settings(self):
        return {"target_seqs": self.max_seqs, "engine_seqs": self.engine_seqs, "admit_kv": self.admit_kv,
                "kv_reserve": self.kv_reserve, "min_seq_tps": self.min_tps, "decode_share": self.share,
                "rates": {n: round(self.rate(n), 1) for n in sorted(self.rates)},
                "running": len(self.alive), "waiting": len(self.waiting), "blocked": self.blocked}

    # ------------------------------------------------------------ admission (P7-14)

    def admit_reason(self, s, cached=0):
        """Why admit() would hold s with `cached` tokens of its prompt already in the KV pool: "kv" (no room), "speed" (one more
        request would slow each one below MIN_SEQ_TPS), or None (let in). Side-effect free: it touches neither held / held_until
        nor the metrics or events (admit keeps that bookkeeping, maybe_restore asks it before a restore starts). With nothing
        running the first request always starts."""
        if not self.alive:
            return None
        # (a suspended request waits for room even without ADMIT_KV: let in at once, it would run out again)
        if (self.admit_kv or s.preempted) and not self.kv_room(s, cached=cached):
            return "kv"
        if self.min_tps > 0 and self.predicted_rate(len(self.alive) + 1) < self.min_tps:
            return "speed"
        return None

    def admit(self, s):
        """Whether the first waiting request may start now (below the target number of requests)."""
        held, until = self.held_until
        if held is s and time.time() < until:
            return False
        # (a request whose restore has finished still holds its restored prefix: that is no extra need)
        cached = s.restore_pos if self.alive and s.restore_id is not None else 0
        reason = self.admit_reason(s, cached=cached)
        if reason:
            s.held_reason = reason
        if reason and not s.held:
            s.held = True
            self.m[f'q27:admission_waits_total{{reason="{reason}"}}'] += 1
            log(f"{s.rid}: waits for room ({reason}), {len(self.alive)} running")
            self.send("event", s.rid, "wait", f"waits for room ({reason}), {len(self.alive)} running")
        self.blocked = reason
        self.held_until = (s, time.time() + ADMIT_RECHECK) if reason else (None, 0.0)
        return reason is None

    def head(self):
        """The waiting request the admission looks at: the first one that is not waiting for a restore (the one admit()
        keeps its held_until / blocked bookkeeping for). Without delay hits that is waiting[0]."""
        return next((q for q in self.waiting if getattr(q, "restoring", None) is None), None)

    def admit_waiting(self):
        """Moves the waiting requests that may start into alive, in arrival order. Without SPILL_ASYNC_PROMOTE only the
        head is ever looked at. With it, a request whose checkpoint is loading (state "restoring") is skipped: the
        next ones are admitted meanwhile (Strata's delay hit), and the first one the admission does not let in stops
        the pass, as before."""
        if not self.async_promote:
            while self.waiting and len(self.alive) < self.max_seqs and self.admit(self.waiting[0]):
                self.alive.append(self.waiting.popleft())
            return
        if self.restores is None:
            self.restores, self.restore_bw, self.restore_seen = {}, {}, {}
        self.poll_restores()
        for s in list(self.waiting):
            if len(self.alive) >= self.max_seqs:
                break
            if s.restoring is not None:
                continue
            if self.maybe_restore(s):
                continue
            if not self.admit(s):
                break
            self.waiting.remove(s)
            self.alive.append(s)

    # ------------------------------------------------------------ delay hits (SPILL_ASYNC_PROMOTE)

    def bandwidth(self, on_disk):
        """Bytes/s a restore is expected to load at: measured (within RESTORE_BW_CLAMP of the default), else the default."""
        default = RESTORE_BW_SSD if on_disk else RESTORE_BW_RAM_PINNED if self.restore_pinned else RESTORE_BW_RAM_PAGEABLE
        got = (self.restore_bw or {}).get("ssd" if on_disk else "ram")
        if got is None:
            return default
        lo, hi = RESTORE_BW_CLAMP
        return min(max(got, default * lo), default * hi)

    def est_load_s(self, match):
        return match["bytes"] / self.bandwidth(match["on_disk"]) + RESTORE_OVERHEAD_S

    def prefill_speed(self):
        """(used, raw): the prompt tokens/s the restore decisions use (the measured one within PREFILL_TPS_CLAMP of the default;
        the default until measured) and the raw measured value (prefill_tps, None until measured)."""
        used = min(max(self.prefill_tps or PREFILL_TPS_DEFAULT, PREFILL_TPS_DEFAULT * PREFILL_TPS_CLAMP[0]),
                   PREFILL_TPS_DEFAULT * PREFILL_TPS_CLAMP[1])
        return used, self.prefill_tps

    def est_recompute_s(self, tokens):
        return tokens / self.prefill_speed()[0]

    def measure_prefill(self, tokens, dt):
        """A prefill chunk of `tokens` took dt seconds in the engine."""
        if tokens < 256 or dt <= 0:
            return
        tps = tokens / dt
        self.prefill_tps = tps if self.prefill_tps is None else (
            (1 - PREFILL_TPS_SMOOTH) * self.prefill_tps + PREFILL_TPS_SMOOTH * tps)

    def worth_loading(self, match):
        """Load only if it is clearly quicker than computing the matched prefix again."""
        return self.est_load_s(match) < RESTORE_MARGIN * self.est_recompute_s(match["pos"])

    def maybe_restore(self, s):
        """Before s is admitted: starts the background restore of a spilled checkpoint that matches its prompt and puts
        s in state "restoring" (True). False: nothing to wait for (no match, not worth it, or it could not start); s is
        admitted as usual, and prefix_begin does what it did before (a match judged not worth loading is not promoted)."""
        if s.restore_checked:
            return False
        now = time.time()
        if now < s.restore_defer_until:  # (deferred a moment ago: not asked again before RESTORE_DEFER_RECHECK)
            return False
        s.restore_checked = True
        tier = "none"  # (the counters: where the matched entry is, once known)
        try:
            m = self.engine.spill_match(s.eng_ids, self.spec)
            if m is None:
                self.note_restore("none", "no_match", s)
                return False
            tier = "ssd" if m.get("on_disk") else "ram"
            # A restore is started (and its checkpoint held in the engine) only if the admission would let s in once it has
            # finished: else s waits as it does without one, and this check is made again (the decision is not consumed).
            why = self.admit_reason(s, cached=m["pos"])
            if why is not None:
                s.restore_checked = False
                s.restore_defer_until = now + RESTORE_DEFER_RECHECK
                if s.restore_defer_reason != why:
                    s.restore_defer_reason = why
                    self.m[f'q27:restore_deferred_total{{reason="{why}"}}'] += 1
                return False
            s.restore_defer_reason = None
            s.restore_match = m.get("pos")
            self.note_restore(tier, "matched")
            rec = self.restores.get(m["id"])
            if rec is not None:  # (another request already waits for this entry; a late one is still loading: not waited for)
                if rec["late"]:
                    self.note_restore(tier, "skipped_busy", s)
                    return False
                rec["seqs"].append(s)
                s.restoring, s.restore_id, s.restore_pos = rec, rec["id"], m["pos"]
                s.trace_src = "ssd" if rec["on_disk"] else "ram"
                self.note_restore(tier, "joined", s)
                return True
            if not self.worth_loading(m):
                s.no_sync = True
                self.note_not_worth(tier, m, s)
                log(f"{s.rid}: spilled checkpoint of {m['pos']} tokens not loaded (load ~{self.est_load_s(m):.2f} s, "
                    f"recompute ~{self.est_recompute_s(m['pos']):.2f} s)")
                return False
            # (the restored pages must fit next to what the running requests still need: else nothing is started, the
            # request is admitted as usual and prefix_begin recomputes or promotes as it did without delay hits)
            self.release_finished_cur()  # (its pages count as free below)
            if not self.kv_room(s, cached=m["pos"], extra=-(-m["pos"] // PAGE)):
                self.note_restore(tier, "no_kv_room", s)
                log(f"{s.rid}: spilled checkpoint of {m['pos']} tokens not loaded (the KV pool has no room for it)")
                return False
            before = self.refusal_counts()
            if not self.engine.spill_restore_begin(m["id"]):
                self.note_restore(tier, self.refusal_of(before), s)
                return False
        except Exception as e:  # noqa: BLE001 - delay hits are an optimisation: the request takes the synchronous path
            self.note_restore(tier, "lookup_failed", s)
            log(f"{s.rid}: spilled checkpoint lookup failed ({e})")
            return False
        self.note_restore(tier, "started", s)
        rec = {"id": m["id"], "t0": time.time(), "bytes": m["bytes"], "on_disk": m["on_disk"], "pos": m["pos"],
               "seqs": [s], "late": False, "tier": tier, "ended": False}
        self.restores[m["id"]] = rec
        s.restoring, s.restore_id, s.restore_pos = rec, m["id"], m["pos"]
        s.trace_src = "ssd" if rec["on_disk"] else "ram"
        self.m["q27:restores_started_total"] += 1
        log(f"{s.rid}: loading a spilled checkpoint of {m['pos']} tokens ({m['bytes'] / 1e9:.2f} GB from "
            f"{'SSD' if m['on_disk'] else 'RAM'}, ~{self.est_load_s(m):.2f} s vs ~{self.est_recompute_s(m['pos']):.2f} s to compute)")
        self.send("event", s.rid, "restore", f"loading a cached prefix of {m['pos']} tokens in the background")
        return True

    # ------------------------------------------------------------ restore-decision counters (no effect on the decisions)

    def note_restore(self, tier, outcome, s=None):
        """Counts one restore decision (RESTORE_OUTCOMES; tier "none": RESTORE_NONE_OUTCOMES) and, with s, keeps it as the request's
        (the trace's req.restore / restore_tier). Never raises: the counters must not change what the scheduler does."""
        try:
            if self.restore_counts is None:
                self.restore_counts = collections.Counter()
            self.restore_counts[(tier, outcome)] += 1
            self.m[f'q27:restore_decisions_total{{tier="{tier}",outcome="{outcome}"}}'] += 1
            if s is not None:
                s.restore_outcome, s.restore_tier = outcome, (tier if tier in RESTORE_TIERS else None)
        except Exception:  # noqa: BLE001
            pass

    def note_not_worth(self, tier, m, s):
        """A match judged not worth loading: counted, with its numbers (bytes, estimated load / recompute seconds, the bandwidth the
        estimate used) summed per tier and kept as the last ones."""
        self.note_restore(tier, "not_worth_loading", s)
        try:
            if self.restore_not_worth is None:
                self.restore_not_worth = {}
            load, recompute = self.est_load_s(m), self.est_recompute_s(m["pos"])
            if s is not None:
                s.restore_est = {"est_load_s": round(load, 4), "est_recompute_s": round(recompute, 4)}
            w = self.restore_not_worth.setdefault(tier, {"n": 0, "bytes": 0, "load_s": 0.0, "recompute_s": 0.0, "last": None})
            w["n"] += 1
            w["bytes"] += int(m["bytes"])
            w["load_s"] += load
            w["recompute_s"] += recompute
            used, raw = self.prefill_speed()
            w["last"] = {"tokens": m["pos"], "bytes": int(m["bytes"]), "load_s": load, "recompute_s": recompute,
                         "bandwidth": self.bandwidth(m.get("on_disk")), "prefill_tps": used, "prefill_tps_raw": raw}
            self.m[f'q27:restore_not_worth_bytes_total{{tier="{tier}"}}'] += int(m["bytes"])
            self.m[f'q27:restore_not_worth_load_seconds_total{{tier="{tier}"}}'] += load
            self.m[f'q27:restore_not_worth_recompute_seconds_total{{tier="{tier}"}}'] += recompute
        except Exception:  # noqa: BLE001
            pass

    def note_lost(self, s, cached, pos):
        """A request whose restore had finished began with `cached` < `pos` tokens: the restored checkpoint was lost before its
        prefix_begin (evicted under page pressure while it waited for admission). Counted as restored_lost (per tier) and its
        tokens summed; s keeps "restored" as its outcome (the trace and the zero-hit view read that). Never raises."""
        try:
            self.note_restore(s.restore_tier or s.trace_src or "ram", "restored_lost")
            self.m["q27:restore_lost_tokens_total"] += pos - cached
        except Exception:  # noqa: BLE001
            pass

    def refusal_counts(self):
        """The engine's spill_restore_begin refusal counters (RESTORE_REFUSALS) before a begin, or None (an engine without them)."""
        try:
            sp = self.engine.spill_stats()
            return {k: sp[k] for k, _ in RESTORE_REFUSALS} if all(k in sp for k, _ in RESTORE_REFUSALS) else None
        except Exception:  # noqa: BLE001
            return None

    def refusal_of(self, before):
        """Why a spill_restore_begin returned 0: the first of its counters that moved since `before` (nothing else moves them between the
        two reads: the poll is not called in between), else "begin_refused" (out of memory, no file, an engine without the counters)."""
        after = self.refusal_counts() if before is not None else None
        if after is not None:
            for key, outcome in RESTORE_REFUSALS:
                if after[key] > before[key]:
                    return outcome
        return "begin_refused"

    def restore_ended(self, rec, outcome):
        """A started restore's end (RESTORE_ENDS), counted once per record (a timed-out one that the poll sees end later is not
        counted again); the requests that still wait for it get it as their outcome."""
        if rec.get("ended", True):
            return
        rec["ended"] = True
        self.note_restore(rec.get("tier") or ("ssd" if rec.get("on_disk") else "ram"), outcome)
        for q in rec.get("seqs", ()):
            if getattr(q, "restoring", None) is rec:
                q.restore_outcome = outcome

    def restore_decisions(self):
        """The stats snapshot's "restore_decisions": per tier the count of each outcome, and the not_worth_loading numbers."""
        counts = {}
        for (tier, outcome), n in (self.restore_counts or {}).items():
            counts.setdefault(tier, {})[outcome] = n
        used, raw = self.prefill_speed()
        return {"counts": counts, "not_worth": {t: dict(w) for t, w in (self.restore_not_worth or {}).items()},
                "lost_tokens": int(self.m["q27:restore_lost_tokens_total"]), "prefill_tps": used, "prefill_tps_raw": raw,
                "outcomes": list(RESTORE_OUTCOMES), "none_outcomes": list(RESTORE_NONE_OUTCOMES)}

    def tiers_with_decisions(self, block):
        """The tiers block with the restore decisions in it (the status page's tier panel reads them there)."""
        if isinstance(block, dict) and "error" not in block:
            block["restore_decisions"] = self.restore_decisions()
        return block

    def release_finished_cur(self):
        """A finished request (its output complete, its end checkpoint saved by finish) still holds the pages of its
        sequence in the engine until the next prefix_begin / reset: a restore started now would not find them free (the
        engine counts only free pages and pages only checkpoints hold). Nothing needs that sequence any more (its
        history and stats are kept by finish; a running request's pages are in the engine or its parking area, never
        touched here), so it is released: the next request's prefix_begin resets anyway."""
        cur = self.cur
        if cur is None or not cur.dead:
            return False
        self.engine.reset()
        self.cur = None
        return True

    def release(self, rec, why):
        n = 0
        for q in rec["seqs"]:
            if q.restoring is rec:
                q.restoring = None
                n += 1
        self.restore_released += n
        return n

    def engine_release(self, entry_id):
        """Tells the engine nobody waits for the restored checkpoint of `entry_id` any more (it stops being held against
        eviction). An older engine build has no such call; failures are not worth stopping for."""
        if not entry_id or not hasattr(self.engine, "spill_release"):
            return
        try:
            self.engine.spill_release(entry_id)
        except Exception as e:  # noqa: BLE001 - an optimisation hint
            log(f"spill_release: {e}")

    def release_restored(self, s):
        """s no longer needs the checkpoint restored for it (it began, or ended before): released in the engine unless the
        restore is still loading for another request, or another request that shares it has not begun yet."""
        eid = getattr(s, "restore_id", None)
        if eid is None:
            return
        s.restore_id, s.restore_pos = None, 0
        if any(q is not s and not q.dead and getattr(q, "restore_id", None) == eid for q in self.alive + list(self.waiting)):
            return
        self.engine_release(eid)

    def detach_restore(self, s):
        """s stops waiting for its restore (cancelled, finished, preempted). The last one to leave a restore that is still
        loading releases it in the engine, which then does not hold the checkpoint for nobody."""
        rec = getattr(s, "restoring", None)
        if rec is None:
            return
        s.restoring, s.restore_id, s.restore_pos = None, None, 0
        if s in rec["seqs"]:
            rec["seqs"].remove(s)
        if not rec["seqs"] and not rec["late"]:
            rec["late"] = True  # (no new request waits for it either; the engine goes on loading it)
            self.engine_release(rec["id"])

    def poll_restores(self):
        """Advances the engine's restores; requests whose checkpoint is visible (or failed, or took longer than
        RESTORE_TIMEOUT_S) become admissible. Never blocks. Returns how many requests it released. A failing engine poll
        is logged (at most once a second) and tried again by the next call: the restores stay queued, and the timeout
        still releases their requests."""
        if not self.restores:
            return 0
        now = time.time()
        freed = 0
        try:
            done = self.engine.spill_restore_poll()
        except Exception as e:  # noqa: BLE001 - the restores stay; a fatal engine error kills the worker at its next call
            done = []
            if time.monotonic() - self.last_poll_error > 1.0:
                self.last_poll_error = time.monotonic()
                log(f"restore poll failed ({e}); trying again")
        self.restore_completed += len(done)
        for sid, ok in done:
            rec = self.restores.pop(sid, None)
            if rec is None:
                continue
            dt = now - rec["t0"]  # (the wall time: for the log only; the speeds come from learn_speeds)
            log(f"restore of {rec['pos']} tokens ended after {dt:.2f} s" + ("" if ok else " (failed)"))
            self.restore_ended(rec, "restored" if ok else "failed")
            freed += self.release(rec, "done")
        if any(ok for _sid, ok in done):
            self.learn_speeds()
        for rec in self.restores.values():
            if not rec["late"] and now - rec["t0"] > RESTORE_TIMEOUT_S:
                rec["late"] = True  # (the engine goes on loading it; nobody waits for it any more)
                self.m["q27:restore_timeouts_total"] += 1
                self.restore_ended(rec, "timed_out")
                log(f"restore of {rec['pos']} tokens took over {RESTORE_TIMEOUT_S:.0f} s: its requests start without it")
                freed += self.release(rec, "timeout")
                self.engine_release(rec["id"])  # (its checkpoint must not stay held for nobody)
        return freed

    def learn_speeds(self):
        """Teaches restore_bw from the engine's pure timings (spill_stats): "ssd" from the SSD reads (ssd_read_ns / ssd_read_bytes),
        "ram" from the host -> device copies of async restores (h2d_ns / h2d_bytes). Each is a delta since the last measurement,
        taken once it covers RESTORE_BW_MIN_SAMPLE bytes (smaller deltas keep accumulating); a counter that went back (the engine
        restarted) starts a new baseline. Never raises: a failing stats call teaches nothing."""
        try:
            sp = self.engine.spill_stats()
        except Exception:  # noqa: BLE001 - no measurement is no lesson
            return
        if self.restore_seen is None:
            self.restore_seen = {}
        if self.restore_bw is None:
            self.restore_bw = {}
        for kind, bkey, nkey in (("ssd", "ssd_read_bytes", "ssd_read_ns"), ("ram", "h2d_bytes", "h2d_ns")):
            if bkey not in sp or nkey not in sp:  # (an older engine: nothing to learn from)
                continue
            now_b, now_n = int(sp[bkey]), int(sp[nkey])
            base = self.restore_seen.get(kind, (0, 0))  # (a new engine's counters start at 0)
            if now_b < base[0] or now_n < base[1]:  # (the engine restarted: its counters went back)
                self.restore_seen[kind] = (now_b, now_n)
                continue
            db, dn = now_b - base[0], now_n - base[1]
            if db < RESTORE_BW_MIN_SAMPLE or dn <= 0:
                continue
            self.restore_seen[kind] = (now_b, now_n)
            bw = db / (dn / 1e9)
            old = self.restore_bw.get(kind)
            self.restore_bw[kind] = bw if old is None else (1 - RESTORE_BW_SMOOTH) * old + RESTORE_BW_SMOOTH * bw

    def restore_due(self):
        """For the decode loops: whether a restore ended and released a request, so the turn should end and let the admission
        run (cheap and false without SPILL_ASYNC_PROMOTE)."""
        if not self.restores:
            return False
        now = time.monotonic()
        if now - self.last_restore_poll < RESTORE_POLL_S:
            return False
        self.last_restore_poll = now
        return self.poll_restores() > 0

    def live_prefix(self, s):
        """Tokens of s's prompt whose KV pages a running request holds already (a shared prefix)."""
        p = s.ids_bytes()
        n = max((lcp_bytes(p, o.ids_bytes()[:4 * o.fed]) for o in self.alive if o.started and o is not s), default=0)
        return n // PAGE * PAGE

    def kv_room(self, s, cached=0, extra=0):
        """Whether the KV pool holds s next to the running requests: the free pages and the pages only
        checkpoints hold (evicted when needed) cover the rest of each prompt, kv_reserve tokens of output of
        each request, and the parking areas of one more request. For a restore (maybe_restore): `cached` tokens of s's
        prompt come from the restored checkpoint, whose `extra` pages are taken from the pool first."""
        st = self.engine.cache_stats()
        room = st["free_pages"] + st["checkpoint_only_pages"]
        parked = sum(1 for o in self.alive if o.area is not None)
        room -= max(0, len(self.alive) - parked) * st["park_pages"]  # (n + 1 requests park n at most)
        need = 0
        for o in self.alive + [s]:
            done = o.fed if o.started else self.live_prefix(o)
            if o is s and cached:
                done = max(done, cached)
            prompt = len(o.eng_ids) - done
            out = min(max(0, o.max_new - len(o.out)), self.kv_reserve)
            need += -(-max(0, prompt) // PAGE) + -(-out // PAGE)
        return need + extra <= room

    def predicted_rate(self, n):
        """tok/s per request with n requests decoding together: measured, or scaled from the largest measured
        number below n by the step time; no limit before anything was measured."""
        if n in self.rates:
            return self.rate(n)
        below = [m for m in self.rates if m < n]
        if not below:
            return float("inf")
        m = max(below)
        return self.rate(m) * step_ms(m) / step_ms(n)

    def rate(self, n):
        tokens, seconds = self.rates[n]
        return tokens / seconds

    def measure(self, n, tokens, dt):
        """A decode turn of n requests: tokens in all, dt seconds. The sums decay with a time constant of about
        RATE_WINDOW seconds of decoding with n requests, so a slow turn (a graph capture) weighs by its time."""
        if dt <= 0:
            return
        k = max(0.0, 1.0 - dt / RATE_WINDOW)
        t, sec = self.rates.get(n, (0.0, 0.0))
        self.rates[n] = [t * k + tokens / n, sec * k + dt]

    # ------------------------------------------------------------ prefix cache helpers

    def best_history(self, prompt):
        """(n, h): the longest common prefix n (tokens, not capped) of the prompt with a recent prompt + output, and
        that history entry h (int32 bytes); (0, None) when none shares a token."""
        p = array.array("i", prompt).tobytes()
        best, best_h = 0, None
        for h in self.history:
            lo, hi = best, min(len(p), len(h)) // 4  # binary search on memcmp'd slices
            if p[:4 * lo] != h[:4 * lo]:
                continue
            while lo < hi:
                mid = (lo + hi + 1) // 2
                lo, hi = (mid, hi) if p[4 * lo:4 * mid] == h[4 * lo:4 * mid] else (lo, mid - 1)
            if lo > best or best_h is None:
                best, best_h = lo, h
        return (best, best_h) if best > 0 else (0, None)

    def reusable(self, prompt):
        """Tokens of the prompt an ideal prefix cache could reuse: the longest common prefix with a recent
        prompt + output (the rest is new to the server). cached / reusable measures the cache itself."""
        return max(0, min(self.best_history(prompt)[0], len(prompt) - 1))  # (the engine always runs the last prompt token)

    def divergence(self, s):
        """Where s's prompt leaves the best earlier prompt + output although both go on (a re-rendered answer, an edited
        message, a changed system prompt: the cache cannot reuse past it): (index, history entry), else None. A
        prompt that only extends the history is no divergence."""
        n, h = s.best
        if h is None or n >= min(len(s.prompt), len(h) // 4):
            return None
        return n, h

    def text_around(self, ids, i):
        """The decoded text of the ~16 tokens before and after index i of ids (newlines escaped, truncated), for the
        divergence log; the tokenizer loads with the first use. Never raises."""
        try:
            if self.dec_tok is None:
                from tokenizers import Tokenizer

                self.dec_tok = Tokenizer.from_file(self.cfg["tokenizer"])
            f = lambda part: self.dec_tok.decode(list(part), skip_special_tokens=False)[:160].replace("\n", "\\n")  # noqa: E731
            return f(ids[max(0, i - 16):i]), f(ids[i:i + 16])
        except Exception as e:  # noqa: BLE001 - a diagnostic must not stop a request
            return f"?({type(e).__name__})", ""

    def checkpoints(self, prompt, reusable):
        """Checkpoints of a prompt (docs/architecture.md §9); see plan_checkpoints."""
        return plan_checkpoints(prompt, reusable, self.im_start, self.user, self.breaks, self.vision_end)

    # ------------------------------------------------------------ scheduling

    def run(self):
        self.send("ready", {"max_tokens": self.engine.max_tokens, "max_seqs": self.engine_seqs, "spec": self.spec,
                            "vision": self.engine.has_vision})
        self.send("memory", self.engine.memory_report())
        self.send("config", self.settings(), None)
        log(f"{self.engine_seqs} sequences at once (target {self.max_seqs}, KV admission {'on' if self.admit_kv else 'off'}, "
            f"min {self.min_tps:g} tok/s per request), decode share {self.share}, quantum {self.quantum * 1000:.0f} ms, "
            f"{'speculative decoding (' + str(self.engine.spec_block) + '-row blocks)' if self.spec else 'no speculative decoding'}, "
            f"{'batched decode steps' if self.batch else 'decode in turns'}")
        while True:
            idle = not self.alive and not self.waiting and not self.restores
            # A backup due now is one copy per iteration, so the poll does not wait (a request is admitted after it).
            tp = time.perf_counter()
            self.poll(block=idle, wait=0.0 if self.backup_due() else self.backup_wait())
            if idle:  # (the wait for a message: nothing to run)
                self.clock.add('idle', time.perf_counter() - tp)
            head = self.head()
            if head is None or self.held_until[0] is not head:
                self.blocked = None
            self.admit_waiting()
            job = self.pick()
            if job:
                self.guarded(*job)
            elif self.restores:  # (only restores to wait for: a message wakes this up early)
                tp = time.perf_counter()
                self.conn.poll(RESTORE_POLL_S)
                self.clock.add('idle', time.perf_counter() - tp)
            elif self.backup_due():  # (still idle after the poll: no request arrived)
                tp = time.perf_counter()
                self.backup_one()
                self.clock.add('spill', time.perf_counter() - tp)
            # (stats also once more when the work is done, and after each idle wait)
            self.report(force=not (self.alive or self.waiting))
            if self.tiers is not None:
                tp = time.perf_counter()
                try:
                    self.tiers.tick(idle=not self.alive and not self.waiting)
                except Exception as e:  # noqa: BLE001 - the cache policy must not stop the engine
                    log(f"tiered cache: {e}")
                self.clock.add('spill', time.perf_counter() - tp)

    def report(self, force=False):
        """Metrics and admission settings every 2 s, stats snapshots every STATS_INTERVAL (also from inside a
        long decode turn: one request alone decodes until it ends or a message arrives)."""
        now = time.time()
        if now - self.last_metrics > 2.0:
            self.send("metrics", self.metrics())
            self.send("config", self.settings(), None)
        if force or now - self.last_stats > STATS_INTERVAL:
            self.send("stats", self.stats())
        if self.trace is not None:
            self.trace.snap(self, now)

    def can_prefill(self, s):
        o = s.share_with
        if o is not None and not s.started and o not in self.alive:
            # (o was preempted back into the queue or is gone: with the slots full of waiters it could never be admitted)
            s.share_with, s.share_len = None, 0
            o = None
        if not s.started and o is not None and not o.dead and o.phase == PREFILL and not (o.started and o.fed >= s.share_len):
            return False
        # Image embeddings of a request live in one shared pinned table until its prompt has run, so only one
        # request with images may be part-way through its prompt.
        if s.images and not s.started:
            return not any(o.images and o.started and o.phase == PREFILL for o in self.alive)
        return True

    def pick(self):
        prefills = [s for s in self.alive if s.phase == PREFILL and self.can_prefill(s)]
        decodes = [s for s in self.alive if s.phase == DECODE]
        if not prefills:
            self.credit = 0.0
        if prefills and (not decodes or self.credit <= 0):
            return ("prefill", min(prefills, key=lambda s: (s.rest(), s.arrival)))
        if self.batch and len(decodes) >= 2:
            return ("batch", decodes)
        if decodes:
            return ("decode", min(decodes, key=lambda s: s.last_run))
        return None

    def guarded(self, kind, s):
        """Runs a turn; KV pool full: preempts another request and retries; engine errors end the request."""
        t0 = time.time()
        self.touch()
        self.clock.enter("prefill" if kind == "prefill" else "decode")
        try:
            return self._guarded(kind, s)
        finally:
            self.clock.leave()
            self.touch()
            self.m["q27:engine_busy_seconds_total"] += time.time() - t0

    def _guarded(self, kind, s):
        while True:
            if kind == "batch":  # (s: the decoding requests; a retry after a preemption keeps the rest)
                s = [o for o in s if o.phase == DECODE and not o.dead]
                if len(s) < 2:
                    if not s:
                        return None
                    kind, s = "decode", s[0]
            try:
                if kind == "batch":
                    return self.batch_turn(s)
                return self.prefill_turn(s) if kind == "prefill" else self.decode_turn(s)
            except self.KvFull:
                if kind != "batch" and s.started and s is self.cur:
                    s.fed = self.engine.pos  # (a prompt may have run part of the way)
                # A restore that completed meanwhile makes its checkpoint visible: poll once, and retry the turn without
                # preempting anyone if any ended. (The engine evicts a loading checkpoint only when nothing else can go:
                # evict_checkpoint takes non-held ones first, then the oldest held, then finishes the oldest loading one
                # synchronously and evicts it.)
                if self.restores:
                    before = self.restore_completed
                    self.poll_restores()
                    if self.restore_completed > before:
                        continue
                # The latest request gives way, also when it is the one that ran out: suspending an earlier
                # one instead lets the two take turns suspending each other (P7-14).
                started = [o for o in self.alive if o.started and not o.dead]
                victim = max(started, key=lambda o: o.arrival, default=None)
                if victim is None or (kind != "batch" and started == [s]):
                    log(f"{s.rid}: the KV pool cannot hold it ({self.engine.pos} tokens)")
                    self.finish(s, "length")
                    return None
                self.suspend(victim)
                if victim is s:
                    return None
            except ImageError as e:  # (an image the server could read the size of but not decode)
                log(f"{s.rid}: {e}")
                self.send("error", s.rid, str(e), 400)
                self.finish(s, "error", save=False, notify=False)
                self.engine.reset()
                self.cur = None
                return None
            except RuntimeError as e:
                msg = str(e)
                if "check failed" not in msg:  # a CUDA error: the context is unusable, restart the process
                    raise
                for o in s if kind == "batch" else [s]:
                    log(f"{o.rid}: {msg}")
                    self.send("event", o.rid, "error", msg)
                    self.send("error", o.rid, msg)
                    self.finish(o, "error", save=False, notify=False)
                self.engine.reset()
                self.cur = None
                return None

    def load(self, s):
        """Makes s the engine's running sequence (parks the running one, if it is still alive)."""
        if self.cur is s:
            return
        cur = self.cur
        t0 = time.time()
        if cur is not None and not cur.dead and cur.started:
            if s.area is not None:
                a = s.area
                self.engine.seq_swap(a)
                cur.area, s.area = a, None
            else:
                cur.area = self.engine.seq_park()
            self.m["q27:sequence_switches_total"] += 1
            self.m["q27:switch_seconds_total"] += time.time() - t0
        elif s.area is not None:
            self.engine.seq_unpark(s.area)
            s.area = None
        self.cur = s
        if not s.started:
            self.begin(s)

    def restored_count(self):
        """The engine's count of restored tier entries (None without tiers or an engine that does not report it): a
        prefix_begin that changes it did a synchronous restore."""
        if self.tiers is None:
            return None
        try:
            return self.engine.spill_stats()["restored"]
        except Exception:  # noqa: BLE001 - only the time split depends on it
            return None

    def trace_split(self):
        """(restored_ram, restored_disk) of the engine's counters, or None (the request trace: where a synchronous restore came from)."""
        try:
            sp = self.engine.spill_stats() if self.tiers is not None else {}
            return (sp["restored_ram"], sp["restored_disk"]) if "restored_ram" in sp else None
        except Exception:  # noqa: BLE001
            return None

    def trace_restored_from(self, s, before):
        """"ram" / "ssd" when this request's start restored a tiered entry (a synchronous restore in prefix_begin, or the
        background one it waited for), else None."""
        after = self.trace_split() if before is not None else None
        if after is not None:
            if after[1] > before[1]:
                return "ssd"
            if after[0] > before[0]:
                return "ram"
        return s.trace_src

    def begin(self, s):
        """prefix_begin: restores the deepest cached prefix (the engine's state is reset first)."""
        self.cur = None  # (prefix_begin drops whatever the engine held)
        if s.no_sync:  # (loading its spilled match was judged slower than computing it: prefix_begin must not load it)
            self.engine.spill_sync_lookup(False)
        # Retention: the checkpoints this sequence saves (also while it is parked) belong to its agent (an older engine: a no-op).
        set_owner = getattr(self.engine, "set_owner", None)
        if set_owner is not None:
            set_owner(agents.owner_id(s.agent))
            if self.tiers is not None:  # (the owner id is a hash: the policy must be told which owners are `auto:` agents)
                self.tiers.note_agent(s.agent, agents.owner_id(s.agent))
        tr = time.perf_counter()
        restored0 = self.restored_count()
        split0 = self.trace_split() if s.cached is None else None  # (the trace and the sync_restored counter)
        # The checkpoint a finished restore loaded for s (release_restored resets restore_pos below): the first begin only
        restored_pos = s.restore_pos if s.cached is None and s.restore_outcome == "restored" else 0
        try:
            cached = self.engine.prefix_begin(s.eng_ids, at=s.at, spec=self.spec)
        finally:
            if restored0 is not None and self.restored_count() != restored0:  # (a tier restore ran in it: the loop was blocked)
                self.clock.add("restore", time.perf_counter() - tr)
            if s.no_sync:
                self.engine.spill_sync_lookup(True)
        self.release_restored(s)  # (a hit has cleared it; if prefix_begin took another checkpoint, release this one)
        self.cur = s
        s.started, s.fed = True, cached
        if s.cached is None:
            s.cached, s.begun = cached, time.time()
            if restored_pos and cached + PAGE < restored_pos:  # (the restored prefix was evicted before it was used: recomputed)
                self.note_lost(s, cached, restored_pos)
            data = s.ids_bytes()
            s.head = request_trace.head_hashes(data)  # (the live zero-hit view: the start message carries the first 16 ...)
            # ... and, for a long prompt, the whole chain packed (8 B a block, <= 8 KB): the shared-prefix depth (tools/zero_hit.py)
            s.chain = request_trace.chain_bytes(data) if len(s.prompt) >= request_trace.CHAIN_MIN_TOKENS else None
            self.m["q27:prompt_tokens_total"] += len(s.prompt)
            self.m["q27:cached_tokens_total"] += cached
            self.agent_count(s, len(s.prompt), cached)
            from stats import media_of  # (the frontend dir is on sys.path)
            self.client_count(s, "begin", prompt=len(s.prompt), cached=cached, wait=s.begun - s.arrival,
                              media=(media_of(s.images) or {}).get("tokens", 0))
            self.note_checkpoints(s, s.prompt, s.at)  # (s.at grew if a sibling shared a prefix with it since submit)
            self.m["q27:reusable_tokens_total"] += s.reusable
            if s.reusable > 0:  # (a continuing conversation: what the cache itself can be judged by)
                self.m["q27:turn2_requests_total"] += 1
                self.m["q27:turn2_reusable_tokens_total"] += s.reusable
                self.m["q27:turn2_cached_tokens_total"] += min(cached, s.reusable)
            log(f"{s.rid}: prompt {len(s.prompt)} tokens, cached {cached} of {s.reusable} reusable, "
                f"waited {time.time() - s.arrival:.2f} s, checkpoints at {s.at}")
            if (div := self.divergence(s)) is not None:
                # Why a continuing conversation missed the cache: the first token that differs from the best earlier
                # prompt + output, with the text around it (usually a re-rendered answer or an edited message).
                s.diverged_at = i = div[0]
                self.m["q27:prefix_diverged_total"] += 1
                old_ids = array.array("i")
                old_ids.frombytes(div[1][4 * max(0, i - 16):4 * (i + 16)])
                before, new_after = self.text_around(s.prompt, i)
                _, old_after = self.text_around(list(old_ids), min(i, 16))
                log(f"{s.rid}: diverges from its best earlier sequence at token {i} (prompt {len(s.prompt)}, history "
                    f"{len(div[1]) // 4}); before: {before!r}; history after: {old_after!r}; prompt after: {new_after!r}")
            restored_from = self.trace_restored_from(s, split0)
            if self.tiers is not None:
                if not s.restore_checked:  # (no restore check in this stay in the queue: delay hits off, or not looked at)
                    self.note_restore("none", "not_checked", s)
                if restored_from is not None and s.trace_src is None:  # (prefix_begin promoted an entry itself)
                    self.note_restore(restored_from, "sync_restored")
            if self.trace is not None:
                self.trace.request(s, restored_from)
            self.send("start", s.rid, {"cached": cached, "zh": {  # (the live zero-hit view, stats.py: at begin, as the trace's req)
                "agent": s.agent_id or s.agent, "begun": s.begun, "prompt_tokens": len(s.prompt), "cached": cached,
                "h0": s.head[0] if s.head else None, "h15": s.head[15] if s.head and len(s.head) >= 16 else None,
                "restore": s.restore_outcome, "restore_tier": s.restore_tier, "restore_pos": s.restore_match,
                **({"chain": s.chain} if s.chain is not None else {}), **(s.restore_est or {})}})
        else:  # (after a preemption or a forced output)
            log(f"{s.rid}: resumed at {len(s.eng_ids)} tokens, {cached} restored from the prefix cache")
        if s.images:
            spans, srcs, _ = s.images
            self.engine.mm_set(spans)
            t0, encoded, waited = time.time(), 0, 0.0
            tm = time.perf_counter()

            def pixels(key, g=0):
                """The image's pixels, or the video's frames from its pair g on."""
                nonlocal waited
                t1, f = time.time(), s.decoding.pop(key, None)
                loan, lost = -1, False
                try:
                    if f is not None and f.first_pair <= g:  # (prefetched from its first pair past the prefix)
                        out = f.result()
                        return out[2 * (g - f.first_pair):] if isinstance(key, tuple) else out
                    if f is not None:  # (the cache restored less than the prefetch expected: earlier pairs too)
                        f.cancel()
                    sessions, loan = self.lend(s, key, g)
                    return self.decode(s, key, sessions, g)
                except Exception as e:  # noqa: BLE001 - any decoder error is the client's, but a lost CUDA context
                    if getattr(e, "device_lost", False):  # (videoproc.DeviceLost: the process ends, the server's 503)
                        lost = True
                        raise
                    raise ImageError(f"cannot decode {'video' if isinstance(key, tuple) else 'image'}: {e}") from e
                finally:
                    if not lost:  # (on a dead context the return would fail and hide the decode's error)
                        if loan >= 0:
                            self.engine.kv_unlend(loan)
                        self.unlend()
                    waited += time.time() - t1

            i, frames = 0, {}
            while i < len(spans):
                start, gh, gw = spans[i]
                src = srcs[i]
                if start + gh * gw <= cached:  # (images inside the restored prefix need no embeddings)
                    i += 1
                    continue
                if src[0] == "image":
                    self.engine.mm_encode_rgb(i, pixels(i), src[3])
                    i, encoded = i + 1, encoded + 1
                    continue
                k = src[1]  # (a video: its pairs from here to its end, encoded together)
                j = i
                while j < len(spans) and srcs[j][0] == "video" and srcs[j][1] == k:
                    j += 1
                # (the pairs from the first one past the restored prefix to the video's end: decoded from there)
                frames[k] = pixels(("video", k), src[2])
                self.engine.mm_encode_frames(i, frames[k][:2 * (j - i)], src[3])
                i, encoded = j, encoded + j - i
            frames.clear()
            self.clock.add("media", time.perf_counter() - tm)
            self.drop_decoding(s)  # (the pixels are not kept: a suspended request that needs them decodes again)
            log(f"{s.rid}: images {len(spans)} ({sum(gh * gw for _, gh, gw in spans)} tokens), encoded {encoded} "
                f"in {time.time() - t0:.3f} s ({waited:.3f} s decoding or waiting for it)")

    def prefill_turn(self, s):
        self.load(s)
        t0, fed0 = time.time(), s.fed
        rest = s.eng_ids[s.fed:]
        if len(rest) > self.chunk:
            s.fed += self.engine.prefill(rest, self.chunk, spec=self.spec)
            self.measure_prefill(s.fed - fed0, time.time() - t0)
        else:
            left = s.max_new - len(s.out)
            seed = s.rng.getrandbits(63)
            if s.presence or s.frequency:
                self.engine.penalty_init(s.out)  # (after a preemption the earlier output counts too)
            if s.biased:  # (min_tokens: output token j is at position len(prompt) + j)
                self.engine.bias_set(s.bias, len(s.prompt) + s.min_tokens if s.min_tokens > len(s.out) else 0)
            extra = dict(min_p=s.min_p, presence=s.presence, frequency=s.frequency, logprobs=s.logprobs,
                         masked=s.gm is not None, biased=s.biased)
            # A step ends at the end of the reasoning when a forced output or a grammar follows it, so the engine holds
            # no tokens past it (sampled without the forced tokens, or the masks).
            until = s.force[0] if s.force is not None else s.grammar_after if s.matcher is not None and s.gm is None \
                else None
            if s.gm is not None:
                write_mask(self.engine, s.gm, 0)
            if self.spec:
                tok = self.engine.spec_begin(rest, s.temperature, s.top_k, s.top_p, seed=seed,
                                             uniform=s.rng.random(), max_new=left, until=until,
                                             ignore_eos=s.ignore_eos, **extra)
            else:
                tok = self.engine.forward_sample(rest, s.temperature, s.top_k, s.top_p, s.rng.random(), **extra)
            s.fed = len(s.eng_ids)
            s.phase = DECODE
            if s.first_token is None:
                s.first_token = time.time()
        fed = s.fed  # (a forced output in the emit starts the request again: s.fed is 0 after it)
        if s.phase == DECODE:
            self.emit(s, [tok], self.engine.logprobs() if s.logprobs >= 0 else None)
        dt = time.time() - t0
        s.last_run = time.time()
        s.prefill_s += dt
        self.m["q27:prefill_turn_seconds_total"] += dt
        s.computed += fed - fed0
        if s.phase == DECODE and not s.dead:
            # The server answers a request its stop string ends with this and its own count of the steps after
            # it, rather than wait for "done", which follows the cancel only after the engine's next step.
            self.send("prefilled", s.rid, {"ttft": s.first_token - s.arrival, "prefill_s": s.prefill_s,
                                           "computed_tokens": s.computed, "drafted": s.drafted,
                                           "draft_accepted": s.draft_accepted, "draft_block": self.draft_block if self.spec else 0})
        self.m["q27:prefill_tokens_total"] += fed - fed0
        if any(o.phase == DECODE for o in self.alive if o is not s):
            self.credit += self.share * dt

    def decode_turn(self, s):
        self.load(s)
        t0 = time.time()
        others = sum(1 for o in self.alive if o is not s) > 0
        has_prefill = any(o.phase == PREFILL for o in self.alive)
        turn = min(self.quantum, max(self.credit, 0.0)) if has_prefill else self.quantum
        wait = self.decode_wait(s, t0) if has_prefill else 0.0
        step, n0 = 0.0, len(s.out)
        while not s.dead and s.phase == DECODE:  # (a forced output makes it a prefill again)
            now = time.time()
            last = (others and now + step >= t0 + turn) or self.conn.poll(0) or self.restore_due() or bool(self.returns)
            ts = time.time()
            if self.spec:
                if s.gm is not None:
                    write_masks(self.engine, s.gm, self.engine.spec_draft(), 0, self.eos)
                toks = self.engine.spec_step(ahead=not last)
                self.m["q27:spec_verify_calls_total"] += 1
                self.count_draft(s, toks, self.engine.last_step_block - 1)
            else:
                if s.gm is not None:
                    write_mask(self.engine, s.gm, 0)
                toks = [self.engine.forward_sample([s.out[-1]], s.temperature, s.top_k, s.top_p, s.rng.random(),
                                                   min_p=s.min_p, presence=s.presence, frequency=s.frequency,
                                                   logprobs=s.logprobs, masked=s.gm is not None,
                                                   biased=s.biased)]
            step = max(step * 0.8, time.time() - ts)
            s.steps += 1
            self.emit(s, toks, self.engine.logprobs() if s.logprobs >= 0 else None)
            if last:
                break
            self.report()
        dt = time.time() - t0
        s.last_run = time.time()
        s.decode_s += dt
        self.count_decode(has_prefill, [(s, len(s.out) - n0, wait)], dt)
        if not others and self.spec:
            self.measure(1, len(s.out) - n0, dt)
        if has_prefill:
            self.credit -= dt

    def batch_turn(self, seqs):
        """Batched speculative steps of the decoding requests (each one parked or the running one) until the
        turn ends, a request finishes, or a message arrives."""
        t0 = time.time()
        has_prefill = any(o.phase == PREFILL for o in self.alive)
        turn = min(self.quantum, max(self.credit, 0.0)) if has_prefill else self.quantum
        waits = [self.decode_wait(s, t0) if has_prefill else 0.0 for s in seqs]
        lanes = [None if s is self.cur else s.area for s in seqs]
        n0 = sum(len(s.out) for s in seqs)
        n0s = [len(s.out) for s in seqs]
        while True:
            if any(s.gm is not None for s in seqs):  # (structured output: drafted, masked by the grammars, verified)
                for z, (s, chain) in enumerate(zip(seqs, self.engine.spec_draft_lanes(lanes))):
                    if s.gm is not None:
                        write_masks(self.engine, s.gm, chain, 16 * z, self.eos)
            new = self.engine.spec_step_lanes(lanes)
            self.m["q27:spec_verify_calls_total"] += len(seqs)
            self.m["q27:batched_steps_total"] += 1
            for z, (s, toks) in enumerate(zip(seqs, new)):
                s.steps += 1
                self.count_draft(s, toks, max(1, self.engine.last_lane_block(z) or 8) - 1)
                self.emit(s, toks, self.engine.logprobs(z) if s.logprobs >= 0 else None)
            if (any(s.dead or s.phase != DECODE for s in seqs) or time.time() >= t0 + turn or self.conn.poll(0)
                    or self.restore_due() or self.returns):
                break
        dt = time.time() - t0
        self.measure(len(seqs), sum(len(s.out) for s in seqs) - n0, dt)
        for s in seqs:
            s.last_run = time.time()
            s.decode_s += dt
        self.count_decode(has_prefill, [(s, len(s.out) - n, w) for s, n, w in zip(seqs, n0s, waits)], dt)
        if has_prefill:
            self.credit -= dt

    def decode_wait(self, s, now):
        """Seconds since the stream's last turn ended, when a prefill is active (count_decode's wait); 0 before its first turn."""
        return max(0.0, now - s.last_run) if s.last_run > 0 else 0.0

    def count_decode(self, has_prefill, parts, dt):
        """Decode turn counters (q27:decode_*{during_prefill}, the per-request fields the done info and the trace carry).
        parts: (seq, tokens it emitted, its wait since its last turn when a prefill was active) for each stream in the turn;
        dt: the turn's wall seconds. Stream-seconds are streams x dt, so tokens / stream-seconds is one stream's speed."""
        k = "1" if has_prefill else "0"
        self.m[f'q27:decode_seconds_total{{during_prefill="{k}"}}'] += dt
        self.m[f'q27:decode_stream_seconds_total{{during_prefill="{k}"}}'] += dt * len(parts)
        for s, n, wait in parts:
            self.m[f'q27:decode_tokens_total{{during_prefill="{k}"}}'] += n
            s.decode_tokens += n
            if has_prefill:
                s.decode_tokens_in_prefill += n
                s.decode_s_in_prefill += dt
                s.decode_wait_in_prefill_s += wait
                self.m["q27:decode_wait_during_prefill_seconds_total"] += wait

    def decode_counters(self):
        """The cumulative decode counters the engine time block turns into rates (stats: engine_time["decode"]):
        {"<kind>_<0|1>": value} for kind tokens / seconds / stream_seconds (1 = during a prefill), and "wait_1"."""
        out = {f"{kind}_{p}": self.m[f'q27:decode_{name}_total{{during_prefill="{p}"}}']
               for kind, name in (("tokens", "tokens"), ("seconds", "seconds"), ("stream_seconds", "stream_seconds"))
               for p in ("0", "1")}
        out["wait_1"] = self.m["q27:decode_wait_during_prefill_seconds_total"]
        return out

    def count_draft(self, s, toks, drafted=7):
        """A verify step's tokens are the accepted drafts and the bonus token. The server gets the counts so far too
        (the timings of a request a stop string ends before the engine reports it)."""
        if not self.draft_block:
            return
        s.drafted += drafted
        s.draft_accepted += len(toks) - 1
        self.send("drafts", s.rid, s.drafted, s.draft_accepted)

    def emit(self, s, toks, logprobs=None):
        """Tokens of a step: stops at EOS and at max_new, and at the token a forced output follows (force); the rest goes
        to the server (with their logprobs, when the request asked for them), after forced tokens not sent yet.
        Structured output: the tokens go through the grammar; at the end of the reasoning it starts to apply, and the
        rest of that step (sampled without the masks) stays only as far as the grammar allows it."""
        out, finish, force, began, cut = [], None, None, False, False
        for t in toks:
            if s.gm is not None and not allows(s.gm, t, self.eos):
                cut = True  # (only right after the grammar began: masked steps output what it allows)
                break
            if t in self.eos and not s.ignore_eos:
                finish = "stop"
                break
            out.append(t)
            if s.gm is not None:
                s.gm.consume_token(t)
            if len(s.out) + len(out) >= s.max_new:
                finish = "length"
                break
            if s.force is not None and t == s.force[0]:
                force = s.force[1]
                break
            if s.matcher is not None and s.gm is None and t == s.grammar_after:
                s.gm, began = s.matcher, True
        if out:
            s.out += out
            self.m["q27:generation_tokens_total"] += len(out)
        if out or s.unsent:
            self.send_toks(s, out, logprobs)
        if finish:
            self.finish(s, finish)
        elif force is not None:
            self.force_output(s, force)
        elif cut:
            # The engine holds tokens past the grammar's: s runs its prompt + output again from the prefix cache.
            self.m["q27:grammar_restarts_total"] += 1
            self.restart(s)
            s.est_cached = len(s.prompt) - 1
        elif began and self.spec:
            self.engine.spec_set_masked(None if s is self.cur else s.area)

    def send_toks(self, s, out, logprobs=None):
        """Sends output tokens, after the forced ones not sent yet (their logprob: 0, no top entries)."""
        forced, s.unsent = s.unsent, []
        if s.logprobs < 0:
            self.send("tok", s.rid, forced + out)
        else:
            self.send("tok", s.rid, forced + out, [(0.0, [])] * len(forced) + list((logprobs or [])[:len(out)]))

    def force_output(self, s, ids):
        """The output continues with ids (the forced start of a tool call after the reasoning, tool_choice): s's state
        becomes a prefix cache checkpoint and s runs its prompt + output + ids from the deepest one (its own if the
        tokens committed past the reasoning's end are ids', else the start of the generation prompt: the reasoning
        is computed again)."""
        s.force = None
        ids = list(ids[:s.max_new - len(s.out)])
        s.out += ids
        s.unsent += ids
        self.m["q27:forced_outputs_total"] += 1
        if len(s.out) >= s.max_new:
            self.send_toks(s, [])
            self.finish(s, "length")
            return
        self.restart(s)
        s.est_cached = len(s.eng_ids) - len(ids)  # (prompt + output up to the reasoning's end: its own checkpoint)

    def suspend(self, v):
        """Preemption (KV pool full): v's state becomes a prefix cache checkpoint and its pages go back; it
        waits at the head of the queue (the admission lets it in again) as a prompt of its prompt + output."""
        saved = len(v.eng_ids) if v.phase == DECODE else v.fed
        log(f"{v.rid}: preempted at {saved} tokens (KV pool full)")
        self.send("event", v.rid, "preempt", f"preempted at {saved} tokens (KV pool full)")
        self.restart(v)
        v.est_cached = min(saved, len(v.eng_ids) - 1)  # (the checkpoint it resumes from)
        v.preempted += 1
        self.m["q27:preemptions_total"] += 1
        self.alive.remove(v)
        self.waiting.appendleft(v)
        v.held = False

    def restart(self, v):
        """v's state becomes a prefix cache checkpoint and leaves the engine; v runs again as a prompt of its prompt +
        output (prefix_begin restores the deepest checkpoint of that)."""
        if v is self.cur:
            self.engine.checkpoint()
            self.engine.reset()
            self.cur = None
        elif v.area is not None:
            self.engine.seq_suspend(v.area)
            v.area = None
        v.eng_ids = v.prompt + v.out  # (ids_bytes follows the new length)
        v.started, v.fed, v.phase = False, 0, PREFILL
        # (its own checkpoint is in the pool now; a deeper spilled one would be new: ask again, and let prefix_begin load)
        v.restore_checked = v.no_sync = False
        self.detach_restore(v)
        v.restore_id, v.restore_pos = None, 0  # (a preempted request has begun: released then)

    def finish(self, s, reason, save=True, notify=True):
        self.touch()
        if s.dead:
            return
        s.dead = True
        self.detach_restore(s)
        self.release_restored(s)  # (it never began: the checkpoint restored for it is not held for nothing)
        self.drop_decoding(s)
        if s in self.alive:
            self.alive.remove(s)
        self.by_id.pop(s.rid, None)
        # The end of the generation: the next turn resumes here when it re-renders this output as is (a parked
        # request, e.g. one of a batched step, is saved from its parking area).
        # A client that disconnects (cancelled) after the prompt has run still leaves a state the next turn continues from
        # (agents often drop a stream and re-send the conversation); one cancelled during the prefill, or an error, saves
        # nothing (the engine state may be partial or unusable).
        end = save and (reason in ("stop", "length") or (reason == "cancelled" and s.started and s.phase == DECODE))
        if s.area is not None:
            (self.engine.seq_suspend if end else self.engine.seq_drop)(s.area)
            s.area = None
        elif s is self.cur and end:
            self.engine.checkpoint()
        if end and s.out:  # (the end of the generation is saved: it belongs to this agent too)
            self.note_checkpoints(s, s.prompt + s.out, [len(s.prompt) + len(s.out)])
        if s.started or s.out:
            self.history.append(array.array("i", s.prompt + s.out).tobytes())
            if self.history_agents is not None:
                self.history_agents.append(s.agent)
        now = time.time()
        info = {"prompt_tokens": len(s.prompt), "completion_tokens": len(s.out), "cached_tokens": s.cached or 0,
                "ttft": (s.first_token - s.arrival) if s.first_token else None, "total": now - s.arrival,
                "preempted": s.preempted, "reusable_tokens": s.reusable, "computed_tokens": s.computed,
                "queued": (s.begun - s.arrival) if s.begun else None, "prefill_s": s.prefill_s,
                "decode_s": s.decode_s, "steps": s.steps, "drafted": s.drafted, "draft_accepted": s.draft_accepted,
                "decode_tokens": s.decode_tokens, "decode_tokens_in_prefill": s.decode_tokens_in_prefill,
                "decode_s_in_prefill": s.decode_s_in_prefill, "decode_wait_in_prefill_s": s.decode_wait_in_prefill_s,
                "diverged_at": s.diverged_at, "agent": s.agent, "agent_id": s.agent_id, "client": s.client}
        self.client_count(s, "finish", reason=reason, out=len(s.out))
        if self.trace is not None:
            self.trace.done(s, reason)
        self.m[f'q27:requests_finished_total{{reason="{reason}"}}'] += 1
        if notify:
            self.send("done", s.rid, reason, dict(info, metrics=self.metrics()))
        if s.first_token and len(s.out) > 1:
            rate = (len(s.out) - 1) / max(now - s.first_token, 1e-6)
            log(f"{s.rid}: {reason}, {len(s.out)} tokens, ttft {info['ttft']:.2f} s, {rate:.1f} tok/s"
                + (f", preempted {s.preempted}x" if s.preempted else ""))

    def engine_time(self):
        """clock.snapshot() with the decode counters (engine_time["decode"]: the status page's per-stream speeds)."""
        et = self.clock.snapshot()
        if et is not None:
            et["decode"] = self.decode_counters()
        return et

    def metrics(self):
        self.last_metrics = time.time()
        st = self.engine.cache_stats()
        out = dict(self.m)
        for k in DECODE_PREFILL_SERIES:  # (shown from the start, at 0)
            out.setdefault(k, 0)
        out.update({"q27:num_requests_running": len(self.alive), "q27:num_requests_waiting": len(self.waiting),
                    "q27:target_seqs": self.max_seqs, "q27:engine_seqs": self.engine_seqs, "q27:decode_share": self.share,
                    'q27:admission_blocked{reason="kv"}': int(self.blocked == "kv"),
                    'q27:admission_blocked{reason="speed"}': int(self.blocked == "speed"),
                    "q27:kv_free_pages": st["free_pages"], "q27:kv_checkpoint_only_pages": st["checkpoint_only_pages"],
                    "q27:prefix_cache_checkpoints": st["checkpoints"], "q27:prefix_cache_evictions_total": st["evicted"]})
        used, raw = self.prefill_speed()  # (gauges: the speed the restore decisions use; raw 0 = not measured yet: the server's
        out["q27:prefill_tps_used"] = used  # merge keeps the last value of a key a worker stops sending, so it is always sent)
        out["q27:prefill_tps_raw"] = raw or 0.0
        out.update(self.client_metrics())
        et = self.clock.snapshot()
        if et:  # (cumulative engine seconds per kind; the server keeps them like any counter)
            out.update({f'q27:engine_seconds_total{{kind="{k}"}}': v for k, v in et["seconds"].items()})
        if self.tiers is not None:
            sp, ts = self.engine.spill_stats(), self.tiers.status()
            out.update({"q27:tier_ram_bytes": sp["ram_bytes"], "q27:tier_in_ram": sp["in_ram"],
                        "q27:tier_on_disk": sp["on_disk"], "q27:tier_spilled": sp["spilled"],
                        "q27:tier_restored": sp["restored"], "q27:tier_written": sp["written"],
                        "q27:tier_dropped": sp["dropped"], "q27:tier_subsumed": sp["subsumed"],
                        "q27:tier_failed": sp["failed"], "q27:tier_restoring": sp.get("restoring", 0),
                        "q27:tier_restored_async": sp.get("restored_async", 0),
                        "q27:tier_restore_failed": sp.get("restore_failed", 0), "q27:tier_ssd_bytes": ts["ssd_bytes"],
                        "q27:tier_ssd_budget_bytes": ts["ssd_budget_bytes"],
                        "q27:tier_expired": ts.get("expired", 0), "q27:tier_not_written": ts.get("not_written", 0)})
            out.update(cache_policy.metrics(sp, ts))  # (CACHE_POLICY and, under smart, its counters per tier)
            for key in ("logical_bytes", "physical_bytes", "chunks", "chunk_hits", "chunk_misses", "dedup_saved_bytes"):
                if key in sp:  # (RAM dedup: an older engine does not report them)
                    out[f"q27:tier_ram_{key}"] = sp[key]
            for key in ("ssd_gate_rejected", "ssd_gate_rejected_short", "ssd_gate_rejected_watermark", "ssd_gate_checked",
                        "restore_refused_busy", "restore_refused_room", "restore_dropped_missing"):
                if key in sp:  # (the SSD gate / restore refusals: an older engine does not report them)
                    out[f"q27:tier_{key}"] = sp[key]
            if "ssd_read_ns" in sp:  # (the engine's pure transfer counters: SSD reads and host -> device copies; bytes and seconds)
                out.update({"q27:ssd_read_bytes_total": sp["ssd_read_bytes"], "q27:ssd_read_seconds_total": sp["ssd_read_ns"] / 1e9,
                            "q27:h2d_bytes_total": sp["h2d_bytes"], "q27:h2d_seconds_total": sp["h2d_ns"] / 1e9})
            for key in ("ssd_logical_bytes", "ssd_physical_bytes"):
                if ts.get(key) is not None:  # (SSD dedup: an older engine keeps flat files and has no such figures)
                    out[f"q27:tier_{key}"] = ts[key]
        return out


    def stats(self):
        """Snapshot for the stats UI: each request (where its context stands), the KV pool, device memory."""
        from stats import agents_block, clients_block, media_of, slot_rows, tiers_block  # (the frontend dir is on sys.path)
        self.last_stats = now = time.time()
        if not hasattr(self, "slot_lanes"):  # (a Scheduler built without __init__, as the tests do)
            self.slot_lanes = {}
        st = self.engine.cache_stats()
        seqs, lanes = [], []
        for s in self.alive + list(self.waiting):
            if s.dead:
                continue
            state = ("restoring" if s.restoring is not None else "waiting") if s not in self.alive else (
                "running" if s is self.cur else "parked" if s.area is not None else "admitted")
            seqs.append({"rid": s.rid, "state": state, "phase": s.phase, "prompt": len(s.prompt),
                         "cached": s.cached if s.cached is not None else s.est_cached,
                         "fed": min(s.fed, len(s.prompt)) if s.started else 0, "out": len(s.out),
                         "max_new": s.max_new, "computed": s.computed, "reusable": s.reusable,
                         "age": now - s.arrival, "queued": (s.begun or now) - s.arrival,
                         "ttft": (s.first_token - s.arrival) if s.first_token else None,
                         "decode_wall": (now - s.first_token) if s.first_token else 0.0,
                         "prefill_s": s.prefill_s, "decode_s": s.decode_s, "steps": s.steps,
                         "preempted": s.preempted, "held": s.held and s in self.waiting,
                         "wait": getattr(s, "held_reason", None) if s.held and s in self.waiting else None,
                         "images": sum(gh * gw for _, gh, gw in s.images[0]) if s.images else 0,
                         "media": media_of(s.images),
                         "marks": s.marks, "agent": s.agent, "agent_id": s.agent_id, "client": s.client,
                         # working now (stats UI 推論中): the resident sequence, any DECODE one (batched / quantum turns can be
                         # longer than a window), or a PREFILL one that ran a chunk within ACTIVE_WINDOW_S (held ones are not)
                         "active": s in self.alive and (s is self.cur or s.phase == DECODE
                                                        or now - s.last_run <= ACTIVE_WINDOW_S)})
            if s.restoring is not None:
                rec = s.restoring
                seqs[-1]["restore"] = {"tokens": rec["pos"], "bytes": rec["bytes"], "on_disk": rec["on_disk"],
                                       "elapsed": now - rec["t0"]}
            if state not in ("waiting", "restoring"):
                lanes.append((state, s.area, seqs[-1]))
        return {"t": now, "seqs": seqs, "cache": st, "device": self.engine.device_memory(),
                "running": len(self.alive), "waiting": len(self.waiting), "blocked": self.blocked,
                "restoring": sum(1 for q in seqs if q["state"] == "restoring"),
                "target_seqs": self.max_seqs, "busy_s": self.m["q27:engine_busy_seconds_total"],
                "generated": self.m["q27:generation_tokens_total"], "prefilled": self.m["q27:prefill_tokens_total"],
                "slots": slot_rows(lanes, self.engine_seqs, target=self.max_seqs, last_lanes=self.slot_lanes),
                "tiers": self.tiers_with_decisions(tiers_block(self.engine, getattr(self, "tiers", None))),
                "restore_decisions": self.restore_decisions(),
                "agents": agents_block(seqs, self.__dict__.get("agent_totals", {}),
                                       getattr(getattr(self, "tiers", None), "agent_rows", None)),
                "clients": clients_block(seqs, self.__dict__.get("client_totals", {}), now),
                "engine_time": self.engine_time(),
                "hits": {"requests": self.m["q27:requests_total"], "prompt_tokens": self.m["q27:prompt_tokens_total"],
                         "cached_tokens": self.m["q27:cached_tokens_total"],
                         "turn2_requests": self.m["q27:turn2_requests_total"],
                         "turn2_reusable_tokens": self.m["q27:turn2_reusable_tokens_total"],
                         "turn2_cached_tokens": self.m["q27:turn2_cached_tokens_total"],
                         "diverged": self.m["q27:prefix_diverged_total"]}}


def allows(m, t, eos):
    """Whether llguidance matcher m takes token t next (its validate_tokens does not count an end-of-sequence id)."""
    return m.is_accepting() if t in eos else m.validate_tokens([t]) == 1


def write_mask(engine, m, row):
    """Writes engine mask row `row`: what llguidance matcher m allows next."""
    addr, size = engine.mask_row(row)
    m.unsafe_compute_mask_ptr(addr, size)


def write_masks(engine, m, chain, row0, eos):
    """Grammar masks of a speculative step's verify rows row0 .. row0 + len(chain) - 1 (chain: their tokens, Engine.spec_draft; the
    first, the last output token, has been through matcher m): row i masks by what follows chain[1..i]. Rows past a
    drafted token the grammar does not allow, or an end-of-sequence id (eos), are left open: that token is rejected,
    or ends the step. (A matcher that consumed an end-of-sequence id does not roll back to the state before it.)"""
    k = m.validate_tokens(chain[1:])
    k = next((i for i, t in enumerate(chain[1:1 + k]) if t in eos), k)
    for i in range(len(chain)):
        addr, size = engine.mask_row(row0 + i)
        if i and i <= k:
            m.consume_token(chain[i])
        if i <= k:
            m.unsafe_compute_mask_ptr(addr, size)
        else:
            ctypes.memset(addr, 0xFF, size)
    if k:
        m.rollback(k)


def lcp_bytes(a, b):
    """Common prefix of two int32 byte strings, in tokens."""
    lo, hi = 0, min(len(a), len(b)) // 4
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if a[4 * lo:4 * mid] == b[4 * lo:4 * mid] else (lo, mid - 1)
    return lo


def run(conn, cfg):
    """Process entry point (multiprocessing, spawn)."""
    sys.path.insert(0, cfg["engine_python"])
    try:
        Scheduler(conn, cfg).run()
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001 - report and exit; the server starts a new engine
        refused = "not enough VRAM" in str(e)
        if not refused:
            traceback.print_exc()
        try:
            conn.send(("refused", str(e)) if refused else ("fatal", traceback.format_exc(limit=3)))
        except OSError:
            pass
        os._exit(1)
