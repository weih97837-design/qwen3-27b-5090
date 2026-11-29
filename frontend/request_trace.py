"""Request trace recorder (docs/request-trace.md): data for a trace-driven simulator of cache eviction policies.

On by default (resolve_target): REQUEST_TRACE unset is the default folder, 0/off/false/no/none or an empty value turns it off, any
other value is a directory or a file name prefix (`--request-trace` in server.py sets it). It appends one JSON
line per event from the scheduler loop (worker.py): "hdr" at the start of each file, "req" when a request begins, "done" when it
ends, "snap" every SNAP_S while busy. It writes counts and hashes only: no prompt or output text, no token ids. A prompt is
described by chained hashes of its 256-token blocks (block_chain), so two prompts with the same prefix have the same first hashes.

Never raises into the scheduler: any error disables the recorder with one log line.
"""

import array
import hashlib
import json
import os
import pathlib
import time

BLOCK = 256            # tokens per hashed block (full blocks only)
SEED = b"q27-request-trace-v1"
SNAP_S = 10.0          # s between "snap" events while requests are in flight
FILE_MIB = 64          # a new file at this size
MAX_MIB = 512          # REQUEST_TRACE_MAX_MIB default: the oldest files go beyond this total
ANCHOR_EVERY = 128     # REQUEST_TRACE_ANCHOR_EVERY: one token in this many is an anchor (content-defined)
ANCHOR_K = 32          # REQUEST_TRACE_ANCHOR_K: tokens hashed per anchor (the anchor and the K-1 after it)
ENGINE_VERSION = "q27-phase6"  # (what GET /version reports)


def package_version():
    """The release tag of the Windows package (app\\VERSION, written by package.ps1 next to frontend/), or None in a checkout:
    the header names the build so traces of two versions can be told apart."""
    try:
        return (pathlib.Path(__file__).resolve().parent.parent / "VERSION").read_text(encoding="ascii").strip() or None
    except (OSError, ValueError):
        return None


SETTING_NAMES = ("STATE_HOST_CACHE", "CHECKPOINT_INTERVAL", "PREFILL_CHUNK", "MAX_SEQS", "KV_POOL_TOKENS", "KV_DTYPE", "MAX_TOKENS",
                 "SPEC", "WEIGHTS")


def block_chain(ids, prev=SEED, data=None):
    """Chained hashes of the full BLOCK-token blocks of ids (a sequence of ints, or int32 bytes in `data`): h_k is the first 8
    bytes (16 hex digits) of blake2b(d_{k-1} + the block's int32 ids as bytes), d_k its whole digest, d_{-1} = prev. Returns
    (list of h_k, d of the last block). A longer sequence with the same first k blocks has the same first k hashes."""
    if data is None:
        data = array.array("i", ids).tobytes()
    step = 4 * BLOCK
    out = []
    for i in range(0, len(data) - step + 1, step):
        prev = hashlib.blake2b(prev + data[i:i + step]).digest()
        out.append(prev[:8].hex())
    return out, prev


CHAIN_MIN_TOKENS = 4096        # prompts at least this long send their full chain at begin (tools/zero_hit.py THRESHOLD)
CHAIN_BLOCKS = 1024            # the chain kept per request: 1024 blocks = 262,144 tokens (tools/zero_hit.py CHAIN_BLOCKS)


def chain_bytes(data, max_blocks=CHAIN_BLOCKS):
    """The chained hashes of the first max_blocks full blocks of int32 bytes `data`, packed: 8 bytes per block (the first 8 bytes of
    each block's digest, the same values as block_chain's hex list). 8 bytes x 1024 blocks = 8 KB at most; a shorter prompt, a shorter
    blob. Equal blobs prefix-equal prompts exactly as the hex chain does."""
    step = 4 * BLOCK
    n = min(len(data) // step, max_blocks)
    out = bytearray()
    prev = SEED
    for i in range(n):
        prev = hashlib.blake2b(prev + data[i * step:(i + 1) * step]).digest()
        out += prev[:8]
    return bytes(out)


def head_hashes(data, n=16):
    """The chained hashes of the first n full blocks of int32 bytes `data` (the first n of block_chain: n = 16 is the 4096-token
    prefix the zero-hit view compares, tools/zero_hit.py). Only that much of the prompt is hashed; the list is shorter for a
    shorter prompt."""
    return block_chain(None, data=data[:n * BLOCK * 4])[0]


def anchors(data, start, every=ANCHOR_EVERY, k=ANCHOR_K):
    """Content-defined anchors of the tokens at index >= start (int32 bytes in `data`): token i is an anchor when
    ((id * 2654435761) & 0xFFFFFFFF) >> 7) % every == 0 and k tokens (i .. i+k-1) lie inside the prompt. Its hash is the first 6
    bytes (12 hex digits) of blake2b over those k int32 ids. Depends only on the ids, so the same content at another offset or
    behind another prefix gives the same hashes (position-independent measurement; no ids or text are kept)."""
    a = array.array("i")
    a.frombytes(data)
    end = len(a) - k + 1
    if end <= start or every < 1 or k < 1:
        return []
    mv = memoryview(data)
    base = max(start, 0)
    return [hashlib.blake2b(mv[4 * i:4 * (i + k)], digest_size=6).hexdigest()
            for i, t in enumerate(a[base:end], base) if (((t * 2654435761) & 0xFFFFFFFF) >> 7) % every == 0]


def reusable_from(n, prompt, history, history_agents, agent):
    """The `reusable_from` of a req event: "same" when one of the history entries that share the prompt's longest reusable prefix (n
    tokens, Scheduler.best_history) belongs to the request's agent (Request.agent: the cache's owner, the part of the agent id before
    "/"), "other" when only other agents' do, "none" when nothing is reusable (n == 0). None when it cannot be told (a history without
    agents). history: int32 bytes per entry, history_agents: the parallel deque of agents."""
    if not n:
        return "none"
    if history_agents is None or len(history_agents) != len(history):
        return None
    p = array.array("i", prompt[:n]).tobytes()
    found = False
    for h, a in zip(history, history_agents):
        if h.startswith(p):
            if a == agent:
                return "same"
            found = True
    return "other" if found else None


def hash_agent(agent):
    """A stable short hash of each "/" part of an agent id (REQUEST_TRACE_HASH_AGENTS=1)."""
    return "/".join(hashlib.blake2b(p.encode("utf-8", "replace"), digest_size=5).hexdigest() for p in str(agent).split("/"))


class Recorder:
    def __init__(self, target, header, hash_agents=False, max_mib=MAX_MIB, file_mib=FILE_MIB, log=print, snap_s=SNAP_S,
                 anchor_every=ANCHOR_EVERY, anchor_k=ANCHOR_K):
        t = str(target)
        if os.path.isdir(t) or t.endswith(("/", "\\")):
            t = os.path.join(t, "trace")
        self.prefix = t
        self.header, self.hash_agents, self.log, self.snap_s = header, hash_agents, log, snap_s
        self.max_bytes, self.file_bytes = int(max_mib * 1048576), int(file_mib * 1048576)
        self.f, self.size, self.path, self.dead = None, 0, None, False
        self.stem, self.k = None, 0
        self.last_snap = 0.0
        self.anchor_every, self.anchor_k = anchor_every, anchor_k  # (every <= 0: no anchors)
        self._open()

    # -- files
    def _files(self):
        d = os.path.dirname(self.prefix) or "."
        base = os.path.basename(self.prefix) + "-"
        try:
            names = sorted(n for n in os.listdir(d) if n.startswith(base) and n.endswith(".jsonl"))
        except OSError:
            return []
        return [os.path.join(d, n) for n in names]

    def _open(self):
        d = os.path.dirname(self.prefix) or "."
        os.makedirs(d, exist_ok=True)
        stem = f"{self.prefix}-{time.strftime('%Y%m%d-%H%M%S')}"
        k = self.k + 1 if stem == self.stem else 0
        path = stem + (f"_{k}" if k else "") + ".jsonl"
        while os.path.exists(path):  # (two files in one second: the name stays unique and sorts after)
            k += 1
            path = f"{stem}_{k}.jsonl"
        self.stem, self.k = stem, k
        if self.f is not None:
            self.f.close()
        self.f, self.path, self.size = open(path, "a", encoding="utf-8"), path, 0
        self._write({"t": "hdr", "version": 1, "block_tokens": BLOCK, "ts": time.time(),
                     "anchor_every": self.anchor_every, "anchor_k": self.anchor_k, **self.header})
        files = self._files()  # oldest first (the names sort by time)
        total = 0
        for p in files:
            try:
                total += os.path.getsize(p)
            except OSError:
                pass
        for p in files:
            if total <= self.max_bytes or p == path:
                break
            try:
                n = os.path.getsize(p)
                os.remove(p)
                total -= n
            except OSError:
                pass

    def _write(self, rec):
        line = json.dumps(rec, separators=(",", ":")) + "\n"
        self.f.write(line)
        self.f.flush()
        self.size += len(line.encode("utf-8"))

    def emit(self, rec):
        if self.dead:
            return
        try:
            if self.size >= self.file_bytes:
                self._open()
            self._write(rec)
        except Exception as e:  # noqa: BLE001 - tracing must never hurt serving
            self.disable(e)

    def disable(self, e):
        if self.dead:
            return
        self.dead = True
        try:
            self.log(f"request trace: {type(e).__name__}: {e}; recording is off until the next start")
        except Exception:  # noqa: BLE001
            pass
        try:
            if self.f is not None:
                self.f.close()
        except Exception:  # noqa: BLE001
            pass

    # -- events (the scheduler calls these; each is safe to call blindly)
    def agent_name(self, s):
        a = s.agent_id or s.agent
        return hash_agent(a) if self.hash_agents else a

    def request(self, s, restored_from=None):
        if self.dead:
            return
        try:
            from stats import media_of
            data = s.ids_bytes()
            blocks, _ = block_chain(None, data=data)  # (eng_ids: what prefix_begin keys on)
            extra = {}
            if self.anchor_every > 0:  # (the tail the prefix cache had to compute: see anchors())
                start = s.reusable or 0
                extra = {"new_tokens": max(0, len(s.prompt) - start),
                         "new_anchors": anchors(data, start, self.anchor_every, self.anchor_k)}
            self.emit({**extra, "t": "req", "ts": time.time(), "rid": s.rid, "agent": self.agent_name(s), "client": s.client,
                       "prompt_tokens": len(s.prompt), "media_tokens": (media_of(s.images) or {}).get("tokens", 0),
                       "max_tokens": s.max_new, "cached": s.cached, "reusable": s.reusable,
                       "reusable_from": getattr(s, "reusable_from", None), "diverged_at": s.diverged_at,
                       "restored_from": restored_from, "restore": getattr(s, "restore_outcome", None),
                       "restore_tier": getattr(s, "restore_tier", None), "restore_pos": getattr(s, "restore_match", None),
                       "queued_s": round(s.begun - s.arrival, 4), "blocks": blocks})
        except Exception as e:  # noqa: BLE001
            self.disable(e)

    def done(self, s, reason):
        if self.dead:
            return
        try:
            end = []
            if s.started:
                allh, _ = block_chain(s.prompt + s.out)
                end = allh[len(s.prompt) // BLOCK:]
            self.emit({"t": "done", "ts": time.time(), "rid": s.rid, "reason": reason, "output_tokens": len(s.out),
                       "ttft_s": round(s.first_token - s.arrival, 4) if s.first_token else None,
                       "prefill_s": round(s.prefill_s, 4), "computed_tokens": s.computed, "preempted": s.preempted,
                       "total_tokens": len(s.prompt) + len(s.out), "end_blocks": end,
                       # decode during a prefill (docs/request-trace.md "done"; tools/trace_summary.py 預填期間解碼速度)
                       "decode_s": round(getattr(s, "decode_s", 0.0), 4), "decode_tokens": getattr(s, "decode_tokens", 0),
                       "decode_tokens_in_prefill": getattr(s, "decode_tokens_in_prefill", 0),
                       "decode_s_in_prefill": round(getattr(s, "decode_s_in_prefill", 0.0), 4),
                       "decode_wait_in_prefill_s": round(getattr(s, "decode_wait_in_prefill_s", 0.0), 4)})
        except Exception as e:  # noqa: BLE001
            self.disable(e)

    def snap(self, sched, now):
        """A "snap" every snap_s while requests are in flight (the scheduler's report calls this; a time check when not due)."""
        if self.dead or now - self.last_snap < self.snap_s or not (sched.alive or sched.waiting):
            return
        self.last_snap = now
        try:
            st = sched.engine.cache_stats()
            rec = {"t": "snap", "ts": now, "running": len(sched.alive), "waiting": len(sched.waiting),
                   "kv_free_pages": st["free_pages"], "kv_checkpoint_only_pages": st["checkpoint_only_pages"],
                   "kv_pool_pages": st["pool_pages"], "checkpoints": st["checkpoints"],
                   "q27:prefix_cache_evictions_total": st["evicted"]}
            if sched.tiers is not None:
                sp = sched.engine.spill_stats()
                for k in ("spilled", "restored", "dropped", "written"):
                    if k in sp:
                        rec[f"q27:tier_{k}"] = sp[k]
            self.emit(rec)
        except Exception as e:  # noqa: BLE001
            self.disable(e)


TRACE_OFF = ("0", "off", "false", "no", "none")  # REQUEST_TRACE values that turn the trace off (any case); an empty value too


def default_trace_target(platform=os.name, env=os.environ):
    """The target when REQUEST_TRACE is unset: a file name prefix in a folder of the machine (created by the Recorder, lazily).
    Windows (the tray app): %LOCALAPPDATA%\\qwen3-27b-5090\\trace\\q27, beside the kvcache folder (launch.spill_dir_default).
    Elsewhere: <SPILL_DIR>/trace/q27 when SPILL_DIR is set and not empty (the compose volume), else
    $XDG_STATE_HOME/qwen3-27b-5090/trace/q27 (default ~/.local/state)."""
    if platform == "nt":
        return os.path.join(env.get("LOCALAPPDATA") or os.path.expanduser("~"), "qwen3-27b-5090", "trace", "q27")
    spill = (env.get("SPILL_DIR") or "").strip()
    if spill:
        return os.path.join(spill, "trace", "q27")
    state = (env.get("XDG_STATE_HOME") or "").strip() or os.path.join(os.path.expanduser("~"), ".local", "state")
    return os.path.join(state, "qwen3-27b-5090", "trace", "q27")


def resolve_target(env=os.environ):
    """The trace target every process uses (the engine's Recorder here, trace_http in the server, the server's export to the engine):
    None when off, else a directory or a file name prefix. REQUEST_TRACE unset: default_trace_target(). Set: its value, stripped,
    unless it is empty or an off value (TRACE_OFF, any case)."""
    value = env.get("REQUEST_TRACE")
    if value is None:
        return default_trace_target(os.name, env)
    value = value.strip()
    if not value or value.lower() in TRACE_OFF:
        return None
    return value


def from_env(env, header_settings, log=print):
    """A Recorder when the trace is on (resolve_target), else None. header_settings: extra settings for the header line."""
    target = resolve_target(env)
    if target is None:
        return None
    try:
        settings = {k: v for k, v in sorted(env.items()) if k.startswith(("SPILL_", "CACHE_")) and v is not None}
        settings.update({k: env.get(k) for k in SETTING_NAMES if env.get(k) is not None})
        settings.update(header_settings or {})
        try:
            max_mib = float(env.get("REQUEST_TRACE_MAX_MIB") or MAX_MIB)
        except ValueError:
            max_mib = MAX_MIB
        def num(name, default):
            try:
                return int(env.get(name) or default)
            except ValueError:
                return default
        every = num("REQUEST_TRACE_ANCHOR_EVERY", ANCHOR_EVERY)
        if (env.get("REQUEST_TRACE_ANCHORS") or "").strip() == "0":
            every = 0
        rec = Recorder(target, {"engine": ENGINE_VERSION, "build": package_version(), "settings": settings},
                       hash_agents=(env.get("REQUEST_TRACE_HASH_AGENTS") or "") not in ("", "0"), max_mib=max_mib, log=log,
                       anchor_every=every, anchor_k=max(1, num("REQUEST_TRACE_ANCHOR_K", ANCHOR_K)))
        log(f"request trace: recording to {rec.path} (counts and hashes only; docs/request-trace.md)")
        return rec
    except Exception as e:  # noqa: BLE001 - an unwritable path: serve without it
        log(f"request trace: cannot start ({e})")
        return None
