"""Live stats of the server for the web UI (GET /ui): GPU samples (NVML), the engine's memory pools and
snapshots (worker.py "memory" / "stats"), and a log of the requests and engine events.

The hub keeps the last STATS_HISTORY_S seconds of samples and the last LOG_SIZE log entries in memory; GET
/ui/stream sends them as server-sent events (an "init" event, then a "tick" every second and the new log entries).
NVML is read through ctypes (libnvidia-ml.so.1, mounted by the NVIDIA container runtime; nvml.dll, installed with the
driver on Windows); without it the GPU fields are null.
"""

import collections
import ctypes
import os
import pathlib
import shutil
import sys
import threading
import time

import agent
import cache_policy
import clients
import trace_http

# The live zero-hit view (tools/zero_hit.py, shared with trace_summary.py): the server's copy of tools/ (Dockerfile COPY). A package
# without tools/ runs without the view (zero_hit is None; zero_hits_json says so as 404).
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
try:
    import zero_hit
except ImportError:  # (a build without tools/zero_hit.py: the view is off, the rest runs)
    zero_hit = None
    print("zero-hit view: tools/zero_hit.py not found; the view is off", file=sys.stderr)

SAMPLE_S = float(os.environ.get("STATS_SAMPLE_S", 1.0))  # s between GPU samples (0: no sampling)
HISTORY_S = 600   # s of samples kept
LOG_SIZE = 500    # log entries kept
PREVIEW = 160     # characters of the last user message in a log entry
MiB = 1 << 20
CONTEXT_BYTES = int(1.21 * (1 << 30))  # an engine's CUDA context and runtime before its pools (RTX 5090, WSL2)
OTHER = "other programs & driver"      # the part of the device memory that is not the engine's


class Nvml:
    """The few NVML queries the UI shows (device 0)."""

    class _Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    class _Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    def __init__(self):
        self.lib = ctypes.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
        if self.lib.nvmlInit_v2() != 0:
            raise OSError("nvmlInit failed")
        self.h = ctypes.c_void_p()
        if self.lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.h)) != 0:
            raise OSError("no NVML device 0")
        name = ctypes.create_string_buffer(96)
        self.name = name.value.decode() if self.lib.nvmlDeviceGetName(self.h, name, 96) == 0 else "GPU"

    def _uint(self, fn, *args):
        v = ctypes.c_uint()
        return v.value if getattr(self.lib, fn)(self.h, *args, ctypes.byref(v)) == 0 else None

    def sample(self):
        u, m = self._Util(), self._Mem()
        util = self.lib.nvmlDeviceGetUtilizationRates(self.h, ctypes.byref(u)) == 0
        mem = self.lib.nvmlDeviceGetMemoryInfo(self.h, ctypes.byref(m)) == 0
        power, limit = self._uint("nvmlDeviceGetPowerUsage"), self._uint("nvmlDeviceGetEnforcedPowerLimit")
        return {"util": u.gpu if util else None, "mem_util": u.memory if util else None,
                "power": power / 1000 if power is not None else None, "power_limit": limit / 1000 if limit else None,
                "sm_clock": self._uint("nvmlDeviceGetClockInfo", 1), "mem_clock": self._uint("nvmlDeviceGetClockInfo", 2),
                "temp": self._uint("nvmlDeviceGetTemperature", 0),
                "used": m.used if mem else None, "total": m.total if mem else None}


def weight_group(what):
    """The part of the model a weight tensor (a reservation of the weights pool) belongs to."""
    if what.startswith("draft"):
        return "draft model"
    if "visual" in what:
        return "vision tower"
    if "lm_head" in what:
        return "lm_head"
    if "embed" in what:
        return "embedding"
    if "linear_attn" in what:
        return "GDN layers"
    if "self_attn" in what:
        return "attention layers"
    if "mlp" in what:
        return "MLP"
    return "other"


def group_items(items, key, top=6):
    """Sums of (what, bytes) by key(what), largest first; the rest beyond `top` as one "other"."""
    sums = collections.Counter()
    for what, n in items:
        sums[key(what)] += n
    out = sums.most_common()
    if len(out) > top:
        out = out[:top - 1] + [("other", sum(n for _, n in out[top - 1:]))]
    return [{"name": k, "bytes": n} for k, n in out]


def media_of(images):
    """The media of a request for the log and the request rows: {"images": n, "videos": n, "tokens": n} (tokens: the rows
    of image / video embeddings, the pairs of a video's frames included; the pairs' time stamps are text and not counted),
    or None without any. images: server.Images.prepare's (spans [(start, gh, gw)], sources, videos) as the worker has it."""
    if not images:
        return None
    spans, srcs, videos = images
    n_images = sum(1 for s in srcs if s and s[0] == "image")
    return {"images": n_images, "videos": len(videos), "tokens": sum(gh * gw for _, gh, gw in spans)}


def request_meta(path, headers, body, peer=None, names=""):
    """What the log shows of a request: endpoint, client, options and the start of the last user message."""
    msgs = body.get("messages") or body.get("input") or []
    last = ""
    if isinstance(msgs, str):
        last = msgs
    elif isinstance(msgs, list):
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role", "user") == "user":
                c = m.get("content")
                if isinstance(c, list):
                    c = " ".join(p.get("text", "") for p in c if isinstance(p, dict) and isinstance(p.get("text"), str))
                last = c if isinstance(c, str) else ""
                if last:
                    break
    elif isinstance(body.get("prompt"), str):
        last = body["prompt"]
    last = " ".join(last.split())
    return {"endpoint": path, "client": (headers.get("User-Agent") or "")[:80], "model": body.get("model"),
            "stream": bool(body.get("stream")), "messages": len(msgs) if isinstance(msgs, list) else 1,
            "tools": len(body.get("tools") or []),
            "client_name": clients.resolve(headers, peer, names),  # (the machine: X-Client-Id / CLIENT_NAMES / peer address)
            "agent_id": agent.from_request(headers, body),  # (None: the worker derives auto:<hash>)
            "max_tokens": body.get("max_completion_tokens") or body.get("max_tokens") or body.get("max_output_tokens"),
            "preview": last[:PREVIEW] + ("…" if len(last) > PREVIEW else "")}


def clients_block(seqs, totals, now=None):
    """Per-client (machine) counts for the stats JSON (worker.Scheduler.stats; docs/configuration.md "Client counting").
    seqs: the snapshot's request rows ("client", "state", "prompt"); totals: client -> counters since the worker
    started (worker.Scheduler.client_count). running: admitted requests; waiting: queued or restoring ones, and
    waiting_tokens the prompt tokens of those. last_seen: seconds since the client's last request began, ended or
    arrived. Sorted by running + waiting, then by last_seen. Counting only: nothing is limited."""
    now = time.time() if now is None else now
    out = {}
    for c, t in totals.items():
        out[c] = {"client": c, "running": 0, "waiting": 0, "waiting_tokens": 0, "requests": t["requests"],
                  "prompt_tokens": t["prompt_tokens"], "cached_tokens": t["cached_tokens"],
                  "hit": t["cached_tokens"] / t["prompt_tokens"] if t["prompt_tokens"] else None,
                  "output_tokens": t["output_tokens"], "media_tokens": t["media_tokens"],
                  "avg_wait_s": t["wait_s"] / t["wait_n"] if t["wait_n"] else None,
                  "errors": t["errors"], "cancelled": t["cancelled"],
                  "first_seen_s": max(0.0, now - t["first_seen"]), "last_seen": max(0.0, now - t["last_seen"])}
    for r in seqs:
        row = out.get(r.get("client"))
        if row is None:
            continue
        if r["state"] in ("waiting", "restoring"):
            row["waiting"] += 1
            row["waiting_tokens"] += r["prompt"]
        else:
            row["running"] += 1
    return sorted(out.values(), key=lambda r: (-(r["running"] + r["waiting"]), r["last_seen"]))


def agents_block(seqs, totals, use=None):
    """Per-agent aggregate for the UI (worker.Scheduler.stats). seqs: the snapshot's request rows (with "agent",
    "state"); totals: agent -> {"requests", "prompt_tokens", "cached_tokens", "hit_requests"} counted since the
    worker started. use: the engine's per-agent tier bytes (TierPolicy.agent_rows: [{"owner", "ram_bytes", "ssd_bytes",
    "ram_entries", "ssd_entries"}], shared chunks split between the agents that reference them); an owner is the agent's
    id (agent.owner_id) and is matched to the names this snapshot knows. ram_bytes / ssd_bytes are None without it (an older
    engine); owner 0 (no agent) is the UNKNOWN_AGENT row ("kind": "owner0"); the other owners no known agent maps to
    (beyond the AGENT_STATS table, or an agent of an earlier run: the SSD keeps them) are one OVERFLOW_AGENT row
    ("kind": "overflow", "count": how many owners), so owner 0 is not lumped with them. Sorted by running + waiting, then by requests."""
    have_use = use is not None and len(use) > 0

    def blank(a):
        return {"agent": a, "running": 0, "waiting": 0, "requests": 0, "hit_requests": 0, "prompt_tokens": 0, "cached_tokens": 0,
                "hit": None, "ram_bytes": 0 if have_use else None, "ssd_bytes": 0 if have_use else None,
                "ram_entries": 0 if have_use else None, "ssd_entries": 0 if have_use else None}
    out = {}
    for a, t in totals.items():
        row = out[a] = blank(a)
        row.update(requests=t["requests"], hit_requests=t["hit_requests"], prompt_tokens=t["prompt_tokens"],
                   cached_tokens=t["cached_tokens"],
                   hit=t["cached_tokens"] / t["prompt_tokens"] if t["prompt_tokens"] else None)
    for r in seqs:
        a = r.get("agent")
        if a is None:
            continue
        row = out.setdefault(a, blank(a))
        row["waiting" if r["state"] in ("waiting", "restoring") else "running"] += 1
    if have_use:
        names = {agent.owner_id(a): a for a in out}
        others = set()
        for u in use:
            owner = u.get("owner")
            name = names.get(owner)
            if name is None:
                if not owner:
                    name = UNKNOWN_AGENT
                else:  # an owner with tier bytes but no row in the stats table (cut off by AGENT_STATS, or an earlier run's)
                    name = OVERFLOW_AGENT
                    others.add(owner)
            row = out.setdefault(name, blank(name))
            for k in ("ram_bytes", "ssd_bytes", "ram_entries", "ssd_entries"):
                row[k] += int(u.get(k) or 0)
        if UNKNOWN_AGENT in out:
            out[UNKNOWN_AGENT]["kind"] = "owner0"
        if OVERFLOW_AGENT in out:
            out[OVERFLOW_AGENT]["kind"] = "overflow"
            out[OVERFLOW_AGENT]["count"] = len(others)
    return sorted(out.values(), key=lambda x: (-(x["running"] + x["waiting"]), -x["requests"], x["agent"]))


UNKNOWN_AGENT = "未知（owner 0）"
OVERFLOW_AGENT = "其他 agent（超出統計表）"  # the UI shows the count: 其他 N 個 agent（超出統計表）


DEPLOY_SETTINGS = ("KV_POOL_TOKENS", "MAX_SEQS", "MAX_TOKENS", "KV_DTYPE", "WEIGHTS", "SPEC", "SPILL_RAM_GIB",
                   "SPILL_DIR", "SPILL_RAM_RETENTION_S", "SPILL_SSD_GIB", "SPILL_SSD_MIN_FREE_GIB", "SPILL_SSD_MIN_TOKENS", "SPILL_TTL_DAYS",
                   "VRAM_RESERVE_GIB", "SPILL_PINNED_GIB", "SPILL_ASYNC_IO", "SPILL_ASYNC_PROMOTE", "SPILL_FAIR_AGENTS", "SPILL_UNUSED_TTL_S", "SPILL_COLD_AFTER_S", "SPILL_COLD_FIRST", "SPILL_SSD_WARM_ONLY", "SPILL_PROBATION_GIB", "VRAM_BACKUP_IDLE_S",
                   "CACHE_POLICY", "CACHE_PREFILL_T0_US", "CACHE_PREFILL_K_US", "CACHE_SUPERSEDED_FACTOR", "CACHE_JUNCTION_FACTOR",
                   "CACHE_HIT_WEIGHT", "CACHE_MIN_RESIDENT_S", "IMAGE_TOKENS", "VIDEO_MAX_TOKENS", "VIDEO_MAX_FRAMES")
DAY_S = 86400.0


def slot_rows(seqs, n, target=None, last_lanes=None):
    """The lanes 1..n of the UI (worker.Scheduler.stats). seqs: (state, area, row) in admission order for the admitted
    and running requests and the parked ones (not the waiting ones), where row holds the request's fields and area is
    its parking area (None while running or admitted). Lanes above target (default n) are not open: an idle one is
    "closed", a busy one keeps its state with open false.

    Lanes stay put between snapshots: a parked request keeps its lane, area + 1 (parking areas are 0 .. n - 2); a
    request that is not parked takes the lane it had in last_lanes (rid -> lane, 1-based) if that lane is free, and
    the rest take the free lanes in admission order. last_lanes, when given, is replaced with this snapshot's mapping,
    so the rids that finished drop out of it.

    Each row may carry "active" (worker.Scheduler.stats: the request is being worked on: resident, decoding, or prefilling
    a chunk lately); it is passed into the lane dict as "active" (False for idle / closed lanes) and does not affect placement."""
    target = n if target is None else target
    lanes = [None] * (n + 1)  # 1-based; lanes[0] unused
    rest = []
    for state, area, row in seqs:
        if state == "parked" and area is not None and 0 <= area < n - 1 and lanes[area + 1] is None:
            lanes[area + 1] = (state, row)
        else:
            rest.append((state, row))
    later = []
    for state, row in rest:
        lane = (last_lanes or {}).get(row["rid"])
        if lane is not None and 1 <= lane <= n and lanes[lane] is None:
            lanes[lane] = (state, row)
        else:
            later.append((state, row))
    free = (i for i in range(1, n + 1) if lanes[i] is None)
    for (state, row), i in zip(later, free):
        lanes[i] = (state, row)
    if last_lanes is not None:
        last_lanes.clear()
        last_lanes.update({held[1]["rid"]: i for i, held in enumerate(lanes) if i and held is not None})
    out = []
    for i in range(1, n + 1):
        is_open = i <= target
        held = lanes[i]
        if held is None:
            out.append({"lane": i, "state": "idle" if is_open else "closed", "open": is_open, "rid": None,
                        "phase": None, "prompt": 0, "cached": 0, "out": 0, "tok_s": None, "age": 0.0, "active": False})
            continue
        state, row = held
        decode_wall, out_n = row.get("decode_wall") or 0.0, row["out"]
        out.append({"lane": i, "state": state, "open": is_open, "rid": row["rid"], "phase": row["phase"],
                    "prompt": row["prompt"], "cached": row["cached"], "out": out_n,
                    "tok_s": (out_n - 1) / decode_wall if out_n > 1 and decode_wall > 0 else None,
                    "age": row["age"], "active": bool(row.get("active"))})
    return out


def _env_float(env, name):
    try:
        return float(env.get(name))
    except (TypeError, ValueError):
        return None


def _gbps(nbytes, ms):
    """GB/s (10^9 bytes) of the engine's finished background restores, or None before one finished."""
    return nbytes / (ms / 1000.0) / 1e9 if nbytes and ms and ms > 0 else None


def _speed_gbps(nbytes, ns):
    """GB/s (10^9 bytes) of a pure transfer the engine timed in nanoseconds (1 byte/ns is 1 GB/s); 0 before any was timed."""
    return nbytes / ns if nbytes and ns and ns > 0 else 0.0


TIER_SPLIT_KEYS = tuple(f"{t}_{k}_{u}" for t in ("ram", "disk") for k in ("backup", "evicted") for u in ("entries", "bytes"))
TIER_REUSE_KEYS = tuple(f"{t}_{k}_{u}" for t in ("ram", "disk") for k in ("reused", "never", "superseded") for u in ("entries", "bytes"))


def _rate(n, d):
    """n / d, None when n is unknown (an older engine) or d is 0 (0.0 restored of some is a real rate)."""
    return n / d if n is not None and d else None


def prefix_block(snap, memory):
    """The prefix cache for the UI: state checkpoint slots, evictions, and the hit rates: overall (cached / prompt tokens
    of all requests) and turn 2+ (requests with something reusable: cached / reusable), with the number of requests that
    left their best earlier sequence before its end (worker.Scheduler.divergence). None before the first snapshot."""
    if not snap:
        return None
    c, h = snap.get("cache") or {}, snap.get("hits") or {}

    def rate(a, b):
        return a / b if b else None

    return {"checkpoints": c.get("checkpoints"), "slots": memory["slots"] if memory else None,
            "slots_allocated": c.get("slots_allocated"), "evicted": c.get("evicted"),
            "requests": h.get("requests", 0), "hit": rate(h.get("cached_tokens", 0), h.get("prompt_tokens", 0)),
            "turn2_requests": h.get("turn2_requests", 0),
            "turn2_hit": rate(h.get("turn2_cached_tokens", 0), h.get("turn2_reusable_tokens", 0)),
            "diverged": h.get("diverged", 0)}


def _ratio(logical, physical):
    """logical / physical (> 1: sharing saves RAM), None when either is unknown or there is nothing in RAM."""
    return logical / physical if logical and physical else None


def tiers_block(engine, tiers, environ=None):
    """The tiered cache for the UI (None without a tier policy): the engine's spill counters, the policy's SSD use and
    the disk. Never raises: a failure is {"error": text}."""
    if tiers is None:
        return None
    try:
        env = os.environ if environ is None else environ
        sp, ts = engine.spill_stats(), tiers.status()
        directory = getattr(tiers, "directory", None)
        disk_free = None
        if directory:
            try:
                disk_free = shutil.disk_usage(str(directory)).free
            except (OSError, TypeError, ValueError):
                disk_free = None
        ram_gib = _env_float(env, "SPILL_RAM_GIB")
        ttl_s = getattr(tiers, "ttl_s", None)
        # RAM dedup (engine built with it; an older engine has no such keys: None). ram_bytes is the PHYSICAL use (what the
        # cap is about); logical is what the entries would take without sharing.
        logical, physical = sp.get("logical_bytes"), sp.get("physical_bytes")
        return {"ram_bytes": sp["ram_bytes"], "ram_logical_bytes": logical,
                "ram_physical_bytes": physical,
                "ram_dedup_ratio": _ratio(logical, physical), "ram_dedup_saved_bytes": sp.get("dedup_saved_bytes"),
                "ram_chunks": sp.get("chunks"), "chunk_hits": sp.get("chunk_hits"), "chunk_misses": sp.get("chunk_misses"),
                "ram_cap_bytes": int(ram_gib * (1 << 30)) if ram_gib is not None else None,
                "in_ram": sp["in_ram"], "on_disk": sp["on_disk"], "ssd_bytes": ts.get("ssd_bytes"),
                # SSD dedup (an older engine / policy: None): ssd_bytes is the PHYSICAL use (each shared chunk file once, what the
                # cap is about); logical is what the entries would take as separate files
                "ssd_logical_bytes": ts.get("ssd_logical_bytes"), "ssd_physical_bytes": ts.get("ssd_physical_bytes"),
                "ssd_dedup_ratio": ts.get("ssd_dedup_ratio"),
                "ssd_cap_bytes": ts.get("ssd_budget_bytes"), "disk_free_bytes": disk_free,
                # the SSD tier is off (SPILL_SSD_GIB=0 set explicitly, or no SPILL_DIR): no bar, no SSD counters in the UI
                "ssd_enabled": ts.get("ssd_enabled"), "ssd_off_reason": ts.get("ssd_off_reason"),
                "spilled": sp["spilled"], "restored": sp["restored"], "written": sp["written"],
                "dropped": sp["dropped"], "subsumed": sp["subsumed"], "failed": sp["failed"],
                "backed_up": sp.get("backed_up", 0), "restoring": sp.get("restoring", 0),
                "restored_async": sp.get("restored_async", 0), "restore_failed": sp.get("restore_failed", 0),
                "restore_gbps": _gbps(sp.get("restore_bytes_total", 0), sp.get("restore_ms_total", 0)),
                # the pure speeds the engine times (no scheduler lag): the SSD reads (file bytes / read time) and the host -> device copies
                "ssd_read_gbps": _speed_gbps(sp.get("ssd_read_bytes", 0), sp.get("ssd_read_ns", 0)),
                "h2d_gbps": _speed_gbps(sp.get("h2d_bytes", 0), sp.get("h2d_ns", 0)),
                "pinned_bytes": sp.get("pinned_bytes", 0),
                "pinned_used": sp.get("pinned_used", 0), "backup_entries": ts.get("backup_entries", 0),
                # per tier: entries and bytes, split into live backups (copies of checkpoints still in VRAM) and evicted ones
                **{k: ts.get(k, 0) for k in TIER_SPLIT_KEYS},
                # retention: entries / bytes per tier that were restored at least once vs never (and the superseded ones); the
                # reuse rate is restored / entries received (RAM: restored from RAM / spilled; SSD: restored from the SSD / written)
                **{k: ts.get(k, 0) for k in TIER_REUSE_KEYS},
                "ram_restored": sp.get("restored_ram"), "ssd_restored": sp.get("restored_disk"),
                "ram_reuse_rate": _rate(sp.get("restored_ram"), sp["spilled"]),
                "ssd_reuse_rate": _rate(sp.get("restored_disk"), sp["written"]),
                "fair_agents": ts.get("fair_agents"), "ssd_skipped_superseded": ts.get("ssd_skipped_superseded", 0),
                "expired": ts.get("expired", 0), "not_written": ts.get("not_written", 0),
                # the SSD gate (engine/src/ssd_gate.h): RAM-cap victims the engine rejected BEFORE writing them (None: an engine without it)
                "ssd_gate_on": sp.get("ssd_gate_on"), "ssd_gate_rejected": sp.get("ssd_gate_rejected"),
                "ssd_gate_rejected_short": sp.get("ssd_gate_rejected_short"),
                "ssd_gate_rejected_watermark": sp.get("ssd_gate_rejected_watermark"), "ssd_gate_checked": sp.get("ssd_gate_checked"),
                "ssd_gate": ts.get("ssd_gate"),
                # CACHE_POLICY (legacy / smart) and, under smart, its counters per tier (ram / vram: the engine's; ssd: the policy's)
                **cache_policy.status_block(sp, ts),
                "last_error": ts.get("last_error"), "retention_s": getattr(tiers, "ram_retention_s", None),
                "ttl_days": ttl_s / DAY_S if ttl_s is not None else None,
                "dir": str(directory) if directory else None}
    except Exception as e:  # noqa: BLE001 - the stats must not stop the engine
        return {"error": f"{type(e).__name__}: {e}"}


def host_info(started, now=None, meminfo="/proc/meminfo"):
    """The machine: CPUs, load (None without os.getloadavg, i.e. on Windows), RAM from /proc/meminfo (None if
    unavailable), and the uptime of the server process."""
    now = time.time() if now is None else now
    try:
        load1, load5, _ = os.getloadavg()
    except (AttributeError, OSError):
        load1 = load5 = None
    total = avail = None
    try:
        with open(meminfo, encoding="utf-8") as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    kib = int(rest.split()[0]) * 1024
                    if key == "MemTotal":
                        total = kib
                    else:
                        avail = kib
    except (OSError, ValueError, IndexError):
        total = avail = None
    return {"cpu_count": os.cpu_count(), "load1": load1, "load5": load5, "ram_total_bytes": total,
            "ram_avail_bytes": avail, "uptime_s": now - started}


# What an unset (or empty) variable means for the settings whose default is not "unset" (compose.yaml, launch.TIER_SETTINGS): the SSD tier is
# on with 300 GiB, the per-agent step, warm-only and the never-hit TTL are off, the retention policy is smart.
DEPLOY_DEFAULTS = {"SPILL_SSD_GIB": "300", "SPILL_FAIR_AGENTS": "0", "SPILL_SSD_WARM_ONLY": "0", "SPILL_UNUSED_TTL_S": "0", "CACHE_POLICY": "smart"}


def deploy_info(started, engine_state, environ=None):
    """How the server was started: the engine's state and the settings from the environment (None if unset)."""
    env = os.environ if environ is None else environ
    return {"started_at": started, "engine_state": engine_state,
            "settings": {k: env.get(k) if env.get(k) not in (None, "") or k not in DEPLOY_DEFAULTS else DEPLOY_DEFAULTS[k]
                         for k in DEPLOY_SETTINGS}}


ENGINE_TIME_WINDOW_S = 60.0   # the recent window of the engine time split (引擎時間分配)


def engine_time_block(hist, window=ENGINE_TIME_WINDOW_S):
    """The engine time split from the worker's cumulative seconds per kind (snapshot["engine_time"]: wall + seconds).
    hist: (wall, seconds, prefilled, generated, decode) per snapshot, oldest first (decode: worker decode_counters, or {}). Shares are of the engine's own wall time, so
    they sum to 1: "recent" over the last window seconds (at least the last two snapshots), "total" since the engine
    started. None before a snapshot carries it (an older engine: the UI hides the card)."""
    if not hist:
        return None
    last = hist[-1]
    first = hist[0]
    for h in hist:
        if last[0] - h[0] <= window:
            first = h
            break
    if first is last and len(hist) > 1:
        first = hist[-2]

    def part(a, b):
        wall = b[0] - a[0]
        sec = {k: max(0.0, b[1][k] - a[1].get(k, 0.0)) for k in b[1]}
        total = sum(sec.values()) or 1.0
        return {"wall": wall, "seconds": sec, "share": {k: v / total for k, v in sec.items()},
                "prefill_tokens": max(0, b[2] - a[2]), "decode_tokens": max(0, b[3] - a[3]),
                "decode": decode_speeds({k: max(0.0, b[4].get(k, 0.0) - a[4].get(k, 0.0)) for k in DECODE_KEYS})}
    zero = (0.0, {}, 0, 0, {})
    return {"window_s": window, "recent": part(first, last) if first is not last else None, "total": part(zero, last)}


DECODE_KEYS = tuple(f"{k}_{p}" for k in ("tokens", "seconds", "stream_seconds") for p in ("0", "1")) + ("wait_1",)


def decode_speeds(d):
    """Per-stream decode speeds from the window's decode counters (worker Scheduler.count_decode). "during" = turns while a
    prefill was active, "solo" = the others. per_stream_tps = tokens / stream-seconds (one stream's speed in its decode turns);
    wait_tps counts the wait of the streams for their next turn too (tokens / (stream-seconds + wait)); streams = the average
    number of streams decoding together during the prefill; None where there is no data. ratio = during / solo (percent)."""
    def one(p):
        tok, st = d[f"tokens_{p}"], d[f"stream_seconds_{p}"]
        wait = d["wait_1"] if p == "1" else 0.0
        return {"tokens": tok, "seconds": d[f"seconds_{p}"], "stream_seconds": st, "wait_s": wait,
                "per_stream_tps": tok / st if st > 0 else None,
                "wait_tps": tok / (st + wait) if st + wait > 0 else None,
                "streams": st / d[f"seconds_{p}"] if d[f"seconds_{p}"] > 0 else None}
    during, solo = one("1"), one("0")
    ratio = (during["per_stream_tps"] / solo["per_stream_tps"] * 100
             if during["per_stream_tps"] is not None and solo["per_stream_tps"] else None)
    return {"during": during, "solo": solo, "ratio_pct": ratio}


class Hub:
    def __init__(self):
        self.lock = threading.Condition()
        self.local = threading.local()      # the HTTP thread's request (request_meta), read by EngineClient.submit
        self.started = time.time()
        self.info = {}                      # the engine's "ready" info and the server configuration
        self.memory = None                  # the engine's pools (Engine.memory_report), grouped for the UI
        self.baseline_used = None           # NVML used bytes before the engine process started
        self.snap = None                    # the last engine snapshot (worker.Scheduler.stats)
        self.snap_prev = None
        self.engine_hist = collections.deque()  # (wall, seconds, prefilled, generated) of the snapshots in the window
        self.rates = {}                     # rid -> recent decode / prefill tok/s (from successive snapshots)
        self.meta = {}                      # rid -> request_meta
        self.samples = collections.deque(maxlen=int(HISTORY_S / max(SAMPLE_S, 0.1)))
        self.log = collections.deque(maxlen=LOG_SIZE)
        self.log_n = 0
        self.engine_state = "loading"
        self.device = None                  # (free at the start, total) of the last engine (cudaMemGetInfo)
        self.deploy_env = None              # the variables the engine was started with (server.py: Launch.config's env)
        self.engine_idle = None             # the unload when idle: EngineClient.idle_state
        self.ready_t = None                 # when the engine became ready
        self.engine_overhead = None         # NVML used beyond the engine's allocations, soon after it became ready
        self.context_bytes = CONTEXT_BYTES  # what an engine's CUDA context takes (NVML free before it - free at start)
        self._counters = None               # (t, generated, prefilled) at the last sample
        self.nvml = None
        self.nvml_total = None

    def start(self):
        """Starts the GPU sampler (server.main; not at import: the engine process imports server.py again)."""
        try:
            self.nvml = Nvml()
        except OSError:
            return
        if SAMPLE_S > 0:
            threading.Thread(target=self._sampler, daemon=True, name="stats-sampler").start()

    # ------------------------------------------------------------ inputs

    def engine_starting(self):
        with self.lock:
            self.engine_state = "loading"
            self.snap = self.snap_prev = None
            self.engine_hist.clear()
            self.device = None
            self.ready_t = self.engine_overhead = None
            if self.nvml:
                g = self.nvml.sample()
                self.baseline_used, self.nvml_total = g["used"], g["total"]
        self.add_log("engine", None, "engine process starting")

    def engine_ready(self, info, cfg):
        with self.lock:
            self.engine_state = "ready"
            self.ready_t = time.time()
            self.info = dict(info, kv_dtype=cfg.get("kv_dtype"), model=cfg.get("weights") or os.path.basename(str(cfg.get("model"))),
                             draft=bool(cfg.get("draft")), prefill_chunk=cfg.get("prefill_chunk"),
                             gpu=self.nvml.name if self.nvml else None)
        self.add_log("engine", None, f"engine ready: {info}")

    def engine_stopped(self, text):
        with self.lock:
            self.engine_state = "restarting"
        self.add_log("engine", None, text, level="error")

    def engine_state_set(self, state, text):
        """stopping / stopped from the admin API (the engine's snapshot goes: its VRAM is free)."""
        with self.lock:
            self.engine_state = state
            if state == "stopped":
                self.snap = self.snap_prev = None
                self.engine_hist.clear()
                self.rates.clear()
            self.lock.notify_all()
        self.add_log("engine", None, text)

    def set_memory(self, report):
        pools = []
        for p in report["pools"]:
            key = weight_group if p["name"] == "weights" else (lambda w: w)
            pools.append({"name": p["name"], "host": p["host"], "bytes": p["bytes"],
                          "parts": group_items(p["items"], key, top=8 if p["name"] == "weights" else 6)})
        with self.lock:
            self.memory = {"pools": pools, "slots": report["slots"], "checkpoint_bytes": report["checkpoint_bytes"]}

    def set_snapshot(self, snap):
        with self.lock:
            d = snap["device"]
            if self.device is None or self.device[0] != d["free_at_start"]:
                self.device = (d["free_at_start"], d["total"])
                if self.baseline_used is not None and self.nvml_total:
                    self.context_bytes = max(0, self.nvml_total - self.baseline_used - d["free_at_start"])
            et = snap.get("engine_time")
            if et:
                if self.engine_hist and et["wall"] < self.engine_hist[-1][0]:  # (a new engine: its counters start again)
                    self.engine_hist.clear()
                self.engine_hist.append((et["wall"], et["seconds"], snap.get("prefilled", 0), snap.get("generated", 0),
                                         et.get("decode") or {}))
                while len(self.engine_hist) > 2 and et["wall"] - self.engine_hist[1][0] > 2 * ENGINE_TIME_WINDOW_S:
                    self.engine_hist.popleft()
            prev = self.snap
            if prev is not None:
                dt = snap["t"] - prev["t"]
                old = {s["rid"]: s for s in prev["seqs"]}
                for s in snap["seqs"]:
                    o = old.get(s["rid"])
                    r = self.rates.setdefault(s["rid"], {"decode": 0.0, "prefill": 0.0})
                    if o is not None and dt > 0:
                        for k, field in (("decode", "out"), ("prefill", "computed")):
                            v = (s[field] - o[field]) / dt
                            r[k] = v if r[k] == 0 else 0.5 * r[k] + 0.5 * v
            live = {s["rid"] for s in snap["seqs"]}
            for rid in list(self.rates):
                if rid not in live:
                    del self.rates[rid]
            self.snap_prev, self.snap = prev, snap
            self.lock.notify_all()

    def submitted(self, rid):
        meta = getattr(self.local, "meta", None)
        if meta is not None:
            with self.lock:
                self.meta[rid] = meta
            self.add_log("submit", rid, meta.get("preview") or "", meta=meta)

    def finished(self, rid, reason, info):
        with self.lock:
            meta = self.meta.pop(rid, {})
        prompt, cached = info.get("prompt_tokens", 0), info.get("cached_tokens", 0)
        out, steps = info.get("completion_tokens", 0), info.get("steps", 0)
        ttft = info.get("ttft")
        decode_wall = info["total"] - ttft if ttft is not None else 0
        rec = dict(info, reason=reason, meta=meta,
                   hit=cached / prompt if prompt else None,
                   hit_of_reusable=cached / info["reusable_tokens"] if info.get("reusable_tokens") else None,
                   prefill_tps=info["computed_tokens"] / info["prefill_s"] if info.get("prefill_s") else None,
                   decode_tps=(out - 1) / decode_wall if out > 1 and decode_wall > 0 else None,
                   accept=out / steps if steps else None)
        level = "error" if reason == "error" else "warn" if reason == "cancelled" else "info"
        self.add_log("done", rid, reason, level=level, rec=rec)

    def failed(self, rid, msg):
        with self.lock:
            meta = self.meta.pop(rid, {})
        self.add_log("error", rid, msg, level="error", meta=meta)

    def event(self, rid, kind, text):
        self.add_log(kind, rid, text, level="error" if kind == "error" else "warn")

    def http_error(self, path, code, msg):
        self.add_log("http", None, f"{path}: {code} {msg}", level="warn" if code < 500 else "error")

    def add_log(self, kind, rid, text, level="info", **extra):
        with self.lock:
            self.log_n += 1
            self.log.append(dict(extra, n=self.log_n, t=time.time(), kind=kind, rid=rid, text=text, level=level))
            self.lock.notify_all()

    # ------------------------------------------------------------ GPU samples

    def _sampler(self):
        while True:
            t0 = time.time()
            try:
                g = self.nvml.sample()
            except OSError:
                g = {}
            with self.lock:
                snap = self.snap
                gen, pre = (snap["generated"], snap["prefilled"]) if snap else (0, 0)
                decode = prefill = 0.0
                if self._counters is not None and snap is not None:
                    t1, g1, p1 = self._counters
                    if t0 > t1 and gen >= g1 and pre >= p1:
                        decode, prefill = (gen - g1) / (t0 - t1), (pre - p1) / (t0 - t1)
                self._counters = (t0, gen, pre)
                self.samples.append(dict(g, t=t0, decode_tps=decode, prefill_tps=prefill,
                                         running=snap["running"] if snap else 0,
                                         waiting=snap["waiting"] if snap else 0))
                self.lock.notify_all()
            time.sleep(max(0.05, SAMPLE_S - (time.time() - t0)))

    # ------------------------------------------------------------ outputs

    def plan_device(self):
        """(free after the CUDA context, total) bytes an engine started now would see, and how it is known: "engine"
        (the running or last engine's cudaMemGetInfo, the same after a restart), "nvml" (free memory now minus an
        engine's CUDA context), or None without NVML."""
        with self.lock:
            if self.device is not None and self.engine_state != "stopped":
                return self.device, "engine"
            g = self.samples[-1] if self.samples else (self.nvml.sample() if self.nvml else None)
        if not g or g.get("used") is None:
            return (self.device, "engine") if self.device else (None, None)
        total = self.device[1] if self.device else g["total"]
        return (max(0, g["total"] - g["used"] - self.context_bytes), total), "nvml"

    def device_free_now(self):
        """Bytes an engine started now would have after its CUDA context, with every process's memory counted (the
        engine's cudaMemGetInfo does not count other processes, on WSL2 and Windows); None without NVML."""
        g = self.nvml.sample() if self.nvml else None
        if not g or g.get("used") is None:
            return None
        return max(0, g["total"] - g["used"] - self.context_bytes)

    def vram_device(self, g):
        """The device memory without an engine's report: what NVML sees, and what a loading engine added since it started."""
        used, loading = g["used"], self.engine_state != "stopped" and self.baseline_used is not None
        other = min(used, self.baseline_used) if loading else used
        parts = [{"name": OTHER, "bytes": other}]
        if loading:
            parts.append({"name": "engine (loading)", "bytes": used - other})
        return {"total": g["total"], "parts": parts + [{"name": "free", "bytes": max(0, g["total"] - used)}], "engine": False}

    def vram(self):
        """The device memory by owner (bytes; the parts add up to the device total). With NVML it is the memory in use
        now: cudaMemGetInfo does not count other programs on WSL2 and Windows, and it reserves more than NVML shows."""
        snap, mem = self.snap, self.memory
        g = self.samples[-1] if self.samples else None
        if g is not None and g.get("used") is None:
            g = None
        if not snap or not mem:
            return self.vram_device(g) if g else None
        d, c = snap["device"], snap["cache"]
        pools = {p["name"]: p for p in mem["pools"] if not p["host"]}
        kv = pools.get("kv", {"bytes": 0})
        page = kv["bytes"] / (c["pool_pages"] + 1) if c["pool_pages"] else 0
        parked = sum(1 for s in snap["seqs"] if s["state"] == "parked")
        park = min(parked * c["park_pages"], c["pool_pages"])
        ckpt = c["checkpoint_only_pages"]
        free = c["free_pages"]
        active = max(0, c["pool_pages"] - free - ckpt - park)
        kv_parts = [{"name": "active sequences", "bytes": active * page}, {"name": "prefix cache only", "bytes": ckpt * page},
                    {"name": "parked state", "bytes": park * page}, {"name": "free", "bytes": (free + 1) * page}]
        dev_pools = sum(p["bytes"] for p in pools.values())
        runtime = max(0, d["free_at_start"] - d["free"] - dev_pools)  # CUDA graphs, libraries (since the start)
        before = d["total"] - d["free_at_start"]                       # CUDA context and other programs
        other = min(before, self.baseline_used) if self.baseline_used is not None else 0
        context, free, total = before - other, d["free"], d["total"]
        if g:
            # What other programs started or released since the engine became ready is the change of what NVML sees
            # beyond the engine's own allocations.
            beyond = g["used"] - (d["free_at_start"] - d["free"])
            if self.engine_overhead is None and self.ready_t is not None and g["t"] > self.ready_t:
                self.engine_overhead = beyond
            change = 0 if self.engine_overhead is None else beyond - self.engine_overhead
            other = min(max(0, (self.baseline_used or 0) + change), g["used"])
            context = max(0, g["used"] - other - dev_pools - runtime)
            total, free = g["total"], max(0, g["total"] - other - dev_pools - runtime - context)
        parts = [{"name": "weights", "bytes": pools.get("weights", {}).get("bytes", 0),
                  "parts": pools.get("weights", {}).get("parts", [])},
                 {"name": "KV cache", "bytes": kv["bytes"], "parts": kv_parts},
                 {"name": "sequence state", "bytes": pools.get("state", {}).get("bytes", 0),
                  "parts": pools.get("state", {}).get("parts", [])},
                 {"name": "activations", "bytes": pools.get("activations", {}).get("bytes", 0),
                  "parts": pools.get("activations", {}).get("parts", [])},
                 {"name": "CUDA context & runtime", "bytes": context + runtime,
                  "parts": [{"name": "context (at start)", "bytes": context},
                            {"name": "graphs & libraries", "bytes": runtime}]},
                 {"name": OTHER, "bytes": other},
                 {"name": "free", "bytes": free}]
        # (the state cache's slots are allocated as needed: show what is allocated)
        host = [dict(p, bytes=c.get("slots_allocated", 0) * mem["checkpoint_bytes"], planned=p["bytes"])
                if p["name"] == "state cache" else p for p in mem["pools"] if p["host"]]
        return {"total": total, "engine": True, "budget": d["budget"], "free_at_start": d["free_at_start"], "parts": parts,
                "host": host, "kv_page_tokens": 64, "kv_page_bytes": page, "slots": mem["slots"],
                "checkpoints": c["checkpoints"], "checkpoint_bytes": mem["checkpoint_bytes"]}

    def tick(self):
        with self.lock:
            snap = self.snap
            seqs = []
            for s in snap["seqs"] if snap else []:
                r = self.rates.get(s["rid"], {})
                meta = self.meta.get(s["rid"], {})
                seqs.append(dict(s, decode_now=r.get("decode", 0.0), prefill_now=r.get("prefill", 0.0),
                                 endpoint=meta.get("endpoint"), user_agent=meta.get("client"),
                                 client=s.get("client") or meta.get("client_name"), preview=meta.get("preview")))
            cache = snap["cache"] if snap else None
            # slot lanes: tok_s is the average since the first token; tok_s_now the recent rate of the lane's request
            # (None for an idle lane, an unknown rid, or before a rate was measured)
            slots = []
            for lane in snap.get("slots", []) if snap else []:
                now_rate = (self.rates.get(lane.get("rid")) or {}).get("decode") if lane.get("rid") else None
                slots.append(dict(lane, tok_s_now=now_rate if now_rate else None))
            return {"t": time.time(), "engine": self.engine_state, "seqs": seqs, "vram": self.vram(), "cache": cache,
                    "idle": self.engine_idle() if self.engine_idle else None,
                    "sample": self.samples[-1] if self.samples else None,
                    "sched": {k: snap[k] for k in ("running", "waiting", "blocked", "target_seqs")} if snap else None,
                    "slots": slots,
                    "agents": snap.get("agents", []) if snap else [],
                    "clients": snap.get("clients", []) if snap else [],
                    "engine_time": engine_time_block(list(self.engine_hist)) if snap and snap.get("engine_time") else None,
                    "tiers": snap.get("tiers") if snap else None,
                    "prefix": prefix_block(snap, self.memory),
                    "host": host_info(self.started),
                    "deploy": deploy_info(self.started, self.engine_state, self.deploy_environ())}

    def deploy_environ(self):
        """The server's environment with the engine's start settings over it (they change from the page or the tray)."""
        try:
            applied = self.deploy_env() if self.deploy_env else {}
        except Exception:  # noqa: BLE001 - the stats must not fail over a setting
            applied = {}
        return dict(os.environ, **{k: v for k, v in applied.items() if v is not None})

    def init(self):
        with self.lock:
            return {"info": self.info, "started": self.started, "sample_s": SAMPLE_S, "history": list(self.samples),
                    "log": list(self.log), "tick": None}

    def log_since(self, n):
        with self.lock:
            return [e for e in self.log if e["n"] > n]

    def wait(self, timeout):
        with self.lock:
            self.lock.wait(timeout)


HUB = Hub()

# -- the live zero-hit view (docs/request-trace.md "零命中請求"): the server process keeps it. The engine sends each request's begin
# fields with its "start" message (worker.py begin: "zh"), the same moment and order as the trace's req events, so the view works with
# REQUEST_TRACE off and needs nothing from the engine's finish.
ZERO = zero_hit.Live(time.time()) if zero_hit is not None else None
_zero_warned = False


def zero_hit_start(zh):
    """One request that began (zh: the engine's "zh" info). Off with ZERO_HIT_STATS=0; never raises into the reader thread."""
    global _zero_warned
    if ZERO is None or not zero_hit.enabled(os.environ):
        return
    try:
        ZERO.observe(zero_hit.from_head(zh))
    except Exception as e:  # noqa: BLE001 - (the view must never stop the engine's messages from being read)
        if not _zero_warned:
            _zero_warned = True
            print(f"zero-hit view: {type(e).__name__}: {e}", file=sys.stderr)


def zero_hit_metrics():
    """The /metrics series of the view (q27:zero_hit_requests_total, q27:zero_hit_tokens_total per reason); none when off."""
    return ZERO.metrics() if ZERO is not None and zero_hit.enabled(os.environ) else {}


def zero_hits_json(raw_path, env=None):
    """The body of GET /admin/zero_hits (Live.snapshot; ?since=<ts> keeps the recent ones after it). Off (404) when
    REQUEST_TRACE_HTTP=0 (the switch of the /admin/trace endpoints) or ZERO_HIT_STATS=0 (this view only)."""
    env = os.environ if env is None else env
    if not trace_http.http_enabled(env):
        raise trace_http.TraceError(404, "the request trace over HTTP is off (REQUEST_TRACE_HTTP=0)", "not_found")
    if ZERO is None:
        raise trace_http.TraceError(404, "the zero-hit view is not in this build (tools/zero_hit.py is missing)", "not_found")
    if not zero_hit.enabled(env):
        raise trace_http.TraceError(404, "the zero-hit view is off (ZERO_HIT_STATS=0)", "not_found")
    since = trace_http._int(trace_http._query(raw_path.partition("?")[2]), "since")
    return ZERO.snapshot(since, now=time.time())
