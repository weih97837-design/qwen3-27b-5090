"""The daisyrose weight profile (RadixArk/DaisyRose-27B-NVFP4, pinned in reference/qwen27b/paths.py): resolution in the
Hugging Face cache, the download plan of scripts/download_weights.py, the status page's option, and the settings and
server pass-through. Nothing here reaches the network: the cache is a temporary directory and urlopen fails the test."""

import json
import pathlib
import re
import sys
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "frontend"), str(ROOT / "reference"), str(ROOT / "scripts"), str(ROOT / "scripts/windows")]

import download_weights as dw  # noqa: E402
import launch  # noqa: E402
import start_package  # noqa: E402
from qwen27b import paths  # noqa: E402

REPO, PIN = paths.DAISYROSE
MAIN = "e" * 40  # (a newer commit of the repository's main, not the pin)
DIMS = {"hidden_size": 5120, "num_hidden_layers": 64, "vocab_size": 248320, "intermediate_size": 17408}


def checkpoint(snap, config=None):
    """A snapshot directory with the config of a quantized Qwen3.8-27B (what paths.is_model accepts)."""
    snap.mkdir(parents=True, exist_ok=True)
    cfg = {"model_type": "qwen3_5", "text_config": DIMS, "quantization_config": {"quant_method": "modelopt"}}
    (snap / "config.json").write_text(json.dumps(config or cfg), encoding="utf-8")
    (snap / "generation_config.json").write_text(json.dumps({"eos_token_id": [1]}), encoding="utf-8")
    return snap


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An empty Hugging Face cache (and no development copies) for paths.py."""
    hub = tmp_path / "hub"
    hub.mkdir()
    monkeypatch.setattr(paths, "HF_HUB", hub)
    monkeypatch.setattr(paths, "LOCAL_COPIES", tmp_path / "no-local-copies")
    return hub


def repo_dir(hub, repo=REPO):
    return hub / f"models--{repo.replace('/', '--')}"


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("the test reached the network")
    monkeypatch.setattr(urllib.request, "urlopen", refuse)


# ---------------------------------------------------------------- the pin and the profile

def test_the_profile_is_a_pinned_commit_and_the_default_is_unchanged():
    assert REPO == "RadixArk/DaisyRose-27B-NVFP4" and re.fullmatch(r"[0-9a-f]{40}", PIN) and PIN != MAIN
    assert "daisyrose" in paths.PROFILES and paths.PROFILES[0] == "gdnfp4"
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "WEIGHTS: ${WEIGHTS:-gdnfp4}" in compose
    assert "scripts/download_weights.py" in dw.__doc__ and "daisyrose" in dw.__doc__
    assert dw.PROFILE_PINS["daisyrose"] == [paths.DAISYROSE]


def test_engine_target_is_the_pinned_snapshot(cache):
    snap = checkpoint(repo_dir(cache) / "snapshots" / PIN)
    assert paths.engine_target("daisyrose") == snap


def test_engine_target_names_the_download_when_the_pin_is_missing(cache):
    with pytest.raises(FileNotFoundError) as e:
        paths.engine_target("daisyrose")
    assert "scripts/download_weights.py --weights daisyrose" in str(e.value) and PIN in str(e.value)


def test_a_repository_name_is_not_a_profile(cache):
    assert paths.hf_repo("daisyrose") is None
    assert paths.hf_repo(REPO) == (REPO, None)
    assert paths.hf_repo(f"{REPO}@{PIN}") == (REPO, PIN)


def test_the_repository_name_resolves_its_main_not_the_pin(cache):
    """A newer commit of the repository (its main) is what WEIGHTS=RadixArk/DaisyRose-27B-NVFP4 gets."""
    checkpoint(repo_dir(cache) / "snapshots" / PIN)
    main = checkpoint(repo_dir(cache) / "snapshots" / MAIN)
    (repo_dir(cache) / "refs").mkdir()
    (repo_dir(cache) / "refs" / "main").write_text(MAIN, encoding="utf-8")
    assert paths.engine_target(REPO) == main


def test_the_profile_and_the_pinned_commit_are_the_same_directory(cache):
    snap = checkpoint(repo_dir(cache) / "snapshots" / PIN)
    assert paths.repo_snapshot(REPO, PIN) == paths.engine_target("daisyrose") == snap


def test_downloaded_repos_skips_the_pin_and_lists_a_newer_commit(cache):
    checkpoint(repo_dir(cache) / "snapshots" / PIN)
    assert paths.downloaded_repos() == {}  # (the profile covers the pin: not listed twice)
    main = checkpoint(repo_dir(cache) / "snapshots" / MAIN)
    (repo_dir(cache) / "refs").mkdir()
    (repo_dir(cache) / "refs" / "main").write_text(MAIN, encoding="utf-8")
    assert paths.downloaded_repos() == {REPO: main}


def test_downloaded_repos_names_an_other_commit_by_its_sha(cache):
    checkpoint(repo_dir(cache) / "snapshots" / PIN)
    other = checkpoint(repo_dir(cache) / "snapshots" / MAIN)
    assert paths.downloaded_repos() == {f"{REPO}@{MAIN}": other}


def test_unreadable_repos_covers_the_repository(cache):
    bad = repo_dir(cache) / "snapshots" / PIN
    bad.mkdir(parents=True)
    (bad / "config.json").symlink_to(cache / "gone")
    assert paths.unreadable_repos() == [REPO]


# ---------------------------------------------------------------- the download plan (no network)

def run_download(monkeypatch, capsys, *args, files=None):
    """scripts/download_weights.py main() with the remote replaced: the files it lists, and the checks it runs."""
    calls = {"files": [], "check": []}

    def commit_of(repo, rev):
        return rev if len(rev) == 40 else MAIN

    def files_of(repo, rev):
        calls["files"].append((repo, rev))
        return (files or {}).get(repo, [])

    def check_remote(repo, rev, listing):
        calls["check"].append((repo, rev))
        return None

    monkeypatch.setattr(dw, "commit_of", commit_of)
    monkeypatch.setattr(dw, "files_of", files_of)
    monkeypatch.setattr(dw, "check_remote", check_remote)
    monkeypatch.setattr(dw, "fetch_retrying", lambda *a, **k: calls.setdefault("fetched", []).append(a[2]))
    monkeypatch.setattr(dw.shutil, "disk_usage", lambda p: type("Usage", (), {"free": 1 << 50})())
    monkeypatch.setattr(sys, "argv", ["download_weights.py", *args])
    monkeypatch.delenv("WEIGHTS", raising=False)
    monkeypatch.delenv("SPEC", raising=False)
    dw.main()
    return calls, capsys.readouterr().out


def test_the_profile_downloads_the_pin_and_the_draft(cache, monkeypatch, capsys, no_network):
    listing = {REPO: [("config.json", 10, None), ("model-00001-of-00006.safetensors", 3, "ab" * 32)]}
    calls, out = run_download(monkeypatch, capsys, "--weights", "daisyrose", files=listing)
    assert (REPO, PIN) in calls["files"] and dict(calls["files"])[REPO] == PIN
    assert paths.DSPINE[0] in dict(calls["files"])
    assert calls["check"] == []  # the profile skips the engine check, as the other pinned profiles do
    assert sorted(calls["fetched"]) == ["config.json", "model-00001-of-00006.safetensors"]  # (4 jobs: any order)
    assert "2 files to download" in out
    assert not (repo_dir(cache) / "refs").exists()  # (the pin is a commit: no refs/ entry)


def test_a_repository_name_keeps_the_engine_check(cache, monkeypatch, capsys, no_network):
    listing = {REPO: [("config.json", 10, None)]}
    calls, _ = run_download(monkeypatch, capsys, "--weights", REPO, "--no-draft", files=listing)
    assert calls["check"] == [(REPO, MAIN)]  # (a plain repository: main resolved, checked before it is downloaded)


def test_a_profile_without_a_draft_download(cache, monkeypatch, capsys, no_network):
    calls, _ = run_download(monkeypatch, capsys, "--weights", "daisyrose", "--no-draft", files={REPO: []})
    assert [r for r, _ in calls["files"]] == [REPO]


def test_the_profile_is_in_the_help_and_the_choices(monkeypatch, capsys, no_network):
    monkeypatch.setattr(sys, "argv", ["download_weights.py", "--weights", "nope"])
    with pytest.raises(SystemExit) as e:
        dw.main()
    assert e.value.code and "daisyrose" in str(e.value.code)


# ---------------------------------------------------------------- the settings, the server, the status page

def test_the_launch_settings_accept_the_profile_and_build_its_engine_config(cache):
    checkpoint(repo_dir(cache) / "snapshots" / PIN)
    base = {"prefill_chunk": 2048, "engine_python": str(ROOT / "engine/python")}
    settings = {"weights": "daisyrose", "kv_dtype": "nvfp4", "spec": "none", "vision": "host", "max_seqs": 8,
                "max_tokens": 262144, "vram_reserve_gib": None, **launch.MEDIA_DEFAULTS,
                **{k: (launch.spill_dir_default() if v[2] == "path" else v[1]) for k, v in launch.TIER_SETTINGS.items()}}
    lc = launch.Launch(base, settings)
    assert "daisyrose" in lc.weights_list() and lc.weights_choices()["daisyrose"] is None
    assert lc.config(lc.settings)["model"] == str(paths.repo_snapshot(REPO, PIN))  # (the pin, as the repository's name at it)


def test_the_status_page_offers_the_profile_with_its_size(monkeypatch):
    html = (ROOT / "frontend/ui/index.html").read_text(encoding="utf-8")
    line = next(x for x in html.splitlines() if 'key: "weights"' in x)
    assert "daisyrose:" in line and "DaisyRose 27B NVFP4" in line and "21.9 GB" in line
    assert "gdnfp4:" in line  # (the default's entry is still there)


def test_the_server_takes_any_weights_value_as_the_profile_name():
    source = (ROOT / "frontend/server.py").read_text(encoding="utf-8")
    line = source[source.index('"--weights"'):source.index('"--max-seqs"')]
    assert "choices" not in line and "daisyrose" in line


def test_start_package_passes_the_profile_to_the_download_and_the_server(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    env, _ = start_package.server_env({}, {"WEIGHTS": "daisyrose"}, tmp_path)
    assert env["WEIGHTS"] == "daisyrose"
    env, _ = start_package.server_env({"WEIGHTS": "gdnfp4"}, {"WEIGHTS": "daisyrose"}, tmp_path)
    assert env["WEIGHTS"] == "daisyrose"  # (settings.ini over the environment, as for any setting)
