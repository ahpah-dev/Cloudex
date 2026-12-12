import hashlib
import io
import json
import time
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

from cloudex import hub

REPO = "publisher/moe"
REV = "a" * 40
FIRST = "IQ2_XS/model-00001-of-00002.gguf"
SECOND = "IQ2_XS/model-00002-of-00002.gguf"
STANDALONE = "Model Q3.gguf"
REQUEST = {"id": REPO, "revision": REV, "format": "gguf"}


def entry(name, data=b"GGUF"):
    return {
        "rfilename": name,
        "size": len(data),
        "lfs": {"sha256": hashlib.sha256(data).hexdigest()},
    }


@pytest.fixture
def public_repo(tmp_path, monkeypatch):
    cache = tmp_path / "hf-cache"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    contents = {
        SECOND: b"GGUFsecond",
        FIRST: b"GGUFfirst",
        STANDALONE: b"GGUFsingle",
        "mmproj.gguf": b"GGUFexcluded",
    }
    metadata = {
        "id": REPO,
        "sha": REV,
        "gguf": {"architecture": "inkling2_loop", "total": 12345},
        "siblings": [entry(k, v) for k, v in contents.items()],
        "tags": ["gguf", "moe", "image-text-to-text", "license:mit"],
    }
    requests = []

    def fetch(path, timeout=0):
        if path.startswith("/api/models?"):
            params = parse_qs(urlsplit(path).query)
            assert "pipeline_tag" not in params
            assert params["filter"] == ["gguf"]
            response = io.BytesIO(json.dumps([metadata]).encode())
            response.headers = {}
            return response
        if path == f"/api/models/{REPO}/revision/{REV}?blobs=true":
            return io.BytesIO(json.dumps(metadata).encode())
        assert path.startswith(f"/{REPO}/resolve/{REV}/")
        assert " " not in path
        name = unquote(path.split(f"/{REV}/")[1])
        requests.append(name)
        return io.BytesIO(contents[name])

    monkeypatch.setattr(hub, "fetch", fetch)
    return hub.Hub(tmp_path), contents, requests, cache


def test_public_gguf_search_and_complete_cache_hit(public_repo):
    client, files, requests, cache = public_repo
    catalog = client.handle("search", {"family": "gguf"})
    model = catalog["items"][0]
    assert model["family"] == "gguf"
    assert model["architecture"] == "inkling2_loop"
    assert model["license"] == "mit"
    snapshot = cache / "models--publisher--moe" / "snapshots" / ("b" * 40)
    (snapshot / FIRST).parent.mkdir(parents=True)
    (snapshot / FIRST).write_bytes(files[FIRST])
    variants = client.handle("inspect", REQUEST)["variants"]
    assert [v["name"] for v in variants] == [STANDALONE, FIRST]
    assert not variants[1]["local"]
    (snapshot / SECOND).write_bytes(files[SECOND])
    result = client.handle("inspect", REQUEST)
    assert result["architecture"] == "inkling2_loop"
    assert result["variants"][1] == {
        "name": FIRST,
        "count": 2,
        "bytes": len(files[FIRST]) + len(files[SECOND]),
        "local": "GGUF · model-00001-of-00002.gguf",
    }
    assert not requests


def test_same_filename_and_size_from_two_publishers(public_repo, tmp_path):
    client, files, _, cache = public_repo
    managed = hub.gguf_target(tmp_path, "other/moe", REV, STANDALONE) / STANDALONE
    unrelated = cache / "models--other--moe" / "snapshots" / REV / STANDALONE
    loose = tmp_path / "models" / "manual" / STANDALONE
    for path in [managed, unrelated, loose]:
        path.parent.mkdir(parents=True)
        path.write_bytes(b"GGUFother!")
        assert path.stat().st_size == len(files[STANDALONE])
    assert not client.handle("inspect", REQUEST)["variants"][0]["local"]
    client.job = {"received": 0}
    client.download(REPO, REV, STANDALONE)
    keys = hub.gguf_keys(tmp_path)
    assert len(set(keys.values())) == 4
    assert all(key.startswith("GGUF · [") for key in keys.values())
    target = hub.gguf_target(tmp_path, REPO, REV, STANDALONE) / STANDALONE
    assert client.status()["local"] == keys[target]
    assert client.handle("inspect", REQUEST)["variants"][0]["local"] == keys[target]
    assert hub.gguf_keys(tmp_path) == keys


def test_prefer_pinned_snapshot_over_other_revisions(public_repo, tmp_path):
    client, files, _, cache = public_repo
    snapshots = cache / "models--publisher--moe" / "snapshots"
    old = snapshots / ("0" * 40) / STANDALONE
    current = snapshots / REV / STANDALONE
    old.parent.mkdir(parents=True)
    old.write_bytes(b"GGUFother!")
    assert not client.handle("inspect", REQUEST)["variants"][0]["local"]
    current.parent.mkdir()
    current.write_bytes(files[STANDALONE])
    keys = hub.gguf_keys(tmp_path)
    assert keys[current] != keys[old]
    assert client.handle("inspect", REQUEST)["variants"][0]["local"] == keys[current]


def test_match_old_large_snapshot_using_tree_hash(public_repo, tmp_path, monkeypatch):
    _, _, _, cache = public_repo
    repo = cache / "models--publisher--moe"
    old = "c" * 40
    shard = repo / "snapshots" / old / STANDALONE
    shard.parent.mkdir(parents=True)
    data = b"GGUF" + bytes(1024**2)
    shard.write_bytes(data)
    meta = entry(STANDALONE, data)
    tree = repo / "trees" / (old + ".json")
    tree.parent.mkdir()
    groups = {STANDALONE: [meta]}
    for digest in ["f" * 64, meta["lfs"]["sha256"]]:
        tree.write_text(json.dumps({"files": {STANDALONE: {"lfs_sha256": digest}}}))
        result = hub.local_ggufs(tmp_path, REPO, REV, groups)
        assert bool(result) == (digest == meta["lfs"]["sha256"])


def test_manual_files_match_complete_shards_only(public_repo, tmp_path):
    client, files, _, _ = public_repo
    folder = tmp_path / "models" / "imported"
    for name in [FIRST, SECOND]:
        (folder / name).parent.mkdir(exist_ok=True, parents=True)
        (folder / name).write_bytes(files[name])
    keys = hub.gguf_keys(tmp_path)
    assert keys == {folder / FIRST: hub.gguf_key(FIRST)}
    assert client.handle("inspect", REQUEST)["variants"][1]["local"] == keys[folder / FIRST]
    (folder / SECOND).write_bytes(b"GGUFbroken")
    assert not client.handle("inspect", REQUEST)["variants"][1]["local"]


@pytest.mark.parametrize("variant", [FIRST, STANDALONE])
def test_only_selected_gguf_is_installed(public_repo, tmp_path, variant):
    client, files, requests, _ = public_repo
    state = client.handle("download", {**REQUEST, "variant": variant})
    assert state["format"] == "gguf"
    deadline = time.monotonic() + 5
    while state["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
        state = client.status()
    assert state["state"] == "complete", state
    assert state["local"] == hub.gguf_key(variant)
    expected = {FIRST, SECOND} if variant == FIRST else {STANDALONE}
    assert set(requests) == expected
    assert state["received"] == state["total"] == sum(len(files[n]) for n in expected)
    for name in expected:
        saved = next((tmp_path / "models").rglob(name.split("/")[-1]))
        assert saved.read_bytes() == files[name]
    variants = client.handle("inspect", REQUEST)["variants"]
    assert [v["name"] for v in variants if v["local"]] == [variant]


def test_incomplete_unsafe_and_ancillary_files_skipped():
    names = [
        FIRST,
        "unmatched-00002-of-00002.gguf",
        "mmproj-BF16.gguf",
        "extra/adapter.gguf",
        "dspark/Inkling.gguf",
        "model-LoRA-f16.gguf",
        "mtp/Qwen.gguf",
        "imatrix.gguf",
        "dflash-qwen.gguf",
        "D:/path/model.gguf",
        "a\\b.gguf",
        "../../escape.gguf",
        "NUL.gguf",
        "ignored.py",
    ]
    with pytest.raises(ValueError, match="No complete"):
        hub.gguf_groups([entry(n) for n in names])


@pytest.mark.parametrize("invalid", ["../outside.gguf", "C:/escape.gguf", "bad.py", None])
def test_bad_variant_never_starts_job(public_repo, invalid):
    client, _, requests, _ = public_repo
    with pytest.raises(ValueError, match="valid GGUF"):
        client.handle("download", {**REQUEST, "variant": invalid})
    assert client.status()["state"] == "idle"
    assert not requests


@pytest.mark.parametrize("bad", ["hash", "header", "unknown"])
def test_bad_checkpoint_discarded(public_repo, tmp_path, bad):
    client, files, _, _ = public_repo
    files[SECOND] = b"GGUFbroken" if bad == "hash" else b"not a gguf"
    client.job = {"received": 0}
    client.download(REPO, REV, FIRST if bad != "unknown" else "other.gguf")
    assert client.status()["state"] == "error"
    assert not list((tmp_path / "models").rglob("*.gguf"))
    assert not list((tmp_path / "runs").rglob("*.gguf"))


@pytest.mark.parametrize("mode", ["resume", "ignored-range", "wrong-offset", "stalled"])
def test_interrupted_shard(tmp_path, monkeypatch, mode):
    data = b"GGUFparameters"
    requests = []
    progress = []

    def open_stream(request, timeout):
        requests.append(request.get_header("Range"))
        if len(requests) == 1:
            return io.BytesIO(data[:2])
        stream = io.BytesIO(b"" if mode == "stalled" else data[2:])
        stream.status = 200 if mode == "ignored-range" else 206
        offset = 1 if mode == "wrong-offset" else 2
        stream.headers = {"Content-Range": f"bytes {offset}-{len(data) - 1}/{len(data)}"}
        return stream

    monkeypatch.setattr(hub, "urlopen", open_stream)
    args = REPO, REV, tmp_path, entry(FIRST, data), progress.append
    if mode == "resume":
        hub.copy_file(*args)
        assert next(tmp_path.glob("*.gguf")).read_bytes() == data
        assert sum(progress) == len(data)
    else:
        with pytest.raises(ValueError, match="Integrity" if mode == "stalled" else "resume"):
            hub.copy_file(*args)
        assert sum(progress) == 2
    assert requests == [None, "bytes=2-"] + (["bytes=2-"] if mode == "stalled" else [])
