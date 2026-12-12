import hashlib
import io
import json
from typing import ClassVar

import pytest

from cloudex import hub

REV = "e" * 40
REPO = "publisher/small"


class Reply(io.BytesIO):
    headers: ClassVar = {"Link": '<https://huggingface.co/api/models?cursor=next%3D>; rel="next"'}


def response(value):
    return Reply(json.dumps(value).encode())


@pytest.mark.parametrize(
    "value", ["../temp", "repo", "x/y/z", "x/../z", "a/b?x=y", "a/b\\c", "https://example.com"]
)
def test_invalid_repo(value):
    with pytest.raises(ValueError):
        hub.repo_id(value)


def test_catalog(monkeypatch, tmp_path):
    def fetch(path):
        assert path.startswith("/api/models?")
        assert "search=org%2Ftest" in path
        return response(
            [
                {"id": REPO, "sha": REV, "tags": ["llama", "license:mit"]},
                {"id": "org/gated", "sha": REV, "tags": ["qwen3"], "gated": "manual"},
                {"id": "org/other", "sha": REV, "tags": ["other"]},
            ]
        )

    monkeypatch.setattr(hub, "fetch", fetch)
    result = hub.Hub(tmp_path).handle("search", {"query": "https://huggingface.co/org/test"})
    assert [m["id"] for m in result["items"]] == [REPO]
    assert result["items"][0]["license"] == "mit"
    assert result["cursor"] == "next="


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "gpt2"},
        {"model_type": "qwen2", "quantization_config": {"bits": 4}},
        {"model_type": "llama", "use_sliding_window": True},
    ],
)
def test_incompatible(config):
    with pytest.raises(ValueError):
        hub.check_config(config)


def test_unsafe_shard_refused(monkeypatch):
    names = ["config.json", "tokenizer.json", "model.safetensors.index.json", "other.py"]

    def fetch(path):
        if path.startswith("/api/"):
            return response({"id": REPO, "sha": REV, "siblings": [{"rfilename": n} for n in names]})
        assert path.endswith("index.json")
        return response({"weight_map": {"foo": "../model.safetensors"}})

    monkeypatch.setattr(hub, "fetch", fetch)
    with pytest.raises(ValueError, match="shards"):
        hub.plan(REPO, REV)


@pytest.mark.parametrize("mode", ["complete", "cancelled", "error"])
def test_atomic_transfer(tmp_path, monkeypatch, mode):
    client = hub.Hub(tmp_path)
    content = {
        "model.safetensors": b"model",
        "tokenizer.json": b"{}",
        "config.json": b'{"model_type":"llama"}',
    }

    def fetch(path, timeout=0):
        if path.startswith("/api/"):
            files = [
                {"rfilename": k, "size": len(v), "lfs": {"sha256": hashlib.sha256(v).hexdigest()}}
                for k, v in content.items()
            ]
            files.append({"rfilename": "modeling.py"})
            return response({"id": REPO, "sha": REV, "siblings": files})
        name = path.split("/")[-1]
        if name == "model.safetensors":
            assert not hub.install_path(tmp_path, REPO).exists()
            if mode == "cancelled":
                client.handle("cancel", {"id": REPO})
            if mode == "error":
                return Reply(b"wrong")
        return Reply(content[name])

    monkeypatch.setattr(hub, "fetch", fetch)
    client.job = {"id": REPO, "received": 0}
    client.download(REPO, REV)
    assert client.status()["state"] == mode
    assert not list((tmp_path / "runs").iterdir())
    if mode == "complete":
        local = hub.install_path(tmp_path, REPO)
        assert hub.installed(tmp_path, REPO, REV) == local.name
        assert not (local / "modeling.py").exists()
        client.download(REPO, REV)
        assert "already exists" in client.status()["error"]
        assert (local / "model.safetensors").read_bytes() == b"model"
    else:
        assert not hub.install_path(tmp_path, REPO).exists()
