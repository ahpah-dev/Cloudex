"""Explicit, anonymous Hugging Face Hub access. Inference stays offline."""

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
from collections import Counter
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, urlencode, urlsplit
from urllib.request import Request, urlopen

BASE = "https://huggingface.co"
FAMILIES = {"llama", "qwen2", "qwen3"}
SORTS = {"downloads", "trendingScore", "lastModified", "likes"}
FILES = {
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "chat_template.jinja",
    "LICENSE",
    "LICENSE.md",
    "LICENSE.txt",
}
SHARD = re.compile(r"model-\d{5}-of-\d{5}\.safetensors")
REVISION = re.compile("[a-f0-9]{40}")
GGUF_PART = re.compile(r"(.+)-([0-9]{5})-of-([0-9]{5})\.gguf", re.IGNORECASE)
GGUF_AUXILIARY = re.compile(
    r"(?:^|[/._ -])(?:mmproj|projector|imatrix|lora|adapter|dflash|dspark|mtp|draft|"
    r"vocab|tokenizer|vision|embedding|embeddings|clip)(?:$|[/._ -])",
    re.IGNORECASE,
)
RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])(?:\.|$)", re.IGNORECASE)


def repo_id(value):
    if (
        not isinstance(value, str)
        or not re.fullmatch(
            r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,95}/[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,95}", value
        )
        or ".." in value
        or value.endswith(".")
    ):
        raise ValueError("Enter a Hugging Face ID such as Qwen/Qwen3-0.6B.")
    return value


def fetch(path, timeout=18, offset=0):
    request = Request(BASE + path, headers={"User-Agent": "Cloudex-Studio/0.1"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    try:
        return urlopen(request, timeout=timeout)
    except HTTPError as exc:
        if exc.code in {401, 403}:
            raise ValueError("This repository requires access on Hugging Face.") from exc
        if exc.code == 404:
            raise ValueError("Repository or revision unavailable on Hugging Face.") from exc
        if exc.code == 429:
            raise ValueError("Hugging Face rate limit reached. Try again shortly.") from exc
        raise ValueError(f"Hugging Face returned HTTP {exc.code}. Try again later.") from exc
    except (URLError, TimeoutError) as exc:
        raise ValueError("Cannot reach Hugging Face. Check your connection and retry.") from exc


def read_json(response, limit=12 * 1024**2):
    data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Metadata exceeds the size limit.")
    return json.loads(data)


def describe(item, gguf=False):
    tags = item.get("tags", [])
    details = item.get("gguf" if gguf else "safetensors") or {}
    return {
        "id": item["id"],
        "revision": item["sha"],
        "family": "gguf" if gguf else next((t for t in tags if t in FAMILIES), ""),
        "architecture": details.get("architecture"),
        "license": next((t[8:] for t in tags if t.startswith("license:")), "Unspecified"),
        "params": details.get("total"),
        "downloads": item.get("downloads", 0),
        "likes": item.get("likes", 0),
        "updated": item.get("lastModified", "")[:10],
        "gated": bool(item.get("gated")),
    }


def search(args):
    query = args.get("query", "").strip().removeprefix(BASE + "/").strip("/")
    family = args.get("family", "")
    sort = args.get("sort", "downloads")
    cursor = args.get("cursor", "")
    if (
        len(query) > 200
        or len(cursor) > 4096
        or family not in FAMILIES | {"", "all", "gguf"}
        or sort not in SORTS
    ):
        raise ValueError("Invalid search filters.")
    gguf = family == "gguf"
    kind = "gguf" if gguf else "safetensors"
    params = {
        "filter": kind + ("," + family if family in FAMILIES else ""),
        "limit": 60,
        "sort": sort,
        "direction": -1,
        "expand": ["tags", kind, "downloads", "likes", "lastModified", "gated", "sha"],
    }
    # Some chat-capable GGUF models are tagged image-text-to-text or have no task.
    if not gguf:
        params["pipeline_tag"] = "text-generation"
    if query:
        params["search"] = query
    if cursor:
        params["cursor"] = cursor
    with fetch("/api/models?" + urlencode(params, doseq=True)) as response:
        items = read_json(response)
        link = response.headers.get("Link", "")
    match = re.search(r'<([^>]+)>;\s*rel="next"', link)
    cursor = parse_qs(urlsplit(match[1]).query).get("cursor", [""])[0] if match else ""
    models = []
    for item in items:
        if not item.get("sha") or not REVISION.fullmatch(item["sha"]):
            continue
        try:
            repo_id(item["id"])
        except ValueError:
            continue
        record = describe(item, gguf)
        if family != "all" and (not record["family"] or record["gated"]):
            continue
        models.append(record)
    return {"items": models, "cursor": cursor}


def check_config(config):
    if config.get("model_type") not in FAMILIES:
        raise ValueError("Cloudex needs a dense Llama, Qwen2 or Qwen3 text model.")
    if config.get("quantization_config"):
        raise ValueError("Prequantized weights are unsupported. Choose floating-point weights.")
    if config.get("use_sliding_window") or "sliding_attention" in (config.get("layer_types") or []):
        raise ValueError("Sliding attention is unsupported.")
    rope = config.get("rope_scaling") or config.get("rope_parameters") or {}
    if rope.get("rope_type", rope.get("type")) in {"dynamic", "longrope"}:
        raise ValueError("This rotary scaling method is unsupported.")


def metadata(repo, revision):
    repo = repo_id(repo)
    if not REVISION.fullmatch(revision):
        raise ValueError("Invalid model revision.")
    with fetch(f"/api/models/{repo}/revision/{revision}?blobs=true") as response:
        item = read_json(response)
    if item["sha"] != revision or item["id"].lower() != repo.lower():
        raise ValueError("Repository changed. Refresh the results.")
    if item.get("gated") or item.get("private"):
        raise ValueError("Only public, ungated repositories can be downloaded.")
    return item


def plan(repo, revision):
    item = metadata(repo, revision)
    files = {
        f["rfilename"]: f
        for f in item["siblings"]
        if f["rfilename"] in FILES or SHARD.fullmatch(f["rfilename"])
    }
    if not {"config.json", "tokenizer.json"} <= files.keys():
        raise ValueError("Missing config.json or tokenizer.json. Choose a complete checkpoint.")
    if "model.safetensors" in files:
        files = {
            k: v
            for k, v in files.items()
            if not SHARD.fullmatch(k) and not k.endswith(".index.json")
        }
    elif "model.safetensors.index.json" in files:
        with fetch(f"/{repo}/resolve/{revision}/model.safetensors.index.json") as response:
            shards = set(read_json(response)["weight_map"].values())
        if not shards or not all(SHARD.fullmatch(s) and s in files for s in shards):
            raise ValueError("Unsupported or incomplete Safetensors shards.")
        files = {k: v for k, v in files.items() if not SHARD.fullmatch(k) or k in shards}
    else:
        raise ValueError("No standard Safetensors weights found.")
    with fetch(f"/{repo}/resolve/{revision}/config.json") as response:
        config = read_json(response, 1024**2)
    check_config(config)
    if any(not isinstance(f.get("size"), int) or f["size"] < 0 for f in files.values()):
        raise ValueError("Missing file sizes. Cannot check free space.")
    return files, config["model_type"]


def install_path(root, repo):
    name = repo_id(repo).replace("/", "--")
    if len(name) > 110:
        name = name[:90] + "-" + hashlib.sha256(repo.encode()).hexdigest()[:12]
    return root / "models" / name


def installed(root, repo, revision):
    target = install_path(root, repo)
    for directory in [target, target.parent / repo.split("/")[1]]:
        if not (directory / "config.json").is_file() or not any(directory.glob("*.safetensors")):
            continue
        for marker in [
            directory / ".cloudex-revision",
            directory / ".cache/huggingface/download/model.safetensors.metadata",
        ]:
            if marker.is_file() and marker.read_text(encoding="utf8").splitlines()[:1] == [
                revision
            ]:
                return directory.name
    return None


def gguf_name(name):
    """Permit safe relative Hub paths and exclude projector, adapter and draft files."""
    if not isinstance(name, str) or not name.lower().endswith(".gguf"):
        return False
    if GGUF_AUXILIARY.search(name) or re.search(r'[\x00-\x1f<>:"\\|?*]', name):
        return False
    return all(
        part
        and len(part) <= 200
        and not part.startswith(".")
        and not part.endswith((" ", "."))
        and not RESERVED.match(part)
        for part in name.split("/")
    )


def gguf_groups(siblings):
    """Index full checkpoints by the relative path of their first shard."""
    singles = {}
    groups = {}
    for file in siblings:
        name = file["rfilename"]
        if not gguf_name(name) or not isinstance(file.get("size"), int) or file["size"] < 4:
            continue
        if not (file.get("lfs") or {}).get("sha256") and not file.get("blobId"):
            continue
        match = GGUF_PART.fullmatch(name)
        if not match:
            singles[name] = [file]
            continue
        part, count = int(match[2]), int(match[3])
        if 1 <= part <= count:
            groups.setdefault((match[1], count), {})[part] = file
    for (_, count), parts in groups.items():
        if len(parts) == count:
            singles[parts[1]["rfilename"]] = [parts[i] for i in range(1, count + 1)]
    if not singles:
        raise ValueError("No complete standalone GGUF checkpoint or shard set found.")
    return singles


def gguf_cache():
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return Path(os.environ.get("HF_HUB_CACHE", home / "hub")).expanduser()


def gguf_key(name):
    return "GGUF · " + Path(name).name


def gguf_keys(root):
    """Assign the same unambiguous Studio keys for Hub results and the model catalog."""
    keys = {}
    for files in (
        (root / "models").absolute().rglob("*"),
        gguf_cache().absolute().glob("models--*/snapshots/*/**/*"),
    ):
        for path in sorted(files):
            if not gguf_name(path.name) or not path.is_file():
                continue
            part = GGUF_PART.fullmatch(path.name)
            if not part or part[2] == "00001":
                keys[path] = gguf_key(path)
    counts = Counter(keys.values())
    used = set(counts)
    for path, key in keys.items():
        if counts[key] == 1:
            continue
        # Preserve the snapshot path, even when two symlinks point to the same blob.
        digest = hashlib.sha256(os.fsencode(os.path.normcase(path))).hexdigest()[:8]
        candidate = gguf_key(f"[{digest}] {path.name}")
        number = 1
        while candidate in used:
            number += 1
            candidate = gguf_key(f"[{digest}-{number}] {path.name}")
        keys[path] = candidate
        used.add(candidate)
    return keys


def gguf_target(root, repo, revision, variant):
    key = hashlib.sha256(f"{repo}/{revision}/{variant}".encode()).hexdigest()[:20]
    return root / "models" / ("gguf-" + key)


def _gguf_matches(path, files, *, exact=False, snapshot=None):
    """Use content IDs for older snapshots and manual copies without reading giant weights."""
    tree = {}
    if snapshot and not exact:
        index = snapshot.parent.parent / "trees" / (snapshot.name + ".json")
        if index.is_file():
            with index.open("rb") as stream:
                tree = read_json(stream)["files"]
    for f in files:
        name = f["rfilename"]
        shard = path.parent / Path(name).name
        if shard.stat().st_size != f["size"]:
            return False
        with shard.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                return False
        if exact:
            continue
        info = tree.get(name, {})
        digest = info.get("lfs_sha256") or info.get("blob_id")
        if not digest and shard.is_symlink():
            blob = shard.resolve().name
            if re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", blob):
                digest = blob
        if not digest and not snapshot:
            # Files downloaded through huggingface_hub using local_dir.
            marker = shard.parent / ".cache/huggingface/download" / (shard.name + ".metadata")
            if marker.is_file():
                with marker.open(encoding="utf8") as stream:
                    stream.readline(128)
                    digest = stream.readline(128).strip()
        if not digest and f["size"] <= 1024**2:
            data = shard.read_bytes()
            digest = (
                hashlib.sha256(data)
                if f.get("lfs")
                else hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False)
            ).hexdigest()
        expected = (f.get("lfs") or {}).get("sha256") or f["blobId"]
        if digest != expected:
            return False
    return True


def local_ggufs(root, repo, revision, groups):
    """Detect complete existing copies, even when a newer commit changed only the card."""
    root = root.absolute()
    keys = gguf_keys(root)
    snapshot_dir = gguf_cache().absolute() / ("models--" + repo.replace("/", "--")) / "snapshots"
    snapshots = [snapshot_dir / revision]
    snapshots.extend(path for path in sorted(snapshot_dir.glob("*")) if path.name != revision)
    loose = {}
    for path in keys:
        if path.is_relative_to(root / "models") and not re.fullmatch(
            "gguf-[0-9a-f]{20}", path.parent.name
        ):
            loose.setdefault(path.name, []).append(path)
    found = {}
    for name, files in groups.items():
        base = Path(name).name
        target = gguf_target(root, repo, revision, name) / base
        candidates = [(target, None)] + [(p / name, p) for p in snapshots]
        candidates.extend((p, None) for p in loose.get(base, []))
        for path, snapshot in candidates:
            if path not in keys:
                continue
            try:
                exact = path == target or snapshot == snapshots[0]
                if _gguf_matches(path, files, exact=exact, snapshot=snapshot):
                    found[name] = keys[path]
                    break
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
    return found


def inspect_gguf(root, repo, revision):
    item = metadata(repo, revision)
    groups = gguf_groups(item["siblings"])
    found = local_ggufs(root, repo, revision, groups)
    variants = [
        {
            "name": name,
            "bytes": sum(f["size"] for f in files),
            "count": len(files),
            "local": found.get(name),
        }
        for name, files in groups.items()
    ]
    variants.sort(key=lambda v: (v["bytes"], v["name"]))
    return {
        "variants": variants,
        "free": shutil.disk_usage(root).free,
        "architecture": (item.get("gguf") or {}).get("architecture"),
    }


def gguf_plan(root, repo, revision, variant):
    # Re-resolve against the pinned revision. Never trust paths or sizes sent by the client.
    groups = gguf_groups(metadata(repo, revision)["siblings"])
    if variant not in groups:
        raise ValueError("Select a GGUF file or the first shard of a complete model.")
    files = groups[variant]
    if local_ggufs(root, repo, revision, {variant: files}):
        raise ValueError("This GGUF checkpoint is already installed.")
    target = gguf_target(root, repo, revision, variant)
    if target.exists():
        raise ValueError("This model directory already exists. No files were replaced.")
    return target, {f["rfilename"]: f for f in files}


def copy_file(repo, revision, directory, meta, progress):
    name = meta["rfilename"]
    path = f"/{repo}/resolve/{revision}/{quote(name)}"
    gguf = name.lower().endswith(".gguf")
    size = meta["size"]
    if meta.get("lfs"):
        digest = hashlib.sha256()
        expected = meta["lfs"]["sha256"]
    else:
        digest = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
        expected = meta["blobId"]
    count = 0
    with (directory / Path(name).name).open("xb") as out:
        # Keep the digest and the confirmed bytes when a multi-GB shard is interrupted.
        attempts = 3 if gguf else 1
        for attempt in range(attempts):
            if attempt:
                progress(0)
            with (
                fetch(path, timeout=60, offset=count) if count else fetch(path, timeout=60)
            ) as response:
                if count and (
                    response.status != 206
                    or response.headers.get("Content-Range") != f"bytes {count}-{size - 1}/{size}"
                ):
                    raise ValueError(f"Cannot safely resume {name}. Retry the download.")
                while True:
                    try:
                        chunk = response.read(512 * 1024)
                    except (ConnectionError, TimeoutError, IncompleteRead):
                        if attempt + 1 == attempts:
                            raise
                        break
                    if not chunk:
                        break
                    if (
                        gguf
                        and count < 4
                        and chunk[: 4 - count] != b"GGUF"[count : count + len(chunk)]
                    ):
                        raise ValueError(f"Invalid GGUF header in {name}.")
                    count += len(chunk)
                    if count > size:
                        raise ValueError(f"Unexpected size for {name}.")
                    digest.update(chunk)
                    out.write(chunk)
                    progress(len(chunk))
            if count == size:
                break
    if count != size or digest.hexdigest() != expected:
        raise ValueError(f"Integrity check failed for {name}. Retry the download.")


class Hub:
    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.job = {"state": "idle"}

    def status(self):
        with self.lock:
            return self.job.copy()

    def handle(self, action, args):
        if action == "search":
            result = search(args)
            for item in result["items"]:
                if item["family"] != "gguf":
                    item["local"] = installed(self.root, item["id"], item["revision"])
            return result
        if action == "status":
            return self.status()
        if action == "cancel":
            with self.lock:
                if self.job.get("id") == args.get("id"):
                    self.cancel.set()
                return self.job.copy()
        repo = repo_id(args["id"])
        revision = args["revision"]
        if not REVISION.fullmatch(revision):
            raise ValueError("Invalid revision.")
        gguf = args.get("format") == "gguf"
        if action == "inspect":
            if gguf:
                return inspect_gguf(self.root, repo, revision)
            local = installed(self.root, repo, revision)
            if local:
                return {"local": local}
            files, family = plan(repo, revision)
            return {
                "bytes": sum(f["size"] for f in files.values()),
                "count": len(files),
                "free": shutil.disk_usage(self.root).free,
                "family": family,
            }
        if action != "download":
            raise ValueError("Unknown operation")
        variant = args.get("variant") if gguf else None
        if gguf and not gguf_name(variant):
            raise ValueError("Select a valid GGUF variant.")
        with self.lock:
            if self.job["state"] == "running":
                raise ValueError("Another model is downloading.")
            self.cancel.clear()
            self.job = {
                "state": "running",
                "id": repo,
                "revision": revision,
                "received": 0,
                "total": 0,
                "file": "Checking files",
            }
            if gguf:
                self.job.update(format="gguf", variant=variant)
            threading.Thread(
                target=self.download, args=(repo, revision, variant), daemon=True
            ).start()
            return self.job.copy()

    def download(self, repo, revision, variant=None):
        try:
            if variant:
                target, files = gguf_plan(self.root, repo, revision, variant)
            else:
                target = install_path(self.root, repo)
                if target.exists() or installed(self.root, repo, revision):
                    raise ValueError("This model folder already exists. No files were replaced.")
                files, _ = plan(repo, revision)
            total = sum(f["size"] for f in files.values())
            if total + 64 * 1024**2 > shutil.disk_usage(self.root).free:
                raise ValueError("Insufficient disk space.")
            target.parent.mkdir(exist_ok=True)
            stage = self.root / "runs"
            stage.mkdir(exist_ok=True)

            def progress(delta):
                if self.cancel.is_set():
                    raise InterruptedError
                with self.lock:
                    self.job["received"] += delta

            with tempfile.TemporaryDirectory(dir=stage) as tmp:
                folder = Path(tmp) / "checkpoint"
                folder.mkdir()
                for name, meta in sorted(files.items(), key=lambda pair: pair[1]["size"]):
                    progress(0)
                    with self.lock:
                        self.job.update(total=total, file=name)
                    copy_file(repo, revision, folder, meta, progress)
                (folder / ".cloudex-revision").write_text(revision, encoding="ascii")
                progress(0)
                folder.rename(target)
            local = target.name
            if variant:
                local = gguf_keys(self.root)[target.absolute() / Path(variant).name]
            result = {"state": "complete", "local": local}
        except InterruptedError:
            result = {"state": "cancelled"}
        except Exception as exc:  # noqa: BLE001 - report worker failures, including network errors
            result = {"state": "error", "error": str(exc)[:300] or "Download failed."}
        with self.lock:
            self.job.update(result)
