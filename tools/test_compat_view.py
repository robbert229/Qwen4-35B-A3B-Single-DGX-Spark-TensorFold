#!/usr/bin/env python3
"""scripts/compat_view.py builds the folder a Qwen4 release is served from: the snapshot with tokenizer-compat/ at the top.

Checks on a fake snapshot laid out like the Hugging Face cache (files are symlinks into blobs/): tokenizer.json,
tokenizer_config.json, chat_template.jinja, vocab.json and merges.txt come from tokenizer-compat/, every other file is
linked, the links are relative (so the view resolves under another mount point), nothing in the snapshot is touched, a
finished view is reused, and a snapshot without tokenizer-compat/ or a view missing a shard is refused.

Usage: tools/test_compat_view.py        (standard library only; no GPU, no Docker, no download)
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "compat_view.py"
spec = importlib.util.spec_from_file_location("compat_view", SCRIPT)
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)

COMPAT_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt")
failures = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f": {detail}"))
    if not ok:
        failures.append(name)


def make_repo(hub: Path, compat=True) -> Path:
    """A models--Qwen--X folder with blobs and one snapshot whose files are relative links into blobs/."""
    repo = hub / "models--Qwen--Fake"
    snap = repo / "snapshots" / "abc123"
    blobs = repo / "blobs"
    blobs.mkdir(parents=True)
    files = {
        "config.json": json.dumps({"model_type": "qwen4_moe"}),
        "model.safetensors.index.json": json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors",
                                                                  "b": "model-00002-of-00002.safetensors"}}),
        "model-00001-of-00002.safetensors": "shard1",
        "model-00002-of-00002.safetensors": "shard2",
        "tiktoken.model": "tiktoken",
        "tokenizer_config.json": json.dumps({"tokenizer_class": "Qwen4Tokenizer"}),
        "generation_config.json": "{}",
    }
    if compat:
        for n in COMPAT_FILES:
            files[f"tokenizer-compat/{n}"] = f"compat {n}"
    for i, (name, body) in enumerate(sorted(files.items())):
        blob = blobs / f"blob{i}"
        blob.write_text(body)
        at = snap / name
        at.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.relpath(blob, at.parent), at)
    return snap


def run(snap: Path, view: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", str(SCRIPT), str(snap), str(view)], capture_output=True, text=True)


def listing(d: Path) -> dict:
    return {str(p.relative_to(d)): os.readlink(p) if p.is_symlink() else None for p in sorted(d.rglob("*"))}


with tempfile.TemporaryDirectory() as tmp:
    hf = Path(tmp) / "hf"
    snap = make_repo(hf / "hub")
    before = listing(snap)
    view = hf / "tensorfold-qwen4" / "compat-test"
    r = run(snap, view)
    check("the view is built", r.returncode == 0 and view.is_dir(), r.stderr.strip())
    for n in COMPAT_FILES:
        check(f"{n} comes from tokenizer-compat/", (view / n).read_text() == f"compat {n}", (view / n).read_text())
    for n in ("config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors", "tiktoken.model",
              "generation_config.json"):
        check(f"{n} is the snapshot's", (view / n).resolve() == (snap / n).resolve())
    check("tokenizer-compat/ itself is not linked", not (view / "tokenizer-compat").exists())
    links = [p for p in view.iterdir()]
    check("every entry is a relative symlink", all(p.is_symlink() and not os.path.isabs(os.readlink(p)) for p in links))
    check("the snapshot is untouched", listing(snap) == before)

    moved = Path(tmp) / "mnt"
    shutil.move(str(hf), str(moved))
    check("the view resolves under another mount point",
          (moved / "tensorfold-qwen4" / "compat-test" / "tokenizer.json").read_text() == "compat tokenizer.json")
    shutil.move(str(moved), str(hf))

    stamp = os.lstat(view / "tokenizer.json").st_mtime_ns
    r = run(snap, view)
    check("a finished view is reused", r.returncode == 0 and "already built" in r.stdout
          and os.lstat(view / "tokenizer.json").st_mtime_ns == stamp, r.stdout + r.stderr)

    (view / "model-00002-of-00002.safetensors").unlink()
    r = run(snap, view)
    check("a view missing a shard is refused", r.returncode != 0 and "shards do not resolve" in r.stderr, r.stderr)

    bare = make_repo(Path(tmp) / "bare" / "hub", compat=False)
    r = run(bare, Path(tmp) / "bare" / "view")
    check("a snapshot without tokenizer-compat/ is refused",
          r.returncode != 0 and "tokenizer-compat" in r.stderr and not (Path(tmp) / "bare" / "view").exists(), r.stderr)
    check("no temporary folder is left behind", not list((hf / "tensorfold-qwen4").glob(".compat-*")))

if failures:
    print(f"\n{len(failures)} check(s) failed")
    sys.exit(1)
print("\nall passed")
