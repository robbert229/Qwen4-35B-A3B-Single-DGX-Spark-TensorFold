#!/usr/bin/env python3
"""Build the checkpoint folder a Qwen4 release is served from: the snapshot, with its Hugging Face tokenizer at the top.

Usage: compat_view.py <snapshot> <view dir>

Qwen4 releases ship their own tokenizer (tiktoken.model and a Python encoder) at the top of the repository and keep the
Hugging Face compatible files (tokenizer.json, tokenizer_config.json, chat_template.jinja, vocab.json, merges.txt) in
tokenizer-compat/. tensorfold-native reads tokenizer.json, tokenizer_config.json and chat_template.jinja from the folder
it serves, so the view links every file of the snapshot except tokenizer-compat/ and the files it replaces, and links
tokenizer-compat's files in their place. Every file is a relative symlink, so the view works under the container's mount
of HF_CACHE; nothing in the snapshot is touched or copied. A view that already exists and checks out is reused, never
rewritten. Standard library only.
"""
import json
import os
import shutil
import sys
import tempfile

COMPAT = "tokenizer-compat"
INDEX = "model.safetensors.index.json"
NEED = ("config.json", INDEX, "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def check_view(view, snap):
    """The files the engine reads resolve, the tokenizer is the compat one, and every shard the index names is there."""
    for name in NEED:
        if not os.path.isfile(os.path.join(view, name)):
            sys.exit(f"{view}: {name} does not resolve")
    want = os.path.realpath(os.path.join(snap, COMPAT, "tokenizer.json"))
    if os.path.realpath(os.path.join(view, "tokenizer.json")) != want:
        sys.exit(f"{view}: tokenizer.json is not {COMPAT}/tokenizer.json of {snap}")
    with open(os.path.join(view, INDEX)) as f:
        shards = sorted(set(json.load(f)["weight_map"].values()))
    missing = [s for s in shards if not os.path.isfile(os.path.join(view, s))]
    if missing:
        sys.exit(f"{view}: {len(missing)} shards do not resolve, first {missing[0]}")


def build(snap, view):
    compat = os.path.join(snap, COMPAT)
    if not os.path.isfile(os.path.join(compat, "tokenizer.json")):
        sys.exit(f"{snap}: no {COMPAT}/tokenizer.json: this is not a Qwen4 release with a Hugging Face compatible tokenizer")
    if os.path.lexists(view):
        check_view(view, snap)
        print(f"view {view}: already built, tokenizer from {COMPAT}/")
        return

    replaced = sorted(n for n in os.listdir(compat) if os.path.isfile(os.path.join(compat, n)))
    os.makedirs(os.path.dirname(view), exist_ok=True)
    tmp = tempfile.mkdtemp(dir=os.path.dirname(view), prefix=".compat-")
    try:
        os.chmod(tmp, 0o755)

        def link(target, at):
            os.symlink(os.path.relpath(target, os.path.dirname(at)), at)

        for name in sorted(os.listdir(snap)):
            if name == COMPAT or name in replaced:
                continue
            link(os.path.join(snap, name), os.path.join(tmp, name))
        for name in replaced:
            link(os.path.join(compat, name), os.path.join(tmp, name))
        check_view(tmp, snap)
        os.rename(tmp, view)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"view {view}: snapshot linked, {len(replaced)} files from {COMPAT}/ ({', '.join(replaced)})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    build(*(os.path.abspath(a) for a in sys.argv[1:]))
