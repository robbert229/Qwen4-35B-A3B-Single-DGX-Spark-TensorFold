#!/usr/bin/env python3
"""Build the checkpoint folder a Qwen4 release is served from: the snapshot, with its Hugging Face tokenizer at the top
and, for ABLIT=1, a sidecar of replacement tensors grafted in.

Usage: compat_view.py <snapshot> <view dir> [<sidecar .safetensors>]

Qwen4 releases ship their own tokenizer (tiktoken.model and a Python encoder) at the top of the repository and keep the
Hugging Face compatible files (tokenizer.json, tokenizer_config.json, chat_template.jinja, vocab.json, merges.txt) in
tokenizer-compat/. tensorfold-native reads tokenizer.json, tokenizer_config.json and chat_template.jinja from the folder
it serves, so the view links every file of the snapshot except tokenizer-compat/ and the files it replaces, and links
tokenizer-compat's files in their place. Every file is a relative symlink, so the view works under the container's mount
of HF_CACHE; nothing in the snapshot is touched or copied. A view that already exists and checks out is reused, never
rewritten. Standard library only.

With a sidecar (scripts/oblit_sidecar.py's), the view also links the sidecar under its own name and writes its own
model.safetensors.index.json, the snapshot's with every name the sidecar holds pointed at it: the engine looks each tensor
up through the index, so those names are read from the sidecar and every other from the stock shards. The sidecar must
hold only names the snapshot has, each with the stock dtype and shape, a weight with its weight_scale_inv when the stock
weight has one, and its name must sort before every stock shard's.
"""
import json
import os
import shutil
import struct
import sys
import tempfile

COMPAT = "tokenizer-compat"
INDEX = "model.safetensors.index.json"
NEED = ("config.json", INDEX, "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        head = json.loads(f.read(n))
    head.pop("__metadata__", None)
    return head


def check_view(view, snap, side=None):
    """The files the engine reads resolve, the tokenizer is the compat one, every shard the index names is there, and
    with a sidecar, the index points exactly the sidecar's names at it."""
    for name in NEED:
        if not os.path.isfile(os.path.join(view, name)):
            sys.exit(f"{view}: {name} does not resolve")
    want = os.path.realpath(os.path.join(snap, COMPAT, "tokenizer.json"))
    if os.path.realpath(os.path.join(view, "tokenizer.json")) != want:
        sys.exit(f"{view}: tokenizer.json is not {COMPAT}/tokenizer.json of {snap}")
    with open(os.path.join(view, INDEX)) as f:
        wm = json.load(f)["weight_map"]
    shards = sorted(set(wm.values()))
    missing = [s for s in shards if not os.path.isfile(os.path.join(view, s))]
    if missing:
        sys.exit(f"{view}: {len(missing)} shards do not resolve, first {missing[0]}")
    rel = os.path.basename(side) if side else None
    if rel:
        if os.path.realpath(os.path.join(view, rel)) != os.path.realpath(side):
            sys.exit(f"{view}: {rel} is not {side}")
        names = set(header(side))
        wrong = sorted(k for k in names if wm.get(k) != rel) + sorted(k for k, v in wm.items() if v == rel and k not in names)
        if wrong:
            sys.exit(f"{view}: the index does not point the sidecar's names at {rel} ({len(wrong)} wrong, first {wrong[0]})")
    elif not os.path.islink(os.path.join(view, INDEX)):
        sys.exit(f"{view}: has an index of its own (a sidecar view), but no sidecar was named")


def check_sidecar(snap, side, wm):
    """The sidecar's names are the snapshot's, with the stock dtypes and shapes, weights with their scales; its name sorts first."""
    sh = header(side)
    if not sh:
        sys.exit(f"{side}: holds no tensors")
    rel = os.path.basename(side)
    unknown = sorted(k for k in sh if k not in wm)
    if unknown:
        sys.exit(f"{side}: {len(unknown)} names the snapshot does not have (first {unknown[0]})")
    stock_headers = {}
    for k in sorted(sh):
        shard = wm[k]
        stock = stock_headers.setdefault(shard, header(os.path.join(snap, shard)))[k]
        if (stock["dtype"], stock["shape"]) != (sh[k]["dtype"], sh[k]["shape"]):
            sys.exit(f"{k}: the snapshot has {stock['dtype']} {stock['shape']}, the sidecar {sh[k]['dtype']} {sh[k]['shape']}")
        pair = k[: -len("_scale_inv")] if k.endswith(".weight_scale_inv") else k + "_scale_inv" if k.endswith(".weight") else None
        if pair and pair in wm and pair not in sh:
            sys.exit(f"{side}: has {k} without {pair}: a weight and its scale come from the same place")
    if not all(rel < s for s in set(wm.values())):
        sys.exit(f"{rel} would not sort before every stock shard")
    return sorted(sh)


def build(snap, view, side=None):
    compat = os.path.join(snap, COMPAT)
    if not os.path.isfile(os.path.join(compat, "tokenizer.json")):
        sys.exit(f"{snap}: no {COMPAT}/tokenizer.json: this is not a Qwen4 release with a Hugging Face compatible tokenizer")
    if os.path.lexists(view):
        check_view(view, snap, side)
        print(f"view {view}: already built, tokenizer from {COMPAT}/" + (f", tensors of {os.path.basename(side)}" if side else ""))
        return

    with open(os.path.join(snap, INDEX)) as f:
        idx = json.load(f)
    grafted = check_sidecar(snap, side, idx["weight_map"]) if side else []
    replaced = sorted(n for n in os.listdir(compat) if os.path.isfile(os.path.join(compat, n)))
    os.makedirs(os.path.dirname(view), exist_ok=True)
    tmp = tempfile.mkdtemp(dir=os.path.dirname(view), prefix=".compat-")
    try:
        os.chmod(tmp, 0o755)

        def link(target, at):
            os.symlink(os.path.relpath(target, os.path.dirname(at)), at)

        for name in sorted(os.listdir(snap)):
            if name == COMPAT or name in replaced or (side and name == INDEX):
                continue
            link(os.path.join(snap, name), os.path.join(tmp, name))
        for name in replaced:
            link(os.path.join(compat, name), os.path.join(tmp, name))
        if side:
            rel = os.path.basename(side)
            link(side, os.path.join(tmp, rel))
            for k in grafted:
                idx["weight_map"][k] = rel
            with open(os.path.join(tmp, INDEX), "w") as f:
                json.dump(idx, f)
                f.write("\n")
        check_view(tmp, snap, side)
        os.rename(tmp, view)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"view {view}: snapshot linked, {len(replaced)} files from {COMPAT}/ ({', '.join(replaced)})"
          + (f", {len(grafted)} tensors from {os.path.basename(side)}" if side else ""))


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    build(*(os.path.abspath(a) for a in sys.argv[1:]))
