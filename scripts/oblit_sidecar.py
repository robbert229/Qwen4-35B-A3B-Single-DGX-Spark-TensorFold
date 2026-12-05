#!/usr/bin/env python3
"""Build the sidecar ABLIT=1 grafts onto Qwen/Qwen4-35B-A3B-FP8: OBLITERATUS's changed tensors, in the FP8 release's own format.

Usage: oblit_sidecar.py <stock FP8 snapshot> <OBLITERATED snapshot> <sidecar .safetensors>

OBLITERATUS/Qwen4-35B-A3B-OBLITERATED is a whole bf16 checkpoint (~112 GB: fused 3-D experts, a bf16 n-gram table, no MTP head).
The engine serves Qwen's block-FP8 layout instead (one tensor per expert, E4M3 with a float32 weight_scale_inv per 128x128 block,
an FP8 n-gram table with one bf16 scale). So every OBLITERATED tensor is rebuilt in the stock snapshot's format and compared:
  * routed experts: each expert's gate/up/down slice of the fused tensors, quantized block by block with the recipe that
    reproduces Qwen's own FP8 bit for bit (found on the checkpoint itself, among RECIPES: for Qwen4-35B-A3B-FP8 a bf16-rounded
    amax/448 scale and a bf16 division before E4M3; if none reproduces any expert, the build stops, since rounding could not
    be told from a change);
  * the n-gram table: each shard quantized with the stock table's own scale (a shard that does not reproduce stops the build:
    the model card says embeddings are untouched, and a 20 GB table in the sidecar is not what this is for);
  * every other tensor (the same dtype in both): OBLITERATED's bytes as they are.
A rebuilt tensor equal to the stock one is left out; the others go into the sidecar under the stock names, dtypes and shapes,
an expert's weight and weight_scale_inv always together. Stock tensors OBLITERATED has no counterpart for (the MTP head, the
n-gram table's scale) stay stock. An OBLITERATED tensor the mapping does not consume, or a shape or dtype that does not match
the stock tensor's, stops the build.

Needs torch: scripts/prepare.sh runs it in the recipe's image. Reads both checkpoints once, a tensor at a time, and writes
<sidecar> and <sidecar>.json (what changed, per kind and layer), each atomically. Deterministic: the same inputs give the same
bytes, so prepare.sh checks the result against the SHA-256 pinned in scripts/config.sh.
"""
import json
import mmap
import os
import re
import struct
import sys
import tempfile
import time
import warnings

import torch

warnings.filterwarnings("ignore", message="The given buffer is not writable")
INDEX = "model.safetensors.index.json"
BLOCK = 128
E4M3_MAX = 448.0
DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "F8_E4M3": torch.float8_e4m3fn,
          "I64": torch.int64, "I32": torch.int32, "U8": torch.uint8}
FUSED = re.compile(r"^(.*\.mlp\.experts)\.(gate_up_proj|down_proj)$")
NGRAM = re.compile(r"^(.*\.ngram_embedding)\.shard_(\d+)\.weight$")
LAYER = re.compile(r"\.layers\.(\d+)\.")


class Checkpoint:
    """A snapshot's tensors through its index: name -> (path, dtype, shape, absolute byte range); each file mapped once."""

    def __init__(self, d):
        with open(os.path.join(d, INDEX)) as f:
            wm = json.load(f)["weight_map"]
        self.entries, self.maps = {}, {}
        for shard in sorted(set(wm.values())):
            path = os.path.join(d, shard)
            with open(path, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                head = json.loads(f.read(n))
            head.pop("__metadata__", None)
            for name, e in head.items():
                if wm.get(name) == shard:
                    lo, hi = e["data_offsets"]
                    self.entries[name] = (path, e["dtype"], tuple(e["shape"]), 8 + n + lo, 8 + n + hi)
        missing = sorted(set(wm) - set(self.entries))
        if missing:
            sys.exit(f"{d}: {len(missing)} names of the index are in no shard header (first {missing[0]})")

    def raw(self, name):
        path, _, _, lo, hi = self.entries[name]
        if path not in self.maps:
            f = open(path, "rb")
            self.maps[path] = (f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
        return memoryview(self.maps[path][1])[lo:hi]

    def tensor(self, name):
        _, dtype, shape, _, _ = self.entries[name]
        return torch.frombuffer(self.raw(name), dtype=DTYPES[dtype]).reshape(shape)

    def drop(self, name):
        """The tensor's pages are done with: the two checkpoints are ~170 GB of page cache on a 128 GB machine."""
        path, _, _, lo, hi = self.entries[name]
        if path in self.maps:
            try:
                os.posix_fadvise(self.maps[path][0].fileno(), lo, hi - lo, os.POSIX_FADV_DONTNEED)
            except (OSError, AttributeError):
                pass


def _blocks(w):
    """[..., n, k] -> [..., n/128, 128, k/128, 128], in w's own dtype."""
    *lead, n, k = w.shape
    if n % BLOCK or k % BLOCK:
        sys.exit(f"a {n}x{k} projection is not whole 128x128 blocks")
    return w.reshape(*lead, n // BLOCK, BLOCK, k // BLOCK, BLOCK)


def _amax(b):
    return b.float().abs().amax(dim=(-3, -1), keepdim=True)


def _bf16_scale(b):
    """Qwen's: the scale rounded to bf16 (stored as float32), w / scale divided in bf16, then E4M3 (a double rounding)."""
    s = (_amax(b) / E4M3_MAX).to(torch.bfloat16)
    return (b.to(torch.bfloat16) / s).float(), s.float()


# Candidate block-FP8 recipes, tried in this order; the first that reproduces a stock expert bit for bit is used throughout.
# Qwen/Qwen4-35B-A3B-FP8 @ 4d35041f is the first (checked on its experts against OBLITERATED's untouched layers 0-5).
RECIPES = {
    "scale=bf16(amax/448), q=bf16(w/scale)": _bf16_scale,
    "scale=amax/448, q=w/scale": lambda b: (lambda s: (b.float() / s, s))(_amax(b) / E4M3_MAX),
    "scale=amax/448, q=w*(448/amax)": lambda b: (lambda a: (b.float() * (E4M3_MAX / a), a / E4M3_MAX))(_amax(b)),
}


def quantize(w, recipe):
    """bf16 [..., n, k] -> (E4M3 [..., n, k], float32 weight_scale_inv [..., n/128, k/128])."""
    *lead, n, k = w.shape
    q, scale = RECIPES[recipe](_blocks(w))
    q = q.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).reshape(*lead, n, k)
    return q, scale.reshape(*lead, n // BLOCK, k // BLOCK).contiguous()


def as_bytes(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes()


def ranges(nums):
    """[6, 7, 8, 10] -> '6-8,10'."""
    out, nums = [], sorted(nums)
    for i, v in enumerate(nums):
        if i and v == nums[i - 1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


class Sidecar:
    """Tensors appended to a data file as they come; the header (names sorted) and the data joined at the end."""

    def __init__(self, out):
        self.out = out
        self.dir = os.path.dirname(out)
        self.data = tempfile.NamedTemporaryFile(dir=self.dir, prefix=".oblit-data-", delete=False)
        self.head, self.at = {}, 0

    def add(self, name, dtype, shape, data):
        if name in self.head:
            sys.exit(f"{name}: written twice")
        self.data.write(data)
        self.head[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [self.at, self.at + len(data)]}
        self.at += len(data)

    def finish(self, metadata):
        self.data.flush()
        self.data.close()
        raw = json.dumps({"__metadata__": metadata, **dict(sorted(self.head.items()))}, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".oblit-")
        try:
            with os.fdopen(fd, "wb") as f, open(self.data.name, "rb") as src:
                f.write(struct.pack("<Q", len(raw)) + raw)
                while chunk := src.read(1 << 26):
                    f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o644)
            os.rename(tmp, self.out)
        except BaseException:
            os.unlink(tmp)
            raise
        finally:
            os.unlink(self.data.name)

    def abort(self):
        try:
            self.data.close()
            os.unlink(self.data.name)
        except OSError:
            pass


def snapshot_label(d):
    """.../models--A--B/snapshots/<rev> -> A/B@<rev>, else the path."""
    parts = os.path.normpath(d).split(os.sep)
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        return parts[-3][len("models--"):].replace("--", "/", 1) + "@" + parts[-1]
    return d


def build(stock_dir, oblit_dir, out):
    t0 = time.time()
    stock, ob = Checkpoint(stock_dir), Checkpoint(oblit_dir)
    print(f"stock {len(stock.entries)} tensors, OBLITERATED {len(ob.entries)} tensors", flush=True)
    touched = set()  # stock names something of OBLITERATED's was compared against
    report = {}  # kind -> {"changed": n, "same": n, "layers": set}

    def note(kind, name, changed):
        r = report.setdefault(kind, {"changed": 0, "same": 0, "layers": set()})
        r["changed" if changed else "same"] += 1
        m = LAYER.search(name)
        if changed and m:
            r["layers"].add(int(m.group(1)))

    def stock_like(name, dtype, shape):
        if name not in stock.entries:
            sys.exit(f"{name}: rebuilt from OBLITERATED, but the stock FP8 snapshot has no such tensor")
        _, sd, ss, _, _ = stock.entries[name]
        if (sd, ss) != (dtype, tuple(shape)):
            sys.exit(f"{name}: rebuilt as {dtype} {list(shape)}, the stock tensor is {sd} {list(ss)}")
        touched.add(name)

    def split(prefix, kind, w):
        """A fused tensor [E, ...] -> (projection, [E, n, k]) in the stock per-expert layout."""
        if kind == "down_proj":
            return (("down_proj", w),)
        half = w.shape[1] // 2
        return (("gate_proj", w[:, :half]), ("up_proj", w[:, half:]))

    # 1. the expert recipe: the first candidate that reproduces expert 0 of some fused tensor exactly
    fused = sorted(n for n in ob.entries if FUSED.match(n))
    recipe = None
    for name in fused:
        prefix, kind = FUSED.match(name).groups()
        for proj, w in split(prefix, kind, ob.tensor(name)):
            sw = f"{prefix}.0.{proj}.weight"
            if sw not in stock.entries:
                sys.exit(f"{name}: the stock snapshot has no {sw} (not the per-expert block-FP8 layout)")
            want = (bytes(stock.raw(sw)), bytes(stock.raw(sw + "_scale_inv")))
            recipe = next((c for c in RECIPES if tuple(map(as_bytes, quantize(w[0], c))) == want), None)
            if recipe:
                print(f"expert recipe: {recipe} (reproduces {sw} bit for bit)", flush=True)
                break
        if recipe:
            break
    if recipe is None:
        sys.exit("no candidate recipe reproduces any stock FP8 expert: a change could not be told from rounding")

    os.makedirs(os.path.dirname(out), exist_ok=True)
    side = Sidecar(out)
    try:
        # 2. routed experts, a fused tensor at a time (one quantization over all its experts)
        for name in fused:
            prefix, kind = FUSED.match(name).groups()
            for proj, w in split(prefix, kind, ob.tensor(name)):
                q, s = quantize(w, recipe)
                for e in range(w.shape[0]):
                    sw, ss = f"{prefix}.{e}.{proj}.weight", f"{prefix}.{e}.{proj}.weight_scale_inv"
                    stock_like(sw, "F8_E4M3", q.shape[1:])
                    stock_like(ss, "F32", s.shape[1:])
                    qb, sb = as_bytes(q[e]), as_bytes(s[e])
                    changed = qb != stock.raw(sw) or sb != stock.raw(ss)
                    note(f"experts.{proj}", sw, changed)
                    if changed:
                        side.add(sw, "F8_E4M3", q.shape[1:], qb)
                        side.add(ss, "F32", s.shape[1:], sb)
                    stock.drop(sw)
                    stock.drop(ss)
            ob.drop(name)
            print(f"  {name} ({time.time() - t0:.0f} s)", flush=True)

        # 3. the n-gram table, shard by shard, with the stock table's one scale
        ngram = sorted(n for n in ob.entries if NGRAM.match(n) and stock.entries.get(n, ("", ""))[1] == "F8_E4M3")
        for name in ngram:
            _, _, shape, _, _ = stock.entries[name]
            scale_name = NGRAM.match(name).group(1) + ".weight_scale"
            stock_like(name, "F8_E4M3", ob.entries[name][2])
            scale = stock.tensor(scale_name).reshape(())
            w = ob.tensor(name)
            want = stock.raw(name)
            tries = ((w.to(scale.dtype) / scale).float(), w.float() / scale.float(), w.float() * (1.0 / scale.float()))
            if not any(as_bytes(v.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)) == want for v in tries):
                sys.exit(f"{name}: quantized with the stock scale it does not reproduce the stock FP8 shard"
                         " (the n-gram table changed, or its recipe is not one tried here)")
            note("ngram_embedding", name, False)
            ob.drop(name)
            stock.drop(name)

        # 4. everything else: the same name, dtype and shape in both, bytes compared
        for name in sorted(set(ob.entries) - set(fused) - set(ngram)):
            _, dtype, shape, _, _ = ob.entries[name]
            stock_like(name, dtype, shape)
            data = ob.raw(name)
            changed = data != stock.raw(name)
            note(re.sub(r"^(model\.language_model\.)?(layers\.N\.)?", "", re.sub(r"\.\d+\.", ".N.", name)), name, changed)
            if changed:
                side.add(name, dtype, shape, bytes(data))
            ob.drop(name)
            stock.drop(name)

        if not side.head:
            sys.exit("nothing differs from the stock FP8 snapshot: this is not an abliterated checkpoint")
        meta = {"format": "pt", "tensorfold.ablit": "obliteratus-fp8-graft/1", "stock": snapshot_label(stock_dir),
                "source": snapshot_label(oblit_dir), "expert_recipe": recipe, "tensors": str(len(side.head))}
        side.finish(meta)
    except BaseException:
        side.abort()
        raise

    changed = {k: {"changed": v["changed"], "of": v["changed"] + v["same"], "layers": ranges(v["layers"])}
               for k, v in sorted(report.items()) if v["changed"]}
    kept = sorted({re.sub(r"\.\d+\.", ".N.", n) for n in set(stock.entries) - touched})
    doc = {**meta, "bytes": os.path.getsize(out), "changed": changed,
           "unchanged": sorted(k for k, v in report.items() if not v["changed"]), "stock_only": kept}
    with open(out + ".json.tmp", "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    os.rename(out + ".json.tmp", out + ".json")
    for k, v in changed.items():
        print(f"  changed {k}: {v['changed']} of {v['of']}" + (f" (layers {v['layers']})" if v["layers"] else ""))
    print(f"  unchanged: {len(doc['unchanged'])} kinds; stock only, kept: {len(kept)} kinds"
          f" ({', '.join(k for k in kept if not k.startswith('model.visual'))[:300]})")
    print(f"sidecar {out}: {len(side.head)} tensors, {os.path.getsize(out) / 2**30:.2f} GiB ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    stock_dir, oblit_dir, out = (os.path.abspath(a) for a in sys.argv[1:])
    if os.path.exists(out):
        sys.exit(f"{out} already exists: remove it to rebuild")
    build(stock_dir, oblit_dir, out)
