#!/usr/bin/env python3
"""scripts/oblit_sidecar.py turns a bf16 OBLITERATED-style checkpoint into a sidecar for a block-FP8 snapshot.

Checks on tiny fake checkpoints (a block-FP8 "stock" made from bf16 weights with Qwen's recipe, and a bf16 "abliterated" copy
with fused experts and a few tensors changed): the recipe is found, exactly the changed tensors land in the sidecar under the
stock names, dtypes and shapes (an expert's weight with its scale), they dequantize to the changed weights, the stock-only
tensors are reported, two runs give the same bytes, scripts/compat_view.py accepts the result, and a changed n-gram table, an
unmapped tensor or a shape that does not fit stops the build without leaving a sidecar.

Needs torch. Run it in the recipe's image (no GPU, no download):
  docker run --rm --network none -v "$PWD":/r:ro --entrypoint python tensorfold-qwen4-a3b:v1.2.7-93a2e93 -I /r/tools/test_oblit_sidecar.py
"""
import hashlib
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import torch
except ImportError:
    print("skipped: needs torch (run it in the recipe's image, see the docstring)")
    sys.exit(0)

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "oblit_sidecar.py"
spec = importlib.util.spec_from_file_location("oblit_sidecar", SCRIPT)
ob = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ob)

E, H, I, VOCAB, ROWS = 2, 256, 128, 32, 64
L = "model.language_model.layers"
ST = {torch.bfloat16: "BF16", torch.float32: "F32", torch.float8_e4m3fn: "F8_E4M3"}
fails = []


def check(ok, what, detail=""):
    print(("ok   " if ok else "FAIL ") + what + ("" if ok else f": {detail}"))
    if not ok:
        fails.append(what)


def write(path: Path, tensors: dict) -> None:
    head, blobs, off = {}, [], 0
    for name, t in tensors.items():
        b = t.contiguous().view(torch.uint8).numpy().tobytes()
        head[name] = {"dtype": ST[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    raw = json.dumps(head).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def snapshot(d: Path, shards: list) -> None:
    """shards: [{name: tensor}], written as model-0000i-of-0000n.safetensors with an index."""
    wm = {}
    for i, tensors in enumerate(shards, 1):
        fname = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        write(d / fname, tensors)
        wm.update({k: fname for k in tensors})
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    tc = d / "tokenizer-compat"
    tc.mkdir(exist_ok=True)
    for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (tc / n).write_text("{}")
    (d / "config.json").write_text("{}")


def make(tmp: Path, change_ngram=False, extra=None, odd_shape=False):
    g = torch.Generator().manual_seed(7)
    rnd = lambda *s: (torch.randn(*s, generator=g) * 0.02).to(torch.bfloat16)
    base = {}
    for layer in (0, 1):
        base[f"{L}.{layer}.mlp.experts.gate_up_proj"] = rnd(E, 2 * I, H)
        base[f"{L}.{layer}.mlp.experts.down_proj"] = rnd(E, H, I)
        base[f"{L}.{layer}.self_attn.o_proj.weight"] = rnd(H, H)
    base["lm_head.weight"] = rnd(VOCAB, H)
    base["model.visual.blocks.0.attn.qkv.weight"] = rnd(16, 16)
    for s in range(2):
        base[f"{L}.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"] = rnd(ROWS, 128)
    # the stock block-FP8 snapshot: per-expert E4M3 + scales, the table in FP8 with one scale, an MTP head of its own
    stock = {}
    for layer in (0, 1):
        gu, dn = base[f"{L}.{layer}.mlp.experts.gate_up_proj"], base[f"{L}.{layer}.mlp.experts.down_proj"]
        for e in range(E):
            for proj, w in (("gate_proj", gu[e][:I]), ("up_proj", gu[e][I:]), ("down_proj", dn[e])):
                q, s = ob.quantize(w, "scale=bf16(amax/448), q=bf16(w/scale)")
                stock[f"{L}.{layer}.mlp.experts.{e}.{proj}.weight"] = q
                stock[f"{L}.{layer}.mlp.experts.{e}.{proj}.weight_scale_inv"] = s
        stock[f"{L}.{layer}.self_attn.o_proj.weight"] = base[f"{L}.{layer}.self_attn.o_proj.weight"]
    table_scale = torch.tensor([0.0005], dtype=torch.bfloat16)
    for s in range(2):
        w = base[f"{L}.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"]
        stock[f"{L}.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"] = (w / table_scale).float().clamp(-448, 448).to(torch.float8_e4m3fn)
    stock[f"{L}.1.ple.ple_embedding.ngram_embedding.weight_scale"] = table_scale
    stock["lm_head.weight"] = base["lm_head.weight"]
    stock["model.visual.blocks.0.attn.qkv.weight"] = base["model.visual.blocks.0.attn.qkv.weight"]
    stock["mtp.fc_hidden.weight"] = rnd(H, H)
    # the abliterated copy: layer 1's expert 1 down_proj, layer 1's o_proj and 3 lm_head rows changed
    abl = {k: v.clone() for k, v in base.items()}
    abl[f"{L}.1.mlp.experts.down_proj"][1] += rnd(H, I) * 0.5
    abl[f"{L}.1.self_attn.o_proj.weight"][:4] *= 0.5
    abl["lm_head.weight"][[3, 5, 7]] = 0
    if change_ngram:
        abl[f"{L}.1.ple.ple_embedding.ngram_embedding.shard_1.weight"][0] += 0.01
    if extra:
        abl.update(extra)
    if odd_shape:
        abl[f"{L}.0.self_attn.o_proj.weight"] = rnd(H, H // 2)
    s_dir, o_dir = tmp / "hub" / "models--Qwen--Fake-FP8" / "snapshots" / "s1", tmp / "hub" / "models--X--Fake-OBL" / "snapshots" / "o1"
    keys = sorted(stock)
    snapshot(s_dir, [{k: stock[k] for k in keys[: len(keys) // 2]}, {k: stock[k] for k in keys[len(keys) // 2:]}])
    keys = sorted(abl)
    snapshot(o_dir, [{k: abl[k] for k in keys[:3]}, {k: abl[k] for k in keys[3:]}])
    return s_dir, o_dir, abl


def run(*args):
    return subprocess.run([sys.executable, "-I", str(SCRIPT), *map(str, args)], capture_output=True, text=True)


def read(path: Path) -> dict:
    data = path.read_bytes()
    (n,) = struct.unpack("<Q", data[:8])
    head = json.loads(data[8:8 + n])
    meta = head.pop("__metadata__")
    dt = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn}
    out = {k: torch.frombuffer(bytearray(data[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]]), dtype=dt[v["dtype"]]).reshape(v["shape"])
           for k, v in head.items()}
    return meta, out, n


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    s_dir, o_dir, abl = make(tmp)
    side = tmp / "tensorfold-qwen4" / "sidecars" / "ablit-test.safetensors"
    r = run(s_dir, o_dir, side)
    check(r.returncode == 0 and side.is_file(), "the sidecar is built", r.stderr.strip()[-800:])
    meta, got, n = read(side)
    want = {f"{L}.1.mlp.experts.1.down_proj.weight", f"{L}.1.mlp.experts.1.down_proj.weight_scale_inv",
            f"{L}.1.self_attn.o_proj.weight", "lm_head.weight"}
    check(set(got) == want, "exactly the changed tensors are in it", sorted(got))
    check(meta.get("expert_recipe") == "scale=bf16(amax/448), q=bf16(w/scale)", "the recipe that reproduces the stock FP8 is found", meta)
    check(meta.get("stock") == "Qwen/Fake-FP8@s1" and meta.get("source") == "X/Fake-OBL@o1", "the metadata names both snapshots", meta)
    check(n % 8 == 0, "the header is padded to 8 bytes")
    # the recipes really differ, so finding the right one is a real check
    q_alt, s_alt = ob.quantize(abl[f"{L}.0.mlp.experts.down_proj"][0], "scale=amax/448, q=w/scale")
    q_qwen, _ = ob.quantize(abl[f"{L}.0.mlp.experts.down_proj"][0], "scale=bf16(amax/448), q=bf16(w/scale)")
    check(not torch.equal(q_alt.view(torch.uint8), q_qwen.view(torch.uint8)), "the candidate recipes give different bytes")
    w = got[f"{L}.1.mlp.experts.1.down_proj.weight"].float()
    s = got[f"{L}.1.mlp.experts.1.down_proj.weight_scale_inv"]
    deq = (w.reshape(H // 128, 128, I // 128, 128) * s.reshape(H // 128, 1, I // 128, 1)).reshape(H, I)
    ref = abl[f"{L}.1.mlp.experts.down_proj"][1].float()
    check(got[f"{L}.1.mlp.experts.1.down_proj.weight"].dtype == torch.float8_e4m3fn and list(s.shape) == [2, 1],
          "the changed expert is E4M3 with a [2, 1] float32 scale, as the stock one")
    check(((deq - ref).abs().max() / ref.abs().max()).item() < 0.07, "it dequantizes to the changed weights")
    check(torch.equal(got["lm_head.weight"], abl["lm_head.weight"]), "a changed bf16 tensor is OBLITERATED's bytes")
    rep = json.loads(Path(str(side) + ".json").read_text())
    check(rep["changed"].get("experts.down_proj", {}).get("changed") == 1 and rep["changed"]["experts.down_proj"]["of"] == 4,
          "the report counts the changed experts", rep["changed"])
    check("mtp.fc_hidden.weight" in rep["stock_only"] and any("weight_scale" in k for k in rep["stock_only"]),
          "the stock-only tensors (MTP, the table's scale) are reported", rep["stock_only"])
    digest = hashlib.sha256(side.read_bytes()).hexdigest()
    side2 = side.with_name("ablit-again.safetensors")
    r = run(s_dir, o_dir, side2)
    check(r.returncode == 0 and hashlib.sha256(side2.read_bytes()).hexdigest() == digest, "two runs give the same bytes")
    r = run(s_dir, o_dir, side)
    check(r.returncode != 0 and "already exists" in r.stderr, "an existing sidecar is not overwritten")
    view = tmp / "tensorfold-qwen4" / "ablit-view"
    r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "compat_view.py"), str(s_dir), str(view), str(side)],
                       capture_output=True, text=True)
    check(r.returncode == 0, "scripts/compat_view.py grafts the sidecar", r.stderr.strip())
    check(not list(side.parent.glob(".oblit-*")), "no temporary file is left")

    for name, kw, why in (("a changed n-gram table stops the build", {"change_ngram": True}, "does not reproduce"),
                          ("an OBLITERATED tensor the stock lacks stops the build",
                           {"extra": {"model.language_model.norm.extra": torch.zeros(4, dtype=torch.bfloat16)}}, "has no such tensor"),
                          ("a shape that does not fit stops the build", {"odd_shape": True}, "the stock tensor is")):
        sub = tmp / name.replace(" ", "-")
        s_d, o_d, _ = make(sub, **kw)
        out = sub / "side" / "ablit-x.safetensors"
        r = run(s_d, o_d, out)
        check(r.returncode != 0 and why in r.stderr and not out.exists() and not list(out.parent.glob(".oblit-*")),
              name, r.stderr.strip()[-400:])

print(f"{len(fails)} failed" if fails else "all passed")
sys.exit(1 if fails else 0)
