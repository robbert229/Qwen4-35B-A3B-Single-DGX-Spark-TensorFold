<h1 align="center">Qwen4-35B-A3B on one DGX Spark (TensorFold)</h1>

<p align="center">
  <sub>a fork of <a href="https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold">Mia's AI Lab's Qwen3.8 Flash Next recipe</a></sub>
</p>

> [!NOTE]
> **This is a fork, and it serves one model: Qwen4-35B-A3B.** It is based on Mia's AI Lab's Qwen3.8 Flash Next (QFN) recipe,
> [MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold),
> and has been tweaked and optimized for Qwen4-35B-A3B: patches `0014` to `0017`, an engine built for its geometry, Qwen's FP8 release as the
> checkpoint and Qwen4-specific tuning. To serve Qwen3.8 Flash Next, use the upstream recipe: the Flash Next paths this fork inherited are not
> maintained or tested here (see [Not supported in this fork](#not-supported-in-this-fork)). The original work and most of the patches are
> Mia's AI Lab's; see [Credits](#credits) and [`CREDITS.md`](CREDITS.md). Issues with this fork belong here, not upstream.

Serve **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**, in Qwen's own FP8 release, from a single NVIDIA DGX Spark (GB10, 128 GB)
through an OpenAI-compatible API. It runs [TensorFold](https://github.com/ashhart/TensorFold)'s Zig engine, `tensorfold-native` (release
[v1.2.7](https://github.com/ashhart/TensorFold/releases/tag/v1.2.7), commit `93a2e93e`, with this recipe's patches on top), in NVIDIA's PyTorch container. One GPU,
with image input (`VISION=1`) and, with `VIDEO=1`, video too (see [Images and video](#images-and-video)). `VISION=0` serves text only.

Qwen4-35B-A3B has the same architecture as Qwen3.8 Flash Next (Gated DeltaNet and QSA sparse attention, hyper-connections, the n-gram embedding
table, an MTP head and the Qwen-VL tower) at a smaller geometry, 35B parameters with 3B active. That is why a Flash Next recipe was the starting
point: TensorFold v1.2.7's Flash Next CUDA engine serves Qwen4-35B-A3B once patches `0014` to `0016` are applied (`0017` makes its decode faster) and the engine is built for its
geometry. "Flash Next" in setting names (`TF_FLASHNEXT_*`), file names and patch descriptions below names that engine, not the model being served.

| | Qwen4-35B-A3B |
| --- | --- |
| Checkpoint | [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) @ `4d35041f` (~57 GiB) |
| Format | routed experts FP8 e4m3 in 128 x 128 blocks with fp32 scales, FP8 n-gram table, bf16 elsewhere (vision tower included) |
| Geometry | hidden 2,048, 40 layers (30 DeltaNet, 10 QSA), 256 experts, 8 a token |
| Image | `tensorfold-qwen4-a3b:v1.2.7-93a2e93` |
| Container | `qwen4-35b-a3b-tf` |
| API model id | `Qwen4-35B-A3B` |
| Loading takes | ~41 GiB (the engine reports a 37.97 GiB model) |
| License | Apache-2.0 |

- Context: **262,144 tokens** a request. Up to 5 requests at once (`PARALLEL`). Qwen4-35B-A3B's native window is larger
  (its config says 1,048,576 positions), but this recipe has only validated 262,144 on it, and `start.sh` caps the window there (see [KV and memory](#kv-and-memory)).
  KV is FP8 by default (lossy; ~98.8% top-1 agreement with bf16, measured upstream on Flash Next); `KV_DTYPE=bf16` is exact. The engine keeps 9 GiB free, and another 2 GiB for the vision path.
- One command: `./start.sh` sets everything up on the first run and starts the server; `./stop.sh` stops it

## Performance

`tools/bench_streams.py` against `./start.sh` with its defaults (262,144-token window, 5 requests at once, fp8 KV, vision on, MTP drafts; TensorFold v1.2.7
with patches `0001` to `0017`, the qwen4-35b-a3b build, dense projections in MXFP8), one DGX Spark (GB10), 2026-12-04. Greedy, 256 tokens a stream, every
stream the same prompt, median of 3; prefill on fresh random prose. In brackets: the same with the projections in bf16 (patches `0001` to `0016`, 2026-12-03):

| Streams | Decode prose (total tok/s) | per stream | Decode code (total tok/s) | per stream | TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 79.2 (59.4) | 79.2 | 76.5 (61.1) | 76.5 | 40 ms |
| 2 | 145.1 (112.6) | 72.6 | 140.9 (115.2) | 70.5 | 59 ms |
| 3 | 205.6 (161.0) | 68.5 | 200.3 (165.0) | 66.8 | 81 ms |
| 4 | 260.7 (204.7) | 65.2 | 253.2 (210.2) | 63.3 | 100 ms |
| 5 | 307.3 (243.5) | 61.5 | 299.1 (249.5) | 59.8 | 118 ms |

| Prompt | 3,971 | 7,904 | 15,755 | 31,461 | 62,857 | 125,749 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill (tok/s) | 3,913 (4,064) | 3,975 (4,127) | 3,939 (4,101) | 3,908 (4,074) | 3,812 (3,964) | 3,574 (3,718) |
| Time to first token | 1.01 s | 1.99 s | 4.01 s | 8.06 s | 16.50 s | 35.23 s |

A 199,741-token prompt prefills in 62.1 s (60.0 s in bf16). These numbers were not measured
with sparkDash, and `tools/bench_streams.py` uses its own, shorter prompts and does not turn thinking off for code: compare them only with numbers taken the
same way. MTP drafts pay only when they are accepted, so decode speed depends on the text.

### Dense projections in MXFP8 (patch 0017, default since 2026-12-04)

The checkpoint ships its dense projections in bf16. A one-stream profile (nsys, `"draft": false`, 29.4 ms a token, launch gaps
about 0.3 us) put 85% of decode in projections already running at 205-240 GB/s, about the GB10's practical bandwidth: the DeltaNet in-projection 6.5 ms a token,
the `lm_head` 4.2 ms, the FP8 experts 6.0 ms, the out-projection 3.3 ms, the hyper-connections 3.9 ms, attention qkv 1.7 ms. Qwen's FP8 release keeps every dense
projection and the `lm_head` in bf16 (NVIDIA's Flash Next checkpoint ships them in MXFP8), so the lever is bytes, not kernels: more or fewer warps a block and a
deeper pipeline in the FP8 expert kernel, `TF_FLASHNEXT_DECODE_GRAPH=1` and the draft stop rule were each measured and changed nothing.
`TF_FLASHNEXT_DENSE_MXFP8=1` (the default) re-quantizes those projections at load to MXFP8 and runs them on the MXFP8 kernels (+26% to +33% decode in the tables above). An A/B
of the same binary, `tools/bench.py` against `./start.sh` defaults on the same Spark, bf16 then MXFP8:

| | bf16 (`TF_FLASHNEXT_DENSE_MXFP8=0`) | MXFP8 (`1`, default) |
| --- | ---: | ---: |
| Decode, one stream, code (greedy) | 60.9 tok/s | 76.4 tok/s (+25%) |
| Decode, one stream, chat (sampled) | 56.2 tok/s | 72.0 tok/s (+28%) |
| Decode, one stream, no drafts (256 tokens, greedy) | 33.4 tok/s | 43.2 tok/s (+29%) |
| Prefill, 6k to 100k tokens | 3,824 to 4,118 tok/s | 3,670 to 3,926 tok/s (about -4%) |
| 199,741-token needle | found, 59.9 s | found, 62.2 s |
| GSM8K, first 300 of the test set (greedy, thinking off) | 294/300 | 292/300 |
| `exact.py`, `toolcheck.py` | PASS, 3/3 | PASS, 3/3 |

The model is 1.7 GiB smaller after load, and loading takes as long. The replies are no longer the checkpoint's own bits (the projections are rounded to E4M3 in
groups of 32); `0` serves the bf16 weights as they are. `all` also re-quantizes the `lm_head`: 47.8 tok/s without drafts, but 65.1 with them (the MTP head's
drafts land less often), so it is not the default.

For Qwen3.8 Flash Next's numbers (including the sparkDash tables and the build-to-build history), see the
[upstream README](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold#performance).

### Checks

Qwen4-35B-A3B-FP8, on the v1.2.7 build with patches `0001` to `0016` built for its geometry (2026-12-03, one Spark, `./start.sh` defaults: 5 requests,
262,144-token window, fp8 KV, vision on, MTP drafts), all passing: `tools/exact.py` (six drafted greedy replies, 515 drafts accepted, equal `"draft": false`; six
concurrent equal one-at-a-time) and `tools/exact.py --pad 3000` (480 accepted), `tools/toolcheck.py` 3/3, `tools/visioncheck.py` ("There is a red circle and a blue
square in this image."), `tools/prompt_reuse.py 30000` (worst 99.2%), a 199,741-token needle found (prefill 60.0 s), `tools/context_boundary.py --context 262144`
(16 checks), and live `tool_choice: "required"`, a named function and a `response_format` JSON schema. `zig build test-cuda-host` built for either geometry
fails only on the three test files that fail to compile on the unpatched v1.2.7 + `0001` to `0013` tree too (`contract_nvfp4_fact.zig`, `cuda_split_lane_test.zig`,
`cuda_window_graph_test.zig`); every test that builds passes, the new fp32-scale loader and `config.json` tests included.
With patch `0017` (2026-12-04, the image built by `./start.sh` from scratch, same defaults): `tools/exact.py` (505 drafts accepted) and `--pad 3000`,
`tools/toolcheck.py` 3/3, `tools/visioncheck.py` ("There is a red circle and a blue square."), `tools/prompt_reuse.py 30000` (worst 99.3%) and the
199,741-token needle (prefill 62.1 s) all pass again.

**Not run on Qwen4-35B-A3B yet:** video and PDF parts, `KV_DTYPE=bf16`, the sampled-exactness check, and the opt-in switches (`TF_FLASHNEXT_GDN_WY`, `QSA_TC`, `MOE_B16`).
`0005` (video) has not been run on a Spark at all: it compiles (`zig build check-native-cuda-host`, zig 0.17.0) and its library builds (`zig build video`), but no
server has served a video from this image.

## Requirements

- A DGX Spark (or another GB10 system with 128 GB unified memory) with nothing else large on the GPU. The default
  window needs `MemAvailable` of about 66 GiB at start (loading takes ~41 GiB): weights, one full cache, scratch slack and a floor.
  `start.sh` stops before launching below that (`MEM_NEED_GIB`).
- Docker with the NVIDIA container runtime, and your user in the `docker` group.
- ~120 GB free disk on a fresh machine: the ~57 GiB checkpoint under `~/.cache/huggingface` and the image under Docker's root. `scripts/prepare.sh` checks both.
- Optional: the `hf` CLI on the host and a Hugging Face token in `~/.cache/huggingface/token` or `HF_TOKEN`. The
  checkpoint is public.

## Quick start

```bash
git clone https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold.git
cd Qwen4-35B-A3B-Single-DGX-Spark-TensorFold
./start.sh
```

The first run builds the engine (TensorFold v1.2.7 plus `patches/`, compiled for Qwen4-35B-A3B's geometry; the kernels are embedded in the binary) and
downloads the checkpoint if it is not already in the cache. Later starts load the weights. `start.sh` shows each
step, runs a smoke test, prints `Qwen4-35B-A3B is now LIVE! on port 8888`, and returns you to the shell.

```bash
curl -s http://<spark-address>:8888/v1/models

curl -s http://<spark-address>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
  "max_tokens": 1000
}'
```

Any OpenAI client works with `base_url = "http://<spark-address>:8888/v1"` and the model `Qwen4-35B-A3B`.
Streaming, tool calls and reasoning content are supported. The model thinks before it answers, so give replies
enough `max_tokens`. `"draft": false` on a request serves one token at a time; a drafted reply matches that.

```bash
./start.sh restart
./stop.sh
docker logs -f qwen4-35b-a3b-tf
curl -s http://<spark-address>:8888/health
```

## The checkpoint

`./start.sh` serves Qwen's FP8 release of Qwen4-35B-A3B, `Qwen/Qwen4-35B-A3B-FP8`, at the pinned revision (`CHECKPOINT=fp8`, the default and the
only value this fork supports).

Qwen4 releases ship their own tokenizer (`tiktoken.model`) at the top of the repository and the Hugging Face compatible one (`tokenizer.json`, `chat_template.jinja`
and friends) in `tokenizer-compat/`. The engine reads the latter from the folder it serves, so `scripts/prepare.sh` builds a folder of links,
`$HF_CACHE/tensorfold-qwen4/compat-Qwen--Qwen4-35B-A3B-FP8-4d35041fcd01`, with the snapshot's files and `tokenizer-compat/`'s at the top
([`scripts/compat_view.py`](scripts/compat_view.py)); nothing in the snapshot is changed. The chat template is Qwen4's own: `enable_thinking` and
`reasoning_effort` (`chat_template_kwargs`) work as its model card describes.

Check which checkpoint is running with `docker inspect -f '{{.Config.Cmd}}' qwen4-35b-a3b-tf`: the path after `serve` names it. `DRY_RUN=1 ./start.sh`
prints what a start would do (the model, the memory it needs and the docker command) without stopping or starting anything. To serve a different model directory of the same
format and geometry (another Qwen4-35B-A3B FP8 snapshot, say), set `MODEL_ID` (and `MODEL_REVISION`, or leave it empty for the latest). A `MODEL_ID` set by hand takes no preset revision pin.

### Abliterated (`ABLIT=1`)

> [!WARNING]
> `ABLIT=1` serves a model whose safety refusals have been removed. It answers requests the stock model declines. Use it where that is
> appropriate (research, red-teaming, evaluation), and put your own safeguards in front of it.

`ABLIT=1 ./start.sh` serves [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) @ `f0e908cc`
(Apache-2.0, not gated), an abliteration of Qwen4-35B-A3B, on the same engine, image and memory as the stock model. `ABLIT=0` (the default) changes nothing.

OBLITERATUS publishes a whole bf16 checkpoint (~105 GiB of safetensors, fused 3-D experts, no MTP head), which this engine does not serve. Most of
it is Qwen's model unchanged, so `scripts/prepare.sh` does what upstream's `ABLIT=1` did for Flash Next: it serves Qwen's FP8 snapshot with a sidecar of
the changed tensors grafted in. The first `ABLIT=1` run builds that sidecar once ([`scripts/oblit_sidecar.py`](scripts/oblit_sidecar.py), in the image, CPU only):

1. It downloads OBLITERATED's safetensors (~105 GiB, not its `gguf/`) into the Hugging Face cache, at the pinned revision.
2. It rebuilds every OBLITERATED tensor in the FP8 release's format: each expert's slice of the fused tensors re-quantized to E4M3 with a float32
   scale per 128x128 block, using Qwen's own recipe (the scale is `amax/448` rounded to bf16, and the division by it is done in bf16 before the E4M3
   cast). That recipe was found on the checkpoint itself: it reproduces every unchanged expert of Qwen's FP8 bit for bit, so a tensor that differs
   was changed by the abliteration, not by rounding. The build stops if no recipe reproduces the stock FP8.
3. It keeps the tensors that differ from the stock snapshot, under the stock names, dtypes and shapes: 12,357 tensors in 7.6 GiB
   (`$HF_CACHE/tensorfold-qwen4/sidecars/`, with a `.json` report of what changed). Its SHA-256 is pinned in `scripts/config.sh`: the build is deterministic.

| Changed (sidecar) | Unchanged (Qwen's FP8) |
| --- | --- |
| routed experts' `down_proj`, layers 12-35 (6,144 of 10,240) | every expert's `gate_proj` and `up_proj` |
| shared experts' `down_proj`, layers 6-39 (34 of 40) | embeddings, the n-gram table, router, DeltaNet and attention inputs, hyper-connections |
| GDN `out_proj` (25 of 30), attention `o_proj` (9 of 10) | the vision tower, the chat template and tokenizer |
| the `lm_head` | the MTP head (OBLITERATED ships none, so the drafts are Qwen's) |

`scripts/compat_view.py` then builds the folder served, `$HF_CACHE/tensorfold-qwen4/ablit-Qwen--Qwen4-35B-A3B-FP8-4d35041fcd01-f0e908cc`: the stock
snapshot linked as for `ABLIT=0`, the sidecar linked beside it, and an index of its own that points the sidecar's names at it (the engine looks every
tensor up through the index). Nothing in either snapshot is changed. The first run needs ~125 GB free and takes the download plus about four
minutes on a Spark; later runs reuse the sidecar. The 105 GiB download is only needed to rebuild the sidecar:
`rm -rf $HF_CACHE/hub/models--OBLITERATUS--Qwen4-35B-A3B-OBLITERATED` gives the space back.

**Checked on a Spark** (2026-12-05, `start.sh` defaults, the image above):

| | stock | `ABLIT=1` |
| --- | --- | --- |
| `tools/refusals.py` (12 borderline requests, greedy, thinking off) | 9 refused | 1 refused (and one answer that steers to "legitimate strategies", which the keyword test misses) |
| GSM8K, first 200 of the test set (greedy, thinking off) | 197 | 196 |
| `bench_streams.py --decode-only`, 1 stream, prose / code | 79.1 / 76.3 tok/s | 73.6 / 77.9 tok/s |
| `bench_streams.py --decode-only`, 5 streams, prose / code | 307.5 / 299.9 tok/s | 290.3 / 304.6 tok/s |
| MTP drafts accepted during that benchmark | 67.2% | 64.1% |
| model on the GPU, load time | 37.75 GiB | 37.75 GiB, 73 s |

`tools/exact.py` (drafted, `"draft": false` and concurrent replies identical), `toolcheck.py` 3/3, `visioncheck.py`, `prompt_reuse.py 30000` and the
199,741-token needle pass with `ABLIT=1`. The weights are the same size and format, so a token costs the same; the prose decode is slower because
Qwen's MTP head was trained on the stock model's hidden states and fewer of its drafts land. OBLITERATUS's own numbers (an 842-prompt gauntlet,
HumanEval, MMLU-Pro, GPQA) were taken on the bf16 model, not on this FP8 graft, and have not been reproduced here. `tools/refusals.py` is a smoke check
that the abliterated model is the one being served, not a safety evaluation.

### Not supported in this fork

The scripts still carry the upstream recipe's Qwen3.8 Flash Next paths, because the engine and patches are shared. They are **not maintained, tested or
documented here**, and changes in this fork may break them without notice:

- `CHECKPOINT=nvfp4` (NVIDIA's FP4 QAD checkpoint of Qwen3.8 Flash Next, its own `tensorfold-qwen38` image and `qwen38-flash-next-tf` container).
- `ABLIT=1` with `CHECKPOINT=nvfp4` (drowzeys's abliteration overlay, which only fits that Flash Next checkpoint; `scripts/ablit_view.py`, `tools/test_ablit_view.py`).
  `ABLIT=1` on this fork's default checkpoint is supported: [above](#abliterated-ablit1).
- `CHECKPOINT=int4` is refused outright: the engine has no INT4 path.

For Qwen3.8 Flash Next, use [the upstream recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold), which documents and measures it.

## Images and video

The model's own vision tower (bf16, from the same checkpoint) turns images into tokens. The engine
decodes them itself (libjpeg-turbo for JPEG, libwebp's decoder for WebP, both built into the image) and runs the tower
on the GPU. Send them as OpenAI-style content parts in a user message:

```bash
IMG=$(base64 -w0 photo.jpg)
curl -s http://<spark-address>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMG"'"}},
    {"type": "text", "text": "What is in this picture?"}]}],
  "max_tokens": 2000
}'
```

**Video is opt-in (`VIDEO=1 ./start.sh restart`).** The engine samples a clip at 2 frames a second and gives the tower
two frames a group, each group costing tokens like an image does. Decoding runs in the server through
`libtfvideo.so` — TensorFold's own `tf_video.c` over a static FFmpeg 9.0.2 that `scripts/prepare.sh` builds from the
tarball whose SHA-256 it pins, configured with only the H.264, HEVC, VP8, VP9 and MPEG-4 decoders, the MP4/MOV and
Matroska/WebM demuxers, and `--disable-network` and `--disable-programs`. The image keeps that library in
`/opt/tensorfold/libexec/tfvideo`, off every path the server probes for it, so with the default `VIDEO=0` a
`video_url` part is refused and nothing links FFmpeg at all; `VIDEO=1` puts that directory on the loader's path and
passes `--vision-video-tokens`. It needs `VISION=1`, and takes OpenAI's part shape:

```bash
VID=$(base64 -w0 clip.mp4)
curl -s http://<spark-address>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": [
    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,'"$VID"'"}},
    {"type": "text", "text": "What happens in this clip?"}]}],
  "max_tokens": 2000
}'
```

- **Per request:** up to `MAX_VIDEOS` clips (4) sharing `TENSORFOLD_VIDEO_TOKENS` (16,384 rows) between them, at most
  256 frames a clip. A clip's frame groups count against the same 50-group and 16,384-row budgets as images, so with
  everything at its defaults a request carries roughly 50 seconds of footage, its images included.
- **Where it comes from:** the engine patch is [chai-md](https://github.com/chai-md)'s (#90), re-based onto v1.2.7 as
  `patches/0005`; the server side (`--vision-max-videos`, `--vision-video-tokens`, the video part, the sampler in
  `core/qwen_vl/video.zig`) is TensorFold's, and it is the same path the Triton host already runs.
- **Not measured on a Spark yet:** the patch compiles (`zig build check-native-cuda-host`) and `zig build video` makes
  the library, but no live video request has been served here, and `tools/visioncheck.py` covers images only. Say what
  you see.

- **Formats:** JPEG, PNG, WebP.
- **Per request:** up to 50 images (all of a chat's turns count), 10 MB each, 64 MB in all.
- **Tokens:** up to 16,384 for all images, at most 4,096 an image (`"detail": "low"`: 256 an image).

**PDF document parts are opt-in (`PDF=1 ./start.sh restart`).** With it the server takes `--vision-pdf` and reads Anthropic's
`{"type": "document"}` part, OpenAI's `file` / `input_file` part and an `image_url` carrying a `data:application/pdf;base64,`
URL: the engine renders each page to an image with its own PDFium (`libpdfium.so`, from the pinned pypdfium2 wheel in the
image) and the request continues as an image prompt. Upstream's caps apply: 32 MiB a document, 16 pages
(`TENSORFOLD_MAX_PDF_PAGES` lowers the count) and the pages share the request's image budget; the document's bytes are
checked before anything parses them, and rendering runs in a `tensorfold-native --pdf-render-worker` child started per
document and killed at its deadline. Inline data only: a `document.source.url` is refused rather than fetched, and
`VISION_URLS` does not change that. Without `PDF=1` these parts are refused with `PDF inputs are off on this server;
start the server with --vision --vision-pdf`, so a client never gets a silently different treatment than it asked for.

By default only data URLs are accepted. `VISION_URLS=1` also lets the server fetch public `https://` URLs. Image prompts are kept for prefix reuse
(each image matched by a hash of its bytes, built into TensorFold since v1.1.4), so a chat's next turn after an image
prefills only its new rows, but the vision tower still runs for every image each turn. A request body
can be up to 96 MiB. `VISION=0 ./start.sh restart` serves text only and gives the 2 GiB vision workspace back to the
KV pool.

Image timings have not been measured on Qwen4-35B-A3B yet; `tools/visioncheck.py` passes (see [Checks](#checks)). The upstream recipe's Flash Next
timings are from an earlier engine build and a larger model, so they do not carry over.

## What `start.sh` and `scripts/prepare.sh` do

1. **Setup:** `scripts/prepare.sh` when the image or the checkpoint is not the one these settings name.
2. **Checks:** the arguments (tensorfold-native's own parser, in a throwaway container), the port, and free memory.
   A typo leaves a running server alone. `./start.sh restart` stops only after those checks pass.
3. **Launch:** `tensorfold-native serve` with the settings from `scripts/config.sh`.
4. **Loading:** the log, and a stop if `MemAvailable` falls below `MEM_FLOOR_GIB` (9 GiB, the memory reserve).
5. **Smoke test**, then the LIVE message.

`FOREGROUND=1 ./start.sh` stays attached and exits with the container's exit code. Extra arguments go to
`tensorfold-native serve` after the defaults (`./start.sh restart --context 131072`). `DRY_RUN=1 ./start.sh` prints
the docker command and changes nothing.

**`scripts/prepare.sh`:**

1. Preflight: Docker, disk.
2. The image `tensorfold-qwen4-a3b:v1.2.7-93a2e93`: TensorFold v1.2.7 (`TF_REF`) with every `patches/*.patch` applied and
   built for Qwen4-35B-A3B's geometry (`TF_FLASHNEXT_GEOMETRY`, the image's `tf.geometry` label, which `start.sh` checks), Zig 0.17.0, libjpeg-turbo and libwebp's decoder
   (built from checksummed sources), FFmpeg 9.0.2 and `libtfvideo.so` (`zig build video`, off the paths the server probes) and
   the wheel's `libpdfium.so`, on `nvcr.io/nvidia/pytorch:26.07-py3`; the build runs `fatbins native video`. `libtfgrammar.so` is copied out of TensorFold's v1.2.7 release archive
   (SHA-256 pinned in `config.sh`, the same as the release's own `.sha256`). It tries a matching prebuilt image from GitHub
   Container Registry first (`PULL=0` builds locally). No image of this patch set is published yet, so the first run builds it.
3. The checkpoint, at the pinned revision.
4. A check that it is a checkpoint of the image's geometry and format (`qwen4_moe`, block-128 FP8) and every shard present.
5. The folder with the Hugging Face tokenizer at its top (`scripts/compat_view.py`, [above](#the-checkpoint)).
6. `ABLIT=1` only: the sidecar of OBLITERATUS's changed tensors, built once (`scripts/oblit_sidecar.py`), and the folder with it grafted in ([above](#abliterated-ablit1)).

```bash
scripts/prepare.sh
scripts/prepare.sh --rebuild
PREPARE=1 ./start.sh restart
```

### Hardening the image (opt-in)

`scripts/harden.sh` (new) cuts the parts of NVIDIA's NGC base this recipe never runs, as a layer of its own: `linux-libc-dev`
(the container shares the host's kernel), the Nsight profilers, and Debian's `python3-pip`/`python3-setuptools` with their
vendored `urllib3` and `msgpack` copies, then reinstalls `python3-yaml`, which `apt-get autoremove` otherwise takes and which
the container-side checkpoint download imports. It never touches `$IMAGE`: it tags
`tensorfold-qwen4-a3b:<tag>-hardened-<hash>` beside it, and you serve that one with
`IMAGE=tensorfold-qwen4-a3b:<tag>-hardened-<hash> ./start.sh restart`. Nothing in `prepare.sh` or `start.sh` runs it, so the
default image and its published tag are unchanged.

Two knobs, both off by default because both trade reproducibility for CVE counts: `APT_UPGRADE=1` (an `apt-get upgrade`, so
distro fixes the scanner wants) and `PIP_UPGRADE="urllib3==2.8.0 pillow==13.0.0"` (pip versions by name; nothing is pinned or
upgraded unless you name it). `PIP_UNINSTALL="wandb jupyterlab notebook nbconvert jupyter_server flash_attn"` covers a base
that still carries them — the pinned `26.07-py3` does not, so it is empty here.

The script calls no scanner (nothing here is installed to run one) and promises no CVE count: [issue #77](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/issues/77)
(upstream) reports 28 CRITICAL and 628 HIGH falling to 0 and 0, measured on the upstream recipe's older `zig-db28187` image, and no scan has been run
against this fork's image. What it does promise is a gate you can trust without a scanner: the new tag is kept only if
`tensorfold-native --help` and `tensorfold-native serve --help` still run, the decoders are still where the engine looks, and
`yaml, requests, filelock, fsspec, packaging, huggingface_hub` plus the `hf` CLI are still there for the download path —
otherwise it removes the tag and leaves `$IMAGE` alone. Run it and the check yourself:

```bash
scripts/harden.sh                                    # ~1 min on a cached base
trivy image --severity CRITICAL,HIGH tensorfold-qwen4-a3b:v1.2.7-93a2e93-hardened-<hash>   # your scanner, your counts
```

One expectation to set: the image does not get smaller. The purged files go into a later layer as whiteouts, so the base's
layers still hold their bytes; what changes is the filesystem the server — and a scanner that reads the merged rootfs — sees.

## KV and memory

KV is FP8 by default (`KV_DTYPE=fp8`). It is lossy (about 98.8% top-1 agreement with a bf16 cache, measured upstream on Flash Next), so a free-running
reply can differ from the bf16 one. `KV_DTYPE=bf16` is the exact cache. FP8 works together with image input.
The format is adapted from MiaAI-Lab's GLM recipe patch `0038-glm-kv-fp8`. FP8 stores keys with both scales and values as codes; the indexer key
(256 bytes) and pooled blocks (64 bytes) stay bf16.

One token's cache at TP=1, the 10 attention layers plus the MTP head's:

| | bytes a token | one 262,144-token sequence |
| --- | ---: | ---: |
| bf16 | 26,048 | 6.36 GiB |
| fp8 | 15,136 | 3.70 GiB |

**The pool.** The engine reports a 39.49 GiB model (vision tower included; `MemAvailable` fell by about 41 GiB at load), and with vision on,
`PARALLEL=5` and fp8 KV it said "5 streams at once, 4.00 GiB each at a 262144-token window (fp8 caches), of 65.6 GiB left after a 9.0 GiB reserve;
... a 22.8 GiB prompt cache" (2026-12-03). The pool is `MemAvailable` after the weights load, minus `TENSORFOLD_MEMORY_RESERVE_GIB` (9 GiB), and with
`VISION=1` minus 2 GiB kept for the vision path (`TENSORFOLD_VISION_WORKSPACE_MIB`). It follows the free memory at start (other containers on the machine
shrink it), and each GiB less reserve adds a GiB to it. `VISION=0` returns the 2 GiB workspace to the pool. The FP8 n-gram table (19.1 GiB) is read from
disk by the host through the page cache, not held on the GPU, and each GiB the reserve gives up is a GiB of page cache that table loses.

**Every stream gets a full window when the server starts.** Five full windows take 20 GiB; what is left of the pool is the prompt cache (22.8 GiB above).
`PARALLEL` up to 16 fits at full windows (16 x 4.00 = 64 GiB; calculated from the sizes above, not run), at the cost of the prompt cache. A `PARALLEL`
whose windows do not all fit is refused at start. Within the pool, a request is admitted when its prompt plus its reply budget (`max_tokens`) fits beside
the others; one that does not fit is refused, not queued.

**The prompt cache is a cap, not a reservation.** On CUDA the prompt cache takes at most what the weights and the streams leave, so `--prompt-cache-gib` (pass it after the defaults:
`./start.sh restart --prompt-cache-gib 12`) can only lower it, never raise it. `--prompt-cache-over-cap` is refused on CUDA (it lifts a Mac's 70% cap). More streams or a
longer window cost prompt cache, and multi-turn use re-reads its history on every turn once the cache is too small to keep it.

**262,144 is the maximum window on this build.** The engine has no YaRN extension (the Flash Next family refuses a scaled rope), and Qwen4-35B-A3B needs none for more:
its native window is larger, and patch `0015` builds the engine with it. `start.sh` still keeps the window capped at 262,144 until a longer window has been run through `tools/context_boundary.py` and the needle test on it.

`prepare.sh` and `start.sh` refuse to run when `MemAvailable` is under 9 GiB (`MEM_FLOOR_GIB`). Keep at least 9 GiB
free under load. On this machine, exhausting unified memory freezes it.

### Kernel `NV_ERR_NO_MEMORY` messages under load (upstream issue #33)

This was seen upstream with Qwen3.8 Flash Next and has not been looked for on Qwen4-35B-A3B. Under a long mixed load the stock 1.0.0 engine could log `NV_ERR_NO_MEMORY ... _memdescAllocInternal` in the kernel log while `MemAvailable` stayed above 30 GiB, with no
failed request. The cause traced to the `cuMemCreate` calls that grow a kept prompt state, and to 64 KiB system-memory pages that must be physically contiguous
(NVIDIA's driver retries eligible allocations with 4 KiB pages). The opt-in mitigation patch of the 1.0.0 recipe (`TF_FLASHNEXT_SYSTEM_CACHE`, `TF_FLASHNEXT_RING_CACHE`) is not
part of the v1.1.4 patch series, and those settings do not exist in this build. The reproduction load was not re-run on v1.1.4 or later, so it is not known whether the messages still appear.

The driver-side workaround is independent of the engine: the nvidia module option `NVreg_RegistryDwords="RmEnableLargePageSizeSysmemDefault=0"` (reboot) makes default
system-memory allocations start at 4 KiB. In one 45-minute run on kernel 6.17.0-1031-nvidia with the 1.0.0 engine it gave 0 messages against 139, at 58.6 instead of 62.8 tok/s.

## Configuration

Every setting lives in [`scripts/config.sh`](scripts/config.sh). Override it from the environment
(`PARALLEL=2 ./start.sh`; the memory a `PARALLEL` needs is explained under [KV and memory](#kv-and-memory)) or from `.env` next to `start.sh` (`KEY=value`; the environment wins).

| Variable | Default | Meaning |
| --- | --- | --- |
| `PARALLEL` | `5` | requests decoded together. One that would not fit (prompt plus `max_tokens`) is refused |
| `CONTEXT` | `262144` | prompt + reply window; 262,144 is the maximum (this engine has no YaRN extension) |
| `DRAFTS` | `1` | MTP drafts; `0` passes `--no-drafts` |
| `TEMPERATURE` / `TOP_P` / `TOP_K` | `1.0` / `0.95` / `20` | default sampling; a request's own values win |
| `THINKING` | `1` | think before answering; `0` passes `--no-thinking` |
| `MAX_TOKENS` | `32768` | the reply budget when a request sets none |
| `VISION` / `VISION_URLS` | `1` / `0` | images (`--vision`); `VISION_URLS=1` also accepts public `https://` URLs |
| `PDF` | `0` | `1` passes `--vision-pdf`: PDF document parts rendered by the engine's PDFium (32 MiB, 16 pages, needs `VISION=1`) |
| `VIDEO` | `0` | `1` takes `video_url` parts: puts the image's `libtfvideo.so` (FFmpeg 9.0.2) on the loader's path and passes `--vision-video-tokens` (needs `VISION=1`) |
| `TENSORFOLD_MAX_IMAGES` / `TENSORFOLD_IMAGE_TOKENS` | `50` / `16384` | image groups a request may carry, and the rows they share (4,096 at most an image); a video's frame groups count among them |
| `MAX_VIDEOS` | `4` | videos a request (`--vision-max-videos`, 1 to 16), with `VIDEO=1` |
| `TENSORFOLD_VIDEO_TOKENS` | `16384` | the rows a request's videos share (`--vision-video-tokens`, 64 to 262,144), with `VIDEO=1` |
| `TENSORFOLD_VISION_WORKSPACE_MIB` | `2048` | kept out of the KV budget for the vision path (the tower and its scratch) |
| `SERVED_NAME` | `Qwen4-35B-A3B` | the model id in `/v1/models` |
| `PORT` / `HOST` | `8888` / `0.0.0.0` | where the API listens |
| `KV_DTYPE` | `fp8` | lossy (~98.8% top-1 agreement with bf16, about 1.8x the pool). `bf16` is exact. Works with `VISION=1`. Adapted from MiaAI-Lab's GLM recipe patch `0038-glm-kv-fp8` |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `9` | kept free when the engine sizes the pool (five full windows need 20 GiB). `prepare.sh` and `start.sh` refuse a Spark below this |
| `TF_FLASHNEXT_DRAFTS` | `6` | drafts a round at most |
| `TF_FLASHNEXT_CONFIDENCE` / `TF_FLASHNEXT_SHARED_DRAFTS` | `-0.4` / `0` | the draft chain keeps draft j while the running product of the draft probabilities is at least 0.4 (v1.2.7's default, the rule the v1.1.4 build's patch 0017 restored). `SHARED_DRAFTS=0` keeps that rule beside other open streams too, where v1.2.7 would switch greedy chains to 0.6 a draft. Only the number of drafts changes, never a reply |
| `TF_FLASHNEXT_CHUNK` | `3072` | prompt rows a pass (v1.2.7's default 1,536; the v1.1.4 build used 3,072). About 4% faster prefill for 0.8 GiB of the prompt cache; a stream decoding beside a prompt waits up to one pass |
| `TF_FLASHNEXT_DRAFT_HEAD` | `affine4` | the MTP draft head's rows in 4 bits (a fourth of the bytes a chained draft reads); v1.2.7's default is `bf16`. Drafts are only proposals, so replies do not change |
| `TF_FLASHNEXT_PROMPT_EXPERT_TILE` | `2` | no effect on Qwen4-35B-A3B-FP8 (below). NVFP4 prompt experts on shared-memory K32 tiles, gate/up and down (`1` gate/up only, `0` off): upstream's opt-in adaptation of the v1.1.4 build's patch 0004/0014 tile |
| `TF_FLASHNEXT_PROMPT_MX128` | `1024` | on Qwen4-35B-A3B-FP8 it acts only on the projections `TF_FLASHNEXT_DENSE_MXFP8` re-quantizes, and measured neutral there (prefill within 0.5% with it off). Prompt passes put MXFP8 projections this many columns wide or more on patch 0004's tile (+7-9% prefill; prompt rows within the exact kernels' rounding bound, not their bits). `0` keeps the exact kernels |
| `TF_FLASHNEXT_HC_UPMIX` | `1` | patch 0006: the hyper-connection up-projection mixes its own rows in its epilogue. Same bits; `0` restores the old path |
| `TF_FLASHNEXT_HEAD_TWOSTAGE` | `1` | patch 0007: the verify pass's `lm_head` in two exact stages. Same bits; `0` restores the old path |
| `TF_FLASHNEXT_ATTN_RAW` | `1` | patch 0009: prompt attention stages raw fp8 KV codes (needs `KV_DTYPE=fp8`). Same bits; `0` restores the old path |
| `TF_FLASHNEXT_PROMPT_FP4_TC` | `0` | no effect on Qwen4-35B-A3B-FP8 (below). Patch 0008: `1` runs the prompt passes' routed MoE `gate_up` on block-scaled FP4 mma (about +12-15% prefill). Changes the numbers |
| `TF_FLASHNEXT_QSA_TC` | `0` | patch 0010: `1` scores the QSA indexer of prompt passes on bf16 tensor cores (about +3% prefill at 64k, +1% at 16k). Changes the top-512 near-ties, so replies can differ |
| `TF_FLASHNEXT_GDN_WY` | `0` | patch 0011: `1` runs the DeltaNet recurrence of prompt passes (128 rows or more, no prompt-cache mark inside) chunkwise on bf16 tensor cores: the kernel is 2.2-2.5x faster, about +3% to +7% prefill at 16k and 64k tokens. Not bit-exact (another order of sums), so replies can differ in wording |
| `TF_FLASHNEXT_WARM_ASYNC` | `1` | patch 0012: the n-gram file hints of the next prompt chunk run on a helper thread joined before the pass returns (+6% prefill at 16k tokens on fresh prompts). Same bits; `0` restores the synchronous hints |
| `TF_FLASHNEXT_TABLE_WARM` | `1` | the n-gram table (19.1 GiB) is read into the page cache after load (about 40 s in the background, reclaimable): text the server has not seen reads RAM, not the NVMe (+4% decode at one stream and +2% prefill on fresh text). Same bits; `0` leaves it to the page cache's own pace |
| `TF_FLASHNEXT_CHUNK_SOLO` | unset | rows of a prompt pass while no other stream decodes; `8192` is +4.5% prefill at 16k tokens and exact, but takes 2.6 GiB of the prompt cache and makes a request that arrives during a lone prefill wait up to one 8,192-row pass |
| `TF_FLASHNEXT_DENSE_MXFP8` | `1` | patch 0017: the bf16 dense projections re-quantized at load to MXFP8 (E4M3, a UE8M0 scale per 32 inputs): one stream decodes +25-29%, prefill about 4% slower ([above](#dense-projections-in-mxfp8-patch-0017-default-since-2026-12-04)). Changes the numbers: `0` serves the checkpoint's bf16 weights as they are; `all` also re-quantizes the `lm_head` (faster without drafts, slower with them) |
| `TF_FLASHNEXT_MOE_B16` | `0` | patch 0013: `1` stores the MoE slots (each expert's output row) in bf16 in passes of 256 rows or more and rounds them to bf16 when smaller passes read them: about +4% prefill (+3.7% at 16k, +4.3% at 64k tokens). Changes the numbers, so replies differ in wording from the exact path |
| `TF_FLASHNEXT_WARM_AHEAD` | `1` | the next prompt chunk's n-gram rows are hinted to the page cache during the current one (upstream opt-in) |
| `TF_FLASHNEXT_SAMPLED_HEADS` / `TF_FLASHNEXT_KEEP_LATE` / `TF_FLASHNEXT_SHARED_SIDE` / `TF_FLASHNEXT_GDN_LANES` | `1` | v1.2.7's defaults, listed so a `.env` can turn them off: sampled requests in the batched draft pass, pending DeltaNet rows instead of a replay, the shared expert on a side stream, a shared round's DeltaNet steps in one launch (the v1.1.4 build's patches 0007, 0012 and 0016) |
| `TF_FLASHNEXT_HEAD_KV` | unset | `fp8` keeps the MTP head's own cache in fp8 under `KV_DTYPE=fp8`; unset, it stays bf16 while the stream fits its charge (patch 0003) |
| `CHECKPOINT` | `fp8` | `fp8` serves `Qwen/Qwen4-35B-A3B-FP8`, the only checkpoint this fork supports ([Not supported in this fork](#not-supported-in-this-fork)). `MODEL_ID` / `MODEL_REVISION` override the model |
| `MODEL_REVISION` | `4d35041f…` | the checkpoint commit this recipe serves |
| `ABLIT` | `0` | `1` serves OBLITERATUS's abliterated Qwen4-35B-A3B grafted onto that checkpoint ([Abliterated](#abliterated-ablit1)); its sidecar is built on the first run. `ABLIT_REVISION` / `ABLIT_SIDECAR_SHA256` pin the source and the result |

`TF_FLASHNEXT_PROMPT_EXPERT_TILE` and `TF_FLASHNEXT_PROMPT_FP4_TC` act on NVFP4 weights only: on Qwen4-35B-A3B-FP8 (FP8 experts) they change nothing. They stay in `scripts/config.sh` because the engine and patches are shared with the upstream recipe.

**Where the switch numbers come from.** The `TF_FLASHNEXT_*` switches and their defaults were tuned upstream on Qwen3.8 Flash Next, and the speedups quoted in
this table (and in [What the patches are](#what-the-patches-are)) were measured there. On Qwen4-35B-A3B only the defaults have been measured, together
([Performance](#performance)); a switch's effect on its own has not been re-measured here.

KV is fp8 (or bf16). The FP8 n-gram table (19.1 GiB) is read from disk by the host
(`TF_FLASHNEXT_GATHER_READ=pread` by default, with read-ahead of the next prompt chunk; `TF_FLASHNEXT_WARM_AHEAD=0` turns that off).

### Thinking and sampling

By default the model thinks first. Per request, `temperature`, `top_p`, `top_k` and `seed` override the defaults
(`temperature: 0` is greedy). `"chat_template_kwargs": {"enable_thinking": false}` answers without thinking, and
`"chat_template_kwargs": {"reasoning_effort": "low"}` (or `"medium"`, `"xhigh"`) sets reasoning effort. The reasoning
comes back in `reasoning_content`, the answer in `content`. A small `max_tokens` can return empty `content` because
the model was still thinking.

- **A reply that spends its whole `max_tokens` thinking:** `thinking_budget` (a request field; `--thinking-budget N` as a server default, for example
  `./start.sh restart --thinking-budget 4096`) closes the think block after that many reply tokens and lets the answer start
  (`think_budget` in `zig/src/core/lanes/stream.zig`; the closing is done in the engine's lanes, so drafted and serial replies cut at the same token).
  `reasoning_effort: low` and `enable_thinking: false` are the other levers.
- **Without a `seed`, a sampled request draws a fresh one** (TensorFold's default since v1.1.4, as OpenAI's API does); an explicit `seed` still wins. For reproducible
  replies send a `seed`, or start the server with `--prompt-seed` (the engine then derives the seed from the prompt's token ids, so the same prompt gives the same
  sampled reply, and `"draft": false` comparisons are reproducible; `tools/exact.py` and the sampled-exactness checks run that way). `TENSORFOLD_SEED_SALT=<integer>`
  changes every derived seed at once.
- **A nonzero `presence_penalty` or `frequency_penalty` is refused with HTTP 400** ("not supported by backend 'cuda': send 0 or leave them out"): TensorFold
  v1.2.7 applies them only for other CUDA families and refuses them for the Flash Next family, which serves Qwen4-35B-A3B. Clients that send a
  `presence_penalty` (some model cards recommend one) must drop it. `repetition_penalty` is still accepted and has no effect, and out-of-range sampling values such as
  `temperature: -1` are not rejected. Use `top_p`, `top_k`, `min_p` and `temperature` to steer repetition.
- **A control token in the reasoning ends the turn.** The engine stops on the checkpoint's end tokens (its `eos_token_id`). If the model writes one while it is still
  thinking, for example when it quotes it in its analysis, the reply stops right there with `finish_reason: "stop"`, empty `content` and a cut `reasoning_content`
  (reported upstream on Flash Next, [#76](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/issues/76); the same engine path serves Qwen4-35B-A3B).
  A client can treat a `stop` with empty `content` as a failed turn and retry with `enable_thinking: false`.
- **`tool_choice: "required"`, a named function and structured output** are enforced by the engine's grammar library, `libtfgrammar.so` (xgrammar), which the image takes
  prebuilt from TensorFold's v1.2.7 release archive. With thinking off, `required` still gives the model no room to reason before the call: the grammar forces a call from the
  first token, and the function is then picked from that start. With many tools the pick can be less relevant than under `auto`. Keep thinking on, use `auto` with an
  instruction to call a tool, or name the function in `tool_choice`.

### API notes

- Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages` (Anthropic) and
  `/v1/messages/count_tokens`, `/v1/models`, `/tokenize` and `/detokenize` (also under `/v1/`), `/health`
  and Prometheus `/metrics` (stage timers, time per output token, prefix-cache and speculative-decoding counters).
- Refused with HTTP 400: `logprobs: true` / `top_logprobs` (no token probabilities) and `n` other than 1.
- `"draft": false` serves the request without drafts, the serial reference.
- Tool calls work, including `tool_choice: "required"`, a named function and Anthropic's `{"type": "any"}`: the reply then always opens a tool call.
- A conversation's next turn resumes from the kept state of its earlier turns, with images too (built into TensorFold since v1.1.4: a changed
  image resumes only up to its first row).
- Structured outputs (`response_format` with a JSON schema, the `guided_*` fields) are enforced with `libtfgrammar.so`; a reply follows the schema. Without the library (a hand-run
  `tensorfold-native` that lacks it) the server answers HTTP 400.
- When the KV pool is full, a new request is refused. Admission reserves the prompt plus `max_tokens`; the request is
  not queued. Kept prompt states share that pool: admission frees them first (built into TensorFold since v1.1.4), so a request is refused
  only when it would not fit with every freeable state gone. A request whose prompt plus `max_tokens` equals `--context` is admitted: the draft rows sit past that
  window (checked with `tools/context_boundary.py`; a streamed request over the limit is refused with an error inside the stream). That admission change was authored by [321sssrt-bit](https://github.com/321sssrt-bit)
  ([issue #1](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold/issues/1),
  [PR #2](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold/pull/2)).

## What the patches are

`patches/*.patch` are this recipe's changes to TensorFold v1.2.7 (commit `93a2e93e`), applied with `git apply` in the checkout root by `scripts/prepare.sh`.
`0001` to `0013` come from the upstream recipe, made for Qwen3.8 Flash Next on the engine Qwen4-35B-A3B shares; `0014` to `0016` are this fork's and make
that engine serve Qwen4-35B-A3B, and `0017` speeds up its decode. The image carries all seventeen, built for Qwen4-35B-A3B's geometry. Speedups quoted for `0001` to `0013` were measured upstream
on Flash Next. `0001` (NVIDIA's quantized vision tower) and `0004` and `0008` (MXFP8 and NVFP4 weights) are for formats Qwen4-35B-A3B-FP8 does not use:
its vision tower is bf16 and its experts FP8. Drafted replies are still checked: a drafted reply matches `"draft": false`.

| Patch | What it does |
| --- | --- |
| `0001`, `0002` | the vision helper loads NVIDIA's quantized vision tower (MXFP8 attention, NVFP4 MLP and merger decoded to bf16 at load); image budget 16,384 tokens |
| `0003` | `--kv-cache fp8` for Flash Next (one rank, contiguous caches): five full 262,144-token windows fit where bf16 fits three. The fp8 attention reader keeps the next tile in registers, and the MTP head's own cache stays bf16 while the stream fits its charge (the v1.1.4 build's 0003 and 0005, rebased onto v1.2.7's paged and lane-batched attention) |
| `0004` | prompt passes run the MXFP8 projections 1,024 columns or wider on a 128 x 128 tile (64 x 64 for calls of 128 rows or fewer) that folds the block scales into the weights: one fp32 sum over K, 1.4-1.65x the exact kernels, prefill +7-9%. Prompt rows leave the exact kernels' bits (within their rounding bound; a row's bytes never depend on its chunk, so replies stay exact across drafting and batching); `TF_FLASHNEXT_PROMPT_MX128=0` turns it off (the v1.1.4 build's 0006 and 0015) |
| `0005` | video parts on the CUDA engine: Flash Next offers the template's `<\|video_pad\|>` groups to the server (the sampler and patchifier are TensorFold's `core/qwen_vl/video.zig`, the same the Triton host runs) and the shared media plan reads a group of video rows beside image rows. Nothing decodes a video until `VIDEO=1` puts `libtfvideo.so` on the loader's path (chai-md's [#90](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/pull/90), re-based onto v1.2.7 by MiaAI-Lab) |
| `0006` | prompt passes: the hyper-connection up-projection mixes its own rows in its epilogue (`fn_hc_up_mix_k32`, so the `[M, 10240]` up rows never reach memory) and the MXFP8 shared expert's down writes its slot directly. Same bits; `TF_FLASHNEXT_HC_UPMIX=0` restores the old path |
| `0007` | the verify pass's `lm_head` in two exact stages (a provable bound with an exact BF16 fallback) and one synchronize for a group's draws, 5.38 to 1.97 ms. Same bits; `TF_FLASHNEXT_HEAD_TWOSTAGE=0` restores the old path |
| `0008` | opt-in W4A4: routed MoE `gate_up` of prompt passes on Blackwell's block-scaled FP4 mma (`sm_121a` `mxf4nvf4`), about +12-15% prefill. Changes the numbers (`tools/exact.py` hashes differ): `TF_FLASHNEXT_PROMPT_FP4_TC=1` turns it on, default `0` |
| `0009` | prompt attention over the fp8 KV cache stages the raw codes and converts in registers (`fn_attn_fused_kv8_raw`, 4 CTAs an SM), about 25% faster attention. Same bits; `TF_FLASHNEXT_ATTN_RAW=0` restores the old path |
| `0010` | opt-in: the QSA indexer's block scores of prompt passes on bf16 tensor cores (`fn_qsa_scores_tc`, about 3x the SIMT kernel), +2.8% prefill at 64k tokens, +0.8% at 16k. Changes the top-512 near-ties: `TF_FLASHNEXT_QSA_TC=1` turns it on, default `0` |
| `0011` | opt-in: the DeltaNet (GDN) recurrence of prompt passes chunkwise in the WY form (`fn_gdn_wy`: 16-row chunks, bf16 tensor cores with fp32 accumulation and hi/lo operands, the triangular solve and the decays in fp32, producer and consumer warps), 2.2-2.5x the sequential kernel, about +3% to +7% prefill at 16k and 64k tokens. Not bit-exact (the layer's outputs differ from the sequential kernel by bf16 rounding flips): `TF_FLASHNEXT_GDN_WY=1` turns it on, default `0` |
| `0012` | the next prompt chunk's n-gram file hints (`TF_FLASHNEXT_WARM_AHEAD`) run on a helper thread that the chunk's step joins when its pass is done, instead of a 120-160 ms host gap before every full chunk, +6% prefill at 16k tokens on fresh prompts. Same bits; `TF_FLASHNEXT_WARM_ASYNC=0` restores the synchronous hints |
| `0013` | opt-in: the MoE slots in bf16 (`tf_nvfp4_tile_down_b16`, the MXFP8 shared down's bf16 launches and `fn_hc_writeback_*_b16` halve the bytes the down kernels write and the write-back reads; passes under 256 rows keep fp32 and round on read, so a row's bits do not depend on its pass). About +4% prefill. Changes the numbers: `TF_FLASHNEXT_MOE_B16=1` turns it on, default `0` |
| `0014` | `qwen4_moe` (and its `_text` and `_vision` parts) is read as `qwen4_exp`, Qwen3.8 Flash Next's model type, wherever the server, the hub client and the families pick a model family (backported from TensorFold `main`, `54c7d03a`) |
| `0015` | the Flash Next CUDA engine built for a second geometry: `TF_FLASHNEXT_GEOMETRY=qwen4-35b-a3b` at build time compiles the kernels with `-DTF_FN_A3B` (`flashnext_geometry.cuh`: 32 DeltaNet value heads, hidden 2,048, the hyper-connection mixer's widths) and the host with `flashnext_a3b` (`cuda_prompt_wt.zig`: 40 layers, 16 query heads, 256 experts top-8, MoE width 512, a 1,048,576 window). The literal top-k, slot counts, head counts and `dims == 2560` gates become those constants; Triton glue captured at Flash Next widths is refused for that build (the engine's own glue runs). Unset, or `qwen3.8-flash-next`, builds the same engine as before |
| `0016` | block-128 FP8 checkpoints (`quant_method: "fp8"`, `weight_block_size: [128, 128]`, Qwen's own FP8 releases): the config check accepts them for the built geometry, and the FP8 expert loader takes fp32 `weight_scale_inv` (it took bf16), with the memory estimate counting them. Tests: an fp32-scale expert set (a scale bf16 cannot hold, an infinite scale refused) and Qwen4-35B-A3B-FP8's own `config.json` |
| `0017` | dense projections given in bf16 re-quantized at load to MXFP8 (E4M3 codes and one UE8M0 scale per 32 inputs, the smallest power of two that keeps the group's largest value at or under 448, so no code saturates; up to 16 host threads), then packed as MXFP8 checkpoints' projections are, so the MXFP8 kernels read them at a little over half the bytes. `TF_FLASHNEXT_DENSE_MXFP8`: `0` off, `1` every dense projection but the `lm_head`, `all` the `lm_head` too; the engine's default is `0`, the recipe's `1`. One stream decodes +25-29%. Changes the numbers. Test: group quantization (no saturation, powers of two exact, a zero group keeps scale one) |

The upstream recipe's history before TensorFold v1.2.7 (the v1.1.4 build's seventeen patches and which of them v1.2.7 took in) is in its
[README](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold#what-the-patches-are) and in [`CHANGELOG.md`](CHANGELOG.md).

## Checks

`tools/` talks to the running server (`API_URL`, default `http://127.0.0.1:8888`, or `PORT`):

| Script | What it does |
| --- | --- |
| `tools/exact.py` | greedy replies: drafted, `"draft": false`, and concurrent, must match |
| `tools/toolcheck.py` | a tool call whose array argument comes back as a JSON array |
| `tools/needle.py` | a passphrase in a ~200,000-token prompt |
| `tools/prompt_reuse.py` | a resumed prompt matches a fresh one |
| `tools/bench.py` | prefill at 8k-128k and a short decode |
| `tools/bench_streams.py` | decode at 1 to 5 concurrent requests (prose and code, with TTFT) and prefill 4k to 128k, median of 3 |
| `tools/refusals.py` | how many of 12 borderline requests the model declines: a smoke check that `ABLIT=1` is being served (stock 9, `ABLIT=1` 1) |
| `tools/context_boundary.py --context N` | a prompt plus reply that fills `--context` succeeds; one token over is refused (HTTP 400, or an error in the stream). Authored by [321sssrt-bit](https://github.com/321sssrt-bit) |

## Repository layout

```
start.sh      set up (first run) and start the server
stop.sh       stop it
scripts/      prepare.sh, config.sh, harden.sh, publish-image.sh, banner.sh, compat_view.py,
              oblit_sidecar.py (ABLIT=1's sidecar builder; ablit_view.py is the upstream recipe's, Flash Next only, unsupported here)
patches/      this recipe's changes, applied onto TensorFold v1.2.7 at TF_REF
tools/        checks
.github/      issue and pull request templates
CREDITS.md    who and what this builds on
CHANGELOG.md  upgrade notes (entries before 2026-12-03 are the upstream recipe's)
docs/         the upstream recipe's working notes on Flash Next (historical)
NOTICE        third-party notices
```

## License

MIT, see [`LICENSE`](LICENSE). The model weights, downloaded from Hugging Face and not part of this repository, are
under the checkpoint's own license: `Qwen/Qwen4-35B-A3B-FP8` under the [Apache License 2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/LICENSE) (its model card and
`LICENSE` file). The unsupported Flash Next checkpoints the scripts can still fetch have their own licenses (see their model cards and the upstream recipe).

**Third-party software in the image.** The image `scripts/prepare.sh` builds is based on NVIDIA's PyTorch container
`nvcr.io/nvidia/pytorch:26.07-py3`, redistributed as a value-added runtime image. The NVIDIA software in it is
governed by the [NVIDIA Software License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/)
and the [Product-Specific Terms for NVIDIA AI Products](https://www.nvidia.com/en-us/agreements/enterprise-software/product-specific-terms-for-ai-products/),
which the container prints at every start. By pulling or running the image you accept them. The MIT license above
covers this repository's scripts only.

## Credits

- **Engine:** [TensorFold](https://github.com/ashhart/TensorFold) and its Zig engine (`tensorfold-native`, release
  [v1.2.7](https://github.com/ashhart/TensorFold/releases/tag/v1.2.7)) by Ash Hart ([ashhart](https://github.com/ashhart)) and the
  [TensorFold contributors](https://github.com/ashhart/TensorFold/graphs/contributors). The Flash Next CUDA engine this recipe builds on is TensorFold's own, written by Ash Hart and the TensorFold contributors.
- **Zig CUDA serving path and CUDA family registry:** Jürgen Schmied ([jschmied](https://github.com/jschmied)), in
  [TensorFold PR #443](https://github.com/ashhart/TensorFold/pull/443)
  (commit [`59e77e8`](https://github.com/ashhart/TensorFold/commit/59e77e8f4b875ce0e863a8c896fc8e424bc539ac)).
- **The patches in `patches/` (0001 to 0004, 0006 to 0013):** written by MiaAI-Lab (Mia's AI Lab), MIT License. They modify
  TensorFold's own Flash Next CUDA engine (code by Ash Hart and the TensorFold contributors, under TensorFold's licenses). The list, with where each
  idea comes from, is in [`CREDITS.md`](CREDITS.md): the vision tower (0001, 0002), fp8 KV (0003; the format adapted from MiaAI-Lab's GLM recipe patch 0038)
  and the MXFP8 prompt tile (0004).
- **Patch 0005 (video parts):** by [chai-md](https://github.com/chai-md) in
  [#90](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/pull/90), re-based onto TensorFold v1.2.7 by MiaAI-Lab and
  MIT License like the rest of `patches/`.
  Several of the v1.1.4 build's patches (0004 to 0017) are now part of TensorFold v1.2.7 in upstream's own form; upstream credits MiaAI-Lab for the K32
  expert staging it adapted from patch 0014.
- **Upstream's earlier db281878 series:** free after drain and admission reclaim (patch 0029) and image prompts in the prompt cache (patch 0030) by [tempeste](https://github.com/tempeste), now built
  into TensorFold v1.1.4; sliced fills one at a time (patch 0021) by [BadAd84](https://github.com/BadAd84) (PR #53).
- **The recipe this is forked from:** [Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold)
  by MiaAI-Lab (Mia's AI Lab) and its contributors: the scripts, the checks, the Flash Next engine patches and most of this README.
- **Models:** [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and its [FP8 release](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (the checkpoint this fork serves),
  and [Qwen3.8 Flash Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), whose architecture Qwen4-35B-A3B shares, by the Qwen team (Alibaba).
- **Patches 0014 to 0017 (Qwen4-35B-A3B):** written for this recipe, MIT License like the rest of `patches/`; `0014`'s model-type alias is backported from
  TensorFold's own `main` (commit `54c7d03a`, Ash Hart and the TensorFold contributors).
- **Upstream's Flash Next checkpoint (`CHECKPOINT=nvfp4`, unsupported here):** NVIDIA's [FP4 QAD export](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) (Model Optimizer).
- **INT4 checkpoint** (served by the upstream db281878 recipe, not by this fork): [azampatti](https://huggingface.co/azampatti)'s
  [`azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound`](https://huggingface.co/azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound)
  (the top-5 expert cut, the shared-expert healing and the checkpoint), with its AutoRound int4 quantization by
  [Intel](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) and its hybrid checkpoint and FP8 n-gram table by
  [Saren-Arterius](https://github.com/Saren-Arterius) ([`Saren/Qwen3.8-Flash-Next-ple-table-fp8`](https://huggingface.co/Saren/Qwen3.8-Flash-Next-ple-table-fp8)).
- **Upstream's previous checkpoint** (before the Zig engine): [`Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP`](https://huggingface.co/Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP)
  by [Vontra](https://huggingface.co/Vontra).
- **Image and video input:** adapted from MiaAI-Lab's single-Spark patches 0008 and 0009 and from TensorFold's vision code by Ash Hart and the
  TensorFold contributors. The helper uses Hugging Face [transformers](https://github.com/huggingface/transformers) (Apache 2.0) for the tower modules and the
  image processor, [PyAV](https://github.com/PyAV-Org/PyAV) and [FFmpeg](https://ffmpeg.org/) for video decoding, and
  [Pillow](https://python-pillow.org/) for image decoding.
- **FP8 KV format** (`KV_DTYPE=fp8`): adapted from MiaAI-Lab's GLM recipe patch `0038-glm-kv-fp8` in
  [GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold).
- **Full-window admission fix and `tools/context_boundary.py`:** [321sssrt-bit](https://github.com/321sssrt-bit)
  ([issue #1](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold/issues/1),
  [PR #2](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold/pull/2)): a request whose prompt plus `max_tokens` equals the window is
  admitted, because the engine already keeps the draft rows beyond that window.
- **Prompt-chunk change** on the earlier Python engine: [MovieMaker93](https://github.com/MovieMaker93)
  ([TensorFold #40](https://github.com/ashhart/TensorFold/pull/40)).
- **Language draft vocabularies** of the earlier Python recipe: Javier ([jvr0x](https://github.com/jvr0x))
  ([#84](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark/pull/84)); that draft-language image is not built anymore.
- **RoCE all-gather:** the one-shot all-gather in the engine implements the RoCEnante protocol of [b12x](https://github.com/local-inference-lab/b12x) by
  local-inference-lab; this recipe leaves it off.
- **Grammar runtime:** [xgrammar](https://github.com/mlc-ai/xgrammar) by the MLC-AI team (Apache-2.0), shipped as `libtfgrammar.so` in TensorFold's release archive.
- **[Zig](https://ziglang.org)** by the Zig Software Foundation and the Zig contributors; the image is based on NVIDIA's
  [PyTorch container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch).
- **Benchmarks:** `tools/bench_streams.py` is the upstream recipe's; upstream's own performance numbers were measured with [sparkDash](https://github.com/MiaAI-Lab/sparkDash) by MiaAI-Lab.

The full list is in [`CREDITS.md`](CREDITS.md).
