# register-reader-env

Container image for post-training **Qwen3.5-9B** (vision-language) as a first-pass reader of
handwritten 18th–19th-century register pages, built by GitHub Actions and published to GHCR.

```
ghcr.io/HoneyMonster7/register-reader-env:latest
```

This repo holds **only an environment specification**: no data, no model code, no
measurements. The project it serves is private; nothing here needs to be, which is what
makes free Actions minutes and free public-package hosting available.

It is derived from [`glm-ocr-hu-env`](https://github.com/HoneyMonster7/glm-ocr-hu-env), the
image of an earlier GLM-OCR post-training project. The base, the trainer, the server and
the pins between them are the same. Three things differ:

| | glm-ocr-hu-env | register-reader-env |
|---|---|---|
| model checks | `glm_ocr` architecture and template | `qwen3_5` architecture, `qwen3_5_nothink` template, Qwen3.5-9B registered in LLaMA-Factory, `Qwen3_5ForConditionalGeneration` in vLLM's registry |
| linear-attention kernels | — | `flash-linear-attention` 0.6.1 (see below) |
| weights | GLM-OCR baked at `/opt/hf` (~2 GB) | none baked; `scripts/fetch_model.sh` on the pod (~19 GB) |

## Why an image at all

GPU billing starts before your code does. Dependency resolution and wheel downloads can
happen off the clock, and this image is where they happen. A rented pod should go from boot
to first training step without resolving anything.

The development machine is an arm64 Mac with no CUDA, so the image cannot be meaningfully
built or tested locally; CI is the build path. `make build-local` cross-builds under QEMU, but
the result is untestable here.

## What is in it

One Python environment holding **both** the trainer and the inference server:

| | version | for |
|---|---|---|
| torch | 2.13.0 | |
| transformers | 5.8.0 | carries `qwen3_5` (`Qwen3_5ForConditionalGeneration`) |
| vllm | 0.28.0 | serving and evaluation through the OpenAI-compatible API |
| LLaMA-Factory | `100e9a4` (0.9.6.dev0) | training; registers Qwen3.5-{0.8,2,4,9}B, template `qwen3_5_nothink` |
| flash-linear-attention | 0.6.1 | Gated DeltaNet kernels for Qwen3.5's linear-attention layers |

### One environment, not two, and the pin that makes it possible

```
LLaMA-Factory 100e9a4  needs  transformers >=4.55.0,<=5.8.0,!=5.6.0
vllm 0.28.0            needs  transformers >=5.5.3       + torch ==2.13.0
vllm 0.29.0            needs  transformers >=5.10.4      <- no overlap
```

So **0.28.0 is the newest vLLM that can share an environment with this trainer**. Bumping
vLLM past it is a decision to split the image, not a version bump. (A model that needs a
newer transformers than 5.8.0 — e.g. Qwen4 — needs a different image.)

### flash-linear-attention, and why causal-conv1d is absent

Qwen3.5 is a hybrid: three of every four decoder layers are Gated DeltaNet (linear attention).
transformers runs them through fla's Triton kernels when `fla` is importable and a GPU is
visible; otherwise it falls back, with only a log line, to a pure-torch chunked loop that is
far slower and far heavier on activation memory. `fla-core` is a `py3-none-any` wheel (Triton,
nothing compiled), and its dependencies are already in the stack.

The other half of transformers' "fast path", `causal-conv1d`, is left out: it is a CUDA source
build with no wheel for torch 2.13 / CUDA 13, and its fallback is a depthwise `Conv1d` with
kernel size 4, which is cheap. transformers will still log *"The fast path is not available"*,
because that message is about the pair. `preflight.sh` checks the half that matters: that
transformers sees fla and that a gated-delta kernel runs on the GPU.

### No flash-attn

Attention in the full-attention layers resolves to `sdpa`. flash-attn ships as a source
distribution only and is the most painful package to install; it stays out until something
measures that it is worth it. vLLM brings its own kernels via flashinfer regardless.

### Base image

`python:3.12-slim-trixie`, pinned by digest — not `pytorch/pytorch` or `nvidia/cuda`. torch,
vLLM, flashinfer and fla all install as wheels carrying their own CUDA runtime (or none), so a
CUDA base image would add a toolkit the wheels then shadow. Only the *driver* comes from the
host. Pinned by digest because tags are mutable.

### No baked weights

Qwen3.5-9B in bf16 is ~19 GB. A layer that size overruns the hosted runner's disk, and pulling
a 25 GB image is slower than fetching the checkpoint from the Hub on a datacenter link. The pod's
start script begins the download at boot, in the background (`RR_MODEL`, default
`Qwen/Qwen3.5-9B`; `RR_MODEL=none` skips it): progress in `/root/fetch_model.log`, outcome in
`/root/model.ready` or `/root/model.failed`. By hand:

```bash
bash /opt/app/fetch_model.sh                    # Qwen/Qwen3.5-9B into $HF_HOME (/opt/hf)
bash /opt/app/fetch_model.sh Qwen/Qwen3.5-4B    # or another size
```

It downloads the whole repo (no `--include` filter: a filter is how `chat_template.jinja` or
`preprocessor_config.json` goes missing, silently) and checks `model_type`.

## Renting: driver r580+

The wheels are **CUDA 13** builds, so the host driver must be r580 or newer; RunPod's
Community cloud still carries older hosts. Filter for CUDA 13 when picking a pod, then run:

```bash
bash /opt/app/preflight.sh     # ~30 s: driver, GPU, real vllm import, fla kernel, all build checks
bash /opt/app/fetch_model.sh
```

## Build

CI builds on push to `main` when `Dockerfile`, `requirements.txt`, `scripts/` or the workflow
change; pull requests build without pushing; `workflow_dispatch` builds on demand.

**After the first successful build, set the GHCR package to public** (Packages → the package
→ Package settings → Change visibility). Otherwise the pod needs registry credentials.

Images are tagged `latest` and `sha-<commit>`. Reference the SHA tag once you care which image
produced which checkpoint.

### Changing dependencies

Edit `requirements.in`, then:

```bash
make lock      # recompiles for linux/amd64 + py3.12, NOT for this Mac
git commit -am "..." && git push
```

## Verification

`scripts/verify_env.py` runs as a build step, so a broken image fails in CI rather than on a
rented GPU. It asserts:

- torch 2.13, transformers, LLaMA-Factory and the vLLM wheel are present;
- a C compiler and `Python.h` exist (Triton JIT-compiles kernels at run time; fla's kernels too);
- `nvcc` is reachable at `/usr/local/cuda`, and vLLM's flashinfer sampler is off;
- transformers maps `qwen3_5` to `Qwen3_5ForConditionalGeneration`;
- LLaMA-Factory has `qwen3_5_nothink` and registers Qwen3.5-9B — Qwen3.5 thinks by default,
  and training on the thinking template would teach it to emit a `<think>` block per page;
- vLLM's model registry maps `Qwen3_5ForConditionalGeneration` (read from source: importing
  vLLM needs `libcuda.so.1`, which a CI runner lacks);
- fla's `chunk_gated_delta_rule` and `fused_recurrent_gated_delta_rule` are present;
- LLaMA-Factory's eval-metric deps import (first touched at the first eval step);
- `HF_HOME` is set and not under `/workspace` (a network volume would hide it).

## Layout

```
Dockerfile              the image
requirements.in         unpinned intent, with the reasoning at each pin
requirements.txt        compiled lock, committed
scripts/verify_env.py   build-time assertions (also run by preflight.sh on the pod)
scripts/preflight.sh    pod-side checks CI cannot do (driver, real import, fla kernel)
scripts/fetch_model.sh  base checkpoint into HF_HOME on the pod
scripts/cpu_quota.sh    CPUs the cgroup allows (v1 and v2); tested by tests/test_cpu_quota.sh
scripts/start.sh        container entrypoint: sshd, environment for ssh sessions, CPU quota
scripts/install_ssh_keys.sh  RunPod-injected keys + the baked project key -> authorized_keys
scripts/authorized_keys the project ssh public key
Makefile                make lock / build-local / check
.github/workflows/      the build
```

## Pod lessons built in (2026-12-18, first A100 pod)

- **Boot-time model fetch.** `fetch_model.sh` now creates `$HF_HOME` first. Before, `df -h /opt/hf` failed under
  `pipefail` on a fresh pod (no baked weights, so no `/opt/hf`) and `start.sh` wrote `/root/model.failed` without
  downloading; it was fetched by hand in 27 s.
- **ssh key baked in.** `scripts/authorized_keys` holds the project's public key (the `.pub` half of `~/.ssh/runpod`);
  `install_ssh_keys.sh` installs it alongside whatever RunPod injects, so no key has to be pasted into the web
  terminal. A public key only; `RR_NO_BAKED_KEY=1` in the pod's environment leaves it out.
- **CPU quota and threads (corrected 2026-12-21).** The container sees all of the host's cores (255) but its cgroup
  allows ~27. `cpu_quota.sh` reads the quota from cgroup v2 (`cpu.max`) or v1 (`cpu.cfs_quota_us`); the first version
  read only v2, and a v1 pod fell back to 255 threads per worker (35 minutes with the GPU idle). `start.sh` exports
  `RR_CPUS` = the quota, for the number of worker *processes*, and `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS` = 1, threads *per process* (also into ssh sessions; set them in the pod's environment to
  override). `make test` checks the detection; `preflight.sh` prints the values.
