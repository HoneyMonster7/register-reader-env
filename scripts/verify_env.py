"""Build-time assertions for the training/serving image.

Every check here corresponds to a failure that is otherwise discovered on a
*billed* GPU, usually late: after the dataset has been preprocessed, or at the
first eval step, or per-page during inference. A build failure is free; a
rental failure is not. That asymmetry is the whole rationale for this file.

Runs on a GPU-less CI runner, so nothing may touch the driver. Anything that
needs `libcuda.so.1` is checked with `find_spec` (does the wheel exist and is
it importable-by-path) rather than a real import.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from pathlib import Path

FAILURES: list[str] = []


def check(label: str, fn) -> None:
    try:
        detail = fn()
    except Exception as exc:  # noqa: BLE001 - reporting every failure beats stopping at the first
        FAILURES.append(f"{label}: {type(exc).__name__}: {exc}")
        print(f"FAIL  {label}: {type(exc).__name__}: {exc}")
        return
    print(f"ok    {label}" + (f"  ({detail})" if detail else ""))


# --- the stack imports at all ------------------------------------------------


def _torch():
    import torch

    assert torch.__version__.startswith("2.13."), f"unexpected torch {torch.__version__}"
    return torch.__version__


def _transformers():
    import transformers

    return transformers.__version__


def _llamafactory():
    from llamafactory.extras.env import VERSION

    return VERSION


def _vllm_present():
    # Not a real import: vllm loads compiled extensions that dlopen libcuda.so.1,
    # which does not exist on a CI runner. find_spec confirms the wheel landed;
    # the pod-side preflight in README.md does the real import once, on GPU.
    spec = importlib.util.find_spec("vllm")
    assert spec is not None, "vllm not installed"
    import importlib.metadata as md

    return md.version("vllm")


# --- Qwen3.5 must be known to every layer of the stack ---------------------


def _qwen3_5_architecture():
    """transformers must know Qwen3_5ForConditionalGeneration (model_type `qwen3_5`)."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES

    assert "qwen3_5" in CONFIG_MAPPING_NAMES, "transformers has no qwen3_5 architecture"
    cls = MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES.get("qwen3_5")
    assert cls == "Qwen3_5ForConditionalGeneration", f"qwen3_5 image-text-to-text class is {cls!r}"
    return cls


def _qwen3_5_template():
    """LLaMA-Factory must carry the no-think Qwen3.5 template and know the 9B model.

    Qwen3.5 thinks by default; training against the thinking template would teach the model to
    emit a <think> block before every page. `qwen3_5_nothink` is what train.yaml must name.
    """
    from llamafactory.data.template import TEMPLATES
    from llamafactory.extras.constants import SUPPORTED_MODELS

    assert "qwen3_5_nothink" in TEMPLATES, "no qwen3_5_nothink template"
    names = [k for k in SUPPORTED_MODELS if "Qwen3.5-9B" in k]
    assert names, "LLaMA-Factory does not register Qwen3.5-9B"
    return f"qwen3_5_nothink; {', '.join(names)}"


def _vllm_qwen3_5():
    """vllm's registry must map Qwen3_5ForConditionalGeneration (read from source: importing
    vllm needs libcuda.so.1, which a CI runner does not have)."""
    spec = importlib.util.find_spec("vllm")
    assert spec and spec.origin, "vllm not installed"
    registry = Path(spec.origin).parent / "model_executor" / "models" / "registry.py"
    text = registry.read_text()
    assert '"Qwen3_5ForConditionalGeneration"' in text, "vllm registry has no Qwen3_5ForConditionalGeneration"
    return "Qwen3_5ForConditionalGeneration in vllm registry"


def _fla():
    """flash-linear-attention: the Gated DeltaNet kernels for Qwen3.5's linear-attention layers.

    transformers' own check (`is_flash_linear_attention_available`) also requires a visible GPU,
    so on a CI runner it is False by construction; what can be checked here is that the
    package and the two ops transformers imports are present. preflight.sh runs a kernel on
    the GPU and checks that transformers picks it up.
    """
    import importlib.metadata as md

    assert importlib.util.find_spec("fla") is not None, "fla not installed"
    ops = importlib.util.find_spec("fla.ops.gated_delta_rule")
    assert ops is not None, "fla.ops.gated_delta_rule missing"
    src = Path(ops.origin).read_text() if ops.origin else ""
    for name in ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule"):
        assert name in src, f"fla.ops.gated_delta_rule does not export {name}"
    return f"fla-core {md.version('fla-core')}"


# --- deps that fail late rather than at import -------------------------------


def _c_compiler():
    """triton JIT-compiles kernels at run time and shells out to a C compiler.

    Nothing in this image is built at build time, which is what lets the base be a plain
    python image rather than a CUDA one -- but triton compiles a C extension the first time a
    kernel is launched, and `python:3.12-slim` ships no compiler. Measured on an L4
    (2026-09-16): the run loaded the model, reported the correct trainable-param count, and
    then died at step 0 with "Failed to find C compiler".

    The *need* only appears on a GPU, so CI cannot catch it by running anything. The
    compiler's presence is checkable anywhere, so it is checked here.
    """
    import sysconfig

    compiler = shutil.which("cc") or shutil.which("gcc")
    assert compiler, "no C compiler on PATH; triton cannot build its kernels"

    # triton builds a CPython extension, so the headers have to be there too.
    header = Path(sysconfig.get_paths()["include"]) / "Python.h"
    assert header.exists(), f"no {header}; triton's extension build would fail"
    return f"{compiler}, {header.name} present"


def _cuda_toolkit():
    """`nvcc` must be findable where CUDA build systems look for it.

    The nvidia-* wheels ship a full toolkit under site-packages, but libraries that shell out
    to a CUDA compiler look on PATH or at $CUDA_HOME (default /usr/local/cuda). Without the
    symlink, flashinfer failed on an L4 (2026-09-16) with "Could not find nvcc and default
    cuda_home='/usr/local/cuda' doesn't exist".

    Note what this does NOT promise: nvcc and the CUDA runtime headers come from separately
    versioned wheels (13.4.59 against 13.0.96), and flashinfer's build rejects that pairing as
    incompatible. That is why VLLM_USE_FLASHINFER_SAMPLER is 0 rather than why it is 1.
    """
    nvcc = shutil.which("nvcc")
    assert nvcc, "nvcc not on PATH; CUDA JIT compilation would fail at run time"
    assert Path("/usr/local/cuda/include/cuda_runtime.h").exists(), (
        "no cuda_runtime.h under /usr/local/cuda; the toolkit symlink is incomplete"
    )
    return nvcc


def _flashinfer_sampler_disabled():
    """The image must ship with vllm's flashinfer sampler off. See the Dockerfile."""
    value = os.environ.get("VLLM_USE_FLASHINFER_SAMPLER")
    assert value == "0", f"VLLM_USE_FLASHINFER_SAMPLER is {value!r}, expected '0'"
    return "VLLM_USE_FLASHINFER_SAMPLER=0"


def _eval_metrics():
    """nltk / jieba / rouge-chinese are imported at the first eval step.

    train.yaml sets `eval_strategy: steps` with `eval_steps: 200`, so a missing
    one of these crashes the run ~200 optimizer steps in -- well over an hour
    of billed time on the full page set.
    """
    import jieba  # noqa: F401
    import nltk  # noqa: F401
    import rouge_chinese  # noqa: F401

    return "nltk, jieba, rouge-chinese"


def _rr_deps():
    """register_reader's runtime deps, so the private project installs --no-deps."""
    import numpy  # noqa: F401
    import PIL  # noqa: F401

    return "pillow, numpy"


# --- the model cache --------------------------------------------------------


def _hf_home():
    """HF_HOME must be set and outside /workspace (a RunPod network volume mounts over it).

    Nothing is baked, but fetch_model.sh and vllm must agree on where the checkpoint lives, or
    vllm re-downloads ~19 GB on billed time (it happened with glm-ocr-hu-env, 2026-09-19, when
    ssh sessions lost HF_HOME; start.sh now propagates it).
    """
    home = os.environ.get("HF_HOME")
    assert home, "HF_HOME is unset"
    assert not home.startswith("/workspace"), f"HF_HOME={home} would be hidden by a network volume"
    return home


def main() -> int:
    check("torch", _torch)
    check("transformers", _transformers)
    check("llamafactory", _llamafactory)
    check("vllm wheel", _vllm_present)
    check("C compiler for triton", _c_compiler)
    check("CUDA toolkit reachable", _cuda_toolkit)
    check("flashinfer sampler off", _flashinfer_sampler_disabled)
    check("qwen3_5 architecture", _qwen3_5_architecture)
    check("qwen3_5_nothink template + Qwen3.5-9B", _qwen3_5_template)
    check("vllm serves Qwen3.5", _vllm_qwen3_5)
    check("flash-linear-attention", _fla)
    check("eval metric deps", _eval_metrics)
    check("register_reader runtime deps", _rr_deps)
    check("HF_HOME", _hf_home)


    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed:")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
