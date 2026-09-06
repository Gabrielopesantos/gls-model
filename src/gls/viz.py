"""Architecture inspection: a per-layer table (``torchinfo``) and an optional
module diagram (``torchview``), both driven straight off ``gls.model.PRESETS``.

Neither library is a runtime dependency - they live in the ``viz`` group
(``uv sync --group viz``), and each entry point fails with an install hint when
its backend is missing, the same way ``gls.evaluate`` treats ``lm-eval`` and
``transformers``.

This is the per-layer shape and parameter view. torchinfo's "Estimated Total
Size" footer is stripped (:func:`_strip_size_footer`) - it sums every module
output tensor in fp32 and models neither autocast nor SDPA nor compile fusion,
so it overestimates training residency by ~1.8x. In its place the note prints
:func:`gls.model.training_memory`, an enumerated saved-activation estimate
calibrated to the measured ``train/peak_mem_gib``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from gls.model import PRESETS, ModelConfig, build_model, kv_bytes_per_token, training_memory


def _note(msg: str) -> None:
    print(f"[viz] {msg}", file=sys.stderr)


def _strip_size_footer(rendered: str) -> str:
    """Drop torchinfo's trailing four-line size block (Input size / Forward-
    backward pass size / Params size / Estimated Total Size). It is computed by
    summing every module output tensor in fp32 - see the module docstring -
    and :func:`gls.model.training_memory` replaces it in the note. Raises if
    torchinfo's format shifts, so a version bump fails loudly rather than
    silently reprinting the footer."""
    lines = rendered.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("Input size"):
            return "\n".join(lines[:i])  # lines[:i] ends with the divider after mult-adds
    raise RuntimeError(
        "torchinfo summary has no 'Input size' footer line; viz._strip_size_footer needs a look"
    )


def _resolve(tier: str) -> ModelConfig:
    if tier not in PRESETS:
        raise SystemExit(f"unknown tier {tier!r}; choose from {list(PRESETS)}")
    return PRESETS[tier]


def summary(tier: str, *, batch_size: int = 8, block_size: int | None = None) -> None:
    """Print ``torchinfo.summary`` for a preset at a concrete ``(batch, seq)``."""
    try:
        from torchinfo import summary as ti_summary  # pyright: ignore[reportMissingImports]
    except ImportError:
        raise SystemExit("torchinfo not installed - run `uv sync --group viz`") from None

    cfg = _resolve(tier)
    seq = block_size or cfg.max_seq_len
    model = build_model(tier).eval()
    ids = torch.zeros(batch_size, seq, dtype=torch.long)  # real token ids, not floats

    stats = ti_summary(
        model,
        input_data=ids,
        col_names=("input_size", "output_size", "num_params", "params_percent"),
        depth=3,
        verbose=0,
    )
    print(_strip_size_footer(str(stats)))
    # torchinfo's "Total params" counts the tied lm_head separately from the
    # embedding - num_parameters() dedupes, and is the number the tier tables use.
    n = model.num_parameters()
    _note(
        f"tier={tier}  batch={batch_size}  block_size={seq}  "
        f"params={n:,} (tied; torchinfo's total double-counts the embedding)  "
        f"KV={kv_bytes_per_token(cfg) / 1024:.1f} KiB/token"
    )
    g = training_memory(cfg, batch_size=batch_size, seq_len=seq, n_params=n).as_gib()
    _note(
        f"train VRAM estimate (full AdamW, compile): {g['total']:.1f} GiB  =  "
        f"residency {g['residency']:.1f} (weights {g['weights']:.1f} + grads {g['grads']:.1f} "
        f"+ moments {g['optimizer']:.1f})  +  activations {g['activations']:.1f}  +  "
        f"logits {g['logits']:.1f}  +  overhead {g['overhead']:.1f}"
    )
    _note(
        "size a rental from the run's train/peak_mem_gib once it exists; this estimate is the "
        "before-you-rent number and errs a few percent high"
    )


def graph(
    tier: str, out: str | Path, *, batch_size: int = 1, block_size: int | None = None
) -> None:
    """Render a module diagram to ``out`` (extension picks the format). Needs the
    ``graphviz`` binary on PATH as well as the ``torchview`` package."""
    try:
        from torchview import draw_graph  # pyright: ignore[reportMissingImports]
    except ImportError:
        raise SystemExit("torchview not installed - run `uv sync --group viz`") from None

    cfg = _resolve(tier)
    seq = block_size or cfg.max_seq_len
    ids = torch.zeros(batch_size, seq, dtype=torch.long)
    out = Path(out)

    drawing = draw_graph(
        build_model(tier).eval(),
        input_data=ids,
        graph_name=out.stem,
        expand_nested=True,
        depth=3,
    )
    try:
        drawing.visual_graph.render(
            out.with_suffix(""), format=out.suffix.lstrip(".") or "svg", cleanup=True
        )
    except Exception as exc:  # graphviz raises ExecutableNotFound from a deep import
        if "dot" in str(exc) or "ExecutableNotFound" in type(exc).__name__:
            raise SystemExit(
                "graphviz binary not found - `dot` must be on PATH (devenv.nix adds it)"
            ) from None
        raise
    _note(f"wrote {out}")
