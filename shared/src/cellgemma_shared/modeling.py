"""Reference CellGemma helpers matching the 92-page technical report and HF release."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

MODEL_ID = "google/cellgemma-e4b"

HF_ASSETS_DIR = Path(__file__).resolve().parents[2] / "hf_assets"

DECODER_NAMES: tuple[str, ...] = (
    "dong",
    "emeraldbay",
    "hepg2",
    "jurkat",
    "k562",
    "l1000",
    "norman",
    "parse",
    "rpe1",
    "sciplex",
    "tahoe",
    "tisch",
    "vcc",
)

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def load_hf_asset_json(relative_path: str, assets_dir: Path | None = None) -> Any:
    """Load a pre-cached JSON asset from shared/hf_assets."""
    root = Path(assets_dir) if assets_dir is not None else HF_ASSETS_DIR
    with open(root / relative_path, encoding="utf-8") as f:
        return json.load(f)


def _require_torch():
    import torch
    from torch import nn

    return torch, nn


class ExpressionDecoder:  # dynamically builds nn.Module on instantiation/import when torch exists
    """Lazy wrapper factory so pure-CPU scripts without torch can still import cellgemma_shared."""

    def __new__(cls, input_dim: int, hidden_dims: Sequence[int], max_exp_arg: float = 88.0):
        torch, nn = _require_torch()

        class _ExpressionDecoderImpl(nn.Module):
            """MLP decoder predicting continuous residual expression shifts (Eq. M.9)."""

            def __init__(self, in_dim: int, h_dims: Sequence[int], exp_clamp: float):
                super().__init__()
                self.input_dim = in_dim
                self.max_exp_arg = exp_clamp
                self.bn0 = nn.BatchNorm1d(in_dim + 1)
                layers: list[nn.Module] = [self.bn0]
                d = in_dim + 1
                for h in h_dims:
                    layers.extend([nn.Linear(d, h), nn.ReLU()])
                    d = h
                self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

            def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
                eps = 1e-6
                ctrl = control_expression.view(-1, 1)
                x = self.mlp(torch.cat([features, ctrl], dim=1))
                ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
                exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
                neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
                return torch.where(x > 0, x, neg_delta) + eps

        return _ExpressionDecoderImpl(input_dim, hidden_dims, max_exp_arg)


def load_local_decoder(name: str, assets_dir: Path | None = None):
    """Load a pretrained ExpressionDecoder and mean_delta_global.json from shared/hf_assets."""
    import safetensors.torch

    root = Path(assets_dir) if assets_dir is not None else HF_ASSETS_DIR
    cfg = load_hf_asset_json(f"decoders/{name}/config.json", assets_dir=root)
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights_path = root / "decoders" / name / "model.safetensors"
    decoder.load_state_dict(safetensors.torch.load_file(str(weights_path)))
    mean_deltas = load_hf_asset_json(f"decoders/{name}/mean_delta_global.json", assets_dir=root)
    return decoder.eval(), mean_deltas


def load_control_cell(
    dataset: str,
    cell_idx: int,
    mean_deltas: Mapping[str, float],
    controls_all: Mapping[str, Any] | None = None,
    assets_dir: Path | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (genes, control_expression, mean_shift_baseline) for a cached control cell."""
    if controls_all is None:
        controls_all = load_hf_asset_json("controls_sample.json", assets_dir=assets_dir)
    controls = controls_all[dataset]
    genes = [g.upper() for g in controls["genes"]]
    cell = controls["cells"][cell_idx]
    ctrl_expr = np.array(cell["expression"], dtype=np.float32)
    upper_deltas = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([upper_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline


def top_genes(v: np.ndarray, genes: Sequence[str], k: int = 1000) -> str:
    """Format the top-k expressed genes (expression > 0), highest first, as a cell sentence."""
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(
    perturbation_text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    preamble: str = PREAMBLE,
    prior_label: str = "Mean Global prediction:",
) -> str:
    """Build the fixed CellGemma prompt template."""
    return (
        f"{preamble}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"{prior_label} {top_genes(baseline, genes)}\n"
        "Target: "
    )


def parse_genes(text: str, gene_to_idx: Mapping[str, int]) -> tuple[list[str], list[str]]:
    """Split generated residual tokens into known upregulated (+GENE) and downregulated (-GENE) lists."""
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down


def reconstruct_from_tokens(
    text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: Any,
    task_index: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct (predicted_expr, predicted_lfc) from ranked +GENE/-GENE text using ExpressionDecoder."""
    torch, _ = _require_torch()
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, gene_to_idx)
    residual_vec = np.zeros_like(baseline, dtype=np.float32)
    if up or down:
        task_oh = [0.0] * 8
        task_oh[task_index] = 1.0  # 7 corresponds to mean_global residual task
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(float(baseline[idx]))
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(feats, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr


def normalized_recovery(v_model: float, v_ctrl: float, v_upper: float) -> float:
    """Compute Normalized Recovery (Eq. M.13) between control (0) and replicate upper bound (1)."""
    denom = v_upper - v_ctrl
    if abs(denom) < 1e-12:
        return float("nan")
    return float((v_model - v_ctrl) / denom)


def benchmark_score(scores_by_setting: Mapping[str, float], n_settings: int = 32) -> float:
    """Compute Benchmark Score (Eq. M.14) averaging across all 32 settings (missing=0)."""
    return float(sum(scores_by_setting.values()) / n_settings)


def load_cellgemma_low_vram(
    model_id: str = MODEL_ID,
    quantize_4bit: bool = True,
    max_gpu_memory: str = "6GiB",
    max_cpu_memory: str = "22GiB",
):
    """Load CellGemma configured for an 8 GB VRAM GPU (e.g., RTX 5060 Laptop GPU) + 32 GB RAM.

    Uses 4-bit NF4 quantization with CPU RAM spillover so Gemma 4 E4B's Per-Layer Embedding (PLE)
    lookup tables fit comfortably without CUDA OOM.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    kwargs: dict[str, Any] = {
        "device_map": "auto",
        "max_memory": {0: max_gpu_memory, "cpu": max_cpu_memory},
        "dtype": torch.bfloat16,
        "use_kernels": False,
    }
    if quantize_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
    return tokenizer, model


def load_cellgemma_ple_gpu(model_id: str = MODEL_ID, quantize_4bit: bool = True):
    """Load CellGemma placing all 42 NF4 Transformer layers + lm_head on CUDA GPU 0
    and pinning the 6.07 GB Per-Layer Embedding (PLE) lookup table in CPU RAM with zero-copy
    token-slice indexing.
    """
    import types
    import safetensors.torch
    import torch
    import torch.nn.functional as F
    from accelerate.hooks import remove_hook_from_module
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if torch.cuda.is_available():
        ple_device_map: dict[str, int | str] = {
            "model.embed_tokens": 0,
            "model.embed_tokens_per_layer": "cpu",
            "model.per_layer_model_projection": 0,
            "model.per_layer_projection_norm": 0,
            "model.layers": 0,
            "model.norm": 0,
            "model.rotary_emb": 0,
            "lm_head": 0,
        }
        kwargs: dict[str, Any] = {
            "device_map": ple_device_map,
            "dtype": torch.bfloat16,
            "use_kernels": False,
        }
        if quantize_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                llm_int8_enable_fp32_cpu_offload=True,
                llm_int8_skip_modules=["embed_tokens_per_layer", "embed_tokens", "lm_head"],
            )
    else:
        kwargs = {"device_map": "cpu", "dtype": torch.bfloat16, "use_kernels": False}

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()

    if torch.cuda.is_available() and hasattr(model.model, "embed_tokens_per_layer"):
        ple = model.model.embed_tokens_per_layer
        cpu_weight = None
        if hasattr(ple, "_hf_hook") and getattr(ple._hf_hook, "weights_map", None) is not None:
            cpu_weight = ple._hf_hook.weights_map["weight"].detach().to("cpu", dtype=torch.bfloat16)
        remove_hook_from_module(ple)
        if cpu_weight is None or cpu_weight.is_meta:
            shard2 = Path(model_id) / "model-00002-of-00003.safetensors"
            with safetensors.torch.safe_open(str(shard2), framework="pt", device="cpu") as sf:
                cpu_weight = sf.get_tensor("model.embed_tokens_per_layer.weight").to(torch.bfloat16)
        ple.weight = torch.nn.Parameter(cpu_weight, requires_grad=False)
        scale_val = float(ple.scalar_embed_scale)

        def _fast_cpu_ple_forward(self_mod, input_ids: torch.Tensor) -> torch.Tensor:
            override = getattr(self_mod, "_cpu_ids_override", None)
            if override is not None and tuple(override.shape) == tuple(input_ids.shape):
                ids_cpu = override
            else:
                ids_cpu = input_ids.to("cpu")
            out_cpu = F.embedding(ids_cpu, self_mod.weight, self_mod.padding_idx)
            return (out_cpu * scale_val).to(device=input_ids.device, dtype=torch.bfloat16, non_blocking=True)

        ple.forward = types.MethodType(_fast_cpu_ple_forward, ple)

    return tokenizer, model
