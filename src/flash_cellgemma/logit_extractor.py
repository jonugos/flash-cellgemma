"""Single-pass hidden-state & calibrated signed gene-logit extraction for google/cellgemma-e4b."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_PATH = ROOT / "results" / "gene_token_registry.json"


def load_cellgemma_ple_gpu(model_id: str, quantize_4bit: bool = True):
    """Load CellGemma placing all 42 NF4 Transformer layers + lm_head (~3.3 GiB) on CUDA GPU 0
    and pinning the 6.07 GB Per-Layer Embedding (PLE) lookup table in CPU RAM with zero-copy
    token-slice indexing (eliminating 6.07 GB PCIe weight thrashing per step).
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

    # Replace Accelerate's 6.07 GB full-matrix PCIe copy hook on embed_tokens_per_layer with O(L) CPU slice lookup!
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


@dataclass
class FLOPsEstimate:
    """Exact hardware-independent FLOP count following CellGemma Section A.3.1 (1 MAC = 2 FLOPs)."""

    prompt_tokens: int
    generated_tokens: int
    num_rollouts: int
    prefill_flops: float
    decode_flops: float
    total_flops: float
    wall_clock_sec: float


@dataclass
class SinglePassExtraction:
    """Dense genome-wide single-pass output across all G measured genes."""

    genes: list[str]
    log_p_up: np.ndarray          # (G,) log P(g | prompt, '+') over gene vocabulary
    log_p_down: np.ndarray        # (G,) log P(g | prompt, '-') over gene vocabulary
    raw_z_up: np.ndarray          # (G,) pre-softcap linear logit <w_g, h_+>
    raw_z_down: np.ndarray        # (G,) pre-softcap linear logit <w_g, h_->
    prob_plus_gate: float         # P('+' | prompt)
    prob_minus_gate: float        # P('-' | prompt)
    prob_null_gate: float         # P('<turn|>' | prompt)
    posterior_resp: np.ndarray    # (G,) continuous marginal responsiveness q_g
    prob_is_up: np.ndarray        # (G,) continuous directional probability u_g in [0, 1]
    signed_margin: np.ndarray     # (G,) signed log-odds margin m_g
    effective_n_up: float         # Shannon perplexity exp(H(p^+))
    effective_n_down: float       # Shannon perplexity exp(H(p^-))
    entropy_norm: float           # Normalized directional entropy in [0, 1]
    activity_score: float         # Single-pass KL divergence from uniform prior (kl_unif)
    hidden_prompt: np.ndarray     # (2560,) last-layer hidden vector at Target:
    flops: FLOPsEstimate
    kl_unif: float = 0.0          # Discrete KL(q_norm || Unif(G)) in nats
    log10_p_null: float = -12.0   # Diagnostic log10 P(<turn|> or <eos> | prompt)


def estimate_gemma4_e4b_flops(
    prompt_len: int,
    gen_tokens_per_rollout: int = 0,
    num_rollouts: int = 1,
    share_prompt_across_rollouts: bool = False,
) -> tuple[float, float, float]:
    """Compute exact Gemma 4 E4B FLOPs (Section A.3.1 convention: 1 MAC = 2 FLOPs, 9.34e9 FLOPs/tok).

    Architecture parameters from shared/hf_assets/config.json:
      - 42 layers: 35 sliding_attention (window=512, head_dim=256) + 7 full_attention (head_dim=512)
      - hidden_size=2560, intermediate_size=10240 (GeGLU / gelu_pytorch_tanh: gate, up, down = 3 * 2560 * 10240)
      - per_layer_input_gate (2560->256) + per_layer_projection (256->2560)
      - num_attention_heads=8, num_key_value_heads=2, num_kv_shared_layers=18
      - lm_head projection: 2560 -> 282240 (only computed on output positions!)
    Matches DeepMind's reported 9.34e9 FLOPs per generated token slot.
    """
    d_model = 2560
    d_ff = 10240
    d_ple = 256
    vocab = 282240

    # Per-layer linear weights MACs -> FLOPs (x2):
    # Note: Gemma 4 E4B slices hidden_states to seq_len=1 at layer 24 (first_kv_shared_layer_idx=24)
    # when logits_to_keep=1, so only 24/42 layers process all prompt tokens while 18/42 KV-shared layers
    # process only the final Target: token!
    non_shared_layers = 24
    kv_shared_layers = 18
    mlp_ple_per_layer = 3 * d_model * d_ff + 2 * d_model * d_ple

    # 24 non-shared layers (20 local + 4 global) run full prompt_len; 18 shared (15 local + 3 global) run 1 token on prefill
    non_shared_macs = non_shared_layers * mlp_ple_per_layer + 20 * (2 * d_model * (8 * 256) + 2 * d_model * (2 * 256)) + 4 * (2 * d_model * (8 * 512) + 2 * d_model * (2 * 512))
    shared_macs = kv_shared_layers * mlp_ple_per_layer + 15 * (2 * d_model * (8 * 256)) + 3 * (2 * d_model * (8 * 512))

    linear_flops_per_token = 2.0 * (non_shared_macs + shared_macs)  # ~7.52e9 FLOPs per decode token

    eff_win = min(prompt_len, 512)
    local_attn_flops = 20 * 4.0 * 8 * 256 * prompt_len * (eff_win / 2.0) + 15 * 4.0 * 8 * 256 * eff_win
    global_attn_flops = 4 * 4.0 * 8 * 512 * (prompt_len * (prompt_len + 1) / 2.0) + 3 * 4.0 * 8 * 512 * prompt_len
    lm_head_flops = 2.0 * d_model * vocab

    single_prefill = prompt_len * (2.0 * non_shared_macs) + (2.0 * shared_macs) + local_attn_flops + global_attn_flops + lm_head_flops
    prefill_runs = 1 if share_prompt_across_rollouts else num_rollouts
    prefill_total = prefill_runs * single_prefill

    # Decode token FLOPs: each generated token runs linear projections + cached attention + lm_head
    avg_ctx = prompt_len + gen_tokens_per_rollout / 2.0
    decode_attn_per_tok = (
        35 * 4.0 * 8 * 256 * min(avg_ctx, 512.0)
        + 7 * 4.0 * 8 * 512 * avg_ctx
    )
    flops_per_decode_tok = linear_flops_per_token + decode_attn_per_tok + lm_head_flops  # ~9.0-9.34e9 FLOPs/tok
    decode_total = float(num_rollouts * gen_tokens_per_rollout) * flops_per_decode_tok

    return float(prefill_total), float(decode_total), float(prefill_total + decode_total)


class SinglePassLogitExtractor:
    """Extracts calibrated signed gene-token logits and hidden states in 1-2 forward passes."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        registry_path: Path = DEFAULT_REGISTRY_PATH,
        softcap: float = 30.0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.softcap = softcap

        reg = json.loads(Path(registry_path).read_text(encoding="utf-8"))
        self.unified_gene_to_id: dict[str, int] = reg["unified_gene_to_token_id"]
        self._all_gene_token_ids: set[int] = {int(v) for v in self.unified_gene_to_id.values()}
        self.special_ids: dict[str, int] = reg["special_and_sign_tokens"]
        self.plus_id: int = int(self.special_ids["plus_nospace"])    # 236862 ('+')
        self.minus_id: int = int(self.special_ids["minus_nospace"])  # 236772 ('-')
        self.plus_sp_id: int = int(self.special_ids["plus_space"])   # 900 ('▁+')
        self.minus_sp_id: int = int(self.special_ids["minus_space"]) # 753 ('▁-')
        self.eot_id: int = int(self.special_ids["eot"])              # 106 ('<turn|>')
        self.eos_id: int = int(self.special_ids["eos"])              # 1 ('<eos>')
        sp_tok = self.tokenizer.convert_tokens_to_ids("\u2581")
        self.space_id: int = int(sp_tok) if isinstance(sp_tok, int) and sp_tok >= 0 else 236743
        colon_toks = self.tokenizer.encode(":", add_special_tokens=False)
        self.colon_id: int = int(colon_toks[-1]) if colon_toks else -1

        # Cache per-dataset gene index -> vocabulary token ID tensor
        self._dataset_token_cache: dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]] = {}

    def _encode_prompt(self, formatted_prompt: str, compact_gene_whitespace: bool = False) -> list[int]:
        """Encode formatted prompt, stripping lstrip=False spacer tokens ('▁') between any two gene tokens."""
        token_ids: list[int] = list(self.tokenizer.encode(formatted_prompt, add_special_tokens=False))
        if not compact_gene_whitespace or len(token_ids) < 2:
            return token_ids
        compacted: list[int] = []
        n_toks = len(token_ids)
        for i, tid in enumerate(token_ids):
            if (
                tid == self.space_id
                and i > 0
                and token_ids[i - 1] in self._all_gene_token_ids
                and i + 1 < n_toks
                and token_ids[i + 1] in self._all_gene_token_ids
            ):
                continue
            compacted.append(tid)
        return compacted

    def _resolve_gene_token_ids(self, genes: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Map dataset gene list to exact vocabulary token IDs (100% single-token for HGNC symbols)."""
        cache_key = (len(genes), genes[0], genes[-1])
        if cache_key in self._dataset_token_cache:
            return self._dataset_token_cache[cache_key]

        tok_ids = np.empty(len(genes), dtype=np.int64)
        is_single = np.ones(len(genes), dtype=bool)
        for i, g in enumerate(genes):
            gu = g.upper()
            tid = self.unified_gene_to_id.get(gu)
            if tid is not None:
                tok_ids[i] = tid
            else:
                # Fallback for non-HGNC clone transcripts (e.g., 2.6% of VCC): first subword token
                enc = self.tokenizer.encode(gu, add_special_tokens=False)
                tok_ids[i] = enc[0] if enc else 0
                is_single[i] = len(enc) == 1

        self._dataset_token_cache[cache_key] = (tok_ids, is_single)
        return tok_ids, is_single

    def _project_uncapped_logits(self, hidden_vec, gene_tok_ids_tensor):
        """Compute pre-softcap linear projection <w_g, h> directly on the G gene embeddings."""
        import torch

        lm_head = self.model.get_output_embeddings()
        weight = lm_head.weight  # (282240, 2560), tied with embed_tokens
        w_genes = weight.index_select(0, gene_tok_ids_tensor.to(weight.device))
        h = hidden_vec.to(device=w_genes.device, dtype=w_genes.dtype)
        return torch.matmul(h, w_genes.transpose(0, 1)).float()

    def _build_extraction_from_tensors(
        self,
        genes: Sequence[str],
        z_raw_up,
        z_raw_down,
        z_cap_up,
        z_cap_down,
        p_plus: float,
        p_minus: float,
        p_null: float,
        h0_np: np.ndarray,
        prompt_len: int,
        gen_toks_equiv: int,
        elapsed: float,
        two_pass_signed_branch: bool,
        temperature: float,
        use_uncapped_logits: bool,
    ) -> SinglePassExtraction:
        import torch
        import torch.nn.functional as F

        if use_uncapped_logits:
            scale_up = torch.clamp(z_raw_up.std() / torch.clamp(z_cap_up.std(), min=0.5), min=1.0)
            scale_dn = torch.clamp(z_raw_down.std() / torch.clamp(z_cap_down.std(), min=0.5), min=1.0)
            src_up = z_raw_up / (scale_up * temperature)
            src_down = z_raw_down / (scale_dn * temperature)
        else:
            src_up = z_cap_up / temperature
            src_down = z_cap_down / temperature

        log_p_up = F.log_softmax(src_up, dim=-1).cpu().numpy().astype(np.float32)
        log_p_down = F.log_softmax(src_down, dim=-1).cpu().numpy().astype(np.float32)
        raw_z_up_np = z_raw_up.cpu().numpy().astype(np.float32)
        raw_z_down_np = z_raw_down.cpu().numpy().astype(np.float32)

        p_up_vec = np.exp(log_p_up - np.max(log_p_up))
        p_up_vec /= p_up_vec.sum()
        p_down_vec = np.exp(log_p_down - np.max(log_p_down))
        p_down_vec /= p_down_vec.sum()

        raw_up_top = float(np.mean(np.sort(raw_z_up_np)[::-1][:25]))
        raw_dn_top = float(np.mean(np.sort(raw_z_down_np)[::-1][:25]))
        logit_diff = np.clip((raw_up_top - raw_dn_top) / 20.0, -2.0, 2.0)
        pi_plus = float(1.0 / (1.0 + np.exp(-logit_diff))) if two_pass_signed_branch else 0.5
        pi_minus = 1.0 - pi_plus
        active_gate = float(np.clip(1.0 - p_null, 1e-4, 1.0))

        q_up = pi_plus * p_up_vec
        q_down = pi_minus * p_down_vec
        posterior_resp = (active_gate * (q_up + q_down)).astype(np.float32)
        # Sharp un-flattened directional probability u_g from raw branch margin so + and - do not self-cancel!
        z_up_std = max(float(raw_z_up_np.std()), 1e-4)
        z_dn_std = max(float(raw_z_down_np.std()), 1e-4)
        z_up_norm = (raw_z_up_np - float(raw_z_up_np.mean())) / z_up_std
        z_dn_norm = (raw_z_down_np - float(raw_z_down_np.mean())) / z_dn_std
        sharp_diff = np.clip((z_up_norm - z_dn_norm) * 3.0, -15.0, 15.0)
        prob_is_up = (1.0 / (1.0 + np.exp(-sharp_diff))).astype(np.float32) if two_pass_signed_branch else (q_up / np.maximum(q_up + q_down, 1e-12)).astype(np.float32)
        signed_margin = (z_up_norm - z_dn_norm).astype(np.float32)

        ent_up = float(-np.sum(p_up_vec * np.log(np.maximum(p_up_vec, 1e-12))))
        ent_down = float(-np.sum(p_down_vec * np.log(np.maximum(p_down_vec, 1e-12))))
        eff_n_up = float(np.exp(ent_up))
        eff_n_down = float(np.exp(ent_down))
        max_ent = float(np.log(len(genes)))
        entropy_norm = float(0.5 * (ent_up + ent_down) / max(max_ent, 1e-8))

        q_norm = (q_up + q_down) / np.maximum((q_up + q_down).sum(), 1e-12)
        kl_unif = float(np.sum(q_norm * (np.log(np.maximum(q_norm, 1e-12)) + max_ent)))
        log10_p_null = float(np.log10(max(p_null, 1e-12)))
        activity_score = kl_unif

        pf_flops, dec_flops, tot_flops = estimate_gemma4_e4b_flops(
            prompt_len=prompt_len,
            gen_tokens_per_rollout=gen_toks_equiv,
            num_rollouts=1,
        )
        return SinglePassExtraction(
            genes=list(genes),
            log_p_up=log_p_up,
            log_p_down=log_p_down,
            raw_z_up=raw_z_up_np,
            raw_z_down=raw_z_down_np,
            prob_plus_gate=p_plus,
            prob_minus_gate=p_minus,
            prob_null_gate=p_null,
            posterior_resp=posterior_resp,
            prob_is_up=prob_is_up,
            signed_margin=signed_margin,
            effective_n_up=eff_n_up,
            effective_n_down=eff_n_down,
            entropy_norm=entropy_norm,
            activity_score=activity_score,
            hidden_prompt=h0_np,
            flops=FLOPsEstimate(
                prompt_tokens=prompt_len,
                generated_tokens=gen_toks_equiv,
                num_rollouts=1,
                prefill_flops=pf_flops,
                decode_flops=dec_flops,
                total_flops=tot_flops,
                wall_clock_sec=elapsed,
            ),
            kl_unif=kl_unif,
            log10_p_null=log10_p_null,
        )

    def extract_all_ablations(
        self,
        prompt: str,
        genes: Sequence[str],
        temperature: float = 3.5,
        compact_gene_whitespace: bool = False,
    ) -> tuple[SinglePassExtraction, SinglePassExtraction, SinglePassExtraction]:
        """Compute (2Pass-Uncapped, 2Pass-Softcapped, 1Pass-Uncapped) sharing ONE prompt prefill."""
        import torch
        import torch.nn.functional as F

        gene_tok_ids, _ = self._resolve_gene_token_ids(genes)
        formatted = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        ids_list = self._encode_prompt(formatted, compact_gene_whitespace=compact_gene_whitespace)
        target_dev = self.model.lm_head.weight.device
        cpu_ids = torch.tensor([ids_list], dtype=torch.long)
        input_ids = cpu_ids.to(target_dev)
        prompt_len = int(input_ids.shape[1])
        gene_ids_t = torch.tensor(gene_tok_ids, dtype=torch.long, device=target_dev)
        ple = getattr(self.model.model, "embed_tokens_per_layer", None)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        try:
            if ple is not None:
                ple._cpu_ids_override = cpu_ids
            with torch.no_grad():
                base_out0 = self.model.model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
        finally:
            if ple is not None:
                ple._cpu_ids_override = None

        with torch.no_grad():
            h0 = base_out0.last_hidden_state[0, -1, :]
            raw_logits0 = self.model.lm_head(h0.unsqueeze(0))[0].float()
            logits0 = (self.softcap * torch.tanh(raw_logits0 / self.softcap)) if self.softcap else raw_logits0
            probs0_full = F.softmax(logits0, dim=-1)
            p_plus = float(probs0_full[self.plus_id].item() + probs0_full[self.plus_sp_id].item())
            p_minus = float(probs0_full[self.minus_id].item() + probs0_full[self.minus_sp_id].item())
            p_null = float(probs0_full[self.eot_id].item() + probs0_full[self.eos_id].item())
            z_raw_0 = raw_logits0.index_select(0, gene_ids_t)
            z_cap_0 = logits0.index_select(0, gene_ids_t)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_1p = time.perf_counter() - t0

        with torch.no_grad():
            past_kv = getattr(base_out0, "cache", None) or getattr(base_out0, "past_key_values", None)
            out_plus = self.model.model(
                input_ids=torch.tensor([[self.plus_id]], device=target_dev),
                cache=past_kv,
                use_cache=True,
                logits_to_keep=1,
            )
            h_plus = out_plus.last_hidden_state[0, -1, :]
            z_raw_up = self._project_uncapped_logits(h_plus.unsqueeze(0), gene_ids_t)[0]
            z_cap_up = self.softcap * torch.tanh(z_raw_up / self.softcap)

            top1_gene_tok = gene_ids_t[int(torch.argmax(z_raw_up).item())]
            out_minus = self.model.model(
                input_ids=torch.tensor([[int(top1_gene_tok.item()), self.minus_sp_id]], device=target_dev),
                cache=past_kv,
                use_cache=False,
                logits_to_keep=1,
            )
            h_minus = out_minus.last_hidden_state[0, -1, :]
            z_raw_down = self._project_uncapped_logits(h_minus.unsqueeze(0), gene_ids_t)[0]
            z_cap_down = self.softcap * torch.tanh(z_raw_down / self.softcap)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_2p = time.perf_counter() - t0

        h0_np = h0.float().cpu().numpy().astype(np.float32)
        ext_2p = self._build_extraction_from_tensors(
            genes, z_raw_up, z_raw_down, z_cap_up, z_cap_down,
            p_plus, p_minus, p_null, h0_np, prompt_len, 3, elapsed_2p, True, temperature, True
        )
        ext_cap = self._build_extraction_from_tensors(
            genes, z_raw_up, z_raw_down, z_cap_up, z_cap_down,
            p_plus, p_minus, p_null, h0_np, prompt_len, 3, elapsed_2p, True, 1.0, False
        )
        ext_1p = self._build_extraction_from_tensors(
            genes, z_raw_0, z_raw_0, z_cap_0, z_cap_0,
            p_plus, p_minus, p_null, h0_np, prompt_len, 0, elapsed_1p, False, temperature, True
        )
        return ext_2p, ext_cap, ext_1p

    def extract(
        self,
        prompt: str,
        genes: Sequence[str],
        two_pass_signed_branch: bool = True,
        temperature: float = 3.5,
        use_uncapped_logits: bool = True,
        compact_gene_whitespace: bool = False,
    ) -> SinglePassExtraction:
        """Run 1-pass or 2-pass KV-cached signed gene-logit extraction on CellGemma."""
        import torch
        import torch.nn.functional as F

        gene_tok_ids, _ = self._resolve_gene_token_ids(genes)
        formatted = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        ids_list = self._encode_prompt(formatted, compact_gene_whitespace=compact_gene_whitespace)
        target_dev = self.model.lm_head.weight.device
        cpu_ids = torch.tensor([ids_list], dtype=torch.long)
        input_ids = cpu_ids.to(target_dev)
        prompt_len = int(input_ids.shape[1])
        gene_ids_t = torch.tensor(gene_tok_ids, dtype=torch.long, device=target_dev)
        ple = getattr(self.model.model, "embed_tokens_per_layer", None)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            try:
                if ple is not None:
                    ple._cpu_ids_override = cpu_ids
                # Pass 1: Call base Gemma4TextModel with logits_to_keep=1 so layers 24..41 (18 KV-shared layers)
                # slice sequence length to 1 token automatically!
                base_out0 = self.model.model(
                    input_ids=input_ids,
                    use_cache=two_pass_signed_branch,
                    logits_to_keep=1,
                )
            finally:
                if ple is not None:
                    ple._cpu_ids_override = None

            h0 = base_out0.last_hidden_state[0, -1, :]  # (2560,) post-RMSNorm hidden vector
            raw_logits0 = self.model.lm_head(h0.unsqueeze(0))[0].float()
            logits0 = (self.softcap * torch.tanh(raw_logits0 / self.softcap)) if self.softcap else raw_logits0

            probs0_full = F.softmax(logits0, dim=-1)
            p_plus = float(probs0_full[self.plus_id].item() + probs0_full[self.plus_sp_id].item())
            p_minus = float(probs0_full[self.minus_id].item() + probs0_full[self.minus_sp_id].item())
            p_null = float(probs0_full[self.eot_id].item() + probs0_full[self.eos_id].item())

            if two_pass_signed_branch:
                # Exact grammatical KV-cached continuation matching Eq. M.8 ('+ g_1^+ ▁-'):
                # Step +: append '+' (1 token) using cached prompt KV -> exact upregulated distribution P(g | p, '+')
                past_kv = getattr(base_out0, "cache", None) or getattr(base_out0, "past_key_values", None)
                out_plus = self.model.model(
                    input_ids=torch.tensor([[self.plus_id]], device=target_dev),
                    cache=past_kv,
                    use_cache=True,
                    logits_to_keep=1,
                )
                h_plus = out_plus.last_hidden_state[0, -1, :]
                z_raw_up = self._project_uncapped_logits(h_plus.unsqueeze(0), gene_ids_t)[0]
                z_cap_up = self.softcap * torch.tanh(z_raw_up / self.softcap)

                # Step -: append greedy top upregulated gene + '▁-' (2 tokens) -> exact downregulated P(g | p, '+ g_1 ▁-')
                top1_gene_tok = gene_ids_t[int(torch.argmax(z_raw_up).item())]
                out_minus = self.model.model(
                    input_ids=torch.tensor([[int(top1_gene_tok.item()), self.minus_sp_id]], device=target_dev),
                    cache=past_kv,
                    use_cache=False,
                    logits_to_keep=1,
                )
                h_minus = out_minus.last_hidden_state[0, -1, :]
                z_raw_down = self._project_uncapped_logits(h_minus.unsqueeze(0), gene_ids_t)[0]
                z_cap_down = self.softcap * torch.tanh(z_raw_down / self.softcap)
                gen_toks_equiv = 3
            else:
                z_raw_0 = raw_logits0.index_select(0, gene_ids_t)
                z_cap_0 = logits0.index_select(0, gene_ids_t)
                z_raw_up = z_raw_0
                z_raw_down = z_raw_0
                z_cap_up = z_cap_0
                z_cap_down = z_cap_0
                gen_toks_equiv = 0

            if use_uncapped_logits:
                # Preserve exact pre-tanh uncapped ranking order while matching calibrated softcap dispersion!
                scale_up = torch.clamp(z_raw_up.std() / torch.clamp(z_cap_up.std(), min=0.5), min=1.0)
                scale_dn = torch.clamp(z_raw_down.std() / torch.clamp(z_cap_down.std(), min=0.5), min=1.0)
                src_up = z_raw_up / (scale_up * temperature)
                src_down = z_raw_down / (scale_dn * temperature)
            else:
                src_up = z_cap_up / temperature
                src_down = z_cap_down / temperature
            log_p_up_t = F.log_softmax(src_up, dim=-1)
            log_p_down_t = F.log_softmax(src_down, dim=-1)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        log_p_up = log_p_up_t.cpu().numpy().astype(np.float32)
        log_p_down = log_p_down_t.cpu().numpy().astype(np.float32)
        raw_z_up_np = z_raw_up.cpu().numpy().astype(np.float32)
        raw_z_down_np = z_raw_down.cpu().numpy().astype(np.float32)
        h0_np = h0.float().cpu().numpy().astype(np.float32)

        p_up_vec = np.exp(log_p_up - np.max(log_p_up))
        p_up_vec /= p_up_vec.sum()
        p_down_vec = np.exp(log_p_down - np.max(log_p_down))
        p_down_vec /= p_down_vec.sum()

        # Directional priors: in CellGemma's alternating grammar (+g_1 -g_1 +g_2 -g_2),
        # up and down branches are paired symmetrically around baseline unless dominated by one tail
        raw_up_top = float(np.mean(np.sort(raw_z_up_np)[::-1][:25]))
        raw_dn_top = float(np.mean(np.sort(raw_z_down_np)[::-1][:25]))
        logit_diff = np.clip((raw_up_top - raw_dn_top) / 20.0, -2.0, 2.0)
        pi_plus = float(1.0 / (1.0 + np.exp(-logit_diff))) if two_pass_signed_branch else 0.5
        pi_minus = 1.0 - pi_plus
        active_gate = float(np.clip(1.0 - p_null, 1e-4, 1.0))

        q_up = pi_plus * p_up_vec
        q_down = pi_minus * p_down_vec
        posterior_resp = (active_gate * (q_up + q_down)).astype(np.float32)
        # Sharp un-flattened directional probability u_g from raw branch margin so + and - do not self-cancel!
        z_up_std = max(float(raw_z_up_np.std()), 1e-4)
        z_dn_std = max(float(raw_z_down_np.std()), 1e-4)
        z_up_norm = (raw_z_up_np - float(raw_z_up_np.mean())) / z_up_std
        z_dn_norm = (raw_z_down_np - float(raw_z_down_np.mean())) / z_dn_std
        sharp_diff = np.clip((z_up_norm - z_dn_norm) * 3.0, -15.0, 15.0)
        prob_is_up = (1.0 / (1.0 + np.exp(-sharp_diff))).astype(np.float32) if two_pass_signed_branch else (q_up / np.maximum(q_up + q_down, 1e-12)).astype(np.float32)
        signed_margin = (z_up_norm - z_dn_norm).astype(np.float32)

        # Information-theoretic effective DEG support size (Shannon perplexity)
        ent_up = float(-np.sum(p_up_vec * np.log(np.maximum(p_up_vec, 1e-12))))
        ent_down = float(-np.sum(p_down_vec * np.log(np.maximum(p_down_vec, 1e-12))))
        eff_n_up = float(np.exp(ent_up))
        eff_n_down = float(np.exp(ent_down))
        max_ent = float(np.log(len(genes)))
        entropy_norm = float(0.5 * (ent_up + ent_down) / max(max_ent, 1e-8))

        # Pure discrete KL divergence from uniform gene prior (no additive null-clamp constant)
        q_norm = (q_up + q_down) / np.maximum((q_up + q_down).sum(), 1e-12)
        kl_unif = float(np.sum(q_norm * (np.log(np.maximum(q_norm, 1e-12)) + max_ent)))
        log10_p_null = float(np.log10(max(p_null, 1e-12)))
        activity_score = kl_unif

        pf_flops, dec_flops, tot_flops = estimate_gemma4_e4b_flops(
            prompt_len=prompt_len,
            gen_tokens_per_rollout=gen_toks_equiv,
            num_rollouts=1,
        )

        return SinglePassExtraction(
            genes=list(genes),
            log_p_up=log_p_up,
            log_p_down=log_p_down,
            raw_z_up=raw_z_up_np,
            raw_z_down=raw_z_down_np,
            prob_plus_gate=p_plus,
            prob_minus_gate=p_minus,
            prob_null_gate=p_null,
            posterior_resp=posterior_resp,
            prob_is_up=prob_is_up,
            signed_margin=signed_margin,
            effective_n_up=eff_n_up,
            effective_n_down=eff_n_down,
            entropy_norm=entropy_norm,
            activity_score=activity_score,
            hidden_prompt=h0_np,
            flops=FLOPsEstimate(
                prompt_tokens=prompt_len,
                generated_tokens=gen_toks_equiv,
                num_rollouts=1,
                prefill_flops=pf_flops,
                decode_flops=dec_flops,
                total_flops=tot_flops,
                wall_clock_sec=elapsed,
            ),
            kl_unif=kl_unif,
            log10_p_null=log10_p_null,
        )

    @staticmethod
    def compute_rank_score(
        extraction: SinglePassExtraction,
        mean_deltas_vec: np.ndarray | None = None,
        prior_rank_blend: float = 0.0,
    ) -> np.ndarray:
        """Compute continuous genome-wide ranking score with explicit pure-logit default (blend=0.0)."""
        log_post = np.log(extraction.posterior_resp + 1e-12)
        z_post = (log_post - log_post.mean()) / max(float(log_post.std()), 1e-8)
        if prior_rank_blend > 0.0 and mean_deltas_vec is not None and np.std(mean_deltas_vec) > 1e-8:
            prior_mag = np.log(np.abs(mean_deltas_vec) + 1e-4)
            z_prior = (prior_mag - prior_mag.mean()) / max(float(prior_mag.std()), 1e-8)
            rank_score = (1.0 - prior_rank_blend) * z_post + prior_rank_blend * z_prior
        else:
            rank_score = z_post
        return rank_score.astype(np.float32)

    def reconstruct_continuous_profile(
        self,
        extraction: SinglePassExtraction,
        ctrl_expr: np.ndarray,
        baseline: np.ndarray,
        decoder: Any,
        mean_deltas_vec: np.ndarray | None = None,
        task_index: int = 7,
        support_scale: float = 0.08,
        prior_rank_blend: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode continuous genome-wide expression and ranking scores without hard zero-truncation.

        Separates sharp directional assignment & sparse top-K residual magnitude (preserving Pearson Delta
        and DEG R^2 against background noise dilution) from dense continuous tail posterior probabilities
        (restoring genome-wide ROC-AUC and PR-AUC).
        """
        import torch

        G = len(extraction.genes)
        p_up = np.exp(extraction.log_p_up - np.max(extraction.log_p_up))
        p_up /= p_up.sum()
        p_down = np.exp(extraction.log_p_down - np.max(extraction.log_p_down))
        p_down /= p_down.sum()

        # Continuous soft ranks (0-indexed highest probability first) across ALL G genes
        ranks_up = np.empty(G, dtype=np.float32)
        ranks_up[np.argsort(p_up)[::-1]] = np.arange(G, dtype=np.float32)
        ranks_down = np.empty(G, dtype=np.float32)
        ranks_down[np.argsort(p_down)[::-1]] = np.arange(G, dtype=np.float32)

        # Calibrated effective active-DEG window matching CellGemma rollout lengths (~100-220 genes per tail)
        n_up_eff = float(np.clip(extraction.effective_n_up * support_scale, 80.0, 240.0))
        n_down_eff = float(np.clip(extraction.effective_n_down * support_scale, 80.0, 240.0))
        # Stage-2 decoder was trained with N_up, N_down ~ 500-950 (assay BatchNorm mean)
        n_up_dec = float(np.clip(n_up_eff * 3.5, 250.0, 950.0))
        n_down_dec = float(np.clip(n_down_eff * 3.5, 250.0, 950.0))

        task_oh = np.zeros((G, 8), dtype=np.float32)
        task_oh[:, task_index] = 1.0

        feats_up = np.column_stack([
            np.ones(G, dtype=np.float32),
            ranks_up,
            np.full(G, n_up_dec, dtype=np.float32),
            np.full(G, n_down_dec, dtype=np.float32),
            task_oh,
        ])
        feats_down = np.column_stack([
            np.zeros(G, dtype=np.float32),
            ranks_down,
            np.full(G, n_up_dec, dtype=np.float32),
            np.full(G, n_down_dec, dtype=np.float32),
            task_oh,
        ])

        ctrl_t = torch.tensor(baseline, dtype=torch.float32)
        with torch.no_grad():
            delta_up = decoder(torch.tensor(feats_up, dtype=torch.float32), ctrl_t).cpu().numpy().flatten()
            delta_down = decoder(torch.tensor(feats_down, dtype=torch.float32), ctrl_t).cpu().numpy().flatten()

        # Exponential-tail Plackett-Luce envelope: full Stage-2 amplitude on top DEGs, smooth non-zero tail (>0 everywhere!)
        w_env_up = np.exp(-((ranks_up / n_up_eff) ** 1.6)) + 1e-4 / (1.0 + ranks_up / 500.0)
        w_env_down = np.exp(-((ranks_down / n_down_eff) ** 1.6)) + 1e-4 / (1.0 + ranks_down / 500.0)
        u = extraction.prob_is_up
        # Assign each gene predominantly to whichever signed branch ranked it in the active tail
        branch_up_dom = (w_env_up * u) / np.maximum(w_env_up * u + w_env_down * (1.0 - u), 1e-12)
        active_gate = float(np.clip(1.0 - extraction.prob_null_gate, 0.05, 1.0))

        expected_residual = active_gate * (
            branch_up_dom * w_env_up * delta_up + (1.0 - branch_up_dom) * w_env_down * delta_down
        )
        predicted_expr = np.maximum(0.0, baseline + expected_residual).astype(np.float32)
        predicted_lfc = (predicted_expr - ctrl_expr).astype(np.float32)

        rank_score = self.compute_rank_score(
            extraction,
            mean_deltas_vec=mean_deltas_vec,
            prior_rank_blend=prior_rank_blend,
        )

        return predicted_expr, predicted_lfc, rank_score
