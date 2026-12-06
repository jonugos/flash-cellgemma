"""Verify 4-bit NF4 loading of google/cellgemma-e4b and 1-condition single-pass vs rollout probe on RTX 5060."""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(ROOT / "shared" / "src"))

from cellgemma_shared.modeling import load_local_decoder, reconstruct_from_tokens
from flash_cellgemma.logit_extractor import SinglePassLogitExtractor, load_cellgemma_ple_gpu

MODEL_DIR = str(ROOT / "shared" / "data_cache" / "cellgemma_weights")
DATA_DIR = ROOT / "data"


def main() -> None:
    t0 = time.time()
    tokenizer, model = load_cellgemma_ple_gpu(model_id=MODEL_DIR, quantize_4bit=True)
    print(
        f"Loaded model in {time.time()-t0:.1f}s | GPU mem={torch.cuda.memory_allocated(0)/1024**3:.2f} GiB | "
        f"hf_device_map keys={list(getattr(model, 'hf_device_map', {}).items())[:8]}",
        flush=True,
    )

    with open(DATA_DIR / "curated_eval_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    rec = [r for r in bundle["records"] if r["split"] == "test" and r["is_active"] == 1][0]
    genes = rec.get("genes_override", bundle["tahoe_genes"])
    dec, md = load_local_decoder(rec["dataset"])

    ext = SinglePassLogitExtractor(model=model, tokenizer=tokenizer)
    # Warmup
    _ = ext.extract(rec["prompt"], genes, two_pass_signed_branch=True)
    # Timed 2-pass & 1-pass
    res2 = ext.extract(rec["prompt"], genes, two_pass_signed_branch=True)
    res1 = ext.extract(rec["prompt"], genes, two_pass_signed_branch=False)
    pred_expr, pred_lfc, rank_sc = ext.reconstruct_continuous_profile(res2, rec["ctrl_expr"], rec["baseline"], dec)
    print(
        f"SinglePass probe OK [{rec['perturbation']}]: prompt_toks={res2.flops.prompt_tokens}, "
        f"1Pass={res1.flops.wall_clock_sec:.3f}s, 2Pass={res2.flops.wall_clock_sec:.3f}s, "
        f"p_plus={res2.prob_plus_gate:.4f}, p_minus={res2.prob_minus_gate:.4f}, p_null={res2.prob_null_gate:.5f}, "
        f"N_up_eff={res2.effective_n_up:.1f}, N_dn_eff={res2.effective_n_down:.1f}",
        flush=True,
    )

    # Timed 1 rollout of model.generate (max_new_tokens=256)
    formatted = f"<bos><|turn>user\n{rec['prompt']}<turn|>\n<|turn>model\n"
    inp_dev = next(iter(model.parameters())).device
    inputs = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(inp_dev)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    torch.cuda.synchronize()
    tg = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[tokenizer.eos_token_id, eot_id],
        )
    torch.cuda.synchronize()
    dt_g = time.perf_counter() - tg
    gen_ids = out[0, inputs["input_ids"].shape[1] :]
    txt = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    ar_expr, _ = reconstruct_from_tokens(txt, genes, rec["ctrl_expr"], rec["baseline"], dec)
    print(f"AR M=1 rollout (n_gen={len(gen_ids)} toks): {dt_g:.2f}s | sample: {txt[:140]}", flush=True)


if __name__ == "__main__":
    main()
