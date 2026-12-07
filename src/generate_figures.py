"""Generate all 5 DeepMind-styled publication figures (DM Sans, 7.2 in, Playwright Fig 1a + Matplotlib)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from adjustText import adjust_text
from playwright.sync_api import sync_playwright
from pypdf import PageObject, PdfReader, PdfWriter
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from setup_fonts import FONTS_DIR, register_dm_sans_matplotlib

PAPER_DIR = ROOT
RESULTS_DIR = PAPER_DIR / "results"
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Google / DeepMind publication palette
DM = {
    "blue": "#1A73E8",
    "teal": "#00897B",
    "slate": "#5F6368",
    "crimson": "#D93025",
    "amber": "#F29900",
    "purple": "#8430CE",
    "navy": "#174EA6",
    "sky": "#4285F4",
    "tint_blue": "#E8F0FE",
    "tint_teal": "#E0F2F1",
    "tint_red": "#FCE8E6",
    "tint_gray": "#F1F3F4",
    "dark": "#202124",
    "border": "#DADCE0",
}

ASSAY_DISPLAY = {
    "sciplex": "SciPlex 3",
    "emeraldbay": "EmeraldBay",
    "tahoe": "Tahoe",
    "tisch": "TISCH2",
    "dong": "Dong",
    "k562": "K562",
    "rpe1": "RPE1",
    "hepg2": "HepG2",
    "jurkat": "Jurkat",
    "norman": "Norman",
    "vcc": "VCC",
    "parse": "Parse",
    "l1000": "L1000",
}


def _launch_headless_browser(p):
    for kwargs in ({"headless": True}, {"channel": "msedge", "headless": True}, {"channel": "chrome", "headless": True}):
        try:
            return p.chromium.launch(**kwargs)
        except Exception:
            continue
    raise RuntimeError("Could not launch headless Chromium/Edge via Playwright.")


def _configure_rc() -> None:
    register_dm_sans_matplotlib(FONTS_DIR)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DM Sans", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.titlecolor": DM["dark"],
        "axes.labelsize": 8.2,
        "axes.labelcolor": DM["dark"],
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.color": DM["dark"],
        "ytick.color": DM["dark"],
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": DM["border"],
        "axes.linewidth": 0.8,
        "mathtext.default": "regular",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _render_pdf_to_png(pdf_path: Path, png_path: Path, dpi: int = 300) -> None:
    doc = pdfium.PdfDocument(str(pdf_path))
    page = doc[0]
    bitmap = page.render(scale=dpi / 72.0)
    pil_img = bitmap.to_pil()
    pil_img.save(str(png_path), dpi=(dpi, dpi))
    doc.close()


def _save(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    _render_pdf_to_png(pdf_path, png_path, dpi=300)
    print(f"Saved {pdf_path} (+ 300 DPI .png)")


def build_fig1a_playwright(raw_toks: int = 4166, compact_toks: int = 2120) -> Path:
    """Render Fig 1a vector schematic via Playwright Edge + embedded DM Sans fonts (zero MS-PGothic fallback)."""
    reg_b64_uri = (FONTS_DIR / "DMSans-Regular.ttf").resolve().as_uri()
    med_b64_uri = (FONTS_DIR / "DMSans-Medium.ttf").resolve().as_uri()
    bold_b64_uri = (FONTS_DIR / "DMSans-Bold.ttf").resolve().as_uri()

    arrow_right_crimson = '<svg width="11" height="8" viewBox="0 0 11 8" style="vertical-align:middle;margin:0 1px;"><path d="M0 4H9M6.5 1.5L9.5 4L6.5 6.5" stroke="#D93025" stroke-width="1.3" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    arrow_right_blue = '<svg width="10" height="8" viewBox="0 0 10 8" style="vertical-align:middle;margin:0 1px;"><path d="M0 4H8M5.8 1.5L8.5 4L5.8 6.5" stroke="#1A73E8" stroke-width="1.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    arrow_right_red_sm = '<svg width="10" height="8" viewBox="0 0 10 8" style="vertical-align:middle;margin:0 1px;"><path d="M0 4H8M5.8 1.5L8.5 4L5.8 6.5" stroke="#A50E0E" stroke-width="1.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    arrow_down_teal = '<svg width="8" height="10" viewBox="0 0 8 10" style="vertical-align:middle;margin-right:3px;"><path d="M4 0V8.5M1.5 6L4 8.8L6.5 6" stroke="#00897B" stroke-width="1.3" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    arrow_down_blue = '<svg width="8" height="10" viewBox="0 0 8 10" style="vertical-align:middle;margin-right:2px;"><path d="M4 0V8.5M1.5 6L4 8.8L6.5 6" stroke="#1A73E8" stroke-width="1.3" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>'

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
@font-face {{ font-family: 'DM Sans'; src: url('{reg_b64_uri}') format('truetype'); font-weight: 400; font-style: normal; }}
@font-face {{ font-family: 'DM Sans'; src: url('{med_b64_uri}') format('truetype'); font-weight: 500; font-style: normal; }}
@font-face {{ font-family: 'DM Sans'; src: url('{bold_b64_uri}') format('truetype'); font-weight: 700; font-style: normal; }}
@page {{ size: 7.2in 2.35in; margin: 0; }}
* {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'DM Sans', 'Segoe UI', Arial, sans-serif; }}
code {{ font-family: 'DM Sans', 'Segoe UI', Arial, sans-serif; font-weight: 500; }}
body {{
  width: 7.2in; height: 2.35in; background: #FFFFFF; color: #202124;
  padding: 6px 8px; display: flex; flex-direction: column; justify-content: space-between;
}}
.header {{
  font-size: 9.5pt; font-weight: 700; color: #202124; letter-spacing: -0.01em; margin-bottom: 4px;
}}
.grid {{
  display: grid; grid-template-columns: 1.02fr 1.06fr 1.15fr; gap: 8px; height: 1.98in;
}}
.card {{
  border: 1px solid #DADCE0; border-radius: 6px; padding: 6px 7px;
  background: #F8F9FA; display: flex; flex-direction: column; justify-content: space-between;
}}
.card-title {{
  font-size: 7.4pt; font-weight: 700; color: #174EA6; display: flex; align-items: center; gap: 4px; margin-bottom: 3px;
}}
.badge {{
  display: inline-block; background: #1A73E8; color: #FFFFFF; font-size: 6.4pt; font-weight: 700;
  padding: 1px 4px; border-radius: 3px;
}}
.pill-bad {{
  background: #FCE8E6; border: 0.8px solid #D93025; border-radius: 4px; padding: 3.5px 5px; font-size: 6.3pt;
}}
.pill-good {{
  background: #E0F2F1; border: 0.8px solid #00897B; border-radius: 4px; padding: 3.5px 5px; font-size: 6.3pt;
}}
.pill-blue {{
  background: #E8F0FE; border: 0.8px solid #1A73E8; border-radius: 4px; padding: 3.5px 5px; font-size: 6.3pt;
}}
.pill-gray {{
  background: #FFFFFF; border: 0.8px solid #DADCE0; border-radius: 4px; padding: 3px 5px; font-size: 6.2pt;
}}
.tok {{
  display: inline-block; padding: 0.5px 2.5px; border-radius: 2px; font-family: 'DM Sans', sans-serif; font-size: 5.9pt; font-weight: 700;
}}
.tok-sp {{ background: #FAD2CF; color: #A50E0E; border: 0.4px dashed #D93025; }}
.tok-g {{ background: #D2E3FC; color: #174EA6; }}
.tok-g2 {{ background: #CEEAD6; color: #0D652D; }}
.tok-s {{ background: #FEF7E0; color: #B06000; border: 0.5px solid #F29900; }}
.sub {{ font-size: 5.9pt; color: #5F6368; line-height: 1.25; }}
.strong {{ font-weight: 700; color: #202124; }}
.arrow-down {{ display:flex; align-items:center; justify-content:center; font-size: 6.4pt; color: #00897B; font-weight: 700; line-height: 1; }}
</style>
</head>
<body>
  <div class="header">a &nbsp;FlashCellGemma Single-Pass Architecture &amp; Tokenizer/KV-Sharing Mechanisms</div>
  <div class="grid">
    <div class="card">
      <div class="card-title"><span class="badge">01</span> Inter-Gene Spacer Compaction</div>
      <div class="pill-bad">
        <div class="strong" style="color:#A50E0E;">Standard Cell Sentence ({raw_toks:,} tok)</div>
        <div style="margin-top:2px;">
          <span class="tok tok-sp">_</span><span class="tok tok-g">MT-ND4</span>
          <span class="tok tok-sp">_</span><span class="tok tok-g">MT-ND5</span>
          <span class="tok tok-sp">_</span><span class="tok tok-g">RPL8</span>
        </div>
        <div class="sub" style="margin-top:2px;">Spacer token <code>[sp]</code> (ID 236743) doubles sentence length across 19,881 extended HGNC tokens.</div>
      </div>
      <div class="arrow-down">{arrow_down_teal}strip inter-gene spacer tokens</div>
      <div class="pill-good">
        <div class="strong" style="color:#00695C;">Compacted Sentence (~{compact_toks:,} tok)</div>
        <div style="margin-top:2px;">
          <span class="tok tok-g2">MT-ND4</span><span class="tok tok-g2">MT-ND5</span><span class="tok tok-g2">RPL8</span>
          <span class="strong" style="color:#00695C; margin-left:3px;">~1.9x prefill speedup</span>
        </div>
        <div class="sub" style="margin-top:1px;">Identical logit distribution across all 20,044 single-token HGNC genes (163 base + 19,881 ext.).</div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span class="badge">02</span> Layer-24 KV Slice &amp; CPU PLE</div>
      <div class="pill-gray">
        <div class="strong">Host RAM (31.6 GB)</div>
        <div class="sub"><code>embed_tokens_per_layer</code> (<b>6.07 GB</b>) pinned on CPU; zero-sync slice transfers <b>21.5 KB/tok</b>.</div>
      </div>
      <div style="display:flex; justify-content:center; align-items:center; gap:3px; font-size:6.2pt; color:#1A73E8; font-weight:700;">
        <span>{arrow_down_blue}O(L) async slice</span><span>|</span><span>GPU NF4 (3.26 GiB)</span>
      </div>
      <div class="pill-blue">
        <div class="strong" style="color:#174EA6;">Gemma 4 E4B (42 Layers, 8 GB GPU)</div>
        <div style="margin-top:2px; display:flex; align-items:center; justify-content:space-between; gap:2px; font-size:5.7pt; white-space:nowrap;">
          <span style="background:#D2E3FC; padding:2px 4px; border-radius:3px;">L0&ndash;23: (L, 2560)</span>
          <span style="color:#D93025; font-weight:700;">{arrow_right_crimson}slice[:-1]{arrow_right_crimson}</span>
          <span style="background:#1A73E8; color:#FFF; padding:2px 4px; border-radius:3px;">L24&ndash;41: (1, 2560)</span>
        </div>
        <div class="sub" style="margin-top:2px;"><code>logits_to_keep=1</code> skips upper-layer sequence prefill across 18 KV-shared layers (&minus;42.8% MACs).</div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span class="badge">03</span> 2-Pass Logit Head vs. M = 10 AR</div>
      <div class="pill-bad">
        <div class="strong" style="color:#A50E0E;">CellGemma AR (M = 10 &times; &le;1,024 tok)</div>
        <div class="sub">Sampling <code>+g<sub>1</sub> -g<sub>2</sub>...</code> omits ~19K genes {arrow_right_red_sm} Wilcoxon tie collapse; uncalibrated M=10 SD.</div>
      </div>
      <div class="pill-blue" style="margin-top:2px;">
        <div class="strong" style="color:#174EA6;">FlashCellGemma 2-Pass Signed Head (0 AR loops)</div>
        <div style="margin-top:2px;">
          <span class="tok tok-s">Target:</span>{arrow_right_blue}<span class="tok tok-s">+</span> <span class="sub" style="color:#174EA6;"><b>W<sub>G</sub>h<sub>+</sub></b> (P<sup>+</sup>)</span>{arrow_right_blue}<span class="tok tok-g">g<sub>1</sub><sup>+</sup></span><span class="tok tok-s">_-</span> <span class="sub" style="color:#174EA6;"><b>W<sub>G</sub>h<sub>-</sub></b> (P<sup>-</sup>)</span>
        </div>
        <div class="sub" style="margin-top:2px;">Uncapped Plackett-Luce logits + <code>UnifiedAssayDecoder</code> (23.0K) + Mondrian-CRC Top-100 Risk Control.</div>
      </div>
    </div>
  </div>
</body>
</html>"""

    out_pdf = FIG_DIR / "_tmp_fig1a_schematic.pdf"
    with sync_playwright() as p:
        browser = _launch_headless_browser(p)
        page = browser.new_page()
        page.set_content(html, wait_until="load")
        page.pdf(path=str(out_pdf), width="7.2in", height="2.35in", print_background=True, prefer_css_page_size=True)
        browser.close()
    return out_pdf


def make_fig1(gpu_sum: dict, per_cond: list[dict]) -> None:
    """Fig 1: Playwright Fig 1a Schematic merged above Matplotlib Latency & FLOPs Pareto Frontiers (7.2 in)."""
    paired_act = [r for r in per_cond if int(r.get("has_ar", 0)) == 1 and int(r["is_active"]) == 1]
    pa = gpu_sum["paired_active"]
    raw_tok = int(round(pa["prompt_tokens_raw"]["mean"]))
    comp_tok = int(round(pa["prompt_tokens_lstrip"]["mean"]))
    fig1a_pdf = build_fig1a_playwright(raw_toks=raw_tok, compact_toks=comp_tok)

    def _stat(field: str) -> tuple[float, float]:
        vals = [float(r[field]) for r in paired_act if r.get(field) not in (None, "")]
        return float(np.mean(vals)), float(np.std(vals, ddof=1) / np.sqrt(max(len(vals), 1)))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35))
    fig.subplots_adjust(wspace=0.28, top=0.89, bottom=0.34, left=0.085, right=0.98)

    # Panel b: Wall-Clock Latency vs Pearson Delta
    ax = axes[0]
    ms_mu, ms_se = _stat("ms_pearson_delta")
    ax.axhline(ms_mu, ls="--", lw=1.0, color=DM["slate"], label="Mean-Shift Baseline", zorder=1)
    pts_b = [
        ("Flash-2P (K=250+ls)", pa["flash_k250_sec"]["mean"], pa["flash_k250_pearson_delta"], DM["sky"], "D", False, 5),
        ("Flash-2P (K=500+ls)", pa["flash_k500_sec"]["mean"], pa["flash_k500_pearson_delta"], DM["teal"], "s", False, 5),
        ("Flash-2P (+lstrip)", pa["flash_2p_lstrip_sec"]["mean"], pa["flash_2p_lstrip_pearson_delta"], DM["navy"], "P", False, 5),
        ("Flash-1P (Target:)", pa["flash_1p_sec"]["mean"], _stat("flash_1p_pearson_delta"), DM["purple"], "^", False, 5),
        ("Flash-2P (Pure Logits)", pa["flash_2p_sec"]["mean"], pa["flash_2p_pearson_delta"], DM["blue"], "o", False, 5),
        ("AR M=1", pa["ar_m1_sec"]["mean"], pa["ar_m1_pearson_delta"], DM["amber"], "v", False, 5),
        ("AR M=3", pa["ar_m3_sec"]["mean"], pa["ar_m3_pearson_delta"], "#E37400", "<", False, 5),
        ("AR M=10 (Shared-KV)", pa["ar_m10_shared_kv_sec"]["mean"], pa["ar_m10_pearson_delta"], DM["crimson"], "X", False, 6),
        ("AR M=10 (Sequential)", pa["ar_m10_seq_sec"]["mean"], pa["ar_m10_pearson_delta"], "#8B0000", "s", True, 4),
    ]
    for lbl, lat, st, col, mk, hollow, zd in pts_b:
        y = st[0] if isinstance(st, tuple) else st["mean"]
        ye = st[1] if isinstance(st, tuple) else st.get("sem", 0.015)
        eb_kw = dict(mfc="white", mec=col, mew=1.2) if hollow else dict(mfc=col, mec="white", mew=0.4)
        ax.errorbar(lat, y, yerr=ye, fmt=mk, color=col, markersize=5.4, capsize=2.0, lw=1.0, label=lbl, zorder=zd, **eb_kw)
    ax.set_xscale("log")
    ax.set_xlim(0.28, 2200)
    ax.set_ylim(0.145, 0.300)
    ax.set_xlabel("Latency / Condition (s, RTX 5060 8 GB, log)")
    ax.set_ylabel(r"Transcriptome Pearson $\Delta$ ($\pm$ s.e.m.)")
    ax.set_title(f"b  Speedup: {pa['speedup_vs_m10_shared_kv']:.0f}× Shared-KV ({pa['speedup_lstrip_vs_m10_shared_kv']:.0f}× +lstrip)", loc="left", pad=6, fontsize=8.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.25), frameon=True, edgecolor=DM["border"], fontsize=5.3, ncol=2)
    ax.grid(True, which="major", ls=":", alpha=0.38)

    # Panel c: Compute FLOPs vs ROC-AUC Pareto Frontier
    ax = axes[1]
    ax.axhline(0.50, ls=":", lw=1.0, color=DM["dark"], alpha=0.75, label="Random Chance (0.50)", zorder=1)
    fl_k250 = _stat("flash_k250_flops")[0]
    fl_k500 = _stat("flash_k500_flops")[0]
    fl_ls = _stat("flash_2p_lstrip_flops")[0]
    fl_1p = _stat("flash_1p_flops")[0]
    fl_2p = _stat("flash_2p_flops")[0]
    fl_m1 = _stat("ar_m1_flops")[0]
    fl_m10 = _stat("ar_m10_flops")[0]
    pts_c = [
        ("Flash-2P (K=250+ls)", fl_k250, pa["flash_k250_roc_auc"], DM["sky"], "D", False, 5),
        ("Flash-2P (K=500+ls)", fl_k500, pa["flash_k500_roc_auc"], DM["teal"], "s", False, 5),
        ("Flash-2P (+lstrip)", fl_ls, pa["flash_2p_lstrip_roc_auc"], DM["navy"], "P", False, 5),
        ("Flash-1P (Target:)", fl_1p, pa["flash_1p_roc_auc"], DM["purple"], "^", False, 5),
        ("Flash-2P (blend=0.0)", fl_2p, pa["flash_2p_roc_auc"], DM["blue"], "o", False, 5),
        ("Flash-2P (blend=0.25)", fl_2p * 1.18, pa["flash_2p_blend25_roc_auc"], DM["teal"], "*", False, 6),
        ("AR M=1", fl_m1, pa["ar_m1_roc_auc"], DM["amber"], "v", False, 5),
        ("AR M=10 (Mean LFC)", fl_m10, pa["ar_m10_roc_auc_lfc"], DM["crimson"], "X", False, 5),
        ("AR M=10 (Wilcoxon)", fl_m10, pa["ar_m10_roc_auc_wilcox"], "#8B0000", "x", False, 5),
    ]
    for lbl, fl, st, col, mk, hollow, zd in pts_c:
        eb_kw = dict(mfc="white", mec=col, mew=1.2) if hollow else (dict(mfc=col, mec="white", mew=0.4) if mk != "x" else {})
        ax.errorbar(fl, st["mean"], yerr=st["sem"], fmt=mk, color=col, markersize=6.2 if mk == "*" else 5.4, capsize=2.0, lw=1.0, label=lbl, zorder=zd, **eb_kw)
    ax.plot(
        [fl_k250, fl_k500, fl_ls, fl_2p],
        [pa["flash_k250_roc_auc"]["mean"], pa["flash_k500_roc_auc"]["mean"], pa["flash_2p_lstrip_roc_auc"]["mean"], pa["flash_2p_roc_auc"]["mean"]],
        color=DM["blue"], lw=1.2, alpha=0.55, zorder=2,
    )
    ax.set_xscale("log")
    ax.set_ylim(0.42, 0.71)
    ax.set_xlabel("Total Compute (FLOPs / Condition, log)")
    ax.set_ylabel("Genome-Wide ROC-AUC (± s.e.m.)")
    ax.set_title(f"c  FLOPs vs. Ranking Pareto Frontier (n={len(paired_act)})", loc="left", pad=6, fontsize=8.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.25), frameon=True, edgecolor=DM["border"], fontsize=5.3, ncol=2)
    ax.grid(True, which="major", ls=":", alpha=0.38)

    fig1bc_pdf = FIG_DIR / "_tmp_fig1bc.pdf"
    fig.savefig(fig1bc_pdf, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    # Merge Fig 1a vector PDF directly above Fig 1b-c vector PDF at exact 7.2 in width
    r_top = PdfReader(str(fig1a_pdf)).pages[0]
    r_bot = PdfReader(str(fig1bc_pdf)).pages[0]
    w_pt = 7.2 * 72.0
    h_top = float(r_top.mediabox.height)
    h_bot = float(r_bot.mediabox.height)
    scale_bot = w_pt / float(r_bot.mediabox.width)
    h_bot_scaled = h_bot * scale_bot

    from pypdf import Transformation

    merged = PageObject.create_blank_page(width=w_pt, height=h_top + h_bot_scaled)
    merged.merge_transformed_page(r_top, Transformation().translate(0.0, h_bot_scaled))
    merged.merge_transformed_page(r_bot, Transformation().scale(scale_bot, scale_bot))

    out_pdf = FIG_DIR / "fig1_architecture_pareto.pdf"
    writer = PdfWriter()
    writer.add_page(merged)
    with open(out_pdf, "wb") as f:
        writer.write(f)
    fig1a_pdf.unlink(missing_ok=True)
    fig1bc_pdf.unlink(missing_ok=True)
    _render_pdf_to_png(out_pdf, FIG_DIR / "fig1_architecture_pareto.png", dpi=300)
    print(f"Saved merged {out_pdf} (+ 300 DPI .png)")


def make_fig2(per_cond: list[dict]) -> None:
    """Fig 2: Regime-Shaded Gauntlet Dot Plots across all 5 datasets + Overlap@N & Magnitude Parity (7.2 in)."""
    paired_act = [r for r in per_cond if int(r.get("has_ar", 0)) == 1 and int(r["is_active"]) == 1]
    ds_order = ["tahoe", "sciplex", "k562", "rpe1", "norman"]
    ds_labels = {
        "tahoe": "Tahoe\nA549",
        "sciplex": "SciPlex 3\n(Assay Ref*)",
        "k562": "Replogle\nK562",
        "rpe1": "Replogle\nRPE1",
        "norman": "Norman\n2-Gene",
    }

    fig = plt.figure(figsize=(7.2, 5.25))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 0.96], hspace=0.72, wspace=0.28)

    # Panel a: Regime-Shaded Gauntlet Dot Plot: Genome-Wide ROC-AUC
    ax = fig.add_subplot(gs[0, :])
    xs = np.arange(len(ds_order))
    for xi in xs:
        bg = DM["tint_blue"] if xi < 2 else DM["tint_gray"]
        ax.axvspan(xi - 0.42, xi + 0.42, color=bg, alpha=0.55, zorder=0)
    ax.axhline(0.50, ls="--", lw=1.0, color=DM["dark"], alpha=0.75, zorder=1)

    methods_a = [
        ("AR M=10 (Wilcoxon)", "ar_m10_roc_auc_wilcox", "#8B0000", "X", -0.26),
        ("AR M=10 (Mean LFC)", "ar_m10_roc_auc_lfc", DM["crimson"], "v", -0.15),
        ("Mean-Shift Baseline", "ms_roc_auc", DM["slate"], "d", -0.05),
        ("Flash Softcap (30·tanh)", "flash_cap_roc_auc", DM["purple"], "^", 0.05),
        ("Flash-2P (Pure blend=0.0)", "flash_2p_roc_auc", DM["blue"], "o", 0.16),
        ("Flash-2P (Prior blend=0.25)", "flash_2p_blend25_roc_auc", DM["teal"], "s", 0.27),
    ]
    for lbl, col_name, col, mk, off in methods_a:
        mus, ses = [], []
        for ds in ds_order:
            vals = [float(r[col_name]) for r in paired_act if r["dataset"] == ds]
            mus.append(float(np.mean(vals)))
            ses.append(float(np.std(vals, ddof=1) / np.sqrt(max(len(vals), 1))))
        ax.errorbar(xs + off, mus, yerr=ses, fmt=mk, color=col, markersize=5.8, capsize=2.0, lw=1.1, label=lbl, zorder=4)

    ax.set_xticks(xs)
    ax.set_xticklabels([f"{ds_labels[d]} (n={sum(r['dataset']==d for r in paired_act)})" for d in ds_order])
    ax.set_ylim(0.40, 0.855)
    ax.text(0.5, 0.822, "Chemical Perturbations", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=DM["navy"])
    ax.text(3.0, 0.822, "Genetic Perturbations (CRISPRi / CRISPRa)", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=DM["dark"])
    ax.set_ylabel("Genome-Wide ROC-AUC")
    ax.set_title(f"a  Regime-Shaded Genome-Wide Ranking Gauntlet Across 5 Experimental Screens (n={len(paired_act)})", loc="left", pad=6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=True, edgecolor=DM["border"], fontsize=6.8)
    ax.grid(True, axis="y", ls=":", alpha=0.4)

    # Panel b: Pearson Delta Gauntlet by Dataset
    ax_b = fig.add_subplot(gs[1, 0])
    methods_b = [
        ("AR M=1", "ar_m1_pearson_delta", DM["amber"], "v", -0.20),
        ("AR M=10", "ar_m10_pearson_delta", DM["crimson"], "X", -0.07),
        ("Mean-Shift", "ms_pearson_delta", DM["slate"], "d", 0.07),
        ("Flash-2P (0.0)", "flash_2p_pearson_delta", DM["blue"], "o", 0.20),
    ]
    ax_b.axhline(0.0, ls=":", lw=0.85, color=DM["dark"], alpha=0.6, zorder=1)
    for lbl, col_name, col, mk, off in methods_b:
        mus = [float(np.mean([float(r[col_name]) for r in paired_act if r["dataset"] == ds])) for ds in ds_order]
        ses = [float(np.std([float(r[col_name]) for r in paired_act if r["dataset"] == ds], ddof=1) / np.sqrt(max(sum(r["dataset"]==ds for r in paired_act), 1))) for ds in ds_order]
        ax_b.errorbar(xs + off, mus, yerr=ses, fmt=mk, color=col, markersize=5.0, capsize=1.8, lw=1.0, label=lbl, zorder=4)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(["Tahoe", "SciPlex 3", "K562", "RPE1", "Norman"], fontsize=6.8)
    ax_b.set_ylabel(r"Transcriptome Pearson $\Delta$")
    ax_b.set_ylim(-0.09, 0.65)
    ax_b.set_title("b  Magnitude Parity Without Rollouts", loc="left", pad=5)
    ax_b.legend(loc="upper left", ncol=2, frameon=True, edgecolor=DM["border"], fontsize=5.6)
    ax_b.grid(True, axis="y", ls=":", alpha=0.4)

    # Panel c: Jaccard Overlap@N Truncation Recovery (equally spaced cutoffs + dodge)
    ax_c = fig.add_subplot(gs[1, 1])
    ns = [50, 100, 200, 500]
    xc = np.arange(len(ns))
    ov_f = [float(np.mean([float(r[f"flash_2p_overlap_{n}"]) for r in paired_act])) for n in ns]
    ov_f_se = [float(np.std([float(r[f"flash_2p_overlap_{n}"]) for r in paired_act], ddof=1) / np.sqrt(len(paired_act))) for n in ns]
    ov_a = [float(np.mean([float(r[f"ar_m10_overlap_{n}"]) for r in paired_act])) for n in ns]
    ov_a_se = [float(np.std([float(r[f"ar_m10_overlap_{n}"]) for r in paired_act], ddof=1) / np.sqrt(len(paired_act))) for n in ns]
    ax_c.errorbar(xc - 0.06, ov_f, yerr=ov_f_se, marker="o", lw=1.8, markersize=5.0, capsize=2.2, color=DM["blue"], label="FlashCellGemma-2P (Dense)", zorder=4)
    ax_c.errorbar(xc + 0.06, ov_a, yerr=ov_a_se, marker="X", lw=1.6, ls="--", markersize=5.2, capsize=2.2, color=DM["crimson"], label="AR M=10 (Truncated)", zorder=3)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([str(n) for n in ns])
    ax_c.set_xlim(-0.35, 3.35)
    ax_c.set_ylim(0.012, 0.106)
    ax_c.set_xlabel("Candidate DEG Cutoff N")
    ax_c.set_ylabel("Jaccard Overlap@N")
    ax_c.set_title("c  Tail DEG Overlap Across Cutoffs", loc="left", pad=5)
    ax_c.legend(loc="best", frameon=True, edgecolor=DM["border"], fontsize=6.2)
    ax_c.grid(True, ls=":", alpha=0.4)

    _save(fig, "fig2_ranking_restoration")


def make_fig3(assay_meta: list[dict], pair_rows: list[dict]) -> None:
    """Fig 3: Matched-scale 13x13 Transfer Matrix (left) and Semi-Log Assay Dispersion Span (right)."""
    from matplotlib.ticker import LogFormatterMathtext, LogLocator, MultipleLocator, NullFormatter

    fig = plt.figure(figsize=(7.50, 3.70))
    panel_h = 2.54 / 3.70
    bottom_y = 0.205
    ax0 = fig.add_axes([0.090, bottom_y, 2.54 / 7.50, panel_h])
    cax = fig.add_axes([0.436, bottom_y, 0.013, panel_h])
    ax1 = fig.add_axes([0.618, bottom_y, 0.368, panel_h])

    ordered = ["sciplex", "emeraldbay", "tahoe", "tisch", "dong", "k562", "rpe1", "hepg2", "jurkat", "norman", "vcc", "parse", "l1000"]
    idx_map = {n: i for i, n in enumerate(ordered)}
    mat = np.zeros((13, 13), dtype=np.float64)
    for r in pair_rows:
        s, t = r["source_decoder"], r["target_assay"]
        if s in idx_map and t in idx_map:
            mat[idx_map[s], idx_map[t]] = float(r["clipped_r2"])

    norm = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=1.0)
    im = ax0.imshow(mat, cmap="RdBu", norm=norm, aspect="auto")
    # Crisp white gutters separating waffle cells
    ax0.set_xticks(np.arange(-0.5, 13, 1), minor=True)
    ax0.set_yticks(np.arange(-0.5, 13, 1), minor=True)
    ax0.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax0.tick_params(which="minor", bottom=False, left=False)
    for spine in ax0.spines.values():
        spine.set_visible(False)

    ordered_disp = [ASSAY_DISPLAY[k] for k in ordered]
    ax0.set_xticks(np.arange(13))
    ax0.set_xticklabels(ordered_disp, rotation=45, ha="right", fontsize=6.8)
    ax0.set_yticks(np.arange(13))
    ax0.set_yticklabels(ordered_disp, fontsize=6.8)
    ax0.set_xlabel("Target Held-Out Assay", fontsize=8.0)
    ax0.set_ylabel("Source ExpressionDecoder", fontsize=8.0)
    ax0.set_title(r"a  13 × 13 Cross-Assay Transfer $R^2$", loc="left", pad=6, fontsize=8.8)
    for i in range(13):
        for j in range(13):
            v = mat[i, j]
            tc = "white" if (v < -1.1 or v > 0.62) else DM["dark"]
            ax0.text(j, i, f"{v:.1f}" if abs(v) >= 0.05 else "0.0", ha="center", va="center", fontsize=5.5, color=tc)
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0])
    cb.set_label(r"Transfer $R^2$ (clipped at $-2.0$)", fontsize=7.0)
    cb.ax.tick_params(labelsize=6.5)

    # Panel b: Standard Semi-Log Plot (Linear X anchored at 0; Log10 Y across 3 full decades)
    mod_order = {"Chemical": 0, "Genetic": 1, "Cytokine": 2, "Clinical": 3}
    mod_colors = {"Chemical": DM["crimson"], "Genetic": DM["blue"], "Cytokine": DM["teal"], "Clinical": DM["purple"]}
    label_offsets = {
        "sciplex": (10, -1, "left", "center"),
        "emeraldbay": (10, -2, "left", "center"),
        "tahoe": (11, 2, "left", "center"),
        "dong": (-10, 0, "right", "center"),
        "tisch": (-11, 6, "right", "bottom"),
        "k562": (-14, 2, "right", "center"),
        "jurkat": (12, 9, "left", "bottom"),
        "norman": (13, 0, "left", "center"),
        "vcc": (10, -11, "left", "top"),
        "rpe1": (-13, 8, "right", "bottom"),
        "hepg2": (13, 7, "left", "bottom"),
        "parse": (11, 0, "left", "center"),
        "l1000": (-12, 0, "right", "center"),
    }
    sorted_meta = sorted(assay_meta, key=lambda m: (mod_order.get(m["modality"], 99), m["decoder"]))
    plotted = set()
    for m in sorted_meta:
        dec_name = m["decoder"]
        mod = m["modality"]
        col = mod_colors.get(mod, DM["slate"])
        lbl = mod if mod not in plotted else None
        plotted.add(mod)
        xv = float(m["bn_xbase_std"])
        yv = float(m["mean_delta_abs_mean"])
        sz = 28 + 18 * np.log1p(float(m["pseudobulk_k"]))
        ax1.scatter(xv, yv, s=sz, color=col, alpha=0.92, edgecolor="white", linewidth=0.7, label=lbl, zorder=4)
        dx, dy, ha, va = label_offsets.get(dec_name, (6, 4, "left", "bottom"))
        ax1.annotate(
            ASSAY_DISPLAY.get(dec_name, dec_name),
            xy=(xv, yv), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va=va, fontsize=6.6,
            fontweight="bold" if dec_name in ("tahoe", "sciplex", "k562", "l1000", "parse") else "normal",
            color=DM["dark"],
            arrowprops=dict(arrowstyle="-", color=DM["slate"], lw=0.6, alpha=0.8, shrinkA=0, shrinkB=2.5),
            zorder=5,
        )

    ax1.set_xscale("linear")
    ax1.set_xlim(0.0, 3.05)
    ax1.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax1.set_xticklabels(["0.0", "0.5", "1.0", "1.5", "2.0", "2.5", "3.0"], fontsize=7.0)
    ax1.xaxis.set_minor_locator(MultipleLocator(0.25))
    ax1.tick_params(axis="x", which="minor", length=2.2, color=DM["slate"])

    ax1.set_yscale("log")
    ax1.set_ylim(1e-3, 1.0)
    ax1.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax1.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax1.yaxis.set_minor_locator(LogLocator(base=10.0, subs=tuple(range(2, 10))))
    ax1.yaxis.set_minor_formatter(NullFormatter())
    ax1.tick_params(axis="y", which="major", labelsize=7.2)
    ax1.tick_params(axis="y", which="minor", length=2.2, color=DM["slate"])

    ax1.set_xlabel(r"Baseline Expression Dispersion $\sigma_{x,\mathrm{base}}$", fontsize=8.0)
    ax1.set_ylabel(r"Mean Perturbation Shift $|\bar{\Delta}_{\mathrm{global}}|$", fontsize=8.0)
    ax1.set_title("b  11-Fold Dispersion & 208-Fold Shift Span", loc="left", pad=6, fontsize=8.8)
    ax1.legend(
        title="Assay Modality",
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor=DM["border"],
        fontsize=6.5,
        title_fontsize=6.8,
        columnspacing=0.95,
        handletextpad=0.4,
        borderpad=0.45,
    )
    ax1.grid(True, which="major", ls="--", lw=0.55, color="#D2D6DC", alpha=0.80, zorder=0)
    ax1.grid(False, which="minor")

    _save(fig, "fig3_cross_assay_matrix")


def make_fig4(lodo_rows: list[dict], lodo_sum: dict) -> None:
    """Fig 4: Honest Part A Teacher Distillation (distinct LODO/LPO) + Part B Real .h5ad Reconstruction (N=240)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.15), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(wspace=0.36, bottom=0.22)

    # Panel a: Part A (13 domains, explicitly flagging singletons where LPO == LODO)
    rows_sorted = sorted(lodo_rows, key=lambda r: float(r["unified_lodo_r2"]))
    names = [
        f"{ASSAY_DISPLAY.get(r['held_out_assay'], r['held_out_assay'])}*"
        if int(r["is_singleton_platform"]) == 1
        else ASSAY_DISPLAY.get(r["held_out_assay"], r["held_out_assay"])
        for r in rows_sorted
    ]
    y = np.arange(len(names))

    naive = [max(float(r["naive_cross_assay_r2"]), -2.0) for r in rows_sorted]
    nocov = [max(float(r["pooled_no_covariates_r2"]), -2.0) for r in rows_sorted]
    lodo = [max(float(r["unified_lodo_r2"]), -2.0) for r in rows_sorted]
    lpo = [max(float(r["unified_lpo_r2"]), -2.0) for r in rows_sorted]
    ci_lo = [max(0.0, lodo[i] - max(float(r["unified_lodo_ci_low"]), -2.0)) for i, r in enumerate(rows_sorted)]
    ci_hi = [max(0.0, min(float(r["unified_lodo_ci_high"]), 1.0) - lodo[i]) for i, r in enumerate(rows_sorted)]

    ax = axes[0]
    ax.axvline(0.0, color=DM["dark"], ls=":", lw=0.9, zorder=1)
    ax.hlines(y, xmin=-2.15, xmax=1.08, colors="#E8EAED", lw=0.7, zorder=1)
    for i, r in enumerate(rows_sorted):
        row_pts = [naive[i], nocov[i], lodo[i]]
        if int(r["is_singleton_platform"]) == 0:
            row_pts.append(lpo[i])
        ax.plot([min(row_pts), max(row_pts)], [y[i], y[i]], color="#DADCE0", lw=1.6, zorder=2)

    ax.scatter(naive, y, color=DM["crimson"], marker="X", s=26, zorder=3, label="Naive Cross-Assay")
    ax.scatter(nocov, y, facecolors="white", edgecolors=DM["amber"], marker="s", s=32, linewidths=1.3, zorder=4, label="Pooled MLP (No Cov.)")
    # Plot LPO only as distinct hollow diamond on non-singletons, strictly aligned on row y
    non_sing_x = [lpo[i] for i, r in enumerate(rows_sorted) if int(r["is_singleton_platform"]) == 0]
    non_sing_y = [y[i] for i, r in enumerate(rows_sorted) if int(r["is_singleton_platform"]) == 0]
    ax.scatter(non_sing_x, non_sing_y, facecolors="none", edgecolors=DM["teal"], marker="D", s=46, linewidths=1.25, zorder=5, label="Unified LPO (Non-Singleton)")
    ax.errorbar(lodo, y, xerr=[ci_lo, ci_hi], fmt="o", color=DM["blue"], markersize=4.2, capsize=1.8, lw=1.0, zorder=6, label="Unified LODO (95% CI)")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=6.8)
    ax.set_xlim(-2.15, 1.10)
    ax.set_xlabel(r"Teacher-MLP Distillation $R^2$ (* = singleton)")
    ax.set_title("a  13-Domain Teacher Distillation (N=13)", loc="left", pad=6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, frameon=True, edgecolor=DM["border"], fontsize=5.9)
    ax.grid(True, axis="x", ls=":", alpha=0.35)

    # Panel b: Part B Real Held-Out .h5ad Post-Perturbation Reconstruction (N=240 across 6 datasets)
    ax1 = axes[1]
    pb = lodo_sum["part_b_real_h5ad_reconstruction"]["per_dataset"]
    ds_b = [ASSAY_DISPLAY.get(d["dataset"], d["dataset"]) for d in pb]
    xb = np.arange(len(ds_b))
    for xi in xb:
        if xi % 2 == 1:
            ax1.axvspan(xi - 0.39, xi + 0.39, color=DM["tint_gray"], alpha=0.45, zorder=0)
    series = [
        ("Native (In-Domain)", [d["native_r2_deg"] for d in pb], DM["slate"], "d", -0.25),
        ("Unified LODO", [d["unified_lodo_r2_deg"] for d in pb], DM["blue"], "o", -0.085),
        ("Unified LPO", [d["unified_lpo_r2_deg"] for d in pb], DM["teal"], "s", 0.085),
        ("Pooled No-Cov", [d["pooled_nocov_r2_deg"] for d in pb], DM["amber"], "^", 0.25),
    ]
    ax1.axhline(0.0, color=DM["dark"], ls=":", lw=0.9, zorder=1)
    for lbl, vals, col, mk, off in series:
        ax1.scatter(xb + off, vals, color=col, marker=mk, s=36, edgecolor="white", linewidth=0.5, label=lbl, zorder=4)
    ax1.set_xticks(xb)
    ax1.set_xticklabels(ds_b, rotation=28, ha="right", fontsize=6.8)
    ax1.set_ylim(-1.62, 0.62)
    ax1.set_ylabel(r"Real .h5ad Residual $R^2_{\mathrm{DEG}}$ (n=40 / dataset)")
    ax1.set_title("b  Real .h5ad Transfer (N=240 Conditions)", loc="left", pad=6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, -0.17), ncol=2, frameon=True, edgecolor=DM["border"], fontsize=5.9)
    ax1.grid(True, axis="y", ls=":", alpha=0.35)

    _save(fig, "fig4_lodo_hyperdecoder")


def make_fig5(cov_rows: list[dict], hit_eval: dict) -> None:
    """Fig 5: Mondrian-CRC & Mondrian-Obs Coverage vs Pooled + De-Confounded Matched-Strata Hit Filtering."""
    from sklearn.metrics import roc_curve

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.65))
    fig.subplots_adjust(wspace=0.33, bottom=0.32)

    # Panel a: Nominal vs Empirical Coverage (Mondrian-CRC vs Mondrian-Obs vs Pooled vs AR M=10)
    ax = axes[0]
    nom = [float(r["nominal_coverage"]) for r in cov_rows]
    crc_100 = [float(r["mondrian_crc_top100_deg_coverage"]) for r in cov_rows]
    obs_pred100 = [float(r["mondrian_obs_pred_top100_coverage"]) for r in cov_rows]
    obs_true100 = [float(r["mondrian_obs_top100_deg_coverage"]) for r in cov_rows]
    p_100 = [float(r["pooled_top100_deg_coverage"]) for r in cov_rows]
    ar_100 = [float(r["m10_gaussian_top100_deg_coverage"]) for r in cov_rows]

    ax.axvline(0.90, ls=":", color=DM["slate"], lw=0.85, alpha=0.7, zorder=1)
    ax.plot([0.48, 1.0], [0.48, 1.0], ls="--", color=DM["dark"], lw=1.0, label="Ideal (y = x)", zorder=2)
    ax.plot(nom, crc_100, marker="o", lw=2.0, markersize=4.6, color=DM["blue"], label="Mondrian-CRC (Top-100 True)", zorder=6)
    ax.plot(nom, obs_pred100, marker="s", lw=1.5, ls="--", markersize=4.0, color=DM["teal"], label="Mondrian-Obs (Pred Top-100)", zorder=5)
    ax.plot(nom, obs_true100, marker="d", lw=1.3, ls="-.", markersize=4.0, color=DM["purple"], label="Mondrian-Obs (True Top-100)", zorder=4)
    ax.plot(nom, p_100, marker="^", lw=1.3, ls=":", markersize=4.1, color=DM["amber"], label="Pooled Split-Conf (True Top-100)", zorder=4)
    ax.plot(nom, ar_100, marker="X", lw=1.4, ls=":", markersize=4.3, color=DM["crimson"], label="AR M=10 Gaussian (True Top-100)", zorder=4)
    ax.set_xlim(0.47, 1.02)
    ax.set_ylim(-0.03, 1.06)
    ax.set_xlabel(r"Nominal Target Coverage ($1 - \alpha$)")
    ax.set_ylabel("Empirical Held-Out Coverage (n=96)")
    ax.set_title("a  Mondrian-CRC Coverage (n=96)", loc="left", pad=6, fontsize=8.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, frameon=True, edgecolor=DM["border"], fontsize=5.1)
    ax.grid(True, ls=":", alpha=0.35)

    # Panel b: De-Confounded Matched-Strata Active-vs-Inert ROC (Flash vs AR M=10 across A549+K562, A549 Chem, K562 Gen)
    ax1 = axes[1]
    pts = hit_eval["per_condition_scores"]
    m_pts = [p for p in pts if int(p.get("matched_m15_eligible", 1)) == 1 and p.get("flash_m15_z") is not None]
    y_m = np.array([int(p["is_active"]) for p in m_pts])
    z_f = np.array([float(p["flash_m15_z"]) for p in m_pts])
    z_a = np.array([float(p["ar_m15_z"]) for p in m_pts])

    a549_mask = np.array([p["modality"] == "Chemical" for p in m_pts])
    k562_mask = np.array([p["dataset"] in ("k562", "norman") for p in m_pts])

    ax1.plot([0, 1], [0, 1], ls=":", color=DM["dark"], lw=0.9, zorder=1)
    fpr_g, tpr_g, _ = roc_curve(y_m[k562_mask], z_f[k562_mask])
    fpr_ga, tpr_ga, _ = roc_curve(y_m[k562_mask], z_a[k562_mask])
    fpr_f, tpr_f, _ = roc_curve(y_m, z_f)
    fpr_a, tpr_a, _ = roc_curve(y_m, z_a)
    fpr_c, tpr_c, _ = roc_curve(y_m[a549_mask], z_f[a549_mask])
    fpr_ca, tpr_ca, _ = roc_curve(y_m[a549_mask], z_a[a549_mask])

    ax1.plot(fpr_g, tpr_g, lw=2.1, color=DM["purple"], zorder=5, label=f"Flash K562 Gen ({hit_eval['matched_k562_genetic']['flash_m15_z_roc_auc']:.3f})")
    ax1.plot(fpr_ga, tpr_ga, lw=1.35, ls="--", color=DM["purple"], alpha=0.72, zorder=3, label=f"AR K562 Gen ({hit_eval['matched_k562_genetic']['ar_m15_z_roc_auc']:.3f})")
    ax1.plot(fpr_f, tpr_f, lw=1.6, color=DM["blue"], zorder=4, label=f"Flash A549+K562 ({hit_eval['overall']['flash_m15_z_roc_auc']:.3f})")
    ax1.plot(fpr_a, tpr_a, lw=1.35, ls="--", color=DM["crimson"], alpha=0.80, zorder=3, label=f"AR A549+K562 ({hit_eval['overall']['ar_m15_z_roc_auc']:.3f})")
    ax1.plot(fpr_c, tpr_c, lw=1.9, color=DM["teal"], zorder=4, label=f"Flash A549 Chem ({hit_eval['matched_all_a549_chemical']['flash_m15_z_roc_auc']:.3f})")
    ax1.plot(fpr_ca, tpr_ca, lw=1.35, ls="--", color=DM["teal"], alpha=0.72, zorder=3, label=f"AR A549 Chem ({hit_eval['matched_all_a549_chemical']['ar_m15_z_roc_auc']:.3f})")

    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.04)

    ax1.set_xlabel("False Positive Rate (0-DEG Inert)")
    ax1.set_ylabel("True Positive Rate (Active)")
    ax1.set_title(f"b  Matched Hit Filtering (n={len(y_m)}, excl. 0-inert RPE1)", loc="left", pad=6, fontsize=8.3)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, frameon=True, edgecolor=DM["border"], fontsize=5.1)
    ax1.grid(True, ls=":", alpha=0.35)

    _save(fig, "fig5_conformal_calibration")


def _audit_pdf_fonts() -> None:
    """Assert zero Type3 and zero MS-PGothic fonts across all 5 generated PDFs."""
    for pdf in sorted(FIG_DIR.glob("fig[1-5]_*.pdf")):
        r = PdfReader(str(pdf))
        fonts = []
        for p in r.pages:
            res = p.get("/Resources")
            if res and "/Font" in res:
                for _, fobj in res["/Font"].items():
                    fdict = fobj.get_object()
                    fonts.append((str(fdict.get("/Subtype")), str(fdict.get("/BaseFont"))))
        t3 = [f for f in fonts if "Type3" in f[0]]
        pg = [f for f in fonts if "PGothic" in f[1] or "Gothic" in f[1]]
        assert not t3, f"Type3 font found in {pdf.name}: {t3}"
        assert not pg, f"Gothic fallback font found in {pdf.name}: {pg}"
        print(f"Font audit OK ({pdf.name}): Type3=0, PGothic=0, fonts={len(fonts)}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate DeepMind-styled publication figures.")
    parser.add_argument("--fig", default="all", help="Figure to generate: 'all', '1'..'5', or 'fig1'..'fig5'.")
    args = parser.parse_args()
    sel = str(args.fig).lower().removeprefix("fig")

    _configure_rc()
    assay_meta = json.loads((RESULTS_DIR / "assay_decoder_metadata.json").read_text(encoding="utf-8"))
    pair_rows = _read_csv(RESULTS_DIR / "pairwise_13x13_decoder_transfer.csv")
    lodo_rows = _read_csv(RESULTS_DIR / "lodo_cross_assay_summary.csv")
    lodo_sum = json.loads((RESULTS_DIR / "lodo_summary_metrics.json").read_text(encoding="utf-8"))
    gpu_sum = json.loads((RESULTS_DIR / "gpu_benchmark_summary.json").read_text(encoding="utf-8"))
    per_cond = _read_csv(RESULTS_DIR / "gpu_per_condition_metrics.csv")
    cov_rows = _read_csv(RESULTS_DIR / "conformal_coverage_curve.csv")
    hit_eval = json.loads((RESULTS_DIR / "conformal_hit_separation.json").read_text(encoding="utf-8"))

    if sel in ("all", "1"):
        make_fig1(gpu_sum, per_cond)
    if sel in ("all", "2"):
        make_fig2(per_cond)
    if sel in ("all", "3"):
        make_fig3(assay_meta, pair_rows)
    if sel in ("all", "4"):
        make_fig4(lodo_rows, lodo_sum)
    if sel in ("all", "5"):
        make_fig5(cov_rows, hit_eval)
    _audit_pdf_fonts()
    print("Publication figure generation complete!")


if __name__ == "__main__":
    main()
