"""Results chart for the README: reports/*.json -> reports/results.png

Left: CORD test field F1 by method (Donut = the published fine-tuned baseline, re-run here).
Right: GST invoices, fully-correct documents on seen vs unseen (held-out) templates.
"""

import json

import matplotlib.pyplot as plt

from docx_extract.config import ROOT

R = ROOT / "reports"
BLUE, ORANGE, INK, MUTED, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"


def get(name: str) -> dict:
    return json.loads((R / f"{name}.json").read_text())


CORD = [  # (label, report)
    ("RapidOCR text → LLM", "cord_test_ocr_zs"),
    ("Gold OCR text → LLM", "cord_test_ocr_oracle_zs"),
    ("Qwen3.5-4B zero-shot", "cord_test_vlm_zs"),
    ("Qwen3-VL-8B zero-shot", "cord_test_vlm_qwen3vl8b"),
    ("Donut (fine-tuned, re-run)", "cord_test_donut"),
    ("Qwen3.5-4B LoRA (ours)", "cord_test_vlm_ft"),
]
GST = [
    ("Qwen3.5-4B LoRA (ours)", "vlm_ft"),
    ("Qwen3-VL-8B zero-shot", "vlm_qwen3vl8b_po"),
    ("Qwen3.5-4B zero-shot", "vlm_zs_po"),
]


def style(ax, title: str, xlabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=22)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_xlim(0, 100)
    ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c9c8c2")
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.set_facecolor(SURFACE)


def main() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=SURFACE)

    vals = [get(rep)["field_f1"] * 100 for _, rep in CORD]
    a.barh(range(len(CORD)), vals, height=0.55, color=BLUE)
    for y, v in enumerate(vals):
        a.text(v + 1, y, f"{v:.1f}", va="center", color=INK, fontsize=9)
    a.set_yticks(range(len(CORD)), [lab for lab, _ in CORD])
    style(a, "CORD receipts (100 test): field F1", "field F1 (%)")

    h = 0.36
    for i, (split, color) in enumerate((("seen", BLUE), ("unseen", ORANGE))):
        vals = [get(f"gst_test_{split}_{rep}")["fully_correct"] * 100 for _, rep in GST]
        ys = [y + (i - 0.5) * (h + 0.04) for y in range(len(GST))]
        b.barh(ys, vals, height=h, color=color, label=f"{split} templates")
        for y, v in zip(ys, vals, strict=True):
            b.text(v + 1, y, f"{v:.0f}%", va="center", color=INK, fontsize=9)
    b.set_yticks(range(len(GST)), [lab for lab, _ in GST])
    b.invert_yaxis()
    style(b, "GST invoices (150 + 150 test): fully correct", "documents with every field right (%)")
    b.legend(
        frameon=False,
        fontsize=9,
        labelcolor=INK,
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(1, 1.0),
    )

    fig.tight_layout()
    fig.savefig(R / "results.png", dpi=160, facecolor=SURFACE)
    print("wrote", R / "results.png")


if __name__ == "__main__":
    main()
