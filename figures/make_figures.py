"""Draw the README ablation figure from the saved experiment results.

Run from the repository root: python figures/make_figures.py (needs matplotlib).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "실험" / "결과"
BASE = ROOT / "템플릿_기준실행" / "실험" / "결과"

# (label, result file); the first row is the final design.
ROWS = [
    ("Final design", RES / "P0-정리본기준.json"),
    ("Embedding: KURE", RES / "P3-kure.json"),
    ("Embedding: Qwen3", RES / "P3-qwen3.json"),
    ("Dense search only", RES / "P5-dense.json"),
    ("BM25 search only", RES / "P5-sparse.json"),
    ("Tables removed", RES / "P1-표없음.json"),
    ("No reranker", RES / "P6-rerank-none.json"),
    ("Regex tokenizer for BM25", RES / "P4-regex.json"),
    ("2025 injection off", RES / "P2-최신투입off.json"),
    ("Year rule off", RES / "P2-연도규칙off.json"),
    ("Class baseline", BASE / "E0-기준.json"),
]


def main() -> None:
    labels, scores = [], []
    for label, path in ROWS:
        labels.append(label)
        scores.append(json.loads(path.read_text(encoding="utf-8"))["total"])

    # Final design in black, settings that lose evidence in dark grey, the rest light grey.
    colors =["black"] + ["0.45" if s <= 12 else "0.78" for s in scores[1:]]

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    y = range(len(labels))[::-1]
    ax.barh(list(y), scores, color=colors, height=0.62)
    for yi, s in zip(y, scores):
        ax.text(s + 0.15, yi, f"{s}/14", va="center", fontsize=9)
    ax.set_yticks(list(y), labels, fontsize=9)
    ax.set_xlim(0, 15.5)
    ax.set_xlabel("Evidence items found by retrieval (out of 14)", fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Final design with one setting changed, and the class baseline", fontsize=10, loc="left")
    fig.tight_layout()
    out = ROOT / "figures" / "ablation.png"
    fig.savefig(out)
    print(dict(zip(labels, scores)))
    print("saved", out)


if __name__ == "__main__":
    main()
