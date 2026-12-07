import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(11, 3.4)); ax.axis("off"); ax.set_xlim(0, 22); ax.set_ylim(0, 6.6)
def box(x, y, w, h, t, fc="#e8f0fe", ec="#3b5bdb"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=fc, ec=ec)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7)
def arr(x1, y1, x2, y2): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#444"))
box(0.2, 2.5, 3.2, 1.6, "RAW_DATA.csv\n15,687 rows x 10 columns")
box(4.4, 2.5, 3.4, 1.6, "Leakage audit\n(duplicate-column detector)", fc="#fdecea", ec="#c0392b")
box(8.8, 4.7, 4.6, 1.6, "A: all inputs (paper-style)\nC: target removed, twin kept")
box(8.8, 2.5, 4.6, 1.6, "B: leakage-free\n(target + its duplicates removed)")
box(8.8, 0.3, 4.6, 1.6, "B': de-duplicated inputs\n(for importance analysis)")
box(14.4, 3.6, 3.6, 2.2, "7 models x 10 random\n70/30 splits\npaired Wilcoxon tests")
box(14.4, 0.3, 3.6, 2.2, "Permutation + drop-column\nimportance; subset selection\non a validation split")
box(18.9, 3.6, 2.9, 2.2, "Score inflation\nmodel ranking\nlearning curves")
box(18.9, 0.3, 2.9, 2.2, "paper's 5-feature claim\nvs data-driven subsets")
arr(3.4, 3.3, 4.4, 3.3); arr(7.8, 3.6, 8.8, 5.3); arr(7.8, 3.3, 8.8, 3.3); arr(7.8, 3.0, 8.8, 1.1)
arr(13.4, 5.4, 14.4, 5.0); arr(13.4, 3.5, 14.4, 4.2); arr(13.4, 1.1, 14.4, 1.4); arr(18.0, 4.7, 18.9, 4.7); arr(18.0, 1.4, 18.9, 1.4)
plt.savefig("outputs_phase2/fig_protocol.png", dpi=200, bbox_inches="tight")
