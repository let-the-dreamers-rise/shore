"""Render the insole pressure comparison and the catalogue chart."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shore.insole import FootModel
from shore.pipeline import build_insole, export_labels, load_catalogue

out = sys.argv[1] if len(sys.argv) > 1 else "."
cat = load_catalogue("shore/catalogue.json")
r = build_insole(cat, FootModel())
np.save(f"{out}/insole_labels.npy", r.labels)
fig, ax = plt.subplots(1, 4, figsize=(12, 7), facecolor="#0b0b0f")
vm = r.p_baseline.max()
panels = [(r.p_baseline, f"Flat insole\npeak {r.p_baseline.max():.0f} kPa"),
          (r.p_contour, f"Total-contact shape\npeak {r.p_contour.max():.0f} kPa"),
          (r.p_shore, f"Shape + SHORE grading\npeak {r.p_shore.max():.0f} kPa")]
for a, (img, t) in zip(ax, panels):
    a.imshow(np.ma.masked_where(~r.inside, img)[::-1], cmap="inferno", vmin=0, vmax=vm)
    a.set_title(t, color="w"); a.axis("off")
ax[3].imshow(np.ma.masked_where(~r.inside, np.log10(np.maximum(r.e_map, 1e-3)))[::-1], cmap="viridis")
ax[3].set_title("Stiffness map\n(log10 MPa)", color="w"); ax[3].axis("off")
plt.tight_layout(); plt.savefig(f"{out}/fig-insole-pressure.png", dpi=110, facecolor="#0b0b0f")
rows = cat["rows"]
fig, a = plt.subplots(figsize=(7, 5))
for fam, c in [("pillar", "#3ad"), ("dither", "#fa3"), ("plate", "#e45"), ("gyroid", "#5d5")]:
    rr = sorted((x for x in rows if x["family"] == fam and x["stiff"] == "PLA" and x["soft"] == "TPU 95A"), key=lambda x: x["fraction"])
    a.plot([x["fraction"] for x in rr], [x["Ez"] for x in rr], "o-", color=c, label=fam)
a.set_yscale("log"); a.set_xlabel("PLA volume fraction (rest TPU 95A)"); a.set_ylabel("effective modulus along z (MPa)")
a.legend(); a.set_title("Same mix, different stiffness: the arrangement decides"); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{out}/fig-catalogue.png", dpi=110)
# cross-section through the 1st metatarsal head, length-wise
lab = r.labels; j = lab.shape[1] // 2 + 18 // 0.4 * 0 + 45
sec = lab[:, int(lab.shape[1] * 0.68), :].T
cm = matplotlib.colors.ListedColormap(["#111", "#e6e6e6", "#ff7a1a", "#2a7fff"])
fig, a = plt.subplots(figsize=(12, 2.2), facecolor="#0b0b0f")
a.imshow(np.where(sec < 0, 0, sec + 1), cmap=cm, vmin=0, vmax=3, origin="lower", aspect="auto", interpolation="nearest")
a.set_title("Side cut through the insole: air (dark), TPU 85A (white), TPU 95A (orange)", color="w"); a.axis("off")
plt.tight_layout(); plt.savefig(f"{out}/fig-insole-section.png", dpi=110, facecolor="#0b0b0f")
print(r.stats)
