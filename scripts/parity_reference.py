"""Write reference outputs that web/test/parity.mjs compares the browser core against."""
import json

import numpy as np

from shore import insole
from shore.compiler import assign, curves_from_catalogue
from shore.materials import AIR, PLA, TPU85A, TPU95A

cat = json.load(open("shore/catalogue.json"))
foot = insole.FootModel()
inside, h = insole.outline(130, 50)
p0 = insole.neuropathic_pressure(inside, h)
contour = np.clip(insole.contact_gap(p0, inside, foot), 0, 8)
e_map, p = insole.design(p0, inside, foot, 1.0572644005199598, 43.8, iterations=300, contour=contour)
ladder = [TPU85A, TPU95A, PLA]
curves = curves_from_catalogue(cat["rows"], ladder, 16)
n = 24
solid = np.ones((n, n, n), bool)
x = np.arange(n)[:, None, None] * np.ones((1, n, n))
target = np.exp(np.log(5.0) + x / (n - 1) * (np.log(3000.0) - np.log(5.0)))
labels = assign(solid, target, ladder, curves, 16)
json.dump({"inside_count": int(inside.sum()), "p0_peak": float(p0.max()), "peak": float(p.max()),
           "e_mean": float(e_map[inside].mean()), "labels": labels.ravel().tolist()}, open("web/test/reference.json", "w"))
print("peak", p.max(), "e_mean", e_map[inside].mean())
