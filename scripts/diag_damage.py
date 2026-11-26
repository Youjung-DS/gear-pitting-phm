"""Diagnostic montage for the image damage metric on representative teeth."""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from gearphm.photos import load_photo_catalog
from gearphm.damage_image import analyze_image
from gearphm.config import PATHS
cat = load_photo_catalog()
def pick(exp, order, tooth):
    s = cat[(cat.exp==exp)&(cat.order==order)&(cat.tooth==tooth)&(cat.variant.isin(["all_teeth","burst"]))&(cat.shot<=1)]
    return s.iloc[0].path
cases = [("F",-2,10),("F",-1,10),("F",8,10),("A",-1,10),("A",5,10),("B",7,11),("C",4,10),("C",12,6),("C",12,10),("B",7,10),("B",-2,10),("C",-1,10)]
fig, axes = plt.subplots(len(cases), 4, figsize=(16, 2.6*len(cases)))
for row,(e,o,t) in zip(axes,cases):
    p = pick(e,o,t); res, m = analyze_image(p, return_maps=True)
    x0,x1,y0,y1 = res.roi
    row[0].imshow(m["gray"], cmap="gray"); row[0].add_patch(plt.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,color="#eb6834",lw=1))
    if res.band_rows[0]>=0: row[0].axhline(res.band_rows[0],color="#2a78d6",lw=0.8); row[0].axhline(res.band_rows[1],color="#2a78d6",lw=0.8)
    row[0].set_title(f"Exp-{e} order {o} T{t:02d}", fontsize=8, loc="left")
    row[1].imshow(m["rough"], cmap="magma"); row[1].set_title("roughness", fontsize=8, loc="left")
    row[2].imshow(m["mask"], cmap="gray"); row[2].set_title(f"h={res.band_height_frac:.2f} w={res.band_width_frac:.2f} excess={res.band_excess:.3f} ratio={res.peak_ratio:.2f} spall={res.spall_area_frac:.3f}", fontsize=7, loc="left")
    row[3].plot(m["profile"], np.arange(len(m["profile"])), lw=1); row[3].axvline(m["floor"], color="#898781", lw=0.8); row[3].axvline(m["level"], color="#eb6834", lw=0.8); row[3].invert_yaxis(); row[3].set_title("row profile", fontsize=8, loc="left")
    for a in row[:3]: a.axis("off")
fig.tight_layout(); out = PATHS["figures"]/(sys.argv[1] if len(sys.argv)>1 else "diag_damage.png"); fig.savefig(out, dpi=80); print(out)
