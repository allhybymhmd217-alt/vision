#!/usr/bin/env python3
"""Raise the neckline in ears.jpg: the red top covers the chest up to NECKLINE.

1. Skin vs collar and red: a marker watershed on the picture's edges (the render's
   edges are sharp) over the chest, seeded with points on the skin, the white
   collar and the red top; the hair strands count with the skin here.
2. Hair stays on top: each pixel is unmixed into the hair's colour and the local
   skin colour, and only the skin part is replaced, so the strands and their soft
   edges are kept as they are.
3. The new fabric takes the red top's own colours (its median colour per
   brightness level) and its shading from the body underneath, blurred so it
   drapes over the chest without the crease. A soft edge, a light lip along the
   hem and a faint shade just under it make the neckline.

    python3 cover.py ears.jpg ears_covered.png
"""

import sys

import numpy as np
from PIL import Image
from scipy import ndimage

import purple_bg as pb

LW = pb.LW
BOX = (180, 860, 1120, 1254)             # x0, y0, x1, y1: the chest area worked on
SKIN = [(500, 1050), (450, 1085), (560, 1110), (600, 1150), (700, 1080), (750, 1040), (800, 1020),
        (850, 1005), (620, 1020), (480, 960), (550, 950), (900, 940), (640, 1170), (402, 1079),
        (380, 1015), (392, 1035)]
COLLAR = [(262, 955), (344, 1036), (387, 1086), (462, 1149), (550, 1174), (960, 955), (904, 1049),
          (829, 1092), (747, 1149), (685, 1192)]
RED = [(300, 1150), (1000, 1100), (900, 1200), (480, 1240), (330, 1220), (1050, 1000)]
HAIR_DARK = 0.15
BODY_BLUR = 22.0           # px: the fabric bridges the crease, keeping the body's broad shape


def neckline(x):
    """The new neckline's height (1x px): nearly straight across the chest, dipping a
    little in the middle; the cleavage starts at about 1036."""
    return 985.0 + 14.0 * np.exp(-((x - 660.0) / 80.0) ** 2)


def main():
    src, out = sys.argv[1:3]
    P = np.asarray(Image.open(src).convert("RGB"), np.float64) / 255.0
    x0, y0, x1, y1 = BOX
    C = P[y0:y1, x0:x1]
    Lc = C @ LW
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)

    # 1) skin (and hair) vs collar and red
    cs = ndimage.gaussian_filter(C, (0.7, 0.7, 0))
    grad = np.max([np.hypot(ndimage.sobel(cs[..., c], 0), ndimage.sobel(cs[..., c], 1)) for c in range(3)], 0)
    labels = np.zeros(Lc.shape, np.int32)
    labels[ndimage.binary_erosion(Lc < HAIR_DARK, iterations=1) & (yy < 1080)] = 1
    for pts, l in ((SKIN, 1), (COLLAR, 2), (RED, 2)):
        for x, y in pts:
            labels[y - y0 - 4:y - y0 + 5, x - x0 - 4:x - x0 + 5] = l
    skin = (pb.watershed(grad, labels) == 1).astype(np.float64)
    skin = pb.guided(Lc, skin, 2, 1e-4)
    skin = np.clip((skin - 0.1) / 0.8, 0.0, 1.0)

    # 2) unmix hair and skin
    hair_px = (Lc < 0.09) & (skin > 0.5)
    h = np.median(C[hair_px], 0) if hair_px.any() else np.array([0.05, 0.05, 0.06])
    sk = (skin > 0.9) & (Lc > 0.3)
    wsum = ndimage.gaussian_filter(sk.astype(np.float64), 8.0)
    s_est = ndimage.gaussian_filter(C * sk[..., None], (8.0, 8.0, 0)) / np.maximum(wsum, 1e-6)[..., None]
    for _ in range(4):                                               # reach under the strands
        hole = wsum < 0.05
        if not hole.any():
            break
        s_est[hole] = ndimage.gaussian_filter(s_est, (12.0, 12.0, 0))[hole]
        wsum = np.maximum(wsum, ndimage.gaussian_filter((~hole).astype(np.float64), 12.0) * 0.06)
    d = s_est - h
    f = np.clip(np.sum((C - h) * d, -1) / np.maximum(np.sum(d * d, -1), 1e-6), 0.0, 1.0)
    near_hair = ndimage.gaussian_filter(ndimage.binary_dilation(Lc < 0.12, iterations=5).astype(np.float64), 1.5)

    # 3) the fabric
    red = (pb.watershed(grad, labels) == 2) & (C[..., 0] > C[..., 1] + 0.12)
    rl = Lc[red]
    lut = np.zeros((256, 3))
    bins = np.clip((rl * 255).astype(int), 0, 255)
    for k in range(256):
        sel = np.abs(bins - k) <= 4
        lut[k] = np.median(C[red][sel], 0) if sel.sum() > 20 else np.nan
    good = ~np.isnan(lut[:, 0])
    for c in range(3):
        lut[:, c] = np.interp(np.arange(256), np.nonzero(good)[0], lut[good, c])
    lut *= (np.arange(256) / 255.0 / np.maximum(lut @ LW, 1e-6))[:, None]          # exact brightness
    red_mid = np.median(rl)
    body = ndimage.gaussian_filter(np.where(sk, Lc, np.nan_to_num(s_est @ LW)), BODY_BLUR)
    body_mid = np.median(Lc[sk & (yy > 1000)])
    fl = np.clip(red_mid * (body / body_mid) ** 1.4, 0.02, 0.6)
    top = neckline(xx)
    below = yy - top
    fl *= 1.0 + 0.30 * np.exp(-((below - 2.0) / 2.0) ** 2) - 0.18 * np.exp(-((below - 9.0) / 5.0) ** 2)
    fabric = lut[np.clip((fl * 255).astype(int), 0, 255)]

    a = skin * np.clip(below / 1.5 + 0.5, 0.0, 1.0)
    # only the chest between the lapels (the skin at the sides is cut off by them)
    lab, _ = ndimage.label(a > 0.5)
    keep = np.unique([lab[y - y0, x - x0] for x, y in SKIN if y > neckline(x) + 4])
    chest = ndimage.binary_dilation(np.isin(lab, keep[keep > 0]), iterations=2)
    a *= ndimage.gaussian_filter(chest.astype(np.float64), 0.7)
    res = P.copy()
    # by the strands only the skin part is swapped (the hair stays); elsewhere it is all fabric,
    # so none of the skin's own detail (the crease) shows through
    target = near_hair[..., None] * (C + f[..., None] * (fabric - s_est)) + (1.0 - near_hair[..., None]) * fabric
    res[y0:y1, x0:x1] = np.clip(C + a[..., None] * (target - C), 0.0, 1.0)
    Image.fromarray((res * 255 + 0.5).astype(np.uint8)).save(out)
    print(f"saved {out}: hair {np.round(h * 255).astype(int)}, red mid {red_mid:.3f}, body mid {body_mid:.3f}")


if __name__ == "__main__":
    main()
