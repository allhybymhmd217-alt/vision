#!/usr/bin/env python3
"""Turn the wall behind the figure in ears.jpg purple, nothing else.

1. Figure vs wall: a marker watershed on the picture's edges at half size. The
   render's outline is sharp and the wall's window light is soft, so the wall,
   grown in from the frame, stops at the figure's outline. Markers: the frame
   (minus where the clothes reach the bottom edge) and a few points on the dark
   wall are wall; the near-black hair (its one big piece) and a few points on the
   face, skin, collar and sleeves are figure.
2. The cut is snapped back to full size with a guided filter (the picture as
   guide), which gives the hair tips and the outline their soft edge.
3. The wall keeps its own brightness (window light and shadows) and only its
   colour changes, to PURPLE (or --colour R,G,B; --brightness scales the wall's
   light, --strength how much of the colour); the figure is untouched.
   --cut-from FILE takes the figure's outline from another version of the picture.

    python3 purple_bg.py ears.jpg ears_purple.png
    python3 purple_bg.py ears.jpg ears_blue.png --colour 30,70,255 --brightness 0.6 --strength 0.9
"""

import heapq
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

LW = np.array([0.2126, 0.7152, 0.0722])
PURPLE = np.array([0.56, 0.30, 0.95])    # the hue the wall takes (scaled to each pixel's brightness)
STRENGTH = 0.8                           # how much of that hue (1 = full)

# 1x points on the figure (face, hair, skin, sleeves)
FIGURE = [(560, 250), (470, 560), (640, 620), (640, 900), (900, 800), (980, 720), (235, 940),
          (330, 1150), (1050, 1150), (700, 1200), (520, 1050), (330, 820), (450, 150), (850, 200),
          # the white collar, which is as light as the lit wall
          (172, 815), (235, 909), (313, 1035), (408, 1129), (533, 1176),
          (1105, 750), (1100, 800), (1082, 878), (1003, 972), (846, 1097), (721, 1191),
          # the left shoulder, in the wall's light behind the hair strand
          (280, 820), (300, 900), (320, 980), (350, 1040)]
# 1x points on the wall: the dark wall right of the hair is almost as dark as the hair
WALL = [(1050, 250), (1150, 350), (1200, 500), (1150, 600), (1100, 450), (950, 90), (1180, 150)]
# where the clothes reach the bottom edge (that stretch of the frame is not wall)
BOTTOM_FIGURE = (250, 1150)
HAIR_DARK = 0.11                         # anything darker is hair (the wall's darkest is 0.16)


def watershed(grad, labels):
    """Priority flood: every unlabelled pixel takes the label that reaches it first,
    through the lowest edges."""
    H, W = grad.shape
    lab = labels.copy()
    heap = []
    ys, xs = np.nonzero(lab)
    for y, x in zip(ys, xs):
        heapq.heappush(heap, (grad[y, x], y, x))
    while heap:
        _, y, x = heapq.heappop(heap)
        l = lab[y, x]
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and lab[ny, nx] == 0:
                lab[ny, nx] = l
                heapq.heappush(heap, (grad[ny, nx], ny, nx))
    return lab


def guided(I, p, r, eps):
    m = lambda x: ndimage.uniform_filter(x, 2 * r + 1)
    mI, mp = m(I), m(p)
    a = (m(I * p) - mI * mp) / (m(I * I) - mI * mI + eps)
    return np.clip(m(a) * I + m(mp - a * mI), 0.0, 1.0)


def main():
    src, out = sys.argv[1:3]
    opt = dict(zip(sys.argv[3::2], sys.argv[4::2]))
    colour = np.array([float(v) for v in opt["--colour"].split(",")]) / 255.0 if "--colour" in opt else PURPLE
    bright = float(opt.get("--brightness", 1.0))
    strength = float(opt.get("--strength", STRENGTH))
    P = np.asarray(Image.open(src).convert("RGB"), np.float64) / 255.0
    H, W = P.shape[:2]
    L = P @ LW

    # 1) the cut, at half size
    cut = opt.get("--cut-from", src)                                 # the cut can come from the original
    h = np.asarray(Image.open(cut).convert("RGB").resize((W // 2, H // 2), Image.LANCZOS), np.float64) / 255.0
    hs = ndimage.gaussian_filter(h, (0.7, 0.7, 0))
    grad = np.max([np.hypot(ndimage.sobel(hs[..., c], 0), ndimage.sobel(hs[..., c], 1)) for c in range(3)], 0)
    labels = np.zeros(grad.shape, np.int32)
    labels[0, :] = labels[:, 0] = labels[:, -1] = 1                  # wall: the frame ...
    b0, b1 = BOTTOM_FIGURE[0] // 2, BOTTOM_FIGURE[1] // 2
    labels[-1, :b0] = labels[-1, b1:] = 1                            # ... except under the clothes
    hair = ndimage.binary_erosion((h @ LW) < HAIR_DARK, iterations=2)
    lab, n = ndimage.label(hair)                                     # the hair is one piece; dark
    hair = lab == 1 + np.argmax(ndimage.sum(hair, lab, range(1, n + 1)))   # specks on the wall are not
    labels[hair] = 2                                                 # figure: the hair
    for pts, l in ((FIGURE, 2), (WALL, 1)):
        for x, y in pts:
            labels[y // 2 - 3:y // 2 + 4, x // 2 - 3:x // 2 + 4] = l
    wall = watershed(grad, labels) == 1

    # 2) back to full size, edges snapped to the picture
    w = np.asarray(Image.fromarray((wall * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), np.float64) / 255.0
    alpha = guided(L, w, 3, 1e-4)
    alpha = np.clip((alpha - 0.05) / 0.9, 0.0, 1.0)

    # 3) the wall in the new colour, at its own brightness (times --brightness)
    Lw = L * bright
    tone = colour / (colour @ LW)
    wall_rgb = Lw[..., None] + strength * (Lw[..., None] * tone - Lw[..., None])
    over = np.clip(wall_rgb, 0.0, 1.0)                               # what clips goes to the other channels
    wall_rgb = over + ((Lw - over @ LW) / np.maximum(1.0 - over @ LW, 1e-6))[..., None] * (1.0 - over) * (Lw > over @ LW)[..., None]
    res = P * (1.0 - alpha[..., None]) + np.clip(wall_rgb, 0.0, 1.0) * alpha[..., None]
    Image.fromarray((np.clip(res, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out)
    print(f"saved {out} ({W}x{H}), wall {alpha.mean():.0%} of the picture")


if __name__ == "__main__":
    main()
