#!/usr/bin/env bash
# Rebuild every picture.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
save_jpg() { python3 -c "import sys; from PIL import Image; im = Image.open(sys.argv[1]); im.save(sys.argv[2], quality=int(sys.argv[3]), subsampling=0, icc_profile=im.info.get('icc_profile'))" "$1" "$2" "${3:-95}"; }

# final: the halo of the user's edit (edit.jpg) enlarged 1.27x and turned 5 degrees,
# same frame (no zoom out)
python3 enlarge_halo.py edit.jpg source.jpg halo_final.png                          # 1254x1254
python3 upscale.py halo_final.png halo_final_2x.png --scale 2 --plain               # 2508x2508
save_jpg halo_final_2x.png halo_final_2x.jpg 100                              # 3.9 MB, under 4 MB
python3 -c "from PIL import Image, ImageOps; ImageOps.expand(Image.open('halo_final.png').convert('RGB'), 173, 'white').save('halo_mlbb_hq.png', optimize=True)"  # 1600x1600 white frame, picture untouched
python3 -c "from PIL import Image, ImageOps; ImageOps.expand(Image.open('halo_final.png').convert('RGB').resize((400, 400), Image.LANCZOS, reducing_gap=3.0), 56, 'white').save('halo_mlbb_512.png', optimize=True)"  # same layout at 512 for MLBB

# wings: the black-and-white picture in the edit's colours, with the same halo
python3 wings_halo.py wings.jpg edit.jpg source.jpg wings_final.png                  # 1200x1175

# anime: recoloured with the same palette, its own halo included
python3 recolor.py anime.jpg edit.jpg source.jpg anime_final.png                    # 1200x1200
python3 beautify.py anime.jpg edit.jpg source.jpg anime_art.png                     # the art pass, 2400x2400
save_jpg anime_art.png anime_art.jpg

# spear: the golden picture in the same colours, with the same halo (mirrored, over the crown)
python3 wings_halo.py spear.jpg edit.jpg source.jpg spear_final.png --cx 468 --cy 138 --scale 0.78 --rotate -8  # 1099x1099

# red and chains: the pictures keep their own colours; the same halo in a colour taken from them
python3 wings_halo.py red.png edit.jpg source.jpg red_final.png --cx 735 --cy 84 --scale 1.1 --rotate -12.1 --keep-colours --tint 255,120,140 --match-quality  # rose; centred on the hair dome, 0.93 of its width, 6 deg; as soft and grainy as the picture
python3 wings_halo.py chains.jpg edit.jpg source.jpg chains_final.png --cx 248 --cy 148 --scale 0.78 --rotate -16.9 --no-mirror --keep-colours --tint 255,110,200  # pink; on the head axis, -35 deg

# ears: only the wall behind her turns purple, or dark blue
python3 purple_bg.py ears.jpg ears_purple.png                                     # 1254x1254
python3 purple_bg.py ears.jpg ears_blue.png --colour 20,50,200 --brightness 0.45 --strength 0.95   # dark blue
python3 cover.py ears.jpg ears_covered.png                                         # the red top raised over the chest
python3 purple_bg.py ears_covered.png ears_red.png --cut-from ears.jpg --colour 110,8,18 --brightness 0.35 --strength 0.95  # and a dark red wall

# v2: zoom out of source.jpg with the thin clean ring
python3 zoom_out.py source.jpg build/extended.png                                   # 1440x1456
python3 upscale.py build/extended.png build/extended_2x.png --scale 2 --screen-origin 120 236
python3 add_halo.py build/extended.png halo_v2.png
python3 add_halo.py build/extended_2x.png halo_v2_2x.png --scale 2
save_jpg halo_v2_2x.png halo_v2_2x.jpg
