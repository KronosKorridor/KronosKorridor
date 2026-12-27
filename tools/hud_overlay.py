"""Puts HUD/labels over the renderings: python3 hud_overlay.py in.png out.png"""

import os, sys
from PIL import Image, ImageDraw, ImageFont

F = lambda n, b=True: ImageFont.truetype(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'font.ttf'), n
)


def hud(im, m, pct, acc):
    d = ImageDraw.Draw(im, 'RGBA')
    HALF_WIDTH, HEIGHT = im.size
    d.text((60, 46), f'{m} m', font=F(46), fill=(255, 255, 255, 235))
    d.text((62, 102), 'BEST 412 m', font=F(20, False), fill=(255, 255, 255, 170))
    n = 12
    w = 34
    x0 = HALF_WIDTH - 60 - n * (w + 6)
    d.text((x0, 44), 'STUCK', font=F(20), fill=(255, 255, 255, 200))
    d.text((HALF_WIDTH - 62, 44), f'{pct} %', font=F(20), fill=(255, 255, 255, 235), anchor='ra')
    for i in range(n):
        d.rounded_rectangle(
            (x0 + i * (w + 6), 76, x0 + i * (w + 6) + w, 96),
            5,
            fill=(*acc, 245) if i < round(pct / 100 * n) else (0, 0, 0, 110),
        )
    return im


hud(Image.open(sys.argv[1]).convert('RGB'), 187, 25, (255, 120, 40)).save(sys.argv[2])
