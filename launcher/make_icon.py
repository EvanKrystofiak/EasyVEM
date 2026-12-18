"""Draws easyvem.ico, the same picture as easyvem/ui/static/easyvem.svg. Needs Pillow."""
import os

from PIL import Image, ImageDraw

S = 16                                       # drawn this much larger, then reduced
BACK, LINE, TEAL = (28, 33, 43), (58, 65, 80), (23, 195, 178)


def main():
    im = Image.new("RGBA", (64 * S, 64 * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, 64 * S - 1, 64 * S - 1], 14 * S, fill=LINE)
    d.rounded_rectangle([2 * S, 2 * S, 62 * S - 1, 62 * S - 1], 12 * S, fill=BACK)
    for top, part in ((32, 0.12), (21, 0.28), (10, 1.0)):
        p = [(x * S, y * S) for x, y in ((32, top), (54, top + 11), (32, top + 22), (10, top + 11))]
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        g = ImageDraw.Draw(layer)
        g.polygon(p, fill=TEAL + (round(255 * part),))
        g.line(p + p[:2], fill=TEAL + (255,), width=round(2.6 * S), joint="curve")
        im.alpha_composite(layer)
    sizes = (16, 20, 24, 32, 48, 64, 128, 256)
    im.resize((256, 256), Image.LANCZOS).save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "easyvem.ico"), sizes=[(s, s) for s in sizes])


if __name__ == "__main__":
    main()
