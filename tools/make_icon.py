"""Build the launcher icon from the game's own ICON0.PNG (read from the
user's disc dump at build time; the image is never stored in the repo).

usage: python -I make_icon.py <ICON0.PNG> <res dir>
writes <res>/mipmap-<density>/ic_launcher.png for each density.
"""
import os
import sys

from PIL import Image, ImageDraw

SIZES = {"mdpi": 48, "hdpi": 72, "xhdpi": 96, "xxhdpi": 144, "xxxhdpi": 192}
BG = (18, 22, 30, 255)          # the overlay's card colour


def icon(src, size):
    big = size * 4                              # draw large, then downsample
    im = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, big - 1, big - 1), radius=big // 5, fill=255)
    im.paste(Image.new("RGBA", (big, big), BG), (0, 0), mask)
    w = int(big * 0.94)
    h = round(src.height * w / src.width)
    logo = src.resize((w, h), Image.LANCZOS)
    im.alpha_composite(logo, ((big - w) // 2, (big - h) // 2))
    return im.resize((size, size), Image.LANCZOS)


def main():
    src = Image.open(sys.argv[1]).convert("RGBA")
    for name, size in SIZES.items():
        d = os.path.join(sys.argv[2], "mipmap-" + name)
        os.makedirs(d, exist_ok=True)
        icon(src, size).save(os.path.join(d, "ic_launcher.png"))


if __name__ == "__main__":
    main()
