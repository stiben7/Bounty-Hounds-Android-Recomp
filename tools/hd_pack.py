"""Build an HD texture pack with Real-ESRGAN, from textures the game dumped.

  1. In the game's settings, turn on "Dump textures for packs" and play:
     every new texture is saved as textures/dump/<hash>.png on the phone.
  2. Run this script. It pulls the dumps, upscales the new ones on your GPU
     with realesrgan-ncnn-vulkan, converts them to .bht and pushes them to
     textures/replace/. Keep "HD texture pack" on in the game.

The pack is made from the game's art: keep it on your own devices (the
default work folder, ../texpack, is outside the repository).

usage: python -I tools/hd_pack.py [--work DIR] [--model NAME] [--esrgan EXE]
                                  [--max-side N] [--no-pull] [--no-push]
models: realesrgan-x4plus-anime (default, clean art and text),
        realesrgan-x4plus (more texture detail), realesr-animevideov3-x4
"""
import argparse
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

import numpy as np
from PIL import Image, ImageFilter

PKG = "io.github.stiben7.bhrecomp"
DEVICE_DIR = f"/sdcard/Android/data/{PKG}/files/textures"
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def adb(*args):
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    return subprocess.run(["adb", *args], env=env, check=True, timeout=600)


def fill_transparent(rgba):
    """Give fully transparent pixels the colour of nearby opaque ones, so the
    upscaler and later filtering never pull in black or garbage edges."""
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    if a.min() > 0:
        return rgba
    rgb = rgba[..., :3].astype(np.float32)
    acc, wsum = rgb * a, a.copy()
    out = rgb.copy()
    hole = (a[..., 0] == 0)
    for _ in range(64):                       # grow colours into the holes
        if not hole.any():
            break
        pad_c = np.pad(acc, ((1, 1), (1, 1), (0, 0)), mode="edge")
        pad_w = np.pad(wsum, ((1, 1), (1, 1), (0, 0)), mode="edge")
        c = sum(pad_c[1 + dy:pad_c.shape[0] - 1 + dy, 1 + dx:pad_c.shape[1] - 1 + dx]
                for dy in (-1, 0, 1) for dx in (-1, 0, 1))
        w = sum(pad_w[1 + dy:pad_w.shape[0] - 1 + dy, 1 + dx:pad_w.shape[1] - 1 + dx]
                for dy in (-1, 0, 1) for dx in (-1, 0, 1))
        got = hole & (w[..., 0] > 0)
        out[got] = c[got] / w[got]
        acc[got] = out[got]
        wsum[got] = 1.0
        hole &= ~got
    res = rgba.copy()
    res[..., :3] = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return res


def alpha_is_data(rgba):
    """Textures that keep other data in alpha (character skins: a glow mask, near
    zero almost everywhere) and are drawn with alpha ignored: the colour of their
    "transparent" texels is the real art, so it is upscaled as it is.
    Matches premul_ok() in runtime/gpu/gpu_vk.c."""
    m = rgba[..., 3] < 128
    if m.sum() * 2 < m.size:
        return False
    return float(rgba[..., :3][m].astype(np.float64).std(axis=0).mean()) > 12.0


def write_bht(path, img):
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    h, w = rgba.shape[:2]
    with open(path + ".tmp", "wb") as f:
        f.write(b"BHT1" + struct.pack("<II", w, h))
        f.write(zlib.compress(rgba.tobytes(), 6))
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=os.path.join(REPO, "..", "texpack"))
    ap.add_argument("--model", default="realesrgan-x4plus-anime")
    ap.add_argument("--esrgan", default=os.path.join(REPO, "..", "third_party", "realesrgan", "realesrgan-ncnn-vulkan.exe"))
    ap.add_argument("--max-side", type=int, default=512, help="skip textures larger than this")
    ap.add_argument("--ai-sizes", default="512x512,256x256",
                    help="texture sizes upscaled with plain Real-ESRGAN (the opening movie and credits frames)")
    ap.add_argument("--ai-mix", type=float, default=0.35,
                    help="world textures: share of Real-ESRGAN in the blend with sharpened Lanczos (0 = no AI)")
    ap.add_argument("--rebuild", action="store_true", help="redo textures already in the pack")
    ap.add_argument("--no-pull", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()

    dump, repl = os.path.join(a.work, "dump"), os.path.join(a.work, "replace")
    os.makedirs(dump, exist_ok=True)
    os.makedirs(repl, exist_ok=True)
    if not a.no_pull:
        adb("pull", f"{DEVICE_DIR}/dump/.", dump)
        try:
            adb("pull", f"{DEVICE_DIR}/ui.txt", os.path.join(a.work, "ui.txt"))
        except subprocess.CalledProcessError:
            print("no ui.txt on the device yet")
    ui_path = os.path.join(a.work, "ui.txt")
    ui = set(open(ui_path).read().split()) if os.path.exists(ui_path) else set()

    todo = []
    for name in sorted(os.listdir(dump)):
        stem, ext = os.path.splitext(name)
        if ext.lower() != ".png" or len(stem) != 16 or (not a.rebuild and os.path.exists(os.path.join(repl, stem + ".bht"))):
            continue
        im = Image.open(os.path.join(dump, name))
        if max(im.size) > a.max_side or min(im.size) < 4:
            continue
        todo.append((stem, im.convert("RGBA")))
    ai_sizes = {tuple(int(v) for v in s.split("x")) for s in a.ai_sizes.split(",") if s}
    pure = {stem for stem, im in todo if im.size in ai_sizes or stem in ui}
    print(f"{len(todo)} textures: {len(pure)} UI/credits with {a.model}, "
          f"{len(todo) - len(pure)} world textures with {a.ai_mix:.0%} AI + sharpened Lanczos, locked to the original")
    if todo:
        upscale(a, todo, repl, pure)
    print(f"pack: {repl} ({len([n for n in os.listdir(repl) if n.endswith('.bht')])} textures)")
    if not a.no_push:
        push(repl)


def lock_to(img, orig, rounds=4):
    """Back-projection: nudge the upscale until shrinking it gives back the
    original pixels, so colours and shapes stay those of the real texture."""
    x = np.asarray(img, dtype=np.float32)
    o = np.asarray(orig, dtype=np.float32)
    for _ in range(rounds):
        down = np.asarray(Image.fromarray(np.clip(x, 0, 255).astype(np.uint8)).resize(orig.size, Image.BOX), dtype=np.float32)
        err = np.clip(o - down + 128, 0, 255).astype(np.uint8)
        x += np.asarray(Image.fromarray(err).resize(img.size, Image.BICUBIC), dtype=np.float32) - 128
    return Image.fromarray(np.clip(x + 0.5, 0, 255).astype(np.uint8))


def guided(ai, orig_rgb, mix):
    """World textures: mostly sharpened Lanczos (only the texture's own pixels),
    a little Real-ESRGAN for clean edges, then locked to the original."""
    lan = orig_rgb.resize(ai.size, Image.LANCZOS).filter(ImageFilter.UnsharpMask(radius=2.5, percent=250, threshold=2))
    return lock_to(Image.blend(lan, ai, mix), orig_rgb)


def upscale(a, todo, repl, pure=()):
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "in"), os.path.join(tmp, "out")
        os.makedirs(src)
        os.makedirs(dst)
        alphas = {}
        for stem, im in todo:
            rgba = np.asarray(im, dtype=np.uint8)
            if not alpha_is_data(rgba):
                rgba = fill_transparent(rgba)
            Image.fromarray(rgba[..., :3], "RGB").save(os.path.join(src, stem + ".png"))
            if rgba[..., 3].min() < 255:
                alphas[stem] = Image.fromarray(rgba[..., 3], "L")
        subprocess.run([a.esrgan, "-i", src, "-o", dst, "-n", a.model, "-s", "4", "-f", "png"], check=True)
        for stem, im in todo:
            out = os.path.join(dst, stem + ".png")
            if not os.path.exists(out):
                print("  no output for", stem)
                continue
            up = Image.open(out).convert("RGB")
            if stem not in pure:
                up = guided(up, Image.open(os.path.join(src, stem + ".png")).convert("RGB"), a.ai_mix)
            if stem in alphas:                 # alpha: smooth resample, edges stay soft
                al = alphas[stem].resize(up.size, Image.LANCZOS)
                up = Image.merge("RGBA", (*up.split(), al))
            write_bht(os.path.join(repl, stem + ".bht"), up)


def push(repl):
    # adb push cannot chown inside the app's own folder: stage next to it, then copy
    stage = DEVICE_DIR.rsplit("/", 1)[0] + "/hd_incoming"
    adb("shell", f"rm -rf {stage} && mkdir -p {stage}")
    adb("push", repl + "/.", stage + "/")
    # world-readable: the files belong to adb's shell user, the game runs as the app
    adb("shell", f"cp {stage}/*.bht {DEVICE_DIR}/replace/ && chmod 644 {DEVICE_DIR}/replace/*.bht && rm -rf {stage}")
    print("pushed: turn 'HD texture pack' off and on in the game to pick up new files")


if __name__ == "__main__":
    sys.exit(main())
