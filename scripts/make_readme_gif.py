"""Build a small looping GIF for the README.

GitHub strips <video> from markdown, so an animated GIF is the only thing that
plays continuously on a repository homepage. That trades quality for autoplay,
and the file has to stay small enough not to punish page load, so this
subsamples frames and reduces the palette.
"""
from __future__ import annotations
import argparse, os
import cv2
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="exports/video/quad.mp4")
    ap.add_argument("--out", default="docs/demo.gif")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--every", type=int, default=3, help="keep every Nth frame")
    ap.add_argument("--max-frames", type=int, default=110)
    ap.add_argument("--colors", type=int, default=96)
    ap.add_argument("--fps", type=float, default=8.0, help="playback rate")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.src)
    frames, i = [], 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if i % args.every == 0:
            h, w = im.shape[:2]
            nh = int(round(args.width * h / w))
            im = cv2.resize(im, (args.width, nh), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
            if len(frames) >= args.max_frames:
                break
        i += 1
    cap.release()
    if not frames:
        raise SystemExit(f"no frames read from {args.src}")

    pal = frames[0].quantize(colors=args.colors, method=Image.MEDIANCUT)
    qs = [f.quantize(palette=pal, dither=Image.FLOYDSTEINBERG) for f in frames]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    qs[0].save(args.out, save_all=True, append_images=qs[1:],
               duration=int(1000 / args.fps), loop=0, optimize=True)
    mb = os.path.getsize(args.out) / 2**20
    print(f"{args.out}  {len(qs)} frames  {qs[0].size[0]}x{qs[0].size[1]}  "
          f"{args.fps:g} fps  {len(qs)/args.fps:.1f}s loop  {mb:.1f} MB")


if __name__ == "__main__":
    main()
