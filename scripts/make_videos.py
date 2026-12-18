"""Encode the exported frame folders into videos, without ffmpeg.

OpenCV's VideoWriter is used because no ffmpeg binary is available here.
mp4v in an .mp4 container plays in VLC, QuickTime and most players; if a
browser refuses it, re-encode to H.264 elsewhere.
"""
from __future__ import annotations
import argparse, glob, json, os
import cv2

FOLDERS = ("rgb_gt", "rgb_pred", "lidar_gt", "lidar_pred")


def encode(src, dst, fps, label=None):
    files = sorted(glob.glob(f"{src}/*.png"))
    if not files:
        return None
    h, w = cv2.imread(files[0]).shape[:2]
    vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise SystemExit(f"VideoWriter could not open {dst}")
    for f in files:
        im = cv2.imread(f)
        if label:
            cv2.putText(im, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(im, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 2, cv2.LINE_AA)
        vw.write(im)
    vw.release()
    return len(files), w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="exports/video")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--label", action="store_true", help="burn a caption in")
    ap.add_argument("--quad", action="store_true", help="also write a 2x2 tile")
    args = ap.parse_args()

    names = {"rgb_gt": "original RGB", "rgb_pred": "generated RGB",
             "lidar_gt": "original LiDAR", "lidar_pred": "generated LiDAR"}
    for f in FOLDERS:
        out = f"{args.dir}/{f}.mp4"
        r = encode(f"{args.dir}/{f}", out, args.fps,
                   names[f] if args.label else None)
        if r:
            n, w, h = r
            print(f"  {out}  {n} frames  {w}x{h}  "
                  f"{os.path.getsize(out)/2**20:.1f} MB")

    if args.quad:
        import numpy as np
        seqs = {f: sorted(glob.glob(f"{args.dir}/{f}/*.png")) for f in FOLDERS}
        h, w = cv2.imread(seqs["rgb_gt"][0]).shape[:2]
        out = f"{args.dir}/quad.mp4"
        vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (w * 2, h * 2))
        for i in range(len(seqs["rgb_gt"])):
            cells = []
            for f in FOLDERS:
                im = cv2.imread(seqs[f][i])
                cv2.putText(im, names[f], (12, 34), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(im, names[f], (12, 34), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 255), 2, cv2.LINE_AA)
                cells.append(im)
            frame = np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])])
            vw.write(frame)
        vw.release()
        print(f"  {out}  {w*2}x{h*2}  {os.path.getsize(out)/2**20:.1f} MB")


if __name__ == "__main__":
    main()
