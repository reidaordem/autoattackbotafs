"""Visualiza o pipeline em imagens: máscara, candidatos, score, caixa do corpo
e ponto de clique.

    python -m tools.debug_view dataset/ --out debug/ [--model models/bar.joblib] [--show]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from afs.candidates import bar_mask
from afs.config import Config
from afs.detector import Detector
from afs.features import window_rect
from afs.io_utils import list_images


def draw(frame: np.ndarray, det: Detector) -> np.ndarray:
    vis = frame.copy()
    dets = det.detect(frame)
    for d in dets:
        c = d.bar
        cv2.rectangle(vis, (c.x, c.y), (c.x + c.w, c.y + c.h), (0, 255, 255), 1)
        x0, y0, x1, y1 = window_rect(c, det.cfg.feat)
        cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 0), 1)
        bx0, by0, bx1, by1 = d.box
        cv2.rectangle(vis, (bx0, by0), (bx1, by1), (0, 255, 0), 2)
        cv2.drawMarker(vis, d.click, (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(vis, f"h={c.h} s={d.score:.2f}", (bx0, by1 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default="debug")
    ap.add_argument("--model")
    ap.add_argument("--config")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    det = Detector(cfg, args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    src = Path(args.src)
    paths = [src] if src.is_file() else list_images(src)
    for p in paths:
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        vis = draw(frame, det)
        mask = cv2.cvtColor(bar_mask(frame, cfg.bar), cv2.COLOR_GRAY2BGR)
        cv2.imwrite(str(out / f"{p.stem}_det.png"), vis)
        cv2.imwrite(str(out / f"{p.stem}_mask.png"), mask)
        if args.show:
            cv2.imshow("det", vis)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    print(f"{len(paths)} imagens -> {out}/")


if __name__ == "__main__":
    main()
