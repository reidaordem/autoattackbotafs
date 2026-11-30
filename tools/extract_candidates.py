"""Passo 1 do dataset: roda o gerador HSV em todas as imagens e salva o crop
de cada candidato + metadados num CSV.

    python -m tools.extract_candidates dataset/ --out data/candidates --group-by folder

Saída:
    data/candidates/crops/*.png       janelas no tamanho ORIGINAL (sem resize)
    data/candidates/candidates.csv    crop, src, group, x, y, w, h, fill, frame_w, frame_h
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from afs.candidates import find_bar_candidates
from afs.config import Config
from afs.features import crop_window
from afs.io_utils import assign_groups, list_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default="data/candidates")
    ap.add_argument("--group-by", default="folder", help="folder | block:N")
    ap.add_argument("--config")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    src = Path(args.src)
    out = Path(args.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)

    paths = list_images(src)
    groups = assign_groups(paths, src, args.group_by)
    n_total = 0
    with open(out / "candidates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["crop", "src", "group", "x", "y", "w", "h", "fill", "frame_w", "frame_h"])
        for i, (p, g) in enumerate(zip(paths, groups)):
            frame = cv2.imread(str(p))
            if frame is None:
                continue
            for j, c in enumerate(find_bar_candidates(frame, cfg.bar)):
                name = f"{i:06d}_{j:02d}.png"
                cv2.imwrite(str(out / "crops" / name), crop_window(frame, c, cfg.feat))
                w.writerow([name, str(p), g, c.x, c.y, c.w, c.h, f"{c.fill:.4f}",
                            frame.shape[1], frame.shape[0]])
                n_total += 1
            if i % 200 == 0:
                print(f"[{i}/{len(paths)}] candidatos até agora: {n_total}")
    print(f"pronto: {n_total} candidatos de {len(paths)} imagens, {len(set(groups))} grupos")


if __name__ == "__main__":
    main()
