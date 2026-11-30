"""Passo 4a: medir barra -> corpo na mão, em amostras aleatórias.

    python -m tools.annotate_body data/candidates --n 150

Para cada barra rotulada como 1, mostra a região ao redor. Você clica:
    1º clique = topo da cabeça      2º clique = pé (ou base do corpo)
    3º clique (opcional) = lado esquerdo, 4º = lado direito  -> largura
    enter = confirma    r = refaz    s = pula (mob coberto, cortado...)    q = sai
Salva em data/candidates/body.csv. Depois rode tools.calibrate_geometry.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2

SCALE = 4  # zoom da janela


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    with open(root / "labels.csv") as f:
        pos = {r["crop"] for r in csv.DictReader(f) if r["label"] == "1"}
    with open(root / "candidates.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["crop"] in pos]
    random.Random(args.seed).shuffle(rows)

    out_path = root / "body.csv"
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            done = {r["crop"] for r in csv.DictReader(f)}
    new_file = not out_path.exists()
    fout = open(out_path, "a", newline="")
    w = csv.writer(fout)
    if new_file:
        w.writerow(["crop", "src", "x", "y", "w", "h", "head_y", "feet_y", "left_x", "right_x", "frame_h"])

    clicks = []
    cv2.namedWindow("body")
    cv2.setMouseCallback("body", lambda ev, x, y, *_: clicks.append((x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)

    count = 0
    for r in rows:
        if count >= args.n or r["crop"] in done:
            continue
        frame = cv2.imread(r["src"])
        if frame is None:
            continue
        x, y, bw, h = (int(r[k]) for k in ("x", "y", "w", "h"))
        cx = x + bw // 2
        x0, x1 = max(0, cx - 5 * h), min(frame.shape[1], cx + 5 * h)
        y0, y1 = max(0, y - 2 * h), min(frame.shape[0], y + 14 * h)
        roi = cv2.resize(frame[y0:y1, x0:x1], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
        clicks.clear()
        while True:
            vis = roi.copy()
            cv2.rectangle(vis, ((x - x0) * SCALE, (y - y0) * SCALE),
                          ((x + bw - x0) * SCALE, (y + h - y0) * SCALE), (0, 255, 255), 1)
            for i, (px, py) in enumerate(clicks):
                cv2.drawMarker(vis, (px, py), (0, 0, 255) if i < 2 else (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.imshow("body", vis)
            k = cv2.waitKey(30) & 0xFF
            if k == ord("q"):
                fout.close()
                print(f"{count} anotações novas em {out_path}")
                return
            if k == ord("r"):
                clicks.clear()
            if k == ord("s"):
                break
            if k == 13 and len(clicks) >= 2:
                head = clicks[0][1] / SCALE + y0
                feet = clicks[1][1] / SCALE + y0
                lx = clicks[2][0] / SCALE + x0 if len(clicks) >= 4 else ""
                rx = clicks[3][0] / SCALE + x0 if len(clicks) >= 4 else ""
                w.writerow([r["crop"], r["src"], x, y, bw, h, head, feet, lx, rx, r["frame_h"]])
                fout.flush()
                count += 1
                break
    fout.close()
    print(f"{count} anotações novas em {out_path}")


if __name__ == "__main__":
    main()
