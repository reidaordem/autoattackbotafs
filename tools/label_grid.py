"""Passo 2: rotular candidatos em GRADE (bem mais rápido que um por um).

    python -m tools.label_grid data/candidates [--model models/bar.joblib]

Cada página mostra vários crops. Borda VERDE = 1 (barra de mob), VERMELHA = 0.
    clique      alterna o rótulo do crop
    espaço/enter salva a página e avança
    a / x        marca a página inteira como 1 / 0
    b            volta uma página
    q            salva e sai (dá para continuar depois de onde parou)

Sem --model, tudo começa como 1 (no seu mapa quase todo candidato É barra).
Com --model, começa com a previsão do modelo: você só corrige os erros.
Isso é "active learning" de pobre e acelera MUITO a rotulagem.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import joblib
import numpy as np

from afs.config import FeatureConfig
from afs.detector import model_score
from afs.features import features_from_window

TILE_W, TILE_H, COLS, ROWS = 240, 80, 5, 8


def load_rows(root: Path):
    with open(root / "candidates.csv") as f:
        return list(csv.DictReader(f))


def load_labels(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["crop"]: int(r["label"]) for r in csv.DictReader(f)}


def save_labels(path: Path, labels: dict):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["crop", "label"])
        for k, v in labels.items():
            w.writerow([k, v])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model")
    args = ap.parse_args()

    root = Path(args.root)
    rows = load_rows(root)
    lab_path = root / "labels.csv"
    labels = load_labels(lab_path)

    model = fc = thr = None
    if args.model:
        b = joblib.load(args.model)
        model, thr, fc = b["model"], b["threshold"], FeatureConfig(**b["feature_config"])

    todo = [r for r in rows if r["crop"] not in labels]
    print(f"{len(labels)} já rotulados, {len(todo)} faltando")
    per_page = COLS * ROWS
    page = 0
    state = {}

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            i = (y // TILE_H) * COLS + x // TILE_W
            if i < len(state["items"]):
                state["lab"][i] ^= 1

    cv2.namedWindow("label")
    cv2.setMouseCallback("label", on_mouse)

    while 0 <= page * per_page < len(todo):
        items = todo[page * per_page:(page + 1) * per_page]
        imgs = [cv2.imread(str(root / "crops" / r["crop"])) for r in items]
        if model is not None:
            X = np.stack([features_from_window(im, int(r["w"]) / int(r["h"]), float(r["fill"]), fc)
                          for im, r in zip(imgs, items)])
            init = (model_score(model, X) >= thr).astype(int).tolist()
        else:
            init = [1] * len(items)
        state["items"], state["lab"] = items, [labels.get(r["crop"], v) for r, v in zip(items, init)]

        while True:
            canvas = np.zeros((ROWS * TILE_H, COLS * TILE_W, 3), np.uint8)
            for i, im in enumerate(imgs):
                r, c = divmod(i, COLS)
                tile = cv2.resize(im, (TILE_W - 6, TILE_H - 6), interpolation=cv2.INTER_NEAREST)
                color = (0, 200, 0) if state["lab"][i] else (0, 0, 230)
                y0, x0 = r * TILE_H, c * TILE_W
                canvas[y0:y0 + TILE_H, x0:x0 + TILE_W] = color
                canvas[y0 + 3:y0 + TILE_H - 3, x0 + 3:x0 + TILE_W - 3] = tile
            cv2.setWindowTitle("label", f"pagina {page + 1}/{(len(todo) - 1) // per_page + 1}")
            cv2.imshow("label", canvas)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord(" "), 13):
                for r, v in zip(items, state["lab"]):
                    labels[r["crop"]] = v
                save_labels(lab_path, labels)
                page += 1
                break
            if k == ord("a"):
                state["lab"] = [1] * len(items)
            if k == ord("x"):
                state["lab"] = [0] * len(items)
            if k == ord("b"):
                page = max(0, page - 1)
                break
            if k == ord("q"):
                save_labels(lab_path, labels)
                print(f"salvo: {len(labels)} rótulos em {lab_path}")
                return
    save_labels(lab_path, labels)
    print(f"acabou! {len(labels)} rótulos em {lab_path}")


if __name__ == "__main__":
    main()
