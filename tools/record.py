"""Grava uma SESSÃO de dataset: uma pasta nova por execução.

    python -m tools.record --out dataset --every 0.5 --tag mapa2_fighters

Uma pasta por sessão é o que permite a validação por grupo no train.py
(--group-by folder). Grave sessões VARIADAS: outros mapas, com fighters
equipados, usando skills, zoom diferente, câmera de cima, de lado...
F7 para parar.
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

from afs import winio
from afs.config import Config
from bot import frames_from_screen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--every", type=float, default=0.5, help="segundos entre prints")
    ap.add_argument("--tag", default="")
    ap.add_argument("--config", default="config.json")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    name = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else "")
    out = Path(args.out) / name
    out.mkdir(parents=True)
    print(f"gravando em {out} (F7 para parar)")
    n, last = 0, 0.0
    for frame, _ in frames_from_screen(cfg):
        if winio.key_pressed(cfg.bot.quit_key):
            break
        if time.perf_counter() - last >= args.every:
            cv2.imwrite(str(out / f"{n:06d}.png"), frame)
            n, last = n + 1, time.perf_counter()
        time.sleep(0.01)
    print(f"{n} frames salvos")


if __name__ == "__main__":
    main()
