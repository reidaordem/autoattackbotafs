"""Passo 4b: transforma as anotações de corpo em razões e testa as hipóteses.

    python -m tools.calibrate_geometry data/candidates --config config.json

O que ele responde:
  1. A razão (corpo / barra) é constante? -> olhe o coeficiente de variação
     (desvio/média). Perto de 0 = constante = a hipótese do pinhole vale.
  2. Ela depende da distância? -> regressão da razão contra log(h). Se a
     inclinação for ~0 e o R² baixo, a razão NÃO depende da distância. :)
  3. Mobs gigantes quebram a hipótese? -> eles aparecem como outliers na
     lista do final; se forem um grupo separado, vale uma razão só para eles.
Usa a MEDIANA (robusta a cliques errados) e grava em GeometryConfig.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from afs.config import Config


def describe(name, v):
    q1, med, q3 = np.percentile(v, [10, 50, 90])
    print(f"  {name:12s} mediana={med:.2f}  p10={q1:.2f}  p90={q3:.2f}  CV={v.std() / abs(v.mean()):.2f}")
    return med


def trend(name, ratio, h):
    # ratio = a + b*log(h). b ~ 0 => não depende da distância.
    A = np.c_[np.ones_like(h), np.log(h)]
    coef, *_ = np.linalg.lstsq(A, ratio, rcond=None)
    pred = A @ coef
    r2 = 1 - ((ratio - pred) ** 2).sum() / max(((ratio - ratio.mean()) ** 2).sum(), 1e-9)
    print(f"  {name:12s} vs log(h): inclinação={coef[1]:+.3f}  R²={r2:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    with open(Path(args.root) / "body.csv") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 10:
        raise SystemExit("anote pelo menos umas 30-50 barras com tools.annotate_body")

    h = np.array([float(r["h"]) for r in rows])
    bottom = np.array([float(r["y"]) for r in rows]) + h
    head = np.array([float(r["head_y"]) for r in rows])
    feet = np.array([float(r["feet_y"]) for r in rows])
    gap = (head - bottom) / h
    body = (feet - head) / h
    wrows = [r for r in rows if r["left_x"]]

    print(f"{len(rows)} anotações. Razões em unidades de altura de barra (h):")
    g_med = describe("gap", gap)
    b_med = describe("corpo", body)
    w_med = None
    if wrows:
        bw = np.array([(float(r["right_x"]) - float(r["left_x"])) / float(r["h"]) for r in wrows])
        w_med = describe("largura", bw)

    print("\nDepende da distância?")
    trend("gap", gap, h)
    trend("corpo", body, h)

    z = np.abs(body - b_med) / (np.median(np.abs(body - b_med)) * 1.4826 + 1e-9)
    out = np.where(z > 3.5)[0]
    if len(out):
        print(f"\n{len(out)} outliers (gigantes? cliques errados?):")
        for i in out[:15]:
            print(f"  corpo={body[i]:.2f}h  {rows[i]['src']}  bar=({rows[i]['x']},{rows[i]['y']})")

    cfg = Config.load(args.config)
    cfg.geom.gap_ratio = round(float(g_med), 3)
    cfg.geom.body_ratio = round(float(b_med), 3)
    if w_med:
        cfg.geom.body_w_ratio = round(float(w_med), 3)
    cfg.save(args.config)
    print(f"\nGeometryConfig atualizado em {args.config}: {cfg.geom}")

    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].scatter(h, gap, s=10); ax[0].set_xlabel("h da barra (px)"); ax[0].set_ylabel("gap / h")
        ax[1].scatter(h, body, s=10); ax[1].set_xlabel("h da barra (px)"); ax[1].set_ylabel("corpo / h")
        for a in ax:
            a.set_xscale("log"); a.grid(alpha=.3)
        plt.tight_layout(); plt.show()


if __name__ == "__main__":
    main()
