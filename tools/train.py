"""Passo 3: extrair HOG, comparar modelos com validação POR GRUPO e salvar o melhor.

    python -m tools.train data/candidates --out models/bar.joblib
    python -m tools.train data/candidates --random-split     # ver o vazamento acontecendo
    python -m tools.train data/candidates --no-color --no-geom   # ablação: só HOG

Lendo a saída (o que importa para um bot que CLICA):
  * precision = dos que o modelo disse "é barra", quantos eram mesmo.
                Precision baixa = bot clicando em grama verde, skill, UI...
  * recall    = das barras de verdade, quantas o modelo achou.
                Recall baixo = bot ignora mob (ele acha no frame seguinte).
  * AP (average precision) = área sob a curva precision x recall. Resume o
    modelo SEM depender do limiar. Use para comparar modelos.
  Para este bot, errar um mob num frame custa pouco (tem 30 frames por
  segundo); clicar errado custa mais. Por isso o limiar é escolhido para
  bater uma PRECISION alvo (--target-precision), aceitando perder recall.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from afs.config import FeatureConfig
from afs.detector import model_score
from afs.features import features_from_window


def build_models(seed: int) -> dict:
    # StandardScaler é obrigatório para SVM e MLP: HOG, histograma e aspect
    # ratio vivem em escalas diferentes.
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),  # piso: "chuta a classe mais comum"
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "linear_svm": make_pipeline(StandardScaler(), LinearSVC(C=0.01, max_iter=20000)),
        "rbf_svm": make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale")),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(128, 64), alpha=1e-3, early_stopping=True,
            max_iter=300, random_state=seed)),
    }


def load_dataset(root: Path, fc: FeatureConfig, cache_dir: Path):
    with open(root / "labels.csv") as f:
        labels = {r["crop"]: int(r["label"]) for r in csv.DictReader(f)}
    with open(root / "candidates.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["crop"] in labels]
    if not rows:
        raise SystemExit("nenhum candidato rotulado: rode tools.label_grid antes")

    # Cache: extrair HOG de 20k crops demora; só refaz se a config ou os dados mudarem.
    key = hashlib.md5((json.dumps(asdict(fc), sort_keys=True) + str(len(rows))).encode()).hexdigest()[:10]
    cache = cache_dir / f"feats_{key}.npz"
    if cache.exists():
        X = np.load(cache)["X"]
    else:
        X = np.stack([
            features_from_window(cv2.imread(str(root / "crops" / r["crop"])),
                                 int(r["w"]) / int(r["h"]), float(r["fill"]), fc)
            for r in rows])
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, X=X)
    y = np.array([labels[r["crop"]] for r in rows])
    groups = np.array([r["group"] for r in rows])
    return X, y, groups, rows


def out_of_fold_scores(model, X, y, groups, splitter) -> np.ndarray:
    """Cada amostra recebe o score de um modelo que NUNCA a viu no treino."""
    oof = np.zeros(len(y), dtype=float)
    for tr, te in splitter.split(X, y, groups):
        m = clone(model).fit(X[tr], y[tr])
        oof[te] = model_score(m, X[te])
    return oof


def default_threshold(model) -> float:
    return 0.0 if hasattr(model, "decision_function") else 0.5


def threshold_for_precision(y, scores, target: float) -> tuple[float, float, float]:
    prec, rec, thr = precision_recall_curve(y, scores)
    ok = np.where(prec[:-1] >= target)[0]
    if len(ok) == 0:
        i = int(np.argmax(prec[:-1]))
    else:
        i = ok[np.argmax(rec[ok])]   # entre os que batem a precision, o de maior recall
    return float(thr[i]), float(prec[i]), float(rec[i])


def report(name, y, scores, thr):
    pred = (scores >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    ap = average_precision_score(y, scores) if len(set(y)) > 1 else float("nan")
    print(f"  {name:11s} AP={ap:.3f}  P={precision_score(y, pred, zero_division=0):.3f}  "
          f"R={recall_score(y, pred, zero_division=0):.3f}  F1={f1_score(y, pred, zero_division=0):.3f}  "
          f"[TN={tn} FP={fp} FN={fn} TP={tp}]")
    return ap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="models/bar.joblib")
    ap.add_argument("--models", default="dummy,logreg,linear_svm,rbf_svm,mlp")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--target-precision", type=float, default=0.98)
    ap.add_argument("--random-split", action="store_true",
                    help="compara com split aleatório para MOSTRAR o vazamento entre frames vizinhos")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--no-geom", action="store_true")
    ap.add_argument("--no-clahe", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    fc = FeatureConfig(use_color=not args.no_color, use_geom=not args.no_geom, use_clahe=not args.no_clahe)
    root = Path(args.root)
    X, y, groups, rows = load_dataset(root, fc, root / "cache")
    n_groups = len(set(groups))
    print(f"amostras={len(y)}  positivos={y.sum()}  negativos={(y == 0).sum()}  "
          f"grupos={n_groups}  dim={X.shape[1]}")
    if (y == 0).sum() < 20:
        print("AVISO: quase nenhum negativo. O modelo não tem o que aprender a REJEITAR.\n"
              "       Grave sessões em mapas com verde, com fighters equipados, com skills...")

    folds = min(args.folds, n_groups)
    if folds < 2:
        raise SystemExit("precisa de pelo menos 2 grupos (sessões) para validar honestamente")
    group_cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=args.seed)
    rand_cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=args.seed)

    models = {k: v for k, v in build_models(args.seed).items() if k in args.models.split(",")}
    results = {}
    print(f"\n== validação por GRUPO ({folds} folds): é esse número que vale ==")
    for name, model in models.items():
        oof = out_of_fold_scores(model, X, y, groups, group_cv)
        results[name] = (report(name, y, oof, default_threshold(model)), oof)

    if args.random_split:
        print("\n== split ALEATÓRIO (otimista: frames vizinhos caem em treino E teste) ==")
        for name, model in models.items():
            report(name, y, out_of_fold_scores(model, X, y, None, rand_cv), default_threshold(model))

    best = max((k for k in results if k != "dummy"), key=lambda k: results[k][0])
    oof = results[best][1]
    thr, p, r = threshold_for_precision(y, oof, args.target_precision)
    print(f"\nmelhor por AP: {best}.  limiar p/ precision>={args.target_precision}: "
          f"{thr:.3f} -> P={p:.3f} R={r:.3f}")

    # Salva os erros para você OLHAR. É olhando os FP/FN que se descobre o
    # que falta no dataset ou nas features.
    pred = oof >= thr
    err_path = root / f"errors_{best}.csv"
    with open(err_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "score", "crop", "src", "group"])
        for i in np.argsort(-np.abs(oof - thr)):
            if pred[i] != y[i]:
                w.writerow(["FP" if pred[i] else "FN", f"{oof[i]:.3f}", rows[i]["crop"],
                            rows[i]["src"], rows[i]["group"]])
    print(f"erros (out-of-fold) em {err_path}")

    final = clone(models[best]).fit(X, y)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "threshold": thr, "feature_config": asdict(fc),
                 "name": best, "cv_ap": results[best][0]}, args.out)
    print(f"modelo salvo em {args.out}")


if __name__ == "__main__":
    main()
