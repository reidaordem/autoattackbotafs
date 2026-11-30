"""Junta as etapas: candidatos HSV -> classificador HOG -> geometria."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from .candidates import Candidate, find_bar_candidates
from .config import Config, FeatureConfig
from .features import extract
from .geometry import click_point, mob_box


@dataclass
class Detection:
    bar: Candidate
    score: float
    click: tuple[int, int]
    box: tuple[int, int, int, int]


def model_score(model, X: np.ndarray) -> np.ndarray:
    """Score contínuo: decision_function (SVM) ou probabilidade (MLP/RF)."""
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


class Detector:
    def __init__(self, cfg: Config, model_path: str | Path | None = None):
        self.cfg = cfg
        self.model = None
        self.threshold = 0.0
        if model_path:
            bundle = joblib.load(model_path)
            self.model = bundle["model"]
            self.threshold = bundle["threshold"]
            # O modelo só funciona com as MESMAS features com que foi treinado.
            self.cfg.feat = FeatureConfig(**bundle["feature_config"])

    def detect(self, frame: np.ndarray) -> list[Detection]:
        cands = find_bar_candidates(frame, self.cfg.bar)
        if not cands:
            return []
        if self.model is None:
            # Modo heurístico: sem classificador, aceita tudo que passou no HSV.
            scores = np.ones(len(cands))
        else:
            X = np.stack([extract(frame, c, self.cfg.feat) for c in cands])
            scores = model_score(self.model, X)

        out = []
        for c, s in zip(cands, scores):
            if self.model is not None and s < self.threshold:
                continue
            out.append(Detection(c, float(s), click_point(c, self.cfg.geom), mob_box(c, self.cfg.geom)))
        return out
