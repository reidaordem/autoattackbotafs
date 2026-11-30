"""Etapa 2: janela ao redor do candidato + vetor de características.

A janela é definida em unidades de h (altura da barra) e depois EXPANDIDA
(não esticada) até a proporção fixa win_w:win_h. Isso importa porque a
parte verde encolhe quando o mob perde HP: se a gente esticasse o retângulo
verde até 96x32, uma barra com 20% de HP viraria uma imagem deformada.
Expandindo, a janela pega também a parte vazia (cinza) da barra.

Vetor final = [HOG | histograma HSV | geometria]. Cada bloco pode ser
ligado/desligado no FeatureConfig para você fazer ablação e ver o que ajuda.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog

from .candidates import Candidate
from .config import FeatureConfig


def window_rect(c: Candidate, fc: FeatureConfig) -> tuple[int, int, int, int]:
    """Retângulo (x0, y0, x1, y1) da janela no frame, já na proporção certa."""
    h = c.h
    x0 = c.x - fc.pad_left * h
    x1 = c.x + c.w + fc.pad_right * h
    y0 = c.y - fc.pad_top * h
    y1 = c.y + c.h + fc.pad_bottom * h

    target = fc.win_w / fc.win_h
    w, hh = x1 - x0, y1 - y0
    if w / hh < target:          # estreita demais -> alarga em volta do centro
        extra = (target * hh - w) / 2
        x0, x1 = x0 - extra, x1 + extra
    else:                        # baixa demais -> aumenta altura
        extra = (w / target - hh) / 2
        y0, y1 = y0 - extra, y1 + extra
    return int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))


def crop_window(frame: np.ndarray, c: Candidate, fc: FeatureConfig) -> np.ndarray:
    """Recorta a janela (com borda replicada se sair da tela). Tamanho ORIGINAL,
    sem redimensionar: assim os crops salvos servem para qualquer win_w/win_h."""
    x0, y0, x1, y1 = window_rect(c, fc)
    H, W = frame.shape[:2]
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x1 - W), max(0, y1 - H)
    crop = frame[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    if pl or pt or pr or pb:
        crop = cv2.copyMakeBorder(crop, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    return crop


_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def hog_vector(win_bgr: np.ndarray, fc: FeatureConfig) -> np.ndarray:
    gray = cv2.cvtColor(win_bgr, cv2.COLOR_BGR2GRAY)
    if fc.use_clahe:
        gray = _clahe.apply(gray)
    return hog(
        gray,
        orientations=fc.orientations,
        pixels_per_cell=(fc.pixels_per_cell, fc.pixels_per_cell),
        cells_per_block=(fc.cells_per_block, fc.cells_per_block),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)


def color_vector(win_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(win_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 4], [0, 180, 0, 256]).ravel()
    return (hist / max(hist.sum(), 1)).astype(np.float32)


def features_from_window(win_bgr: np.ndarray, aspect: float, fill: float, fc: FeatureConfig) -> np.ndarray:
    win = cv2.resize(win_bgr, (fc.win_w, fc.win_h), interpolation=cv2.INTER_AREA)
    parts = [hog_vector(win, fc)]
    if fc.use_color:
        parts.append(color_vector(win))
    if fc.use_geom:
        # Só características invariantes à escala/posição. NADA de (x, y) ou
        # tamanho em pixels: o modelo decoraria "barra perto do centro = mob".
        parts.append(np.array([np.log(aspect), fill], np.float32))
    return np.concatenate(parts)


def extract(frame: np.ndarray, c: Candidate, fc: FeatureConfig) -> np.ndarray:
    return features_from_window(crop_window(frame, c, fc), c.aspect, c.fill, fc)
