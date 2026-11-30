"""Etapa 1: gerar candidatos a barra de vida usando cor (HSV).

Pipeline:  BGR -> HSV -> inRange -> fechamento -> componentes conexos
           -> FUSÃO de fragmentos -> filtros geométricos frouxos

Por que fundir fragmentos? Olhe a barra do "Summoner": o texto escuro
"107K/107K HP" atravessa a barra inteira e corta a máscara em vários
pedaços. Um mob passando na frente (oclusão) faz a mesma coisa. Pedaços
da mesma barra têm a MESMA altura e estão na MESMA linha -> dá para juntar.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import BarConfig


@dataclass
class Candidate:
    x: int
    y: int
    w: int
    h: int
    fill: float = 1.0   # fração de pixels da máscara dentro do retângulo

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def bottom(self) -> int:
        return self.y + self.h

    @property
    def aspect(self) -> float:
        return self.w / max(self.h, 1)


def bar_mask(bgr: np.ndarray, cfg: BarConfig) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in cfg.hsv_ranges:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))

    H, W = mask.shape
    for x0, y0, x1, y1 in cfg.ignore_zones:
        mask[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = 0

    if cfg.close_kernel:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, tuple(cfg.close_kernel))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def _should_merge(a, b, cfg: BarConfig) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    if min(ah, bh) / max(ah, bh) < cfg.merge_h_ratio:
        return False
    v_overlap = min(ay + ah, by + bh) - max(ay, by)
    if v_overlap < cfg.merge_v_overlap * min(ah, bh):
        return False
    gap = max(bx - (ax + aw), ax - (bx + bw), 0)
    return gap <= cfg.merge_gap * max(ah, bh)


def _merge_rects(rects: list, cfg: BarConfig) -> list:
    """Union-find simples: junta retângulos 'compatíveis' até estabilizar."""
    rects = [list(r) for r in rects]
    changed = True
    while changed:
        changed = False
        out = []
        while rects:
            cur = rects.pop()
            i = 0
            while i < len(rects):
                if _should_merge(cur, rects[i], cfg):
                    o = rects.pop(i)
                    x0, y0 = min(cur[0], o[0]), min(cur[1], o[1])
                    x1 = max(cur[0] + cur[2], o[0] + o[2])
                    y1 = max(cur[1] + cur[3], o[1] + o[3])
                    cur = [x0, y0, x1 - x0, y1 - y0]
                    changed = True
                else:
                    i += 1
            out.append(cur)
        rects = out
    return rects


def find_bar_candidates(bgr: np.ndarray, cfg: BarConfig, mask: np.ndarray | None = None) -> list[Candidate]:
    if mask is None:
        mask = bar_mask(bgr, cfg)

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    rects = [tuple(stats[i, :4]) for i in range(1, n) if stats[i, 4] >= cfg.min_area]
    rects = _merge_rects(rects, cfg)

    cands = []
    for x, y, w, h in rects:
        if not (cfg.min_h <= h <= cfg.max_h):
            continue
        aspect = w / h
        if not (cfg.min_aspect <= aspect <= cfg.max_aspect):
            continue
        fill = float(np.count_nonzero(mask[y:y + h, x:x + w])) / (w * h)
        if fill < cfg.min_fill:
            continue
        cands.append(Candidate(int(x), int(y), int(w), int(h), fill))
    return cands
