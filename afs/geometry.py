"""Etapa 3: da barra para o corpo do mob (e, se quiser, para studs).

Modelo de câmera pinhole (o Roblox renderiza assim):

    tamanho_px = f * tamanho_studs / Z        f = (altura_tela/2) / tan(FOV/2)

Z = profundidade do objeto em relação à câmera, FOV vertical padrão = 70°.

Consequências práticas:
  * A barra (BillboardGui com tamanho em studs) e o corpo do mob estão quase
    na mesma profundidade Z -> os dois encolhem JUNTOS. Logo a razão
    corpo_px / barra_px NÃO depende da distância. Por isso tudo aqui é medido
    em "alturas de barra".
  * Use a ALTURA da barra (h), não a largura: a parte verde encolhe quando o
    mob perde HP, a altura não.
  * O espaço entre barra e cabeça é um deslocamento VERTICAL no mundo
    (StudsOffset). Ele sofre encurtamento com a inclinação (pitch) da câmera:
    olhando de cima, a cabeça "sobe" para debaixo da barra (veja o mob
    'Hanah' na sua imagem 2, a cabeça encosta na barra). Já a barra, por ser
    billboard, sempre encara a câmera e não encurta. Por isso gap_ratio
    varia com o pitch; clicar no meio do tronco dá margem para isso.
"""
from __future__ import annotations

import math

from .candidates import Candidate
from .config import GeometryConfig


def mob_box(c: Candidate, g: GeometryConfig) -> tuple[int, int, int, int]:
    """Caixa estimada do corpo (x0, y0, x1, y1)."""
    top = c.bottom + g.gap_ratio * c.h
    bottom = top + g.body_ratio * c.h
    half_w = g.body_w_ratio * c.h / 2
    return int(c.cx - half_w), int(top), int(c.cx + half_w), int(bottom)


def click_point(c: Candidate, g: GeometryConfig) -> tuple[int, int]:
    top = c.bottom + g.gap_ratio * c.h
    return int(c.cx), int(top + g.click_frac * g.body_ratio * c.h)


def focal_px(img_h: int, fov_deg: float = 70.0) -> float:
    return (img_h / 2) / math.tan(math.radians(fov_deg) / 2)


def depth_studs(bar_h_px: float, img_h: int, bar_h_studs: float, fov_deg: float = 70.0) -> float:
    """Profundidade do mob em studs. bar_h_studs é a altura real da barra no
    mundo; você descobre com UMA medição a uma distância conhecida:
        bar_h_studs = bar_h_px * Z_conhecido / focal_px(img_h)
    """
    return focal_px(img_h, fov_deg) * bar_h_studs / max(bar_h_px, 1e-6)
