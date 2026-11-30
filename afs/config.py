"""Configuração central do bot.

Tudo que é "número mágico" mora aqui. As medidas geométricas estão em
unidades de ALTURA DA BARRA (h), nunca em pixels absolutos: assim o mesmo
número vale para mob perto, mob longe e qualquer resolução de tela.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class BarConfig:
    """Gerador de candidatos (HSV) para a barra de vida."""

    # Faixas HSV no padrão do OpenCV (H 0-179, S 0-255, V 0-255).
    # Medido nas suas imagens: a barra fica em H ~ 72-76, S 110-190, V 140-190.
    # É uma LISTA porque se a barra mudar de cor com HP baixo (amarelo/vermelho),
    # basta adicionar outra faixa aqui.
    hsv_ranges: list = field(default_factory=lambda: [((62, 80, 90), (88, 255, 255))])

    min_area: int = 6           # componentes menores que isso são poeira
    close_kernel: tuple = (3, 3)  # fechamento morfológico p/ tapar o texto "HP"

    # Fusão de fragmentos (texto e oclusão cortam a barra em pedaços).
    merge_v_overlap: float = 0.5   # sobreposição vertical mínima (fração da menor altura)
    merge_h_ratio: float = 0.6     # alturas parecidas: min(h)/max(h) >= isso
    merge_gap: float = 1.0         # distância horizontal máxima, em alturas de barra

    # Filtros geométricos depois da fusão. Propositalmente FROUXOS: o gerador
    # precisa de recall alto; quem tem que ser exigente é o classificador.
    min_h: int = 4
    max_h: int = 80
    min_aspect: float = 0.5   # w/h (barra quase vazia de HP fica curta)
    max_aspect: float = 10.0
    min_fill: float = 0.35    # fração de pixels "verdes" dentro do retângulo

    # Regiões da tela a ignorar (HUD, chat, botões), em fração da tela:
    # (x0, y0, x1, y1) com valores 0..1.
    ignore_zones: list = field(default_factory=list)


@dataclass
class FeatureConfig:
    """Janela + descritor HOG usados pelo classificador da barra."""

    win_w: int = 96
    win_h: int = 32
    # Padding em unidades de h ao redor do retângulo verde. O topo é maior para
    # incluir o NOME do mob (texto branco acima da barra): é um sinal forte.
    pad_left: float = 0.5
    pad_right: float = 0.5
    pad_top: float = 1.3
    pad_bottom: float = 0.4

    orientations: int = 9
    pixels_per_cell: int = 8
    cells_per_block: int = 2
    use_clahe: bool = True     # ajuda em fundo escuro
    use_color: bool = True     # concatena histograma HSV ao HOG
    use_geom: bool = True      # concatena aspect ratio e fill do candidato


@dataclass
class GeometryConfig:
    """Barra -> corpo do mob. Valores iniciais medidos à mão no 'Summoner'
    das suas imagens; rode tools/calibrate_geometry.py para medir de verdade."""

    gap_ratio: float = 1.2      # (topo da cabeça - base da barra) / h
    body_ratio: float = 5.5     # (pé - topo da cabeça) / h
    body_w_ratio: float = 3.2   # largura do corpo / h
    click_frac: float = 0.35    # onde clicar no corpo: 0 = cabeça, 1 = pé


@dataclass
class BotConfig:
    monitor: int = 1                 # índice do monitor no mss
    region: tuple | None = None      # (left, top, width, height) ou None = monitor inteiro
    click_cooldown: float = 0.25     # segundos entre cliques
    stick_radius: float = 4.0        # em alturas de barra: raio p/ "continuar no mesmo alvo"
    toggle_key: int = 0x75           # F6
    quit_key: int = 0x76             # F7


@dataclass
class Config:
    bar: BarConfig = field(default_factory=BarConfig)
    feat: FeatureConfig = field(default_factory=FeatureConfig)
    geom: GeometryConfig = field(default_factory=GeometryConfig)
    bot: BotConfig = field(default_factory=BotConfig)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        cfg = cls()
        if path and Path(path).exists():
            data = json.loads(Path(path).read_text())
            for section, values in data.items():
                obj = getattr(cfg, section, None)
                if obj is None:
                    continue
                for k, v in values.items():
                    if hasattr(obj, k):
                        setattr(obj, k, tuple(v) if isinstance(getattr(obj, k), tuple) else v)
        return cfg
