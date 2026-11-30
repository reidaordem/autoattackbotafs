"""Utilitários de dataset: listar imagens e definir GRUPOS para validação."""
from __future__ import annotations

import re
from pathlib import Path

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(p))]


def list_images(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted((p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT), key=natural_key)


def assign_groups(paths: list[Path], root: Path, mode: str) -> list[str]:
    """Grupo = 'de onde veio' a imagem. Frames do mesmo grupo NUNCA ficam
    divididos entre treino e teste.

    folder   -> subpasta (uma pasta por sessão/vídeo: o ideal)
    block:N  -> blocos de N frames consecutivos (quando está tudo numa pasta só)
    """
    if mode == "folder":
        return [str(p.parent.relative_to(root)) or "." for p in paths]
    if mode.startswith("block:"):
        n = int(mode.split(":")[1])
        return [f"block{i // n:04d}" for i in range(len(paths))]
    raise ValueError(f"group mode desconhecido: {mode}")
