"""Entrada no Windows via ctypes puro (sem pyautogui/pydirectinput).

Detalhes que costumam quebrar bot no Roblox:
  * DPI: com escala do Windows em 125%/150%, as coordenadas do print (mss)
    e do cursor não batem. SetProcessDPIAware() resolve.
  * O Roblox às vezes ignora SetCursorPos "seco" (não atualiza o hover).
    Um micro-movimento relativo depois do SetCursorPos força o update.
"""
from __future__ import annotations

import sys
import time

IS_WIN = sys.platform == "win32"

if IS_WIN:
    import ctypes

    _u32 = ctypes.windll.user32
    _u32.SetProcessDPIAware()

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


def key_pressed(vk: int) -> bool:
    """True se a tecla foi apertada desde a última checagem."""
    return bool(IS_WIN and (_u32.GetAsyncKeyState(vk) & 0x0001))


def click(x: int, y: int, hold: float = 0.03) -> None:
    if not IS_WIN:
        raise RuntimeError("cliques reais só no Windows; use --dry-run")
    _u32.SetCursorPos(int(x), int(y))
    _u32.mouse_event(MOUSEEVENTF_MOVE, 1, 0, 0, 0)
    _u32.mouse_event(MOUSEEVENTF_MOVE, -1, 0, 0, 0)
    time.sleep(0.01)
    _u32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    time.sleep(hold)
    _u32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
