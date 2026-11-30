"""O bot: captura a tela, detecta mobs, escolhe um alvo e clica.

    python bot.py --dry-run                       # só desenha, não clica (teste primeiro!)
    python bot.py --model models/bar.joblib       # pra valer: F6 liga/desliga, F7 sai
    python bot.py --video gravacao.mp4 --dry-run  # testar offline num vídeo

Escolha do alvo:
  1. Se já tem um alvo, procura a detecção mais próxima dele (dentro de
     stick_radius alturas de barra) e CONTINUA nele: sem isso o bot fica
     pulando de mob em mob e nunca termina nenhum.
  2. Senão, pega a MAIOR barra (= mob mais perto da câmera).
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from afs import winio
from afs.config import Config
from afs.detector import Detection, Detector


def pick_target(dets: list[Detection], last: tuple[float, float] | None, radius: float) -> Detection | None:
    if not dets:
        return None
    if last is not None:
        near = [(np.hypot(d.bar.cx - last[0], d.bar.y - last[1]) / d.bar.h, d) for d in dets]
        dist, d = min(near, key=lambda t: t[0])
        if dist <= radius:
            return d
    return max(dets, key=lambda d: d.bar.h)


def frames_from_screen(cfg: Config):
    import mss
    with mss.mss() as sct:
        if cfg.bot.region:
            l, t, w, h = cfg.bot.region
            mon = {"left": l, "top": t, "width": w, "height": h}
        else:
            mon = sct.monitors[cfg.bot.monitor]
        while True:
            img = np.asarray(sct.grab(mon))[:, :, :3]  # BGRA -> BGR
            yield np.ascontiguousarray(img), (mon["left"], mon["top"])


def frames_from_video(path: str):
    cap = cv2.VideoCapture(path)
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield frame, (0, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--video")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    det = Detector(cfg, args.model)
    if not args.model:
        print("AVISO: sem --model, aceitando todo candidato HSV (modo heurístico)")

    source = frames_from_video(args.video) if args.video else frames_from_screen(cfg)
    active = args.dry_run  # em modo real começa PAUSADO; aperte F6
    last_target, last_click, t_prev = None, 0.0, time.perf_counter()
    print("F6 = liga/desliga, F7 = sair" + ("" if not args.dry_run else ", q = sair da janela"))

    for frame, (ox, oy) in source:
        if winio.key_pressed(cfg.bot.quit_key):
            break
        if winio.key_pressed(cfg.bot.toggle_key):
            active = not active
            last_target = None
            print("ATIVO" if active else "PAUSADO")

        dets = det.detect(frame)
        target = pick_target(dets, last_target, cfg.bot.stick_radius)
        last_target = (target.bar.cx, target.bar.y) if target else None

        now = time.perf_counter()
        if active and target and not args.dry_run and now - last_click >= cfg.bot.click_cooldown:
            winio.click(target.click[0] + ox, target.click[1] + oy)
            last_click = now

        if args.dry_run:
            vis = frame.copy()
            for d in dets:
                color = (0, 0, 255) if d is target else (0, 255, 0)
                cv2.rectangle(vis, d.box[:2], d.box[2:], color, 2)
                cv2.drawMarker(vis, d.click, color, cv2.MARKER_CROSS, 12, 2)
            fps = 1 / max(now - t_prev, 1e-6)
            cv2.putText(vis, f"{len(dets)} mobs  {fps:.0f} fps", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow("afs bot (dry-run)", cv2.resize(vis, None, fx=0.6, fy=0.6))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        t_prev = now


if __name__ == "__main__":
    main()
