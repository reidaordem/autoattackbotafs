import cv2
import numpy as np

from afs.candidates import find_bar_candidates
from afs.config import Config
from afs.features import crop_window, extract
from afs.geometry import click_point, depth_studs, focal_px

BAR_BGR = cv2.cvtColor(np.uint8([[[74, 170, 180]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()


def synthetic_frame(bar=(300, 200, 90, 18), text=True):
    img = np.full((600, 800, 3), (20, 25, 45), np.uint8)
    x, y, w, h = bar
    cv2.rectangle(img, (x, y), (x + w, y + h), BAR_BGR, -1)
    if text:  # texto escuro atravessando a barra, como "107K/107K HP"
        cv2.putText(img, "107K/107K HP", (x + 4, y + h - 4), cv2.FONT_HERSHEY_PLAIN, 0.9, (30, 30, 30), 2)
    return img


def test_bar_fragments_are_merged_into_one_candidate():
    cands = find_bar_candidates(synthetic_frame(), Config().bar)
    assert len(cands) == 1
    c = cands[0]
    assert abs(c.x - 300) <= 2 and abs(c.w - 90) <= 4 and abs(c.h - 18) <= 2


def test_no_candidates_on_empty_frame():
    img = np.full((600, 800, 3), (20, 25, 45), np.uint8)
    assert find_bar_candidates(img, Config().bar) == []


def test_window_keeps_aspect_and_feature_size_is_constant():
    cfg = Config()
    sizes = set()
    for bar in [(300, 200, 90, 18), (100, 100, 30, 6), (5, 5, 20, 10)]:  # inclui borda da tela
        img = synthetic_frame(bar, text=False)
        c = find_bar_candidates(img, cfg.bar)[0]
        win = crop_window(img, c, cfg.feat)
        assert abs(win.shape[1] / win.shape[0] - cfg.feat.win_w / cfg.feat.win_h) < 0.15
        sizes.add(extract(img, c, cfg.feat).shape)
    assert len(sizes) == 1


def test_click_is_below_bar_and_scales_with_h():
    cfg = Config()
    img = synthetic_frame()
    c = find_bar_candidates(img, cfg.bar)[0]
    x, y = click_point(c, cfg.geom)
    assert abs(x - c.cx) < 1 and y > c.bottom + c.h


def test_depth_inverse_proportional():
    f = focal_px(1080)
    assert abs(f - 771.2) < 1
    assert abs(depth_studs(10, 1080, 1.0) / depth_studs(20, 1080, 1.0) - 2) < 1e-9
