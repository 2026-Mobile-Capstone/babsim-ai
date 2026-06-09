"""급식판에서 칸 위치를 잡아낸다.

합성판은 칸 좌표를 이미 알고 있어서 그대로 쓰고, 실제 사진은 cv2 없이 PIL/numpy로
고정 그리드만 깐다. 나중에 실사 단계 가면 SAM이나 검출기로 바꿔도 된다.
빈 칸은 대충 휴리스틱으로 걸러낸다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from babsim.synth_tray import compartment_boxes  # noqa: E402


def grid_compartments(size: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    """실제 사진용 고정그리드(표준 6칸 레이아웃)."""
    return compartment_boxes(size)


def crops_from_boxes(image: Image.Image, boxes) -> list[Image.Image]:
    return [image.convert("RGB").crop(b) for b in boxes]


def is_filled(crop: Image.Image, std_thresh: float = 18.0) -> bool:
    """칸에 음식이 있는지 대략 판정: 색 분산이 낮으면(균일한 회색 빈칸) False."""
    a = np.asarray(crop.resize((48, 48)).convert("RGB"), dtype=np.float32)
    # 채널 평균 표준편차 + 채도
    std = a.reshape(-1, 3).std(axis=0).mean()
    sat = (a.max(axis=2) - a.min(axis=2)).mean()
    return std > std_thresh or sat > 22.0


def localize(image: Image.Image, boxes=None, drop_empty: bool = True):
    """이미지를 받아 (boxes, crops)로 돌려준다. boxes 안 주면 고정 그리드로 자른다.

    drop_empty=True면 빈 칸은 빼고 준다.
    """
    boxes = boxes if boxes is not None else grid_compartments(image.size)
    crops = crops_from_boxes(image, boxes)
    if drop_empty:
        keep = [(b, c) for b, c in zip(boxes, crops) if is_filled(c)]
        if keep:
            boxes, crops = [k[0] for k in keep], [k[1] for k in keep]
    return boxes, crops
