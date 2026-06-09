"""음식 이미지들을 급식판 모양으로 붙여서 가짜 급식판을 만든다.

진짜 학교 급식판 사진이 없어서, 6칸짜리 표준 레이아웃에 한식 데이터셋 음식들을
박아 넣어 라벨이 확실한 평가용 이미지를 찍어낸다.
물론 진짜 급식판의 빛 반사나 잔반, 음식 겹침 같은 건 여기서 다 못 살린다.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# 표준 6칸 급식판 레이아웃 (좌표는 트레이 크기 대비 비율)
# 상단 3칸(반찬) + 하단 3칸(밥/국/반찬)
COMPARTMENTS_FRAC = [
    (0.035, 0.05, 0.33, 0.47),   # 0 상단-좌 반찬
    (0.355, 0.05, 0.645, 0.47),  # 1 상단-중 반찬
    (0.67, 0.05, 0.965, 0.47),   # 2 상단-우 반찬
    (0.035, 0.53, 0.43, 0.95),   # 3 하단-좌 밥(큰칸)
    (0.455, 0.53, 0.70, 0.95),   # 4 하단-중 국
    (0.725, 0.53, 0.965, 0.95),  # 5 하단-우 반찬
]


def compartment_boxes(size: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    w, h = size
    return [(int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)) for x0, y0, x1, y1 in COMPARTMENTS_FRAC]


def _fit_into(img: Image.Image, box_w: int, box_h: int) -> Image.Image:
    """이미지를 박스 비율로 센터크롭 후 리사이즈(빈 공간 없이 칸을 채움)."""
    iw, ih = img.size
    target = box_w / box_h
    cur = iw / ih
    if cur > target:  # 너무 넓으면 좌우를 자른다
        nw = int(ih * target)
        x0 = (iw - nw) // 2
        img = img.crop((x0, 0, x0 + nw, ih))
    else:             # 너무 높으면 위아래를 자른다
        nh = int(iw / target)
        y0 = (ih - nh) // 2
        img = img.crop((0, y0, iw, y0 + nh))
    return img.resize((box_w, box_h), Image.LANCZOS)


def make_tray(
    dishes: list[tuple[Image.Image, str]],
    size: tuple[int, int] | None = None,
    seed: int | None = None,
    jitter: bool = True,
) -> dict:
    """음식 (이미지, 라벨) 목록을 받아 급식판 한 장으로 합친다.

    {image, boxes, labels}를 돌려주는데, 채워진 칸만 들어가고 boxes[i] 칸에 labels[i] 음식이 있다.
    """
    size = size or config.TRAY_SIZE
    rng = random.Random(seed)
    w, h = size
    boxes = compartment_boxes(size)

    # 음식 개수만큼 칸을 고른다. 밥을 큰 칸에 넣는다든가 그런 건 안 하고 그냥 섞어서 배치.
    n = min(len(dishes), len(boxes))
    order = list(range(len(boxes)))
    rng.shuffle(order)
    chosen = sorted(order[:n])

    # 트레이 배경(스테인리스 느낌의 회색 + 칸 테두리)
    tray = Image.new("RGB", size, (172, 174, 178))
    draw = ImageDraw.Draw(tray)
    for b in boxes:
        draw.rounded_rectangle(b, radius=14, fill=(150, 152, 156), outline=(110, 112, 116), width=4)

    used_boxes, used_labels = [], []
    for slot, (img, label) in zip(chosen, dishes[:n]):
        x0, y0, x1, y1 = boxes[slot]
        pad = int(0.02 * w)
        bw, bh = (x1 - x0 - 2 * pad), (y1 - y0 - 2 * pad)
        crop = _fit_into(img.convert("RGB"), bw, bh)
        if jitter:
            # 약한 밝기/회전 지터로 '너무 깔끔함' 완화
            if rng.random() < 0.5:
                crop = crop.rotate(rng.uniform(-6, 6), expand=False, fillcolor=(150, 152, 156))
        # 둥근 마스크로 칸 안에 자연스럽게
        mask = Image.new("L", (bw, bh), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, bw, bh), radius=12, fill=255)
        tray.paste(crop, (x0 + pad, y0 + pad), mask)
        used_boxes.append(boxes[slot])
        used_labels.append(label)

    if jitter:
        tray = tray.filter(ImageFilter.GaussianBlur(0.4))
    return {"image": tray, "boxes": used_boxes, "labels": used_labels}


if __name__ == "__main__":
    from babsim import data

    val = data.load_split("val")
    by_cls: dict[str, Image.Image] = {}
    for im, ko, _ in val:
        by_cls.setdefault(ko, im)
    picks = list(by_cls.items())[:5]
    dishes = [(im, ko) for ko, im in picks]
    out = make_tray(dishes, seed=0)
    p = config.FIGURES_DIR / "sample_tray.png"
    out["image"].save(p)
    print("saved", p, "labels:", out["labels"])
