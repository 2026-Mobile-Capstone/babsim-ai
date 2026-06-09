"""음식 인식 쪽 엔진들.

CLIPEngine은 한국어 CLIP으로 이미지랑 한글 메뉴명을 같은 벡터공간에 넣는다.
메뉴가 매일 바뀌니까 그날 메뉴를 후보로 받아서 제로샷으로 맞추는 게 메인.
LinearProbe는 그 임베딩 위에 올린 로지스틱 분류기인데, 아는 음식이면 거들어 준다.
match_matrix가 둘을 섞어서(cosine + probe 로그) 최종 매칭 점수를 만든다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# 텍스트 임베딩 만들 때 메뉴명만 넣지 않고 이 템플릿들에 끼워 평균낸다.
# 한 문장만 쓰는 것보다 살짝 더 안정적이었다.
PROMPT_TEMPLATES = [
    "{}",
    "{} 사진",
    "급식 {}",
    "맛있는 {} 한 그릇",
]


class CLIPEngine:
    """KoCLIP 로드해서 이미지/텍스트 임베딩 뽑는 래퍼."""

    def __init__(self, model_id: str = config.KOCLIP_MODEL, device: str | None = None):
        from transformers import AutoModel, AutoProcessor

        self.device = device or config.DEVICE
        self.model_id = model_id
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        # 임베딩 차원
        self.dim = self.model.config.projection_dim

    @torch.no_grad()
    def _image_embeds(self, inputs) -> torch.Tensor:
        # transformers 버전 타지 않게 vision_model 풀러 -> visual_projection 직접 호출
        vout = self.model.vision_model(pixel_values=inputs["pixel_values"])
        return self.model.visual_projection(vout.pooler_output)

    @torch.no_grad()
    def _text_embeds(self, inputs) -> torch.Tensor:
        tout = self.model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
        )
        return self.model.text_projection(tout.pooler_output)

    @staticmethod
    def _views(im: Image.Image, tta: int) -> list[Image.Image]:
        im = im.convert("RGB")
        if tta <= 1:
            return [im]
        from PIL import ImageOps
        w, h = im.size
        m = int(min(w, h) * 0.08)
        zoom = im.crop((m, m, w - m, h - m))               # 중앙 확대(테두리 제거)
        views = [im, ImageOps.mirror(im), zoom]
        return views[:tta]

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image], batch_size: int = 32, tta: int = 1) -> np.ndarray:
        """이미지 임베딩. tta>1이면 다중 뷰(원본/좌우반전/중앙확대) 임베딩 평균."""
        feats = []
        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            acc = None
            for v in range(tta):
                views = [self._views(im, tta)[v] for im in batch]
                inputs = self.processor(images=views, return_tensors="pt").to(self.device)
                emb = torch.nn.functional.normalize(self._image_embeds(inputs), dim=-1)
                e = emb.float().cpu().numpy()
                acc = e if acc is None else acc + e
            acc /= tta
            acc /= np.linalg.norm(acc, axis=-1, keepdims=True) + 1e-8
            feats.append(acc)
        return np.concatenate(feats, axis=0) if feats else np.zeros((0, self.dim), np.float32)

    @torch.no_grad()
    def encode_texts(self, texts: list[str], templates: list[str] | None = None) -> np.ndarray:
        """텍스트를 여러 템플릿에 넣어 임베딩한 뒤 평균내고 다시 정규화."""
        templates = templates or PROMPT_TEMPLATES
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for tmpl in templates:
            prompts = [tmpl.format(x) for x in texts]
            inputs = self.processor(
                text=prompts, return_tensors="pt", padding=True, truncation=True
            ).to(self.device)
            emb = torch.nn.functional.normalize(self._text_embeds(inputs), dim=-1)
            out += emb.float().cpu().numpy()
        out /= len(templates)
        out /= np.linalg.norm(out, axis=-1, keepdims=True) + 1e-8  # 재정규화
        return out


def cosine_matrix(img_emb: np.ndarray, txt_emb: np.ndarray) -> np.ndarray:
    """이미지/텍스트 임베딩끼리 코사인 유사도. 둘 다 정규화돼 있다고 보고 그냥 내적."""
    return img_emb @ txt_emb.T


def embed_split_cached(engine: "CLIPEngine", split: str, force: bool = False):
    """split 이미지 임베딩을 한 번 뽑아 npz로 캐싱. 두 번째부터는 캐시 로드.

    돌려주는 건 (임베딩 N x D, 라벨 리스트, 경로 리스트).
    """
    from babsim import data

    cache = config.ARTIFACTS_DIR / f"clip_emb_{split}.npz"
    if cache.exists() and not force:
        z = np.load(cache, allow_pickle=True)
        return z["emb"], list(z["labels"]), list(z["paths"])
    items = data.load_split(split)
    imgs = [im for im, _, _ in items]
    labels = [ko for _, ko, _ in items]
    paths = [p for _, _, p in items]
    emb = engine.encode_images(imgs)
    np.savez(cache, emb=emb, labels=np.array(labels, dtype=object), paths=np.array(paths, dtype=object))
    return emb, labels, paths


class LinearProbe:
    """CLIP 임베딩 위에 올린 로지스틱 회귀. 학습한 클래스 안에서 prior 역할."""

    def __init__(self, clf, classes_ko: list[str]):
        self.clf = clf                       # sklearn LogisticRegression
        self.classes_ko = classes_ko         # 인덱스 -> 한글 메뉴명
        self.index = {c: i for i, c in enumerate(classes_ko)}

    def predict_proba(self, img_emb: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(img_emb)  # (N, 143)

    @classmethod
    def load(cls, path: Path) -> "LinearProbe":
        import joblib

        obj = joblib.load(path)
        return cls(obj["clf"], obj["classes_ko"])

    def save(self, path: Path) -> None:
        import joblib

        joblib.dump({"clf": self.clf, "classes_ko": self.classes_ko}, path)


# cosine에 probe 로그확률을 얼마나 섞을지. 06 평가 돌려보고 0.03이 제일 깔끔했다.
PROBE_LAMBDA = 0.03
_LOG_FLOOR = float(np.log(1e-3))   # probe가 모르는 메뉴는 이만큼 깎고 들어간다


def match_matrix(
    clip_sim: np.ndarray,            # (칸, 메뉴) 코사인
    menu_names: list[str],
    probe: LinearProbe | None,
    probe_proba: np.ndarray | None,  # (칸, 클래스수) 또는 None
    lam: float = PROBE_LAMBDA,
) -> np.ndarray:
    """매칭 점수 = cosine + lam * log(probe 확률).

    곱셈으로 섞는 것보다 로그로 더하는 쪽이 positive/negative 가르는 힘이 좋았다.
    학습 안 한 메뉴는 확률을 모르니 log_floor만큼 일정하게 깎아서 비교만 공정하게."""
    match = clip_sim.copy()
    if probe is None or probe_proba is None or lam == 0.0:
        return match
    from babsim.canon import canon  # 메뉴명 정규화 후 probe 클래스 조회

    eps = 1e-6
    for m_idx, name in enumerate(menu_names):
        cls_idx = probe.index.get(canon(name))
        if cls_idx is not None:
            match[:, m_idx] = clip_sim[:, m_idx] + lam * np.log(probe_proba[:, cls_idx] + eps)
        else:
            match[:, m_idx] = clip_sim[:, m_idx] + lam * _LOG_FLOOR
    return match
