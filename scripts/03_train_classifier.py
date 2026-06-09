"""probe를 학습시키고 143클래스 닫힌 집합에서 인식 성능을 본다.

artifacts/ 아래에 임베딩 캐시(clip_emb_*.npz), 학습한 probe(linear_probe.joblib),
비교 지표(metrics_closedset.json)를 남긴다.

세 가지를 비교한다.
  - KoCLIP 제로샷: 학습 없이 한글 클래스명이랑 매칭만. 사실상 이게 메인.
  - KoCLIP linear-probe: 임베딩 위에 로지스틱. 데이터 적을 때 잘 됨.
  - CNN 미세조정: efficientnet_b0 통째로. 클래스당 12장뿐이라 과적합 나는지 보려고 끼운 비교군.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from babsim import data, recognize  # noqa: E402


def topk_acc(scores: np.ndarray, true_idx: np.ndarray, ks=(1, 5)) -> dict:
    order = np.argsort(-scores, axis=1)
    out = {}
    for k in ks:
        hit = np.any(order[:, :k] == true_idx[:, None], axis=1)
        out[f"top{k}"] = float(hit.mean())
    return out


def run_clip(classes, force=False) -> dict:
    eng = recognize.CLIPEngine()
    print(f"[CLIP] device={eng.device} dim={eng.dim}")
    t = time.time()
    tr_emb, tr_lab, _ = recognize.embed_split_cached(eng, "train", force)
    va_emb, va_lab, _ = recognize.embed_split_cached(eng, "val", force)
    print(f"[CLIP] 임베딩 train{tr_emb.shape} val{va_emb.shape} ({time.time()-t:.1f}s)")

    cls_index = {c: i for i, c in enumerate(classes)}
    tr_y = np.array([cls_index[l] for l in tr_lab])
    va_y = np.array([cls_index[l] for l in va_lab])

    # (1) zero-shot: 텍스트=클래스명
    txt = eng.encode_texts(classes)
    S = recognize.cosine_matrix(va_emb, txt)
    zs = topk_acc(S, va_y)
    print(f"[CLIP zero-shot] {zs}")

    # (2) linear-probe
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    clf.fit(tr_emb, tr_y)
    proba = clf.predict_proba(va_emb)
    # predict_proba 열 순서를 클래스 인덱스에 정렬
    proba_full = np.zeros((len(va_y), len(classes)))
    proba_full[:, clf.classes_] = proba
    lp = topk_acc(proba_full, va_y)
    print(f"[CLIP linear-probe] {lp}")

    probe = recognize.LinearProbe(clf, classes)
    probe.save(config.ARTIFACTS_DIR / "linear_probe.joblib")
    return {"clip_zeroshot": zs, "clip_linear_probe": lp}


def run_cnn(classes, epochs=15) -> dict:
    """efficientnet_b0 전체 미세조정 (비교 baseline)."""
    import timm
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from PIL import Image

    device = config.DEVICE
    cls_index = {c: i for i, c in enumerate(classes)}
    idx = data.load_index()

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(), norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(248), transforms.CenterCrop(224), transforms.ToTensor(), norm,
    ])

    class DS(Dataset):
        def __init__(self, recs, tf):
            self.recs, self.tf = recs, tf
        def __len__(self):
            return len(self.recs)
        def __getitem__(self, i):
            r = self.recs[i]
            im = Image.open(config.ROOT / r["path"]).convert("RGB")
            return self.tf(im), cls_index[r["label_ko"]]

    tr = DataLoader(DS(idx["train"], train_tf), batch_size=32, shuffle=True)
    va = DataLoader(DS(idx["val"], eval_tf), batch_size=64)

    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    def evaluate():
        model.eval()
        all_s, all_y = [], []
        with torch.no_grad():
            for x, y in va:
                logits = model(x.to(device))
                all_s.append(logits.float().cpu().numpy()); all_y.append(y.numpy())
        return topk_acc(np.concatenate(all_s), np.concatenate(all_y))

    best = {"top1": 0.0, "top5": 0.0}
    for ep in range(epochs):
        model.train()
        t = time.time()
        for x, y in tr:
            opt.zero_grad()
            loss = crit(model(x.to(device)), y.to(device))
            loss.backward(); opt.step()
        sched.step()
        m = evaluate()
        if m["top1"] > best["top1"]:
            best = m
        print(f"  [CNN ep{ep+1}/{epochs}] val {m} ({time.time()-t:.0f}s)")
    print(f"[CNN best] {best}")
    return {"cnn_finetune_best": best, "cnn_epochs": epochs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="임베딩 캐시 무시 재계산")
    ap.add_argument("--cnn-epochs", type=int, default=15)
    ap.add_argument("--skip-cnn", action="store_true")
    args = ap.parse_args()

    classes = data.load_index()["classes_ko"]
    metrics = {"n_classes": len(classes)}
    metrics.update(run_clip(classes, args.force))
    if not args.skip_cnn:
        metrics.update(run_cnn(classes, args.cnn_epochs))

    (config.ARTIFACTS_DIR / "metrics_closedset.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== 폐쇄집합(143클래스) 검증 요약 ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
