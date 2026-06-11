"""CC 라이선스 이미지 긁어오기. Openverse 먼저 보고 안 되면 위키미디어로.

학교에 자주 나오는데 143클래스엔 없는 음식들 학습 이미지를 몇 장씩 모으는 용도다.
웹에서 긁은 거라 잡음이 좀 섞이는데, probe 살짝 학습시키고 검증하는 정도로만 쓴다.
"""
from __future__ import annotations

import io
import time

import requests
from PIL import Image

_HDRS = {"User-Agent": "BabSim-research/1.0 (educational meal-verification)"}


def _valid_image(b: bytes, min_side: int = 200) -> Image.Image | None:
    try:
        im = Image.open(io.BytesIO(b))
        im.verify()
        im = Image.open(io.BytesIO(b)).convert("RGB")
        if min(im.size) < min_side:
            return None
        return im
    except Exception:
        return None


def openverse_urls(query: str, n: int = 20) -> list[str]:
    # page_size 최대가 20이라 한 방에 받는다. 페이지 넘기는 것보다 이게 빠르고 덜 깨진다.
    try:
        r = requests.get(
            "https://api.openverse.org/v1/images/",
            params={"q": query, "page_size": min(n, 20), "mature": "false"},
            headers=_HDRS, timeout=15,
        )
        return [it["url"] for it in r.json().get("results", []) if it.get("url")]
    except Exception:
        return []


def wikimedia_urls(query: str, n: int = 25) -> list[str]:
    try:
        r = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query", "format": "json", "generator": "search",
                "gsrsearch": query, "gsrnamespace": 6, "gsrlimit": n,
                "prop": "imageinfo", "iiprop": "url", "iiurlwidth": 600,
            },
            headers=_HDRS, timeout=20,
        )
        pages = r.json().get("query", {}).get("pages", {})
        out = []
        for p in pages.values():
            ii = p.get("imageinfo", [{}])[0]
            u = ii.get("thumburl") or ii.get("url")
            if u:
                out.append(u)
        return out
    except Exception:
        return []


def _download_one(u: str, min_side: int):
    try:
        b = requests.get(u, headers=_HDRS, timeout=8).content
        return _valid_image(b, min_side)
    except Exception:
        return None


def fetch_images_fast(queries: list[str], want: int = 15, min_side: int = 160,
                      max_workers: int = 12) -> list[Image.Image]:
    """여러 검색어의 URL을 모아 병렬 다운로드(빠름). want장 모이면 종료."""
    from concurrent.futures import ThreadPoolExecutor

    urls, seen = [], set()
    for q in queries:
        for u in openverse_urls(q, 20) + wikimedia_urls(q, 12):
            if u not in seen:
                seen.add(u); urls.append(u)
        if len(urls) >= want * 4:
            break
    imgs = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for im in ex.map(lambda u: _download_one(u, min_side), urls):
            if im is not None:
                imgs.append(im)
            if len(imgs) >= want:
                break
    return imgs


def fetch_images(query: str, want: int = 15, min_side: int = 160) -> list[Image.Image]:
    """여러 소스에서 query 이미지를 want장 목표로 수집(유효성 검증)."""
    urls = openverse_urls(query, 20) + wikimedia_urls(query, want * 2)
    seen, imgs = set(), []
    for u in urls:
        if u in seen:
            continue
        seen.add(u)
        try:
            b = requests.get(u, headers=_HDRS, timeout=8).content
        except Exception:
            continue
        im = _valid_image(b, min_side)
        if im is not None:
            imgs.append(im)
        if len(imgs) >= want:
            break
    return imgs
