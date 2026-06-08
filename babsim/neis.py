"""NEIS 급식 OpenAPI에서 부산소마고 조식 메뉴를 가져와서 깔끔하게 정리한다.

키 없이도 쓸 수 있고(쿼리가 작을 때), 날짜 범위 조회는 MLSV_FROM_YMD/TO_YMD로.
DDISH_NM은 메뉴가 <br/>로 붙어 오는데, 알레르기 번호나 (소마) 같은 괄호는 다 떼어낸다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# 괄호 안은 전부 부가정보였다. (2.5.6) 알레르기, (소마), (산고), (120ml), (오븐) ...
# 메뉴명에 괄호가 들어가는 경우는 못 봤어서 그냥 통째로 지운다.
_PAREN = re.compile(r"\([^)]*\)")
_STAR = re.compile(r"[*※]")
_WS = re.compile(r"\s+")


def clean_dish(raw: str) -> str:
    """단일 메뉴명 문자열을 정제한다."""
    s = _PAREN.sub("", raw)
    s = _STAR.sub("", s)
    s = _WS.sub(" ", s).strip()
    return s


def parse_ddish(ddish_nm: str) -> list[str]:
    """DDISH_NM은 메뉴가 <br/>로 줄줄이 붙어 오는데, 잘라서 정제한 리스트로 돌려준다."""
    parts = re.split(r"<br\s*/?>", ddish_nm)
    out: list[str] = []
    for p in parts:
        d = clean_dish(p)
        if d:
            out.append(d)
    return out


def _request(params: dict) -> dict:
    base = {
        "Type": "json",
        "ATPT_OFCDC_SC_CODE": config.ATPT_OFCDC_SC_CODE,
        "SD_SCHUL_CODE": config.SD_SCHUL_CODE,
        "pSize": "1000",
    }
    base.update(params)
    r = requests.get(config.NEIS_BASE, params=base, timeout=30)
    r.raise_for_status()
    return r.json()


def _extract_rows(payload: dict) -> list[dict]:
    """NEIS 응답에서 row 리스트를 안전하게 추출. 데이터 없으면 []"""
    info = payload.get("mealServiceDietInfo")
    if not info:
        return []  # INFO-200: 해당 조건 데이터 없음
    for block in info:
        if isinstance(block, dict) and "row" in block:
            return block["row"]
    return []


def fetch_meal(date: str, meal: str = config.MEAL_BREAKFAST) -> list[str] | None:
    """특정 날짜(YYYYMMDD)의 끼니 메뉴(정제됨). 급식 없으면 None.

    같은 날 같은 끼니가 여러 row로 쪼개진 경우(드묾) 합친다.
    """
    payload = _request({"MMEAL_SC_CODE": meal, "MLSV_YMD": date})
    rows = _extract_rows(payload)
    if not rows:
        return None
    dishes: list[str] = []
    for row in rows:
        dishes.extend(parse_ddish(row.get("DDISH_NM", "")))
    # 중복 제거(순서 보존)
    seen: set[str] = set()
    uniq = [d for d in dishes if not (d in seen or seen.add(d))]
    return uniq or None


def fetch_range(
    from_date: str, to_date: str, meal: str = config.MEAL_BREAKFAST
) -> dict[str, list[str]]:
    """날짜범위(YYYYMMDD) 끼니 메뉴를 {date: [dishes]} 로 반환."""
    payload = _request(
        {"MMEAL_SC_CODE": meal, "MLSV_FROM_YMD": from_date, "MLSV_TO_YMD": to_date}
    )
    rows = _extract_rows(payload)
    by_date: dict[str, list[str]] = {}
    for row in rows:
        d = row.get("MLSV_YMD", "")
        dishes = parse_ddish(row.get("DDISH_NM", ""))
        by_date.setdefault(d, []).extend(dishes)
    # 날짜별 중복 제거
    for d, lst in by_date.items():
        seen: set[str] = set()
        by_date[d] = [x for x in lst if not (x in seen or seen.add(x))]
    return dict(sorted(by_date.items()))


if __name__ == "__main__":
    import json

    # 빠른 동작 확인
    sample = fetch_meal("20240304")
    print("2024-03-04 조식:", json.dumps(sample, ensure_ascii=False, indent=2))
