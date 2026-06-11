"""메뉴 이름 정규화. 눈으로 봐서 비슷한 NEIS 메뉴 변형들을 대표 클래스 하나로 묶는다.

예를 들면 기장밥, 차조밥, 강황쌀밥은 다 '쌀밥'으로, 새알미역국은 '미역국'으로.
probe 클래스를 찾을 때 메뉴명을 이걸로 바꿔서 조회한다. 쌀밥 종류까지 세세하게 나눌 필요는 없으니까.
"""
from __future__ import annotations

# 새로 학습시킬 클래스들. 대표명 -> 이미지 긁어올 때 쓸 검색어 후보(되는 거 나올 때까지 시도)
NEW_CLASS_QUERIES: dict[str, list[str]] = {
    "쌀밥": ["steamed white rice bowl", "cooked white rice korean", "bowl of white rice"],
    "검정쌀밥": ["black rice cooked bowl", "purple rice korean", "흑미밥"],
    "야채죽": ["korean vegetable porridge", "rice porridge juk", "savory rice porridge"],
    "바나나우유": ["banana milk korean drink", "banana flavored milk bottle"],
    "흰우유": ["glass of milk", "milk carton white", "school milk drink"],
    "주스": ["orange juice glass", "fruit juice cup", "apple juice drink"],
    "오렌지": ["sliced orange fruit", "orange slices plate"],
    "키위": ["kiwi fruit sliced", "green kiwi halves"],
    "크루아상": ["croissant pastry", "butter croissant"],
    "모닝빵": ["soft dinner rolls bread", "bread rolls plate"],
    "샐러드": ["green salad lettuce bowl", "vegetable salad plate"],
    "치킨텐더": ["fried chicken tenders", "crispy chicken strips"],
    "돈까스": ["pork cutlet tonkatsu", "fried breaded cutlet"],
    "스테이크": ["beef steak grilled plate", "cooked beef steak"],
    "무말랭이무침": ["dried radish salad", "musmallaengi muchim korean"],
    "시리얼": ["breakfast cereal bowl with milk", "corn flakes bowl"],
}
NEW_CLASSES = list(NEW_CLASS_QUERIES)

# NEIS 메뉴명 -> 대표 클래스. 여기 없는 이름은 그냥 원본 그대로 쓴다.
CANON: dict[str, str] = {}


def _add(canon_name: str, variants: list[str]):
    for v in variants:
        CANON[v] = canon_name


_add("쌀밥", ["쌀밥", "강황쌀밥", "클로렐라쌀밥", "백미밥", "흰쌀밥"])  # 흰밥 계열
# 곡물밥은 다 잡곡밥으로 몰았다. 실제 급식판 보면 기장밥도 잡곡밥이랑 거의 똑같이 생김.
_add("잡곡밥", ["혼합잡곡밥", "잡곡밥", "오곡밥", "약콩밥", "기장밥", "차조밥",
            "차수수밥", "통밀밥", "현미밥", "보리밥", "찰보리밥", "찰현미밥", "수수밥"])
_add("검정쌀밥", ["검정쌀밥", "흑미밥"])
_add("야채죽", ["쇠고기야채죽", "새우야채죽", "야채죽", "채소죽"])
_add("미역국", ["새알미역국", "미역국"])                            # 미역국은 원래 클래스에 있음
_add("떡국", ["조랭이떡국", "떡국"])                               # 떡국도 원래 있음
_add("바나나우유", ["바나나우유"])
_add("흰우유", ["흰우유", "초코우유", "우유", "딸기우유"])
_add("주스", ["사과주스", "오렌지주스", "포도주스", "토마토주스", "혼합주스",
            "유기농레드주스", "유기농사과당근주스", "오렌지당근주스", "사과당근주스"])
_add("오렌지", ["조각 오렌지", "오렌지"])
_add("키위", ["골드키위 1/2개", "골드키위", "참다래", "키위"])
_add("크루아상", ["크루아상"])
_add("모닝빵", ["모닝빵", "모닝빵.딸기쨈"])
_add("샐러드", ["양상추샐러드", "양배추사과샐러드", "그린샐러드", "양상추키위샐러드",
            "꽃맛살샐러드", "양상추파인샐러드"])
_add("치킨텐더", ["허브치킨볶음", "나쵸치킨", "슈퍼크런치치킨텐더/양상추",
              "슈퍼크런치치킨텐더", "치킨텐더"])
_add("돈까스", ["멘츠카츠", "돈까스", "돈가스", "수제돈까스"])
_add("스테이크", ["치즈스테이크", "숯불치마호크"])
_add("무말랭이무침", ["무말랭이김치", "무말랭이무침"])
# 학교에서 쓰는 변형 이름들을 대표 클래스로 일반화
_add("떡볶이", ["투움바떡볶이", "국물떡볶이", "치즈떡볶이", "마라떡볶이", "로제떡볶이"])
_add("메추리알장조림", ["돈육메추리알장조림", "메추리알감자조림", "메추리알조림", "메추리알장조림"])
_add("주스", ["카프리썬", "카프리쏜", "카프리선"])
_add("열무김치", ["열무액젓무침", "열무무침", "열무된장무침", "열무얼갈이무침"])
_add("된장찌개", ["유부된장국", "된장국", "팽이버섯된장국", "근대된장국", "아욱된장국", "냉이된장국"])


# 자동으로 분류해 만든 매핑을 합친다. 위에서 손으로 적은 게 있으면 그게 우선.
def _load_auto():
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parent.parent / "data" / "canon_auto.json"
    if p.exists():
        try:
            auto = json.loads(p.read_text(encoding="utf-8"))
            for k, v in auto.items():
                CANON.setdefault(k, v)   # 수동 정의가 있으면 유지
        except Exception:
            pass


_load_auto()


def canon(name: str) -> str:
    """메뉴명을 대표 클래스로 정규화(없으면 원본)."""
    return CANON.get(name.strip(), name.strip())
