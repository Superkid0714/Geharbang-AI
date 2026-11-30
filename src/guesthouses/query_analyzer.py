from __future__ import annotations

import json
import os
from typing import Any


DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"

ALLOWED_REGIONS = {"제주시", "애월", "서귀포시", "중문", "성산_구좌", "우도_기타"}
ALLOWED_ROOM_TYPES = {"여성전용", "남성전용", "기타"}
ALLOWED_AMENITIES = {
    "개별_화장실",
    "픽업",
    "주차장",
    "와이파이",
    "조식제공",
    "수영장",
    "바비큐장",
    "CCTV",
    "짐보관",
    "세탁시설",
    "무료발렛",
    "공용주방",
    "욕실용품",
    "투어",
    "체험활동",
    "단체이용",
    "도미토리",
    "신축",
    "복층",
    "침대방",
    "LP/CD 청음",
}
ALLOWED_PARTY_TYPES = {"디너_파티", "포틀럭", "기타", "술파티", "클럽_파티"}
ALLOWED_HARD_MOODS = {
    "바닷가",
    "동물",
    "대규모파티",
    "소규모파티",
    "파티X",
    "한달살이",
}


def analyze_recommendation_query(query: str) -> dict:
    """Split a recommendation query into hard filters and semantic search text."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must not be empty")

    normalized_query = query.strip()
    try:
        raw_answer = _generate_gemini_analysis(_build_analysis_prompt(normalized_query))
        parsed = _parse_json_object(raw_answer)
    except Exception:
        return _fallback_analysis(normalized_query)

    return _sanitize_analysis(parsed, fallback_semantic_query=normalized_query)


def _build_analysis_prompt(query: str) -> str:
    return f"""당신은 제주 게스트하우스 추천 후보 검색을 위한 질문 분석기입니다.
사용자 질문은 모두 게스트하우스 추천 질문이라고 가정합니다.

질문을 hardConditions와 semanticQuery로 나누세요.

반드시 JSON만 출력하세요. Markdown, 설명, 코드블록을 출력하지 마세요.

반환 스키마:
{{
  "hardConditions": {{
    "region": null,
    "maxPricePerNight": null,
    "roomType": null,
    "amenities": [],
    "moods": [],
    "hasParties": null,
    "party": {{
      "type": null,
      "isExternalGuestAllowed": null,
      "maxGuestFee": null,
      "maxExternalGuestFee": null
    }}
  }},
  "semanticQuery": ""
}}

hardConditions는 JSON 원본 필드로 정확히 검증할 수 있는 조건만 넣습니다.

허용 region:
- 제주시
- 애월
- 서귀포시
- 중문
- 성산_구좌
- 우도_기타

지역 매핑:
- 성산, 구좌, 구좌읍, 월정리, 세화, 하도, 종달, 송당, 제주 동쪽 -> 성산_구좌
- 애월, 협재, 한림, 금능, 곽지, 제주 서쪽 -> 애월
- 서귀포, 남원, 표선 -> 서귀포시
- 중문, 대정, 중문관광단지 -> 중문
- 우도, 비양도, 도서지역 -> 우도_기타
- 제주공항, 제주 시내, 공항 근처, 시내 -> 제주시

허용 roomType:
- 여성전용
- 남성전용
- 기타

허용 amenities:
- 개별_화장실
- 픽업
- 주차장
- 와이파이
- 조식제공
- 수영장
- 바비큐장
- CCTV
- 짐보관
- 세탁시설

허용 moods:
- 바닷가
- 동물
- 대규모파티
- 소규모파티
- 파티X
- 한달살이

주의:
- moods는 후보군을 강하게 좁히는 hard filter입니다.
- 조용한, 활발한, 감성_느좋, 솔로, 자연_숲은 hardConditions.moods에 넣지 말고 semanticQuery에 남깁니다.

허용 party.type:
- 디너_파티
- 포틀럭
- 기타

추출 규칙:
1. 구체적인 숫자가 없는 "저렴한", "가성비 좋은"은 maxPricePerNight로 바꾸지 말고 semanticQuery에 남깁니다.
2. "조용하게 쉬고 싶어", "너무 시끄럽지 않은"은 파티 없음이 명확하지 않으므로 hasParties를 null로 둡니다.
3. "파티 없는 곳", "파티는 싫어", "파티 안 하는 곳"처럼 명확할 때만 hasParties=false입니다.
4. 파티 게하, 파티에 참여, 파티 분위기처럼 파티 이용 의도가 명확하면 hasParties=true입니다.
5. 외부인 파티비가 언급되면 party.isExternalGuestAllowed=true와 party.maxExternalGuestFee를 함께 추출합니다.
6. "파티비 3만원 이하"처럼 숙박객/외부인이 불명확하면 party.maxGuestFee로 해석합니다.
7. headCount는 절대 출력하지 않습니다. "2인실", "4인 도미토리" 같은 객실 인원/구성 표현은 semanticQuery에 남깁니다.
8. moods는 후보군을 강하게 좁히는 카테고리형 태그만 추출합니다.
9. "대규모 파티", "소규모 파티", "바닷가", "동물 있는", "한달살이"처럼 명확한 카테고리 의도가 있으면 moods에 넣습니다.
10. "활발한", "조용한", "감성적인", "혼자 가도 어색하지 않은", "자연 속에서 힐링", "부담 없이 친해지는", "따뜻하고 편안한"은 moods에 넣지 말고 semanticQuery에 남깁니다.
11. "파티 없는 곳", "파티는 싫어"는 hasParties=false를 우선 사용하고, 파티X는 사용자가 파티X 분위기나 태그를 직접 요구할 때만 moods에 넣습니다.
12. 원본 질문에서 명시되지 않은 조건을 추측해서 만들지 않습니다.
13. hardConditions로 뺀 조건을 제외하고 남은 분위기, 취향, 이용 목적만 자연스러운 한국어 문장으로 재구성합니다.
14. 남는 의미가 없으면 semanticQuery는 빈 문자열입니다.

예시:
입력: 성산에서 여성전용 객실이 있고 3만원 이하이면서 조용하게 쉬기 좋은 게하 추천해줘
출력:
{{
  "hardConditions": {{
    "region": "성산_구좌",
    "maxPricePerNight": 30000,
    "roomType": "여성전용",
    "amenities": [],
    "moods": [],
    "hasParties": null,
    "party": {{
      "type": null,
      "isExternalGuestAllowed": null,
      "maxGuestFee": null,
      "maxExternalGuestFee": null
    }}
  }},
  "semanticQuery": "조용하고 편안하게 쉬기 좋은 게스트하우스"
}}

입력: 외부인도 3만원 이하로 참여할 수 있고 활발하게 놀기 좋은 파티 게하 추천해줘
출력:
{{
  "hardConditions": {{
    "region": null,
    "maxPricePerNight": null,
    "roomType": null,
    "amenities": [],
    "moods": [],
    "hasParties": true,
    "party": {{
      "type": null,
      "isExternalGuestAllowed": true,
      "maxGuestFee": null,
      "maxExternalGuestFee": 30000
    }}
  }},
  "semanticQuery": "활발하게 놀고 여러 사람과 친해지기 좋은 분위기"
}}

입력: 대규모 파티가 있고 활발하게 놀기 좋은 게스트하우스 추천해줘
출력:
{{
  "hardConditions": {{
    "region": null,
    "maxPricePerNight": null,
    "roomType": null,
    "amenities": [],
    "moods": ["대규모파티"],
    "hasParties": true,
    "party": {{
      "type": null,
      "isExternalGuestAllowed": null,
      "maxGuestFee": null,
      "maxExternalGuestFee": null
    }}
  }},
  "semanticQuery": "활발하게 놀고 여러 사람과 친해지기 좋은 분위기"
}}

입력: 1박 2만 2천원 이하인 게하 추천해줘
출력:
{{
  "hardConditions": {{
    "region": null,
    "maxPricePerNight": 22000,
    "roomType": null,
    "amenities": [],
    "moods": [],
    "hasParties": null,
    "party": {{
      "type": null,
      "isExternalGuestAllowed": null,
      "maxGuestFee": null,
      "maxExternalGuestFee": null
    }}
  }},
  "semanticQuery": ""
}}

사용자 질문:
{query}
"""


def _generate_gemini_analysis(prompt: str) -> str:
    from dotenv import load_dotenv
    from google import genai

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")

    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    from src.chat.gemini_client import create_gemini_client
    client = create_gemini_client(api_key, timeout_ms=10000)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
    )

    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    return str(response).strip()


def _parse_json_object(raw_answer: str) -> dict:
    try:
        parsed = json.loads(raw_answer)
    except json.JSONDecodeError:
        start = raw_answer.find("{")
        end = raw_answer.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        parsed = json.loads(raw_answer[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Gemini analysis must be a JSON object")
    return parsed


def _sanitize_analysis(value: dict, fallback_semantic_query: str) -> dict:
    hard_conditions = value.get("hardConditions")
    if not isinstance(hard_conditions, dict):
        return _fallback_analysis(fallback_semantic_query)

    party = hard_conditions.get("party")
    if not isinstance(party, dict):
        party = {}

    sanitized = _empty_analysis()
    sanitized_hard_conditions = sanitized["hardConditions"]
    sanitized_party = sanitized_hard_conditions["party"]

    region = hard_conditions.get("region")
    if region in ALLOWED_REGIONS:
        sanitized_hard_conditions["region"] = region

    max_price = _sanitize_optional_number(hard_conditions.get("maxPricePerNight"))
    if max_price is not None:
        sanitized_hard_conditions["maxPricePerNight"] = max_price

    room_type = hard_conditions.get("roomType")
    if room_type in ALLOWED_ROOM_TYPES:
        sanitized_hard_conditions["roomType"] = room_type

    sanitized_hard_conditions["amenities"] = _sanitize_amenities(hard_conditions.get("amenities"))
    sanitized_hard_conditions["moods"] = _sanitize_moods(hard_conditions.get("moods"))

    has_parties = hard_conditions.get("hasParties")
    if isinstance(has_parties, bool):
        sanitized_hard_conditions["hasParties"] = has_parties

    party_type = party.get("type")
    if party_type in ALLOWED_PARTY_TYPES:
        sanitized_party["type"] = party_type

    is_external_guest_allowed = party.get("isExternalGuestAllowed")
    if isinstance(is_external_guest_allowed, bool):
        sanitized_party["isExternalGuestAllowed"] = is_external_guest_allowed

    max_guest_fee = _sanitize_optional_number(party.get("maxGuestFee"))
    if max_guest_fee is not None:
        sanitized_party["maxGuestFee"] = max_guest_fee

    max_external_guest_fee = _sanitize_optional_number(party.get("maxExternalGuestFee"))
    if max_external_guest_fee is not None:
        sanitized_party["maxExternalGuestFee"] = max_external_guest_fee

    semantic_query = value.get("semanticQuery")
    sanitized["semanticQuery"] = semantic_query.strip() if isinstance(semantic_query, str) else ""
    return sanitized


def _sanitize_optional_number(value: Any) -> int | float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)) and value >= 0:
        return value
    if isinstance(value, str):
        normalized = value.replace(",", "").strip()
        if normalized.isdecimal():
            return int(normalized)
    return None


def _sanitize_amenities(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []

    amenities: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        amenity = item.strip()
        if amenity in ALLOWED_AMENITIES and amenity not in amenities:
            amenities.append(amenity)
    return amenities


def _sanitize_moods(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []

    moods: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        mood = item.strip().replace("*", "_")
        if mood in ALLOWED_HARD_MOODS and mood not in moods:
            moods.append(mood)
    return moods


def _fallback_analysis(query: str) -> dict:
    from src.guesthouses.structured_filter import extract_structured_conditions

    fallback = _empty_analysis()
    extracted = extract_structured_conditions(query)
    for key in ("region", "maxPricePerNight", "roomType", "amenities", "hasParties"):
        if key in extracted:
            fallback["hardConditions"][key] = extracted[key]
    fallback["hardConditions"]["moods"] = [
        mood for mood in extracted.get("moods", []) if mood in ALLOWED_HARD_MOODS
    ]
    # A quiet atmosphere does not necessarily mean that parties are prohibited.
    if "조용히 쉬는 곳" in query and not any(text in query for text in ("파티 없는", "파티 안", "파티 싫")):
        fallback["hardConditions"]["hasParties"] = None
    for source, target in {"partyType": "type", "isExternalGuestAllowed": "isExternalGuestAllowed",
                           "partyGuestFee": "maxGuestFee", "partyExternalGuestFee": "maxExternalGuestFee"}.items():
        if source in extracted:
            fallback["hardConditions"]["party"][target] = extracted[source]
    fallback["semanticQuery"] = query
    return fallback


def _empty_analysis() -> dict:
    return {
        "hardConditions": {
            "region": None,
            "maxPricePerNight": None,
            "roomType": None,
            "amenities": [],
            "moods": [],
            "hasParties": None,
            "party": {
                "type": None,
                "isExternalGuestAllowed": None,
                "maxGuestFee": None,
                "maxExternalGuestFee": None,
            },
        },
        "semanticQuery": "",
    }
