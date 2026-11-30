from __future__ import annotations

import re
from typing import Any


MOOD_SEARCH_PHRASES = {
    "바닷가": "바다 근처, 해변 분위기, 바닷가 감성을 원하는 여행자에게 어울릴 수 있습니다.",
    "동물": "동물을 좋아하거나 동물이 있는 분위기를 선호하는 여행자에게 어울릴 수 있습니다.",
    "자연_숲": "자연, 숲, 조용한 풍경, 초록 분위기, 힐링 여행을 원하는 여행자에게 어울릴 수 있습니다.",
    "대규모파티": "여러 사람과 활발하게 어울리고 싶은 여행자, 큰 규모의 파티 분위기를 원하는 사람에게 어울립니다.",
    "소규모파티": "조용하게 대화하며 친해지는 소규모 모임, 부담 없는 친목 분위기를 원하는 여행자에게 어울립니다.",
    "조용한": "시끄럽지 않은 숙소, 차분한 휴식, 조용한 분위기를 원하는 여행자에게 어울립니다.",
    "활발한": "활발하게 사람들과 어울리고 새로운 친구를 만들고 싶은 여행자에게 어울립니다.",
    "감성_느좋": "감성적인 분위기, 느낌 좋은 숙소, 분위기 좋은 게스트하우스를 찾는 여행자에게 어울립니다.",
    "파티X": "파티가 없는 숙소, 술자리나 시끄러운 모임 없이 조용히 쉬고 싶은 여행자에게 어울립니다.",
    "파티_X": "파티가 없는 숙소, 술자리나 시끄러운 모임 없이 조용히 쉬고 싶은 여행자에게 어울립니다.",
    "솔로": "혼자 여행 온 사람, 혼자 온 게스트, 솔로 여행자도 어색하지 않게 머물기 좋은 숙소입니다.",
    "한달살이": "장기 숙박, 제주 한달살이, 오래 머무는 여행자에게 어울릴 수 있습니다.",
}


def build_guesthouse_document(guesthouse: dict, index: int | None = None) -> dict:
    """Build one natural-language RAG document from a guesthouse dict."""
    guesthouse_id = _get_guesthouse_id(guesthouse, index)
    guesthouse_name = guesthouse["guestHouseName"]

    content_parts: list[str] = []
    _append_basic_info(content_parts, guesthouse)
    _append_introduction(content_parts, guesthouse)
    _append_moods(content_parts, guesthouse)
    _append_amenities(content_parts, guesthouse)
    _append_rooms(content_parts, guesthouse)
    _append_parties(content_parts, guesthouse)
    _append_review_summary(content_parts, guesthouse)
    _append_owner_message(content_parts, guesthouse)

    return {
        "guestHouseId": guesthouse_id,
        "guestHouseName": guesthouse_name,
        "averageRating": guesthouse.get("averageRating", 0),
        "reviewCount": guesthouse.get("reviewCount", 0),
        "content": "\n".join(part for part in content_parts if part),
        "semanticContent": build_guesthouse_semantic_document(guesthouse)["content"],
    }


def build_guesthouse_documents(guesthouses: list[dict]) -> list[dict]:
    """Build natural-language RAG documents for all guesthouses."""
    return [
        build_guesthouse_document(guesthouse, index)
        for index, guesthouse in enumerate(guesthouses)
    ]


def build_guesthouse_semantic_document(guesthouse: dict, debug: bool = False) -> dict:
    """Build one dense-search document that excludes structured filter fields."""
    guesthouse_id = _get_guesthouse_id(guesthouse, None)
    guesthouse_name = guesthouse["guestHouseName"]

    content_parts: list[str] = [f"게스트하우스 이름: {guesthouse_name}"]
    _append_semantic_section(
        content_parts,
        "숙소 소개",
        extract_semantic_clauses(str(guesthouse.get("introduction", "")), guesthouse, debug=debug),
    )
    _append_semantic_section(
        content_parts,
        "분위기 특징",
        _build_mood_sentences(_clean_list(guesthouse.get("moods"))),
    )
    _append_semantic_section(
        content_parts,
        "객실 구성",
        _build_room_semantic_sentences(guesthouse.get("rooms", []), guesthouse, debug=debug),
    )
    _append_semantic_section(
        content_parts,
        "교류 분위기",
        _build_exchange_sentences(guesthouse, debug=debug),
    )
    _append_semantic_section(
        content_parts,
        "숙소가 지향하는 경험",
        extract_semantic_clauses(str(guesthouse.get("ownerMessage", "")), guesthouse, debug=debug),
    )

    content = "\n\n".join(part for part in content_parts if part)
    if debug:
        print()
        print(f"[semantic_document] {guesthouse_name}")
        print(content)

    return {
        "guestHouseId": guesthouse_id,
        "guestHouseName": guesthouse_name,
        "content": content,
    }


def build_guesthouse_semantic_documents(
    guesthouses: list[dict],
    debug: bool = False,
) -> list[dict]:
    """Build dense-search documents for all guesthouses."""
    return [
        build_guesthouse_semantic_document(guesthouse, debug=debug)
        for guesthouse in guesthouses
    ]


def sanitize_semantic_text(text: str, guesthouse: dict, debug: bool = False) -> str:
    """Remove structured-filter phrases from free text and keep semantic clauses."""
    return "\n".join(extract_semantic_clauses(text, guesthouse, debug=debug))


def extract_semantic_clauses(text: str, guesthouse: dict, debug: bool = False) -> list[str]:
    """Split free text, remove structured clauses, and return semantic sentences."""
    if not isinstance(text, str) or not text.strip():
        return []

    sentences: list[str] = []
    seen: set[str] = set()

    for clause in _split_semantic_clauses(text):
        cleaned, removed_terms, excluded_reason = _clean_semantic_clause(clause, guesthouse)
        normalized = _normalize_for_dedupe(cleaned)

        if debug:
            print("[semantic_sanitize]")
            print(f"  원본: {clause}")
            print(f"  제거된 정형 표현: {', '.join(removed_terms) if removed_terms else '없음'}")
            if excluded_reason:
                print(f"  제외: {excluded_reason}")
            else:
                print(f"  유지: {cleaned}")

        if not cleaned or excluded_reason or normalized in seen:
            continue

        seen.add(normalized)
        sentences.append(cleaned)

    return sentences


REGION_TERMS = {
    "제주시",
    "제주 시내",
    "제주공항",
    "공항 근처",
    "애월",
    "협재",
    "한림",
    "금능",
    "곽지",
    "서쪽",
    "제주 서쪽",
    "서귀포",
    "서귀포시",
    "남원",
    "표선",
    "중문",
    "대정",
    "성산",
    "구좌",
    "구좌읍",
    "월정리",
    "세화",
    "하도",
    "종달",
    "송당",
    "동쪽",
    "제주 동쪽",
    "우도",
    "비양도",
}

ROOM_TYPE_TERMS = {
    "여성전용",
    "여성 전용",
    "남성전용",
    "남성 전용",
    "여성 도미토리",
    "남성 도미토리",
    "여자 도미토리",
    "남자 도미토리",
    "여성 객실",
    "남성 객실",
    "여성",
    "남성",
    "여자",
    "남자",
    "남녀 객실",
    "남녀 숙박 공간",
    "층별로 분리",
}

STANDARD_AMENITY_TERMS = {
    "개별_화장실",
    "개별 화장실",
    "내부 화장실",
    "객실 내 화장실",
    "전용 화장실",
    "화장실",
    "샤워실",
    "욕실",
    "픽업",
    "셔틀",
    "주차",
    "주차장",
    "무료 주차",
    "발렛",
    "무료 발렛",
    "와이파이",
    "Wi-Fi",
    "무료 Wi-Fi",
    "조식",
    "무료 조식",
    "수영장",
    "바비큐장",
    "CCTV",
    "짐 보관",
    "짐보관",
    "세탁",
    "건조",
    "세탁기",
    "건조기",
    "공용주방",
    "공용 주방",
    "수건",
    "샴푸",
    "린스",
    "바디워시",
    "드라이기",
    "고데기",
    "어메니티",
    "전자 도어락",
    "카드키",
}

PARTY_TYPE_TERMS = {
    "디너_파티",
    "디너파티",
    "디너 파티",
    "저녁 파티",
    "밥 파티",
    "포틀럭",
    "포트럭",
    "술파티",
    "술 파티",
    "클럽파티",
    "클럽 파티",
    "티타임",
    "차 마시는 모임",
    "애프터파티",
    "기타 파티",
}

PARTY_STRUCTURED_TERMS = {
    "외부인",
    "숙박객",
    "숙박 없이",
    "파티만 참여",
    "파티 참여",
    "파티비",
    "참가비",
    "이용 금액",
    "이용료",
    "객실 가격",
    "파티 가격",
    "파티필참",
    "파티 필참",
}

PRICE_PATTERN = re.compile(r"\d[\d,]*\s*원|\d+\s*만\s*원|\d+\s*만원")
TIME_PATTERN = re.compile(r"\d{1,2}\s*시|\d{1,2}:\d{2}")
STRUCTURED_ONLY_PATTERNS = [
    re.compile(r"파티.*운영"),
    re.compile(r"파티.*진행"),
    re.compile(r"파티.*참여"),
    re.compile(r"파티.*필수"),
    re.compile(r"파티.*열리"),
    re.compile(r"체크인|체크아웃|소등|흡연|예약|연령|미성년자|40대|39세|38세"),
    re.compile(r"가격|금액|비용|할인|참가비|파티비|숙박비"),
    re.compile(r"인스타그램|블로그|DM|문자|공지"),
]

SEMANTIC_SIGNAL_KEYWORDS = {
    "혼자",
    "어울",
    "친해",
    "친목",
    "대화",
    "이야기",
    "사람",
    "인연",
    "추억",
    "활발",
    "조용",
    "차분",
    "편안",
    "휴식",
    "쉼",
    "힐링",
    "따뜻",
    "아늑",
    "감성",
    "느낌",
    "낭만",
    "청춘",
    "바다",
    "해변",
    "오션뷰",
    "불멍",
    "자연",
    "숲",
    "시골",
    "소규모",
    "대규모",
    "여유",
    "안전",
    "쾌적",
    "깨끗",
    "청결",
    "소독",
    "침구",
    "라텍스",
    "층고",
    "게임",
    "음악",
    "술",
    "음식",
    "차",
}


def _append_semantic_section(parts: list[str], title: str, sentences: list[str]) -> None:
    unique_sentences = _dedupe_sentences(sentences)
    if unique_sentences:
        parts.append(f"{title}:\n" + "\n".join(unique_sentences))


def _build_mood_sentences(moods: list[str]) -> list[str]:
    sentences: list[str] = []
    for mood in moods:
        if mood == "파티X":
            continue
        if mood == "대규모파티":
            sentences.append("여러 사람과 활발하게 어울리고 새로운 사람을 만나기 좋은 분위기입니다.")
        elif mood == "소규모파티":
            sentences.append("소규모로 대화하며 부담 없이 친해지기 좋은 분위기입니다.")
        elif mood == "감성_느좋":
            sentences.append("감성적이고 분위기 좋은 숙소를 원하는 여행자에게 어울립니다.")
        elif mood == "자연_숲":
            sentences.append("자연과 조용한 풍경 속에서 힐링하기 좋은 분위기입니다.")
        elif mood in MOOD_SEARCH_PHRASES:
            sentences.append(MOOD_SEARCH_PHRASES[mood])
    return sentences


def _build_room_semantic_sentences(rooms: Any, guesthouse: dict, debug: bool = False) -> list[str]:
    if not isinstance(rooms, list):
        return []

    sentences: list[str] = []
    for room in rooms:
        if not isinstance(room, dict):
            continue

        head_count = room.get("headCount")
        if not isinstance(head_count, int):
            continue

        room_name = _sanitize_room_name(str(room.get("name", "")), guesthouse)
        if room_name:
            sentence = f"{head_count}명이 이용할 수 있는 {room_name} 객실을 운영합니다."
        elif head_count == 1:
            sentence = "1명이 이용할 수 있는 객실을 운영합니다."
        else:
            sentence = f"{head_count}명이 이용할 수 있는 객실을 운영합니다."

        if debug:
            print("[semantic_room]")
            print(f"  원본 객실명: {room.get('name', '')}")
            print(f"  유지 문장: {sentence}")

        sentences.append(sentence)

    return sentences


def _build_exchange_sentences(guesthouse: dict, debug: bool = False) -> list[str]:
    parties = guesthouse.get("parties", [])
    if not isinstance(parties, list):
        return []

    sentences: list[str] = []
    seen_moods: set[tuple[str, ...]] = set()

    for party in parties:
        if not isinstance(party, dict):
            continue

        moods = tuple(_clean_list(party.get("moods")))
        if moods and moods not in seen_moods:
            seen_moods.add(moods)
            sentences.append(_party_moods_to_sentence(list(moods)))

        information = party.get("information")
        if isinstance(information, str):
            sentences.extend(extract_semantic_clauses(information, guesthouse, debug=debug))

    return sentences


def _party_moods_to_sentence(moods: list[str]) -> str:
    mood_set = set(moods)
    if {"술", "음식", "게임"}.issubset(mood_set):
        return "술과 음식을 함께 즐기며 게임을 통해 활발하게 어울리는 분위기입니다."
    if {"음식", "대화", "불멍"}.issubset(mood_set):
        return "음식과 대화를 나누며 불멍을 함께 즐기는 분위기입니다."
    if {"술", "음식", "대화"}.issubset(mood_set):
        return "술과 음식을 함께 즐기며 대화를 나누는 친목 분위기입니다."
    if {"음식", "대화"}.issubset(mood_set):
        return "음식을 함께 나누며 편안하게 대화하는 분위기입니다."
    if {"차", "대화"}.issubset(mood_set):
        return "차를 마시며 여유롭게 대화하는 분위기입니다."
    if {"대화", "친목"}.issubset(mood_set):
        return "대화를 통해 편안하게 친목을 나누는 분위기입니다."
    if "음악" in mood_set:
        return "음악을 함께 즐기며 자연스럽게 이야기를 나누는 분위기입니다."
    joined_moods = ", ".join(moods)
    return f"{joined_moods} 중심으로 자연스럽게 어울리는 분위기입니다."


def _split_semantic_clauses(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text.replace("\r", "\n")).strip()
    if not normalized:
        return []

    parts = re.split(r"(?<=[.!?。！？])\s+|\n+|,\s*|;\s*|며\s+|그리고\s+|또한\s+", normalized)
    return [part.strip(" .。!?！？") for part in parts if part.strip(" .。!?！？")]


def _clean_semantic_clause(clause: str, guesthouse: dict) -> tuple[str, list[str], str | None]:
    original = clause.strip()
    if not original:
        return "", [], "빈 문장"

    removed_terms = _find_removed_terms(original, guesthouse)
    if _should_exclude_structured_clause(original):
        return "", removed_terms, "정형 조건 중심 문장"

    cleaned = original
    for term in sorted(removed_terms, key=len, reverse=True):
        cleaned = cleaned.replace(term, " ")

    cleaned = _remove_price_and_time_fragments(cleaned)
    cleaned = _normalize_semantic_sentence(cleaned)

    if not _has_semantic_signal(cleaned):
        return "", removed_terms, "의미 검색 신호 부족"
    if _is_low_value_clause(cleaned):
        return "", removed_terms, "정제 후 의미 부족"

    return cleaned, removed_terms, None


def _find_removed_terms(text: str, guesthouse: dict) -> list[str]:
    terms = _structured_terms_for_guesthouse(guesthouse)
    return [term for term in terms if term and term in text]


def _structured_terms_for_guesthouse(guesthouse: dict) -> list[str]:
    terms: set[str] = set()
    terms.update(REGION_TERMS)
    terms.update(ROOM_TYPE_TERMS)
    terms.update(STANDARD_AMENITY_TERMS)
    terms.update(PARTY_TYPE_TERMS)
    terms.update(PARTY_STRUCTURED_TERMS)

    region = guesthouse.get("region")
    if isinstance(region, str):
        terms.add(region)

    location = guesthouse.get("location")
    if isinstance(location, dict):
        for field in ["lotNumberAddress", "roadNameAddress"]:
            address = location.get(field)
            if isinstance(address, str):
                terms.add(address)
                terms.update(part for part in re.split(r"\s+", address) if len(part) >= 2)

    for amenity in _clean_list(guesthouse.get("amenities")):
        terms.add(amenity)
        terms.add(amenity.replace("_", " "))

    for room in guesthouse.get("rooms", []) or []:
        if not isinstance(room, dict):
            continue
        room_type = room.get("type")
        if isinstance(room_type, str):
            terms.add(room_type)
            terms.add(room_type.replace("_", " "))
        price = room.get("pricePerNight")
        if isinstance(price, (int, float)) and not isinstance(price, bool):
            terms.add(f"{int(price)}원")
            terms.add(f"{int(price):,}원")

    for party in guesthouse.get("parties", []) or []:
        if not isinstance(party, dict):
            continue
        for field in ["type", "otherPartyType"]:
            value = party.get(field)
            if isinstance(value, str):
                terms.add(value)
                terms.add(value.replace("_", " "))
        for field in ["guestFee", "externalGuestFee"]:
            value = party.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                terms.add(f"{int(value)}원")
                terms.add(f"{int(value):,}원")

    return sorted(terms, key=len, reverse=True)


def _should_exclude_structured_clause(text: str) -> bool:
    if PRICE_PATTERN.search(text):
        return True
    if TIME_PATTERN.search(text) and any(keyword in text for keyword in ["파티", "체크인", "체크아웃", "소등"]):
        return True
    return any(pattern.search(text) for pattern in STRUCTURED_ONLY_PATTERNS)


def _remove_price_and_time_fragments(text: str) -> str:
    text = PRICE_PATTERN.sub(" ", text)
    text = TIME_PATTERN.sub(" ", text)
    return text


def _normalize_semantic_sentence(text: str) -> str:
    cleaned = re.sub(r"\([^)]*\)", " ", text)
    cleaned = re.sub(r"[/:·]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,-")
    cleaned = re.sub(r"^(이|가|을|를|은|는|의)\s+", "", cleaned)
    cleaned = re.sub(r"\s+(이|가|을|를|은|는|의)\s+", " ", cleaned)

    cleanup_pairs = {
        "게스트하우스는": "숙소는",
        "게하는": "숙소는",
        "을 운영하여": "",
        "를 운영하여": "",
        "운영하여": "",
        "있어 보다": "보다",
        "침구 과": "침구와",
        "객실 내부를 제외한 공용 공간에는 설치되어 있고": "",
        "이 마련되어 있습니다": "",
        "가 마련되어 있습니다": "",
        "이 설치되어 있습니다": "",
        "가 설치되어 있습니다": "",
        "에 위치한": "의",
        "에 위치해": "에서",
        "위치한": "",
        "위치해": "",
        "운영하고 있습니다": "지향합니다",
        "운영합니다": "지향합니다",
    }
    for old, new in cleanup_pairs.items():
        cleaned = cleaned.replace(old, new)

    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,-")
    cleaned = re.sub(r"^(이|가|을|를|은|는|의)\s+", "", cleaned)
    cleaned = re.sub(r"\s+(이|가|을|를|은|는|의)\s+", " ", cleaned)
    cleaned = _fix_korean_ending(cleaned)
    if not cleaned:
        return ""
    if cleaned.endswith(("다", "요", "함", "음")):
        return cleaned + "."
    return cleaned + "입니다."


def _is_low_value_clause(text: str) -> bool:
    normalized = _normalize_for_dedupe(text)
    if len(normalized) < 8:
        return True
    if re.search(r"(^|\s)[이가을를은는의]($|\s)", text):
        return True
    if any(fragment in text for fragment in ["설치되어", "갖추고", "마련되어"]):
        return True
    low_value_fragments = {
        "숙소입니다",
        "게스트하우스입니다",
        "이용할수있습니다",
        "제공합니다",
        "마련되어있습니다",
        "확인할수있습니다",
    }
    return normalized in low_value_fragments


def _has_semantic_signal(text: str) -> bool:
    return any(keyword in text for keyword in SEMANTIC_SIGNAL_KEYWORDS)


def _fix_korean_ending(text: str) -> str:
    if text.endswith("제공하며"):
        return text[:-4] + "제공합니다"
    if text.endswith("유지하며"):
        return text[:-4] + "유지합니다"
    if text.endswith("진행하며"):
        return text[:-4] + "진행합니다"
    if text.endswith("운영되며"):
        return text[:-4] + "운영됩니다"
    if text.endswith("제공되며"):
        return text[:-4] + "제공됩니다"
    if text.endswith("있으며"):
        return text[:-3] + "있습니다"
    if text.endswith("하며"):
        return text[:-2] + "합니다"
    return text


def _sanitize_room_name(name: str, guesthouse: dict) -> str:
    cleaned = name
    for term in sorted(_structured_terms_for_guesthouse(guesthouse), key=len, reverse=True):
        if term in REGION_TERMS or term in ROOM_TYPE_TERMS or term in STANDARD_AMENITY_TERMS or term in PARTY_STRUCTURED_TERMS:
            cleaned = cleaned.replace(term, " ")

    cleaned = re.sub(r"\([^)]*필참[^)]*\)", " ", cleaned)
    cleaned = re.sub(r"필참|파티|여성|남성|여자|남자|전용", " ", cleaned)
    cleaned = re.sub(r"[()/·:_-]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _dedupe_sentences(sentences: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for sentence in sentences:
        normalized = _normalize_for_dedupe(sentence)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(sentence)
    return deduped


def _normalize_for_dedupe(text: str) -> str:
    return re.sub(r"[\s.。!?！？,]", "", text)


def _get_guesthouse_id(guesthouse: dict, index: int | None) -> Any:
    if _has_value(guesthouse.get("guestHouseId")):
        return guesthouse["guestHouseId"]
    raise ValueError("guestHouseId is required")


def _append_basic_info(parts: list[str], guesthouse: dict) -> None:
    # Uses guestHouseName, region, and location.lotNumberAddress only.
    name = guesthouse.get("guestHouseName")
    region = guesthouse.get("region")
    lot_number_address = guesthouse.get("location", {}).get("lotNumberAddress")

    sentences = []
    if _has_value(name):
        sentences.append(f"게스트하우스 이름은 {name}입니다.")
    if _has_value(region):
        sentences.append(f"지역은 {region}입니다.")
    if _has_value(lot_number_address):
        sentences.append(f"주소는 {lot_number_address}입니다.")

    if sentences:
        parts.append(" ".join(sentences))


def _append_introduction(parts: list[str], guesthouse: dict) -> None:
    introduction = guesthouse.get("introduction")
    if _has_value(introduction):
        parts.append(f"소개: {introduction}")


def _append_moods(parts: list[str], guesthouse: dict) -> None:
    moods = _clean_list(guesthouse.get("moods"))
    if not moods:
        return

    parts.append(f"분위기 키워드는 {_join_values(moods)}입니다.")

    search_phrases = [
        MOOD_SEARCH_PHRASES[mood]
        for mood in moods
        if mood in MOOD_SEARCH_PHRASES
    ]
    if search_phrases:
        parts.append(" ".join(search_phrases))


def _append_amenities(parts: list[str], guesthouse: dict) -> None:
    amenities = _clean_list(guesthouse.get("amenities"))
    if amenities:
        parts.append(f"편의시설은 {_join_values(amenities)}입니다.")


def _append_rooms(parts: list[str], guesthouse: dict) -> None:
    rooms = guesthouse.get("rooms") or []
    room_sentences: list[str] = []
    has_price = False

    for room in rooms:
        if not isinstance(room, dict):
            continue

        details = []
        _append_labeled_value(details, "객실명", room.get("name"))
        _append_labeled_value(details, "객실 타입", room.get("type"))
        _append_labeled_value(details, "인원", _format_head_count(room.get("headCount")))
        _append_labeled_value(details, "체크인", room.get("checkInTime"))
        _append_labeled_value(details, "체크아웃", room.get("checkOutTime"))

        price = room.get("pricePerNight")
        if _has_value(price):
            _append_labeled_value(details, "1박 가격", _format_price(price))
            has_price = True

        if details:
            room_sentences.append("객실 정보: " + ", ".join(details) + ".")

    if room_sentences:
        parts.append("\n".join(room_sentences))

    if has_price:
        parts.append("가격은 등록된 정보 기준이며 실제 예약 전 확인이 필요합니다.")


def _append_parties(parts: list[str], guesthouse: dict) -> None:
    parties = guesthouse.get("parties") or []
    if not parties:
        parts.append("등록된 파티 정보는 없습니다.")
        return

    party_sentences: list[str] = []
    for party in parties:
        if not isinstance(party, dict):
            continue

        details = []
        _append_labeled_value(details, "파티 타입", party.get("type"))
        _append_labeled_value(details, "기타 파티 타입", party.get("otherPartyType"))
        _append_labeled_value(details, "시작 시간", party.get("startTime"))
        _append_labeled_value(details, "종료 시간", party.get("endTime"))
        _append_labeled_value(details, "운영 요일", _join_values(_clean_list(party.get("weeklyDays"))))
        _append_labeled_value(details, "장소", party.get("place"))
        _append_labeled_value(details, "파티 분위기", _join_values(_clean_list(party.get("moods"))))

        if isinstance(party.get("isExternalGuestAllowed"), bool):
            if party["isExternalGuestAllowed"]:
                details.append("외부인 파티 참여가 가능합니다")
            else:
                details.append("외부인 파티 참여는 불가능합니다")

        if party.get("guestFee") is not None:
            _append_labeled_value(details, "숙박객 파티 참가비", _format_price(party.get("guestFee")))
        if party.get("externalGuestFee") is not None:
            _append_labeled_value(details, "외부인 파티 참가비", _format_price(party.get("externalGuestFee")))

        _append_labeled_value(details, "파티 안내", party.get("information"))

        if details:
            party_sentences.append("파티 정보: " + ", ".join(details) + ".")

    if party_sentences:
        parts.append("\n".join(party_sentences))
    else:
        parts.append("등록된 파티 정보는 없습니다.")


def _append_owner_message(parts: list[str], guesthouse: dict) -> None:
    owner_message = guesthouse.get("ownerMessage")
    if _has_value(owner_message):
        parts.append(f"사장님 메시지: {owner_message}")


def _append_review_summary(parts: list[str], guesthouse: dict) -> None:
    review_count = guesthouse.get("reviewCount")
    average_rating = guesthouse.get("averageRating")
    if isinstance(review_count, int) and review_count > 0 and isinstance(average_rating, (int, float)):
        parts.append(f"이용자 리뷰는 {review_count}개이고 평균 평점은 5점 만점에 {average_rating}점입니다.")


def _append_labeled_value(details: list[str], label: str, value: Any) -> None:
    if _has_value(value):
        details.append(f"{label}: {value}")


def _clean_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if _has_value(item)]


def _join_values(values: list[str]) -> str:
    return ", ".join(values)


def _format_head_count(value: Any) -> str | None:
    if not _has_value(value):
        return None
    return f"{value}명"


def _format_price(value: Any) -> str | None:
    if not _has_value(value):
        return None
    return f"{value}원"


def _has_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return bool(value)
    return True
