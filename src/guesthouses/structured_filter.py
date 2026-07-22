from __future__ import annotations

import copy
import re
from typing import Any


REGION_KEYWORDS = {
    "제주시": ["제주시", "제주 시내", "제주공항", "제주공항 근처", "공항 근처", "시내"],
    "애월": ["애월", "협재", "한림", "금능", "곽지", "서쪽", "제주 서쪽"],
    "서귀포시": ["서귀포", "서귀포시", "남원", "표선"],
    "중문": ["중문", "대정", "중문관광단지", "중문 관광단지"],
    "성산_구좌": ["성산", "구좌", "구좌읍", "월정리", "세화", "하도", "종달", "송당", "동쪽", "제주 동쪽"],
    "우도_기타": ["우도", "도서지역", "추자", "비양도", "기타"],
}

ADDRESS_REGION_KEYWORDS = {
    "애월": ["애월", "협재", "한림", "금능", "곽지", "서쪽", "제주 서쪽"],
    "성산_구좌": ["성산", "구좌", "구좌읍", "월정리", "세화", "하도", "종달", "송당", "동쪽", "제주 동쪽"],
    "우도_기타": ["우도", "도서지역", "추자", "비양도", "기타"],
    "중문": ["중문", "대정", "중문관광단지", "중문 관광단지"],
    "서귀포시": ["서귀포", "서귀포시", "남원", "남원읍", "표선"],
    "제주시": ["제주시", "제주 시내", "제주공항", "제주공항 근처", "공항 근처", "시내"],
}

ALLOWED_HARD_MOODS = {
    "바닷가",
    "동물",
    "대규모파티",
    "소규모파티",
    "파티X",
    "한달살이",
}


def extract_structured_conditions(query: str) -> dict[str, Any]:
    """Legacy placeholder. New retrieval code uses query_analyzer.py instead."""
    if not isinstance(query, str) or not query.strip():
        return {}
    return {}


def filter_guesthouses(guesthouses: list[dict], hard_conditions: dict) -> list[dict]:
    """Filter original guesthouse JSON data with validated hardConditions."""
    conditions = _normalize_hard_conditions(hard_conditions)
    filtered: list[dict] = []

    for guesthouse in guesthouses:
        notes: list[str] = []

        region = conditions["region"]
        if region is not None and not _matches_region(guesthouse, region):
            continue

        required_amenities = set(conditions["amenities"])
        if required_amenities:
            guesthouse_amenities = set(_clean_list(guesthouse.get("amenities")))
            if not required_amenities.issubset(guesthouse_amenities):
                continue

        required_moods = set(conditions["moods"])
        if required_moods:
            guesthouse_moods = set(_clean_list(guesthouse.get("moods")))
            if not required_moods.issubset(guesthouse_moods):
                continue

        matched_rooms = _filter_rooms(guesthouse.get("rooms", []), conditions, notes)
        if _has_room_conditions(conditions) and not matched_rooms:
            continue

        parties = guesthouse.get("parties", []) or []
        if not isinstance(parties, list):
            parties = []

        matched_parties = _filter_parties(parties, conditions)
        if not _passes_party_conditions(parties, matched_parties, conditions):
            continue

        result = copy.deepcopy(guesthouse)
        result["matchedRooms"] = (
            matched_rooms
            if _has_room_conditions(conditions)
            else copy.deepcopy(guesthouse.get("rooms", []))
        )
        result["matchedParties"] = _select_matched_parties_for_result(parties, matched_parties, conditions)
        result["filterNotes"] = notes
        filtered.append(result)

    return filtered


def normalize_room_type(value: Any) -> str:
    text = _normalize_text(str(value or ""))
    if any(keyword in text for keyword in ["여성전용", "여성 전용", "여성", "여자"]):
        return "여성전용"
    if any(keyword in text for keyword in ["남성전용", "남성 전용", "남성", "남자"]):
        return "남성전용"
    return "기타"


def normalize_party_type(value: Any) -> str:
    text = _normalize_text(str(value or ""))
    compact = text.replace("_", "").replace(" ", "")
    if "술파티" in compact:
        return "술파티"
    if "포틀럭" in compact or "포트럭" in compact:
        return "포틀럭"
    if "디너파티" in compact or "저녁파티" in compact or "밥파티" in compact:
        return "디너_파티"
    if "클럽파티" in compact:
        return "클럽_파티"
    if any(keyword in compact for keyword in ["티타임", "차마시는모임", "불멍", "기타파티"]):
        return "기타"
    return "기타"


def _normalize_hard_conditions(value: dict | None) -> dict:
    value = value if isinstance(value, dict) else {}
    party = value.get("party") if isinstance(value.get("party"), dict) else {}

    return {
        "region": value.get("region") if isinstance(value.get("region"), str) else None,
        "maxPricePerNight": _optional_number(value.get("maxPricePerNight")),
        "roomType": value.get("roomType") if isinstance(value.get("roomType"), str) else None,
        "amenities": _clean_list(value.get("amenities")),
        "moods": _clean_allowed_moods(value.get("moods")),
        "hasParties": value.get("hasParties") if isinstance(value.get("hasParties"), bool) else None,
        "party": {
            "type": party.get("type") if isinstance(party.get("type"), str) else None,
            "isExternalGuestAllowed": (
                party.get("isExternalGuestAllowed")
                if isinstance(party.get("isExternalGuestAllowed"), bool)
                else None
            ),
            "maxGuestFee": _optional_number(party.get("maxGuestFee")),
            "maxExternalGuestFee": _optional_number(party.get("maxExternalGuestFee")),
        },
    }


def _filter_rooms(rooms: list[dict], conditions: dict, notes: list[str]) -> list[dict]:
    matched: list[dict] = []

    for room in rooms or []:
        if not isinstance(room, dict):
            continue

        room_type = conditions["roomType"]
        if room_type is not None and normalize_room_type(room.get("type")) != room_type:
            continue

        max_price = conditions["maxPricePerNight"]
        if max_price is not None:
            price = room.get("pricePerNight")
            if not isinstance(price, (int, float)) or isinstance(price, bool):
                _append_note(notes, "객실 가격 정보 확인 필요")
                continue
            if price > max_price:
                continue

        matched.append(copy.deepcopy(room))

    return matched


def _filter_parties(parties: list[dict], conditions: dict) -> list[dict]:
    matched: list[dict] = []

    for party in parties:
        if not isinstance(party, dict):
            continue
        if _party_matches(party, conditions):
            matched.append(copy.deepcopy(party))

    return matched


def _party_matches(party: dict, conditions: dict) -> bool:
    party_conditions = conditions["party"]

    party_type = party_conditions["type"]
    if party_type is not None:
        normalized_types = {
            normalize_party_type(party.get("type")),
            normalize_party_type(party.get("otherPartyType")),
        }
        if party_type not in normalized_types:
            return False

    is_external_guest_allowed = party_conditions["isExternalGuestAllowed"]
    if is_external_guest_allowed is not None and party.get("isExternalGuestAllowed") is not is_external_guest_allowed:
        return False

    max_guest_fee = party_conditions["maxGuestFee"]
    if max_guest_fee is not None:
        guest_fee = party.get("guestFee")
        if not isinstance(guest_fee, (int, float)) or isinstance(guest_fee, bool):
            return False
        if guest_fee > max_guest_fee:
            return False

    max_external_guest_fee = party_conditions["maxExternalGuestFee"]
    if max_external_guest_fee is not None:
        if party.get("isExternalGuestAllowed") is not True:
            return False
        external_fee = party.get("externalGuestFee")
        if not isinstance(external_fee, (int, float)) or isinstance(external_fee, bool):
            return False
        if external_fee > max_external_guest_fee:
            return False

    return True


def _passes_party_conditions(parties: list[dict], matched_parties: list[dict], conditions: dict) -> bool:
    has_parties = conditions["hasParties"]
    has_detail_conditions = _has_party_detail_conditions(conditions)

    if has_parties is False:
        return not parties and not has_detail_conditions

    if has_parties is True and not parties:
        return False

    if has_detail_conditions:
        return bool(matched_parties)

    return True


def _select_matched_parties_for_result(
    parties: list[dict],
    matched_parties: list[dict],
    conditions: dict,
) -> list[dict]:
    if conditions["hasParties"] is False:
        return []
    if _has_party_detail_conditions(conditions):
        return matched_parties
    if conditions["hasParties"] is True:
        return copy.deepcopy(parties)
    return copy.deepcopy(parties)


def _has_room_conditions(conditions: dict) -> bool:
    return conditions["roomType"] is not None or conditions["maxPricePerNight"] is not None


def _has_party_detail_conditions(conditions: dict) -> bool:
    party = conditions["party"]
    return any(
        party[key] is not None
        for key in ["type", "isExternalGuestAllowed", "maxGuestFee", "maxExternalGuestFee"]
    )


def _matches_region(guesthouse: dict, expected_region: str) -> bool:
    region_candidates = {
        guesthouse.get("region"),
        _infer_region_from_location(guesthouse.get("location", {})),
    }
    normalized_candidates = {_normalize_region(region) for region in region_candidates if region}
    return expected_region in normalized_candidates


def _infer_region_from_location(location: dict) -> str | None:
    if not isinstance(location, dict):
        return None
    address_text = _normalize_text(
        " ".join(
            str(location.get(field, ""))
            for field in ["roadNameAddress", "lotNumberAddress"]
        )
    )
    return _find_by_keywords(address_text, ADDRESS_REGION_KEYWORDS)


def _normalize_region(value: Any) -> str:
    text = _normalize_text(str(value or ""))
    if text in ["제주시", "제주"]:
        return "제주시"
    if text in ["애월", "애월·협재", "애월_협재"]:
        return "애월"
    if text in ["서귀포", "서귀포시"]:
        return "서귀포시"
    if text in ["중문"]:
        return "중문"
    if text in ["성산·우도", "성산·구좌", "성산_구좌"]:
        return "성산_구좌"
    if text in ["우도", "우도·기타", "우도_기타", "기타"]:
        return "우도_기타"
    inferred = _find_by_keywords(text, REGION_KEYWORDS)
    return inferred or "우도_기타"


def _find_by_keywords(query: str, mapping: dict[str, list[str]]) -> str | None:
    for standard_value, keywords in mapping.items():
        if any(_normalize_text(keyword) in query for keyword in keywords):
            return standard_value
    return None


def _optional_number(value: Any) -> int | float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    return None


def _clean_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned


def _clean_allowed_moods(value: Any) -> list[str]:
    moods: list[str] = []
    for mood in _clean_list(value):
        normalized_mood = mood.replace("*", "_")
        if normalized_mood in ALLOWED_HARD_MOODS and normalized_mood not in moods:
            moods.append(normalized_mood)
    return moods


def _append_note(notes: list[str], note: str) -> None:
    if note not in notes:
        notes.append(note)


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()
