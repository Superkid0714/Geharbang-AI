import json

from src.guesthouses.retrieval_pipeline import retrieve_guesthouse_candidates
from src.guesthouses.vector_store import (
    DEFAULT_PERSIST_DIRECTORY,
    MODEL_NAME,
    has_vector_store_documents,
    search_guesthouses,
)


MISSING_VECTOR_DB_MESSAGE = "벡터 DB가 구축되어 있지 않습니다. python rebuild_index.py를 먼저 실행해 주세요."
DEFAULT_TOP_K = 5
SNIPPET_LENGTH = 500


def main() -> None:
    """Run development test loops for guesthouse retrieval."""
    if not _is_vector_store_ready():
        print(MISSING_VECTOR_DB_MESSAGE)
        return

    while True:
        print()
        print("제주 게스트하우스 검색 테스트")
        print(f"- 임베딩 모델: {MODEL_NAME}")
        print(f"- 벡터 DB 위치: {DEFAULT_PERSIST_DIRECTORY}")
        print("1. Dense 임베딩 검색 테스트")
        print("2. 추천 후보 검색 파이프라인 테스트")
        print("exit. 종료")

        menu = input("메뉴 선택: ").strip().casefold()
        if menu == "exit":
            print("테스트를 종료합니다.")
            return
        if menu == "1":
            _run_dense_search_test_loop()
        elif menu == "2":
            _run_candidate_pipeline_test_loop()
        else:
            print("메뉴를 다시 선택해 주세요.")


def _run_dense_search_test_loop() -> None:
    print()
    print("Dense 임베딩 검색 테스트를 시작합니다.")
    print(f"- 기본 출력 개수: top {DEFAULT_TOP_K}")
    print("질문을 입력하면 LLM 답변 없이 Chroma 검색 결과만 보여줍니다.")
    print("종료하려면 exit를 입력하세요.")

    while True:
        query = input("질문: ").strip()
        if query.casefold() == "exit":
            return
        if not query:
            print("질문을 입력해 주세요.")
            continue

        try:
            results = search_guesthouses(query, top_k=DEFAULT_TOP_K)
        except (ValueError, RuntimeError, ImportError) as error:
            print(error)
            continue

        _print_search_results(query, results)


def _run_candidate_pipeline_test_loop() -> None:
    print()
    print("추천 후보 검색 파이프라인 테스트를 시작합니다.")
    print("입력되는 모든 질문은 게스트하우스 추천 질문이라고 가정합니다.")
    print("intent 분류와 최종 Gemini 추천 답변은 실행하지 않습니다.")
    print("종료하려면 exit를 입력하세요.")

    while True:
        query = input("질문: ").strip()
        if query.casefold() == "exit":
            return
        if not query:
            print("질문을 입력해 주세요.")
            continue

        try:
            result = retrieve_guesthouse_candidates(query, top_k=DEFAULT_TOP_K)
        except (ValueError, RuntimeError, ImportError) as error:
            print(error)
            continue

        _print_pipeline_result(result)


def _is_vector_store_ready() -> bool:
    try:
        return has_vector_store_documents()
    except ImportError:
        return False


def _print_search_results(query: str, results: list[dict]) -> None:
    if not results:
        print("검색 결과가 없습니다.")
        return

    print()
    print(f'검색어: "{query}"')
    print("distance는 낮을수록 더 가깝게 검색된 결과입니다.")

    for rank, result in enumerate(results, start=1):
        guesthouse_id = result.get("guestHouseId", "")
        guesthouse_name = result.get("guestHouseName", "이름 없음")
        distance = result.get("distance")
        content = _make_snippet(str(result.get("content", "")))

        print()
        print(f"[{rank}] {guesthouse_name} (id: {guesthouse_id}, distance: {_format_distance(distance)})")
        print(content)

    print()


def _print_pipeline_result(result: dict) -> None:
    print()
    print("[원본 질문]")
    print(result["originalQuery"])

    print()
    print("[추출된 hardConditions]")
    print(json.dumps(result["hardConditions"], ensure_ascii=False, indent=2))

    print()
    print("[생성된 semanticQuery]")
    semantic_query = result["semanticQuery"]
    print(semantic_query if semantic_query else "(빈 문자열)")

    print()
    print("[필터 전 후보 수]")
    print(result["candidateCountBeforeFilter"])

    print()
    print("[필터 후 후보 수]")
    print(result["candidateCountAfterFilter"])

    print()
    print("[필터 통과 후보]")
    filtered_candidates = result["filteredCandidates"]
    if not filtered_candidates:
        print("필터를 통과한 후보가 없습니다.")
    for index, candidate in enumerate(filtered_candidates, start=1):
        print(f"{index}. {candidate.get('guestHouseName')} (id: {candidate.get('guestHouseId')})")
        print(f"   matchedRooms: {_format_matched_rooms(candidate.get('matchedRooms', []))}")
        print(f"   matchedParties: {_format_matched_parties(candidate.get('matchedParties', []))}")
        print(f"   filterNotes: {candidate.get('filterNotes', [])}")

    print()
    print("[Dense 검색 결과]")
    if not semantic_query:
        print("semanticQuery가 없어 Dense 검색을 실행하지 않았습니다.")
        print()
        return

    ranked_results = result["rankedResults"]
    if not ranked_results:
        print("Dense 검색 결과가 없습니다.")
        print()
        return

    for rank, ranked_result in enumerate(ranked_results, start=1):
        print(f"{rank}. {ranked_result.get('guestHouseName')} (id: {ranked_result.get('guestHouseId')})")
        print(f"   distance: {_format_distance(ranked_result.get('distance'))}")
        print(f"   semantic document 미리보기: {_make_snippet(str(ranked_result.get('content', '')))}")
    print()


def _format_matched_rooms(rooms: list[dict]) -> str:
    if not rooms:
        return "[]"

    summaries = []
    for room in rooms:
        summaries.append(
            {
                "name": room.get("name"),
                "type": room.get("type"),
                "headCount": room.get("headCount"),
                "pricePerNight": room.get("pricePerNight"),
            }
        )
    return json.dumps(summaries, ensure_ascii=False)


def _format_matched_parties(parties: list[dict]) -> str:
    if not parties:
        return "[]"

    summaries = []
    for party in parties:
        summaries.append(
            {
                "type": party.get("type"),
                "otherPartyType": party.get("otherPartyType"),
                "isExternalGuestAllowed": party.get("isExternalGuestAllowed"),
                "guestFee": party.get("guestFee"),
                "externalGuestFee": party.get("externalGuestFee"),
                "moods": party.get("moods", []),
            }
        )
    return json.dumps(summaries, ensure_ascii=False)


def _format_distance(distance: object) -> str:
    if isinstance(distance, (float, int)):
        return f"{distance:.4f}"
    return "unknown"


def _make_snippet(content: str) -> str:
    normalized_content = " ".join(content.split())
    if len(normalized_content) <= SNIPPET_LENGTH:
        return normalized_content
    return normalized_content[:SNIPPET_LENGTH].rstrip() + "..."


if __name__ == "__main__":
    main()
