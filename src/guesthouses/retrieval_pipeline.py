from __future__ import annotations

from src.guesthouses.data_loader import load_guesthouses_from_backend
from src.guesthouses.query_analyzer import analyze_recommendation_query
from src.guesthouses.structured_filter import filter_guesthouses
from src.guesthouses.vector_store import DEFAULT_PERSIST_DIRECTORY, search_guesthouses


def retrieve_guesthouse_candidates(
    query: str,
    top_k: int = 5,
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY,
) -> dict:
    """Analyze a recommendation query, filter JSON candidates, then dense-rank them."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    original_query = query.strip()
    guesthouses = load_guesthouses_from_backend()
    analysis = analyze_recommendation_query(original_query)
    hard_conditions = analysis["hardConditions"]
    semantic_query = analysis["semanticQuery"].strip()

    filtered_candidates = filter_guesthouses(guesthouses, hard_conditions)
    candidate_ids = [
        candidate["guestHouseId"]
        for candidate in filtered_candidates
        if isinstance(candidate.get("guestHouseId"), int)
    ]

    ranked_results = []
    if filtered_candidates and semantic_query:
        ranked_results = search_guesthouses(
            semantic_query,
            top_k=top_k,
            candidate_ids=candidate_ids,
            persist_directory=persist_directory,
        )

    return {
        "originalQuery": original_query,
        "hardConditions": hard_conditions,
        "semanticQuery": semantic_query,
        "candidateCountBeforeFilter": len(guesthouses),
        "candidateCountAfterFilter": len(filtered_candidates),
        "filteredCandidates": [_summarize_filtered_candidate(candidate) for candidate in filtered_candidates],
        "rankedResults": ranked_results,
    }


def _summarize_filtered_candidate(candidate: dict) -> dict:
    return {
        "guestHouseId": candidate.get("guestHouseId"),
        "guestHouseName": candidate.get("guestHouseName"),
        "matchedRooms": candidate.get("matchedRooms", []),
        "matchedParties": candidate.get("matchedParties", []),
        "filterNotes": candidate.get("filterNotes", []),
    }
