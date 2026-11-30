import copy
from unittest.mock import patch

from src.guesthouses.query_analyzer import analyze_recommendation_query
from src.guesthouses.structured_filter import filter_guesthouses
from src.guesthouses.document_builder import build_guesthouse_document
from src.guesthouses.recommender import answer_guesthouse_chat
from src.guesthouses.vector_store import upsert_guesthouse_document, synchronize_guesthouse_documents
from test_guesthouse_recommendation import GUESTHOUSE


def test_offline_analysis_preserves_price_but_not_soft_mood_constraints():
    with patch("src.guesthouses.query_analyzer._generate_gemini_analysis", side_effect=RuntimeError):
        result = analyze_recommendation_query("제주시 조용한 1박 3만원 이하 게하 추천")
    assert result["hardConditions"]["region"] == "제주시"
    assert result["hardConditions"]["maxPricePerNight"] == 30000
    assert "조용한" not in result["hardConditions"]["moods"]
    assert result["hardConditions"]["hasParties"] is None


def test_nested_party_condition_excludes_expensive_parties():
    house = copy.deepcopy(GUESTHOUSE)
    house["parties"] = [{"type": "디너_파티", "guestFee": 40000}]
    assert filter_guesthouses([house], {"party": {"maxGuestFee": 30000}}) == []
    assert len(filter_guesthouses([house], {"party": {"maxGuestFee": 50000}})) == 1


def test_current_backend_amenity_aliases_match_analysis_schema():
    assert len(filter_guesthouses([GUESTHOUSE], {"amenities": ["와이파이"]})) == 1


def test_semantic_document_retains_full_factual_document_for_answers():
    doc = build_guesthouse_document(GUESTHOUSE)
    assert "semanticContent" in doc
    assert "최신로" in doc["content"]
    assert "최신로" not in doc["semanticContent"]


def test_recommender_uses_semantic_query_and_fresh_backend_facts():
    analysis = {"hardConditions": {"region": "제주시"}, "semanticQuery": "차분한 휴식"}
    with patch("src.guesthouses.recommender.analyze_recommendation_query", return_value=analysis), \
         patch("src.guesthouses.recommender.load_guesthouses_from_backend", return_value=[GUESTHOUSE]), \
         patch("src.guesthouses.recommender.search_guesthouses", return_value=[{"guestHouseId": 1, "content": "stale"}]) as search, \
         patch("src.guesthouses.recommender._generate_gemini_answer", side_effect=lambda prompt: prompt):
        answer, result = answer_guesthouse_chat("제주시 조용한 게하 추천해줘")
    assert search.call_args.args == ("차분한 휴식",)
    assert "제주시 최신로 1" in answer
    assert result["guestHouseId"] == 1


def test_live_upsert_embeds_the_same_semantic_content_as_rebuild():
    doc = build_guesthouse_document(GUESTHOUSE)
    with patch("src.guesthouses.vector_store._get_collection") as collection, \
         patch("src.guesthouses.vector_store._embed_texts", return_value=[[1.0]]) as embed:
        upsert_guesthouse_document(doc)
    embed.assert_called_once_with([doc["semanticContent"]])
    assert collection.return_value.upsert.call_args.kwargs["documents"] == [doc["semanticContent"]]


def test_reconciliation_migrates_old_full_text_index_to_semantic_documents():
    doc = build_guesthouse_document(GUESTHOUSE)
    with patch("src.guesthouses.vector_store._get_collection") as collection, \
         patch("src.guesthouses.vector_store.build_vector_store") as build:
        collection.return_value.get.return_value = {"ids": ["guesthouse-1"], "documents": [doc["content"]]}
        result = synchronize_guesthouse_documents([doc])
    assert result["upserted"] == 1
    build.assert_called_once()
