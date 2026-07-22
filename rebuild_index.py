import argparse

from src.guesthouses.data_loader import load_guesthouses
from src.guesthouses.document_builder import build_guesthouse_semantic_documents
from src.guesthouses.vector_store import DEFAULT_PERSIST_DIRECTORY, build_vector_store


def main() -> None:
    """Rebuild the guesthouse Chroma vector index from semantic documents."""
    args = _parse_args()

    print("guesthouses.json 로드 및 검증 중...")
    guesthouses = load_guesthouses()
    print(f"게스트하우스 개수: {len(guesthouses)}")

    print("Dense 의미 검색용 문서 생성 중...")
    documents = build_guesthouse_semantic_documents(guesthouses, debug=args.debug)
    print(f"의미 검색용 문서 개수: {len(documents)}")

    print("기존 Chroma 컬렉션 초기화 및 Dense 임베딩 저장 중...")
    build_vector_store(documents=documents, reset=True)

    print(f"벡터 DB 재구축이 완료되었습니다. 저장 위치: {DEFAULT_PERSIST_DIRECTORY}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild guesthouse semantic vector index.")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="print semantic documents and rule-based sanitization logs",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
