# Geharbang RAG

## 문서

- 이 README: 실행·검색·동기화·배포의 기준
- [서비스 안내 원문](data/service_guide/): 챗봇이 실제 답변 근거로 사용하는 사용자 안내
- [대화 원칙](docs/CHATBOT_PERSONA.md), [제주 관광 PDF 운영](docs/jeju-travel-rag.md)
- [남은 작업](docs/ROADMAP.md)

서비스 기능을 변경하면 안내 원문과 last_verified를 확인하고 `python rebuild_index.py --domain service-guide`로 운영 인덱스도 갱신한다.
archive의 과거 계획은 서비스 가이드 색인에 포함하지 않는다.

운영 컨테이너에서 별도 프로세스로 인덱스를 전체 재구축하면 실행 중 API가 이전 Chroma 세그먼트를 참조할 수 있다.
재구축 완료 후 `docker compose -p geharbang-rag -f docker-compose.prod.yml restart rag-ai`를 실행하고 `/ready`뿐 아니라 실제 서비스 안내 질문까지 확인한다.

게하르방의 AI 채팅 프로젝트입니다. 현재 공통 라우터가 질문을 게스트하우스,
스텝 공고, 제주 관광, 게하르방 이용 안내로 분류합니다. 실제 RAG 답변은 우선
게스트하우스와 스텝 공고는 백엔드 DB의 활성 데이터에 연결되어 있고,
제주 관광은 비공개 PDF 자료, 게하르방 이용 안내는 검증된 Markdown 문서 기반
RAG에 연결되어 있습니다.

## 설치

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`.env.example`을 참고해 `.env`에 Gemini API 키, 백엔드 주소와 `AI_DATA_KEY`를
설정합니다. 백엔드에도 동일한 `AI_DATA_KEY` 환경 변수가 필요합니다.

## 실행

```bash
python rebuild_index.py --domain all
python main.py
```

## HTTP API

```bash
.venv/bin/uvicorn src.api.main:app --host 0.0.0.0 --port 8001
```

- `GET /health`: Gemini 및 인덱스 준비 상태
- `GET /ready`: 운영 트래픽을 받을 준비가 되었는지 확인 (미준비 시 503)
- `POST /chat`: 질문 전송
- `POST /chat/image`: 이미지와 질문 전송 (`multipart/form-data`, 이미지 최대 5MB)
- `DELETE /chat/{sessionId}`: 대화 상태 초기화

`POST /chat`의 `context`는 Spring 백엔드가 로그인 사용자의 대화 문맥을
영구 저장하고 복원할 때 사용하는 내부 필드입니다. 로그인 텍스트·이미지 질문은 `stateless=true`와
`X-AI-Data-Key`를 함께 전달합니다. 이 모드는 DB 문맥만 사용하고 메모리 세션을 읽거나 저장하지 않습니다.
키가 없거나 다르면 401로 거절합니다. 익명 질문은 기존 메모리 세션을 사용하며 로그인 문맥과 섞이지 않습니다.
로그인 대화는 컨테이너가 재시작되어도 백엔드가 마지막 `context`를 다시 전달하므로
짧은 후속 질문의 추천 대상을 이어갈 수 있습니다. 익명 메모리 세션은 30분 미사용 시 정리됩니다.

이 변경을 처음 배포할 때는 AI를 먼저 갱신하고 백엔드를 배포한 뒤 AI 컨테이너를 한 번 더
재시작해 이전 버전이 남긴 로그인 메모리 세션을 비웁니다. 영구 벡터 인덱스는 유지합니다.

후속 질문에서 이전 스텝 공고가 비활성화·삭제되어 백엔드가 404를 반환하면 정상 200 응답으로
현재 모집 정보를 확인할 수 없다고 안내하고 해당 공고 문맥을 제거합니다. 같은 질문을 반복해도
다른 공고로 조용히 바꿔 답하지 않습니다. 인증 오류나 백엔드 5xx는 공고 종료로 취급하지 않습니다.

이미지 채팅은 `message`, 선택 `sessionId`, 선택 `context`, `image` part를 받습니다.
JPEG, PNG, WebP, HEIC/HEIF만 허용하며 요청 MIME과 실제 파일 시그니처가
일치해야 합니다. 이미지는 Gemini로 먼저 설명한 뒤 기존 도메인 분류와 RAG 검색에
결합하며, 장소를 확실히 식별할 근거가 없으면 특정 장소명을 추측하지 않습니다.

요청 예시:

```json
{
  "message": "애월에서 한 달 일할 스텝 공고 추천해줘",
  "sessionId": null,
  "context": null
}
```

스텝 공고만 갱신하려면 다음 명령을 사용합니다.

```bash
python rebuild_index.py --domain staff-steps
```

서비스 안내 문서만 갱신하려면 다음 명령을 사용합니다.

```bash
python rebuild_index.py --domain service-guide
```

제주 여행 PDF만 추출·OCR·색인하려면 다음 명령을 사용합니다. PDF 원본과 추출
캐시, 벡터 인덱스는 Git에 포함되지 않습니다. 상세한 로컬·운영 서버 설정은
[`docs/jeju-travel-rag.md`](docs/jeju-travel-rag.md)를 참고합니다.

```bash
python rebuild_index.py --domain jeju-travel
```

## DB 실시간 동기화

### 통합 검색 흐름

질문 분석기가 명확한 지역·가격·객실·편의시설·파티 조건과 분위기 검색 문장을 분리합니다.
조건 필터는 JSON 샘플 대신 최신 백엔드 DB 데이터에 적용하며, 기존 명시적 평점 조건도 유지합니다.
질문 분석 호출이 실패하면 기존 규칙으로 가격·지역 등의 조건을 추출하고 원문으로 의미 검색을 수행합니다.
조용한·감성적인 분위기는 강제 태그 필터로 사용하지 않습니다.

벡터 인덱스에는 정형 가격·주소 조건을 제외한 의미 검색 문서를 저장하지만, 최종 답변과 대화 문맥에는
최신 DB 기반 전체 문서를 사용합니다. 전체 재구축, 단건 upsert, 주기적 정합성 복구가 동일한 문서를 사용합니다.
통합 버전 운영 적용 시 `python rebuild_index.py --domain guesthouses`로 기존 숙소 인덱스를 다시 구축하는 것을 권장합니다.
개발용 `data/guesthouses.json`은 운영 추천 데이터 원본으로 사용하지 않습니다.

백엔드에서 활성 게스트하우스나 스텝 공고가 등록·수정·활성화되면 트랜잭션
커밋 후 AI 내부 API가 해당 문서 하나만 upsert합니다. 비활성화·삭제 시에는 해당
문서를 인덱스에서 제거합니다. 백엔드와 AI 서버의 `AI_DATA_KEY`는 같아야 하며,
백엔드의 `GEHARBANG_AI_BASE_URL`은 이 FastAPI 서버를 가리켜야 합니다.

전달은 사용자 요청과 분리된 비동기 작업으로 실행되고 일시적 실패 시 최대 3번
재시도합니다. 전체 `rebuild_index.py` 명령은 초기 구축과 정합성 복구용으로
계속 사용할 수 있습니다. 또한 AI 서버는 기본 6시간마다 운영 DB와 동적 인덱스를
대조해 누락·변경·삭제 문서를 자동 복구합니다. 주기는
`INDEX_RECONCILE_INTERVAL_SECONDS`로 조정할 수 있습니다.

채팅 답변에서는 Chroma가 추천 후보 ID만 선정합니다. 지역·가격·객실·파티처럼
정확해야 하는 조건은 최신 백엔드 DB 응답으로 먼저 필터링하고, 최종 후보의 주소·
가격·운영 정보도 최신 DB 문서로 다시 교체한 뒤 Gemini가 설명합니다. 따라서 인덱스
갱신이 잠시 늦더라도 오래된 상세 정보를 그대로 답변하지 않습니다.

## 운영 배포

운영 환경에서는 AI 포트를 인터넷에 직접 공개하지 않습니다. 앱은 기존 HTTPS
주소인 `https://geharbang.org/api/v1/ai/chat`을 호출하고, Spring 백엔드가 같은
Docker `guesthouse` 네트워크의 `http://geharbang-rag-ai:8001`로 요청을 전달합니다.
내부 색인 동기화 API도 이 네트워크 안에서만 사용합니다.

운영 서버에서 필요한 값은 다음과 같습니다.

- RAG 컨테이너: `GEMINI_API_KEY`, `AI_DATA_KEY`
- Spring 백엔드: `AI_DATA_KEY`를 RAG와 동일하게 설정
- Spring 백엔드: `GEHARBANG_AI_BASE_URL=http://geharbang-rag-ai:8001`

AI 저장소의 GitHub Actions secrets에도 `GEMINI_API_KEY`와 `AI_DATA_KEY`를
등록해야 합니다. `rag` 브랜치가 배포되면 Docker 이미지를 만들고, 영구 볼륨을
사용해 Chroma DB와 Hugging Face 모델 캐시를 유지하며, 운영 DB 기준으로 최초
인덱스를 구축합니다. BGE-M3 모델을 한 프로세스에서 공유하므로 Uvicorn worker는
1개로 고정합니다.

### 공개 채팅 요청 제한

분류·조건 분석은 10초 단일 시도이며 실패하면 규칙 기반 처리를 사용합니다.
답변 생성은 총 25초 예산 안에서 호출당 최대 12초, 최대 2회만 시도합니다. 408·5xx·네트워크 오류에만 짧은 jitter 대기 후 재시도하며
400·401·403·429는 즉시 재시도하지 않습니다. 429를 반복 호출해 할당량 문제를 악화시키지 않습니다. SDK 내부 재시도는 꺼 두어 중복 재시도를 방지합니다.
숙소·스텝 추천의 일시 오류가 계속되면 최신 DB에서 이미 선택한 후보 이름·공고 제목만 안내하고, AI 설명을 완성하지 못했음을 표시합니다.
인증·설정 오류와 빈 응답은 정상 추천으로 숨기지 않습니다. 이미지 해석은 기존 15초 단일 시도입니다.
오류 로그에는 종류·상태 코드·시도 횟수·소요 시간만 남기고 키·프롬프트·대화 내용은 기록하지 않습니다.
조건 분석 실패 시 숫자·지역 조건은 규칙 기반으로 복구합니다. 추론 잠금을 5초 안에 얻지 못하면
503과 `Retry-After: 5`를 반환합니다. 본문의 `detail.code`는 `AI_BUSY`,
`detail.retryAfterSeconds`는 5입니다. 이 경우 추론과 세션 저장은 시작하지 않았습니다.
이미지 API는 파일 읽기·분석·추론 대기를 작업 스레드에서 실행해 이벤트 루프를 막지 않습니다.
공유 모델 추론은 여전히 한 번에 한 요청만 실행합니다. 25초 이상 걸리는 채팅은 스택 진단 로그를 남깁니다.

Gemini 비용 악용을 막기 위해 운영 Nginx의 `http` 블록에 IP별 요청 영역과
초과 상태 코드를 설정합니다.

```nginx
limit_req_zone $binary_remote_addr zone=ai_chat_per_ip:10m rate=12r/m;
limit_req_status 429;
```

`geharbang.org`의 `server` 블록에서는 텍스트와 이미지 AI 채팅 경로에만 순간
6회까지 허용합니다. 이미지 본문은 애플리케이션 제한보다 약간 큰 6MB까지만
Nginx에서 받습니다.

```nginx
location ~ ^/api/v1/ai/chat(?:/image)?$ {
    limit_req zone=ai_chat_per_ip burst=6 nodelay;
    client_max_body_size 6m;
    proxy_pass http://api;
    proxy_connect_timeout 5s;
    proxy_read_timeout 100s;
}
```

운영 서버에서 수동으로 확인하려면 다음 명령을 사용합니다.

```bash
docker compose -p geharbang-rag -f docker-compose.prod.yml ps
curl http://127.0.0.1:8001/ready
```

## 테스트

전체 테스트는 외부 Gemini 호출 없이 실행할 수 있습니다. 개발 환경에 `pytest`를
설치한 뒤 실행합니다.

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest -q
```

현재 전체 스위트에는 라우터, 최신 DB 기반 추천, 인덱스 정합성 복구, 문맥
직렬화와 이미지 multipart 검증이 포함됩니다.
