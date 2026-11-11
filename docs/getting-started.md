# 실행 가이드

## 환경

Python 3.12와 uv를 사용합니다. 프로젝트마다 `pyproject.toml`이 있으며 폴더를 옮긴 뒤 `uv sync`를 실행합니다. 저장소 루트는 프로젝트 안내용으로, 통합 실행 앱은 없습니다.

LLM 프로젝트 폴더에 로컬 `.env` 파일을 직접 만들고 `OPENAI_API_KEY`를 설정합니다. 환경 파일은 Git에 올리지 않습니다. 예제 명령은 각 프로젝트 폴더에서 실행합니다.

| 폴더 | 시작 명령 | 준비할 항목 |
| --- | --- | --- |
| faq-rag | `uv run python app.py "인덱스는 어떻게 보관하나요?"` | API 키 |
| etf-assistant | `uv run python create_sample_db.py`, `uv run python app.py` | API 키, 샘플 DB |
| approval-agent | `uv run uvicorn app:app --host 127.0.0.1 --port 8000` | API 키 |
| legal-graph-rag | `$env:PYTHONPATH="src"; uv run python demo.py` | 없음 |
| document-parsing | `$env:PYTHONPATH="python"; uv run python -m unstructured_dev.model_selection --profile slim` | 기본 선택 확인에는 없음 |

## 데이터와 비용

FAQ는 `examples/*.md`, 승인 에이전트는 합성 공고 JSON, ETF는 생성한 샘플 SQLite DB를 사용합니다. 실제 데이터를 쓰려면 공개 가능한 자료만 별도 로컬 경로에서 관리하세요. 임베딩 생성과 답변 생성은 외부 모델 API를 호출합니다. FAQ는 실행마다 인메모리 인덱스를 다시 만듭니다.

## 설치 문제를 볼 때

프로젝트 폴더에서 실행 중인지, Python이 3.12인지, 환경 변수가 설정됐는지 먼저 확인합니다. 문서 처리의 OCR 실행에는 Python 패키지 외에도 OCR 런타임과 시스템 의존성이 필요합니다. 기본 지표 테스트 성공은 OCR 모델 설치 성공을 의미하지 않습니다.
