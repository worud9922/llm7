# llm7

LLM을 애플리케이션에 연결하면서 살펴본 검색, 구조화된 출력, 상태 관리, 문서 처리 실험을 모았습니다. 작은 예제로 동작을 확인하고, 프로젝트마다 구현 범위와 다음에 확인할 질문을 기록합니다.

## Projects

| 프로젝트 | 다루는 문제 | 핵심 키워드 | 실행 형태 |
| --- | --- | --- | --- |
| [FAQ RAG](projects/faq-rag/) | 로컬 노트에서 근거를 찾아 답변하기 | Chunking · Embedding · Retrieval · Citation | CLI |
| [ETF Assistant](projects/etf-assistant/) | 자연어 조건을 SQL과 구조화된 결과로 연결하기 | Text-to-SQL · Pydantic · LangGraph · MCP | Gradio / stdio |
| [Approval Agent](projects/approval-agent/) | 생성한 답변을 검토하고 피드백으로 수정하기 | Subgraph · State · Checkpoint · HITL | FastAPI |
| [Legal Graph RAG](projects/legal-graph-rag/) | 조문 참조와 개정 이력을 그래프로 다루기 | Entity · Reference · Version Diff · Neo4j | Python module |
| [Document Parsing](projects/document-parsing/) | OCR과 레이아웃 결과를 같은 기준으로 비교하기 | OCR · Layout · CER/WER · IoU/F1 | CLI / Python module |

## 살펴본 흐름

문서 분할과 검색 → 근거가 있는 답변 → 검색/생성 품질 구분 → 도구와 상태 그래프 → 승인과 피드백 → 문서 구조와 그래프 관계.

- [학습 메모](docs/study-notes.md): 프로젝트를 연결하며 정리한 개념과 설계 판단
- [실행 가이드](docs/getting-started.md): 환경 구성과 프로젝트별 진입점
- [검증 범위](docs/verification.md): 로컬에서 확인한 내용과 외부 연동의 한계

## 빠르게 살펴보기

Python 3.12를 기준으로 프로젝트별 환경을 사용합니다. 하나의 거대한 환경 대신 각 폴더의 의존성을 따로 설치합니다.

```powershell
# 외부 서비스 없이 조문 참조와 버전 차이 확인
cd projects/legal-graph-rag
uv sync --group dev
$env:PYTHONPATH = "src"
uv run python demo.py
uv run pytest -q
```

LLM을 사용하는 프로젝트는 각 README에 설명한 환경 변수를 설정합니다. API 호출 시 비용이 발생할 수 있습니다. 예제 데이터는 동작 확인을 위한 합성 데이터이며, 성능 수치나 실제 서비스 운영 결과를 의미하지 않습니다.

## 저장소 운영

실제 키는 각 프로젝트의 `.env`에만 저장합니다. 공개 버전에는 코드, 직접 작성한 문서, 합성 예제만 포함합니다. 실행 중 생성하는 DB·벡터 인덱스·모델 파일·로그는 Git에서 제외합니다.

프로젝트는 실험용 상태입니다. 검색 결과의 관련성, 생성 답변의 정확성, 외부 모델·패키지 호환성은 사용하는 데이터와 환경에서 별도로 확인해야 합니다.

문서 처리 프로젝트의 기존 라이선스와 외부 구성요소 고지는 해당 폴더에 보존했습니다.
