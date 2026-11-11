# ETF Assistant

자연어 조건을 구조화한 뒤 SQL 조회와 설명 생성으로 연결하는 LangGraph 실험입니다. 로컬 Gradio 앱과 ETF 조회용 MCP 서버를 함께 둡니다.

## 흐름

조건 추출 → SQL 생성 → 읽기 전용 SQLite 조회 → 후보 순위 → Pydantic 설명 → Markdown.

`app.py`는 흐름과 UI, `database.py`는 읽기 전용 연결, `create_sample_db.py`는 합성 DB 생성, `mcp_server.py`는 검색과 상위 수익률 조회 도구입니다. MCP 서버는 Gradio 그래프와 별도로 실행합니다.

## 실행

```powershell
uv sync
# 로컬 .env 파일을 직접 생성합니다 (Git 제외)
# .env에 OPENAI_API_KEY 설정
uv run python create_sample_db.py
uv run python app.py
# 선택: stdio MCP 서버
uv run python mcp_server.py
```

샘플 DB 생성기는 기존 파일을 덮어쓰지 않습니다. 앱의 기본 주소는 127.0.0.1:7860입니다. DB 경로를 바꾸려면 ETF_DB_PATH를 지정합니다.

## 살펴본 개념

Pydantic으로 출력 구조를 제한하고, 사용자 조건·SQL·후보·설명을 서로 다른 상태로 관리합니다. 생성한 SQL은 읽기 전용 DB에서 실행합니다. 모델은 테이블의 실제 열 이름을 보고 질의를 생성합니다.

## 현재 범위

제공하는 ETF 3개와 수익률은 모두 가상 데이터입니다. 생성된 순위와 비중은 실험 출력이며 실제 투자 판단에 사용하지 않습니다. 대화 이력은 질의에 반영하지 않습니다. 모델 호출, 임베딩 및 UI 연동은 키를 설정한 환경에서 추가 확인이 필요합니다. 다음 과제는 SQL 의미 검증, 조회 비용 제한, 정답 질의와의 비교입니다.
