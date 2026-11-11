# Legal Graph RAG

조문 참조와 위임 관계, 개정 전후 차이를 다루는 재사용 모듈입니다. Neo4j 연동 함수와 로컬 파싱·비교 함수를 분리했습니다.

## 구현

- 제10조의2 같은 조문 표기를 안정적인 키로 정규화
- 명시적 인용을 파싱해 REFERS_TO / DELEGATES_TO 관계 생성
- 참조 대상이 없는 항목을 UnresolvedReference로 기록
- 법령 Markdown을 분야와 버전 단위로 읽기
- 체크섬과 unified diff로 버전 차이 기록
- 외부 그래프 클라이언트의 query 인터페이스를 이용한 관계·버전 저장

## 로컬 실행과 테스트

```powershell
uv sync --group dev
$env:PYTHONPATH = "src"
uv run python demo.py
uv run pytest -q
```

데모는 가상의 법명과 텍스트만 사용하며 외부 서비스가 필요하지 않습니다. 실제 그래프 저장에는 별도로 준비한 Neo4j 연결과 Article 노드가 필요합니다. 이 프로젝트는 완성된 법률 질의 챗봇이 아닌 Graph RAG 구성요소입니다.

## 설계 메모

관계 생성 전에 source_law와 조문 번호를 검증합니다. 파싱 결과와 실제 연결된 관계 수를 구분해 누락된 참조를 살펴볼 수 있게 했습니다. 정규식은 명시적인 인용만 다루며, 암묵적인 관계나 의미적 개정 판단은 지원하지 않습니다. 버전별 검색과 벡터 검색·그래프 탐색 비교는 다음 과제입니다.
