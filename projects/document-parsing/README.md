# Document Parsing

OCR·레이아웃 모델을 선택하는 래퍼와 결과 품질을 측정하는 도구를 모았습니다. 문서 처리 개발 환경에서 사용하던 Python 모듈과 테스트를 분리한 프로젝트입니다.

## 구성

- python/unstructured_dev/model_selection.py: 실행 프로필과 모델 조합 검증
- python/unstructured_dev/quality_metrics.py: 텍스트 정규화, 편집 거리, CER/WER, IoU/F1
- python/unstructured_dev/ocr_models/: EasyOCR 어댑터
- python/unstructured_dev/layout_models/: 선택적 레이아웃 어댑터
- scripts/model_quality_benchmark.py: OCR·레이아웃 벤치마크 진입점
- benchmarks/model-quality/: 합성 평가 입력

## 지표와 선택 규칙 확인

```powershell
uv sync --group dev
$env:PYTHONPATH = "python"
uv run python -m unstructured_dev.model_selection --profile slim
uv run python -m unstructured_dev.model_selection --list-models
uv run pytest -q
uv run python scripts/model_quality_benchmark.py --help
```

기본 설치는 모델을 다운로드하거나 OCR을 실행하지 않습니다. Python 테스트로 지표 계산과 선택 규칙을 확인할 수 있습니다.

## 실제 문서 처리

partition_pdf 래퍼를 사용하려면 Unstructured와 선택한 OCR·레이아웃 런타임, Poppler/Tesseract 등 시스템 의존성을 사용 환경에 맞게 별도로 준비해야 합니다. basic/advanced 프로필은 선택 검증 값이며 이 폴더의 uv sync만으로 해당 시스템 환경을 설치하지 않습니다. 모델별 설치 환경을 모두 재현하는 Docker 구성은 포함하지 않았습니다.

CER/WER는 낮을수록, IoU/F1은 높을수록 좋은 방향입니다. 합성 입력의 수치는 실제 문서 성능을 대표하지 않습니다. 언어, 페이지 구조, 정규화 규칙, 모델 버전과 실행 시간을 함께 기록하는 것을 비교 기준으로 삼습니다.

기존 LICENSE와 THIRD_PARTY_NOTICES.md를 보존했습니다. 선택적 어댑터 및 모델의 별도 라이선스 조건도 확인해야 합니다.

기본 OCR 예제는 이 저장소에서 작성한 영어 합성 문장을 실행 시 이미지로 렌더링합니다. 원본 스크린샷이나 제3자 메시지를 포함하지 않습니다. 예제 렌더링에는 `uv sync --extra render`가 필요합니다. 다른 언어를 비교하려면 공개 가능한 이미지와 정답 텍스트로 별도 매니페스트를 준비합니다.
