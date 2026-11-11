from graph_rag.legal_extensions import (
    build_reference_rows,
    compare_article_versions,
    extract_article_references,
    normalize_article_number,
)


def test_normalize_article_number_handles_subarticle() -> None:
    assert normalize_article_number("제10조의2") == "10의2"
    assert normalize_article_number("10의2") == "10의2"


def test_extracts_same_law_and_cross_law_references() -> None:
    refs = extract_article_references(
        "제10조에 따르고 「산업안전보건법」 제15조를 준용한다.",
        "근로기준법",
    )
    assert [(ref.target_law, ref.target_number) for ref in refs] == [
        ("근로기준법", "10"),
        ("산업안전보건법", "15"),
    ]


def test_classifies_delegation_from_context() -> None:
    refs = extract_article_references(
        "세부 사항은 근로기준법 시행령 제8조에서 정한다.",
        "근로기준법",
    )
    assert refs[0].relation == "DELEGATES_TO"
    assert refs[0].target_number == "8"


def test_version_diff_reports_change() -> None:
    result = compare_article_versions("주 40시간", "주 40시간을 초과할 수 없다")
    assert result["changed"] is True
    assert "-주 40시간" in result["diff"]
    assert "+주 40시간을 초과할 수 없다" in result["diff"]


def test_build_reference_rows_skips_article_without_identity() -> None:
    rows = build_reference_rows(
        [
            {"law_name": None, "number": None, "full_text": "제10조 참조"},
            {"law_name": "근로기준법", "number": "2", "full_text": "제10조에 따른다"},
        ]
    )
    assert len(rows) == 1
    assert rows[0]["source_number"] == "2"
