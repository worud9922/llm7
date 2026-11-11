"""Utilities for legal document references, version comparison and GraphRAG.

The parsing and diff functions are deliberately independent from Neo4j and
LangChain.  They can therefore be unit-tested before a notebook connects to
external services.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date
from difflib import unified_diff
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping, Sequence


ARTICLE_NUMBER_RE = re.compile(r"제\s*(\d+)\s*조(?:\s*의\s*(\d+))?")
REFERENCE_RE = re.compile(
    r"(?:「?(?P<law>[가-힣A-Za-z0-9·ㆍ]+법(?:\s+시행(?:령|규칙))?"
    r"|[가-힣A-Za-z0-9·ㆍ]+(?:령|규칙))」?\s*)?"
    r"제\s*(?P<article>\d+)\s*조(?:\s*의\s*(?P<subarticle>\d+))?"
)
DELEGATION_RE = re.compile(
    r"대통령령|총리령|부령|시행령|시행규칙|위임|정하는 바에 따라|정한다"
)
VERSION_IN_NAME_RE = re.compile(r"\((?P<version>\d{8}|\d{4}-\d{2}-\d{2})\)")


@dataclass(frozen=True, slots=True)
class ArticleRef:
    """A reference found in an article body."""

    target_law: str
    target_number: str
    relation: str
    evidence: str


@dataclass(frozen=True, slots=True)
class LawDocument:
    """One law document (and optionally one historical version)."""

    law_name: str
    text: str
    source_path: Path
    version: str
    domain: str


def normalize_article_number(value: str) -> str:
    """Normalize ``제10조의2``, ``10의2`` and ``10`` to a stable key."""

    match = ARTICLE_NUMBER_RE.search(value)
    if match:
        return f"{match.group(1)}의{match.group(2)}" if match.group(2) else match.group(1)
    compact = re.sub(r"\s+", "", value).removeprefix("제").removesuffix("조")
    if not re.fullmatch(r"\d+(?:의\d+)?", compact):
        raise ValueError(f"Invalid article number: {value!r}")
    return compact


def _clean_law_name(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" ,·ㆍ")


def extract_article_references(
    text: str,
    source_law: str,
    *,
    law_aliases: Mapping[str, str] | None = None,
) -> list[ArticleRef]:
    """Extract explicit Korean article citations and classify delegation edges.

    A citation without a law name points to ``source_law``.  ``law_aliases``
    maps surface forms such as ``동법 시행령`` to canonical graph names.
    Duplicate citations are collapsed while preserving their first occurrence.
    """

    aliases = law_aliases or {}
    refs: list[ArticleRef] = []
    seen: set[tuple[str, str, str]] = set()
    for match in REFERENCE_RE.finditer(text):
        raw_law = _clean_law_name(match.group("law") or "")
        target_law = aliases.get(raw_law, raw_law) if raw_law else source_law
        number = match.group("article")
        if match.group("subarticle"):
            number += f"의{match.group('subarticle')}"

        window = text[max(0, match.start() - 30) : min(len(text), match.end() + 45)]
        relation = "DELEGATES_TO" if DELEGATION_RE.search(window) else "REFERS_TO"
        key = (target_law, number, relation)
        if key in seen:
            continue
        seen.add(key)
        refs.append(
            ArticleRef(
                target_law=target_law,
                target_number=number,
                relation=relation,
                evidence=window.strip(),
            )
        )
    return refs


def load_law_corpus(root: str | Path) -> list[LawDocument]:
    """Recursively load Markdown laws for multiple domains and versions.

    Recommended layout: ``root/<domain>/<law name>(YYYYMMDD).md``.  Files
    directly below ``root`` use the domain ``default``.
    """

    root_path = Path(root)
    documents: list[LawDocument] = []
    for path in sorted(root_path.rglob("*.md")):
        relative = path.relative_to(root_path)
        domain = relative.parts[0] if len(relative.parts) > 1 else "default"
        version_match = VERSION_IN_NAME_RE.search(path.stem)
        version = version_match.group("version") if version_match else "current"
        law_name = VERSION_IN_NAME_RE.sub("", path.stem).strip()
        law_name = re.sub(r"\s*\((?:법률|대통령령|고용노동부령)[^)]*\)\s*", "", law_name).strip()
        documents.append(
            LawDocument(
                law_name=law_name,
                text=path.read_text(encoding="utf-8"),
                source_path=path,
                version=version,
                domain=domain,
            )
        )
    return documents


def build_reference_rows(
    articles: Iterable[Mapping[str, Any]],
    *,
    law_aliases: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    """Convert parsed articles into rows accepted by ``upsert_reference_graph``."""

    rows: list[dict[str, str]] = []
    for article in articles:
        source_law = str(article.get("law_name") or "").strip()
        raw_number = article.get("number") or article.get("title")
        if not source_law or raw_number is None:
            continue
        try:
            source_number = normalize_article_number(str(raw_number))
        except ValueError:
            # 식별자가 불완전한 레거시 노드는 제외합니다.
            continue
        content = str(article.get("full_text") or article.get("content") or "")
        for ref in extract_article_references(content, source_law, law_aliases=law_aliases):
            rows.append(
                {
                    "source_law": source_law,
                    "source_number": source_number,
                    "target_law": ref.target_law,
                    "target_number": ref.target_number,
                    "relation": ref.relation,
                    "evidence": ref.evidence,
                }
            )
    return rows


def upsert_reference_graph(graph: Any, rows: Sequence[Mapping[str, str]]) -> dict[str, int]:
    """Create resolved REFERS_TO/DELEGATES_TO edges and unresolved audit nodes."""

    grouped = {
        relation: [dict(row) for row in rows if row["relation"] == relation]
        for relation in ("REFERS_TO", "DELEGATES_TO")
    }
    resolved = 0
    unresolved = 0
    for relation, items in grouped.items():
        if not items:
            continue
        result = graph.query(
            f"""
            UNWIND $rows AS row
            MATCH (source:Article {{law_name: row.source_law, number: row.source_number}})
            OPTIONAL MATCH (target:Article {{law_name: row.target_law, number: row.target_number}})
            FOREACH (_ IN CASE WHEN target IS NULL THEN [] ELSE [1] END |
              MERGE (source)-[r:{relation}]->(target)
              SET r.evidence = row.evidence, r.parser = 'regex-v1'
            )
            FOREACH (_ IN CASE WHEN target IS NULL THEN [1] ELSE [] END |
              MERGE (missing:UnresolvedReference {{law_name: row.target_law, number: row.target_number}})
              MERGE (source)-[r:UNRESOLVED_REFERENCE]->(missing)
              SET r.intended_type = row.relation, r.evidence = row.evidence
            )
            RETURN count(target) AS resolved,
                   sum(CASE WHEN target IS NULL THEN 1 ELSE 0 END) AS unresolved
            """,
            {"rows": items},
        )
        if result:
            resolved += int(result[0]["resolved"])
            unresolved += int(result[0]["unresolved"])
    return {"resolved": resolved, "unresolved": unresolved, "total": len(rows)}


def article_checksum(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def compare_article_versions(old_text: str, new_text: str) -> dict[str, Any]:
    """Return a deterministic change record for two article versions."""

    old_hash = article_checksum(old_text)
    new_hash = article_checksum(new_text)
    return {
        "changed": old_hash != new_hash,
        "old_checksum": old_hash,
        "new_checksum": new_hash,
        "diff": "\n".join(
            unified_diff(
                old_text.splitlines(),
                new_text.splitlines(),
                fromfile="old",
                tofile="new",
                lineterm="",
            )
        ),
    }


def upsert_article_versions(graph: Any, versions: Sequence[Mapping[str, Any]]) -> None:
    """Store immutable ArticleVersion nodes and link chronological revisions."""

    rows = []
    for item in versions:
        effective_date = str(item["effective_date"])
        date.fromisoformat(effective_date)
        content = str(item["content"])
        rows.append(
            {
                **dict(item),
                "number": normalize_article_number(str(item["number"])),
                "effective_date": effective_date,
                "checksum": article_checksum(content),
            }
        )
    graph.query(
        """
        UNWIND $rows AS row
        MERGE (law:Law {name: row.law_name})
        MERGE (v:ArticleVersion {
          law_name: row.law_name, number: row.number,
          effective_date: date(row.effective_date)
        })
        SET v.content = row.content, v.checksum = row.checksum,
            v.source = row.source
        MERGE (law)-[:HAS_VERSION]->(v)
        WITH DISTINCT row.law_name AS law_name, row.number AS number
        MATCH (v:ArticleVersion {law_name: law_name, number: number})
        WITH v ORDER BY v.effective_date
        WITH collect(v) AS versions
        UNWIND range(0, size(versions) - 2) AS i
        WITH versions[i] AS older, versions[i + 1] AS newer
        MERGE (older)-[:SUPERSEDED_BY]->(newer)
        """,
        {"rows": rows},
    )


def make_langfuse_config(
    *,
    session_id: str,
    user_id: str = "local-user",
    tags: Sequence[str] = ("legal-graphrag",),
) -> dict[str, Any]:
    """Create LangChain invocation config without forcing monitoring on users."""

    try:
        from langfuse.langchain import CallbackHandler
    except ImportError as exc:  # pragma: no cover - depends on optional service package
        raise RuntimeError("Install/configure langfuse before enabling monitoring") from exc
    return {
        "callbacks": [CallbackHandler()],
        "metadata": {"langfuse_session_id": session_id, "langfuse_user_id": user_id},
        "tags": list(tags),
    }


def invoke_monitored(agent: Any, payload: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """Invoke an agent and add local latency/tool-count fields for quick inspection."""

    started = perf_counter()
    result = agent.invoke(dict(payload), config=dict(config))
    messages = result.get("messages", [])
    tool_calls = sum(len(getattr(message, "tool_calls", []) or []) for message in messages)
    result["local_metrics"] = {
        "latency_ms": round((perf_counter() - started) * 1000, 2),
        "tool_calls": tool_calls,
    }
    return result


def llm_rerank(
    query: str,
    candidates: Sequence[Mapping[str, Any]],
    llm: Any,
    *,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Re-rank retrieval candidates with an LLM while preserving source records."""

    if top_n < 1 or not candidates:
        return []
    compact = [
        {
            "index": index,
            "law_name": item.get("law_name", ""),
            "title": item.get("title", ""),
            "content": str(item.get("content", ""))[:1200],
        }
        for index, item in enumerate(candidates)
    ]
    prompt = (
        "법률 검색 결과를 질의 관련성, 직접 근거 여부, 조문 특정성 순으로 평가하세요. "
        "JSON 배열만 반환하세요. 각 원소 형식은 "
        '{"index": 정수, "score": 0~100 정수, "reason": "짧은 이유"} 입니다.\n'
        f"질의: {query}\n후보: {json.dumps(compact, ensure_ascii=False)}"
    )
    response = llm.invoke(prompt)
    raw = response.content if hasattr(response, "content") else str(response)
    if isinstance(raw, list):
        raw = "".join(str(part) for part in raw)
    match = re.search(r"\[[\s\S]*\]", raw)
    if not match:
        raise ValueError("Reranker did not return a JSON array")
    rankings = json.loads(match.group(0))
    valid = {
        int(item["index"]): item
        for item in rankings
        if isinstance(item, dict)
        and str(item.get("index", "")).isdigit()
        and 0 <= int(item["index"]) < len(candidates)
    }
    ordered = sorted(valid.items(), key=lambda pair: float(pair[1].get("score", 0)), reverse=True)
    return [
        {
            **dict(candidates[index]),
            "rerank_score": float(rank.get("score", 0)),
            "rerank_reason": str(rank.get("reason", "")),
        }
        for index, rank in ordered[:top_n]
    ]
