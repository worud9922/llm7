"""Exercise reference parsing without a database or API key."""
import json
from dataclasses import asdict
from graph_rag.legal_extensions import extract_article_references, compare_article_versions

if __name__ == "__main__":
    refs = extract_article_references("제10조에 따르고 「샘플법」 제15조를 준용한다.", "예시법")
    print(json.dumps([asdict(ref) for ref in refs], ensure_ascii=False, indent=2))
    print(json.dumps(compare_article_versions("원문", "변경된 원문"), ensure_ascii=False, indent=2))
