"""Merge per-repository benchmark JSON files into the unified PyGraph benchmark suite.

Usage:
    uv run python experiments/merge_benchmarks.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"
SOURCE_FILES = [
    DATASETS_DIR / "dinov3_benchmark.json",
    DATASETS_DIR / "cogvideo_benchmark.json",
    DATASETS_DIR / "alphafold3_benchmark.json",
    DATASETS_DIR / "dspy_benchmark.json",
]
OUTPUT_FILE = DATASETS_DIR / "pygraph_benchmark_v1.json"


def main() -> None:
    merged_questions: list[dict] = []
    seen_ids: set[str] = set()

    for path in SOURCE_FILES:
        if not path.exists():
            raise FileNotFoundError(f"Missing per-repo dataset: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        questions = raw["questions"] if isinstance(raw, dict) else raw
        for q in questions:
            qid = q["id"]
            if qid in seen_ids:
                raise ValueError(f"Duplicate question id across datasets: {qid}")
            seen_ids.add(qid)
            merged_questions.append(q)

    repo_counts = Counter(q["repository"] for q in merged_questions)
    split_counts = Counter(q["split"] for q in merged_questions)
    type_counts = Counter(q["query_type"] for q in merged_questions)

    payload = {
        "dataset_name": "pygraph_benchmark_v1",
        "version": "1.0",
        "repositories": list(repo_counts.keys()),
        "description": (
            "Unified 240-question multi-repository Code GraphRAG benchmark (80 dev / 160 test) "
            "across 4 flagship open-source AI research repositories (dinov3, CogVideo, alphafold3, dspy) "
            "spanning PyTorch and JAX/Haiku codebases plus Jupyter notebooks (.py + .ipynb)."
        ),
        "sources": [p.name for p in SOURCE_FILES],
        "summary": {
            "total": len(merged_questions),
            "by_repo": dict(repo_counts),
            "by_split": dict(split_counts),
            "by_type": dict(type_counts),
        },
        "questions": merged_questions,
    }

    OUTPUT_FILE.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(merged_questions)} questions to {OUTPUT_FILE}")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
