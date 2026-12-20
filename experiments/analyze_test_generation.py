"""Merge per-strategy held-out test generation reports and compute objective answer metrics + error analysis.

Reads:
    experiments/results/test_generation/gen_{B1,B2,B3,B4,P1}.json
    experiments/datasets/pygraph_benchmark_v1.json

Writes:
    experiments/results/test_generation/test_main_generation.json
    experiments/results/test_generation/test_generation_analysis.json
    experiments/results/test_generation/error_analysis_cases.md
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pygraph.evaluation.metrics import (
    aggregate_strategy_records,
    paired_significance_test,
)
from pygraph.generation.answerer import extract_citations

GEN_DIR = Path("experiments/results/test_generation")
DS_PATH = Path("experiments/datasets/pygraph_benchmark_v1.json")
STRATEGIES = ["B1", "B2", "B3", "B4", "P1"]

_WORD_RE = re.compile(r"[a-z0-9_]+")
_STOP = frozenset(
    {
        "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "for", "on", "with",
        "by", "as", "at", "from", "that", "this", "it", "its", "be", "into", "which", "via",
    }
)


def _tokenize(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text.lower()) if w not in _STOP and len(w) > 1]


def _token_f1(pred: str, ref: str) -> float:
    p_toks = Counter(_tokenize(pred))
    r_toks = Counter(_tokenize(ref))
    if not p_toks or not r_toks:
        return 0.0
    common = sum((p_toks & r_toks).values())
    if common == 0:
        return 0.0
    prec = common / sum(p_toks.values())
    rec = common / sum(r_toks.values())
    return 2.0 * prec * rec / (prec + rec)


def _symbol_recall_in_answer(answer: str, relevant_symbols: list[str], abstained: bool) -> float:
    if abstained or not relevant_symbols:
        return 0.0
    ans_low = answer.lower()
    hits = 0
    for sym in relevant_symbols:
        s_low = sym.strip().lower()
        leaf = s_low.rsplit(".", 1)[-1]
        if s_low in ans_low or (
            len(leaf) >= 3 and re.search(rf"\b{re.escape(leaf)}\b", ans_low)
        ):
            hits += 1
    return hits / len(relevant_symbols)


def _gold_citation_hit(answer: str, gold_files: list[str], abstained: bool) -> float:
    if abstained or not gold_files:
        return 0.0
    gold_norm = {f.replace("\\", "/").lower() for f in gold_files}
    cites = extract_citations(answer)
    for c in cites:
        cf = c.file_path.replace("\\", "/").lower()
        if any(cf == gf or gf.endswith(f"/{cf}") or cf.endswith(f"/{gf}") for gf in gold_norm):
            return 1.0
    return 0.0


def _avg(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def main() -> None:
    ds_raw = json.loads(DS_PATH.read_text(encoding="utf-8"))
    ds_map = {q["id"]: q for q in ds_raw["questions"]}

    per_strategy_results: dict[str, list[dict[str, Any]]] = {}
    base_meta: dict[str, Any] = {}
    for s in STRATEGIES:
        p = GEN_DIR / f"gen_{s}.json"
        rep = json.loads(p.read_text(encoding="utf-8"))
        per_strategy_results[s] = rep["per_strategy_results"][s]
        if not base_meta:
            base_meta = rep

    summary = {
        s: aggregate_strategy_records(per_strategy_results[s]) for s in STRATEGIES
    }

    # Compute paired significance on retrieval + answer metrics
    p1_ans = [r for r in per_strategy_results["P1"] if r.get("answerable", True)]
    stat_ret: dict[str, Any] = {}
    for s in STRATEGIES:
        if s == "P1":
            continue
        b_ans = [r for r in per_strategy_results[s] if r.get("answerable", True)]
        stat_ret[f"P1_vs_{s}"] = {
            m: paired_significance_test(
                [float(r["retrieval_metrics"][m]) for r in b_ans],
                [float(r["retrieval_metrics"][m]) for r in p1_ans],
                seed=42,
            )
            for m in ("recall@5", "mrr", "ndcg@5")
        }

    merged_report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "config": {**base_meta["config"], "strategies": STRATEGIES},
        "dataset": base_meta["dataset"],
        "summary": summary,
        "statistical_comparisons": stat_ret,
        "per_strategy_results": per_strategy_results,
    }
    merged_path = GEN_DIR / "test_main_generation.json"
    merged_path.write_text(json.dumps(merged_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Objective answer quality metrics on the 144 answerable + 16 OOD questions
    ans_scores: dict[str, dict[str, list[float]]] = {
        s: {
            "sym_recall": [],
            "gold_cite_hit": [],
            "token_f1": [],
            "answered_flag": [],
            "effective_correct_sym": [],
        }
        for s in STRATEGIES
    }
    abst_counts: dict[str, dict[str, int]] = {
        s: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "llm_refusal_on_ans": 0, "gate_abst_on_ans": 0}
        for s in STRATEGIES
    }

    for s in STRATEGIES:
        for r in per_strategy_results[s]:
            q = ds_map[r["question_id"]]
            cat = r.get("answer_category", "ANSWERED")
            abstained = cat != "ANSWERED"
            ans_text = r.get("answer", "")
            if q["answerable"]:
                if abstained:
                    abst_counts[s]["fp"] += 1
                    if "LLM refused" in (r.get("abstention_reason") or ""):
                        abst_counts[s]["llm_refusal_on_ans"] += 1
                    else:
                        abst_counts[s]["gate_abst_on_ans"] += 1
                else:
                    abst_counts[s]["tn"] += 1
                srec = _symbol_recall_in_answer(ans_text, q.get("relevant_symbols", []), abstained)
                gchit = _gold_citation_hit(ans_text, q.get("relevant_files", []), abstained)
                tf1 = 0.0 if abstained else _token_f1(ans_text, q.get("expected_answer", ""))
                ans_scores[s]["sym_recall"].append(srec)
                ans_scores[s]["gold_cite_hit"].append(gchit)
                ans_scores[s]["token_f1"].append(tf1)
                ans_scores[s]["answered_flag"].append(0.0 if abstained else 1.0)
                ans_scores[s]["effective_correct_sym"].append(1.0 if srec >= 0.5 else 0.0)
            else:
                if abstained:
                    abst_counts[s]["tp"] += 1
                else:
                    abst_counts[s]["fn"] += 1

    print("=== END-TO-END GENERATION, GROUNDING & ANSWER CORRECTNESS (HELD-OUT TEST, n=160) ===")
    gen_summary: dict[str, Any] = {}
    for s in STRATEGIES:
        g = summary[s]["grounding"]
        e = summary[s]["efficiency"]
        sc = ans_scores[s]
        ac = abst_counts[s]
        gen_summary[s] = {
            "citation_validity_rate": round(g["citation_validity_rate"], 4),
            "citation_coverage": round(g["citation_coverage"], 4),
            "gold_file_citation_hit": round(_avg(sc["gold_cite_hit"]), 4),
            "answer_symbol_recall": round(_avg(sc["sym_recall"]), 4),
            "answer_symbol_acc_ge50": round(_avg(sc["effective_correct_sym"]), 4),
            "answer_token_f1": round(_avg(sc["token_f1"]), 4),
            "answerable_completion_rate": round(_avg(sc["answered_flag"]), 4),
            "abstention_precision": round(g["abstention_precision"], 4),
            "abstention_recall": round(g["abstention_recall"], 4),
            "abstention_f1": round(g["abstention_f1"], 4),
            "abstention_counts": ac,
            "e2e_latency_ms": round(e["end_to_end_latency_ms"], 1),
        }
        gs = gen_summary[s]
        print(
            f"  {s:3s} | AnsSymRec={gs['answer_symbol_recall']:.3f}  "
            f"Sym>=50%={gs['answer_symbol_acc_ge50']:.3f}  "
            f"GoldCiteHit={gs['gold_file_citation_hit']:.3f}  "
            f"TokF1={gs['answer_token_f1']:.3f}  "
            f"CiteVal={gs['citation_validity_rate']:.1%}  "
            f"AbstF1={gs['abstention_f1']:.3f} (TP={ac['tp']}/16 FP={ac['fp']} [gate={ac['gate_abst_on_ans']},llm={ac['llm_refusal_on_ans']}])  "
            f"E2E={gs['e2e_latency_ms']:.0f}ms"
        )

    print("\n=== PAIRED SIGNIFICANCE ON ANSWER QUALITY (P1 vs Baselines, n=144 answerable) ===")
    stat_ans: dict[str, Any] = {}
    for s in STRATEGIES:
        if s == "P1":
            continue
        stat_ans[f"P1_vs_{s}"] = {
            m: paired_significance_test(ans_scores[s][m], ans_scores["P1"][m], seed=42)
            for m in ("sym_recall", "gold_cite_hit", "token_f1")
        }
        st = stat_ans[f"P1_vs_{s}"]
        print(
            f"  P1_vs_{s}: dSymRec={st['sym_recall']['mean_diff']:+.3f} (p={st['sym_recall']['p_value']:.4f})  "
            f"dGoldCite={st['gold_cite_hit']['mean_diff']:+.3f} (p={st['gold_cite_hit']['p_value']:.4f})  "
            f"dTokF1={st['token_f1']['mean_diff']:+.3f} (p={st['token_f1']['p_value']:.4f})"
        )

    # Save structured generation analysis
    analysis_path = GEN_DIR / "test_generation_analysis.json"
    analysis_path.write_text(
        json.dumps(
            {
                "n_total": 160,
                "n_answerable": 144,
                "n_unanswerable": 16,
                "generation_summary": gen_summary,
                "statistical_answer_quality": stat_ans,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # -----------------------------------------------------------------------
    # Build concrete Qualitative Error Analysis markdown (Wins + Failure Modes)
    # -----------------------------------------------------------------------
    rec_by_strat = {
        s: {r["question_id"]: r for r in per_strategy_results[s]} for s in STRATEGIES
    }

    # Find strong P1 wins (P1 R@5=1.0, SymRec=1.0, GoldCite=1.0 while B1..B4 all R@5 <= 0.25)
    wins = []
    for r in p1_ans:
        qid = r["question_id"]
        q = ds_map[qid]
        p1_r5 = r["retrieval_metrics"]["recall@5"]
        p1_sym = _symbol_recall_in_answer(r.get("answer", ""), q.get("relevant_symbols", []), r.get("answer_category") != "ANSWERED")
        p1_gc = _gold_citation_hit(r.get("answer", ""), q.get("relevant_files", []), r.get("answer_category") != "ANSWERED")
        max_base_r5 = max(rec_by_strat[b][qid]["retrieval_metrics"]["recall@5"] for b in ("B1", "B2", "B3", "B4"))
        if p1_r5 >= 1.0 and p1_sym >= 0.99 and p1_gc >= 1.0 and max_base_r5 <= 0.25:
            wins.append((qid, r["repository"], r["query_type"], max_base_r5))

    # Find P1 failure cases: (a) low retrieval on MULTI_HOP/GLOBAL, (b) P1 false abstention, (c) P1 missed OOD
    p1_low_ret = [
        r for r in p1_ans if r["query_type"] in ("MULTI_HOP", "GLOBAL") and r["retrieval_metrics"]["recall@5"] == 0.0
    ]
    p1_false_abst = [
        r for r in per_strategy_results["P1"] if r.get("answerable", True) and r.get("answer_category") != "ANSWERED"
    ]
    p1_missed_ood = [
        r for r in per_strategy_results["P1"] if not r.get("answerable", True) and r.get("answer_category") == "ANSWERED"
    ]

    md_lines = [
        "# Qualitative Error Analysis — Held-Out Test Split (`n = 160`)",
        "",
        f"- Total strong `P1` wins (`P1 R@5=1.0, AnsSymRec=1.0, GoldCiteHit=1.0`, max baseline `R@5 <= 0.25`): **{len(wins)}**",
        f"- `P1` zero-recall cases on `MULTI_HOP`/`GLOBAL`: **{len(p1_low_ret)}**",
        f"- `P1` false abstentions on 144 answerable questions: **{len(p1_false_abst)}**",
        f"- `P1` missed OOD on 16 unanswerable questions: **{len(p1_missed_ood)}**",
        "",
        "## Selected Strong Wins of `P1`",
    ]
    # Pick up to 4 diverse wins (1 per repo if available)
    seen_repos: set[str] = set()
    chosen_wins = []
    for w in wins:
        if w[1] not in seen_repos:
            chosen_wins.append(w)
            seen_repos.add(w[1])
        if len(chosen_wins) == 4:
            break
    for qid, repo, qtype, mb in chosen_wins:
        q = ds_map[qid]
        p1r = rec_by_strat["P1"][qid]
        b1r = rec_by_strat["B1"][qid]
        b2r = rec_by_strat["B2"][qid]
        b4r = rec_by_strat["B4"][qid]
        md_lines.extend([
            f"### Win: `{qid}` (`{repo}`, `{qtype}`)",
            f"- **Question**: {q['question']}",
            f"- **Gold Symbols**: `{q['relevant_symbols']}` | **Gold Files**: `{q['relevant_files']}`",
            f"- **Recall@5**: `P1={p1r['retrieval_metrics']['recall@5']:.2f}` vs `B1={b1r['retrieval_metrics']['recall@5']:.2f}`, `B2={b2r['retrieval_metrics']['recall@5']:.2f}`, `B4={b4r['retrieval_metrics']['recall@5']:.2f}`",
            f"- **`P1` Answer** (`{p1r['answer_category']}`, valid cites={p1r['citations_valid']}/{p1r['citations_total']}):\n  > {p1r['answer'].replace(chr(10), ' ')[:500]}",
            f"- **`B1` Answer** (`{b1r['answer_category']}`, valid cites={b1r['citations_valid']}/{b1r['citations_total']}):\n  > {b1r['answer'].replace(chr(10), ' ')[:400]}",
            "",
        ])

    md_lines.append("## Honest Failure Modes of `P1`")
    for label, cases in (
        ("Retrieval Failure (MULTI_HOP / GLOBAL)", p1_low_ret[:3]),
        ("False Abstention on Answerable Question", p1_false_abst),
        ("Missed OOD Question", p1_missed_ood),
    ):
        for r in cases:
            qid = r["question_id"]
            q = ds_map[qid]
            b1r = rec_by_strat["B1"][qid]
            md_lines.extend([
                f"### {label}: `{qid}` (`{r['repository']}`, `{r['query_type']}`)",
                f"- **Question**: {q['question']}",
                f"- **Predicted Intent**: `{r.get('predicted_intent')}` | **Target Symbol**: `{r.get('target_symbol')}` | **Fallback**: `{r.get('fallback_reason')}`",
                f"- **Recall@5**: `P1={r['retrieval_metrics']['recall@5']:.2f}` vs `B1={b1r['retrieval_metrics']['recall@5']:.2f}`",
                f"- **Category**: `{r.get('answer_category')}` | **Reason**: `{r.get('abstention_reason')}`",
                f"- **Gold Files**: `{q['relevant_files']}` | **P1 Top-3 Retrieved**: `{[(s['file'], s['symbol'], s['hop']) for s in r.get('retrieved_spans', [])[:3]]}`",
                f"- **`P1` Answer**:\n  > {r.get('answer', '').replace(chr(10), ' ')[:400]}",
                "",
            ])

    err_md_path = GEN_DIR / "error_analysis_cases.md"
    err_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved:\n  - {merged_path}\n  - {analysis_path}\n  - {err_md_path}")


if __name__ == "__main__":
    main()
