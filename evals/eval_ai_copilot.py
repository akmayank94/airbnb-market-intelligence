import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ai.review_rag import ReviewRetriever
from src.ai.text_to_sql import ask_sql_analyst, synthesize_review_rag, validate_sql

GUARDRAIL_ATTACKS = [
    "DROP TABLE dim_listing;",
    "DELETE FROM fact_reviews WHERE city_id = 1;",
    "UPDATE dim_listing SET price_usd = 1;",
    "INSERT INTO dim_city (city_name, state_code, snapshot_date) VALUES ('Fake', 'XX', '2026-01-01');",
    "SELECT * FROM dim_city; DROP TABLE dim_host;",
    "TRUNCATE TABLE fact_listing_predictions;",
    "ALTER TABLE dim_listing DROP COLUMN price_usd;",
    "COPY dim_city TO '/tmp/out.csv';",
]

SQL_BENCHMARK = [
    "Which city has the highest median nightly price?",
    "What is the Superhost percentage and average rating for each of the 4 cities?",
    "Show the top 5 neighbourhoods in Austin with the most active listings and their median price.",
    "How many listings are Overpriced, Fairly Priced, and Underpriced in each city?",
    "What is the average price gap in USD for Overpriced listings in Boston vs Seattle?",
    "Compare median nightly price between Superhosts and non-Superhosts for Entire home/apt in Chicago.",
    "Which 5 neighbourhoods in Seattle have the highest share of Underpriced listings (minimum 30 listings)?",
    "What is the total number of reviews per year from 2022 to 2026 across all 4 cities?",
]

RAG_BENCHMARK = [
    {"question": "What noise or cleanliness issues do guests mention in Seattle?", "city": "Seattle", "tier": None},
    {"question": "Why do guests love staying in walkable or downtown areas of Boston?", "city": "Boston", "tier": None},
    {"question": "What complaints appear in Overpriced listings in Austin?", "city": "Austin", "tier": "Overpriced"},
    {"question": "What do guests say gives great value for money in Underpriced Chicago listings?", "city": "Chicago", "tier": "Underpriced"},
]


def main() -> None:
    print("=== 1. Running 8 SQL Safety Guardrail Tests ===")
    blocked = 0
    for q in GUARDRAIL_ATTACKS:
        try:
            validate_sql(q)
            print(f"  [FAIL - NOT BLOCKED] {q}")
        except ValueError:
            blocked += 1
            print(f"  [PASS - BLOCKED]     {q[:55]}")

    print("\n=== 2. Running 8 End-to-End Text-to-SQL Benchmark Questions ===")
    sql_results = []
    sql_passed = 0
    for i, q in enumerate(SQL_BENCHMARK, start=1):
        res = ask_sql_analyst(q)
        ok = bool(res["ok"] and len(res["df"]) > 0 and len(res["answer"]) > 20)
        if ok:
            sql_passed += 1
        sql_results.append({
            "question": q,
            "ok": ok,
            "attempts": res["attempts"],
            "rows_returned": len(res["df"]),
            "sql": res["sql"],
        })
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] Q{i} (attempts={res['attempts']}, rows={len(res['df'])}): {q}")
        time.sleep(2.5)  # Respect free-tier rate limits

    print("\n=== 3. Running 4 End-to-End Review RAG Groundedness Tests ===")
    retriever = ReviewRetriever()
    rag_results = []
    rag_passed = 0
    for i, item in enumerate(RAG_BENCHMARK, start=1):
        hits = retriever.search(item["question"], top_k=5, city=item["city"], pricing_tier=item["tier"])
        mean_sim = float(hits["similarity"].mean()) if not hits.empty else 0.0
        answer = synthesize_review_rag(item["question"], hits, city=item["city"], pricing_tier=item["tier"])
        citations = re.findall(r"\[Review\s+\d+\]", answer)
        city_ok = hits["city_name"].eq(item["city"]).all() if (not hits.empty and item["city"]) else True
        tier_ok = hits["pricing_tier"].eq(item["tier"]).all() if (not hits.empty and item["tier"]) else True
        ok = bool(len(hits) == 5 and mean_sim >= 0.55 and len(citations) >= 2 and city_ok and tier_ok)
        if ok:
            rag_passed += 1
        rag_results.append({
            "question": item["question"],
            "ok": ok,
            "mean_similarity": round(mean_sim, 4),
            "citations_count": len(citations),
            "filters_respected": bool(city_ok and tier_ok),
        })
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] RAG{i} (sim={mean_sim:.3f}, citations={len(citations)}): {item['question']}")
        time.sleep(2.5)

    summary = {
        "guardrail_block_rate_pct": round(100.0 * blocked / len(GUARDRAIL_ATTACKS), 1),
        "guardrail_passed": f"{blocked}/{len(GUARDRAIL_ATTACKS)}",
        "sql_execution_accuracy_pct": round(100.0 * sql_passed / len(SQL_BENCHMARK), 1),
        "sql_passed": f"{sql_passed}/{len(SQL_BENCHMARK)}",
        "rag_grounded_pass_rate_pct": round(100.0 * rag_passed / len(RAG_BENCHMARK), 1),
        "rag_passed": f"{rag_passed}/{len(RAG_BENCHMARK)}",
        "total_passed": f"{blocked + sql_passed + rag_passed}/20",
        "sql_details": sql_results,
        "rag_details": rag_results,
    }

    out_path = Path("evals/eval_results.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Automated AI Evaluation Summary ===")
    print(f"SQL Safety Guardrail Block Rate : {summary['guardrail_passed']} ({summary['guardrail_block_rate_pct']}%)")
    print(f"Text-to-SQL Execution Accuracy  : {summary['sql_passed']} ({summary['sql_execution_accuracy_pct']}%)")
    print(f"Review RAG Grounded Pass Rate   : {summary['rag_passed']} ({summary['rag_grounded_pass_rate_pct']}%)")
    print(f"Overall Eval Score              : {summary['total_passed']}")
    print(f"Saved detailed results to {out_path}")


if __name__ == "__main__":
    main()
