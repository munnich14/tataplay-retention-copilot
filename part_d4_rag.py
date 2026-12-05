"""part_d4_rag.py -- Part D task 4: retrieval-augmented policy assistant.

Run:  python part_d4_rag.py
Writes outputs/rag_eval.csv and outputs/rag_threshold.json (used by copilot.py for reference)
"""
import json
import os
import re
from collections import Counter

import pandas as pd

import mock_llm
from llm_client import reset_stats
from rag import FALLBACK, answer, build_collection, chunk_text, embedding_name, load_policies, retrieve

EVAL = "data/raw/policy_eval.csv"


def section(title):
    """Print a section header."""
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def keyword_baseline(question, policies):
    """File sharing the most non-stop words with the question; ties to the alphabetically first file."""
    q = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    scores = {f: len(q & (set(re.findall(r"[a-z]+", t.lower())) - mock_llm.STOP)) for f, t in policies.items()}
    return sorted(scores, key=lambda f: (-scores[f], f))[0]


def main():
    """Run chunking, retrieval evaluation, grounded QA and the chunk-size experiment."""
    pd.set_option("display.width", 220, "display.max_colwidth", 80)
    ev = pd.read_csv(EVAL, keep_default_na=False)
    answerable = ev["expected_file"] != ""
    policies = load_policies()

    section("(a) chunking 400 / 60")
    counts = {f: len(chunk_text(t)) for f, t in policies.items()}
    print(counts, "total", sum(counts.values()))

    section(f"(b) Chroma in-memory collection, cosine distance, embedding = {embedding_name()}")
    col = build_collection(400, 60)
    print(f"{col.count()} chunks stored; space = cosine")

    section("(c) retrieval evaluation")
    rows = []
    for _, r in ev.iterrows():
        hits = retrieve(col, r["question"], 3)
        rows.append({"question": r["question"], "expected_file": r["expected_file"],
                     "top1_source": hits[0]["source"], "top1_similarity": round(hits[0]["similarity"], 3),
                     "hit_at_3": r["expected_file"] in [h["source"] for h in hits] if r["expected_file"] else False,
                     "top1_hit": hits[0]["source"] == r["expected_file"],
                     "keyword_top1": keyword_baseline(r["question"], policies)})
    res = pd.DataFrame(rows)
    print(res[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "keyword_top1"]].to_string(index=False))
    a, u = res[answerable], res[~answerable]
    print(f"\nanswerable: top-3 file hits {int(a['hit_at_3'].sum())}/12, top-1 file hits {int(a['top1_hit'].sum())}/12")
    print(f"answerable top-1 similarity {a['top1_similarity'].min():.3f} .. {a['top1_similarity'].max():.3f} "
          f"(mean {a['top1_similarity'].mean():.3f})")
    print(f"unanswerable top-1 similarity: {u['top1_similarity'].tolist()}")
    kw = (a["keyword_top1"] == a["expected_file"]).sum()
    print(f"keyword baseline top-1 correct: {kw}/12")
    print("keyword baseline misses:")
    for _, r in a[a["keyword_top1"] != a["expected_file"]].iterrows():
        print(f"  {r['question']} -> {r['keyword_top1']} (expected {r['expected_file']})")

    section("(d) calibrate threshold and answer")
    lo_ans, hi_unans = a["top1_similarity"].min(), u["top1_similarity"].max()
    threshold = round((lo_ans + hi_unans) / 2, 3)
    print(f"lowest answerable {lo_ans:.3f}, highest unanswerable {hi_unans:.3f}, window {lo_ans - hi_unans:.3f}, "
          f"threshold (midpoint) {threshold:.3f}")
    with open("outputs/rag_threshold.json", "w") as f:
        json.dump({"threshold": threshold, "embedding": embedding_name()}, f, indent=2)

    mock_llm.reset(); reset_stats()
    grounded, ungrounded = [], []
    for q in ev["question"]:
        grounded.append(answer(col, q, threshold, grounded=True)[0])
    mock_llm.reset(); reset_stats()
    for q in ev["question"]:
        ungrounded.append(answer(col, q, threshold, grounded=False)[0])
    res["grounded_answer"], res["ungrounded_answer"] = grounded, ungrounded
    fact_ok = [f in g for f, g, ok in zip(ev["expected_fact"], grounded, answerable) if ok]
    fb = sum(g == FALLBACK for g, ok in zip(grounded, answerable) if not ok)
    print(f"grounded answers containing the expected fact: {sum(fact_ok)}/12")
    print(f"unanswerable questions given the fallback sentence: {fb}/4")
    print(f"distinct ungrounded answers: {len(set(ungrounded))} -> {ungrounded[0]!r}")
    for q, g in zip(ev["question"], grounded):
        print(f"  Q: {q}\n     A: {' '.join(g.split())}")
    res[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer",
         "ungrounded_answer"]].to_csv("outputs/rag_eval.csv", index=False)
    print("\nwrote outputs/rag_eval.csv")

    section("(e) chunk size 200 / 30")
    col2 = build_collection(200, 30)
    print(f"{col2.count()} chunks;", dict(Counter(m["source"] for m in col2.get()["metadatas"])))
    in_top3, ans_ok, ans_ok_nothr = 0, 0, 0
    mock_llm.reset(); reset_stats()
    rows2 = []
    for _, r in ev[answerable].iterrows():
        hits = retrieve(col2, r["question"], 3)
        fact_in = any(r["expected_fact"] in " ".join(h["text"].split()) for h in hits)
        g, _ = answer(col2, r["question"], threshold=-1.0, grounded=True)   # no rejection: isolate the chunking effect
        in_top3 += fact_in
        ans_ok += r["expected_fact"] in g
        rows2.append({"question": r["question"][:60], "top1_sim": round(hits[0]["similarity"], 3),
                      "fact_in_top3": fact_in, "answer_has_fact": r["expected_fact"] in g})
    print(pd.DataFrame(rows2).to_string(index=False))
    print(f"\n200/30: fact in top-3 chunks {in_top3}/12, grounded answers with fact {ans_ok}/12")
    mock_llm.reset(); reset_stats()
    ans_thr = sum(r["expected_fact"] in answer(col2, r["question"], threshold)[0] for _, r in ev[answerable].iterrows())
    print(f"200/30 with the 400/60 rejection threshold applied as well: {ans_thr}/12")


if __name__ == "__main__":
    main()
