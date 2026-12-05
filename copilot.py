"""copilot.py -- Part D task 5: the Retention Copilot.

Run:  python copilot.py
Reads  data/tataplay.db (Part A), outputs/churn_model.joblib (Part B), outputs/retention_priority.csv and
       outputs/segments.csv (Part C), data/policies/*.txt (retrieval, Part D task 4)
Writes outputs/retention_briefs.jsonl
"""
import json
import os
import sqlite3
from collections import Counter
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import mock_llm
from features import FEATURES, SNAPSHOT, load_from_db
from llm_client import STATS, call_llm, reset_stats
from rag import build_collection, format_context, load_policies, retrieve

DB = os.path.join("data", "tataplay.db")
MODEL_PATH = os.path.join("outputs", "churn_model.joblib")
PRIORITY = os.path.join("outputs", "retention_priority.csv")
SEGMENTS = os.path.join("outputs", "segments.csv")
OUT = os.path.join("outputs", "retention_briefs.jsonl")
MAX_PARSE_RETRIES = 2
SYSTEM = ("RETENTION BRIEF. You write a retention brief for the retention desk. Reply with one JSON object only, "
          "with the keys subscriber_id, risk_band, recommended_action and policy_source. Use only the policy context "
          "supplied; policy_source must be the file name of the policy that supports the action.")


class RetentionBrief(BaseModel):
    """Validated retention brief returned by the model."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


class ConsistencyError(ValueError):
    """The brief parsed, but contradicts the facts that were sent."""


def risk_band(p):
    """High if p >= 0.40, Medium if p >= 0.20, else Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def expected_action(band, tenure, n_failed):
    """The rule verifiable from retention_offers_policy.txt (used to check every brief)."""
    if band != "High":
        return "no offer"
    if n_failed >= 3:
        return "auto-renew setup call + 7 day grace"
    if tenure >= 12:
        return "loyalty discount 15 percent"
    return "free add-on pack 2 months"


def action_kind(text):
    """Map the model's recommended_action text onto the four rule outcomes."""
    t = text.lower()
    if "auto-renew setup call" in t:
        return "auto-renew setup call + 7 day grace"
    if "15 percent" in t:
        return "loyalty discount 15 percent"
    if "free add-on pack" in t:
        return "free add-on pack 2 months"
    if "no retention offer" in t:
        return "no offer"
    return "unknown"


class Copilot:
    """Holds the shared resources (model, segments, priority list, policy collection) for build_brief()."""

    def __init__(self):
        """Load the model, Part C files and build the 400/60 policy collection once."""
        self.model = joblib.load(MODEL_PATH)
        self.priority = pd.read_csv(PRIORITY).set_index("subscriber_id")
        self.segments = pd.read_csv(SEGMENTS).set_index("subscriber_id")
        self.collection = build_collection(400, 60, name="copilot_policies")
        self.parser = PydanticOutputParser(pydantic_object=RetentionBrief)
        self.policy_files = set(load_policies())

    def facts_from_db(self, subscriber_id):
        """tenure_months and failed recharges in the window, read from SQLite with SQL."""
        with sqlite3.connect(DB) as con:
            tenure = con.execute("SELECT tenure_months FROM subscribers WHERE subscriber_id = ?",
                                 (subscriber_id,)).fetchone()[0]
            n_failed = con.execute("SELECT SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) FROM recharges "
                                   "WHERE subscriber_id = ? AND recharge_date <= ?",
                                   (subscriber_id, SNAPSHOT.strftime("%Y-%m-%d"))).fetchone()[0]
        return int(tenure), int(n_failed or 0)                  # SQL NULL sum -> 0, as in Part B

    def check(self, brief, subscriber_id, band):
        """Consistency checks on top of the Pydantic schema."""
        problems = []
        if brief.subscriber_id != subscriber_id:
            problems.append(f"subscriber_id must be {subscriber_id}, got {brief.subscriber_id}")
        if brief.risk_band != band:
            problems.append(f"risk_band must be {band}, got {brief.risk_band}")
        if brief.policy_source not in self.policy_files:
            problems.append(f"policy_source must be one of {sorted(self.policy_files)}, got {brief.policy_source}")
        if problems:
            raise ConsistencyError("; ".join(problems))

    def build_brief(self, subscriber_id):
        """Build, validate and return one retention brief with its facts."""
        tenure, n_failed = self.facts_from_db(subscriber_id)
        row = load_from_db(subscriber_id, DB)                    # same feature builder as Part B
        assert int(row["n_failed_6m"].iloc[0]) == n_failed
        rescored = float(self.model.predict_proba(row[FEATURES].replace({None: np.nan}))[0, 1])
        p = float(self.priority.loc[subscriber_id, "churn_probability"])
        assert round(rescored, 4) == round(p, 4), f"{subscriber_id}: file {p} vs re-scored {rescored}"
        band = risk_band(p)
        segment = self.segments.loc[subscriber_id, "segment_name"]

        query = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges"
        hits = retrieve(self.collection, query, k=3)
        user = (f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {int(tenure)}\n"
                f"failed_recharges_6m: {int(n_failed)}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{format_context(hits)}")
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

        brief, attempts, errors = None, 0, []
        for attempts in range(1, MAX_PARSE_RETRIES + 2):
            reply = call_llm(messages)
            try:
                brief = self.parser.parse(reply)
                self.check(brief, subscriber_id, band)
                break
            except (OutputParserException, ConsistencyError) as e:
                brief = None
                errors.append(str(e).splitlines()[0])
                messages = messages + [{"role": "assistant", "content": reply},
                                       {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
        return {"subscriber_id": subscriber_id, "status": "valid" if brief else "manual_review", "attempts": attempts,
                "facts": {"churn_probability": round(p, 4), "rescored_probability": round(rescored, 4),
                          "risk_band": band, "tenure_months": tenure, "failed_recharges_6m": n_failed,
                          "segment": segment, "retrieved_sources": [h["source"] for h in hits]},
                "brief": json.loads(brief.model_dump_json()) if brief else None, "errors": errors}


_COPILOT = None


def build_brief(subscriber_id):
    """Module-level entry point: build one retention brief (resources are loaded on first use)."""
    global _COPILOT
    if _COPILOT is None:
        _COPILOT = Copilot()
    return _COPILOT.build_brief(subscriber_id)


def main():
    """Write briefs for the 15 subscribers of outputs/retention_priority.csv and report."""
    ids = pd.read_csv(PRIORITY)["subscriber_id"].tolist()
    mock_llm.reset(); reset_stats()
    briefs = [build_brief(s) for s in ids]
    with open(OUT, "w", encoding="utf-8") as f:
        for b in briefs:
            f.write(json.dumps(b) + "\n")
    print(f"wrote {OUT}")

    rows = []
    for b in briefs:
        fa, br = b["facts"], b["brief"] or {}
        exp = expected_action(fa["risk_band"], fa["tenure_months"], fa["failed_recharges_6m"])
        got = action_kind(br.get("recommended_action", ""))
        rows.append({"subscriber_id": b["subscriber_id"], "p": fa["churn_probability"], "band": fa["risk_band"],
                     "tenure": fa["tenure_months"], "failed": fa["failed_recharges_6m"], "segment": fa["segment"],
                     "status": b["status"], "attempts": b["attempts"], "action": got,
                     "source": br.get("policy_source"), "follows_rule": got == exp})
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(t.to_string(index=False))
    print(f"\nvalid briefs: {int((t['status'] == 'valid').sum())}/{len(t)}; follow the rule: "
          f"{int(t['follows_rule'].sum())}/{len(t)}; source retention_offers_policy.txt: "
          f"{int((t['source'] == 'retention_offers_policy.txt').sum())}/{len(t)}")
    print("per risk band:", dict(Counter(t["band"])))
    print("per action:", dict(Counter(t["action"])))
    print("distinct recommended_action texts:",
          dict(Counter(b["brief"]["recommended_action"] for b in briefs if b["brief"])))
    print(f"rate-limited responses recovered: {STATS['rate_limited']}")


if __name__ == "__main__":
    main()
