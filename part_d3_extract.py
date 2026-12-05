"""part_d3_extract.py -- Part D task 3: validated structured extraction with retry and graceful failure.

Run:  python part_d3_extract.py
Writes outputs/ticket_extractions.jsonl
"""
import json
import os
from collections import Counter
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import STATS, call_llm, lc_messages_to_dicts, reset_stats

MAX_PARSE_RETRIES = 2


class TicketRecord(BaseModel):
    """Structured fields extracted from one support ticket."""
    subscriber_id: Optional[str] = Field(default=None, description="Subscriber ID such as TP01234, or null if absent")
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5, description="1 = low, 5 = critical")
    wants_refund: bool


def pydantic_demo():
    """Show coercion and two validation failures on hand-made inputs."""
    print("Pydantic behaviour on hand-made inputs:")
    base = {"subscriber_id": "TP00001", "category": "billing", "urgency": 2, "wants_refund": False}
    r = TicketRecord(**{**base, "urgency": "3"})
    print(f"  urgency='3'        -> accepted, urgency={r.urgency!r} ({type(r.urgency).__name__})")
    for label, bad in [("urgency=9", {"urgency": 9}), ("category='refund'", {"category": "refund"})]:
        try:
            TicketRecord(**{**base, **bad})
        except ValidationError as e:
            err = e.errors()[0]
            print(f"  {label:18s} -> ValidationError field={err['loc'][0]!r} type={err['type']!r} msg={err['msg']!r}")


def build_chain():
    """System message with marker + format instructions (via partial); human message is the bare ticket text."""
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. You extract structured fields from one customer support ticket of a satellite "
                   "TV provider. Use null for a subscriber_id that is not in the ticket. Reply with JSON only.\n"
                   "{format_instructions}"),
        ("human", "{ticket}"),
    ]).partial(format_instructions=parser.get_format_instructions())
    return prompt, parser


def failure_kind(reply):
    """Classify a failed reply: 'not valid JSON' or 'valid JSON that breaks the schema'."""
    try:
        json.loads(reply)
        return "schema"
    except json.JSONDecodeError:
        return "not_json"


def extract(ticket, prompt, parser):
    """Run one ticket through prompt -> LLM -> parser, retrying up to MAX_PARSE_RETRIES times on parse failure."""
    messages = lc_messages_to_dicts(prompt.invoke({"ticket": ticket}))
    failures = []
    for attempt in range(1, MAX_PARSE_RETRIES + 2):
        reply = call_llm(messages)
        try:
            return {"status": "valid", "attempts": attempt, "record": parser.parse(reply), "failures": failures}
        except OutputParserException as e:
            failures.append({"reply": reply, "kind": failure_kind(reply), "error": str(e).splitlines()[0]})
            messages = messages + [{"role": "assistant", "content": reply},
                                   {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
    return {"status": "manual_review", "attempts": MAX_PARSE_RETRIES + 1, "record": None, "failures": failures}


def main():
    """Process all 150 tickets and report."""
    pydantic_demo()
    tickets = pd.read_csv("data/raw/tickets.csv")
    prompt, parser = build_chain()
    mock_llm.reset(); reset_stats()
    results = []
    for _, t in tickets.iterrows():
        res = extract(t["text"], prompt, parser)
        res["ticket_id"] = t["ticket_id"]
        results.append(res)
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ticket_extractions.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            rec = json.loads(r["record"].model_dump_json()) if r["record"] else None
            f.write(json.dumps({"ticket_id": r["ticket_id"], "status": r["status"], "attempts": r["attempts"],
                                "record": rec}) + "\n")
    print("\nwrote outputs/ticket_extractions.jsonl")

    outcome = Counter((r["status"], r["attempts"]) for r in results)
    print("\noutcomes:")
    print(f"  valid on first attempt   {outcome[('valid', 1)]}")
    print(f"  valid after one retry    {outcome[('valid', 2)]}")
    print(f"  valid after two retries  {outcome[('valid', 3)]}")
    print(f"  manual_review            {sum(1 for r in results if r['status'] == 'manual_review')}"
          f"  {[r['ticket_id'] for r in results if r['status'] == 'manual_review']}")
    first = [r["failures"][0] for r in results if r["failures"]]
    print(f"\nfirst-attempt failures: {len(first)}")
    nj = [f for f in first if f["kind"] == "not_json"]
    sc = [f for f in first if f["kind"] == "schema"]
    print(f"  not valid JSON: {len(nj)}  (chatty prose {sum(f['reply'].startswith('Sure!') for f in nj)}, "
          f"unreadable ticket {sum(f['reply'].startswith('I am unable') for f in nj)})")
    print(f"  valid JSON breaking schema: {len(sc)}  (urgency out of range "
          f"{sum(json.loads(f['reply']).get('urgency') not in range(1, 6) for f in sc)}, category outside list "
          f"{sum(json.loads(f['reply']).get('category') not in ('billing', 'signal', 'plan_change', 'cancellation', 'other') for f in sc)})")
    print(f"rate-limited responses recovered: {STATS['rate_limited']}")
    valid = [r["record"] for r in results if r["record"]]
    print(f"\namong {len(valid)} valid records: wants_refund true {sum(v.wants_refund for v in valid)}, "
          f"null subscriber_id {sum(v.subscriber_id is None for v in valid)}")
    print("category counts:", dict(Counter(v.category for v in valid)))
    print("urgency counts:", dict(sorted(Counter(v.urgency for v in valid).items())))
    print("\nexample chatty failure:", first[[f['kind'] for f in first].index('not_json')]["reply"][:120])


if __name__ == "__main__":
    main()
