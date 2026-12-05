"""part_d2_classify.py -- Part D task 2: prompt design and few-shot ticket classification with LangChain.

Run:  python part_d2_classify.py
Writes outputs/ticket_classification.csv
"""
import os

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import mock_llm
from llm_client import STATS, llm_from_prompt, reset_stats

LABELS = ["billing", "signal", "plan_change", "cancellation"]
WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support-desk triage assistant for a satellite TV and broadband provider. "
          "Your task is to read one customer ticket and assign it to exactly one category. "
          "Allowed labels: billing, signal, plan_change, cancellation. "
          "Respond with only the label, in lower case, with no other words or punctuation. "
          "Do not create new labels; if unsure, choose the closest of the four allowed labels.")


def few_shot_prompt(examples):
    """Strong prompt + labelled examples in the exact 'Ticket: ...\\nLabel: ...' format."""
    shots = "\n\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(examples["text"], examples["label"]))
    return STRONG + "\n\nExamples:\n\n" + shots


def make_chain(system_text):
    """prompt | llm function | StrOutputParser()."""
    prompt = ChatPromptTemplate.from_messages([("system", system_text.replace("{", "{{").replace("}", "}}")),
                                               ("human", "{ticket}")])
    return prompt | llm_from_prompt | StrOutputParser()


def run(chain, texts):
    """Classify every ticket after mock_llm.reset(); return outputs and recovered rate limits."""
    mock_llm.reset(); reset_stats()
    outs = [chain.invoke({"ticket": t}).strip() for t in texts]
    return outs, STATS["rate_limited"]


def main():
    """Run the three prompts and report."""
    tickets = pd.read_csv("data/raw/tickets.csv")
    readable = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
    examples = pd.read_csv("data/raw/few_shot_examples.csv")
    print(f"readable tickets: {len(readable)} (dropped {len(tickets) - len(readable)} unreadable)")

    results, rows = {}, []
    for name, sys in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", few_shot_prompt(examples))]:
        outs, rl = run(make_chain(sys), readable["text"].tolist())
        results[name] = outs
        valid = sum(o in LABELS for o in outs)
        correct = sum(o == t for o, t in zip(outs, readable["true_category"]))
        rows.append({"prompt": name, "valid_labels": valid, "correct": correct,
                     "accuracy_pct": round(100 * correct / len(readable), 2), "rate_limits_recovered": rl})
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nexample weak output:", repr(results["weak"][0]))

    out = pd.DataFrame({"ticket_id": readable["ticket_id"], "true_category": readable["true_category"],
                        "zero_shot": results["zero_shot"], "few_shot": results["few_shot"]})
    os.makedirs("outputs", exist_ok=True)
    out.to_csv("outputs/ticket_classification.csv", index=False)
    print("\nwrote outputs/ticket_classification.csv")

    wrong = out[out["few_shot"] != out["true_category"]].merge(readable[["ticket_id", "text"]], on="ticket_id")
    print(f"\nfew-shot still wrong ({len(wrong)}):")
    for _, r in wrong.iterrows():
        print(f"  {r['ticket_id']} true={r['true_category']:13s} few_shot={r['few_shot']:13s} | {r['text']}")
    zs_wrong = out[out["zero_shot"] != out["true_category"]]
    print("\nzero-shot errors by true category:", zs_wrong["true_category"].value_counts().to_dict())


if __name__ == "__main__":
    main()
