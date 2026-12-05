"""part_d1_client_demo.py -- Part D task 1: demonstrations of llm_client.call_llm against the offline mock.

Run:  python part_d1_client_demo.py
"""
import mock_llm
from llm_client import STATS, LLMError, build_payload, call_llm, reset_stats

SYSTEM = {"role": "system", "content": "You are a helpful assistant."}


def section(title):
    """Print a section header."""
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def main():
    """Run the four demonstrations."""
    section("(a) 401 without Authorization header, 404 for a wrong URL")
    mock_llm.reset()
    payload = build_payload([SYSTEM, {"role": "user", "content": "hello"}])
    r = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"}, json=payload)
    print("raw post, no Authorization header ->", r.status_code, r.json()["error"]["message"])
    mock_llm.reset()
    r = mock_llm.post(mock_llm.URL.replace("completions", "complete"), headers={"Authorization": "Bearer x"}, json=payload)
    print("raw post, wrong URL               ->", r.status_code, r.json()["error"]["message"])
    for label, kw in [("no Authorization", {"headers": {"Content-Type": "application/json"}}),
                      ("wrong URL", {"url": "https://openrouter.ai/api/v1/chat/complete"})]:
        mock_llm.reset(); reset_stats()
        try:
            call_llm(payload["messages"], **kw)
        except LLMError as e:
            print(f"call_llm, {label:16s} -> raises LLMError({e}); posts used: {STATS['posts']} (no retry)")

    section("(b) max_tokens=3 -> finish_reason 'length'")
    mock_llm.reset()
    text, meta = call_llm([SYSTEM, {"role": "user", "content": "Tell me what you can do."}], max_tokens=3, return_meta=True)
    print(f"text={text!r}  finish_reason={meta['finish_reason']!r}")

    section("(c) the model has no memory")
    mock_llm.reset()
    print("alone:        ", call_llm([SYSTEM, {"role": "user", "content": "What is my name?"}]))
    mock_llm.reset()
    print("with history: ", call_llm([SYSTEM, {"role": "user", "content": "My name is Asha."},
                                      {"role": "assistant", "content": "Nice to meet you, Asha."},
                                      {"role": "user", "content": "What is my name?"}]))

    section("(d) 30 calls in a loop -> rate limits recovered by retry")
    mock_llm.reset(); reset_stats()
    ok = sum(1 for i in range(30) if call_llm([SYSTEM, {"role": "user", "content": f"ping {i}"}]))
    print(f"successful calls {ok}; rate-limited responses recovered {STATS['rate_limited']}; "
          f"total posts {STATS['posts']} (mock counter {mock_llm._state['calls']})")


if __name__ == "__main__":
    main()
