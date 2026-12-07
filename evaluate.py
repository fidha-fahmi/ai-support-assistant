"""Run all test messages and report accuracy. Great evidence to show in your demo."""
import json
import os

from core import analyze, load_chunks

here = os.path.dirname(__file__)
chunks = load_chunks(open(os.path.join(here, "faq.md"), encoding="utf-8").read())
tests = json.load(open(os.path.join(here, "test_messages.json"), encoding="utf-8"))

cat_ok = esc_ok = 0
for t in tests:
    r = analyze(t["message"], chunks)
    c_match = r.get("category") == t["expected_category"]
    e_match = r["escalate"] == t["expected_escalate"]
    cat_ok += c_match
    esc_ok += e_match
    print(f"#{t['id']:>2} category {'OK ' if c_match else 'XX '}({r.get('category')} vs {t['expected_category']}) | "
          f"escalate {'OK ' if e_match else 'XX '}({r['escalate']} vs {t['expected_escalate']})")

n = len(tests)
print(f"\nCategory accuracy: {cat_ok}/{n}   Escalation accuracy: {esc_ok}/{n}")
