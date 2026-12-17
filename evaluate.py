"""Assignment 1, Part B: Faithfulness (LLM-as-a-Judge) and Answer Relevance."""
import argparse
import csv
import json
import re
import urllib.request

FAITH = """You check whether an answer is grounded in the excerpts. Do not use outside knowledge.
Split the answer into separate factual claims. A claim is supported only if the excerpts state or directly imply it.
Return JSON: {{"claims": [{{"claim": "...", "supported": true}}]}}

Excerpts:
{evidence}

Answer: {answer}"""

RELEVANCE = """Rate how directly the answer addresses the current question. Ignore whether it is factually true.
The earlier questions are only for resolving words such as "they" or "there".
5 = direct and concise, 4 = direct with minor extras, 3 = partial, 2 = same topic but misses the question, 1 = unrelated.
Return JSON: {{"reason": "...", "score": 1}}

Earlier questions: {history}
Current question: {question}
Answer: {answer}"""


def ask(model, prompt):
    body = dict(model=model, prompt=prompt, stream=False, format="json",
                options=dict(temperature=0, num_ctx=4096, num_predict=512))
    req = urllib.request.Request("http://localhost:11434/api/generate",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.loads(json.load(response)["response"])


def repetition(text):
    """Share of repeated word bigrams: 0 means no repeated phrasing."""
    words = re.findall(r"\w+", text.lower())
    grams = list(zip(words, words[1:]))
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def score(row, judge):
    claims = judge(FAITH.format(evidence=row["evidence"], answer=row["answer"]))["claims"]
    faith = sum(c["supported"] is True for c in claims) / len(claims) if claims else None
    verdict = judge(RELEVANCE.format(history="; ".join(q for q, _ in row["history"]) or "(none)",
                                     question=row["question"], answer=row["answer"]))
    rating = min(5, max(1, int(verdict["score"])))
    relevance = (rating - 1) / 4 * (1 - repetition(row["answer"]))
    return dict(faithfulness=faith, relevance=relevance, claims=claims, reason=verdict.get("reason", ""))


def mean(values):
    values = [v for v in values if v is not None]
    return f"{sum(values) / len(values):.3f} (n={len(values)})" if values else "n/a"


def evaluate(rows, judge):
    results = []
    for i, row in enumerate(rows, 1):
        # Abstentions make no claims, so they are scored against the gold labels instead.
        extra = {} if row["predicted_unanswerable"] else score(row, judge)
        results.append(dict(row, **extra))
        print(f"[{i}/{len(rows)}] Q: {row['question']}\n  A: {row['answer']}\n"
              f"  faithfulness={extra.get('faithfulness')} relevance={extra.get('relevance')}", flush=True)
    return results


def summary(results):
    tp = sum(r["predicted_unanswerable"] and r["gold_unanswerable"] for r in results)
    predicted = sum(r["predicted_unanswerable"] for r in results)
    gold = sum(r["gold_unanswerable"] for r in results)
    precision = tp / predicted if predicted else 0.0
    recall = tp / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    accuracy = sum(r["predicted_unanswerable"] == r["gold_unanswerable"] for r in results) / len(results)
    return "\n".join([
        f"Questions: {len(results)}",
        f"Faithfulness (answered only): {mean(r.get('faithfulness') for r in results)}",
        f"Answer relevance (answered only): {mean(r.get('relevance') for r in results)}",
        f"Unanswerable precision {precision:.3f}, recall {recall:.3f}, F1 {f1:.3f}, accuracy {accuracy:.3f}",
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions")
    parser.add_argument("--judge", default="llama3.1:8b")
    args = parser.parse_args()
    with open(args.predictions, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    results = evaluate(rows, lambda p: ask(args.judge, p))
    with open("eval_results.jsonl", "w", encoding="utf-8") as out:
        out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
    with open("human_review.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["question", "answer", "judge_faithfulness", "judge_relevance",
                         "human_faithfulness", "human_relevance"])
        writer.writerows([r["question"], r["answer"], r.get("faithfulness"), r.get("relevance"), "", ""]
                         for r in results)
    report = f"Judge model: {args.judge}\n" + summary(results)
    with open("eval_summary.txt", "w", encoding="utf-8") as out:
        out.write(report + "\n")
    print("\n" + report)