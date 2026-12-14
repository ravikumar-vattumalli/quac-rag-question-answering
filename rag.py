"""Advanced NLP Assignment 1, Part B: Generative QA on QuAC.
Ravi Kumar Vattumalli | 2025aa05029"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import urllib.request

ROOT = Path(__file__).resolve().parent
FILES = {"train": "train_v0.2.json", "validation": "val_v0.2.json"}


def load(split):
    path = ROOT / "data" / FILES[split]
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve("https://s3.amazonaws.com/my89public/quac/" + path.name, tmp)
        json.loads(tmp.read_bytes())
        tmp.replace(path)
    return json.loads(path.read_bytes())["data"]


def turns(split):
    for article in load(split):
        for p in article["paragraphs"]:
            passage = p["context"].rstrip().removesuffix("CANNOTANSWER").strip()
            for i, q in enumerate(p["qas"]):
                refs = [a["text"].strip() for a in q["answers"]]
                if not refs:
                    raise ValueError("Missing annotations for " + q["id"])
                yield dict(split=split, dialogue_id=p["id"], turn_id=q["id"], turn=i,
                           title=article["title"], section=article["section_title"],
                           context=passage, question=q["question"].strip(),
                           gold_unanswerable=2 * refs.count("CANNOTANSWER") >= len(refs))


def audit():
    ids = set()
    for split in FILES:
        counts = Counter()
        dialogues = set()
        for row in turns(split):
            assert row["turn_id"] not in ids
            assert row["context"] and row["question"] and "CANNOTANSWER" not in row["context"]
            ids.add(row["turn_id"])
            dialogues.add(row["dialogue_id"])
            counts[row["gold_unanswerable"]] += 1
        print(f"{split}: {len(dialogues):,} dialogues, {sum(counts.values()):,} questions, "
              f"{counts[True]:,} unanswerable")


def tokens(s):
    return re.findall(r"\w+", s.lower())


def retrieve(context, question, history, k):
    # Overlap windows so that evidence near a boundary can appear together.
    words = context.split()
    chunks = []
    for start in range(0, len(words), 75):
        chunks.append(" ".join(words[start:start+100]))
        if start + 100 >= len(words):
            break
    docs = [Counter(tokens(c)) for c in chunks]
    df = Counter(t for d in docs for t in d)
    avg = sum(sum(doc.values()) for doc in docs) / len(docs)
    query = Counter(tokens(question))
    for q, a in history:
        for t in set(tokens(q + " " + a)):
            query[t] += 0.25

    def bm25(d):
        norm = 1.5 * (0.25 + 0.75 * sum(d.values()) / avg)
        return sum(weight * math.log((len(docs)+1)/(df[t]+0.5)) * 2.5*d[t]/(d[t]+norm)
                   for t, weight in query.items() if d[t])

    ranked = sorted(range(len(docs)), key=lambda i: bm25(docs[i]), reverse=True)
    return [{"index": i, "text": chunks[i], "score": bm25(docs[i])} for i in ranked[:k]]


def generator(model):
    if model.endswith(".gguf"):
        from llama_cpp import Llama
        llm = Llama(model_path=model, n_ctx=4096, n_gpu_layers=0, verbose=False)

        def generate(prompt):
            result = llm.create_chat_completion(messages=[dict(role="user", content=prompt)],
                                                temperature=0, max_tokens=96)
            return result["choices"][0]["message"]["content"]
    else:
        def generate(prompt):
            body = dict(model=model, prompt=prompt, stream=False,
                        options=dict(temperature=0, num_predict=96, num_ctx=4096))
            req = urllib.request.Request("http://localhost:11434/api/generate",
                                         json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as response:
                return json.load(response)["response"]
    return generate


def run(rows, generate, template, k):
    # Only previous model responses are available at prediction time.
    history = []
    for row in rows:
        if row["turn"] == 0:
            history = []
        recent = history[-2:]
        question = row["question"]
        hits = retrieve(row["context"], question, recent, k)
        evidence = "\n\n".join(h["text"] for h in sorted(hits, key=lambda h: h["index"]))
        prompt = template.format(title=row["title"], section=row["section"],
                                 history="\n".join(f"Q: {q}\nA: {a}" for q, a in recent) or "(none)",
                                 evidence=evidence, question=question)
        raw = generate(prompt).strip()
        if not raw:
            raise ValueError("Empty model output for " + row["turn_id"])
        flag = bool(re.fullmatch(r"Unanswerable[.!]?", raw, re.I) or
                    re.match(r"^(?:No,\s*)?there is no information provided\b", raw, re.I))
        answer = "Unanswerable" if flag else raw
        yield dict(row, history=recent, retrieved=hits, evidence=evidence, prompt=prompt,
                   raw_response=raw, answer=answer, predicted_unanswerable=flag)
        history.append((question, raw))


def format_result(result):
    return "\n".join([
        f"Dialogue {result['dialogue_id']} | Question {result['turn'] + 1}",
        "-" * 64, result["prompt"].strip(), "",
        "Model response", result["raw_response"], "",
        "Final answer", result["answer"],
        "Unanswerable flag: " + str(result["predicted_unanswerable"]), ""
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--split", choices=FILES, default="train")
    parser.add_argument("--limit", type=int, default=8, help="turns, 0 for entire split")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--output", default="predictions.jsonl")
    args = parser.parse_args()
    if args.audit:
        audit()
        raise SystemExit
    if args.k < 1 or args.limit < 0:
        parser.error("Use positive k and nonnegative limit")
    from itertools import islice
    rows = islice(turns(args.split), args.limit or None)
    template = (ROOT / "prompt.txt").read_text()
    generate = generator(args.model)
    with open(args.output, "x", encoding="utf-8") as out:
        for result in run(rows, generate, template, args.k):
            result.update(model=Path(args.model).name, k=args.k)
            print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
            print(format_result(result), flush=True)
