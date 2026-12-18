# Advanced NLP Assignment 1 · PS23
## Part B · Generative question answering (RAG) with QuAC

| Name | ID | Contribution |
|---|---|---|
| Ravi Kumar Vattumalli | 2025aa05029 | Prepared the QuAC dataset, implemented passage retrieval and answer generation, and recorded the first sample outputs. |
| Deepika S | 2025aa05609 | Implemented the Faithfulness and Answer Relevance judges, ran the pipeline and evaluation on the BITS Virtual Lab, and recorded the results. |

### Dataset

The data is QuAC v0.2 (the `allenai/quac` dataset), downloaded from the original QuAC release files. I kept the questions in their original order because a follow-up such as “Were they ever successful in doing this?” only makes sense in the context of the earlier conversation. Each record contains one question and retains its dialogue and turn IDs.

| QuAC split | Dialogues | Questions | Unanswerable questions |
|---|---:|---:|---:|
| Training | 11,567 | 83,568 | 14,459 |
| Validation | 1,000 | 7,354 | 1,486 |

I removed the trailing `CANNOTANSWER` marker from each passage before retrieval. For the counts above, I classified a question as unanswerable when at least half of its annotations contained that marker. The model never sees these labels.

### How the pipeline answers a question

I divided each passage into 100-word sections with a 25-word overlap so that a sentence near a boundary can appear in both sections. BM25 ranks these sections using the current question and the last two exchanges. Words from earlier exchanges carry less weight. The conversation starts afresh for each dialogue.

The model receives the two highest-ranked sections in their original order. It generates a short answer or returns `Unanswerable`. The script also converts replies beginning with “There is no information provided” or “No, there is no information provided” to the same flag. It saves the original reply alongside the final answer.

### How the answers are evaluated

`evaluate.py` reads the file written by `rag.py` and scores each answered question with a local judge model served by Ollama. The judge runs at temperature 0 and returns JSON.

**Faithfulness (groundedness).** The judge splits the answer into separate factual claims and marks each one as supported or unsupported by the retrieved excerpts the generator saw, without using outside knowledge. The score for an answer is the share of supported claims, so 1.0 means every claim is grounded and 0.0 means none is.

**Answer relevance.** The judge sees only the current question, the earlier questions (to resolve words such as “they”) and the answer. It does not see the passage, so the score does not depend on the context source. It rates the answer from 1 to 5: a direct answer scores highest, and an answer on the same topic that misses the question scores low. The rating is rescaled to 0 to 1 and multiplied by one minus the share of repeated word pairs in the answer, which penalises redundant or circular phrasing.

**Unanswerable questions.** An answer of “Unanswerable” makes no claims, so it is not scored for faithfulness or relevance. These cases are instead compared with the gold labels using precision, recall, F1 and accuracy.

**Human check.** The script writes `human_review.csv` with the judge scores beside empty columns for my own ratings, so the judge can be compared with human judgement.

### Running the program

Use Python 3.9 or later from this directory. The script downloads both QuAC splits into `data` when you first run the dataset check. To check the dataset counts, run `python3 rag.py --audit`. To run the tests, use `python3 -m unittest test_rag -v`.

With Ollama running locally (on the BITS Virtual Lab it was installed in the home folder, without administrator rights), run the following commands.

```sh
ollama pull qwen2.5:3b
ollama pull llama3.1:8b
python3 rag.py --split validation --limit 100 --output validation_run.jsonl
python3 evaluate.py validation_run.jsonl --judge llama3.1:8b
```

`qwen2.5:3b` answers the questions and `llama3.1:8b` judges them, so the model is not marking its own work. For the full validation split, use `--limit 0`. Choose a new output filename for each run, because `rag.py` refuses to overwrite an existing file. `evaluate.py` writes `eval_results.jsonl`, `eval_summary.txt` and `human_review.csv`.

### Results

Evaluation run: the first 100 validation questions, `k = 2`, answered by Qwen2.5-3B and judged by Llama 3.1 8B.

| Measure | Score |
|---|---|
| Faithfulness (answered questions) | 0.810 (60 answers) |
| Answer relevance (answered questions) | 0.212 (60 answers) |
| Unanswerable precision | 0.325 (13 of 40 flagged) |
| Unanswerable recall | 0.619 (13 of 21 gold) |
| Unanswerable F1 | 0.426 |
| Unanswerable accuracy | 0.650 (65 of 100) |

The full output is in `eval_log.txt` and `eval_summary.txt`. Per-question scores, claims and judge comments are in `eval_results.jsonl`.

### Analysis

**Unanswerable detection.** The model flagged 40 of the 100 questions as unanswerable, but only 21 are unanswerable in the gold labels. It caught 13 of those 21 (recall 0.619), yet 27 of its 40 flags were wrong (precision 0.325). The prompt tells the model to reply `Unanswerable` whenever the two retrieved sections do not support an answer, so it also abstains when retrieval misses the right section. Since only two 100-word sections are passed in, better retrieval or a larger `k` is the first thing to try.

**Faithfulness.** Of the 60 answered questions, 81% of the claims were judged supported by the retrieved text, so most answers stay within the evidence. The unsupported 19% are the cases to read in `eval_results.jsonl`, since the judge lists each claim it rejected.

**Answer relevance.** The mean of 0.212 is low. The score is rescaled from a 1 to 5 rating, so it corresponds to ratings of mostly 1 or 2. This may reflect weak answers, but it may also mean that the 8B judge is strict or that its prompt example anchored it towards low ratings. I did not re-run the judge to separate these, so this score should be read with caution.

[Add after the human check: how closely the judge agreed with my ratings and the main failure cases.]

### Files

| File | Purpose |
|---|---|
| `rag.py` | Dataset preparation, retrieval, answer generation |
| `evaluate.py` | Faithfulness and Answer Relevance judges, unanswerable metrics |
| `prompt.txt` | Prompt template for the generator |
| `test_rag.py` | Tests for dialogue handling and retrieval |
| `validation_run.jsonl`, `validation_run.log` | Generated answers for the evaluation run |
| `eval_results.jsonl`, `eval_summary.txt`, `eval_log.txt` | Judge outputs and scores |
| `human_review.csv` | Judge scores beside my own ratings |
| `sample.log`, `sample.jsonl` | Earlier eight-question sample from Qwen2.5-0.5B-Instruct (Q4_K_M) |

### Earlier sample run

The first eight training questions were run with a local copy of Qwen2.5-0.5B-Instruct (Q4_K_M) for the examples in `sample.log`. Each entry shows the question, retrieved text, model response and final flag. The corresponding records in `sample.jsonl` also include the full passage and retrieval scores. To repeat this run, place the GGUF model in this directory as `qwen.gguf` and use Python 3.12. The model weights are separate from the assignment files.

```sh
python3 -m pip install llama-cpp-python==0.3.38
python3 rag.py --model qwen.gguf --split train --limit 8 --output local_run.jsonl
```
