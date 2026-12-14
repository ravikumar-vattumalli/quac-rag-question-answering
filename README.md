# Advanced NLP Assignment 1 · PS23
## Part B · Generative question answering with QuAC

| Name | ID | Contribution |
|---|---|---|
| Ravi Kumar Vattumalli | 2025aa05029 | Prepared the QuAC dataset, implemented passage retrieval and answer generation, and recorded the model outputs. |

### Dataset

I kept the questions in their original order because a follow-up such as “Were they ever successful in doing this?” only makes sense in the context of the earlier conversation. Each record contains one question and retains its dialogue and turn IDs.

| QuAC split | Dialogues | Questions | Unanswerable questions |
|---|---:|---:|---:|
| Training | 11,567 | 83,568 | 14,459 |
| Validation | 1,000 | 7,354 | 1,486 |

I removed the trailing `CANNOTANSWER` marker from each passage before retrieval. For the counts above, I classified a question as unanswerable when at least half of its annotations contained that marker. The model never sees these labels.

### How the pipeline answers a question

I divided each passage into 100-word sections with a 25-word overlap so that a sentence near a boundary can appear in both sections. BM25 ranks these sections using the current question and the last two exchanges. Words from earlier exchanges carry less weight. The conversation starts afresh for each dialogue.

The model receives the two highest-ranked sections in their original order. It generates a short answer or returns `Unanswerable`. The script also converts replies beginning with “There is no information provided” or “No, there is no information provided” to the same flag. It saves the original reply alongside the final answer.

### Running the program

Use Python 3.9 or later from this directory. The script downloads both QuAC splits into `data` when you first run the dataset check. To check the dataset counts, run `python3 rag.py --audit`.

With Ollama running locally, run the following commands.

```sh
ollama pull qwen2.5:3b
python3 rag.py --split train --limit 8 --output train_run.jsonl
```

For the full validation split, use `python3 rag.py --split validation --limit 0 --output validation_run.jsonl`. Choose a new output filename for each run to preserve earlier results.

### Sample run

I used the first eight training questions and a local copy of Qwen2.5-0.5B-Instruct (Q4_K_M) for the examples in `sample.log`. Each entry shows the question, retrieved text, model response and final flag. The corresponding records in `sample.jsonl` also include the full passage and retrieval scores.

To repeat this run, place the GGUF model in this directory as `qwen.gguf` and use Python 3.12. The model weights are separate from the assignment files.

```sh
python3 -m pip install llama-cpp-python==0.3.38
python3 rag.py --model qwen.gguf --split train --limit 8 --output local_run.jsonl
```
