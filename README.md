# Long Document Summarization & Context Window Management with a Local LLM

NLP course, Project III. A research paper that is much longer than the model's context window is summarized with a **Map-Reduce** pipeline on a local LLM (Ollama, `llama3.2:3b`, Q4_K_M). The result is compared with a **truncated-beginning baseline** using ROUGE-1/2/L against a human-written reference summary. No cloud APIs are used.

## Document and reference

| Item | Value |
|---|---|
| Document | *Nearest-Neighbourless Asymptotically Optimal Motion Planning with Fully Connected Informed Trees (FCIT\*)*, Wilson et al., ICRA 2025, [arXiv:2411.17902v2](https://arxiv.org/abs/2411.17902v2) |
| Input (`data/doc.txt`) | Sections I–VI of the paper; abstract, figures, tables, algorithm boxes, footnotes and references removed; formulas kept as LaTeX text |
| Reference (`data/reference.txt`) | The authors' abstract (human-written, 159 words) |
| Document length | **5213 tokens** (Llama 3.2 tokenizer) = 2.5x `num_ctx` |

## Reproducibility

| Item | Value |
|---|---|
| Model | `llama3.2:3b` (3.2B, **Q4_K_M**) |
| Model max. context | 131,072 tokens (128K) |
| Ollama | 0.40.22 |
| Context length (`num_ctx`) | **2048** |
| Max output tokens (`num_predict`) | 400 |
| Temperature / seed | 0.0 / 42 |
| Token counting | `unsloth/Llama-3.2-3B-Instruct` tokenizer (same vocabulary as the Ollama model) |
| Hardware | MacBook Air M2, 8 GB RAM |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2:3b
```

## Run

| Step | Command | Output |
|---|---|---|
| Build `doc.txt` and `reference.txt` from arXiv HTML | `python prepare_doc.py` | `data/` |
| Map-Reduce + baseline + ROUGE, chunk 1000 | `python p3_summarize.py --doc data/doc.txt --ref data/reference.txt --chunk 1000` | `results/run_chunk1000.json` |
| Same, chunk 600 | `python p3_summarize.py --doc data/doc.txt --ref data/reference.txt --chunk 600` | `results/run_chunk600.json` |
| Experiment B1: whole document in one call (overflow) | `python experiments.py b1` | console |
| Experiment F1: shuffled Reduce order | `python experiments.py f1 --run results/run_chunk1000.json` | `results/f1_shuffle_run_chunk1000.json` |

## Pipeline

1. **Token counting**: exact count with the Llama 3.2 tokenizer.
2. **Chunking**: paragraphs are packed greedily up to `--chunk` tokens; a paragraph longer than the limit is split into sentences. A sentence is never cut in the middle.
3. **Map**: each chunk is summarized in 4–6 sentences (`MAP_PROMPT`).
4. **Reduce**: the ordered chunk summaries (`[Part i]`) are merged into one 150–200 word summary (`REDUCE_PROMPT`). If they do not fit into the window, they are reduced recursively in groups.
5. **Baseline**: the first `num_ctx − 700` = 1348 tokens of the document are summarized in one call.
6. **Evaluation**: ROUGE-1/2/L F1 (`rouge-score`, stemming on) and a position check (beginning / middle / end third of the document) for Lost in the Middle.

Chatty openings such as *"Here is a concise summary..."* are removed by `strip_preamble()`; the raw output is still saved in the JSON files (`raw`).

## Results

| Run | Chunks | ROUGE-1 | ROUGE-2 | ROUGE-L | Time | Summary sentences from beginning / middle / end |
|---|---|---|---|---|---|---|
| Map-Reduce, chunk 1000 | 6 | 0.512 | 0.166 | 0.183 | 49.9 s | 2 / 2 / 2 |
| Map-Reduce, chunk 600 | 11 | 0.480 | 0.108 | 0.240 | 64.4 s | 2 / 1 / 2 |
| Map-Reduce, chunk 1000, without `strip_preamble` | 6 | 0.467 | 0.140 | 0.200 | 53.0 s | 2 / 2 / 3 |
| Truncated baseline (first 1348 tokens) | 1 | 0.541 | 0.195 | 0.306 | 6–11 s | 7 / 0 / 0 |

The baseline scores higher on ROUGE because the reference (abstract) mostly repeats the Introduction, which is exactly what the baseline sees. The position check shows that the baseline covers only the beginning, while Map-Reduce covers all three parts.

## Files

| File | Purpose |
|---|---|
| `prepare_doc.py` | Downloads the arXiv HTML and writes `data/doc.txt` and `data/reference.txt` |
| `p3_summarize.py` | Token counting, chunking, Map-Reduce, baseline, ROUGE, Lost-in-the-Middle check |
| `experiments.py` | Defense experiments B1 (input longer than `num_ctx`) and F1 (shuffled Reduce order) |
| `results/*.json` | All model outputs, timings, settings and scores per run |
| `report.pdf` | Technical report |
