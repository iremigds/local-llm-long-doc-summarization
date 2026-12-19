"""
NLP Project III - Long Document Summarization & Context Window Management
Map-Reduce summarization with a local Ollama model + truncated baseline + ROUGE.

Usage:
    python p3_summarize.py --doc data/doc.txt --ref data/reference.txt --chunk 1000
    python p3_summarize.py --doc data/doc.txt --ref data/reference.txt --chunk 600   # rerun, compare ROUGE

Requirements:
    pip install ollama rouge-score transformers
"""
import argparse, json, re, time, subprocess, urllib.request
from pathlib import Path

import ollama
from rouge_score import rouge_scorer
from transformers import AutoTokenizer

# ---------------- Config ----------------
MODEL = "llama3.2:3b"
NUM_CTX = 2048          # context window passed to Ollama (model max is 128k); override with --num_ctx
SEED = 42
TEMPERATURE = 0.0
NUM_PREDICT = 400       # max tokens generated per call
# Llama 3.2 tokenizer (non-gated mirror) -> exact token counts for the same vocab Ollama uses
TOKENIZER = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-3B-Instruct")

MAP_PROMPT = (
    "You are summarizing part {i} of {n} of a long document.\n"
    "Write a concise summary (4-6 sentences) of the text below. Keep key facts, names, "
    "numbers and conclusions. Use only information in the text; do not add anything.\n\n"
    "TEXT:\n{chunk}\n\nSUMMARY:"
)
REDUCE_PROMPT = (
    "Below are summaries of consecutive parts of one long document, in order.\n"
    "Combine them into a single coherent summary of the whole document (one paragraph, "
    "about 150-200 words). Cover the beginning, middle and end. Remove repetition. "
    "Use only information in the summaries; do not add anything.\n\n"
    "PART SUMMARIES:\n{summaries}\n\nFINAL SUMMARY:"
)
BASELINE_PROMPT = (
    "Summarize the following document in one paragraph of about 150-200 words. "
    "Use only information in the text.\n\nTEXT:\n{chunk}\n\nSUMMARY:"
)


def n_tokens(text: str) -> int:
    return len(TOKENIZER.encode(text, add_special_tokens=False))


# ---------------- Chunking ----------------
def split_sentences(paragraph: str):
    return [s for s in re.split(r"(?<=[.!?])\s+", paragraph.strip()) if s]


def chunk_document(text: str, max_tokens: int):
    """Semantic chunking: pack whole paragraphs; split oversized paragraphs by sentence.
    A sentence is never cut in the middle."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units = []
    for p in paragraphs:
        if n_tokens(p) <= max_tokens:
            units.append(p)
        else:
            units.extend(split_sentences(p))

    chunks, current, current_len = [], [], 0
    for u in units:
        u_len = n_tokens(u)
        if current and current_len + u_len > max_tokens:   # chunk is full -> close it
            chunks.append("\n\n".join(current))
            current, current_len = [], 0
        current.append(u)
        current_len += u_len
    if current:
        chunks.append("\n\n".join(current))
    return chunks


# ---------------- LLM call ----------------
def strip_preamble(text: str) -> str:
    """Remove chatty first lines like 'Here is a concise summary of the text:'."""
    lines = text.strip().split("\n")
    first = lines[0].strip()
    if re.match(r"^(here is|here's|sure|below is)", first, re.I) and first.endswith(":"):
        lines = lines[1:]
    return "\n".join(lines).strip()


def generate(prompt: str):
    t0 = time.time()
    r = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"num_ctx": NUM_CTX, "seed": SEED, "temperature": TEMPERATURE,
                 "num_predict": NUM_PREDICT},
    )
    return {
        "text": strip_preamble(r.message.content),
        "raw": r.message.content,
        "prompt_tokens": r.prompt_eval_count,
        "output_tokens": r.eval_count,
        "seconds": round(time.time() - t0, 2),
    }


# ---------------- Map-Reduce ----------------
def map_reduce(chunks, reduce_budget: int):
    maps = []
    for i, c in enumerate(chunks, 1):
        out = generate(MAP_PROMPT.format(i=i, n=len(chunks), chunk=c))
        print(f"\n--- MAP {i}/{len(chunks)} ({out['prompt_tokens']} in, {out['seconds']}s) ---\n{out['text']}")
        maps.append(out)

    summaries = [m["text"] for m in maps]
    level = 1
    # If combined summaries do not fit, reduce recursively in groups (Defense F4)
    while n_tokens("\n\n".join(summaries)) > reduce_budget:
        print(f"\n[Reduce level {level}] combined summaries too long -> grouping")
        groups = chunk_document("\n\n".join(summaries), reduce_budget)
        summaries = [generate(REDUCE_PROMPT.format(summaries=g))["text"] for g in groups]
        level += 1

    joined = "\n\n".join(f"[Part {i}] {s}" for i, s in enumerate(summaries, 1))
    final = generate(REDUCE_PROMPT.format(summaries=joined))
    print(f"\n=== FINAL SUMMARY ({final['seconds']}s) ===\n{final['text']}")
    return maps, final


def baseline(text: str, budget: int):
    ids = TOKENIZER.encode(text, add_special_tokens=False)[:budget]
    truncated = TOKENIZER.decode(ids)
    out = generate(BASELINE_PROMPT.format(chunk=truncated))
    print(f"\n=== BASELINE (first {budget} tokens, {out['seconds']}s) ===\n{out['text']}")
    return out


# ---------------- Evaluation ----------------
SCORER = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def rouge(pred: str, ref: str):
    s = SCORER.score(ref, pred)
    return {k: round(v.fmeasure, 4) for k, v in s.items()}


def position_coverage(summary: str, doc: str):
    """Lost-in-the-Middle check: split the document into thirds (beginning/middle/end)
    and measure how much of each third's content the summary recalls (ROUGE-1 recall),
    plus which third each summary sentence comes from."""
    ids = TOKENIZER.encode(doc, add_special_tokens=False)
    k = len(ids) // 3
    parts = {name: TOKENIZER.decode(ids[a:b]) for name, (a, b) in
             {"beginning": (0, k), "middle": (k, 2 * k), "end": (2 * k, len(ids))}.items()}
    recall = {n: round(SCORER.score(p, summary)["rouge1"].precision, 4) for n, p in parts.items()}
    # note: score(target=part, prediction=summary).precision = share of summary words found in that part
    attribution = {n: 0 for n in parts}
    for sent in split_sentences(summary):
        best = max(parts, key=lambda n: SCORER.score(parts[n], sent)["rougeL"].precision)
        attribution[best] += 1
    return {"summary_word_share_per_part": recall, "sentences_attributed": attribution}


def check_facts(summary: str, facts_path: Path):
    """Optional manual key facts: facts.json = [{"part":"middle","fact":"...","keywords":["x","y"]}]"""
    if not facts_path.exists():
        return None
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    low = summary.lower()
    for f in facts:
        f["found"] = all(kw.lower() in low for kw in f["keywords"])
    return facts


def env_info():
    try:
        with urllib.request.urlopen("http://localhost:11434/api/version") as r:
            version = json.load(r)["version"]
    except Exception:
        version = subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip()
    d = ollama.show(MODEL).details
    return {"model": MODEL, "quantization": d.quantization_level, "parameter_size": d.parameter_size,
            "ollama_version": version, "num_ctx": NUM_CTX, "seed": SEED,
            "temperature": TEMPERATURE, "num_predict": NUM_PREDICT}


# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--chunk", type=int, default=1000, help="max tokens per chunk")
    ap.add_argument("--facts", default="data/facts.json")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--num_ctx", type=int, default=NUM_CTX)
    args = ap.parse_args()
    globals()["NUM_CTX"] = args.num_ctx

    doc = Path(args.doc).read_text(encoding="utf-8")
    ref = Path(args.ref).read_text(encoding="utf-8")
    info = env_info()
    doc_tokens = n_tokens(doc)
    print(json.dumps(info, indent=2))
    print(f"\nDocument tokens: {doc_tokens}  |  num_ctx: {NUM_CTX}  |  ratio: {doc_tokens / NUM_CTX:.1f}x")

    chunks = chunk_document(doc, args.chunk)
    print(f"Chunk size: {args.chunk} -> {len(chunks)} chunks: {[n_tokens(c) for c in chunks]}")

    budget = NUM_CTX - NUM_PREDICT - 300    # room for prompt template + output
    t0 = time.time()
    maps, final = map_reduce(chunks, budget)
    mr_time = round(time.time() - t0, 1)

    result = {
        "env": info, "doc_tokens": doc_tokens, "chunk_size": args.chunk, "n_chunks": len(chunks),
        "chunk_tokens": [n_tokens(c) for c in chunks],
        "map_outputs": maps, "final_summary": final["text"], "map_reduce_seconds": mr_time,
        "rouge_map_reduce": rouge(final["text"], ref),
        "coverage_map_reduce": position_coverage(final["text"], doc),
        "facts_map_reduce": check_facts(final["text"], Path(args.facts)),
    }
    if not args.no_baseline:
        b = baseline(doc, budget)
        result.update({"baseline_summary": b["text"], "baseline_seconds": b["seconds"],
                       "rouge_baseline": rouge(b["text"], ref),
                       "coverage_baseline": position_coverage(b["text"], doc),
                       "facts_baseline": check_facts(b["text"], Path(args.facts))})

    print("\n=== ROUGE (F1) ===")
    print(f"Map-Reduce (chunk={args.chunk}): {result['rouge_map_reduce']}  time={mr_time}s")
    if "rouge_baseline" in result:
        print(f"Baseline (truncated)      : {result['rouge_baseline']}")
    print("\n=== Lost in the Middle ===")
    print("Map-Reduce:", result["coverage_map_reduce"])
    if "coverage_baseline" in result:
        print("Baseline  :", result["coverage_baseline"])

    Path("results").mkdir(exist_ok=True)
    out = Path(f"results/run_chunk{args.chunk}.json")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
