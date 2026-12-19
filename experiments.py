"""
Defense experiments (live-demo ready)

  B1  What does Ollama do when the input exceeds num_ctx?
      -> send the WHOLE document in one call with num_ctx=2048 and compare
         the real token count with prompt_eval_count reported by Ollama.
  F1  Does the order of chunk summaries in the Reduce phase matter?
      -> reuse the saved Map outputs of a run, shuffle them, run Reduce again,
         compare ROUGE and the final summaries.

Usage:
    python experiments.py b1
    python experiments.py f1 --run results/run_chunk1000.json
"""
import argparse, json, random
from pathlib import Path

import p3_summarize as P


def exp_b1(doc_path):
    doc = Path(doc_path).read_text(encoding="utf-8")
    real = P.n_tokens(doc)
    out = P.generate(P.BASELINE_PROMPT.format(chunk=doc))
    print(f"Real prompt tokens (tokenizer): {real + 40} (doc {real} + template ~40)")
    print(f"num_ctx                        : {P.NUM_CTX}")
    print(f"prompt_eval_count (Ollama)     : {out['prompt_tokens']}")
    print(f"-> Ollama silently kept only ~{out['prompt_tokens']} of the tokens; the rest was dropped.\n")
    print("Summary produced from the truncated input:\n", out["text"])


def exp_f1(run_path, ref_path, seed):
    run = json.loads(Path(run_path).read_text(encoding="utf-8"))
    ref = Path(ref_path).read_text(encoding="utf-8")
    maps = [m["text"] for m in run["map_outputs"]]

    order = list(range(len(maps)))
    random.Random(seed).shuffle(order)
    shuffled = [maps[i] for i in order]
    joined = "\n\n".join(f"[Part {i}] {s}" for i, s in enumerate(shuffled, 1))
    final = P.generate(P.REDUCE_PROMPT.format(summaries=joined))

    print(f"Original order : {list(range(1, len(maps) + 1))}")
    print(f"Shuffled order : {[i + 1 for i in order]}\n")
    print("ROUGE original :", run["rouge_map_reduce"])
    print("ROUGE shuffled :", P.rouge(final["text"], ref))
    print("\nCoverage original:", run["coverage_map_reduce"]["sentences_attributed"])
    print("Coverage shuffled:", P.position_coverage(final["text"],
          Path("data/doc.txt").read_text(encoding="utf-8"))["sentences_attributed"])
    print("\n=== FINAL SUMMARY (shuffled) ===\n", final["text"])

    Path("results").mkdir(exist_ok=True)
    Path(f"results/f1_shuffle_{Path(run_path).stem}.json").write_text(json.dumps(
        {"order": [i + 1 for i in order], "final_summary": final["text"],
         "rouge": P.rouge(final["text"], ref)}, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["b1", "f1"])
    ap.add_argument("--doc", default="data/doc.txt")
    ap.add_argument("--ref", default="data/reference.txt")
    ap.add_argument("--run", default="results/run_chunk1000.json")
    ap.add_argument("--shuffle_seed", type=int, default=7)
    a = ap.parse_args()
    exp_b1(a.doc) if a.exp == "b1" else exp_f1(a.run, a.ref, a.shuffle_seed)
