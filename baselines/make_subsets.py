#!/usr/bin/env python3
"""Write shared GLUE example subsets to baselines/subsets/<name>.json.

Every system (PriX, SHAFT, SPU/PUMA, SIGMA) reads the same file, so all of them
evaluate the same example indices of the same split file. Each file also
records sha256 digests of the tokenized batch (input_ids, token_type_ids,
attention_mask) for the requested seq_lens, computed with the checkpoint's
tokenizer in the current venv; drivers recompute and compare them so a
different transformers/tokenizers version cannot silently change the inputs.

Usage (PriX venv, offline HF cache):
  PYTHONPATH=$PWD python baselines/make_subsets.py \
      --tasks sst2,mrpc,mnli --method head --n 128
  PYTHONPATH=$PWD python baselines/make_subsets.py \
      --tasks mnli --method stratified --n 1000 --seed 0
  PYTHONPATH=$PWD python baselines/make_subsets.py \
      --tasks sst2 --method head --n 4
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "common"))

import glue_task as gt  # noqa: E402


def main(argv=None):
    """Parse CLI arguments and write subset JSON files."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--tasks", default="sst2,mrpc,mnli")
    ap.add_argument("--method", choices=gt.SUBSET_METHODS, default="head")
    ap.add_argument(
        "--n", type=int, default=128, help="subset size (0 = full split)"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--seq-lens",
        default="64,128",
        help="seq_lens to record token digests for ('' = none)",
    )
    ap.add_argument("--out-dir", default=gt.SUBSET_DIR)
    args = ap.parse_args(argv)

    seq_lens = [int(s) for s in args.seq_lens.split(",") if s.strip()]
    tok_cache = {}
    os.makedirs(args.out_dir, exist_ok=True)
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        sub = gt.make_subset(task, args.method, args.n, args.seed)
        if seq_lens:
            from transformers import AutoTokenizer

            repo = gt.GLUE_MODELS[sub["model"]][0]
            if repo not in tok_cache:
                tok_cache[repo] = AutoTokenizer.from_pretrained(
                    gt.resolve_model_dir(repo)
                )
            a, b, _ = gt.subset_texts(sub)
            sub["tokenizer"] = repo
            sub["token_sha256"] = {
                str(L): gt.token_digest(*gt.tokenize(tok_cache[repo], a, b, L))
                for L in seq_lens
            }
        path = os.path.join(args.out_dir, sub["name"] + ".json")
        gt.dump_subset(sub, path)
        print(f"{path}: n={sub['n']} labels={sub['label_hist']}")


if __name__ == "__main__":
    main()
