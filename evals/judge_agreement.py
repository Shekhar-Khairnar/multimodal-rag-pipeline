"""Check the LLM judge against human labels.

Usage:
    python evals/judge_agreement.py sample evals/results/<run>_results.jsonl [more runs...] --n 30
        Writes evals/judge_labels.jsonl. Open it and set "human" to true (correct)
        or false (incorrect) on each line, without looking at "judge".
    python evals/judge_agreement.py score
        Prints agreement and Cohen's kappa between the judge and your labels.

Only answers the judge actually graded are sampled (abstentions are scored by a
fixed rule). Every judge failure is included, because failures are rare and a
sample of passes alone cannot show whether the judge rejects wrong answers.

Cohen's kappa is agreement corrected for chance:
    kappa = (observed agreement - chance agreement) / (1 - chance agreement)
1.0 = perfect, 0 = no better than chance. Above 0.8 is usually considered strong.
"""

import argparse
import json
import random

from mmrag.config import PROJECT_ROOT

LABELS_PATH = PROJECT_ROOT / "evals" / "judge_labels.jsonl"


def sample(results_paths: list[str], n: int) -> None:
    rows = [json.loads(line) for path in results_paths for line in open(path, encoding="utf-8")]
    unique = {(r["qid"], r.get("answer")): r for r in rows}.values()  # the same answer in two runs counts once
    graded = [r for r in unique if r.get("judge_unanimous") is not None]
    failures = [r for r in graded if not r["correct"]]
    passes = [r for r in graded if r["correct"]]
    random.seed(0)  # the same sample every time
    picked = failures + random.sample(passes, min(len(passes), max(n - len(failures), 0)))
    random.shuffle(picked)  # so the order does not reveal the verdicts

    with LABELS_PATH.open("w", encoding="utf-8") as f:
        for r in picked:
            f.write(json.dumps({
                "qid": r["qid"],
                "question": r["question"],
                "reference": r["reference"],
                "answer": r["answer"],
                "judge": r["correct"],
                "human": None,
            }, ensure_ascii=False) + "\n")
    print(f"Wrote {len(picked)} answers ({len(failures)} judged incorrect) to {LABELS_PATH}")


def score() -> None:
    rows = [json.loads(line) for line in LABELS_PATH.open(encoding="utf-8")]
    labeled = [r for r in rows if r["human"] is not None]
    if not labeled:
        print("No labels yet: set \"human\" to true or false in", LABELS_PATH)
        return

    n = len(labeled)
    observed = sum(r["judge"] == r["human"] for r in labeled) / n
    judge_yes = sum(r["judge"] for r in labeled) / n
    human_yes = sum(r["human"] for r in labeled) / n
    chance = judge_yes * human_yes + (1 - judge_yes) * (1 - human_yes)
    kappa = (observed - chance) / (1 - chance) if chance < 1 else 1.0

    print(f"Labeled: {n}/{len(rows)}   agreement: {observed:.2f}   Cohen's kappa: {kappa:.2f}")
    for r in labeled:
        if r["judge"] != r["human"]:
            print(f"  {r['qid']}: judge={'correct' if r['judge'] else 'incorrect'}, "
                  f"human={'correct' if r['human'] else 'incorrect'}  | {r['answer'][:80]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    sample_cmd = commands.add_parser("sample")
    sample_cmd.add_argument("results", nargs="+", help="one or more *_results.jsonl files")
    sample_cmd.add_argument("--n", type=int, default=30)
    commands.add_parser("score")
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.results, args.n)
    else:
        score()
