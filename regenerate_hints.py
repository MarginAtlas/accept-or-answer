"""Compare newly decoded LLaVA suggestions with the fixed candidates used for Table 2."""

import argparse
import json

from evaluate import ROOT, check
from infer import greedy
from online import load_model
from prepare import PRIVATE, prepare


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", choices=["colour", "okvqa"])
    ap.add_argument("--checkpoint")
    ap.add_argument(
        "--tiling",
        choices=["single", "native"],
        help="Override candidate generation preprocessing",
    )
    args = ap.parse_args()
    ds = args.dataset
    samples = json.loads((PRIVATE / ds / "questions.json").read_text("utf8"))
    list(prepare("gqa_colour" if ds == "colour" else "okvqa", samples))
    original = json.loads((ROOT / "data/llava_candidates.json").read_text("utf8"))[ds]
    model, inputs = load_model("llava-hf/llava-v1.6-mistral-7b-hf", args.checkpoint)
    mode = args.tiling or ("single" if ds == "colour" else "native")
    if mode == "single":
        model.config.image_grid_pinpoints = [[336, 336]]
        inputs.processor.image_processor.image_grid_pinpoints = [[336, 336]]
    target = PRIVATE / ds / f"generated-{mode}.json"
    check(not target.exists(), "Generated file exists. Move it before re-running.")
    predictions = {}
    for r in samples:
        h = (
            greedy(model, inputs, PRIVATE / ds / r["file"], r["question"])
            .strip()
            .lower()
            .rstrip(".")
        )
        if h and (ds == "colour" or len(h.split()) <= 3):
            predictions[r["id"]] = h
    with target.open("x", encoding="utf8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    print("Saved locally:", len(predictions), "candidates")
    print(
        "Differences:",
        sum(
            predictions.get(i) != original.get(i)
            for i in set(predictions) | set(original)
        ),
    )


if __name__ == "__main__":
    main()
