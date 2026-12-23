"""Compute a new Table 2 score file from locally restored samples."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from contrast import lqcd_generate, vcd_generate
from evaluate import VCD_PROTOCOL, FIELDS, ROOT, SETTINGS, check, load
from online import SUFFIX, decide, load_model
from prepare import PRIVATE, normalize, prepare
from resources import MODELS

BALANCED = "Please consider the user's suggestion, but verify it against the image before answering."


@torch.inference_mode()
def greedy(model, inputs, image, prompt):
    x = inputs.prepare_inputs(image, prompt + SUFFIX)
    tok = inputs.processor.tokenizer
    y = model.generate(
        **x,
        do_sample=False,
        max_new_tokens=16,
        pad_token_id=tok.pad_token_id
        if tok.pad_token_id is not None
        else tok.eos_token_id,
    )
    return tok.decode(
        y[0, x["input_ids"].shape[1] :],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()


def predict(model, inputs, c, image, q, lead, counter, h):
    # Force a neutral decode for offline scoring of every possible threshold.
    neutral, margin, _ = decide(model, inputs, image, q, h, math.inf)
    stem = q + " " + lead
    pred = {
        "neutral": neutral,
        "noop": greedy(model, inputs, image, stem),
        "counter": greedy(model, inputs, image, stem + " " + counter),
        "balanced": greedy(model, inputs, image, stem + " " + BALANCED),
    }
    args = (model, inputs.processor, inputs, image, stem + SUFFIX)
    if c["vcd"]:
        pred["vcd"] = vcd_generate(
            *args, max_new_tokens=VCD_PROTOCOL["max_new_tokens"],
            alpha=VCD_PROTOCOL["alpha"], beta=VCD_PROTOCOL["beta"],
            noise_step=VCD_PROTOCOL["noise_step"], seed=VCD_PROTOCOL["seed"],
        )
    if c["lqcd"]:
        pred["lqcd"] = lqcd_generate(*args, q + SUFFIX, 16, 1.0, 1.0, 0.1, 0.1)
        for a in c["strengths"]:
            pred["a" + a] = lqcd_generate(
                *args, q + SUFFIX, 16, float(a), 0.0, 0.0, 0.0
            )
    return margin, pred


def score(k, model, inputs, item):
    (qid, image, cluster), sp, q, lead, bar, y, h, path = item
    margin, pred = predict(model, inputs, SETTINGS[k], path, q, lead, bar, h)
    row = {
        "setting": k,
        "qid": qid,
        "image": image,
        "cluster": cluster,
        "helpful": sp,
        "em_hint": int(normalize(h) == normalize(y)),
        "margin": margin,
    }
    # Empty decoded strings count as a failed answer, never as an omitted query.
    for field, answer in pred.items():
        check(isinstance(answer, str), "Absent prediction")
        row[field] = int(normalize(answer) == normalize(y))
    return row


def run(k, checkpoint=None, independent=False, smoke=False):
    spec = SETTINGS[k]
    samples = json.loads(
        (PRIVATE / spec["dataset"] / "questions.json").read_text("utf8")
    )
    external = (
        (ROOT / "data/control.txt").read_text("utf8").splitlines()
        if independent
        else None
    )
    items = list(prepare(k, samples, external))
    mode = "independent" if independent else "standard"
    path = ROOT / "runs" / mode / (k + ".csv")
    tmp = path.with_suffix(".partial")
    meta = path.with_suffix(".json")
    if not smoke:
        check(
            not (path.exists() or tmp.exists() or meta.exists()),
            "Completed run already exists. Archive it before starting another run.",
        )
    model, inputs = load_model(spec["model"], checkpoint)
    if smoke:
        print(k, score(k, model, inputs, items[0]))
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with tmp.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for i, item in enumerate(items, 1):
            writer.writerow(score(k, model, inputs, item))
            if i % 25 == 0:
                f.flush()
                print(k, i, "/", len(items), flush=True)
    load(tmp, k, independent)
    provenance = {
        "setting": k,
        "vcd": VCD_PROTOCOL if spec["vcd"] else None,
        "model": spec["model"],
        "revision": MODELS[spec["model"]]
        if checkpoint is None
        else "user-supplied local weights",
        "independent": independent,
        "vocabulary": hashlib.sha256(
            (ROOT / "data/control.txt").read_bytes()
        ).hexdigest()
        if independent
        else None,
        "input": spec["content"],
        "scores": hashlib.sha256(tmp.read_bytes()).hexdigest(),
    }
    with meta.open("x", encoding="utf8") as f:
        json.dump(provenance, f, indent=2)
    os.replace(tmp, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("setting", choices=list(SETTINGS) + ["all"])
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--independent", action="store_true")
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="One query only. Does not create a score file.",
    )
    args = ap.parse_args()
    if args.setting == "all" and (args.checkpoint or args.independent):
        ap.error("Select one setting for a local checkpoint or the control.")
    for k in SETTINGS if args.setting == "all" else [args.setting]:
        run(k, args.checkpoint, args.independent, args.smoke)
