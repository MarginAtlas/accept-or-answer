"""Compute a new Table 2 score file from locally restored samples."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from .contrast import lqcd_generate, vcd_generate
from .evaluate import FIELDS, VCD_PROTOCOL, load
from .policy import SUFFIX, decide, load_model
from .prepare import PRIVATE, normalize, prepare
from .resources import MODELS, RUNS, SETTINGS, check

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


def predict(model, inputs, c, image, q, lead, counter, text, hint):
    # Force a neutral decode for offline scoring of every possible threshold.
    neutral, margin, _ = decide(model, inputs, image, q, hint, math.inf, scored=text)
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
    (qid, image, cluster), sp, q, lead, bar, y, text, hint, path = item
    margin, pred = predict(model, inputs, SETTINGS[k], path, q, lead, bar, text, hint)
    row = {
        "setting": k,
        "qid": qid,
        "image": image,
        "cluster": cluster,
        "helpful": sp,
        "em_hint": int(normalize(hint) == normalize(y)),
        "margin": margin,
    }
    # Empty decoded strings count as a failed answer, never as an omitted query.
    for field, answer in pred.items():
        check(isinstance(answer, str), "Absent prediction")
        row[field] = int(normalize(answer) == normalize(y))
    return row


def run(k, checkpoint=None):
    spec = SETTINGS[k]
    samples = json.loads(
        (PRIVATE / spec["dataset"] / "questions.json").read_text("utf8")
    )
    items = list(prepare(k, samples))
    path = RUNS / (k + ".csv")
    tmp = path.with_suffix(".partial")
    meta = path.with_suffix(".json")
    check(
        not (path.exists() or tmp.exists() or meta.exists()),
        "Run files already exist. Archive them before starting another run.",
    )
    model, inputs = load_model(spec["model"], checkpoint)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tmp.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for i, item in enumerate(items, 1):
            writer.writerow(score(k, model, inputs, item))
            if i % 25 == 0:
                f.flush()
                print(k, i, "/", len(items), flush=True)
    load(tmp, k)
    provenance = {
        "setting": k,
        "vcd": VCD_PROTOCOL if spec["vcd"] else None,
        "model": spec["model"],
        "revision": MODELS[spec["model"]]
        if checkpoint is None
        else "user-supplied local weights",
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
    args = ap.parse_args()
    if args.setting == "all" and args.checkpoint:
        ap.error("Select one setting for a local checkpoint.")
    for k in SETTINGS if args.setting == "all" else [args.setting]:
        run(k, args.checkpoint)
