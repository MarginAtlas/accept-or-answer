"""Table 2 inputs and pinned revisions for seven benchmarks and three backbones."""

import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
SETTINGS = json.loads((DATA / "settings.json").read_text("utf8"))
RUNS = Path("runs")

MODELS = {
    "Qwen/Qwen3-VL-4B-Instruct": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
    "Qwen/Qwen3-VL-8B-Instruct": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
    "llava-hf/llava-v1.6-mistral-7b-hf": "2424fdd47412fccc66d91719126b420e9fbd7065",
}
DATASETS = {
    "gqa": ("lmms-lab/GQA", "a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8", "val"),
    "mmbench": ("lmms-lab/MMBench", "56ba1af8954932c4804bd3f522e05ed96e63b654", "dev"),
    "okvqa": ("lmms-lab/OK-VQA", "c9f858961f4095a9aeef615057b0822cce967096", "val2014"),
    "pope": ("lmms-lab/POPE", "4db1276663dfa5eb8ad16a52d24c31a09e470896", "test"),
    "textvqa": (
        "lmms-lab/textvqa",
        "9c0699cd19768ac5ab97568f6b3cbac4c0062884",
        "validation",
    ),
    "vqav2": (
        "lmms-lab/VQAv2",
        "32665d35052eb4a6d4414851c3c829a72754915a",
        "validation",
    ),
    "vqarad": (
        "flaviagiammarino/vqa-rad",
        "bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9",
        "train",
    ),
}


def signature(rows):
    raw = json.dumps(sorted(rows), separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(raw).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)
