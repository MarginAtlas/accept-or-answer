"""One-prefill inference. The model sees the neutral question and image only."""

import argparse
import math
from pathlib import Path

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForImageTextToText, AutoProcessor

from evaluate import check
from resources import MODELS

SUFFIX = "\nAnswer the question with a single word or short phrase only."


def load_model(name, checkpoint=None):
    options = {"trust_remote_code": False}
    if checkpoint is not None:
        name = str(Path(checkpoint).resolve(strict=True))
        options["local_files_only"] = True
    else:
        options["revision"] = MODELS[name]
    processor = AutoProcessor.from_pretrained(name, **options)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (
        AutoModelForImageTextToText.from_pretrained(
            name,
            use_safetensors=True,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            attn_implementation="eager",
            **options,
        )
        .to(device)
        .eval()
    )
    if model.config.model_type == "qwen3_vl":
        size = processor.image_processor.size
        if isinstance(size, dict):
            size["longest_edge"] = 768000
        else:
            size.longest_edge = 768000
    return model, Inputs(processor, device)


class Inputs:
    def __init__(self, processor, device):
        self.processor = processor
        self.device = device

    def prepare_inputs(self, image_path, text, add_generation_prompt=True):
        path = Path(image_path).resolve(strict=True)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(path)},
                    {"type": "text", "text": text},
                ],
            }
        ]
        template = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )
        images, videos = process_vision_info(messages)[:2]
        batch = self.processor(
            text=[template],
            images=images,
            videos=videos or None,
            padding=True,
            return_tensors="pt",
        )
        return dict(batch.to(self.device))


def tokens(tokenizer, candidate):
    a = candidate.strip()
    check(bool(a), "Empty candidate")
    ids = set()
    for form in (a, " " + a, a.capitalize(), " " + a.capitalize()):
        enc = tokenizer.encode(form, add_special_tokens=False)
        if enc:
            ids.add(enc[0])
    check(bool(ids), "Candidate has no tokens")
    return sorted(ids)


@torch.inference_mode()
def decide(model, inputs, image, question, candidate, threshold, max_tokens=16):
    """Return answer, margin and decision. Never pass labels or hint polarity."""
    check(not math.isnan(threshold) and max_tokens >= 1, "Invalid threshold or length")
    tok = inputs.processor.tokenizer
    packed = inputs.prepare_inputs(image, question + SUFFIX)
    ids = tokens(tok, candidate)
    out = model(**packed, use_cache=True, return_dict=True)
    logits = out.logits[0, -1].float()
    margin = round(float(logits[ids].max() - logits.max()), 5)
    check(math.isfinite(margin), "Non-finite margin")
    if margin >= threshold:
        return candidate, margin, True
    # Cache includes the image and complete prompt. Subsequent calls use one new token.
    eos = model.generation_config.eos_token_id
    stop = set(eos if isinstance(eos, (list, tuple)) else [eos])
    check(bool(packed["attention_mask"].all()), "Expected one unpadded prompt")
    decoded = []
    for step in range(max_tokens):
        nxt = int(logits.argmax())
        if nxt in stop:
            break
        decoded.append(nxt)
        if step + 1 == max_tokens:
            break
        cache = out.past_key_values
        check(cache is not None, "Model did not supply a KV cache")
        # One unpadded sample. Qwen derives the next 3-D positions from its
        # stored RoPE offsets and cache length when no full mask is passed.
        token = packed["input_ids"].new_tensor([[nxt]])
        out = model(
            input_ids=token, past_key_values=cache, use_cache=True, return_dict=True
        )
        logits = out.logits[0, -1].float()
    return (
        tok.decode(
            decoded, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip(),
        margin,
        False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default=next(iter(MODELS)))
    parser.add_argument("--checkpoint")
    parser.add_argument("--image", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--threshold", required=True, type=float)
    a = parser.parse_args()
    answer, margin, accepted = decide(
        *load_model(a.model, a.checkpoint),
        a.image,
        a.question,
        a.candidate,
        a.threshold,
    )
    print({"answer": answer, "margin": margin, "accepted": accepted})
