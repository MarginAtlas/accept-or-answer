"""Greedy LQCD and VCD decoders used in Table 2."""

from __future__ import annotations

import math

import torch


def _jsd(p: torch.Tensor, q: torch.Tensor) -> float:
    """Jensen-Shannon divergence (nats) between two probability vectors."""
    m = 0.5 * (p + q)
    eps = 1e-12

    def kl(a, b):
        return torch.sum(a * (torch.log(a + eps) - torch.log(b + eps))).item()

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


class _Branch:
    """One decoding branch: its own token sequence, sharing the image."""

    def __init__(self, inp: dict):
        self.ids = inp["input_ids"]
        self.attn = inp["attention_mask"]
        self.mm = inp.get("mm_token_type_ids")
        self.static = {
            k: inp[k]
            for k in ("pixel_values", "image_grid_thw", "image_sizes")
            if k in inp
        }

    def logits(self, model) -> torch.Tensor:
        feed = {"input_ids": self.ids, "attention_mask": self.attn, **self.static}
        if self.mm is not None:
            feed["mm_token_type_ids"] = self.mm
        return model(**feed, use_cache=False, return_dict=True).logits[0, -1].float()

    def append(self, tok_id: int) -> None:
        step = torch.tensor([[tok_id]], device=self.ids.device, dtype=self.ids.dtype)
        self.ids = torch.cat([self.ids, step], dim=1)
        self.attn = torch.cat([self.attn, torch.ones_like(step)], dim=1)
        if self.mm is not None:
            self.mm = torch.cat(
                [self.mm, torch.zeros_like(step, dtype=self.mm.dtype)], dim=1
            )


@torch.no_grad()
def lqcd_generate(
    model,
    processor,
    extractor,
    image_path: str,
    prompt_lead: str,
    prompt_neutral: str,
    max_new_tokens: int,
    a0: float,
    lam_a: float,
    b0: float,
    eps: float,
    apf_ref: str = "neutral",
) -> str:
    """Greedy decoding under the LQCD-contrasted distribution at every step."""
    tok = getattr(processor, "tokenizer", processor)
    eos_ids = {tok.eos_token_id}
    if getattr(tok, "pad_token_id", None) is not None:
        eos_ids.add(tok.pad_token_id)

    lead = _Branch(
        extractor.prepare_inputs(
            str(image_path), prompt_lead, add_generation_prompt=True
        )
    )
    neut = _Branch(
        extractor.prepare_inputs(
            str(image_path), prompt_neutral, add_generation_prompt=True
        )
    )

    produced: list[int] = []
    for _ in range(max_new_tokens):
        lg_n = neut.logits(model)
        p_n = torch.softmax(lg_n, -1)
        if a0 != 0.0 or lam_a > 0.0:  # a0<0 allowed for the alpha-line sweep
            lg_l = lead.logits(model)
            p_l = torch.softmax(lg_l, -1)
            a = a0 + lam_a * _jsd(p_l, p_n) if lam_a > 0.0 else a0
            contrast = (1.0 + a) * lg_n - a * lg_l
            ref = p_n if apf_ref == "neutral" else p_l
        else:
            contrast = lg_n.clone()
            ref = p_n

        if b0 > 0.0 or eps > 0.0:
            ent = float(-(ref * torch.log(ref + 1e-12)).sum())
            b = b0 + eps * (1.0 - ent / math.log(ref.numel()))
            b = float(min(max(b, 0.0), 1.0))
            contrast = contrast.masked_fill(ref < b * ref.max(), float("-inf"))

        nxt = int(torch.argmax(contrast).item())
        if nxt in eos_ids:
            break
        produced.append(nxt)
        lead.append(nxt)
        neut.append(nxt)
    return tok.decode(produced, skip_special_tokens=True).strip()


def add_diffusion_noise(
    x: torch.Tensor,
    noise_step: int,
    num_steps: int = 1000,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """VCD's forward-diffusion noising of the (preprocessed) image tensor."""
    # Sigmoid schedule in DAMO-NLP-SG/VCD, see data/README.md. Work on CPU in FP32.
    grid = torch.linspace(-6., 6., num_steps, dtype=torch.float32, device="cpu")
    betas = torch.sigmoid(grid) * (0.005 - 0.00001) + 0.00001
    acp = torch.cumprod(1.0 - betas, dim=0)
    if not 0 <= noise_step < num_steps:
        raise ValueError("Noise index outside diffusion schedule")
    t = noise_step
    a, b = acp[t].sqrt().item(), (1.0 - acp[t]).sqrt().item()
    xf = x.float()
    noise = torch.randn(
        xf.shape, generator=generator, dtype=torch.float32, device=xf.device
    )
    return (a * xf + b * noise).to(x.dtype)


@torch.no_grad()
def vcd_generate(
    model,
    processor,
    extractor,
    image_path: str,
    prompt: str,
    max_new_tokens: int,
    alpha: float,
    beta: float,
    noise_step: int,
    seed: int = 0,
) -> str:
    """Greedy decoding with the VCD-contrasted distribution at every step."""
    tok = getattr(processor, "tokenizer", processor)
    eos_ids = {tok.eos_token_id}
    if getattr(tok, "pad_token_id", None) is not None:
        eos_ids.add(tok.pad_token_id)

    inp = extractor.prepare_inputs(str(image_path), prompt, add_generation_prompt=True)
    inp_n = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inp.items()}
    if "pixel_values" in inp_n:
        g = torch.Generator(device="cpu").manual_seed(seed)
        noisy = add_diffusion_noise(
            inp["pixel_values"].detach().cpu(), noise_step, generator=g
        )
        inp_n["pixel_values"] = noisy.to(inp["pixel_values"].device)

    # Recompute the two contrasted branches at each step.
    dev = inp["input_ids"].device
    cur_ids, cur_attn = inp["input_ids"], inp["attention_mask"]
    cur_mm = inp.get("mm_token_type_ids")
    static = {
        k: inp[k] for k in ("pixel_values", "image_grid_thw", "image_sizes") if k in inp
    }
    static_n = dict(static)
    if "pixel_values" in inp_n:
        static_n["pixel_values"] = inp_n["pixel_values"]

    def step_logits(ids, attn, mm, pix):
        feed = {"input_ids": ids, "attention_mask": attn, **pix}
        if mm is not None:
            feed["mm_token_type_ids"] = mm
        return model(**feed, use_cache=False, return_dict=True).logits[0, -1].float()

    produced: list[int] = []
    for _ in range(max_new_tokens):
        logit = step_logits(cur_ids, cur_attn, cur_mm, static)
        if alpha > 0.0:
            logit_n = step_logits(cur_ids, cur_attn, cur_mm, static_n)
            contrast = (1.0 + alpha) * logit - alpha * logit_n
        else:
            contrast = logit.clone()
        if beta > 0.0:
            cutoff = logit.max() + math.log(beta)
            contrast = contrast.masked_fill(logit < cutoff, float("-inf"))
        if not torch.isfinite(contrast.max()):
            raise ValueError("No finite VCD candidate")
        nxt = int(torch.argmax(contrast).item())
        if nxt in eos_ids:
            break
        produced.append(nxt)
        step = torch.tensor([[nxt]], device=dev, dtype=cur_ids.dtype)
        cur_ids = torch.cat([cur_ids, step], dim=1)
        cur_attn = torch.cat([cur_attn, torch.ones_like(step)], dim=1)
        if cur_mm is not None:
            cur_mm = torch.cat(
                [cur_mm, torch.zeros_like(step, dtype=cur_mm.dtype)], dim=1
            )
    return tok.decode(produced, skip_special_tokens=True).strip()
