"""Optional numerical tests with PyTorch. No checkpoint, CUDA device or network needed."""
import unittest
from types import SimpleNamespace

import torch

from contrast import add_diffusion_noise, vcd_generate


class VCDTests(unittest.TestCase):
    def test_sigmoid_schedule(self):
        x = torch.arange(384, dtype=torch.float32).reshape(3, 8, 16) / 384
        b = torch.sigmoid(torch.linspace(-6, 6, 1000)) * (0.005 - 0.00001) + 0.00001
        a = (1 - b).cumprod(0)
        self.assertAlmostEqual(a[500].sqrt().item(), .863, places=3)
        for i in (0, 500, 999):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(0)
                expected = a[i].sqrt() * x + (1 - a[i]).sqrt() * torch.randn_like(x)
            for _ in range(2):
                self.assertTrue(torch.equal(
                    add_diffusion_noise(x, i, generator=torch.Generator().manual_seed(0)), expected
                ))
        with self.assertRaises(ValueError):
            add_diffusion_noise(x, 1000)

    def test_filter_and_zero_strength(self):
        tokenizer = SimpleNamespace(eos_token_id=3, pad_token_id=None,
                                    decode=lambda ids, **kwargs: str(ids))
        image = torch.ones(3, 4, 4)

        def prepare(*args, **kwargs):
            return dict(input_ids=torch.tensor([[1]]), attention_mask=torch.tensor([[1]]),
                        pixel_values=image)

        def model(pixel_values, input_ids, **kwargs):
            if input_ids.shape[1] > 1:
                logits = [0., 0., 0., 10.]
            elif torch.equal(pixel_values, image):
                logits = [4., 3., 0., -2.]
            else:
                logits = [5., 1., -12., -2.]
            return SimpleNamespace(logits=torch.tensor([[logits]]))

        args = (model, SimpleNamespace(tokenizer=tokenizer),
                SimpleNamespace(prepare_inputs=prepare), "", "", 16)
        self.assertEqual(vcd_generate(*args, 0., 0., 500), "[0]")
        self.assertEqual(vcd_generate(*args, 1., 0., 500), "[2]")
        self.assertEqual(vcd_generate(*args, 1., 0.1, 500), "[1]")


if __name__ == "__main__":
    unittest.main()
