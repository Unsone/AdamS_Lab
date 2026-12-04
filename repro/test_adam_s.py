import copy
import unittest

import torch

from repro.adam_s import AdamS, tensor_scales


class AdamSTests(unittest.TestCase):
    def test_dynamic_uses_previous_scale_then_refreshes(self):
        p = torch.full((3,), .5, requires_grad=True)
        opt = AdamS([p], lr=.1, dynamic_scale=True)
        for expected in (.45, .405, .3645):
            p.grad = torch.ones_like(p)
            opt.step()
            torch.testing.assert_close(p, torch.full_like(p, expected))
            torch.testing.assert_close(opt.state[p]["s"], p.detach().square().mean().sqrt())

    def test_dynamic_bias_uses_own_post_update_rms(self):
        weight = torch.full((2, 2), .5, requires_grad=True)
        bias = torch.zeros(2, requires_grad=True)
        # Resolve by module name despite reversed order; lambda only seeds s0.
        opt = AdamS([("m.bias", bias), ("m.weight", weight)], lr=.1,
                    bias_scale=.25, dynamic_scale=True)
        self.assertEqual(float(opt.state[bias]["s"]), .125)
        weight.grad, bias.grad = torch.ones_like(weight), torch.ones_like(bias)
        opt.step()
        torch.testing.assert_close(bias, torch.full_like(bias, -.0125))
        torch.testing.assert_close(opt.state[bias]["s"], torch.tensor(.0125))
        opt.step()
        torch.testing.assert_close(bias, torch.full_like(bias, -.01375))

    def test_dynamic_checkpoint_restores_mode_and_next_scale(self):
        a = torch.full((3,), .5, requires_grad=True)
        first = AdamS([a], lr=.1, dynamic_scale=True)
        a.grad = torch.ones_like(a)
        first.step()
        b = a.detach().clone().requires_grad_()
        second = AdamS([b], lr=.9, dynamic_scale=False)
        second.load_state_dict(copy.deepcopy(first.state_dict()))
        self.assertTrue(second.param_groups[0]["dynamic_scale"])
        a.grad, b.grad = torch.ones_like(a), torch.ones_like(b)
        first.step()
        second.step()
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(first.state[a]["s"], second.state[b]["s"], rtol=0, atol=0)

    def test_amp_overflow_skips_scale_refresh(self):
        p = torch.full((3,), .5, requires_grad=True)
        opt = AdamS([p], dynamic_scale=True)
        scaler = torch.amp.GradScaler("cpu")
        scaler.scale(p.sum() * float("inf")).backward()
        scaler.step(opt)
        scaler.update()
        self.assertEqual(opt.state[p]["step"], 0)
        torch.testing.assert_close(p, torch.full_like(p, .5), rtol=0, atol=0)
        self.assertEqual(float(opt.state[p]["s"]), .5)

    def test_dynamic_exact_zero_is_not_floored_or_repaired(self):
        weight = torch.full((2,), .5, requires_grad=True)
        bias = torch.zeros(2, requires_grad=True)
        opt = AdamS([("m.weight", weight), ("m.bias", bias)], dynamic_scale=True)
        weight.grad, bias.grad = torch.ones_like(weight), torch.zeros_like(bias)
        opt.step()
        self.assertEqual(float(opt.state[bias]["s"]), 0)
        bias.grad = torch.ones_like(bias)
        opt.step()
        self.assertEqual(float(bias.abs().sum()), 0)

    def test_unit_scale_matches_adam(self):
        torch.manual_seed(4)
        a = torch.ones(7, 5, requires_grad=True)
        b = a.detach().clone().requires_grad_()
        reference = torch.optim.Adam([a], lr=.003, betas=(.8, .97), eps=1e-6)
        scaled = AdamS([b], lr=.003, betas=(.8, .97), eps=1e-6)
        for _ in range(20):
            a.grad = torch.randn_like(a)
            b.grad = a.grad.clone()
            reference.step()
            scaled.step()
        torch.testing.assert_close(a, b, rtol=0, atol=2e-7)
        self.assertEqual(float(scaled.state[b]["s"]), 1)

    def test_fixed_scale_and_step(self):
        p = torch.full((4, 4), .5, requires_grad=True)
        opt = AdamS([p], lr=.01)
        for step in range(3):
            p.grad = torch.ones_like(p)
            opt.step()
            torch.testing.assert_close(p, torch.full_like(p, .5 - (step + 1) * .005))
            self.assertEqual(float(opt.state[p]["s"]), .5)

    def test_pair_by_name_even_if_bias_comes_first(self):
        model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.LayerNorm(8))
        torch.nn.init.zeros_(model[0].bias)
        named = list(reversed(list(model.named_parameters())))
        rows = {r["name"]: r for r in tensor_scales(named)}
        opt = AdamS(named)
        for module in model:
            self.assertEqual(float(opt.state[module.weight]["s"]), float(opt.state[module.bias]["s"]))
            module.bias.grad = torch.ones_like(module.bias)
        opt.step()
        for module in model:
            self.assertGreater(float(module.bias.abs().sum()), 0)
        self.assertEqual(rows["1.bias"]["s"], 1)

    def test_checkpoint_restores_scale_and_next_update(self):
        a = torch.full((5,), .02, requires_grad=True)
        first = AdamS([a])
        a.grad = torch.arange(5, dtype=torch.float32)
        first.step()
        state = copy.deepcopy(first.state_dict())
        b = torch.full((5,), 9., requires_grad=True)
        second = AdamS([b])
        second.load_state_dict(state)
        with torch.no_grad():
            b.copy_(a)
        self.assertEqual(float(second.state[b]["s"]), float(first.state[a]["s"]))
        for _ in range(3):
            a.grad = torch.ones_like(a)
            b.grad = a.grad.clone()
            first.step()
            second.step()
            torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
