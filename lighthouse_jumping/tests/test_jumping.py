"""Jumping tests. Skipped where PyTorch is not installed."""
import json

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from lighthouse.jumping import Jumper, JumpConfig, policy_size  # noqa: E402
from lighthouse.model import Lighthouse  # noqa: E402
from lighthouse.train import main  # noqa: E402


def always(**kw):
    base = dict(enabled=True, p_act=1.0, p_grad=1.0, p_weight=1.0, k_frac=0.25, ema=0.0, seed=1)
    base.update(kw)
    return JumpConfig(**base)


def conv_net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv1d(1, 8, 3, padding=1), nn.ELU(), nn.Conv1d(8, 8, 3, padding=1))


def test_disabled_is_a_no_op():
    m = conv_net()
    j = Jumper(JumpConfig()).attach(m)
    assert j.handles == [] and not any(m[i]._forward_hooks for i in (0, 2))
    x = torch.randn(2, 1, 20)
    assert torch.equal(m(x), conv_net()(x))
    j.after_step()


def test_eval_mode_never_jumps():
    m = conv_net().eval()
    j = Jumper(always()).attach(m)
    x = torch.randn(2, 1, 20)
    with torch.no_grad():
        assert torch.equal(m(x), conv_net()(x))
    assert j.stats == {"act": 0, "grad": 0, "weight": 0}


def one_conv():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv1d(1, 8, 3, padding=1))


def test_forward_jump_copies_hot_into_cold_only():
    m, ref = one_conv(), one_conv()
    j = Jumper(always(p_grad=0.0, alpha=1.0)).attach(m)
    x = torch.randn(2, 1, 20)
    y, y0 = m(x), ref(x)
    changed = [c for c in range(8) if not torch.allclose(y[:, c], y0[:, c])]
    assert len(changed) == 2 and j.stats["act"] == 1  # k = 25% of 8 channels
    for c in changed:  # alpha=1: a changed channel equals some other channel of the original output
        assert any(torch.allclose(y[:, c], y0[:, h]) for h in range(8) if h != c)


def test_gradient_jump_reroutes_but_conserves_total_gradient():
    x = torch.randn(2, 1, 20)
    m, ref = one_conv(), one_conv()
    j = Jumper(always(p_act=0.0, beta=0.5)).attach(m)
    m(x).pow(2).sum().backward()
    ref(x).pow(2).sum().backward()
    g, g0 = m[0].weight.grad, ref[0].weight.grad
    assert j.stats["grad"] == 1 and not torch.allclose(g, g0)
    assert torch.allclose(g.sum(dim=0), g0.sum(dim=0), atol=1e-4)  # moved between channels, none lost


def test_weight_jump_moves_cold_filters_toward_hot():
    m = conv_net()
    j = Jumper(always(p_act=0.0, p_grad=0.0, gamma=1.0, noise=0.0)).attach(m)
    m(torch.randn(2, 1, 20))  # fills the usage tracker
    before = m[0].weight.detach().clone()
    j.after_step()
    after = m[0].weight.detach()
    moved = [c for c in range(8) if not torch.equal(before[c], after[c])]
    assert len(moved) == 2 and j.stats["weight"] >= 1
    for c in moved:
        assert any(torch.equal(after[c], before[h]) for h in range(8) if h != c)


def test_policy_scales_rates_and_runs():
    cfg = always(policy=[0.1] * policy_size())
    m = conv_net()
    j = Jumper(cfg).attach(m)
    m(torch.randn(2, 1, 20)).sum().backward()
    j.after_step()
    assert all(0 < s < 2 for s in j._scales(j.layers[0]))


def test_full_model_trains_with_jumping(tmp_path):
    args = ["--synthetic", "--out", str(tmp_path), "--width", "8", "--artists-per-batch", "4",
            "--clip-seconds", "1", "--eval-every", "1000", "--save-every", "1000", "--steps", "4"]
    cfgp = tmp_path / "j.json"
    always(p_weight=0.5).save(cfgp)
    rec = main(args + ["--jump-config", str(cfgp)])
    assert rec["step"] == 4 and rec["jumps"]["act"] > 0 and rec["jumps"]["grad"] > 0
    assert json.loads(cfgp.read_text())["enabled"] is True


def test_off_by_default_leaves_training_identical(tmp_path):
    args = ["--synthetic", "--width", "8", "--artists-per-batch", "4", "--clip-seconds", "1",
            "--eval-every", "1000", "--save-every", "1000", "--steps", "3"]
    a = main(args + ["--out", str(tmp_path / "a")])
    b = main(args + ["--out", str(tmp_path / "b")])
    assert a["recon"] == b["recon"] and "jumps" not in a


def test_active_mode_pairs_only_busy_channels():
    j = Jumper(always(mode="active", k_frac=0.25))
    u = torch.arange(8, dtype=torch.float)  # channel 7 busiest
    for _ in range(20):
        dst, src = j._pairs(u)
        assert set(dst.tolist()) | set(src.tolist()) <= {4, 5, 6, 7}
        assert not set(dst.tolist()) & set(src.tolist())


def test_combo_mode_uses_both_kinds():
    j = Jumper(always(mode="combo", k_frac=0.25))
    u = torch.arange(8, dtype=torch.float)
    kinds = {bool(set(j._pairs(u)[0].tolist()) & {0, 1}) for _ in range(40)}  # cold dst lies in {0, 1}
    assert kinds == {True, False}


def test_modes_train(tmp_path):
    for mode in ("active", "combo"):
        cfgp = tmp_path / f"{mode}.json"
        always(mode=mode, p_weight=0.5).save(cfgp)
        rec = main(["--synthetic", "--out", str(tmp_path / mode), "--width", "8", "--artists-per-batch", "4",
                    "--clip-seconds", "1", "--eval-every", "1000", "--save-every", "1000", "--steps", "3",
                    "--jump-config", str(cfgp)])
        assert rec["jumps"]["act"] > 0


def test_combo_mix_active_extremes():
    u = torch.arange(8, dtype=torch.float)
    only_active = Jumper(always(mode="combo", mix_active=1.0, k_frac=0.25))
    assert all(set(only_active._pairs(u)[0].tolist()) <= {4, 5, 6, 7} for _ in range(20))
    only_cold = Jumper(always(mode="combo", mix_active=0.0, k_frac=0.25))
    assert all(set(only_cold._pairs(u)[0].tolist()) <= {0, 1} for _ in range(20))
