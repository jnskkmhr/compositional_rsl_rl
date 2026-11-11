# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""VAE learning, frozen teacher supervision, and deployable temporal student contracts."""

import copy
from dataclasses import asdict

import torch
from compositional_rsl_rl import CompositionalPPO
from compositional_rsl_rl.components.loss import gaussian_kl
from compositional_rsl_rl.components.network import GaussianLatentNetworkCfg, TCNNetworkCfg, VAEEncoderNetworkCfg
from compositional_rsl_rl.loss import DistillationLossCfg, RegularizationLossCfg, SupervisedLossCfg
from tensordict import TensorDict
from test_composition import Environment, rollout


class TemporalEnvironment(Environment):
    def get_observations(self):
        return TensorDict(
            {"policy": torch.ones(4, 6), "history": torch.ones(4, 5, 3), "privileged": torch.ones(4, 2)}, batch_size=[4]
        )


def teacher_cfg():
    return {
        "num_steps_per_env": 4,
        "networks": {
            "encoder": asdict(VAEEncoderNetworkCfg(input=["policy", "privileged"], output_dim=8, hidden_dims=[8])),
            "mean": asdict(GaussianLatentNetworkCfg(input=["encoder"], output_dim=4)),
            "sample": asdict(GaussianLatentNetworkCfg(input=["encoder"], output_dim=4, sample=True)),
            "decoder": {"class_name": "MLPModel", "input": ["sample"], "output_dim": 2, "hidden_dims": [8]},
            "actor": {
                "class_name": "MLPModel",
                "input": ["policy", "mean"],
                "hidden_dims": [8],
                "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.2},
            },
            "critic": {"class_name": "MLPModel", "input": ["policy", "privileged"], "hidden_dims": [8]},
        },
        "loss": {
            "reconstruction": asdict(
                SupervisedLossCfg(trains=["encoder", "decoder"], prediction="decoder", target="privileged")
            ),
            "kl": asdict(
                RegularizationLossCfg(
                    trains=["encoder"],
                    prediction="encoder",
                    loss_fn="compositional_rsl_rl.components.loss:gaussian_kl",
                    weight=0.01,
                )
            ),
        },
        "algorithm": {
            "class_name": "compositional_rsl_rl:CompositionalPPO",
            "num_learning_epochs": 1,
            "num_mini_batches": 1,
            "schedule": "fixed",
            "learning_rate": 0.003,
        },
    }


def test_vae_ppo_training_and_gaussian_contract():
    torch.manual_seed(4)
    env = TemporalEnvironment()
    obs = env.get_observations()
    algo = CompositionalPPO.construct_algorithm(obs, env, teacher_cfg(), "cpu")
    algo.train_mode()
    # Sampling must never alter the action mean at fixed parameters.
    torch.testing.assert_close(algo.actor(obs), algo.actor(obs), rtol=0, atol=0)
    samples = torch.stack([algo.networks.predict("sample", obs) for _ in range(3)])
    assert not torch.equal(samples[0], samples[1])
    algo.eval_mode()
    torch.testing.assert_close(algo.networks.predict("sample", obs), algo.networks.predict("mean", obs))
    # Independent analytical KL: mean=1, variance=1 gives 1/2 nat per dimension.
    assert gaussian_kl(torch.tensor([[1.0, 1.0, 0.0, 0.0]])).item() == 0.5
    exported = torch.jit.script(algo.actor.as_jit())
    torch.testing.assert_close(exported(torch.cat([obs["policy"], obs["privileged"]], dim=-1)), algo.actor(obs))
    algo.train_mode()
    before = copy.deepcopy(algo.networks.terms["encoder"].state_dict())
    rollout(algo, env)
    metrics = algo.update()
    assert {"loss/kl", "loss/reconstruction", "surrogate"}.issubset(metrics)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert any(not torch.equal(v, algo.networks.terms["encoder"].state_dict()[k]) for k, v in before.items())


def test_tcn_student_real_ppo_checkpoint_and_export(tmp_path):
    torch.manual_seed(4)
    env = TemporalEnvironment()
    obs = env.get_observations()
    teacher = CompositionalPPO.construct_algorithm(obs, env, teacher_cfg(), "cpu")
    path = tmp_path / "teacher.pt"
    torch.save(teacher.save(), path)
    cfg = teacher_cfg()
    source = cfg["networks"]
    cfg["networks"] = {
        "actor": dict(source["actor"], input=["policy", "student_encoder"]),
        "critic": source["critic"],
        "student_encoder": asdict(TCNNetworkCfg(input=["history"], output_dim=4, hidden_dims=[8, 8])),
        "teacher_encoder": dict(
            source["encoder"],
            frozen=True,
            pretrained_cfg={"path": str(path), "state_dict_key": "network_state_dict", "prefix": "terms.encoder."},
        ),
        "teacher_mean": dict(source["mean"], input=["teacher_encoder"], frozen=True),
        "teacher_policy": dict(
            source["actor"],
            input=["policy", "teacher_mean"],
            output_dim=2,
            frozen=True,
            pretrained_cfg={"path": str(path), "state_dict_key": "network_state_dict", "prefix": "terms.actor."},
        ),
    }
    cfg["loss"] = {
        "action_imitation": asdict(DistillationLossCfg(target="teacher_policy", trains=["actor", "student_encoder"])),
        "feature_matching": asdict(
            DistillationLossCfg(prediction="student_encoder", target="teacher_mean", trains=["student_encoder"])
        ),
    }
    algo = CompositionalPPO.construct_algorithm(obs, env, cfg, "cpu")
    algo.train_mode()
    frozen = {n: copy.deepcopy(algo.networks.terms[n].state_dict()) for n in algo.networks.frozen}
    before = copy.deepcopy(algo.networks.terms["student_encoder"].state_dict())
    rollout(algo, env)
    result = algo.update()
    assert {"loss/action_imitation", "loss/feature_matching", "surrogate"}.issubset(result)
    assert any(not torch.equal(v, algo.networks.terms["student_encoder"].state_dict()[k]) for k, v in before.items())
    for name, state in frozen.items():
        assert not algo.networks.terms[name].training
        for key, value in state.items():
            torch.testing.assert_close(algo.networks.terms[name].state_dict()[key], value, rtol=0, atol=0)
    assert algo.networks.observation_groups("actor") == ["policy", "history"]
    checkpoint = algo.save()
    checkpoint["iter"] = 1
    path.unlink()
    for term in cfg["networks"].values():
        term.pop("pretrained_cfg", None)
    restored = CompositionalPPO.construct_algorithm(obs, env, cfg, "cpu")
    restored.load(checkpoint, None, True)
    restored.eval_mode()
    torch.testing.assert_close(restored.actor(obs), algo.actor(obs))
    # Only deployable observations are provided to the scripted student.
    exported = torch.jit.script(restored.actor.as_jit())
    flat = torch.cat([obs["policy"], obs["history"].flatten(1)], dim=-1)
    torch.testing.assert_close(exported(flat), restored.actor(obs))
    changed = obs.clone()
    changed["history"][:, 0, :] += 10
    assert not torch.allclose(restored.actor(changed), restored.actor(obs))
