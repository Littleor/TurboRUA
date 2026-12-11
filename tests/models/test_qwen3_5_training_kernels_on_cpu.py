from types import SimpleNamespace

import pytest

from turborua.models.qwen3_5.trainer.training_kernels import Qwen3_5TrainingKernels


def test_qwen3_5_training_kernels_reject_other_model_types():
    other = SimpleNamespace(config=SimpleNamespace(model_type="llama"))

    with pytest.raises(NotImplementedError, match="for Qwen3.5, not llama"):
        Qwen3_5TrainingKernels.install(other, fp32_residual=True, use_fused_kernels=True, fused_kernels_backend="torch")


def test_qwen3_5_training_kernels_install_all_portable_patches(monkeypatch):
    from turborua.models.qwen3_5.trainer import training_kernels as module

    installed = []
    monkeypatch.setattr(module.BatchedVisionAttention, "install", lambda cls: installed.append(("vision", cls.__name__)))
    monkeypatch.setattr(module.Fp32ResidualStream, "install", lambda m: installed.append(("residual", m)))
    monkeypatch.setattr(module.Fp32Head, "install", lambda head: installed.append(("head", head)))
    monkeypatch.setattr(module.PreciseRMSNorm, "install", lambda lm: installed.append(("rms_norm", lm)))
    monkeypatch.setattr(module.ForwardWithTorchBackend, "install", lambda cls: installed.append(("forward", cls)))

    fake = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen3_5"),
        lm_head="lm_head",
        model=SimpleNamespace(language_model="language_model"),
    )

    Qwen3_5TrainingKernels.install(fake, fp32_residual=True, use_fused_kernels=True, fused_kernels_backend="torch")

    assert installed == [
        ("vision", "Qwen3_5VisionAttention"),
        ("vision", "Qwen3_5MoeVisionAttention"),
        ("residual", fake),
        ("head", "lm_head"),
        ("rms_norm", "language_model"),
        ("forward", SimpleNamespace),
    ]
