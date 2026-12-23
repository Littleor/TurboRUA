import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from repository import REPO
from turborua.sft.zero2 import (
    EpochExport,
    SwanLabLogger,
    format_swanlab_metrics,
    prune_resume_states,
    should_enable_swanlab,
)


def _make_zero2_checkpoint(root: Path, step: int) -> Path:
    ckpt = root / f"checkpoint-{step}"
    (ckpt / f"global_step{step}").mkdir(parents=True)
    (ckpt / f"global_step{step}" / "zero_pp_rank_0_mp_rank_00_optim_states.pt").write_bytes(b"optim")
    (ckpt / f"global_step{step}" / "mp_rank_00_model_states.pt").write_bytes(b"model")
    for name in (
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "trainer_state.json",
        "latest",
        "zero_to_fp32.py",
        "scheduler.pt",
        "rng_state_0.pth",
        "rng_state_1.pth",
    ):
        (ckpt / name).write_text(f"{name}-{step}")
    return ckpt


def test_epoch_export_keeps_every_epoch_weights_and_only_latest_resume_state(tmp_path):
    ckpt_dir = tmp_path / "ckpt"
    args = SimpleNamespace(output_dir=str(ckpt_dir))
    callback = EpochExport()

    c1 = _make_zero2_checkpoint(ckpt_dir, 822)
    callback.on_save(args, SimpleNamespace(is_world_process_zero=True, global_step=822, epoch=1.0), None)
    assert (tmp_path / "models" / "epoch_1").resolve() == c1.resolve()
    assert (c1 / "global_step822").is_dir()
    assert (c1 / "scheduler.pt").is_file()

    c2 = _make_zero2_checkpoint(ckpt_dir, 1644)
    callback.on_save(args, SimpleNamespace(is_world_process_zero=True, global_step=1644, epoch=2.0), None)
    assert (tmp_path / "models" / "epoch_2").resolve() == c2.resolve()

    # Earlier epoch keeps all Hugging Face model files and trainer metadata, without resume state.
    for kept in ("model.safetensors", "config.json", "tokenizer.json", "chat_template.jinja", "trainer_state.json"):
        assert (c1 / kept).is_file()
    for pruned in ("global_step822", "latest", "zero_to_fp32.py", "scheduler.pt", "rng_state_0.pth", "rng_state_1.pth"):
        assert not (c1 / pruned).exists()

    # Latest epoch retains full resume state.
    assert (c2 / "global_step1644" / "zero_pp_rank_0_mp_rank_00_optim_states.pt").is_file()
    assert (c2 / "scheduler.pt").is_file()
    assert (c2 / "rng_state_0.pth").is_file()
    assert (c2 / "latest").is_file()


def test_prune_resume_states_ignores_newer_checkpoints_and_non_checkpoint_dirs(tmp_path):
    c1 = _make_zero2_checkpoint(tmp_path, 100)
    c2 = _make_zero2_checkpoint(tmp_path, 200)
    c3 = _make_zero2_checkpoint(tmp_path, 300)
    other = tmp_path / "notes"
    other.mkdir()
    (other / "scheduler.pt").write_text("keep")

    prune_resume_states(tmp_path, keep=c2)

    assert not (c1 / "global_step100").exists()
    assert (c2 / "global_step200").is_dir()
    assert (c3 / "global_step300").is_dir()
    assert (other / "scheduler.pt").is_file()


def test_should_enable_swanlab_respects_preflight_mode_flag_and_api_key():
    with_key = {"SWANLAB_API_KEY": "secret-key", "SWANLAB_MODE": "cloud"}
    without_key = {"SWANLAB_MODE": "cloud"}
    disabled = {"SWANLAB_API_KEY": "secret-key", "SWANLAB_MODE": "DISABLED"}

    assert not should_enable_swanlab(True, preflight=True, env=with_key)
    assert not should_enable_swanlab(None, preflight=True, env=with_key)
    assert not should_enable_swanlab(True, preflight=False, env=disabled)
    assert not should_enable_swanlab(None, preflight=False, env=disabled)
    assert not should_enable_swanlab(False, preflight=False, env=with_key)
    assert should_enable_swanlab(True, preflight=False, env=without_key)
    assert should_enable_swanlab(None, preflight=False, env=with_key)
    assert not should_enable_swanlab(None, preflight=False, env=without_key)


def test_format_swanlab_metrics_maps_training_lr_and_summary():
    optimizer = SimpleNamespace(
        param_groups=[
            {"lr": 0.0, "initial_lr": 5e-6},
            {"lr": 0.0, "initial_lr": 1e-5},
        ]
    )
    step1 = format_swanlab_metrics(
        {
            "loss": 1.26,
            "grad_norm": torch.tensor(11.22),
            "learning_rate": 0.0,
            "padded_tokens": 190720,
            "packed_tokens": 94575,
            "supervised_tokens": 46491,
            "step": 1,
            "peak_gib": 19.7,
            "epoch": 0.001217,
            "flag": True,
            "note": "ignored",
        },
        optimizer=optimizer,
    )
    assert step1["train/loss"] == pytest.approx(1.26)
    assert step1["train/grad_norm"] == pytest.approx(11.22)
    assert step1["train/lr"] == 0.0
    assert step1["train/lr_merger"] == 0.0
    assert step1["train/padded_tokens"] == 190720
    assert step1["train/packed_tokens"] == 94575
    assert step1["train/supervised_tokens"] == 46491
    assert step1["perf/peak_gib"] == pytest.approx(19.7)
    assert "train/step" not in step1
    assert "train/learning_rate" not in step1
    assert "train/flag" not in step1
    assert "train/note" not in step1

    optimizer.param_groups[0]["lr"] = 5e-6
    optimizer.param_groups[1]["lr"] = 1e-5
    step_peak = format_swanlab_metrics({"loss": 0.9, "learning_rate": 5e-6}, optimizer=optimizer)
    assert step_peak["train/lr"] == pytest.approx(1e-5)
    assert step_peak["train/lr_merger"] == pytest.approx(5e-6)

    single_lr = format_swanlab_metrics({"loss": 0.9, "learning_rate": 1e-5}, optimizer=None)
    assert single_lr["train/lr"] == pytest.approx(1e-5)
    assert "train/lr_merger" not in single_lr

    summary = format_swanlab_metrics(
        {
            "train_runtime": 18000.0,
            "train_samples_per_second": 0.9,
            "train_steps_per_second": 0.22,
            "train_loss": 0.45,
            "total_flos": 1e18,
            "epoch": 5.0,
        }
    )
    assert summary == {
        "summary/train_runtime": 18000.0,
        "summary/train_samples_per_second": 0.9,
        "summary/train_steps_per_second": 0.22,
        "summary/train_loss": 0.45,
        "summary/total_flos": 1e18,
    }


def test_swanlab_logger_rank0_lifecycle_and_signature_compat(tmp_path, monkeypatch):
    events = []
    fake = ModuleType("swanlab")

    def fake_login(*, api_key=None):
        events.append(("login", api_key))

    def fake_init(*, project=None, name=None, log_dir=None, mode=None, config=None):
        events.append(("init", project, name, log_dir, mode, config))

    def fake_log(data, step=None):
        events.append(("log", dict(data), step))

    def fake_finish():
        events.append(("finish",))

    fake.login = fake_login
    fake.init = fake_init
    fake.log = fake_log
    fake.finish = fake_finish
    monkeypatch.setitem(sys.modules, "swanlab", fake)
    monkeypatch.setenv("SWANLAB_API_KEY", "test-api-key")
    monkeypatch.setenv("SWANLAB_MODE", "cloud")
    monkeypatch.delenv("SWANLAB_LOG_DIR", raising=False)

    logger = SwanLabLogger(
        project_name="turborua-sft",
        experiment_name="exp-1",
        log_dir=tmp_path / "swanlog",
        config={"backend": "zero2"},
    )
    # Non-zero ranks never touch SwanLab.
    worker_state = SimpleNamespace(is_world_process_zero=False, global_step=1)
    logger.on_train_begin(None, worker_state, None)
    logger.on_log(None, worker_state, None, logs={"loss": 1.0, "step": 1})
    logger.on_train_end(None, worker_state, None)
    assert events == []

    # Rank 0 logs in, initializes, logs formatted metrics, and finishes idempotently.
    rank0 = SimpleNamespace(is_world_process_zero=True, global_step=7)
    opt = SimpleNamespace(param_groups=[{"lr": 5e-6, "initial_lr": 5e-6}, {"lr": 1e-5, "initial_lr": 1e-5}])
    logger.on_train_begin(None, rank0, None)
    logger.on_log(
        None,
        rank0,
        None,
        logs={"loss": 0.8, "learning_rate": 5e-6, "peak_gib": 24.5, "step": 7},
        optimizer=opt,
    )
    logger.on_train_end(None, rank0, None)
    logger.finish()

    assert events == [
        ("login", "test-api-key"),
        ("init", "turborua-sft", "exp-1", str(tmp_path / "swanlog"), "cloud", {"backend": "zero2"}),
        ("log", {"train/loss": 0.8, "train/lr": 1e-5, "train/lr_merger": 5e-6, "perf/peak_gib": 24.5}, 7),
        ("finish",),
    ]

    # Legacy swanlab.init(experiment_name=..., logdir=...) and local mode skip login.
    events.clear()
    legacy = ModuleType("swanlab")

    def legacy_login(*, api_key=None):
        events.append(("login", api_key))

    def legacy_init(*, project=None, experiment_name=None, logdir=None, mode=None, config=None):
        events.append(("legacy_init", project, experiment_name, logdir, mode))

    legacy.login = legacy_login
    legacy.init = legacy_init
    legacy.log = fake_log
    legacy.finish = fake_finish
    monkeypatch.setitem(sys.modules, "swanlab", legacy)
    monkeypatch.setenv("SWANLAB_MODE", "local")
    monkeypatch.setenv("SWANLAB_LOG_DIR", str(tmp_path / "custom_swanlog"))

    legacy_logger = SwanLabLogger("proj", "exp-local", tmp_path / "unused", {})
    legacy_logger.on_train_begin(None, rank0, None)
    legacy_logger.finish()
    assert events == [
        ("legacy_init", "proj", "exp-local", str(tmp_path / "custom_swanlog"), "local"),
        ("finish",),
    ]

    # Missing swanlab raises a clear actionable RuntimeError.
    monkeypatch.setitem(sys.modules, "swanlab", None)
    missing_logger = SwanLabLogger("proj", "exp-missing", tmp_path / "swanlog", {})
    with pytest.raises(RuntimeError, match="--no-swanlab"):
        missing_logger.on_train_begin(None, rank0, None)


def test_swanlab_logger_real_offline_run(tmp_path, monkeypatch):
    pytest.importorskip("swanlab")
    log_dir = tmp_path / "swanlog"
    monkeypatch.setenv("SWANLAB_MODE", "offline")
    monkeypatch.setenv("SWANLAB_LOG_DIR", str(log_dir))
    monkeypatch.delenv("SWANLAB_API_KEY", raising=False)

    logger = SwanLabLogger(
        project_name="turborua-sft-test",
        experiment_name="offline-smoke",
        log_dir=log_dir,
        config={"backend": "zero2", "lr": 1e-5},
    )
    rank0 = SimpleNamespace(is_world_process_zero=True, global_step=1)
    opt = SimpleNamespace(param_groups=[{"lr": 5e-6, "initial_lr": 5e-6}, {"lr": 1e-5, "initial_lr": 1e-5}])
    logger.on_train_begin(None, rank0, None)
    try:
        logger.on_log(
            None,
            rank0,
            None,
            logs={"loss": 1.25, "grad_norm": 4.2, "learning_rate": 5e-6, "peak_gib": 18.5, "step": 1, "epoch": 0.1},
            optimizer=opt,
        )
        logger.on_train_end(None, rank0, None)
    finally:
        logger.finish()

    assert list(log_dir.glob("run-*"))


def test_run_sft_zero2_loads_swanlab_env_and_forwards_flags(tmp_path):
    work_dir = tmp_path / "work"
    verl_env = tmp_path / "env"
    data_dir = tmp_path / "data"
    run_dir = tmp_path / "runs" / "my_zero2_run"
    data_dir.mkdir(parents=True)
    (verl_env / "bin").mkdir(parents=True)
    (verl_env / "bin" / "python").symlink_to(sys.executable)
    record_file = tmp_path / "torchrun_record.json"
    torchrun = verl_env / "bin" / "torchrun"
    torchrun.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"Path({str(record_file)!r}).write_text(json.dumps({{'argv': sys.argv[1:], 'env': dict(os.environ)}}))\n"
    )
    torchrun.chmod(0o755)

    def launch(extra_env=None, extra_args=()):
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "WORK_DIR": str(work_dir),
            "VERL_ENV": str(verl_env),
            "DATA_DIR": str(data_dir),
            "RUN": str(run_dir),
            **(extra_env or {}),
        }
        result = subprocess.run(
            ["bash", str(REPO / "examples/sft/run_sft.sh"), *extra_args],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.returncode == 0
        return json.loads(record_file.read_text())

    # Without swanlab.env or SWANLAB_API_KEY: passes --no-swanlab.
    without_key = launch()
    assert "--no-swanlab" in without_key["argv"]
    assert "--project-name" in without_key["argv"]
    assert without_key["argv"][without_key["argv"].index("--project-name") + 1] == "turborua-sft"
    assert without_key["argv"][without_key["argv"].index("--experiment-name") + 1] == "my_zero2_run"
    assert without_key["env"]["SWANLAB_LOG_DIR"] == str(run_dir / "swanlog")
    assert without_key["env"]["SWANLAB_MODE"] == "cloud"

    # With $WORK_DIR/secrets/swanlab.env: exports key and passes --swanlab.
    secrets = work_dir / "secrets"
    secrets.mkdir(parents=True)
    (secrets / "swanlab.env").write_text("SWANLAB_API_KEY=from-secrets-file\n")
    with_secret = launch(extra_env={"PROJECT_NAME": "custom-proj", "EXPERIMENT_NAME": "custom-exp"})
    assert "--swanlab" in with_secret["argv"]
    assert with_secret["env"]["SWANLAB_API_KEY"] == "from-secrets-file"
    assert with_secret["argv"][with_secret["argv"].index("--project-name") + 1] == "custom-proj"
    assert with_secret["argv"][with_secret["argv"].index("--experiment-name") + 1] == "custom-exp"

    # Explicit LOGGER without swanlab disables it even when the secret file exists.
    console_only = launch(extra_env={"LOGGER": "[console]"})
    assert "--no-swanlab" in console_only["argv"]
    assert "--swanlab" not in console_only["argv"]
