from pathlib import Path
from types import SimpleNamespace

from turborua.sft.zero2 import EpochExport, prune_resume_states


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
