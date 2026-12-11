from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf


class TurboRUAModelMerger:
    """verl's model merger with the fp32 modules of a TurboRUA run: the weights the run's replicas load in fp32
    (rollout.fp32_modules in its config) are written in fp32, the others in bf16. The run's model's MTP layer, which the
    actor does not train and the merge drops, is carried over: the replicas draft with it (MTP_TOKENS)."""

    FP32_MODULES_KEY = "actor_rollout_ref.rollout.fp32_modules"  # in a run's config
    MODEL_PATH_KEY = "actor_rollout_ref.model.path"  # the run's model, in its config
    MTP_PREFIX = "mtp."  # the MTP layer's weights

    def __init__(self, config_path: Path, verl_arguments: list[str]) -> None:
        self.config_path = config_path  # what Hydra recorded at the run's launch
        self.verl_arguments = verl_arguments  # verl's command line, which names no fp32 module

    @classmethod
    def from_command_line(cls) -> TurboRUAModelMerger:
        """The merger of the command line: --config, then verl's own arguments (scripts/export_checkpoint.sh)."""
        parser = argparse.ArgumentParser(description=cls.__doc__)
        parser.add_argument("--config", type=Path, required=True, help="the config Hydra recorded at the run's launch")

        args, verl_arguments = parser.parse_known_args()

        return cls(args.config, verl_arguments)

    def run(self) -> None:
        config = OmegaConf.load(self.config_path)
        fp32_modules = OmegaConf.select(config, self.FP32_MODULES_KEY)
        # TurboRUA's trainer config always holds the key, [] for none: a file without it is not a run's config
        if fp32_modules is None:
            raise ValueError(f"{self.config_path} holds no {self.FP32_MODULES_KEY}: it is not the config of a TurboRUA run")

        command = [sys.executable, "-m", "verl.model_merger", *self.verl_arguments, "--fp32_modules", *fp32_modules]
        subprocess.run(command, check=True)

        target_dir = Path(self.verl_arguments[self.verl_arguments.index("--target_dir") + 1])
        self.carry_mtp(Path(OmegaConf.select(config, self.MODEL_PATH_KEY)), target_dir)

    @classmethod
    def carry_mtp(cls, model_dir: Path, target_dir: Path) -> None:
        """Writes the MTP weights of ``model_dir`` (none: nothing) to ``target_dir``'s mtp.safetensors, next to the
        merged weights in the index, with the config's MTP layer count of ``model_dir``."""
        from safetensors import safe_open
        from safetensors.torch import save_file

        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            weight_map = json.loads(index_path.read_text())["weight_map"]
        else:
            with safe_open(model_dir / "model.safetensors", "pt") as weights:
                weight_map = dict.fromkeys(weights.keys(), "model.safetensors")
        mtp_files = {file for name, file in weight_map.items() if name.startswith(cls.MTP_PREFIX)}
        if not mtp_files:
            return

        mtp_weights = {}
        for file in mtp_files:
            with safe_open(model_dir / file, "pt") as weights:
                names = [name for name in weights.keys() if name.startswith(cls.MTP_PREFIX)]
                mtp_weights.update({name: weights.get_tensor(name) for name in names})
        save_file(mtp_weights, target_dir / "mtp.safetensors", metadata={"format": "pt"})

        # the merge wrote one file or an index of its shards
        target_index_path = target_dir / "model.safetensors.index.json"
        if target_index_path.exists():
            target_index = json.loads(target_index_path.read_text())
        else:
            with safe_open(target_dir / "model.safetensors", "pt") as weights:
                target_index = {"metadata": {}, "weight_map": dict.fromkeys(weights.keys(), "model.safetensors")}
        target_index["weight_map"].update(dict.fromkeys(mtp_weights, "mtp.safetensors"))
        target_index_path.write_text(json.dumps(target_index, indent=2))

        mtp_layer_n = json.loads((model_dir / "config.json").read_text())["text_config"]["mtp_num_hidden_layers"]
        target_config = json.loads((target_dir / "config.json").read_text())
        target_config["text_config"]["mtp_num_hidden_layers"] = mtp_layer_n
        (target_dir / "config.json").write_text(json.dumps(target_config, indent=2))
        print(f"carried {len(mtp_weights)} MTP weights of {model_dir} over to {target_dir}")


if __name__ == "__main__":
    TurboRUAModelMerger.from_command_line().run()
