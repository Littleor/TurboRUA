import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from turborua.utils.model_merger import TurboRUAModelMerger


class SFTExport:
    """An SFT checkpoint as a Hugging Face model directory, which an RL recipe takes as MODEL: verl's merge with the
    weights the replicas keep in fp32 kept in fp32, the base model's MTP layer carried over, and the chat template the
    SFT rendered its episodes with. Written beside the target and renamed into place once complete."""

    def __init__(
        self, checkpoint: Path, model: Path, chat_template: Path, fp32_modules: list[str], target: Path
    ) -> None:
        self.checkpoint = checkpoint  # <run>/ckpt/global_step_<step>
        self.model = model  # the model the SFT started from
        self.chat_template = chat_template
        self.fp32_modules = fp32_modules  # the weights kept in fp32, by module name (trainer.export_fp32_modules)
        self.target = target

    def run(self) -> None:
        partial = self.target.with_name(self.target.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)

        merge = ["merge", "--backend", "fsdp", "--trust-remote-code", "--local_dir", str(self.checkpoint)]
        merge += ["--target_dir", str(partial)] + (["--fp32_modules", *self.fp32_modules] if self.fp32_modules else [])
        subprocess.run([sys.executable, "-m", "verl.model_merger", *merge], check=True)
        TurboRUAModelMerger.carry_mtp(self.model, partial)
        shutil.copyfile(self.chat_template, partial / "chat_template.jinja")

        partial.rename(self.target)
        print(f"exported {self.checkpoint} to {self.target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=SFTExport.__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="<run>/ckpt/global_step_<step>")
    parser.add_argument("--model", type=Path, required=True, help="the model the SFT started from")
    parser.add_argument("--chat-template", type=Path, required=True, help="the template the SFT rendered with")
    parser.add_argument("--fp32-modules", nargs="*", default=[], help="the weights kept in fp32, by module name")
    parser.add_argument("--target", type=Path, required=True, help="the model directory to write")
    args = parser.parse_args()

    SFTExport(args.checkpoint, args.model, args.chat_template, args.fp32_modules, args.target).run()


if __name__ == "__main__":
    main()
