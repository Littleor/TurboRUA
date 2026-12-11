"""Build the fixed LIBERO400 panel as an extension of the original LIBERO160."""

import argparse
import hashlib
import json
import random
from pathlib import Path


class LiberoSubsetBuilder:
    def __init__(self, source: Path, seed: int = 42):
        self.source = source
        self.seed = seed

    def build(self) -> dict:
        raw = self.source.read_bytes()
        panel = json.loads(raw)
        groups = []
        tasks = set()
        for group in panel["env"]:
            (suite,) = group["suite"]
            (task,) = group["task_id"]
            trials = list(group["trial_id"])
            assert (suite, task) not in tasks
            tasks.add((suite, task))
            assert len(trials) == len(set(trials)) == 4
            assert all(isinstance(trial, int) and 0 <= trial < 50 for trial in trials)
            count = 16 if suite == "libero_10" else 8
            pool = sorted(set(range(50)) - set(trials))
            rng = random.Random(f"{self.seed}:{suite}:{task}")
            groups.append(dict(group, trial_id=trials + rng.sample(pool, count - len(trials))))
        suites = {"libero_goal", "libero_spatial", "libero_object", "libero_10"}
        assert tasks == {(suite, task) for suite in suites for task in range(10)}
        return dict(
            env_class=panel["env_class"],
            data_source=panel["data_source"],
            env=groups,
            sampling=dict(
                seed=self.seed,
                method="Preserve every LIBERO160 trial. For each task, sample additional distinct trials uniformly "
                "without replacement from the remaining official init IDs 0-49, using a task-specific seed "
                "of '<seed>:<suite>:<task_id>'. Use 8 trials per ordinary task and 16 per libero_10 task.",
                source_subset=self.source.name,
                source_sha256=hashlib.sha256(raw).hexdigest(),
                episodes=400,
                episodes_by_suite={suite: 160 if suite == "libero_10" else 80 for suite in sorted(suites)},
                score="Raw micro average: total successes / 400; Long contributes 160/400 episodes.",
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    configs = root / "turborua/envs/libero/configs"
    parser.add_argument("--base-subset", type=Path, default=configs / "subset_160.json")
    parser.add_argument("--output", type=Path, default=configs / "subset_400.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.write_text(json.dumps(LiberoSubsetBuilder(args.base_subset, args.seed).build(), indent=2) + "\n")


if __name__ == "__main__":
    main()
