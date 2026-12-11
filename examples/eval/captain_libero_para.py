"""Prepare native CaPtain jobs for LIBERO-Para and aggregate its Host results.

The native runner already forwards instruction-text and init-state-index. A case
namespace in its benchmark column keeps paraphrases of the same task separate.
No simulator, policy, tool, prompt, or task-success implementation is changed.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

COLUMNS = (
    "id",
    "benchmark",
    "cell",
    "variant",
    "suite",
    "task_id",
    "seed",
    "init_index",
    "init_state_file",
    "init_state_sha256",
    "max_case",
    "max_arm",
    "instruction",
)


class CaPtainPara:
    def __init__(self, config):
        self.config = config
        self.cases = []
        for entry in config["env"]:
            env = {key: value[0] for key, value in entry.items()}
            if env["suite"] != "libero_goal" or env["trial_id"] != 0 or not env["paraphrase"].startswith("obj_"):
                raise ValueError("Expected LIBERO-Para Obj cases on libero_goal initial state 0")
            case_id = f"{env['paraphrase']}_task-{env['task_id']}_ver-{env['variant']}"
            benchmark = f"libero_para_obj/{case_id}"
            row = [
                case_id,
                benchmark,
                env["paraphrase"],
                "libero",
                "libero_goal",
                str(env["task_id"]),
                "0",
                "0",
                "-",
                "-",
                "-",
                "-",
                env["instruction"],
            ]
            if any("\t" in value or "\n" in value for value in row):
                raise ValueError("Instructions must fit the native tab-separated manifest")
            self.cases.append(
                dict(uid=case_id, env=env, native_row=row, episode=f"{benchmark}/libero_goal_{env['task_id']}_seed-0")
            )
        if len({case["episode"] for case in self.cases}) != len(self.cases):
            raise ValueError("Duplicate paraphrase identity would overwrite an episode")

    def prepare(self, output, replicas=4):
        output.mkdir(parents=True, exist_ok=True)
        lines = ["\t".join(case["native_row"]) for case in self.cases]
        header = "# " + "\t".join(COLUMNS) + "\n"
        (output / "manifest.tsv").write_text(header + "\n".join(lines) + "\n")
        for index in range(replicas):
            (output / f"shard-{index}.tsv").write_text(header + "\n".join(lines[index::replicas]) + "\n")
        metadata = dict(
            benchmark="LIBERO-Para",
            subset="obj",
            episodes=len(self.cases),
            by_category=dict(Counter(case["env"]["paraphrase"] for case in self.cases)),
            manifest_sha256=hashlib.sha256((output / "manifest.tsv").read_bytes()).hexdigest(),
            source=self.config["source"],
            cases=self.cases,
        )
        (output / "episodes.json").write_text(json.dumps(metadata, indent=2) + "\n")
        return metadata

    def collect(self, run):
        records, missing = [], []
        categories = defaultdict(lambda: dict(episodes=0, successes=0))
        for case in self.cases:
            path = run / case["episode"] / "episode_result.json"
            if not path.is_file():
                missing.append(case["uid"])
                continue
            try:
                raw = path.read_bytes()
                result = json.loads(raw)
            except (FileNotFoundError, json.JSONDecodeError):
                # Native writers publish this file directly; a live progress scan can overlap the write.
                missing.append(case["uid"])
                continue
            if result.get("termination_reason") == "infrastructure_error":
                missing.append(case["uid"])
                continue
            env = case["env"]
            variant = result.get("libero_variant_info", {})
            if (
                (result["suite"], result["task_id"], result["seed"], result["task"])
                != (env["suite"], env["task_id"], 0, env["instruction"])
                or variant.get("instruction") != env["instruction"]
                or variant.get("init_state_index_override") != 0
            ):
                raise ValueError(f"Episode instruction or initial state differs: {case['uid']}")
            success = bool(result["host_final_success"])
            records.append(
                dict(
                    uid=case["uid"],
                    data_source=env["paraphrase"],
                    score=int(success),
                    env=env,
                    source_episode=case["episode"],
                    sha256=hashlib.sha256(raw).hexdigest(),
                )
            )
            category = categories[env["paraphrase"]]
            category["episodes"] += 1
            category["successes"] += success
        successes = sum(row["score"] for row in records)
        summary = dict(
            benchmark="LIBERO-Para",
            subset="obj",
            metric="host_final_success",
            episodes=len(records),
            expected=len(self.cases),
            successes=successes,
            score=successes / len(records) if records else None,
            missing=missing,
            by_data_source={
                key: dict(value, score=value["successes"] / value["episodes"]) for key, value in categories.items()
            },
        )
        return records, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "summarize"))
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replicas", type=int, default=4)
    args = parser.parse_args()
    evaluation = CaPtainPara(json.loads(args.episodes.read_text()))
    if args.action == "prepare":
        result = evaluation.prepare(args.out, args.replicas)
        print(json.dumps({key: value for key, value in result.items() if key != "cases"}, indent=2))
    else:
        records, result = evaluation.collect(args.out)
        if result["missing"]:
            raise SystemExit(f"Incomplete: {result['episodes']}/{result['expected']}")
        values = args.out / "val_dumps"
        values.mkdir(exist_ok=True)
        (values / "eval_0.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
        for path in (values / "eval_0_summary.json", args.out / "summary.json"):
            path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
