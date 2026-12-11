# Examples

Recipes for training and evaluating TurboRUA (`Qwen/Qwen3.5-4B`):

- **[`models/qwen3_5_4b.sh`](models/qwen3_5_4b.sh)**: Shared Qwen3.5-4B model, rollout, and FSDP2 settings
- **[`sft/`](sft/README.md)**: Cold-start SFT on `336labs/TurboRUA-Data` (`run_sft.sh`)
- **[`rl/`](rl/README.md)**: Online RL Stage 1 on LIBERO (`start_ray.sh`, `run_stage1.sh`)
- **[`eval/`](eval/README.md)**: Evaluation on LIBERO, LIBERO-Plus, LIBERO-Para (with optional training-free sliding context window), plus optional LIBERO-PRO, RoboDojo, RoboLab-120, and general VLM/LLM benchmarks
