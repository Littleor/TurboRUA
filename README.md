<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img src="assets/logo.svg" alt="TurboRUA" width="300">
</picture>

### Think Faster, Act Better: Scaling Down Tool-Free Robot-Use Agents

<a href="https://littleor.github.io/TurboRUA/"><img src="assets/badges/project-page.svg" alt="Project Page"></a>
<a href="https://huggingface.co/collections/336labs/turborua"><img src="assets/badges/huggingface-models.svg" alt="Hugging Face Models"></a>
<a href="https://huggingface.co/datasets/336labs/TurboRUA-Data"><img src="assets/badges/huggingface-datasets.svg" alt="Hugging Face Datasets"></a>

</div>

**TurboRUA** is a 4B tool-free robot-use agent: a vision-language model (Qwen3.5-4B) that controls a robot directly from RGB observations, with no external perception stack or motion primitives.

<p align="center"><img src="assets/overview.png" width="100%" alt="TurboRUA overview"></p>

- **Train lightly.** 344 A100 GPU-hours on a single 8×A100 node (8 h SFT + 35 h RL).
- **Think faster.** 8.62 s per action on one RTX 5090, 3.6× faster than 27B PEAR (31.02 s).
- **Act better.** 74.7% on LIBERO, on par with 27B PEAR (74.4%); 68.9% on unseen LIBERO-Plus perturbations and 63.3% on LIBERO-Para, ahead of both 27B PEAR and the tool-augmented CaPtain-4B.

The recipe combines policy-mediated distillation for cold-start SFT; online RL with a privileged process reward, a token-level degeneration penalty and an action-efficiency reward; and a training-free sliding context window at inference.

## Release

- [ ] Paper
- [ ] Model checkpoints
- [ ] Training data
- [ ] Training and evaluation code

## Citation

```bibtex
@misc{zhang2026turborua,
  title        = {Think Faster, Act Better: Scaling Down Tool-Free Robot-Use Agents},
  author       = {Zhang, Dengming and Tang, Jun-Tao and Wang, Kengyi and Hu, Xiru and Wang, Chenyu and Liu, Minghao and Xie, Enrong and Yang, Yilin and Chen, Mingda},
  year         = {2026},
  howpublished = {\url{https://littleor.github.io/TurboRUA/}},
  note         = {Project page}
}
```
