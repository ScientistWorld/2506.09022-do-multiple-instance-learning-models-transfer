# Do Multiple Instance Learning Models Transfer?

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2506.09022"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2506.09022-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2506.09022](https://arxiv.org/abs/2506.09022) |
|:---|:---|

## Summary

This paper asks whether supervised MIL aggregators for pathology slides transfer across tasks. Its central finding is that initializing a target MIL model from a supervised pretrained source model improves downstream fine-tuning and frozen slide-embedding transfer over random initialization, even across different target tasks.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +106.5 |
| `gpt-5.6-terra-xhigh` | +102.1 |
| `gpt-5.5-xhigh` | +91.5 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2506.09022 --mode innovate --agent claude-code
sw evaluate 2506.09022
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

