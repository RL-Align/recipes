# RL-Align Recipes

[![CPU checks](https://github.com/RL-Align/recipes/actions/workflows/cpu.yml/badge.svg)](https://github.com/RL-Align/recipes/actions/workflows/cpu.yml)

Model-specific guides for RL training, train–rollout consistency and performance
with **RL-Kernel**. Find a model, choose a hardware backend, and follow its recipe.

## Recipes

### Qwen

| Model | Backend | Framework | Allocation | Guide |
| --- | --- | --- | --- | --- |
| Qwen3-8B | NVIDIA CUDA | vime + RL-Kernel | 8 H100 or 4/8 H200 | [Open recipe](models/qwen3-8b/cuda/README.md) |
| Qwen3-8B | AMD ROCm | vime + RL-Kernel | 8 MI300X | [Open recipe](models/qwen3-8b/rocm/README.md) |

### DeepSeek

| Model | Backend | Framework | Allocation | Guide |
| --- | --- | --- | --- | --- |
| DeepSeek-V4 | AMD ROCm | verl + RL-Kernel | 8 GPUs / 32 GPUs | [Open recipe](models/deepseek-v4/rocm/README.md) |

### MiniMax

| Model | Backend | Framework | Allocation | Guide |
| --- | --- | --- | --- | --- |
| MiniMax-H3 | NVIDIA CUDA | verl-omni + RL-Kernel | 8 H100 | [Open recipe](models/minimax-h3/cuda/README.md) |

Checkpoint, model depth, tested configurations and validation status are
specified in each guide.

## Getting started

```bash
git clone https://github.com/RL-Align/recipes.git
cd recipes
```

1. Open the guide for your model and backend.
2. Follow its image, model and data preparation steps, then configure your nodes.
3. Run the provided commands and check the acceptance result and performance report.

Image downloads, version pins and launch commands are documented in each recipe.
Images, weights, datasets and run artifacts remain outside Git.

## Contributing

Add recipes under `models/<model>/<backend>/`. Keep each guide self-contained,
with its own runtime references, configurations and validation record.
See the [contribution guide](docs/recipe-contract.md) for requirements and CPU checks.

## License

Repository code and documentation are [MIT licensed](LICENSE).
Bundled framework patches retain their [upstream licenses](NOTICE.md).
