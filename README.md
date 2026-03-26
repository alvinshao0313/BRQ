# MXFP4 Inference Workspace for Block Rotation is All You Need for MXFP4 Quantization

[![arXiv](https://img.shields.io/badge/arXiv-2511.04214-b31b1b.svg)](https://arxiv.org/abs/2511.04214)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-green.svg)](https://developer.nvidia.com/cuda-toolkit)

This repository is an inference-only research workspace built for the paper [Block Rotation is All You Need for MXFP4 Quantization](https://arxiv.org/abs/2511.04214).

It focuses only on the local functionality added in this workspace for MXFP4 `W4A4` inference experiments on NVIDIA Blackwell GPUs. This repository does not provide a local QAT or training branch.

## Installation

This workspace is intended to be installed from pinned sources for reproducibility.

- `CUTLASS` is kept as a pinned git submodule under `third_party/cutlass`.
- `fast-hadamard-transform` should be installed from the tested upstream commit instead of a floating latest version.
- All commands below assume the `base` conda environment.

```bash
git clone https://github.com/alvinshao0313/BRQ.git
cd BRQ
git submodule update --init --recursive

conda activate base

pip install git+https://github.com/Dao-AILab/fast-hadamard-transform.git@e7706faf8d1c3b9f241e36860640ad1dac644ede
pip install -e FP-Quant/inference_lib
pip install --no-build-isolation -e .
```

The current workspace was tested with:

- `third_party/cutlass` pinned at `b2ca083d2bb96c41d9b3c5a930637c641f6669bf`
- `fast-hadamard-transform` pinned at `e7706faf8d1c3b9f241e36860640ad1dac644ede`

## What This Workspace Supports

The current workspace supports the following inference paths:

- `BF16` end-to-end baseline benchmarking in Transformers.
- `MXFP4 W4A4` end-to-end benchmarking with dynamic activation quantization via `transformers + fp_quant + qutlass`.
- A true `transform_init="none"` inference path for MXFP4, which removes online rotation while keeping dynamic activation quantization.
- Selective block rotation by module suffix, for example `--transform-init hadamard --transform-modules down_proj`, so only `down_proj` uses Hadamard while all other linear layers stay on the `none` path.
- A standalone full-channel FHT benchmark path for selected modules (default: `down_proj`) implemented in Python with `fast_hadamard_transform`, while reusing the `none` MXFP4 quantization and GEMM path underneath.

All Python commands below should be run in the `base` conda environment.

## Benchmark Scripts

### `benchmark_llama32_mxfp4.py`

This script benchmarks the standard end-to-end BF16 and MXFP4 inference paths and reports:

- `prefill_time_s`
- `ttft_s`
- `decode_only_time_s`
- `total_generation_time_s`
- decode throughput
- end-to-end throughput

Example commands:

BF16 baseline:

```bash
conda run -n base python benchmark_llama32_mxfp4.py \
  --model /root/autodl-tmp/qutlass/Llama-3.2-1B \
  --mode bf16 \
  --target-input-tokens 2048 \
  --max-new-tokens 4 \
  --batch-size 8 \
  --warmup 3 \
  --repeat 10
```

MXFP4 with the true `none` path:

```bash
conda run -n base python benchmark_llama32_mxfp4.py \
  --model /root/autodl-tmp/qutlass/Llama-3.2-1B \
  --mode mxfp4 \
  --transform-init none \
  --forward-method abs_max \
  --hadamard-group-size 32 \
  --target-input-tokens 2048 \
  --max-new-tokens 4 \
  --batch-size 8 \
  --warmup 3 \
  --repeat 10
```

MXFP4 with Hadamard applied only to `down_proj`:

```bash
conda run -n base python benchmark_llama32_mxfp4.py \
  --model /root/autodl-tmp/qutlass/Llama-3.2-1B \
  --mode mxfp4 \
  --transform-init hadamard \
  --transform-modules down_proj \
  --forward-method abs_max \
  --hadamard-group-size 32 \
  --target-input-tokens 2048 \
  --max-new-tokens 4 \
  --batch-size 8 \
  --warmup 3 \
  --repeat 10
```

Pure prefill comparison:

```bash
conda run -n base python benchmark_llama32_mxfp4.py \
  --model /root/autodl-tmp/qutlass/Llama-3.2-1B \
  --mode mxfp4 \
  --transform-init none \
  --forward-method abs_max \
  --hadamard-group-size 32 \
  --target-input-tokens 2048 \
  --max-new-tokens 1 \
  --batch-size 8 \
  --warmup 5 \
  --repeat 50
```

### `benchmark_downproj_full_fht_mxfp4.py`

This script benchmarks a separate research path:

- only selected modules (default: `down_proj`) apply full-channel FHT on the input;
- the corresponding weights are pre-rotated once in Python;
- quantization and MXFP4 GEMM still reuse the `none` path.

Example command:

```bash
conda run -n base python benchmark_downproj_full_fht_mxfp4.py \
  --model /root/autodl-tmp/qutlass/Llama-3.2-1B \
  --target-input-tokens 2048 \
  --max-new-tokens 4 \
  --batch-size 8 \
  --warmup 3 \
  --repeat 10
```

Example with `batch_size=32` and `input_length=512`:

```bash
conda run -n base python benchmark_downproj_full_fht_mxfp4.py \
  --model /root/autodl-tmp/qutlass/Llama-3.2-1B \
  --target-input-tokens 512 \
  --max-new-tokens 4 \
  --batch-size 32 \
  --warmup 3 \
  --repeat 10
```

This path requires `fast_hadamard_transform` to be available in the active `base` environment.

## Related Repositories

This workspace relies on the following repositories and codebases:

- [QuTLASS](https://github.com/IST-DASLab/qutlass)
- [FP-Quant](https://github.com/IST-DASLab/FP-Quant)
- [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)
- [fast-hadamard-transform](https://github.com/Dao-AILab/fast-hadamard-transform)

## Citation

If this workspace contributes to your research, please cite the paper it is built for:

```bibtex
@misc{shao2025blockrotationallyouneed,
      title={Block Rotation is All You Need for MXFP4 Quantization},
      author={Yuantian Shao and Peisong Wang and Yuanteng Chen and Chang Xu and Zhihui Wei and Jian Cheng},
      year={2025},
      eprint={2511.04214},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2511.04214},
}
```

If your use also depends on the upstream kernel and quantization infrastructure, please additionally cite the upstream repositories above as appropriate.
