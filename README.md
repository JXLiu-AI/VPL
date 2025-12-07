# VPL: Visual Proxy Learning for Medical Dataset

PyTorch Implementation for the paper "Vpl: Visual proxy learning framework for zero-shot medical image diagnosis" (EMNLP 2024).

## Requirements
* Python 3.9
* PyTorch 1.12
* [CLIP](https://github.com/openai/CLIP)
* scipy
* sklearn
* matplotlib

## Usage

### Visual Proxy Learning with CLIP

To run the code with the default settings (ViT-L/14 backbone):

```bash
python main.py --data_path /path/to/dataset --type brain
```

### Arguments

- `--data_path`: Path to the dataset.
- `--type`: Dataset type (options: `brain`, `eyes`, `Lung`, `Lungs_c`, `Lungs_m`, `imagenet`).
- `-a`, `--arch`: Model architecture (default: `ViT-L/14`).
- `--iters_proxy`: Number of iterations for learning vision proxy (default: 2000).
- `--iters_sinkhorn`: Number of iterations for optimizing Sinkhorn distance (default: 20).
- `--batch-size`: Mini-batch size (default: 256).
- `--lr`: Initial learning rate (default: 10).
- `--k`: Top-k parameter (default: 10).

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@inproceedings{liu2024vpl,
  title={Vpl: Visual proxy learning framework for zero-shot medical image diagnosis},
  author={Liu, Jiaxiang and Hu, Tianxiang and Xiong, Huimin and Du, Jiawei and Feng, Yang and Wu, Jian and Zhou, Joey Tianyi and Liu, Zuozhu},
  booktitle={Findings of the Association for Computational Linguistics: EMNLP 2024},
  pages={9978--9992},
  year={2024}
}
```
