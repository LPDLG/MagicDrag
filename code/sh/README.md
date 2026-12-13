# 模型下载

在 Linux、WSL 或 Git Bash 中执行。Python 环境需已安装项目依赖。

```bash
cd /path/to/code
python -m pip install -r sh/requirements.txt
hf auth login
bash sh/download_all.sh
```

FLUX 下载前需在 [FLUX.1-Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) 页面接受访问条款。也可使用环境变量 `HF_TOKEN`，不要把 token 写入脚本。

默认下载到 `code` 同级的 `MagicDrag_models`，不受启动命令时的工作目录影响：

```text
parent/
├── code/
│   ├── sh/
│   └── paths.local.json
└── MagicDrag_models/
    ├── base_models/
    │   ├── sd15_inpainting/
    │   ├── sd2/
    │   ├── sdxl/
    │   └── flux_fill/
    ├── auxiliary/
    │   ├── lcm_lora_sd15/
    │   └── taesd/
    └── checkpoints/
        ├── magicdrag_sd15_best.pt
        ├── magicdrag_sd2_best.pt
        ├── magicdrag_sdxl_best.pt
        └── magicdrag_flux_fill_best.pt
```

也可分步下载，或指定其他外部目录：

```bash
bash sh/01_sd15.sh --model-root /data/MagicDrag_models
bash sh/02_native.sh --model-root /data/MagicDrag_models
bash sh/03_weights.sh --model-root /data/MagicDrag_models
```

同一套模型的各步应使用相同目录。`MAGICDRAG_MODEL_ROOT` 可设置默认目录，`PYTHON` 可指定 Python 可执行文件。脚本拒绝将模型下载到 `code` 内。

下载并检查成功后，自动更新 `paths.local.json` 中的基础模型、辅助模型和 `legacy_checkpoints` 归档路径，保留已有数据集、评估依赖和当前模型的 `checkpoints` 配置。分步运行只下载选定类别，其他类别仍须完成后才能使用。中断后重跑相同命令可复用已下载文件。

只查看计划，不下载或改配置：

```bash
bash sh/download_all.sh --dry-run
```

Windows PowerShell 可直接使用相同下载程序：

```powershell
cd path\to\MagicDrag\code
python sh/download.py --only all
```

| 内容 | 来源 |
|---|---|
| SD1.5 Inpainting、LCM、TAESD、四份最佳训练权重 | [Dirry525/MagicDrag](https://modelscope.cn/models/Dirry525/MagicDrag) |
| SD2 Inpainting | [sd2-community/stable-diffusion-2-inpainting](https://huggingface.co/sd2-community/stable-diffusion-2-inpainting) |
| SDXL Inpainting | [diffusers/stable-diffusion-xl-1.0-inpainting-0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) |
| FLUX.1 Fill-dev | [black-forest-labs/FLUX.1-Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) |

SD2 为已停用原官方仓库的社区镜像。FLUX 使用其非商业许可证。Hugging Face 仓库版本固定在 `sources.json` 中；下载 Diffusers 组件，排除根目录重复单文件权重。SD1.5 保留自有仓库内的全部缓存格式。四份最佳权重下载后按 `configs/weights_manifest.json` 校验 SHA-256。

**仓库中的四份 best 仍是历史结构，与当前代码的新输出头不兼容。下载成功不代表可以直接加载；当前结构需要重新训练，或使用兼容检查点。默认推理路径指向 `../MagicDrag_runs/<backbone>_train/checkpoints/best.pt`，下载不会把旧权重设置为当前模型的默认权重。** 本脚本不转换权重或绕过兼容性检查。

本脚本不下载数据集、MD 的独立 SD1.5 模型或 LPIPS 的 AlexNet 权重；完整评估需另行配置这些路径。不要把 SD1.5 Inpainting 直接当作 DIFT 的普通 SD1.5 模型。
