# DragPaint dataset

## Project Profile

This repository presents **DragPaint**, a dataset constructed for drag-based ancient painting image editing. The currently released data are provided in the `data` folder and include source images, user-specified drag operations, warped intermediate previews, reference edited results, and corresponding mask-and-point metadata.

## DragPaint

Drag-based image editing provides an intuitive way to manipulate local image content through sparse drag points and an editable region mask. For ancient paintings, however, successful editing requires not only accurate geometric deformation, but also coherent reconstruction of brush textures, color transitions, and local structures.

To support research in this setting, we construct **DragPaint**, a dataset focusing on local deformation and subsequent content completion for ancient painting images. Each sample records the source image, user-specified drag operation, warped preview, reference edited result, and the corresponding editing annotations, providing a unified basis for studying geometric control and structure-aware local reconstruction.

The full dataset contains 1,200 samples at a resolution of 512 x 512. The metadata file `meta_data_i4p.pkl` contains two fields: `mask`, a binary editing mask with values in `{0, 1}`, and `points`, a list of user-defined drag control points. Together, these annotations support both drag-aware geometric deformation and inpainting-based local content completion.

This repository contains only the self-built DragPaint dataset under the `data` folder and does not include DragBench-DR, DragBench-SR, or other external benchmark datasets. The released samples are intended to support the evaluation of drag accuracy, boundary consistency, local content preservation, and style-consistent completion in ancient painting editing.

## data format

Each sample is organized as follows:

```text
data/
  sample_name/
    original_image.png
    user_drag_i4p.png
    preview_image.png
    result.png
    meta_data_i4p.pkl
```

`original_image.png` is the source image before editing. `user_drag_i4p.png` visualizes the user-specified drag operation. `preview_image.png` is the warped intermediate result before inpainting. `result.png` is the reference edited image. `meta_data_i4p.pkl` stores the editing mask and drag control points.

# code

MagicDrag provides point-based editing for Chinese landscape paintings using deformation-aware conditioning and boundary-guided reconstruction. The implementation supports SD1.5 Inpainting, SD2 Inpainting, SDXL Inpainting, and FLUX.1 Fill-dev through a shared training, inference, and evaluation interface.

The commands below assume that the implementation is placed in `code/` alongside the repository's `data/` directory. Model files and generated outputs are stored outside `code/`.

## Models

| Model | Download |
|---|---|
| SD1.5 Inpainting, LCM-LoRA, and TAESD | [ModelScope](https://modelscope.cn/models/Dirry525/MagicDrag/files) |
| SD2 Inpainting | [Hugging Face](https://huggingface.co/sd2-community/stable-diffusion-2-inpainting) |
| SDXL Inpainting | [Hugging Face](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) |
| FLUX.1 Fill-dev | [Hugging Face](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) |

## MagicDrag weights

| Checkpoint | Download |
|---|---|
| MagicDrag SD1.5 best checkpoint | [magicdrag_sd15_best.pt](https://modelscope.cn/models/Dirry525/MagicDrag/resolve/master/checkpoints/magicdrag_sd15_best.pt) |
| MagicDrag SD2 best checkpoint | [magicdrag_sd2_best.pt](https://modelscope.cn/models/Dirry525/MagicDrag/resolve/master/checkpoints/magicdrag_sd2_best.pt) |
| MagicDrag SDXL best checkpoint | [magicdrag_sdxl_best.pt](https://modelscope.cn/models/Dirry525/MagicDrag/resolve/master/checkpoints/magicdrag_sdxl_best.pt) |
| MagicDrag FLUX Fill best checkpoint | [magicdrag_flux_fill_best.pt](https://modelscope.cn/models/Dirry525/MagicDrag/resolve/master/checkpoints/magicdrag_flux_fill_best.pt) |

The published MagicDrag checkpoints use an earlier structure and are incompatible with the current implementation; retraining is required.

## Installation and downloads

Use Python 3.10 or later and a PyTorch environment with CUDA support for GPU execution. Run the following commands from the repository root:

```bash
cd code
python -m pip install -r requirements.txt
hf auth login
bash sh/download_all.sh
```

Accept the FLUX access conditions on its Hugging Face page before downloading. The downloader retrieves SD1.5, LCM-LoRA, TAESD, and the MagicDrag checkpoints from ModelScope, and the other backbones from the repositories listed above. SD2 uses a community mirror of the deprecated original repository.

For individual downloads:

```bash
bash sh/01_sd15.sh
bash sh/02_native.sh
bash sh/03_weights.sh
```

Files are saved to `../MagicDrag_models`, with separate `base_models/`, `auxiliary/`, and `checkpoints/` directories. Successful downloads update model locations and `legacy_checkpoints` archive paths in `paths.local.json`, without replacing the current-model `checkpoints` paths. The four archived MagicDrag checkpoints are checked against their recorded SHA-256 hashes.

To change the storage location, use `--model-root /path/to/MagicDrag_models` consistently for all download steps. On Windows PowerShell, use `python sh/download.py --only all` instead of the Bash command.

## Data configuration

Edit `paths.local.json` after downloading. Set `eval_data` to `../data` to use the repository samples, and set `train_data` to a separate training split. Relative paths are resolved from the configuration file's directory.

The loader reads `original_image.png` and `meta_data_i4p.pkl`; training and reference-based evaluation also require `result.png`. Drag points use original-image `(x, y)` coordinates in alternating handle–target order. The warped preview is recomputed from these annotations.

Full evaluation additionally requires `md_model` for DIFT-based MD and `alexnet` for LPIPS. These evaluation dependencies are not included in the model download scripts. Keep training and evaluation samples separate.

Check the configured paths before running:

```bash
magicdrag doctor --backbone sd15
```

## Training

All commands below are run from `code/`. To train the current implementation:

```bash
magicdrag train --backbone sd15 --output ../MagicDrag_runs/train --device cuda:0
```

The best checkpoint is saved to `../MagicDrag_runs/train/checkpoints/best.pt`. To resume an interrupted run, retain its configuration and output directory:

```bash
magicdrag train --backbone sd15 --output ../MagicDrag_runs/train --device cuda:0 --resume
```

All four backbones use FP32 training and evaluation, with mixed-precision training and TF32 disabled. Inference defaults to FP16; use `--dtype float32` when full-precision inference is required. Training uses 512 x 512 images, a batch size of 3, and 800 epochs. SD1.5 retains the manuscript's eight-step LCM inference; other backbones retain their native sampler settings. Training budgets can be adjusted with `--epochs`, `--batch-size`, and `--microbatch-size`. Batch size must be divisible by microbatch size. Defaults are provided in `configs/`.

## Inference and evaluation

Select a checkpoint trained with the current implementation:

```bash
magicdrag infer --backbone sd15 --checkpoint ../MagicDrag_runs/train/checkpoints/best.pt --output ../MagicDrag_runs/images --device cuda:0
```

Inputs are read from `eval_data`. Edited images are saved under `images/<sample-key>/dragged_image.png` in the output directory, together with per-sample records and performance statistics.

Evaluate the saved results using the same output directory:

```bash
magicdrag evaluate --backbone sd15 --output ../MagicDrag_runs/images --device cuda:0
```

Evaluation includes image-quality, drag-accuracy, boundary, path, and outside-region metrics. Per-sample scores and summary statistics are written to `metrics/per_sample.csv` and `metrics/summary.csv`. Add `--pixel-only` to omit MD and LPIPS when their dependencies are unavailable.

Replace `sd15` with `sd2`, `sdxl`, or `flux_fill` to select another backbone, and use its corresponding checkpoint. Repeating an unchanged inference command resumes sample processing; use a new output directory when changing the experiment configuration.

For additional options and CPU tests:

```bash
magicdrag --help
python -m pytest -q
```

Full-backbone GPU training and inference have not yet been validated for the current implementation. Model weights and external dependencies remain subject to their respective licenses.
