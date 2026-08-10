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

We will upload the training as well as the test code and the full dataset at an appropriate time!
