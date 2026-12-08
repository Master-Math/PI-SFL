# PI-SFL: Physics-Informed Shape Factor Learning

**PI-SFL** is a two-view RGB framework for food-volume estimation. It uses geometric measurements extracted from segmentation masks to construct an approximate volume anchor and learns a shape-related correction to account for the discrepancy between projected geometry and physical volume. The framework is designed to operate without depth sensing or explicit point-cloud reconstruction.

## Research overview

For an object observed from two RGB views, the geometric anchor is formed from segmentation-derived measurements. The shape-related correction is expressed in logarithmic form,

\[ z = \log(V/P), \qquad \hat V = P\exp(\hat z), \]

where \(P\) denotes the geometric anchor, \(V\) the reference volume, and \(\hat z\) the estimated log-shape-factor correction.

## Repository contents

```text
PI-SFL/
├── docs/
│   └── experimental_protocol.md
├── notebooks/
│   ├── 01_MetaFood3D_PI_SFL.ipynb
│   └── 02_3DPotatoTwin_External_Validation.ipynb
├── results/
│   └── manuscript_reference_metrics.csv
├── scripts/
│   └── run_metafood3d.py
├── src/
│   └── pi_sfl/
│       ├── __init__.py
│       └── geometry.py
├── requirements.txt
└── .gitignore
```

## Installation

Python 3.10–3.12 is recommended. From the repository root, run:

```bash
python -m pip install -r requirements.txt
```

## MetaFood3D data preparation

Expected dataset layout:

```text
MetaFood3D/
├── complete_dataset_nutrition_v2.xlsx
└── Blender_render_images/
    └── <Object_name>/<Food_Type>/.../Original/*.png
```

Set the dataset path and output location before running the preparation script.

### Windows PowerShell

```powershell
$env:METAFOOD3D_ROOT = "D:\Research\MetaFood3D"
$env:PISFL_METAFOOD3D_OUTPUT = ".\outputs\metafood3d"
python scripts/run_metafood3d.py
```

### Linux / macOS

```bash
export METAFOOD3D_ROOT="./data/MetaFood3D"
export PISFL_METAFOOD3D_OUTPUT="./outputs/metafood3d"
python scripts/run_metafood3d.py
```

The script indexes the selected two views, segments the foreground objects, extracts 17 geometric descriptors per view, and exports a CSV feature table.

## 3DPotatoTwin data preparation

The corresponding notebook uses the dataset-provided SfM masks to construct a target-free two-view pair manifest. Access to the dataset is controlled by its original Hugging Face repository: `UTokyo-FieldPhenomics-Lab/3DPotatoTwin`. Request access from the dataset provider and follow its terms.

## Reported research results

The current manuscript reference values are collected in [`results/manuscript_reference_metrics.csv`](results/manuscript_reference_metrics.csv). The primary MetaFood3D evaluation uses 631 observations from 108 objects and five-fold object-grouped cross-validation. The external evaluation uses 285 physical tubers from 3DPotatoTwin and five-fold physical-object-grouped cross-validation.

| Evaluation | MAE (cm³) | RMSE (cm³) | MAPE (%) | MedAPE (%) | R² |
|---|---:|---:|---:|---:|---:|
| MetaFood3D | 66.566 ± 7.997 | 141.718 ± 37.364 | 56.692 ± 31.897 | 23.465 ± 3.013 | 0.717 ± 0.076 |
| 3DPotatoTwin | 12.01 ± 3.65 | 19.12 ± 8.08 | 8.55 ± 3.04 | 5.97 ± 1.05 | 0.930 ± 0.037 |

## Citation and data

Please cite the associated PI-SFL research paper when available and cite the original datasets. Dataset files, generated outputs, and access credentials are not included in this repository.
