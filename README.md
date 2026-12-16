<h1 align="center">Memory-Induced Attractor Dynamics in Liquid Time-Constant Networks</h1>

<p align="center">
  Bishal Ranjan Swain · Jaeyeon Hwang · Jaepil Ko<br>
  <strong>ICANN 2026</strong>
</p>

<p align="center">
  <a href="https://doi.org/10.1007/978-3-032-38401-0_14">Paper</a> ·
  <a href="CITATION.cff">Citation</a>
</p>

## AM-LTC architecture

AM-LTC projects the provisional LTC state at each timestep into a query for a trainable Modern Hopfield memory. A learned gate interpolates between the provisional state and the retrieval. The corrected state feeds the next recurrent update. The prediction head uses the corrected states directly for token tasks or their temporal pool for sequence tasks.

<p align="center">
  <img src="docs/images/architecture.png" alt="The provisional LTC state queries trainable Hopfield memory. A pull gate combines the provisional and retrieved states. The corrected state recurs and feeds the prediction head." width="840">
</p>

## Reported results

Mean results for LTC and AM-LTC from Table 1. The paper reports separate comparisons for random input dropping and computational cost. [ICANN paper](https://doi.org/10.1007/978-3-032-38401-0_14)

| Dataset | Metric | LTC | AM-LTC |
| --- | --- | ---: | ---: |
| Gesture | Accuracy ↑ | 68.45% | **72.28%** |
| Occupancy | Accuracy ↑ | 93.66% | **95.25%** |
| Ozone | Accuracy ↑ | 95.51% | **96.91%** |
| Person | Accuracy ↑ | 85.88% | **87.13%** |
| SMNIST | Accuracy ↑ | 95.36% | **96.57%** |
| UCI-HAR | Accuracy ↑ | 84.22% | **88.42%** |
| Cheetah | MAE ↓ | 0.594 | **0.576** |
| Power | MAE ↓ | 0.0151 | **0.013** |
| Traffic | MAE ↓ | 0.144 | **0.141** |

### Final-step state transitions

Paper Figure 4 compares Cheetah and Gesture in PCA space. The top row shows the baseline LTC's transition from the previous to the final hidden state. The bottom row shows AM-LTC's correction from the provisional to the final hidden state at the same timestep.

<p align="center">
  <a href="docs/images/final-step-state-transitions.jpg"><img src="docs/images/final-step-state-transitions.jpg" alt="PCA plots for Cheetah and Gesture. The top row shows LTC final recurrent transitions. The bottom row shows AM-LTC memory-induced corrections over the energy landscape." width="840"></a>
</p>

## Setup

From the repository checkout, create a Python 3.10+ environment and install the package. The pinned Hopfield dependency uses Git.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Datasets

Pass the path in the table to `--data-dir`. Each loader returns time-major inputs `(T, B, F)` and train, validation, and test splits. Raw datasets are obtained from their original sources.

| Loader             | Task level                                     | Expected path                                                                                                                                                                                |
| ------------------ | ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `har`              | Sequence classification                        | [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) directory containing `train/` and `test/`.                                                   |
| `gesture`          | Token classification                           | [Gesture Phase Segmentation](https://archive.ics.uci.edu/dataset/302/gesture+phase+segmentation) directory containing the seven `*_va3.csv` files.                                           |
| `occupancy`        | Token classification                           | [Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection) directory containing `datatraining.txt`, `datatest.txt`, and `datatest2.txt`.                             |
| `ozone`            | Token classification                           | `eighthr.data` from [Ozone Level Detection](https://archive.ics.uci.edu/dataset/172/ozone+level+detection).                                                                                  |
| `person`           | Token classification                           | `ConfLongDemo_JSI.txt` from [Localization Data for Person Activity](https://archive.ics.uci.edu/dataset/196/localization+data+for+person+activity).                                          |
| `power`            | Token regression                               | `household_power_consumption.txt` from [Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).           |
| `traffic`          | Token regression                               | Uncompressed `Metro_Interstate_Traffic_Volume.csv` from [Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume).                          |
| `cheetah`          | Token regression                               | Directory containing `trace_*.npy` from the [upstream LTC experiments](https://github.com/raminmh/liquid_time_constant_networks).                                                            |
| `smnist`           | Sequence classification                        | Sequential MNIST root. Install `.[mnist]` and pass `--download` to fetch the data with torchvision.                                                                                          |
| `temperature_rain` | Additional token regression                    | The [Monash Temperature Rain](https://huggingface.co/datasets/Monash-University/monash_tsf/blob/main/data/temperature_rain_dataset_with_missing_values.zip) `.tsf` file with missing values. |
| `npz`              | Sequence or token classification or regression | Directory containing `train.npz`, `valid.npz`, and `test.npz`.                                                                                                                               |
| `synthetic`        | Sequence classification                        | Generated from the run seed.                                                                                                                                                                 |

The named benchmark loaders retain their original windowing and split rules. Some of these protocols, including Gesture, split overlapping windows across folds. For a recording- or subject-held-out evaluation, split upstream and use `npz`.

### Directory configuration

For `har`, provide the extracted UCI HAR directory. For `npz`, provide a directory with one file per split.

```text
data/
├── UCI HAR Dataset/
│   ├── train/                      # Inertial Signals/ and y_train.txt
│   └── test/                       # Inertial Signals/ and y_test.txt
└── my_splits/
    ├── train.npz
    ├── valid.npz
    └── test.npz
```

Each NPZ file contains `x` with shape `(N, T, F)` and a `y` array. Choose `sample_classification` for `(N,)` labels, `token_classification` for `(N, T)` labels, `sample_regression` for `(N, outputs)` targets, or `token_regression` for `(N, T, outputs)` targets. Class indices start at zero. The training split determines dimensions by default. Use `--output-size` if a training split omits a class.

## Experiment configuration

The default `paper` gate implements Eq. (9) with the provisional and retrieved states as inputs and a learned maximum pull. A sigmoid bounds the maximum to `(0, 1)`. The memory uses 32 trainable slots, four association heads, three retrieval updates, scaling of `0.25`, and dropout of `0.1`.

The saved `attractor_manifold_ltc` HAR setup for Table 3 takes the current input as an additional gate input and fixes the maximum pull at `0.35`. Select `--gate-protocol table3` to use this configuration. It has 27,033 trainable parameters at the paper's HAR dimensions, and the evaluation command accepts the original run format.

## Train

```bash
am-ltc train synthetic --epochs 2 --device cpu --run-dir outputs/smoke
am-ltc train har --data-dir 'data/UCI HAR Dataset' --epochs 200 --run-dir outputs/har
am-ltc train npz --data-dir data/my_splits --task token_regression --epochs 30
```

Run `am-ltc train DATASET --help` to see dataset options. Training stores `config.json`, `metrics.csv`, `summary.json`, `best.pt`, and `last.pt`. It selects `best.pt` on validation and evaluates it on the test split after training. Install `.[viz]` and pass `--viz-every` to save PCA trajectories and final-step pulls.

## Inference and testing

```bash
am-ltc evaluate outputs/smoke --device cpu
am-ltc evaluate outputs/smoke --device cpu --drop-prob 0.2 --drop-seed 0
python -m unittest discover -s tests -v
```

Evaluation defaults to `best.pt` on the test split. Use `--checkpoint last` or `--split valid` to select another checkpoint or split. `--drop-prob` zeros randomly chosen input timesteps while retaining their labels for scoring.

```python
import torch
from am_ltc import AMLTC

model = AMLTC(input_size=9, output_size=6, task_type="sample_classification").eval()
with torch.inference_mode():
    logits = model(torch.randn(32, 4, 9))
```

Sequence tasks return `(batch, outputs)`. Token tasks return `(timesteps, batch, outputs)`. The trainer clamps LTC parameters after each optimizer step.

## Citation and attribution

See [`CITATION.cff`](CITATION.cff) for the paper metadata and [`NOTICE.md`](NOTICE.md) for upstream attribution and licensing.
