# Memory-Induced Attractor Dynamics in Liquid Time-Constant Networks

Bishal Ranjan Swain, Jaeyeon Hwang, and Jaepil Ko · ICANN 2026.

AM-LTC projects the provisional LTC state at each timestep into a query for a trainable Modern Hopfield memory. A learned gate interpolates between the provisional state and the retrieval. The corrected state feeds the next recurrent update. The prediction head uses the corrected states directly for token tasks or their temporal pool for sequence tasks, following Section 3.

## Paper and benchmark settings

The default `paper` gate follows Eq. (9). It takes the provisional and retrieved states as input and learns the maximum pull. A sigmoid bounds the maximum to `(0, 1)` so the update remains an interpolation. Section 4 specifies 32 trainable slots, four association heads, three retrieval updates, scaling of 0.25, and memory dropout of 0.1.

The saved `attractor_manifold_ltc` HAR configuration has 27,033 parameters, matching Table 3. Its gate also takes the current input and fixes the maximum pull at 0.35. Select `--gate-protocol table3` for this configuration. The evaluation command recognizes its original `config.json` and checkpoint format. The published benchmark scores require full experimental reruns.

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

am-ltc train synthetic --epochs 2 --device cpu --run-dir outputs/smoke
am-ltc evaluate outputs/smoke --device cpu
am-ltc evaluate outputs/smoke --device cpu --drop-prob 0.2 --drop-seed 0
python -m unittest discover -s tests -v
```

Training saves `config.json`, `metrics.csv`, `summary.json`, `best.pt`, and `last.pt`. It selects the best checkpoint on validation and evaluates that checkpoint on the test set after training. `am-ltc evaluate` defaults to `best.pt` and the test split. Use `--checkpoint last` for the final epoch. For dataset-specific arguments, run `am-ltc train DATASET --help`.

## Datasets

Pass the path in the table to `--data-dir`. Each loader returns time-major inputs `(T, B, F)` and train, validation, and test splits. Raw datasets are obtained from their original sources.

| Loader | Task level | Expected path |
| --- | --- | --- |
| `har` | Sequence classification | [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) directory containing `train/` and `test/`. |
| `gesture` | Token classification | [Gesture Phase Segmentation](https://archive.ics.uci.edu/dataset/302/gesture+phase+segmentation) directory containing the seven `*_va3.csv` files. |
| `occupancy` | Token classification | [Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection) directory containing `datatraining.txt`, `datatest.txt`, and `datatest2.txt`. |
| `ozone` | Token classification | `eighthr.data` from [Ozone Level Detection](https://archive.ics.uci.edu/dataset/172/ozone+level+detection). |
| `person` | Token classification | `ConfLongDemo_JSI.txt` from [Localization Data for Person Activity](https://archive.ics.uci.edu/dataset/196/localization+data+for+person+activity). |
| `power` | Token regression | `household_power_consumption.txt` from [Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption). |
| `traffic` | Token regression | Uncompressed `Metro_Interstate_Traffic_Volume.csv` from [Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume). |
| `cheetah` | Token regression | Directory containing `trace_*.npy` from the [upstream LTC experiments](https://github.com/raminmh/liquid_time_constant_networks). |
| `smnist` | Sequence classification | Sequential MNIST root. Install `.[mnist]` and pass `--download` to fetch the data with torchvision. |
| `temperature_rain` | Additional token regression | The [Monash Temperature Rain](https://huggingface.co/datasets/Monash-University/monash_tsf/blob/main/data/temperature_rain_dataset_with_missing_values.zip) `.tsf` file with missing values. |
| `npz` | Sequence or token classification or regression | Directory containing `train.npz`, `valid.npz`, and `test.npz`. |
| `synthetic` | Sequence classification | Generated from the run seed. |

The named benchmark loaders retain their original windowing and split rules. Some of these protocols, including Gesture, split overlapping windows across folds. For a recording- or subject-held-out evaluation, split upstream and use `npz`.

```bash
am-ltc train har --data-dir 'data/UCI HAR Dataset' --epochs 30
am-ltc train npz --data-dir data/my_splits --task token_regression --epochs 30
```

For `npz`, each split file contains `x` with shape `(N, T, F)` and a `y` array. Choose `sample_classification` for `(N,)` labels, `token_classification` for `(N, T)` labels, `sample_regression` for `(N, outputs)` targets, or `token_regression` for `(N, T, outputs)` targets. Class labels use zero-based integers. The training split determines dimensions by default. Pass `--output-size` if the training split omits a class.

## Python API

```python
import torch
from am_ltc import AMLTC

model = AMLTC(input_size=9, output_size=6, task_type="sample_classification")
x = torch.randn(32, 4, 9)
logits = model(x)  # (4, 6)
```

Token tasks return `(T, B, outputs)` and sequence tasks return `(B, outputs)`. The trainer clamps LTC parameters after each optimizer step.

Install `.[viz]` to save corrected-state PCA trajectories and final-step pull arrows with `--viz-every`. The evaluation flag `--drop-prob` zeros random input timesteps while keeping their labels for scoring.
