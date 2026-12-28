# BMPI-AD: univariate anomaly detection with BMPI pressure operators

**Author:** Dmitry Parfenovich (ORCID [0009-0008-4222-624X](https://orcid.org/0009-0008-4222-624X)), Polish-Japanese Academy of Information Technology (PJATK), Warsaw, Poland
**License:** Apache-2.0 (see `LICENSE`)
**Category:** semi-supervised, statistical (non-neural), CPU only
**Preprint:** [doi:10.5281/zenodo.25719536](https://doi.org/10.5281/zenodo.25719536)

BMPI-AD scores each point of a univariate time series by combining several simple
"pressure" channels (point, shape, nearest-neighbour and silence channels), putting
them on a common scale with a BMPI-type global normalisation, and fusing them with
adaptive weights. Two components protect strong single-channel evidence from being
averaged away: **Adaptive Tail Protection** and **BMPI Signal Rescue**. The method has
no trainable network, needs no GPU and uses no hyperparameter search: the
configuration is frozen and identical for all series.

## Files

| Path | Content |
|---|---|
| `TSB_AD/models/BMPI_AD.py` | Standalone detector: `class BMPI_AD(BaseDetector)`, `bmpi_v7r_score`, `run_BMPI_AD_Semisupervised` |
| `results/tsbad_eva_official/Uni_BMPI_AD.csv` | Per-series results on TSB-AD-U-Eva (350 series), all official metrics, leaderboard format |
| `results/tsbad_lockbox/` | Lockbox results on 320 held-out series: ranking, Wilcoxon tests, Friedman ranks, per-dataset table, two figures |
| `results/tab/` | TAB results: all 1,635 univariate series, summary with confidence intervals, ablation on the 972 unseen series |
| `results/runtime/` | Equal-condition timing of BMPI-AD and MSGeomAD on 94 TAB series (one process, same machine) |
| `paper/BMPI-AD_preprint_v1.pdf` | Preprint v1 (text and figures under CC BY 4.0) |
| `LICENSE` | Apache License 2.0 (code) |

Dependencies: `numpy`, `pandas`, `scipy`, `scikit-learn` (MiniBatchKMeans). All are already required by TSB-AD. Tested from a fresh clone with `pip install TSB-AD` on Python 3.13.

## Adding BMPI-AD to TSB-AD

Copy `TSB_AD/models/BMPI_AD.py` into `TSB_AD/models/` of the TSB-AD repository, then add three lines:

```python
# TSB_AD/model_wrapper.py: append 'BMPI_AD' to Semisupervise_AD_Pool, and add
def run_BMPI_AD(data_train, data_test, **kwargs):
    from .models.BMPI_AD import run_BMPI_AD_Semisupervised
    return run_BMPI_AD_Semisupervised(data_train, data_test, **kwargs)

# TSB_AD/HP_list.py: add to Optimal_Uni_algo_HP_dict
'BMPI_AD': {},
```

In `results/tab/`, the columns `ctrl_v6`, `A` and `B` are the previous version (v6), BMPI-AD and a secondary variant with a hard cap; `Sub_PCA` and `KMeansAD_U` were not completed and are empty.

## Usage

```python
from TSB_AD.model_wrapper import run_Semisupervise_AD
from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict

output = run_Semisupervise_AD('BMPI_AD', data_train, data,
                              **Optimal_Uni_algo_HP_dict['BMPI_AD'])
```

or directly

```python
from TSB_AD.models.BMPI_AD import run_BMPI_AD_Semisupervised
score = run_BMPI_AD_Semisupervised(data_train, data_test)   # one score per point of data_test
```

`data_train` is the anomaly-free prefix (the `_tr_N_` part of the file name), exactly as
in the official semi-supervised protocol; labels are never used.

Reproduce the leaderboard numbers:

```bash
cd benchmark_exp
python Run_Detector_U.py --AD_Name BMPI_AD
```

## Method in brief

1. **Channels.** (a) *base*: causal multi-channel BMPI sum (window `clip(10*per, 50, 2000)`);
   (b) *km*: distance of each window to the nearest of 20 MiniBatchKMeans centroids;
   (c) *knnT / knnS*: kNN distance of window descriptors (8 statistics + 32-point z-normalised
   shape) to the clean prefix (k = 1) and to the whole series (3rd neighbour, overlaps excluded),
   window scales {16, 64, 256, P, 2P}, P = max(per, 4); (d) *sil*: loss of variability and share
   of zero differences; (e) *point*: Laplacian residual, spike and Hampel residual.
   `per = find_length_rank(x, rank=1)`.
2. **BMPI-C/N normalisation.** Each channel is mapped to `z = (v - c)/s`, where `(c, s)` solve two
   equations jointly: a soft-sign balance (tau = 1.5) and a sigmoid quantile target over 24 quantiles
   (slope 2, shift 1.5, target 0.2423); three fixed-point cycles.
3. **Adaptive Tail Protection.** `B(z) = min(max(z,0),4) + ln(1 + max(z - tau, 0))`,
   `tau = max(4, Q0.999(z on reference))`, so very large deviations keep growing slowly instead of
   being clipped.
4. **Fusion.** Scale-stability gates `g = 1/(1 + 2 CV)` for the kNN channels; weighted mean
   (0.5 base, 0.5 km, 2 g_T knnT, 2 g_S knnS, 0.25 sil) plus a 0.1 agreement bonus;
   `fast = sigmoid(lin - 1)`, `F_main = max(fast, centred moving average of fast over per)`.
5. **BMPI Signal Rescue.** For every single channel and every kNN scale, the exceedance over its
   conditional 95% quantile given the fused level (5 bins on the reference) is scaled by the MAD;
   the maximum `R` is thresholded at `Q0.995(R on reference)` and squashed:
   `R' = (R - theta)+ / (1 + (R - theta)+)`.
6. **Score.** `S = F_main + 0.25 R'`.

Reference = the training prefix if it has at least 200 points, otherwise the whole series.

## Results on TSB-AD-U-Eva (350 series, official metrics)

Mean over series, computed with the official `get_metrics` and `slidingWindow = find_length_rank(x, rank=1)`.
Other methods: values from the leaderboard per-series files, not re-run.

| Method | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 |
|---|---|---|---|---|---|
| TopoVoid_02B_Acoustic | 0.7308 | 0.9720 | 0.6813 | 0.9603 | 0.7177 |
| DualRefKNN | 0.7192 | 0.9605 | 0.6752 | 0.9447 | 0.7065 |
| DRkNN | 0.7172 | 0.9664 | 0.6845 | 0.9547 | 0.7043 |
| **BMPI-AD** | **0.7150** | **0.9628** | **0.6675** | **0.9496** | **0.7029** |
| MSGeomAD | 0.7011 | 0.9571 | 0.6329 | 0.9427 | 0.6711 |

BMPI-AD ranks 4th by VUS-PR and 3rd by VUS-ROC and AUC-ROC. Averaged per dataset (each dataset weighted
equally) it ranks 3rd by VUS-PR (0.662). Its weak points are the range- and event-based F1 scores
(PA-F1 0.777, Event-based-F1 0.711, R-based-F1 0.540), i.e. the exact localisation of anomaly boundaries.
The `Time` column (mean 32 s per series) was measured on a shared virtual machine with several jobs in
parallel and is not comparable with other entries.

## Evaluation protocol (no tuning on the evaluation set)

* All design choices were made on a development set of 550 TSB-AD-U series disjoint from the 320
  evaluation series used for the final check (Eva minus 30 series looked at early in development).
* The frozen code (SHA-256 `8ff24cf595b938a66e5569520c812b70c24fc07940205750a6b75f6240e374e2`) and the
  protocol were registered before the single final run on those 320 series.
* `BMPI_AD.py` was extracted from that frozen code without changes to the computation; on 18 checked
  series it reproduces the frozen scores to 4e-16. SHA-256 of `BMPI_AD.py`:
  `7f97d34b0a05647b71b37526b3f3813761b900bc93d2a2cdb651daa68a974925`.
* Out-of-benchmark check on TAB (PVLDB 2025): on 972 univariate TAB series that are not in TSB-AD-U,
  BMPI-AD improves on MSGeomAD by +0.037 VUS-PR (95% cluster bootstrap CI [+0.019, +0.071]).
  Details are in the preprint (doi:10.5281/zenodo.25719536).

SHA-256 of `results/tsbad_eva_official/Uni_BMPI_AD.csv`: `07288906f857d0dfc8a4ccd765a1dcb36116d68e5e1da696d24f919b1f095730`.

## Citation

```bibtex
@misc{parfenovich2026bmpiad,
  author = {Parfenovich, Dmitry},
  title  = {BMPI-AD: Univariate Time-Series Anomaly Detection with BMPI Pressure Operators},
  year   = {2026},
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.25719536},
  note   = {Preprint}
}
```

## Contact

Dmitry Parfenovich, PJATK, Warsaw. ORCID 0009-0008-4222-624X.
