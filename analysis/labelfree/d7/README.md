# D7 with a label-free chrono_ecc

**Exploratory, label-free ECC, run after the formal results were known.** Post hoc; it changes no frozen result, threshold, parameter, seed, model or checkpoint, and no label enters the registration.

## What changed
Only the ECC exclusion mask. Label-assisted (`la`, the registered setting) excludes a 31x31-dilated neighbourhood of the TEST label, as in the cloud runs (`ref_stack/scripts/reference_ecc.py`, `USE_LABEL_MASK=True`); label-free (`lf`) counts every valid pixel (`NNDL_ECC_LABEL_FREE=1`; the default is unchanged). Same translation-only multi-scale ECC and the same 32 px rejection rule. Bootstrap: 128 originals, 2000 draws, seed 2026, percentile; statistic code is the frozen `tools/analyze_d.py`.

## Machine
Apple Silicon Mac, device `mps`, torch 2.5.1. torch 2.5.1 silently disables bf16 autocast on MPS, so inference here is **fp32**, whereas the cloud runs used CUDA with bf16 autocast. ECC itself is translation-only and CPU-side. Both variants and the raw/oracle/unregistered predictions that their formulas need were computed on this machine.

## Hardware check (label-assisted, this Mac vs committed cloud)
Compared with the cloud's `per_image_counts.npz` for every key both have (89 model x query x method rows): the largest absolute F1 difference is 0.022 points (mean 0.005-0.010); the headline numbers agree to about 0.01-0.02 points (tables below, `la` columns). Per-original counts differ in most originals (fp32 vs bf16), so the check is on F1, not bit equality. Per-key rows are in `d7_d8_labelfree.json` (`hardware_check_per_key`).

## Commands
```
python tools/labelfree_r_stack.py estimates --data data/levir_prepared/levir_1024/test --output results/labelfree_work/r
python tools/labelfree_r_stack.py evaluate --model <model> --device mps --data data/levir_prepared/levir_1024/test --output results/labelfree_work/r
python tools/labelfree_r_analyze.py --work results/labelfree_work/r --cloud-r2r3 cloud_runs/results/r2r3/extracted --cloud-d7 analysis/formal/d7/d7.json --cloud-d8 analysis/formal/d8/d8.json --output analysis/labelfree/d7
```
Models (SHA256 verified before use): v2 canonical_clean s2027/s2028, v2 reference_balanced s2027/s2028 (teammate hand-over), official BIT_LEVIR. Reduced query set: canonical_clean runs all 10 queries; reference_balanced runs only the three D8 queries (chrono_ecc); official runs reference A 16 px (chrono_none, chrono_oracle, chrono_ecc).

## D7 results (clean anchors v2 canonical_clean s2027/s2028, mean of two seeds; reference A, shift 16 px; F1 in points)
| quantity | label-free (Mac) | label-assisted (Mac) | label-assisted (cloud, committed) |
|---|---|---|---|
| closure C, ref A 16 px (primary) | 0.701 [0.593, 0.801] | 0.790 [0.718, 0.848] | 0.789 [0.717, 0.848] |
| F1_oracle − F1_ECC (points) | 11.12 [7.18, 15.32] | 7.82 [5.49, 10.67] | 7.84 [5.50, 10.69] |
|   estimator error (oracle − ecc_rel) | 6.14 [2.06, 10.95] | 2.24 [0.28, 5.36] | 2.24 [0.28, 5.37] |
|   native-offset effect (ecc_rel − ecc) | 4.98 [3.65, 6.54] | 5.58 [4.28, 7.03] | 5.59 [4.29, 7.04] |
| native-offset cost, zero shift (oracle − ECC) | 5.31 [4.02, 6.77] | 5.66 [4.35, 7.11] | 5.67 [4.36, 7.12] |

`ecc_rel` is the diagnostic estimator in the formal D7 gap decomposition (total = estimator error + native-offset effect, an exact identity). Registration accepted fraction at A 16 px (seed 2027): 0.906 label-free vs 0.938 label-assisted; p90 synthetic error 14.7 px vs 7.2 px, i.e. the label-free estimator produces more gross estimates, and the gap that is attributable to estimation grows from 2.2 to 6.1 points, while the native-offset part (about 5 points) is unchanged within noise.

Official weights (descriptive): closure C 0.699 [0.591, 0.801] label-free, 0.791 [0.718, 0.850] label-assisted (Mac), 0.790 [0.717, 0.850] cloud.

Full output: `d7_d8_labelfree.json` (also per-seed closures, `ecc_rel` closure, official weights, D8, cloud numbers, per-key hardware check).
