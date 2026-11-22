# D8 with a label-free chrono_ecc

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
# statistics: python tools/labelfree_r_analyze.py --work results/labelfree_work/r --cloud-r2r3 cloud_runs/results/r2r3/extracted --cloud-d7 analysis/formal/d7/d7.json --cloud-d8 analysis/formal/d8/d8.json --output analysis/labelfree/d7
```
Models (SHA256 verified before use): v2 canonical_clean s2027/s2028, v2 reference_balanced s2027/s2028 (teammate hand-over), official BIT_LEVIR. Reduced query set: canonical_clean runs all 10 queries; reference_balanced runs only the three D8 queries (chrono_ecc); official runs reference A 16 px (chrono_none, chrono_oracle, chrono_ecc).

## D8 results (F1 of reference_balanced + ECC minus F1 of canonical_clean + ECC, same query, chrono_ecc; mean of the two seeds; points)
| query (mean of two seeds, points) | label-free (Mac) | label-assisted (Mac) | label-assisted (cloud, committed) |
|---|---|---|---|
| reference A, 16 px | +0.34 [0.05, 0.67] | +0.18 [-0.04, 0.43] | +0.18 [-0.04, 0.43] |
| reference B, 16 px | +0.29 [0.06, 0.53] | +0.23 [0.03, 0.48] | +0.23 [0.03, 0.48] |
| reference A, zero shift | +0.12 [-0.08, 0.36] | +0.13 [-0.08, 0.37] | +0.13 [-0.07, 0.37] |

Per-seed values are in `d8_labelfree.json`. Descriptive only, as in the formal D8: the two seeds are a small sample.
