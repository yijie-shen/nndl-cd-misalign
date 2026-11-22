# D4 with a label-free ECC (exploratory, run after the formal results were known)

**Exploratory, label-free ECC, run after the formal results were known.** Nothing here replaces a registered result.

Every ECC registration in the formal D4 used an exclusion mask built from the test label (`unchanged_mask(label)`). Here the only change is the
mask: label-free = every valid pixel counts, no label anywhere in the registration (`--label-free-mask` in `tools/register_a_to_b.py`,
`label_free=True` in `unchanged_mask`). The registered setting is computed again on the same machine for a within-machine comparison.
All else is the frozen code: scales .25/.5/1, motion model by family (T, L translation; R Euclidean; S affine), 100 iterations, eps 1e-6,
32 px rejection rule, frozen perturbations, BIT on non-overlapping 256 px tiles, scoring inside (registered valid AND common valid),
clean / raw / registered F1 recomputed in that region, 128 originals, 2000 bootstrap draws, seed 2026, percentile 95% intervals.

Machine: Mac M4 Pro, torch 2.5.1, MPS, fp32 inference (`d4_labelfree.json` -> `machine`); ECC on the CPU (process pool).
Weights: bit_seed0 `results/v5_download/best_ckpt.pt` (SHA256 d946ece6...), bit_seed1 (SHA256 6555a754...), both checked before use.

Commands (repository root; work files go to `results/labelfree_work/`, which is not tracked):

    python3 tools/labelfree_s_stack.py register --data data/levir_prepared/levir_1024/test --valid validation_stage/v3p_download/valid_v3p \
        --v7 validation_stage/v7_full_20261015/v7_label_frame.json --output results/labelfree_work/s
    python3 tools/labelfree_s_stack.py infer --data ... --valid ... --output results/labelfree_work/s --model bit_seed0 --seed0-results results/v3p_download
    python3 tools/labelfree_s_stack.py infer --data ... --valid ... --output results/labelfree_work/s --model bit_seed1 --seed1-pred <seed1 P2 predictions>
    python3 tools/labelfree_s_stack.py analyze --data ... --output results/labelfree_work/s --final analysis/labelfree/d4 \
        --v7 validation_stage/v7_full_20261015/v7_label_frame.json --cloud-d4 analysis/formal/d4_exact --cloud-f4 cloud_runs/results/f4

Files: `d4_labelfree.json` (all 13 conditions x 4 variants x 2 seeds, registration statistics, hardware check),
`registrations.json.gz` (every warp, convergence flag, CPU seconds, errors), `per_image_confusions_*.npz` (clean/raw/registered confusions per original).
Variants: `ecc_la` = ECC label-assisted (registered), `ecc_lf` = ECC label-free, `reject_la` / `reject_lf` = same with the 32 px rejection rule.

## Rec at T16, R2, S1.02 (95% interval)

**bit_seed0** (Rec, 95% interval)

| condition | ECC label-assisted, Mac | ECC label-assisted, cloud | ECC label-free, Mac | ECC+rej label-assisted, Mac | ECC+rej label-assisted, cloud | ECC+rej label-free, Mac |
|---|---|---|---|---|---|---|
| T16 | 0.974 [0.933, 1.007] | 0.973 [0.933, 1.007] | 0.858 [0.601, 0.996] | 0.974 [0.933, 1.007] | 0.973 [0.933, 1.007] | 0.944 [0.867, 0.999] |
| R2 | 0.970 [0.931, 1.004] | 0.969 [0.930, 1.004] | 0.929 [0.840, 0.991] | 0.976 [0.941, 1.008] | 0.976 [0.940, 1.008] | 0.934 [0.852, 0.993] |
| S1.02 | 0.361 [-0.556, 0.881] | 0.545 [0.214, 0.815] | 0.380 [-0.296, 0.802] | 0.779 [0.621, 0.935] | 0.664 [0.411, 0.874] | 0.731 [0.555, 0.898] |

**bit_seed1** (Rec, 95% interval)

| condition | ECC label-assisted, Mac | ECC label-assisted, cloud | ECC label-free, Mac | ECC+rej label-assisted, Mac | ECC+rej label-assisted, cloud | ECC+rej label-free, Mac |
|---|---|---|---|---|---|---|
| T16 | 0.906 [0.825, 0.970] | 0.905 [0.825, 0.969] | 0.680 [0.200, 0.942] | 0.906 [0.825, 0.970] | 0.905 [0.825, 0.969] | 0.867 [0.757, 0.954] |
| R2 | 0.928 [0.871, 0.976] | 0.929 [0.872, 0.977] | 0.865 [0.729, 0.963] | 0.938 [0.890, 0.984] | 0.939 [0.891, 0.984] | 0.865 [0.736, 0.959] |
| S1.02 | -0.107 [-1.383, 0.562] | 0.105 [-0.500, 0.533] | -0.080 [-0.881, 0.476] | 0.388 [0.003, 0.659] | 0.290 [-0.159, 0.615] | 0.345 [0.002, 0.613] |

## Registration statistics (128 originals per condition)
| condition | variant | no convergence | estimate > 32 px (rejected) | accepted | median CPU s |
|---|---|---|---|---|---|
| T16 | label-assisted | 8 | 0 | 120 | 0.22 |
| T16 | label-free | 5 | 3 | 120 | 0.21 |
| R2 | label-assisted | 6 | 3 | 119 | 0.43 |
| R2 | label-free | 5 | 6 | 117 | 0.41 |
| S1.02 | label-assisted | 7 | 11 | 110 | 0.73 |
| S1.02 | label-free | 5 | 15 | 108 | 0.68 |

At T16 the two estimators differ little on most images (median difference of the warps 0.10 px, 6 of 120 images differ by more than 1 px), but the
label-free version produces three gross estimates (> 32 px) that the label-assisted version does not (for two of the three images the label-assisted
estimate was fine). Without protection those warped images pull Rec down; with the 32 px rule the label-free Rec recovers (0.944).
All 13 conditions are in `d4_labelfree.json`.

## Hardware check (label-assisted, this Mac vs the committed cloud numbers)
* T and L conditions: registered valid regions identical to the cloud's masks (pixel counts equal) and registered F1 equal to 3 decimals.
  BIT seed 0, T16: Rec 0.9735 here vs 0.9734 in `analysis/formal/d4_exact`, same interval.
* R conditions: region pixel counts differ by up to 1,645 of 1.29e8 px, Rec differs by up to 0.018 (R0.5), 0.001 at R2.
* **S conditions do not reproduce.** ECC with the affine model is not bit-reproducible across machines (known since the D4 exact computation): the warps of
  3-8 of 128 originals differ by more than 1 px, and the unprotected cell is dominated by a few wild registrations. S1.02, seed 0, unprotected: Rec 0.361 here vs
  0.545 in the cloud; with rejection 0.779 vs 0.664. Compare label-free against label-assisted **on this machine** for S conditions, not against the cloud.
* Clean/raw predictions: this Mac's raw predictions differ from the stored cloud predictions in 7e-6 (seed 0) and 5e-6 (seed 1) of the pixels.
* Rec at T1, T2 and L2 is ill-conditioned (denominator close to zero), as in the formal analysis.
