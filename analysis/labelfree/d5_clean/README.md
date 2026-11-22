# D5 clean-image cost with a label-free ECC (exploratory, run after the formal results were known)

**Exploratory, label-free ECC, run after the formal results were known.** Same definition as `analysis/formal/d5_clean`:
cost = F1_clean(unregistered) - F1_clean(registered) in points, both inside (registered valid AND common valid); A unperturbed, translation ECC model,
known displacement zero; 128 originals, 2000 draws, seed 2026. Produced by the same run as `analysis/labelfree/d4` (see its README for machine, commands and weights).
`d5_clean_labelfree.json` holds this machine's four variants (label-assisted / label-free, with and without the 32 px rule) and the committed cloud numbers.

| seed | ECC label-assisted, Mac | ECC label-assisted, cloud | ECC label-free, Mac | ECC + rejection label-free, Mac |
|---|---|---|---|---|
| 0 | -0.045 [-0.106, 0.013] | -0.045 [-0.106, 0.013] | -0.031 [-0.096, 0.036] | -0.032 [-0.097, 0.034] |
| 1 | -0.000 [-0.050, 0.050] | -0.000 [-0.050, 0.050] | 0.006 [-0.050, 0.062] | 0.007 [-0.050, 0.064] |

Negative cost = registration slightly raises clean F1. The label-free ECC leaves the clean cost within the label-assisted interval for both seeds.
Clean images: ECC did not converge on 8 (label-assisted) and 5 (label-free) of 128 originals; 1 (label-assisted) and 3 (label-free) estimates were above the 32 px bound.
