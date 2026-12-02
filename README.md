# Reference-aware robustness in building change detection (Group 23, AI3003)

Code, analysis and stored results for the course project *Reference-Aware Robustness in Building Change Detection*: when a
bi-temporal change detector is evaluated under synthetic misalignment, the image whose coordinate frame the output is drawn in
(and which image is perturbed) changes the reported score and decides which remedy works. We measure this on LEVIR-CD
(BIT and a Siamese ResNet-18 baseline), test misalignment augmentation and register-then-detect with ECC/ORB, and check the
conclusions on S2Looking. All decision rules were preregistered before results existed (`docs/`).

Full command list to reproduce every decision, figure and table: **`REPRODUCE.txt`**.

## Layout

| Path | Content |
|---|---|
| `tools/` | evaluation (`eval_perturb.py`, `--swap-inputs` for the input-order test), perturbations (`make_perturb.py`, `warp_labels.py`), registration A'->B (`register_a_to_b.py`), analysis (`analyze_d.py` D1-D5, `formal_driver.py` D2/D4/D6/D7/D8/D9/L9, `audit_estimators.py`, `analyze_l*.py`), report figures (`figures/`), tables (`tables/`), numbers handbook (`make_numbers.py`) |
| `third_party/BIT_CD/` | upstream BIT code at a fixed commit plus our patches (`patches/`) and the misalignment augmentation (`--a_misalign_*` flags of `main_cd.py`) |
| `ref_stack/` | the evaluation stack built by the group member who stopped midway and handed the remaining work back on 2026-11-20 (transform on the original frame, 256 px core + 32 px halo), extended with ECC reference queries and per-threshold counts (`--threshold-counts`) |
| `tests/` | unit tests (`python -m unittest discover -s tests`) |
| `docs/` | preregistrations: `06_...v2.0` (D1-D5), `事先登记增补_v3.1` (D6-D9), `事先登记增补2` (ECC rejection rule), `commit_hash_map_2026-11-21.txt` |
| `analysis/` | analysis outputs: `formal/` (D1-D9 decisions as JSON with the evidence fields, figures data, Bonferroni sensitivity), `l2`, `l3` (displacement-estimator audit), `l5`, `l6`, `l8` (exploratory) |
| `cloud_runs/` | formal-phase GPU results (per-tile confusion matrices, metrics, registration logs, registered-valid masks, scripts, cost ledger, SHA256 lists); see its README |
| `validation_stage/` | small result files of the validation stage (BIT seed 0, perturbation parameters, common valid area, V7 label-frame audit) |
| `teammate_results/` | result files of the group member who built the R stack (per-image counts), used for the R-stack numbers and for the reproduction check D9 |
| `demo/` | local interactive demo (stdlib server, live or cached inference); demo numbers are not report numbers |
| `data/` | not in git (LEVIR-CD download, see REPRODUCE.txt) |

## Two evaluation stacks
- **S stack** (tools/): 256 px tiles of the 1024 px originals, three conventions: P1 perturb B (label unchanged), P2 perturb A (label unchanged), P3 perturb B and warp the label; 14 perturbation conditions (T1-T16 translations, R0.5-R2 rotations, S1.01-S1.02 scales, L2-L8 local deformations); scored in a common valid area.
- **R stack** (ref_stack/): translation applied on the original frame, 256 px core with 32 px halo, scored on the central 960x960 region; reference-conditioned queries. Reference A with zero common shift is P1 with a swapped input order.

## Results and weights
- Decisions (D1-D9), figure data and tables: `analysis/formal/` (JSON with verdict and evidence), numbers with sources and cautions: see the report repository's `notes/numbers.md`.
- Trained weights (BIT seed 0/1, Base CNN, AUG8, AUG16), BIT seed 1 P2 predictions, and the 13 fine-tuned weights of the member who built the R stack: GitHub release `formal-phase-weights` (with SHA256 lists). Weights are not in git.
