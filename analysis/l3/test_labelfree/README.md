# Label-free ECC estimator check (exploratory, 2026-11-22)

The frozen L3 audit (`analysis/l3/test/`) and every ECC registration in D4, D5 and D7 use an exclusion mask built from the
test label (label dilated by 31x31). This check repeats the L3 ECC estimator with a label-free mask (all pixels count) on
the 128 test images, levels clean and T1-T16. It was run after all formal results were known and is exploratory.

Command (from the repository root):

    python3 tools/audit_estimators_labelfree.py "$PWD" --data data/levir_prepared/levir_1024/test --split test \
        --v7 validation_stage/v7_full_20261015/v7_label_frame.json --output analysis/l3/test_labelfree

Result at T16 (median / p90 error against known + native displacement): label-free 0.12 / 0.63 px, acceptance 96 %;
label-masked 0.04 / 0.15 px, acceptance 94 %. The two estimates differ by more than 1 px on 6 of the 120 images where both
converged. Detection was NOT re-run with the label-free estimates.
