#!/usr/bin/env bash
exec bash /root/work/queue/steps/train.sh base_transformer_pos_s4_dd8 0 f3_bit_aug8_seed0 0 "--a_misalign_prob 0.5 --a_misalign_max_shift 8 --a_misalign_max_rot 0"
