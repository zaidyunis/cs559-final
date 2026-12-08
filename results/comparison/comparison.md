# Classical vs VGGT

Built by `scripts/compare.py` from the committed per-frame CSVs in `results/classical_yaw/`, `results/classical_speed/`, and `results/vggt/`. Those files are only read. Yaw in the CSVs is rad/s; yaw MAE here is deg/s (multiplied by 180/π). Speed is m/s. Positive yaw is a right turn. Ground-truth yaw is blank below 1 m/s and is not filled in.

Overlay plots, one per segment, are `results/comparison/<segment_id>_overlay.png`. Yaw on the plot is deg/s. VGGT yaw is drawn with markers because a value is present about every 5th frame.

## Headline

Two scoring rules. The `frame_set` column names which one a row uses. Baselines on a row use that same set of frames.

| frame_set | frames that are scored |
| --- | --- |
| `paired_both_estimates` | Classical and VGGT both have an estimate, and ground truth is present. |
| `classical_own_frames` | Classical has an estimate, and ground truth is present. |
| `vggt_own_frames` | VGGT has an estimate, and ground truth is present. |

`coverage_pct` is the percent of frames with an estimate. It ignores ground truth, so it is the same on every frame set for a method. `n_scored` is the number of frames in the MAE. `n_frames` is the segment length (the union of `frame_index` across the three CSVs).

`not_turning` predicts yaw rate 0. `constant_speed_oracle` predicts that segment's mean ground-truth speed, the mean of every frame with a ground-truth speed. The `overall` constant-speed rows apply those per-segment means. They are not one global mean. `overall` MAE pools every scored frame. It is not the mean of the four segment MAEs. Overall coverage pools frames the same way.

| segment_id | metric | frame_set | method | mae | unit | n_scored | n_frames | coverage_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0015e2f94f91f4ea43daf124f05fe861 | yaw_rate | paired_both_estimates | classical | 0.5799 | deg/s | 240 | 1200 | 99.67 |
| 0015e2f94f91f4ea43daf124f05fe861 | yaw_rate | paired_both_estimates | vggt | 0.6626 | deg/s | 240 | 1200 | 20.00 |
| 0015e2f94f91f4ea43daf124f05fe861 | yaw_rate | paired_both_estimates | not_turning | 1.0353 | deg/s | 240 | 1200 |  |
| 0015e2f94f91f4ea43daf124f05fe861 | yaw_rate | classical_own_frames | classical | 0.6219 | deg/s | 1196 | 1200 | 99.67 |
| 0015e2f94f91f4ea43daf124f05fe861 | yaw_rate | classical_own_frames | not_turning | 1.0259 | deg/s | 1196 | 1200 |  |
| 0015e2f94f91f4ea43daf124f05fe861 | yaw_rate | vggt_own_frames | vggt | 0.6626 | deg/s | 240 | 1200 | 20.00 |
| 0015e2f94f91f4ea43daf124f05fe861 | yaw_rate | vggt_own_frames | not_turning | 1.0353 | deg/s | 240 | 1200 |  |
| 0015e2f94f91f4ea43daf124f05fe861 | speed | paired_both_estimates | classical | 1.7087 | m/s | 1193 | 1200 | 99.92 |
| 0015e2f94f91f4ea43daf124f05fe861 | speed | paired_both_estimates | vggt | 6.7960 | m/s | 1193 | 1200 | 99.42 |
| 0015e2f94f91f4ea43daf124f05fe861 | speed | paired_both_estimates | constant_speed_oracle | 5.5555 | m/s | 1193 | 1200 |  |
| 0015e2f94f91f4ea43daf124f05fe861 | speed | classical_own_frames | classical | 1.7038 | m/s | 1199 | 1200 | 99.92 |
| 0015e2f94f91f4ea43daf124f05fe861 | speed | classical_own_frames | constant_speed_oracle | 5.6048 | m/s | 1199 | 1200 |  |
| 0015e2f94f91f4ea43daf124f05fe861 | speed | vggt_own_frames | vggt | 6.7960 | m/s | 1193 | 1200 | 99.42 |
| 0015e2f94f91f4ea43daf124f05fe861 | speed | vggt_own_frames | constant_speed_oracle | 5.5555 | m/s | 1193 | 1200 |  |
| 001774ef60cf6c43657cd317035fae58 | yaw_rate | paired_both_estimates | classical | 1.2974 | deg/s | 139 | 1200 | 60.75 |
| 001774ef60cf6c43657cd317035fae58 | yaw_rate | paired_both_estimates | vggt | 1.3787 | deg/s | 139 | 1200 | 20.00 |
| 001774ef60cf6c43657cd317035fae58 | yaw_rate | paired_both_estimates | not_turning | 3.4191 | deg/s | 139 | 1200 |  |
| 001774ef60cf6c43657cd317035fae58 | yaw_rate | classical_own_frames | classical | 1.2424 | deg/s | 693 | 1200 | 60.75 |
| 001774ef60cf6c43657cd317035fae58 | yaw_rate | classical_own_frames | not_turning | 3.3791 | deg/s | 693 | 1200 |  |
| 001774ef60cf6c43657cd317035fae58 | yaw_rate | vggt_own_frames | vggt | 1.5935 | deg/s | 143 | 1200 | 20.00 |
| 001774ef60cf6c43657cd317035fae58 | yaw_rate | vggt_own_frames | not_turning | 3.5897 | deg/s | 143 | 1200 |  |
| 001774ef60cf6c43657cd317035fae58 | speed | paired_both_estimates | classical | 1.1580 | m/s | 728 | 1200 | 61.33 |
| 001774ef60cf6c43657cd317035fae58 | speed | paired_both_estimates | vggt | 4.4193 | m/s | 728 | 1200 | 98.83 |
| 001774ef60cf6c43657cd317035fae58 | speed | paired_both_estimates | constant_speed_oracle | 5.6583 | m/s | 728 | 1200 |  |
| 001774ef60cf6c43657cd317035fae58 | speed | classical_own_frames | classical | 1.1652 | m/s | 736 | 1200 | 61.33 |
| 001774ef60cf6c43657cd317035fae58 | speed | classical_own_frames | constant_speed_oracle | 5.6409 | m/s | 736 | 1200 |  |
| 001774ef60cf6c43657cd317035fae58 | speed | vggt_own_frames | vggt | 2.7172 | m/s | 1186 | 1200 | 98.83 |
| 001774ef60cf6c43657cd317035fae58 | speed | vggt_own_frames | constant_speed_oracle | 6.0183 | m/s | 1186 | 1200 |  |
| 001fe1e53f1d0bb6652b01e10fe33513 | yaw_rate | paired_both_estimates | classical | 3.8927 | deg/s | 158 | 1200 | 67.00 |
| 001fe1e53f1d0bb6652b01e10fe33513 | yaw_rate | paired_both_estimates | vggt | 1.0310 | deg/s | 158 | 1200 | 20.00 |
| 001fe1e53f1d0bb6652b01e10fe33513 | yaw_rate | paired_both_estimates | not_turning | 2.6767 | deg/s | 158 | 1200 |  |
| 001fe1e53f1d0bb6652b01e10fe33513 | yaw_rate | classical_own_frames | classical | 4.2212 | deg/s | 804 | 1200 | 67.00 |
| 001fe1e53f1d0bb6652b01e10fe33513 | yaw_rate | classical_own_frames | not_turning | 2.7889 | deg/s | 804 | 1200 |  |
| 001fe1e53f1d0bb6652b01e10fe33513 | yaw_rate | vggt_own_frames | vggt | 1.4813 | deg/s | 240 | 1200 | 20.00 |
| 001fe1e53f1d0bb6652b01e10fe33513 | yaw_rate | vggt_own_frames | not_turning | 4.1547 | deg/s | 240 | 1200 |  |
| 001fe1e53f1d0bb6652b01e10fe33513 | speed | paired_both_estimates | classical | 2.0929 | m/s | 1160 | 1200 | 99.75 |
| 001fe1e53f1d0bb6652b01e10fe33513 | speed | paired_both_estimates | vggt | 4.3212 | m/s | 1160 | 1200 | 96.83 |
| 001fe1e53f1d0bb6652b01e10fe33513 | speed | paired_both_estimates | constant_speed_oracle | 2.9425 | m/s | 1160 | 1200 |  |
| 001fe1e53f1d0bb6652b01e10fe33513 | speed | classical_own_frames | classical | 2.0558 | m/s | 1197 | 1200 | 99.75 |
| 001fe1e53f1d0bb6652b01e10fe33513 | speed | classical_own_frames | constant_speed_oracle | 3.0359 | m/s | 1197 | 1200 |  |
| 001fe1e53f1d0bb6652b01e10fe33513 | speed | vggt_own_frames | vggt | 4.3140 | m/s | 1162 | 1200 | 96.83 |
| 001fe1e53f1d0bb6652b01e10fe33513 | speed | vggt_own_frames | constant_speed_oracle | 2.9449 | m/s | 1162 | 1200 |  |
| 002c388a95dba92f8a990e0cf5d259ea | yaw_rate | paired_both_estimates | classical | 0.3139 | deg/s | 240 | 1200 | 99.67 |
| 002c388a95dba92f8a990e0cf5d259ea | yaw_rate | paired_both_estimates | vggt | 0.7089 | deg/s | 240 | 1200 | 20.00 |
| 002c388a95dba92f8a990e0cf5d259ea | yaw_rate | paired_both_estimates | not_turning | 0.4645 | deg/s | 240 | 1200 |  |
| 002c388a95dba92f8a990e0cf5d259ea | yaw_rate | classical_own_frames | classical | 0.3023 | deg/s | 1196 | 1200 | 99.67 |
| 002c388a95dba92f8a990e0cf5d259ea | yaw_rate | classical_own_frames | not_turning | 0.4644 | deg/s | 1196 | 1200 |  |
| 002c388a95dba92f8a990e0cf5d259ea | yaw_rate | vggt_own_frames | vggt | 0.7089 | deg/s | 240 | 1200 | 20.00 |
| 002c388a95dba92f8a990e0cf5d259ea | yaw_rate | vggt_own_frames | not_turning | 0.4645 | deg/s | 240 | 1200 |  |
| 002c388a95dba92f8a990e0cf5d259ea | speed | paired_both_estimates | classical | 3.9757 | m/s | 1199 | 1200 | 99.92 |
| 002c388a95dba92f8a990e0cf5d259ea | speed | paired_both_estimates | vggt | 14.5207 | m/s | 1199 | 1200 | 99.92 |
| 002c388a95dba92f8a990e0cf5d259ea | speed | paired_both_estimates | constant_speed_oracle | 1.1751 | m/s | 1199 | 1200 |  |
| 002c388a95dba92f8a990e0cf5d259ea | speed | classical_own_frames | classical | 3.9757 | m/s | 1199 | 1200 | 99.92 |
| 002c388a95dba92f8a990e0cf5d259ea | speed | classical_own_frames | constant_speed_oracle | 1.1751 | m/s | 1199 | 1200 |  |
| 002c388a95dba92f8a990e0cf5d259ea | speed | vggt_own_frames | vggt | 14.5207 | m/s | 1199 | 1200 | 99.92 |
| 002c388a95dba92f8a990e0cf5d259ea | speed | vggt_own_frames | constant_speed_oracle | 1.1751 | m/s | 1199 | 1200 |  |
| overall | yaw_rate | paired_both_estimates | classical | 1.2998 | deg/s | 777 | 4800 | 81.77 |
| overall | yaw_rate | paired_both_estimates | vggt | 0.8799 | deg/s | 777 | 4800 | 20.00 |
| overall | yaw_rate | paired_both_estimates | not_turning | 1.6192 | deg/s | 777 | 4800 |  |
| overall | yaw_rate | classical_own_frames | classical | 1.3783 | deg/s | 3889 | 4800 | 81.77 |
| overall | yaw_rate | classical_own_frames | not_turning | 1.6370 | deg/s | 3889 | 4800 |  |
| overall | yaw_rate | vggt_own_frames | vggt | 1.0574 | deg/s | 863 | 4800 | 20.00 |
| overall | yaw_rate | vggt_own_frames | not_turning | 2.1674 | deg/s | 863 | 4800 |  |
| overall | speed | paired_both_estimates | classical | 2.3542 | m/s | 4280 | 4800 | 90.23 |
| overall | speed | paired_both_estimates | vggt | 7.8850 | m/s | 4280 | 4800 | 98.75 |
| overall | speed | paired_both_estimates | constant_speed_oracle | 3.6376 | m/s | 4280 | 4800 |  |
| overall | speed | classical_own_frames | classical | 2.3385 | m/s | 4331 | 4800 | 90.23 |
| overall | speed | classical_own_frames | constant_speed_oracle | 3.6746 | m/s | 4331 | 4800 |  |
| overall | speed | vggt_own_frames | vggt | 7.1210 | m/s | 4740 | 4800 | 98.75 |
| overall | speed | vggt_own_frames | constant_speed_oracle | 3.9233 | m/s | 4740 | 4800 |  |

## Scale diagnostic

Not a headline result. The committed VGGT CSVs are not rewritten with scaled speeds.

`median_vggt_gt_ratio` is the median of per-frame VGGT speed / ground-truth speed where both are present and ground-truth speed is not 0.

`loo_scale` is one scale factor fit on the other three segments: the median of their per-frame VGGT/GT ratios pooled together, not the median of the three segment medians. Corrected speed on the held-out segment is VGGT speed divided by `loo_scale`. The `overall` corrected MAE pools those four held-out segments. The `overall` median ratio pools all four segments and is not the factor that was applied.

| segment_id | median_vggt_gt_ratio | n_ratio_frames | loo_scale | n_train_frames | corrected_speed_mae_vggt_own_m_s | uncorrected_speed_mae_vggt_own_m_s | n_vggt_own | corrected_speed_mae_paired_m_s | uncorrected_speed_mae_paired_m_s | n_paired | scale_fit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0015e2f94f91f4ea43daf124f05fe861 | 0.598361 | 1193 | 0.570911 | 3547 | 1.0115 | 6.7960 | 1193 | 1.0115 | 6.7960 | 1193 | median of per-frame VGGT/GT ratios on the other 3 segments, pooled; corrected speed = VGGT speed / loo_scale |
| 001774ef60cf6c43657cd317035fae58 | 0.585554 | 1186 | 0.578518 | 3554 | 0.6675 | 2.7172 | 1186 | 1.0826 | 4.4193 | 728 | median of per-frame VGGT/GT ratios on the other 3 segments, pooled; corrected speed = VGGT speed / loo_scale |
| 001fe1e53f1d0bb6652b01e10fe33513 | 0.576725 | 1162 | 0.580699 | 3578 | 1.5120 | 4.3140 | 1162 | 1.5076 | 4.3212 | 1160 | median of per-frame VGGT/GT ratios on the other 3 segments, pooled; corrected speed = VGGT speed / loo_scale |
| 002c388a95dba92f8a990e0cf5d259ea | 0.558560 | 1199 | 0.590122 | 3541 | 1.9985 | 14.5207 | 1199 | 1.9985 | 14.5207 | 1199 | median of per-frame VGGT/GT ratios on the other 3 segments, pooled; corrected speed = VGGT speed / loo_scale |
| overall | 0.580308 | 4740 |  |  | 1.2978 | 7.1210 | 4740 | 1.4346 | 7.8850 | 4280 | median_vggt_gt_ratio pools all 4 segments and is not applied; corrected MAE pools each held-out segment after VGGT speed / that segment's loo_scale |

## Camera-height sensitivity

Both methods assume a camera height of 1.22 m, and speed scales linearly with that height. This table only rescales each method's committed `speed_est` by `h / 1.22`. It does not rerun classical or VGGT, and it does not rewrite the per-frame CSVs. The heights are 1.0, 1.1, 1.22, 1.3, 1.4, 1.6, 1.8, 2.0, and 2.1 m.

Speed MAE is in m/s. Each method is scored on its own frames: the estimate is present and ground-truth speed is present (`classical_own_frames` for classical, `vggt_own_frames` for VGGT). The join is still `frame_index`. `overall` pools those scored frames. It is not the mean of the four segment MAEs. The 1.22 m row is the committed speed, so its MAE matches the headline speed MAE for that method. `n_scored` does not change with height.

Rescaling is exact for VGGT and approximate for classical, because its road band is defined in meters. Classical keeps tracks 6 m to 20 m ahead, so a different height would change which pixels fall in that band. VGGT's metric scale is the assumed height divided by the plane distance, so multiplying the committed speed by `h / 1.22` is the speed that height would have produced.

`results/comparison/height_sensitivity.csv` is this table, with that exact-vs-approximate note on every row. `results/comparison/height_sensitivity.png` plots overall speed MAE against assumed height, one line per method, with 1.22 m marked.

| segment_id | method | assumed_height_m | mae | unit | n_scored |
| --- | --- | --- | --- | --- | --- |
| 0015e2f94f91f4ea43daf124f05fe861 | classical | 1.0 | 3.7156 | m/s | 1199 |
| 0015e2f94f91f4ea43daf124f05fe861 | classical | 1.1 | 2.5996 | m/s | 1199 |
| 0015e2f94f91f4ea43daf124f05fe861 | classical | 1.22 | 1.7038 | m/s | 1199 |
| 0015e2f94f91f4ea43daf124f05fe861 | classical | 1.3 | 1.8368 | m/s | 1199 |
| 0015e2f94f91f4ea43daf124f05fe861 | classical | 1.4 | 2.6015 | m/s | 1199 |
| 0015e2f94f91f4ea43daf124f05fe861 | classical | 1.6 | 4.7773 | m/s | 1199 |
| 0015e2f94f91f4ea43daf124f05fe861 | classical | 1.8 | 7.2476 | m/s | 1199 |
| 0015e2f94f91f4ea43daf124f05fe861 | classical | 2.0 | 9.8092 | m/s | 1199 |
| 0015e2f94f91f4ea43daf124f05fe861 | classical | 2.1 | 11.1073 | m/s | 1199 |
| 0015e2f94f91f4ea43daf124f05fe861 | vggt | 1.0 | 8.6063 | m/s | 1193 |
| 0015e2f94f91f4ea43daf124f05fe861 | vggt | 1.1 | 7.7834 | m/s | 1193 |
| 0015e2f94f91f4ea43daf124f05fe861 | vggt | 1.22 | 6.7960 | m/s | 1193 |
| 0015e2f94f91f4ea43daf124f05fe861 | vggt | 1.3 | 6.1377 | m/s | 1193 |
| 0015e2f94f91f4ea43daf124f05fe861 | vggt | 1.4 | 5.3148 | m/s | 1193 |
| 0015e2f94f91f4ea43daf124f05fe861 | vggt | 1.6 | 3.6691 | m/s | 1193 |
| 0015e2f94f91f4ea43daf124f05fe861 | vggt | 1.8 | 2.0239 | m/s | 1193 |
| 0015e2f94f91f4ea43daf124f05fe861 | vggt | 2.0 | 0.7816 | m/s | 1193 |
| 0015e2f94f91f4ea43daf124f05fe861 | vggt | 2.1 | 0.8259 | m/s | 1193 |
| 001774ef60cf6c43657cd317035fae58 | classical | 1.0 | 2.3408 | m/s | 736 |
| 001774ef60cf6c43657cd317035fae58 | classical | 1.1 | 1.6040 | m/s | 736 |
| 001774ef60cf6c43657cd317035fae58 | classical | 1.22 | 1.1652 | m/s | 736 |
| 001774ef60cf6c43657cd317035fae58 | classical | 1.3 | 1.2402 | m/s | 736 |
| 001774ef60cf6c43657cd317035fae58 | classical | 1.4 | 1.6758 | m/s | 736 |
| 001774ef60cf6c43657cd317035fae58 | classical | 1.6 | 3.0715 | m/s | 736 |
| 001774ef60cf6c43657cd317035fae58 | classical | 1.8 | 4.6957 | m/s | 736 |
| 001774ef60cf6c43657cd317035fae58 | classical | 2.0 | 6.3640 | m/s | 736 |
| 001774ef60cf6c43657cd317035fae58 | classical | 2.1 | 7.2000 | m/s | 736 |
| 001774ef60cf6c43657cd317035fae58 | vggt | 1.0 | 3.4006 | m/s | 1186 |
| 001774ef60cf6c43657cd317035fae58 | vggt | 1.1 | 3.0883 | m/s | 1186 |
| 001774ef60cf6c43657cd317035fae58 | vggt | 1.22 | 2.7172 | m/s | 1186 |
| 001774ef60cf6c43657cd317035fae58 | vggt | 1.3 | 2.4732 | m/s | 1186 |
| 001774ef60cf6c43657cd317035fae58 | vggt | 1.4 | 2.1783 | m/s | 1186 |
| 001774ef60cf6c43657cd317035fae58 | vggt | 1.6 | 1.6332 | m/s | 1186 |
| 001774ef60cf6c43657cd317035fae58 | vggt | 1.8 | 1.1232 | m/s | 1186 |
| 001774ef60cf6c43657cd317035fae58 | vggt | 2.0 | 0.6717 | m/s | 1186 |
| 001774ef60cf6c43657cd317035fae58 | vggt | 2.1 | 0.6514 | m/s | 1186 |
| 001fe1e53f1d0bb6652b01e10fe33513 | classical | 1.0 | 2.9583 | m/s | 1197 |
| 001fe1e53f1d0bb6652b01e10fe33513 | classical | 1.1 | 2.4810 | m/s | 1197 |
| 001fe1e53f1d0bb6652b01e10fe33513 | classical | 1.22 | 2.0558 | m/s | 1197 |
| 001fe1e53f1d0bb6652b01e10fe33513 | classical | 1.3 | 1.8983 | m/s | 1197 |
| 001fe1e53f1d0bb6652b01e10fe33513 | classical | 1.4 | 1.8991 | m/s | 1197 |
| 001fe1e53f1d0bb6652b01e10fe33513 | classical | 1.6 | 2.4174 | m/s | 1197 |
| 001fe1e53f1d0bb6652b01e10fe33513 | classical | 1.8 | 3.4032 | m/s | 1197 |
| 001fe1e53f1d0bb6652b01e10fe33513 | classical | 2.0 | 4.5666 | m/s | 1197 |
| 001fe1e53f1d0bb6652b01e10fe33513 | classical | 2.1 | 5.1925 | m/s | 1197 |
| 001fe1e53f1d0bb6652b01e10fe33513 | vggt | 1.0 | 5.2698 | m/s | 1162 |
| 001fe1e53f1d0bb6652b01e10fe33513 | vggt | 1.1 | 4.8287 | m/s | 1162 |
| 001fe1e53f1d0bb6652b01e10fe33513 | vggt | 1.22 | 4.3140 | m/s | 1162 |
| 001fe1e53f1d0bb6652b01e10fe33513 | vggt | 1.3 | 3.9851 | m/s | 1162 |
| 001fe1e53f1d0bb6652b01e10fe33513 | vggt | 1.4 | 3.5852 | m/s | 1162 |
| 001fe1e53f1d0bb6652b01e10fe33513 | vggt | 1.6 | 2.8027 | m/s | 1162 |
| 001fe1e53f1d0bb6652b01e10fe33513 | vggt | 1.8 | 2.0647 | m/s | 1162 |
| 001fe1e53f1d0bb6652b01e10fe33513 | vggt | 2.0 | 1.5770 | m/s | 1162 |
| 001fe1e53f1d0bb6652b01e10fe33513 | vggt | 2.1 | 1.5121 | m/s | 1162 |
| 002c388a95dba92f8a990e0cf5d259ea | classical | 1.0 | 8.8202 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | classical | 1.1 | 6.4408 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | classical | 1.22 | 3.9757 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | classical | 1.3 | 3.2999 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | classical | 1.4 | 3.9501 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | classical | 1.6 | 7.3509 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | classical | 1.8 | 11.4408 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | classical | 2.0 | 15.8645 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | classical | 2.1 | 18.1205 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | vggt | 1.0 | 17.7994 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | vggt | 1.1 | 16.3091 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | vggt | 1.22 | 14.5207 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | vggt | 1.3 | 13.3284 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | vggt | 1.4 | 11.8381 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | vggt | 1.6 | 8.8574 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | vggt | 1.8 | 5.8767 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | vggt | 2.0 | 2.9069 | m/s | 1199 |
| 002c388a95dba92f8a990e0cf5d259ea | vggt | 2.1 | 1.6594 | m/s | 1199 |
| overall | classical | 1.0 | 4.6858 | m/s | 4331 |
| overall | classical | 1.1 | 3.4610 | m/s | 4331 |
| overall | classical | 1.22 | 2.3385 | m/s | 4331 |
| overall | classical | 1.3 | 2.1575 | m/s | 4331 |
| overall | classical | 1.4 | 2.6234 | m/s | 4331 |
| overall | classical | 1.6 | 4.5477 | m/s | 4331 |
| overall | classical | 1.8 | 6.9123 | m/s | 4331 |
| overall | classical | 2.0 | 9.4511 | m/s | 4331 |
| overall | classical | 2.1 | 10.7501 | m/s | 4331 |
| overall | vggt | 1.0 | 8.8113 | m/s | 4740 |
| overall | vggt | 1.1 | 8.0409 | m/s | 4740 |
| overall | vggt | 1.22 | 7.1210 | m/s | 4740 |
| overall | vggt | 1.3 | 6.5120 | m/s | 4740 |
| overall | vggt | 1.4 | 5.7561 | m/s | 4740 |
| overall | vggt | 1.6 | 4.2597 | m/s | 4740 |
| overall | vggt | 1.8 | 2.7831 | m/s | 4740 |
| overall | vggt | 2.0 | 1.4867 | m/s | 4740 |
| overall | vggt | 2.1 | 1.1613 | m/s | 4740 |
