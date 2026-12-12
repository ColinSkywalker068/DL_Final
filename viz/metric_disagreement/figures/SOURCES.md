# E1 figure sources

Each figure links to its plotted CSV and the tables used to make it. For raw files, match the selected rows by run, level and update in [source_manifest.csv](../source_manifest.csv). Pipe-delimited manifest fields indicate that one file serves multiple runs, levels or updates. For source decomposition, match the reported source path as well. The [key-number index](../data/key_number_sources.csv) gives selectors and raw-record counts.

## A_rank_vs_variance

[Plotted CSV](data/A_rank_vs_variance.csv) · [all_metrics.csv](../all_metrics.csv)

208 runs identified by the `run` column in the plotted CSV.

## A2_supplied_baselines

[Plotted CSV](data/A2_supplied_baselines.csv) · [all_metrics.csv](../all_metrics.csv)

`supplied-no-reg-seed42`, `supplied-sigreg-seed42`, `supplied-vicreg-seed42`.

## B_rank_vs_mse

[Plotted CSV](data/B_rank_vs_mse.csv) · [all_metrics.csv](../all_metrics.csv), [correlations.csv](../correlations.csv)

208 runs identified by the `run` column in the plotted CSV.

## C_variance_vs_mse

[Plotted CSV](data/C_variance_vs_mse.csv) · [all_metrics.csv](../all_metrics.csv), [correlations.csv](../correlations.csv)

208 runs identified by the `run` column in the plotted CSV.

## D_loss_vs_mse

[Plotted CSV](data/D_loss_vs_mse.csv) · [all_metrics.csv](../all_metrics.csv), [correlations.csv](../correlations.csv)

208 runs identified by the `run` column in the plotted CSV.

## E_metric_agreement

[Plotted CSV](data/E_metric_agreement.csv) · [all_metrics.csv](../all_metrics.csv)

205 runs in `frozen_healthy`. Use the d=64 frozen validation rows without scale collapse.

## F_ranking_reversal

[Plotted CSV](data/F_ranking_reversal.csv) · [all_metrics.csv](../all_metrics.csv)

`oodref-r2-sigreg-s137-atm`, `oodref-r3-vicreg-s137-a800`, `oodref-r3-vicreg-s137-ab200`, `oodref-r4-jepaonly-s137-l20`, `sigreg-d4-s137-a800`, `v65-a1-s137-a800`.

## G_training_curves

[Plotted CSV](data/G_training_curves.csv) · [all_metrics.csv](../all_metrics.csv)

`oodref-r2-sigreg-s137-atm`, `oodref-r3-vicreg-s137-a800`, `oodref-r3-vicreg-s137-ab200`, `oodref-r4-jepaonly-s137-l20`, `sigreg-u3036-s42-h20`, `v63-s1-a800`, `v63-s137-l20`, `v63-s42-a800`, `v63base-jepaonly-s42-l20`, `v63base-sigreg-s42-l20`, `v63base-vicreg-s42-a800`.

## H_metric_twins

[Plotted CSV](data/H_metric_twins.csv) · [all_metrics.csv](../all_metrics.csv)

`oodref-r5-nominer-s137-l20`, `v63-s1-a800`, `v63-s137-l20`, `v63-s42-a800`, `v65-a1-s137-a800`, `v65-a7-s1-tmulti`, `v65-a7-s137-tmulti`, `v65-a7-s42-l20`.

## S1_variance_sources

[Plotted CSV](data/S1_variance_sources.csv) · [all_metrics.csv](../all_metrics.csv), [data/source_decomposition.csv](../data/source_decomposition.csv)

`oodref-r2-sigreg-s137-atm`, `oodref-r3-vicreg-s137-ab200`, `oodref-r4-jepaonly-s137-l20`, `oodref-r5-nominer-s137-l20`, `sigreg-d4-s137-a800`, `v65-a1-s137-a800`.

## S2_fingerprint_vs_mse

[Plotted CSV](data/S2_fingerprint_vs_mse.csv) · [all_metrics.csv](../all_metrics.csv), [data/source_decomposition.csv](../data/source_decomposition.csv), [data/source_correlations.csv](../data/source_correlations.csv)

205 runs identified by the `run` column in the plotted CSV.

## I_selection_regret

[Plotted CSV](data/I_selection_regret.csv) · [all_metrics.csv](../all_metrics.csv), [data/runs.csv](../data/runs.csv), [data/selection_regret.csv](../data/selection_regret.csv)

207 runs in `final_2100` (n = 149) and `u3000` (n = 58). Use these cohorts for all candidates. The plotted CSV gives the picked and best runs.
