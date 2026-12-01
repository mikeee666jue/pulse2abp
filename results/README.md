# Result files

One `.json` per evaluation, written by `scripts/evaluate.py` unless noted. `python scripts/results_table.py`
turns them into the tables of the main README.

| File | What was evaluated |
|---|---|
| `b0.json` | reference forecasts without a network: climatology, training mean, persistence |
| `b1.json`, `m1.json`, `m3.json` | first-round checkpoints; M3 with a same-patient calibration (`--cal fixed`) |
| `m3_far.json`, `m3_other.json` | M3 with a stale calibration, and with another patient's calibration |
| `m3_noise.json` | M3 with white noise on the pulse (`--ppg noise:0.5`: noise SD 0.75 of the signal SD) |
| `m3_info.json` | `scripts/information.py`: what the pulse adds to M3, 4,000 segments |
| `reanalysis_map.json` | `scripts/reanalyze.py` on the first-round draws of B1, M1 and M3, for MAP |
| `n7200_k19_s50/*_s15k.json`, `*_s15k_seed1.json` | second-round checkpoints (15,000 training steps), seeds 0 and 1 |
| `n7200_k19_s50/m3_nocal.json`, `m3_w0.json`, `m3_w2.json` | first-round M3 without calibration, with the pulse switched off, with the pulse weight doubled |
| `n7200_k19_s50/b1_noise.json`, `m1_noise.json`, `m3_noise.json` | first-round checkpoints with the noisy pulse |
| `n7200_k19_s25/m3.json`, `n7200_k19_s100/m3.json` | first-round M3 sampled with 25 and with 100 steps |
| `comparisons/*.txt` | output of `scripts/steps_compare.py`, `scripts/reanalyze.py`, `scripts/gaps_table.py` and `scripts/staleness_table.py`: paired differences with bootstrap intervals |
| `general/<run>/abp_from_ppg.json` | general model, ABP from PPG, for `g1`, `g1_seed1`, `g1_abpw`, `g1_abpw_seed1`, `s_ppg`, `g1_ft_ppg`, `g1_twin` (written by `scripts/evaluate_general.py`, like everything under `general/`) |
| `general/g1/`, `general/g1_twin/`: `<target>_from_<visible>[_cal].json` | signal grid: one signal generated from the visible ones, `_cal` = with a calibration reading |
| `general/g1/`, `general/g1_twin/`: `<target>_gap<seconds>_<alone or others>.json` | gap filling: one span of the target hidden, with nothing else visible or with the two other signals visible |
| `general/g1_twin_last/` | the same gap cells and ABP from PPG for the twin's last checkpoint (step 60,000) instead of its kept one (step 6,000) |
| `general/base/<target>_gap<seconds>_<copy or linear>.json` | the same gaps filled without a model |
| `refcal/<run>/fixed.json` | reference model as trained, given all of its references (written by `scripts/evaluate_ref.py`, like everything under `refcal/`); runs `r1_num`, `r1_ppg`, `r1_ppg_noattn`, `r1_ppg_robust`, `r3_num`, `r3_ppg` |
| `refcal/<run>/fixed_numbers.json` | the same weights given the readings without their PPG (runs trained with reference PPGs) |
| `refcal/<run>/fixed_n1.json`, `fixed_n2.json` | a three-reference run given one or two of its references |
| `refcal/<run>/none.json`, `other.json`, `far.json`, `noise8.json` | no reading; another patient's reading; the most different reading of the same patient; the reading with an error of 8 mmHg SD |
| `refcal/<run>/past_g<G>.json` | the newest reading is G segments old and comes from the past of the target; G = 1, 3, 6, 15, 30, 60, 120, 240. For `r1_num`, `r1_ppg` and all `p` runs |
| `refcal/<run>/past_g<G>_blind.json` | the same segments with no reading given |
| `refcal/<run>/past_g<G>_r3.json`, `past_g<G>_r3_blind.json` | `p3_num` and `p3_ppg` given three readings, one every G segments |
| `refcal/<run>/past_g<G>_noise8.json` | the same reading with an error of 8 mmHg SD on SBP and DBP; its `hold` is that noisy reading. For `p1_num`, `p1_ppg`, `p1_ppg_robust` and `diff_b1` |
| `refcal/p1_num_seed1/`, `refcal/p1_ppg_seed1/` | the second training seed of `p1_num` and `p1_ppg`, the same `past_g` files |
| `refcal/p1_ppg_gen*/` | the generators, 19 draws and 50 sampling steps: `past_g<G>.json` for G = 1, 6, 30, 60, 240, `fixed` and `other`, and for the 15,000-step runs also `far`, `past_g30_noise8`, `past_g30_numbers` (the reading without its PPG) and `past_g30_blind` |
| `refcal/diff_b1/` | the difference baseline (`scripts/diff_baseline.py`) with B1 as its PPG-only model, on the segments and readings of `r1_ppg/fixed` and of the `past_g` files; `ppg_only` holds B1's own metrics on those segments |
| `refcal/diff_ppg2abp/`, `refcal/diff_unicardio/` | the same with PPG2ABP (same files as `diff_b1`) and with UniCardio (`past_g30` only) as the PPG-only model |
| `n7200_k19_s50/ppg2abp_s15k.json`, `n7200_k19_s50/unicardio_ddim6.json` | models of other groups (`p2a/outside.py`), PPG alone: PPG2ABP trained on our split for 15,000 steps; UniCardio with its authors' released weights and its 6-step sampler, three 4 s windows cross-faded per segment |
| `outside_repro/unicardio_own_data.json` | `scripts/outside_repro_unicardio.py`: UniCardio through our wrapper on its authors' own test windows and on 4 s of our test segments; `runs` holds one entry per data set and sampler, `paper_table1_ppg_to_bp` the numbers its paper reports |
| `refcal_aami/<run>/` | the same file names on PulseDB's AAMI test subset (666 segments of 116 patients), with readings from its calibration subset: `fixed` = a random calibration segment of the patient, `past_g<G>` = the calibration segment nearest to G segments before the target; `diff_ppg2abp/` has the same files as `diff_b1/`, `diff_unicardio/` only `fixed` and `past_g30` |
| `shape/<name>.json` | `scripts/evaluate_shape.py`: waveform shape on every third of the 7,200 test segments (`_g30`: models given a reading at least 30 segments old, 2,325 segments). `views.single` = the model's output, or single draws averaged over three; `views.mean` = the mean of 19 draws; `truth` describes the true waveforms; `numbers` has the SBP, DBP and MAP errors on the same segments. `ppg2abp_s15k`, `unicardio_ddim6` and `unicardio` (UniCardio's 50-step sampler) are the models of other groups |

Settings: files directly in `results/` use 20,000 test segments and 39 draws per segment. The folders
`n7200_k19_s<steps>/` use 7,200 test segments, 19 draws and the stated number of sampling steps. The 7,200
segments are a subset of the 20,000, with the same calibration readings. Everything under `general/` uses
those same 7,200 segments with 19 draws and 50 sampling steps. Everything under `refcal/` uses those 7,200
segments too, with one prediction per segment; the `past_g` files score only the segments that have a
reading of the stated age, so their `n` is smaller. Everything under `refcal_aami/` uses the 666 segments of
the AAMI test subset; its `past_g` files score only the targets with a calibration segment of that age.

## Fields

    config        the command-line options of the evaluation
    train_args    the options the checkpoint was trained with
    n             number of test segments
    metrics       for sbp, dbp and map: mae, me (mean error), sd (of the error), crps, cov90, cov90_nominal,
                  width90; hypo (prevalence and AUROC of MAP below 65 mmHg); tracking_map (see the note below)
    wave_mae      mean absolute error between the true waveform and the mean of the drawn waveforms, in mmHg
    flat_fraction share of drawn waveforms in which the checker found no beat
    by_change     the MAP metrics split by how far the true MAP is from the calibration reading

Files under `general/` also have `target`, `visible`, `gap_sec` and `wave`: the pointwise `crps`, the
error of the mean of the draws (`mae_mean`, `rmse_mean`) on the hidden samples, in the model's units (for
ABP also in mmHg, with the suffix `_mmhg`; for PPG and ECG in units of each segment's standard deviation).
Only whole-signal ABP files carry `metrics`.

Files under `refcal/` have the first-stage fields and three more. `n_ref_given` is the mean number of
references the model was given per segment. `hold` holds the same metrics for the unchanged reading used as
the prediction, on the same segments. `age_min` is the median, 10th and 90th percentile of the newest
reading's age in minutes, a lower bound; it is zero in the files that are not `past_g` files, which were
written before the recording order was added to the data. The regressions return one prediction per
segment, so `crps` equals `mae` and the coverage fields are empty; the generators (`p1_ppg_gen*`) fill
them. Files of the difference baseline have no `hold`.

All pressures are in mmHg. `tracking_map` is kept for completeness but is not a valid measure (a constant
prediction scores 0.50); the main README uses pulse-following from `reanalysis_map.json` instead.

## Not in this repository

* The draws for every segment (`.npz`) and the file with the patient code of every test segment
  (`results/ids/test/meta.npz`). `scripts/reanalyze.py`, `scripts/steps_compare.py`,
  `scripts/pooled_noise.py`, `scripts/gaps_table.py`, `scripts/staleness_table.py`, `scripts/refgen_table.py`
  and the `--pairs` of `scripts/shape_table.py` need them, as does the AAMI split's
  `results/ids/aami/meta.npz`; the
  evaluation scripts write the draws again, and `--data` can point at the prepared dataset instead of
  `results/ids`.
* Checkpoints: in [pulse2abp-checkpoints](https://github.com/mikeee666jue/pulse2abp-checkpoints), except the
  PaPaGei arms, PPG2ABP and, so far, `p1_num_seed1`, `p1_ppg_seed1`, `p1_ppg_robust` and the four
  generators. UniCardio's weights are its authors' (https://github.com/thu-ml/UniCardio).

In `config` and `train_args` the cluster account name inside the data path has been replaced by `USER`.
Nothing else in these files was edited.
