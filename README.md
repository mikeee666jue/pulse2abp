# pulse2abp

Final project for CMU 10-423/623 Generative AI, Fall 2026 · Group 37 · Yujue Wang, Hadi Daher,
Amirreza Hatamipour

Sample arterial blood pressure (ABP) waveforms from the pulse signal (PPG), optionally given one earlier
blood-pressure reading from the same patient (the "calibration"), and measure what the generator relies
on when the pulse and the calibration disagree.

The project has three stages, all in this repository:

1. **PPG to ABP.** Regression, diffusion, flow matching and a pretrained PPG encoder, with and without
   one earlier reading (arms B0 to M3).
2. **A general model** over three signals, ABP, PPG and ECG, that generates whatever is hidden, whether
   that is a whole signal or a stretch of time.
3. **A reading together with its PPG.** The earlier reading is given with the PPG that was recorded when
   it was taken, readings come only from the past of the recording, and the model is told how old they are.
   The same model as a generator, a reading with the error of a cuff, the shape of the waveform beyond
   SBP, DBP and MAP, and a test set we did not design (PulseDB's AAMI subset).

Two models of other groups, PPG2ABP and UniCardio, are scored on the same segments for comparison.

The numbers below are results on one dataset, from one or two training runs per model.

Contents: [Code map](#code-map) ·
[Third-party code](#third-party-code) ·
[Main findings](#main-findings) ·
[Models](#models) ·
[Results: PPG to ABP](#results) ·
[Results: the general model](#results-the-general-model) ·
[Results: a reading with its PPG](#results-a-reading-together-with-its-ppg) ·
[Results: generation, cuff error, shape, AAMI test](#results-generation-cuff-error-waveform-shape-and-an-outside-test) ·
[Results: models of other groups](#results-models-of-other-groups) ·
[Trained weights](#trained-weights) ·
[Run it](#run-it) ·
[Layout](#layout) ·
[How to read the numbers](#how-to-read-the-numbers) ·
[What has been checked](#what-has-and-has-not-been-checked) ·
[Sources](#sources)

## Code map

Everything in `p2a/`, `scripts/`, `slurm/` and `tests/` was written for this project. Where the main
pieces are (line numbers refer to the files in this repository):

| Piece | File | Lines |
|---|---|---|
| 1D U-Net: time embedding, residual block, attention, the network | `p2a/unet1d.py` | 21–26, 29–46, 49–58, 61–145 |
| Diffusion and flow-matching paths: `cosine` (v-prediction) and `linear` (rectified flow), one class | `p2a/diffusion.py` | 22–41 |
| Generative loss, with the two conditions dropped at random | `p2a/diffusion.py` | 48–59 |
| Two-weight guidance | `p2a/diffusion.py` | 62–78 |
| Sampler: deterministic, DDIM with eta = 0 (Euler steps on the linear path) | `p2a/diffusion.py` | 81–93 |
| Information estimate (what the pulse adds) | `p2a/diffusion.py` | 96–161 |
| Regression L1 loss | `scripts/train.py` | 180–184 (loss dispatch 176–184) |
| General model: network with three signal channels and a mask | `p2a/general.py` | 27–64 |
| General model: loss on hidden samples (L1 for the regression twin at line 101), sampler, draws | `p2a/general.py` | 83–107, 114–137 |
| General model: training masks | `p2a/masks.py` | 51–80 |
| Reference model: dataset that pairs each segment with its readings | `p2a/refcal.py` | 46–220 |
| Reference model: reference encoder and the network | `p2a/refcal.py` | 232–251, 254–383 |
| Reference model: condition dropout, loss (L1 for the regressions at line 435), sampler, prediction | `p2a/refcal.py` | 410–440, 462–532 |
| PaPaGei encoder wrapper with LoRA | `p2a/encoders.py` | 27–104 |
| Wrapper for UniCardio: windows and cross-fade, the model, loading the released weights | `p2a/outside.py` | 71–96, 121–175, 178–194 |
| Wrapper for PPG2ABP | `p2a/outside.py` | 200–255 |
| BP checker: SBP, DBP and MAP from one waveform; batch version | `p2a/checker.py` | 17–39, 46–56 |
| Metrics: CRPS, coverage, AUROC, the summary of one evaluation, the no-model forecasts | `p2a/metrics.py` | 12–28, 31–44, 47–54, 71–100, 105–117 |
| Waveform shape scores and the Frechet distance between sets of beats | `p2a/shape.py` | 42–116, 144–187 |

Every file:

| File | Role |
|---|---|
| `p2a/__init__.py` | fixed conventions: 125 Hz, 1,250 samples, the pressure scale, the hypotension threshold |
| `p2a/checker.py` | SBP, DBP and MAP from a waveform; the only place blood-pressure numbers are computed |
| `p2a/corrupt.py` | PPG corruptions of known strength |
| `p2a/data.py` | dataset, calibration pairing (the tests of Table 4 are pairing modes), synthetic data |
| `p2a/diffusion.py` | noise paths, generative loss with condition dropout, two-weight guidance, sampler, information estimate |
| `p2a/encoders.py` | PaPaGei as the conditioning encoder: frozen, LoRA, fully fine-tuned, random start |
| `p2a/evalcore.py` | model construction and prediction shared by training and evaluation |
| `p2a/gapfill.py` | gap fillers without a model: copy the neighbouring beat, straight line |
| `p2a/general.py` | general model over ABP, PPG and ECG: network, loss on hidden samples, sampler, pointwise scores |
| `p2a/masks.py` | general model: which samples are visible (whole signals, gaps, random training masks) |
| `p2a/metrics.py` | MAE, CRPS, coverage, hypotension AUROC, the no-model forecasts |
| `p2a/outside.py` | models of other groups behind the interface of a first-stage model: UniCardio, PPG2ABP |
| `p2a/refcal.py` | reference model: dataset with the readings of each segment, network, loss, sampler, prediction |
| `p2a/shape.py` | waveform shape: beat template, upstroke, dicrotic notch, power above 5 Hz, pulse pressure variation, Frechet distance |
| `p2a/tri.py` | dataset with the ECG; synthetic data with an ECG |
| `p2a/unet1d.py` | 1D U-Net shared by the regression baseline and the generator |
| `scripts/prep_pulsedb.py` | convert a PulseDB subset file into the arrays the code trains on; prints a sanity report |
| `scripts/make_synthetic.py` | small synthetic dataset for testing the code path |
| `scripts/train.py` | train the regression (`--mode reg`), the generator (`--mode gen`; `--path linear` for flow matching), the PaPaGei arms (`--encoder`) or PPG2ABP (`--arch ppg2abp`) |
| `scripts/evaluate.py` | score a first-stage checkpoint, or the no-model forecasts, on a split |
| `scripts/information.py` | what the pulse adds to a generator that has a reading |
| `scripts/reanalyze.py` | re-read saved draws: CRPS of a regression with one error bar, pulse- and calibration-following, differences between and within patients |
| `scripts/pooled_noise.py` | does a generator's spread follow the quality of the pulse |
| `scripts/steps_compare.py` | paired differences between evaluations of the same segments, with bootstrap intervals over patients |
| `scripts/results_table.py` | prints every table of this README from the files in `results/` |
| `scripts/train_general.py` | train the general model or its regression twin |
| `scripts/evaluate_general.py` | general model: one cell of the signal grid, or one gap-filling condition |
| `scripts/compare_roots.py` | check that the data folder with the ECG holds exactly the first-stage data plus the ECG |
| `scripts/gaps_table.py` | tables of the gap experiment |
| `scripts/train_ref.py` | train a reference model (a reading together with its PPG) |
| `scripts/evaluate_ref.py` | score a reference model: same-patient, wrong, noisy or past readings |
| `scripts/add_segment_order.py` | add the recording order and patient data of PulseDB's Info files to a data folder |
| `scripts/pulsedb_info_segidx.py` | rebuild the recording order of the test segments from a PulseDB Info file and check it against our split |
| `scripts/partner_gap.py` | how far apart in the recording a test segment and its first-stage calibration reading are |
| `scripts/segment_overlap.py` | do neighbouring PulseDB segments share samples |
| `scripts/staleness_table.py` | error by the age of the reading, with paired differences |
| `scripts/refgen_table.py` | tables for the generative reference models |
| `scripts/diff_baseline.py` | the difference baseline: reading + f(PPG now) − f(PPG at the reading), no training |
| `scripts/evaluate_shape.py` | waveform shape scores for a checkpoint of any stage |
| `scripts/shape_table.py` | table of the shape scores and paired differences |
| `scripts/merge_splits.py` | join a test split with its calibration split (PulseDB's AAMI subsets) |
| `scripts/export_ids.py` | copy the patient codes of a split for the comparison scripts |
| `scripts/outside_setup.py` | turn UniCardio's released weights into checkpoints our scripts read; check and time them |
| `scripts/outside_repro_unicardio.py` | UniCardio through our wrapper on its authors' own data (Table 28) |
| `slurm/smoke.sbatch` | the synthetic self-test on one GPU |
| `slurm/data.sbatch` | download the two VitalDB subset files of PulseDB and convert them |
| `slurm/data_aami.sbatch` | download and convert PulseDB's AAMI test subset and its calibration subset |
| `slurm/train.sbatch`, `slurm/train_general.sbatch`, `slurm/train_ref.sbatch` | one training run of each stage |
| `slurm/eval.sbatch` | one evaluation call |
| `slurm/evalgrid_n7200.sbatch` | the second-round evaluations on 7,200 test segments |
| `slurm/evalgrid_general.sbatch`, `slurm/evalgaps_general.sbatch` | general model: the signal grid and the gap experiment for one run |
| `slurm/evalref.sbatch` | reference model: the whole set of evaluations for a list of runs |
| `slurm/evalshape.sbatch` | shape scores of the kept checkpoints |
| `slurm/papagei_setup.sbatch` | fetch PaPaGei's code and weights and check that they load |
| `slurm/outside_setup.sbatch` | fetch UniCardio and MD-ViSCo and UniCardio's weights; test and time the wrappers |
| `slurm/outside_eval.sbatch` | every evaluation of the models of other groups |
| `slurm/outside_repro.sbatch` | UniCardio on its authors' own data |

`figures/poster/` holds the scripts and the two JSON files the poster figures are drawn from, and the
figures; `figures/arch/` the architecture figure of the general model and its script. `tests/` holds the
unit tests of every stage.

## Third-party code

No third-party code is copied into this repository. Three code bases of other groups are fetched when
they are needed, into folders outside it or ignored by git, and imported from there:

| Code | Used for | Source | How it is fetched |
|---|---|---|---|
| UniCardio | scored with its authors' released weights, without training (Tables 23 to 28) | https://github.com/thu-ml/UniCardio (MIT licence) | `slurm/outside_setup.sbatch` clones it at commit `980e63b` into `$OUTSIDE/UniCardio` and downloads the weights from the folder linked under "Pretrained Model" in its README; `p2a/outside.py` imports the network from that clone |
| PPG2ABP, as implemented in MD-ViSCo | the published architecture, trained on our split with our training loop (Tables 23 to 27) | https://github.com/fr-meyer/MD-ViSCo | the same job file clones it at commit `e8b3a7e` into `$OUTSIDE/MD-ViSCo`; `scripts/train.py --arch ppg2abp --outside-repo $OUTSIDE/MD-ViSCo` imports its two networks through `p2a/outside.py` |
| PaPaGei | pretrained PPG encoder of the M2 arms (Table 3) | https://github.com/Nokia-Bell-Labs/papagei-foundation-model, weights from https://zenodo.org/records/13983110 | `slurm/papagei_setup.sbatch` clones it into `ext/papagei-foundation-model` and downloads `papagei_s.pt`; `scripts/train.py --encoder ... --papagei-repo ... --papagei-weights ...` imports the encoder through `p2a/encoders.py` |

The commands to do the same by hand are under [Run it](#run-it). The data (PulseDB) is not in the
repository either.

## Main findings

Errors are mean absolute errors of mean pressure (MAP) in mmHg, on test patients that no model saw in
training. Each line points to the table that holds the number; the result sections give the differences
with their intervals.

* **The PPG alone** brings the error from 11.3 (no input) to between 9.0 and 9.3. Diffusion, flow matching
  and regression are within 0.2 of each other, and a generator's draws score no better than a regression
  with one fixed error bar (Tables 1 to 3).
* **One earlier reading, given as two numbers,** brings it to 7.9 (M3, Table 3). The model's intervals
  hardly widen when that reading is wrong (Table 4).
* **One general model over ABP, PPG and ECG** predicts ABP from PPG with the same error as the single-task
  model within the interval, and fills a gap in the ABP to 0.5 to 1.5 mmHg when the PPG and the ECG are
  visible (Tables 6 and 9).
* **The same reading given together with the PPG recorded with it** brings the error to 6.0, and three such
  pairs to 5.2 (Table 12).
* **How fast a reading goes stale.** Shown unchanged, a reading that is at least 5 minutes old is off by
  8.2. A model given that reading is off by 6.5, and given the reading with its PPG by 4.5. Showing the
  reading unchanged is only ahead while it is less than about a minute old (Table 14). This holds with a
  second training seed, against a baseline that uses the same inputs without training (the model with the
  pair is 0.7 to 1.9 ahead of it), and with a cuff error of 8 mmHg on the reading (Tables 14 and 18).
* **A generator given the reading with its PPG** has the regression's error within 0.1 mmHg, and its 90%
  interval widens as the reading ages, from 10.5 mmHg at 10 s to 25.2 at 40 minutes. Given another
  patient's reading it narrows instead and covers 47% of true values, unless it was trained with wrong
  readings (81%) (Tables 16 and 17).
* **A regression waveform is too smooth.** It keeps two thirds of the true detail above 5 Hz and has a
  dicrotic notch in 23% of beats, against 60% in the true waveform; single draws of a generator keep both
  (Table 20).
* **On PulseDB's AAMI test,** a test we did not design, the reading with its PPG lowers the systolic error
  from 20.8 (no reading) to 16.5 mmHg, and no model comes close to the device standard (Table 21).
* **Models of other groups.** PPG2ABP, the published architecture trained on our split, is at 9.0, next
  to our PPG-only models. UniCardio with its released weights is at 12.2 on our segments, although through
  the same code it reproduces its paper's waveform error on its authors' data (8.47 against 8.37). The
  model with the reading and its PPG stays ahead of the difference baseline built on either (Tables 23
  to 28).

Open: generation has not lowered the point error anywhere; what it adds is a spread and waveforms with
the detail of real ones. The generators' intervals are too narrow on the AAMI test, no real cuff reading
has been used, and each model of another group was run once, UniCardio only as released.

## Models

Every network maps a 10 s PPG segment (1,250 samples at 125 Hz) to a 10 s ABP waveform. Systolic, diastolic
and mean pressure (SBP, DBP, MAP) are then read from the waveform by one beat-detection routine,
`p2a/checker.py`, which scores the true and the generated waveform in the same way.

| Arm | Option of `scripts/train.py` | What it is |
|---|---|---|
| B0 | none (`evaluate.py --baselines-only`) | reference forecasts without a network: climatology (draws from the training distribution) and persistence (the calibration reading plus draws from the training distribution of within-patient changes) |
| B1 | `--mode reg` | 1D U-Net regression, PPG to ABP |
| M1 | `--mode gen` | the same U-Net as a conditional diffusion model |
| M1 flow matching | `--mode gen --path linear` | flow matching instead of diffusion, everything else identical |
| M2 | `--mode gen --encoder {frozen,lora,full,scratch}` | M1 plus features from PaPaGei, a pretrained PPG model; `scratch` is the same encoder started from random weights, the control for pretraining |
| M3 | `--mode gen --use-cal` | M1 plus the calibration reading; pulse and calibration are dropped independently during training, so each can be switched off or re-weighted when sampling |

### The general model

The second stage keeps the U-Net and the loss and extends them to three signals and to time. The network
is given ABP, PPG and ECG together with a mask that says which samples are visible, and it generates
everything that is hidden. Hiding a whole signal is translation (ABP from PPG, PPG from ABP, and so on);
hiding one stretch of a signal is fill-in. The first-stage task is then one mask among many: PPG visible,
ABP and ECG hidden. Every generator has a regression twin, the same network trained on the same masks
that returns one prediction instead of draws.

| Run | Option of `scripts/train_general.py` | What it is |
|---|---|---|
| `g1` | `--mode gen` | general generator, random masks |
| `g1_twin` | `--mode reg` | its regression twin, same masks |
| `g1_abpw` | `--mode gen --p-hide 0.6 0.25 0.4` | general generator with "ABP from PPG" trained more often |
| `s_ppg` | `--mode gen --fixed-visible ppg --steps 15000 --val-every 1000` | one mask only: PPG visible, ABP and ECG hidden |
| `g1_ft_ppg` | `--mode gen --init runs/g1/best.pt --fixed-visible ppg --steps 5000 --lr 5e-5 --warmup 200 --val-every 500` | `g1` trained further on that one mask |

Settings that define what these runs measure:

* **Training masks.** Each signal of each example is hidden whole with probability 0.4, gets one hidden
  span with probability 0.2 (length log-uniform between 0.25 and 8 s), and is visible otherwise. An example
  with nothing hidden gets one signal hidden. The mask "PPG visible, ABP and ECG hidden" is then 6% of the
  training examples.
* **Loss.** On hidden samples only. Each example counts once, as the mean over its hidden samples.
* **Calibration.** The reading is given in half of the training examples.
* **Checkpoint.** The one with the lowest validation loss over a fixed set of random masks; 60,000 training
  steps by default.
* **No guidance weights.** An input is switched off by hiding it in the mask.

### The reference model

The third stage changes what the earlier reading is. In the first two stages it reaches the network as two
numbers, SBP and DBP. A monitor that takes a cuff reading also has the PPG that was recorded while the
reading was taken. Here every reading is therefore a pair, (PPG at that time, SBP and DBP), called a
reference, and the network can compare the PPG now with the PPG when the pressure was known.

`RefNet` in `p2a/refcal.py` is the first-stage U-Net with two additions:

* **A summary.** Each reference becomes a vector computed from its reading, features of its PPG and features
  of the current PPG. The vectors of the references that are given are averaged and added to the embedding
  that conditions every layer.
* **One attention layer** at the narrowest point of the U-Net, where the current signal can look up positions
  in the reference PPGs. Each position carries that reference's reading.

The references are a set: their order does not matter, and any number from none to K can be given. Runs
without `--mode gen` are regressions that return one prediction per segment; the `_gen` runs are diffusion
models, like M1, that return draws. All train for 15,000 steps except the two `_s45k` runs.

| Run | Options of `scripts/train_ref.py` | What it is |
|---|---|---|
| `r1_num` | `--no-ref-ppg` | the control: one reading as two numbers, which is what M3 gets, in this code and training setup |
| `r1_ppg` | none | one reading together with its PPG |
| `r1_ppg_noattn` | `--no-ref-attn` | the same without the attention layer |
| `r3_num` | `--refs 3 --no-ref-ppg` | up to three readings as numbers |
| `r3_ppg` | `--refs 3` | up to three readings with their PPGs |
| `r1_ppg_robust` | `--p-wrong 0.15 --cal-noise 5` | `r1_ppg` trained with readings that can be wrong: 15% come from another patient and all carry an error of 5 mmHg SD |
| `p1_num` | `--pair past --ref-age --no-ref-ppg` | one reading from the past of the target, and the model is told its age |
| `p1_num_noage` | `--pair past --no-ref-ppg` | the same, not told the age |
| `p1_ppg` | `--pair past --ref-age` | one past reading with its PPG, told the age |
| `p3_num` | `--pair past --ref-age --refs 3 --no-ref-ppg` | up to three past readings as numbers, told their ages |
| `p3_ppg` | `--pair past --ref-age --refs 3` | up to three past readings with their PPGs, told their ages |
| `p1_num_seed1`, `p1_ppg_seed1` | the options of `p1_num` and `p1_ppg`, `--seed 1` | the same two runs with another training seed |
| `p1_ppg_robust` | `--pair past --ref-age --p-wrong 0.15 --cal-noise 5` | `p1_ppg` trained with readings that can be wrong, as `r1_ppg_robust` |
| `p1_ppg_gen` | `--pair past --ref-age --mode gen` | `p1_ppg` as a generator |
| `p1_ppg_gen_robust` | `--pair past --ref-age --mode gen --p-wrong 0.15 --cal-noise 5` | the generator trained with readings that can be wrong |
| `p1_ppg_gen_s45k`, `p1_ppg_gen_robust_s45k` | the same two with `--steps 45000 --val-every 3000` | three times the training |

The **difference baseline** (`scripts/diff_baseline.py`) needs no training: it predicts the reading plus
the change of a PPG-only model's prediction, reading + f(PPG now) - f(PPG at the reading), with f the
first-round B1 of Table 1. It gets the same inputs as `r1_ppg` and `p1_ppg`.

Settings that define what these runs measure:

* **What a "reading" is.** The SBP and DBP of the reference segment, taken from that segment's arterial
  line, as in the first stage. It stands in for a cuff reading; a real cuff has its own error, which
  `--cal-noise` imitates with Gaussian noise.
* **Which references.** The `r` runs use another segment of the same patient chosen at random, as the
  first stage does, so a reference can come from before or after the target and from anywhere in the
  recording. The `p` runs use earlier segments only, with ages drawn log-uniformly between 1 and 360
  segments (10 s to at least 1 h).
* **Recording order.** PulseDB stores the segments of a patient in shuffled order.
  `scripts/add_segment_order.py` reads every segment's position in its recording from PulseDB's Info files
  and writes it next to the data, after checking the row count, the patient and the SBP and DBP labels of
  every row. One position is one kept 10 s segment. PulseDB removed bad segments, so an age in minutes is
  a lower bound.
* **Training.** 30% of the examples get no reference. The others get the first n of their K references,
  n uniform from 1 to K, and in 20% of those the readings come without their PPG. One set of weights can
  therefore be tested with pairs, with readings alone and with nothing.
* **Age input** (`--ref-age`). Two numbers per reference: the age on a log scale, and its sign.
* **Reference encoder.** The current PPG and the reference PPGs go through the same small convolutional
  encoder, trained from scratch. `r1_ppg` has 10.2M parameters, the readings-only control `r1_num` 9.4M.
* **Checkpoint.** The one with the lowest validation MAP error when all references are given (for the
  generators, the lowest MAP CRPS of 19 draws), checked every 1,000 steps (3,000 for the `_s45k` runs). For
  the `p` runs the validation reading is 30 segments old (at least 5 minutes). The `_s45k` runs kept steps
  36,000 and 33,000.

## Results

Data: the VitalDB part of PulseDB. Training uses 442,080 segments from 1,228 patients and validation
23,400 segments from 65 further patients. The test set has 57,600 segments from 144 patients, none of
whom appear in training or validation. Each evaluation below scores a fixed random subset of the test
set. All errors are in mmHg. The section "How to read the numbers" explains the columns.

Every table is the output of `python scripts/results_table.py`, which reads the metric files in
`results/` and needs neither data nor a GPU.

**Table 1. First round: 20,000 test segments, 39 draws per segment, 50 sampling steps**

| Arm | Given | SBP MAE | DBP MAE | MAP MAE | MAP CRPS | MAP 90% coverage | Hypotension AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| B0 climatology | nothing | 15.05 | 9.44 | 11.32 | 7.99 | 0.904 | 0.500 |
| B0 persistence | calibration | 15.77 | 8.30 | 11.32 | 8.26 | 0.895 | 0.757 |
| B1 regression | pulse | 12.75 | 7.91 | 9.04 | – | – | 0.826 |
| M1 diffusion | pulse | 12.75 | 8.00 | 9.19 | 6.45 | 0.854 | 0.812 |
| M3 diffusion | pulse + calibration | 11.38 | 6.30 | 7.77 | 5.48 | 0.855 | 0.879 |

**Table 2. The same 20,000 segments, MAP, read again from the saved draws (144 patients)**

| Arm | MAE | CRPS, point + fixed bar | CRPS, own draws | Pulse-following | Calibration-following | Between-patient R2 |
|---|---:|---:|---:|---:|---:|---:|
| B1 regression | 9.04 | 6.46 | – | 0.47 | 0.00 | 0.17 |
| M1 diffusion | 9.19 | 6.53 | 6.45 | 0.36 | 0.00 | 0.17 |
| M3 diffusion | 7.77 | 5.57 | 5.48 | 0.43 | 0.27 | 0.59 |

Differences with 95% intervals from a bootstrap over patients:

    MAE   M1 - B1                               +0.14  [-0.13, +0.42]
    MAE   M3 - B1                               -1.28  [-1.70, -0.84]
    MAE   M3 - (B1 + calibration, linear)       -0.58  [-0.80, -0.34]
    CRPS  M1 own draws - (B1 + fixed bar)       -0.02  [-0.21, +0.18]
    CRPS  M3 own draws - (B1 + fixed bar)       -0.98  [-1.27, -0.69]

**Table 3. Second round, 15,000 training steps: 7,200 test segments, 19 draws, 50 sampling steps**

| Arm | Seed | SBP MAE | DBP MAE | MAP MAE | MAP CRPS | MAP 90% coverage |
|---|---:|---:|---:|---:|---:|---:|
| B1 regression | 0 | 13.25 | 8.11 | 9.24 | – | – |
| M1 diffusion | 0 | 12.79 | 8.14 | 9.30 | 6.46 | 0.860 |
| M1 diffusion | 1 | 12.66 | 8.11 | 9.24 | 6.44 | 0.859 |
| M1 flow matching | 0 | 12.49 | 7.99 | 9.13 | 6.35 | 0.863 |
| M1 flow matching | 1 | 12.60 | 8.10 | 9.22 | 6.40 | 0.871 |
| M2 PaPaGei, frozen | 0 | 12.78 | 8.13 | 9.31 | 6.48 | 0.858 |
| M2 PaPaGei, LoRA | 0 | 12.50 | 7.97 | 9.11 | 6.35 | 0.857 |
| M2 PaPaGei, LoRA | 1 | 12.49 | 8.02 | 9.14 | 6.37 | 0.862 |
| M2 PaPaGei, fully fine-tuned | 0 | 12.73 | 8.14 | 9.30 | 6.47 | 0.861 |
| M2 same encoder, random start | 0 | 12.83 | 8.25 | 9.46 | 6.63 | 0.848 |
| M3 diffusion + calibration | 0 | 11.53 | 6.38 | 7.87 | 5.49 | 0.870 |

Each arm against M1 on the same segments, with intervals, is in `results/comparisons/`.

**Table 4. M3 (first-round checkpoint) when its inputs are removed, corrupted or wrong, MAP**

| Test | Segments | MAE | CRPS | 90% coverage | 90% interval width |
|---|---:|---:|---:|---:|---:|
| as trained | 20,000 | 7.77 | 5.48 | 0.855 | 29.2 |
| stale calibration (`--cal far`) | 20,000 | 12.55 | 9.16 | 0.682 | 32.7 |
| another patient's calibration (`--cal other`) | 20,000 | 9.94 | 7.21 | 0.753 | 29.4 |
| noisy pulse (`--ppg noise:0.5`) | 20,000 | 10.58 | 7.30 | 0.865 | 42.8 |
| no calibration (`--cal none`) | 7,200 | 9.08 | 6.35 | 0.849 | 34.7 |
| pulse switched off (`--w-ppg 0`) | 7,200 | 9.75 | 6.81 | 0.869 | 40.3 |
| pulse weight doubled (`--w-ppg 2`) | 7,200 | 9.57 | 7.10 | 0.696 | 25.0 |

**Table 5. M3 with 25 and 100 sampling steps instead of 50, MAP**

| Sampling steps | Segments | MAE | CRPS | 90% coverage | 90% interval width |
|---:|---:|---:|---:|---:|---:|
| 25 | 7,200 | 7.76 | 5.50 | 0.817 | 27.5 |
| 100 | 7,200 | 7.79 | 5.42 | 0.881 | 32.8 |

### What the numbers show

* **The pulse alone says little about a patient's pressure level.** B1 and M1 lower the MAP error from
  11.3 (climatology) to about 9.1, and they explain 17% of the differences between patients (Table 2).
* **One calibration reading helps more than any change to the generator.** M3 is 1.28 mmHg better than B1
  on MAP and explains 59% of the differences between patients. It is also 0.58 better than a linear
  combination of B1 and the calibration reading.
* **Without calibration, generation has not beaten regression.** M1 and B1 have the same point error
  within the interval, and M1's own draws score no better than B1 with one fixed error bar
  (CRPS difference -0.02, interval -0.21 to +0.18).
* **The intervals are too narrow.** A nominal 90% interval covers 85 to 87% of the true values. Part of
  this is the sampler: coverage is 0.817, 0.856 and 0.881 with 25, 50 and 100 sampling steps, while the
  error does not change (Table 5; the 50-step value on those segments is in
  `results/comparisons/sampling_steps.txt`).
* **PaPaGei helps only with LoRA, and only a little.** LoRA minus M1 on the MAP error is
  -0.194 [-0.314, -0.073] on seed 0 and -0.099 [-0.169, -0.015] on seed 1. Frozen and fully fine-tuned
  encoders do not differ from M1 (+0.011 and +0.003, both intervals include zero), and the same encoder
  started from random weights is worse, +0.156 [+0.005, +0.311].
* **Flow matching against diffusion is undecided.** Flow matching minus M1 on the MAP error is
  -0.174 [-0.321, -0.035] on seed 0 and -0.021 [-0.060, +0.021] on seed 1.
* **M3 does not signal a wrong calibration, but it does signal a noisy pulse** (Table 4). With a stale
  calibration the error rises to 12.55 and coverage falls to 0.68, while the interval is hardly wider
  (29.2 to 32.7). With noise on the pulse the interval widens from 29.2 to 42.8 and coverage holds.
* **Doubling the pulse weight is not a fix.** It narrows the interval to 25.0 and coverage falls to 0.70.
  Guidance weights other than 1 do not sample a posterior.

### Limits

* One dataset, one hospital's surgical patients, 10 s segments. The MIMIC-III part of PulseDB is not run.
* The calibration is the SBP and DBP of another segment of the same patient, taken from the arterial line.
  It stands in for an earlier cuff reading. The segments carry no timestamps, so "earlier" is not enforced
  in the first two stages; the third stage recovers the recording order and enforces it.
* One training seed for most arms and two for three of them. Intervals reflect the choice of test
  patients, not run-to-run variation, and are not corrected for the number of comparisons.
* The fixed error bar and the linear reference in Table 2 are fitted on half of the test patients and
  scored on the other half.
* Training settings are first guesses and are not tuned. In the first round every arm reached its best
  validation score within 30,000 of 100,000 steps and got worse afterwards; the reported checkpoint is the
  one with the lowest validation MAP CRPS. The second round uses a shorter schedule, which also shortens
  the learning-rate decay, so compare arms within a round.

## Results: the general model

Data: the same VitalDB files converted again with the ECG. `scripts/compare_roots.py` confirmed that the
patients, the PPG and the ABP equal the first-stage data, and no ECG segment was flat or held missing
values. Every evaluation uses the 7,200 test segments of Table 3, checked to be the same segments, with
19 draws and 50 sampling steps. Tables 6 to 11 are also printed by `python scripts/results_table.py`.

**Table 6. General model, ABP from PPG: 7,200 test segments, 19 draws, 50 sampling steps**

| Model | Seed | SBP MAE | DBP MAE | MAP MAE | MAP CRPS | MAP 90% coverage |
|---|---:|---:|---:|---:|---:|---:|
| g1, general generator | 0 | 12.93 | 8.06 | 9.30 | 6.49 | 0.848 |
| g1, general generator | 1 | 12.92 | 8.11 | 9.36 | 6.52 | 0.848 |
| g1_abpw, ABP from PPG trained more often | 0 | 12.51 | 7.89 | 9.05 | 6.33 | 0.839 |
| g1_abpw, ABP from PPG trained more often | 1 | 12.82 | 8.08 | 9.32 | 6.53 | 0.833 |
| s_ppg, one mask only (PPG visible) | 0 | 12.76 | 8.11 | 9.31 | 6.48 | 0.849 |
| g1_ft_ppg, g1 fine-tuned on that mask | 0 | 12.79 | 8.07 | 9.28 | 6.46 | 0.850 |
| g1_twin, regression twin of g1 | 0 | 12.94 | 7.96 | 9.10 | – | – |
| M1, single-task diffusion (Table 3) | 0 | 12.79 | 8.14 | 9.30 | 6.46 | 0.860 |
| M1, single-task diffusion (Table 3) | 1 | 12.66 | 8.11 | 9.24 | 6.44 | 0.859 |

**Table 7. Signal grid, ABP generated from other signals: `g1` and its regression twin**

| Visible | Calibration | g1 SBP MAE | g1 DBP MAE | g1 MAP MAE | g1 MAP CRPS | g1 MAP 90% coverage | twin SBP MAE | twin DBP MAE | twin MAP MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PPG | no | 12.93 | 8.06 | 9.30 | 6.49 | 0.848 | 12.94 | 7.96 | 9.10 |
| PPG | yes | 11.79 | 6.47 | 8.01 | 5.60 | 0.862 | 11.83 | 6.23 | 7.74 |
| ECG | no | 14.42 | 9.09 | 10.86 | 7.64 | 0.837 | 14.48 | 8.83 | 10.49 |
| ECG | yes | 13.13 | 7.26 | 9.39 | 6.59 | 0.849 | 13.25 | 6.99 | 9.06 |
| PPG + ECG | no | 12.15 | 7.99 | 9.07 | 6.41 | 0.820 | 12.47 | 7.85 | 8.98 |
| PPG + ECG | yes | 11.21 | 6.44 | 7.82 | 5.48 | 0.849 | 11.44 | 6.26 | 7.73 |

**Table 8. Signal grid, PPG and ECG generated from other signals (pointwise scores in units of each segment's SD)**

| Target | Visible | g1 CRPS | g1 error of mean | twin error |
|---|---|---:|---:|---:|
| PPG | ABP | 0.149 | 0.211 | 0.210 |
| PPG | ECG | 0.187 | 0.266 | 0.265 |
| PPG | ABP + ECG | 0.149 | 0.211 | 0.209 |
| ECG | PPG | 0.338 | 0.495 | 0.467 |
| ECG | ABP | 0.298 | 0.425 | 0.411 |
| ECG | PPG + ABP | 0.299 | 0.425 | 0.412 |

**Table 9. Filling a gap in the ABP: error on the hidden span (mmHg)**

| Gap | g1 alone, CRPS | g1 alone, error of mean | g1 others, CRPS | g1 others, error of mean | twin alone | twin others | twin at step 60,000, alone | twin at step 60,000, others | copy | line |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 s | 0.53 | 0.77 | 0.35 | 0.50 | 2.17 | 1.35 | 1.48 | 0.76 | 2.21 | 7.39 |
| 1 s | 0.94 | 1.39 | 0.49 | 0.70 | 2.90 | 1.51 | 2.05 | 0.98 | 2.47 | 17.08 |
| 2 s | 1.47 | 2.30 | 0.63 | 0.91 | 4.67 | 1.60 | 2.83 | 1.18 | 3.12 | 17.11 |
| 4 s | 3.73 | 6.60 | 0.71 | 1.03 | 9.07 | 1.64 | 6.80 | 1.27 | 3.88 | 17.12 |
| 8 s | 7.43 | 11.71 | 1.01 | 1.47 | 11.83 | 2.31 | 10.59 | 1.71 | 14.57 | 17.23 |

In Table 9, "alone" means nothing but the rest of the ABP is visible and "others" means the PPG and the
ECG are visible as well. "Copy" repeats the neighbouring beat and "line" draws a straight line across the
gap; neither uses a model. Tables 10 and 11, the same for gaps in the PPG and in the ECG, show the same
pattern and are printed by the script.

### What the numbers show

Differences are on the same test segments with 95% intervals from a bootstrap over patients; the full
output is in `results/comparisons/general_*.txt`.

* **One general model costs nothing measurable on MAP for ABP from PPG.** `g1` minus M1 on the MAP error
  is -0.004 [-0.164, +0.172] and +0.053 [-0.095, +0.208] against the two M1 seeds, and for the second seed
  of `g1` +0.054 [-0.121, +0.230] and +0.111 [-0.032, +0.260]. The single-mask model `s_ppg` minus `g1` is
  +0.017 [-0.107, +0.150]. Two smaller differences do repeat: the systolic error is higher than that of M1
  seed 1 (+0.269 [+0.075, +0.468] and +0.253 [+0.049, +0.451] for the two seeds of `g1`), and coverage is
  about 0.01 lower than M1's.
* **Training "ABP from PPG" more often did not reproducibly help.** `g1_abpw` minus `g1` is
  -0.249 [-0.416, -0.080] on seed 0 and -0.037 [-0.140, +0.067] on seed 1, and the second seed of `g1_abpw`
  is 0.271 [0.129, 0.423] higher than its first. The seed-0 run was the unusual one.
* **Training `g1` further on the single task changed nothing measurable:** -0.020 [-0.128, +0.086].
* **Generation against regression, as in the first stage.** The point error of `g1` is above its twin's,
  +0.20 [+0.06, +0.33] and +0.25 [+0.13, +0.38] for the two seeds, and its own draws score level with the
  twin plus one fixed error bar (CRPS +0.02 [-0.12, +0.17] and +0.06 [-0.08, +0.20]).
* **The ECG alone says less about blood pressure than the PPG alone** (MAP error +1.568 [+0.777, +2.359]),
  and adding it to the PPG is not established (-0.231 [-0.600, +0.154], with coverage 0.027 lower).
* **With a calibration reading** the general model from the PPG is slightly behind M3
  (+0.138 [+0.023, +0.256]) and level with it once the ECG is added (-0.054 [-0.326, +0.225]).
* **Gaps are where the other signals matter most.** With PPG and ECG visible, `g1` fills a gap in the ABP
  to 0.5 to 1.5 mmHg at every length. Alone, its draws score below the copy filler at 0.25, 1, 2 and 8 s
  (CRPS minus copy error -1.685 [-1.922, -1.518] at 0.25 s) and level with it at 4 s
  (-0.147 [-0.406, +0.067]). At 4 s the mean of the draws is behind copy by 2.72 [2.48, 2.98]: with a long
  gap and no other signal the beat positions are uncertain, and averaging the draws blurs them.
* **How the twin does on gaps depends on its checkpoint.** The checkpoint rule kept the twin at step 6,000.
  At step 60,000 it is better in every gap cell (Table 9) and not distinguishable on ABP from PPG
  (MAP error +0.169 [-0.115, +0.440]). Against the twin at step 60,000, the mean of `g1`'s draws is ahead
  by about 0.25 mmHg when the other signals are visible (-0.257 [-0.275, -0.242] at 0.25 s,
  -0.243 [-0.264, -0.222] at 8 s) and behind by 1.13 [1.07, 1.20] at 8 s alone.

### Limits

* Two training seeds for `g1` and `g1_abpw`, one for the other runs. The `g1_abpw` result shows that a
  difference of 0.25 mmHg between two runs can be run-to-run variation even when its interval excludes
  zero: the interval covers the choice of test patients, not the training seed.
* `g1`, `g1_twin` and `g1_abpw` trained for 60,000 steps, `s_ppg` and the M1 runs for 15,000.
* `s_ppg` is not M1 trained again: with only the PPG visible it also generates the ECG, which is half of its
  loss, and like every general-model run it is given the calibration reading in half of its training
  examples.
* The checkpoint rule looks at all masks together. For the twin it picked a checkpoint that is far from
  its best on gaps; no gap score is tracked during training.
* Scores for generated PPG and ECG are pointwise, so a beat drawn slightly early or late is penalised
  twice. There is no beat-timing score yet.
* The fixed error bar is fitted on half of the test patients and scored on the other half.

## Results: a reading together with its PPG

Data: the first-stage data, plus the recording order written by `scripts/add_segment_order.py`. Every model
here returns one prediction per segment, so the tables give point errors only. Tables 12 to 15 are printed
by `python scripts/results_table.py`. There are two kinds of evaluation:

* **A same-patient reading, as in the first stage** (Tables 12 and 13, the `r` runs). The 7,200 test
  segments of Table 3. The first reading of every segment is the reading M3 was given, so these rows compare
  directly with M3 and with the general model.
* **Readings from the past, by age** (Tables 14 and 15). For each of those segments the newest reading is
  the segment recorded about G positions earlier in the same recording, for G from 1 to 240 (10 s to at
  least 40 minutes). Only segments that have such a reading are scored, and at one age every model is
  scored on the same segments. A three-reading model gets one reading every G positions.

**Table 12. A reading together with its PPG: the 7,200 test segments and readings of Table 3, one prediction per segment**

| Model | Given | SBP MAE | DBP MAE | MAP MAE | Hypotension AUROC |
|---|---|---:|---:|---:|---:|
| hold, no model | the reading, shown unchanged | 15.49 | 8.12 | 11.12 | 0.771 |
| difference baseline, B1, no training | 1 reading with its PPG | 11.46 | 6.34 | 7.76 | 0.890 |
| M3, diffusion (Table 3) | 1 reading | 11.53 | 6.38 | 7.87 | 0.874 |
| g1_twin, regression (Table 7) | 1 reading | 11.83 | 6.23 | 7.74 | 0.888 |
| `r1_num` | 1 reading | 11.97 | 6.34 | 7.80 | 0.889 |
| `r1_ppg` | 1 reading with its PPG | 9.11 | 4.98 | 5.99 | 0.939 |
| `r1_ppg` | 1 reading alone | 11.68 | 6.22 | 7.71 | 0.889 |
| `r1_ppg` | no reading | 12.70 | 7.86 | 8.99 | 0.828 |
| `r1_ppg_noattn` | 1 reading with its PPG | 9.24 | 5.01 | 6.05 | 0.936 |
| `r1_ppg_robust` | 1 reading with its PPG | 9.41 | 5.54 | 6.40 | 0.922 |
| `r3_num` | 1 reading | 12.03 | 6.35 | 7.80 | 0.887 |
| `r3_num` | 2 readings | 11.52 | 5.97 | 7.46 | 0.897 |
| `r3_num` | 3 readings | 11.31 | 5.81 | 7.29 | 0.901 |
| `r3_ppg` | 1 reading with its PPG | 9.00 | 4.92 | 5.96 | 0.940 |
| `r3_ppg` | 2 readings with their PPGs | 8.36 | 4.50 | 5.48 | 0.949 |
| `r3_ppg` | 3 readings with their PPGs | 8.00 | 4.31 | 5.23 | 0.955 |
| `r3_ppg` | 3 readings alone | 10.99 | 5.77 | 7.23 | 0.901 |

**Table 13. The same models when the reading should not be trusted, each given all of its references: MAP MAE**

| Model | as trained | no reading (`--cal none`) | another patient's (`--cal other`) | most different of the same patient (`--cal far`) | 8 mmHg error (`--cal-noise 8`) |
|---|---:|---:|---:|---:|---:|
| `r1_num` | 7.80 | 9.21 | 10.37 | 13.71 | 8.58 |
| `r1_ppg` | 5.99 | 8.99 | 11.35 | 9.39 | 7.39 |
| `r1_ppg_noattn` | 6.05 | 8.99 | 11.39 | 9.59 | 7.41 |
| `r1_ppg_robust` | 6.40 | 9.03 | 9.78 | 9.16 | 7.04 |
| `r3_num` | 7.29 | 9.25 | 10.48 | 14.50 | 7.64 |
| `r3_ppg` | 5.23 | 9.04 | 11.72 | 9.34 | 5.99 |

**Table 14. How fast a reading goes stale: MAP MAE by the age of the newest reading, readings from the past only**

| Age of the newest reading, at least | 10 s | 30 s | 1 min | 2.5 min | 5 min | 10 min | 20 min | 40 min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| segments scored | 5,509 | 6,158 | 6,163 | 6,884 | 6,946 | 6,762 | 6,299 | 5,366 |
| hold: the reading shown unchanged, no model | 1.72 | 2.59 | 3.71 | 6.05 | 8.19 | 9.89 | 10.88 | 11.87 |
| no reading (`p1_ppg` given none) | 9.22 | 9.14 | 9.07 | 9.03 | 9.00 | 8.99 | 8.98 | 8.80 |
| `r1_num`: reading | 5.93 | 5.99 | 6.12 | 6.54 | 7.01 | 7.48 | 7.66 | 8.05 |
| `r1_ppg`: reading with its PPG | 3.73 | 3.89 | 4.07 | 4.50 | 4.89 | 5.35 | 5.80 | 6.40 |
| `p1_num_noage`: reading, age not given | 3.56 | 3.90 | 4.38 | 5.45 | 6.53 | 7.37 | 7.78 | 8.38 |
| `p1_num`: reading | 2.08 | 2.78 | 3.66 | 5.28 | 6.50 | 7.30 | 7.57 | 7.97 |
| `p1_ppg`: reading with its PPG | 1.89 | 2.31 | 2.86 | 3.80 | 4.52 | 5.15 | 5.76 | 6.40 |
| `p3_num`: newest reading alone | 2.01 | 2.70 | 3.59 | 5.23 | 6.44 | 7.24 | 7.48 | 7.90 |
| `p3_num`: three readings | 2.21 | 3.09 | 4.13 | 5.51 | 6.42 | 6.97 | 7.44 | 8.01 |
| `p3_ppg`: newest pair alone | 1.81 | 2.26 | 2.81 | 3.79 | 4.52 | 5.11 | 5.77 | 6.55 |
| `p3_ppg`: three pairs | 1.80 | 2.23 | 2.79 | 3.74 | 4.45 | 5.06 | 5.84 | 6.60 |
| `p1_num`, second seed | 2.09 | 2.80 | 3.67 | 5.29 | 6.50 | 7.28 | 7.57 | 7.94 |
| `p1_ppg`, second seed | 1.87 | 2.33 | 2.86 | 3.80 | 4.50 | 5.13 | 5.70 | 6.35 |
| `p1_ppg_robust`: trained with wrong and noisy readings | 2.64 | 3.01 | 3.48 | 4.41 | 5.14 | 5.75 | 6.30 | 6.81 |
| difference baseline: reading + B1(PPG now) - B1(PPG at the reading) | 2.63 | 3.13 | 3.66 | 4.79 | 5.82 | 6.87 | 7.50 | 8.28 |

Table 15, the same for SBP, is printed by the script. In Table 14 the `r` runs were trained on readings from
anywhere in the recording and are not told the age; the `p` runs were trained on past readings. The last
four rows are discussed in the next section.

### What the numbers show

Differences are on the same test segments with 95% intervals from a bootstrap over patients, on the MAP
error unless stated; the full output is in `results/comparisons/refcal_same_patient.txt` (Tables 12 and 13)
and `refcal_staleness.txt` (Tables 14 and 15).

* **The readings-only control is where the earlier models are.** `r1_num` minus M3 is
  -0.066 [-0.164, +0.040], and minus the general model's twin given a reading +0.063 [-0.015, +0.139]. Its
  systolic error is above M3's by 0.443 [0.127, 0.804].
* **Giving the reading together with its PPG lowers the MAP error by 1.8 mmHg.** `r1_ppg` minus `r1_num` is
  -1.812 [-2.140, -1.496] on MAP, -2.865 [-3.323, -2.413] on SBP and -1.355 [-1.613, -1.088] on DBP. The
  same weights given the reading without its PPG are at the control, -0.093 [-0.219, +0.035], so the
  difference needs the reference PPG at test time. With three readings, `r3_ppg` minus `r3_num` is
  -2.057 [-2.394, -1.747].
* **The model with the pair knows the patient's level better and follows changes more.** The share of the
  differences between patients that the predictions capture rises from 0.63 (`r1_num`) to 0.89 (`r1_ppg`)
  and 0.93 (`r3_ppg`). Within a patient, pulse-following rises from 0.37 to 0.63 and
  calibration-following falls from 0.31 to 0.15.
* **The attention layer adds little.** Without it the error is higher by 0.060 [0.008, 0.111] on MAP and
  0.132 [0.052, 0.205] on SBP.
* **More readings help, with or without their PPGs.** `r3_ppg` given three, two and one pairs, minus
  `r1_ppg`: -0.761 [-0.861, -0.654], -0.510 [-0.600, -0.414], -0.029 [-0.093, +0.041]. `r3_num` given
  three, two and one readings, minus `r1_num`: -0.515 [-0.610, -0.419], -0.346 [-0.430, -0.262],
  -0.004 [-0.091, +0.084].
* **A wrong reading costs the pair model more when it comes from another patient, and less when it is the
  same patient's most different reading** (Table 13). Another patient's reading, against no reading at all:
  +1.160 [+0.964, +1.366] for `r1_num` and +2.361 [+2.046, +2.689] for `r1_ppg`. The most different reading
  of the same patient, against the usual one: +5.905 [+5.303, +6.465] and +3.402 [+2.820, +3.940]. An error
  of 8 mmHg on the reading: +0.773 [+0.656, +0.890] and +1.396 [+1.263, +1.524].
* **Training with wrong readings buys robustness at a price.** `r1_ppg_robust` minus `r1_ppg`:
  +0.409 [+0.219, +0.606] with a correct reading, -1.570 [-1.764, -1.362] with another patient's,
  -0.344 [-0.538, -0.150] with the 8 mmHg error, -0.233 [-0.528, +0.073] with the most different reading.
  Another patient's reading still leaves it 0.751 [0.587, 0.922] above its own error without a reading.
* **An unchanged reading goes stale within minutes** (Table 14). Its error is 1.72 after 10 s, 8.19 after
  5 minutes and 11.87 after 40 minutes. The current PPG alone gives about 9.0 at every age.
* **A model given the reading overtakes the unchanged reading within about a minute.** `p1_num` minus hold
  is +0.37 [+0.27, +0.46] at 10 s, -0.05 [-0.17, +0.07] at 1 minute and -1.68 [-2.05, -1.32] at 5 minutes.
  `p1_ppg` minus hold is +0.17 [+0.07, +0.27] at 10 s, -0.28 [-0.42, -0.15] at 30 s,
  -3.66 [-4.16, -3.23] at 5 minutes and -5.47 [-6.24, -4.67] at 40 minutes. Systolic pressure shows the
  same pattern: at 5 minutes hold is at 11.23, `p1_num` at 9.90 and `p1_ppg` at 6.89 (Table 15).
* **The reference PPG matters more as the reading ages.** `p1_ppg` minus `p1_num` is -0.19 [-0.26, -0.12]
  at 10 s, -0.79 [-0.91, -0.69] at 1 minute, -1.98 [-2.21, -1.75] at 5 minutes, -2.15 [-2.43, -1.89] at
  10 minutes and -1.57 [-1.98, -1.14] at 40 minutes.
* **Telling the model how old the reading is matters while the reading is fresh.** `p1_num_noage` minus
  `p1_num` is +1.48 [+1.16, +1.84] at 10 s, +0.72 [+0.49, +0.98] at 1 minute and +0.03 [-0.07, +0.14] at
  5 minutes.
* **So does training on past readings.** `p1_ppg` minus `r1_ppg` is -1.84 [-2.08, -1.61] at 10 s,
  -0.37 [-0.47, -0.27] at 5 minutes and 0.00 [-0.11, +0.11] at 40 minutes. The two runs differ in the
  training references and in the age input, so this does not separate the two.
* **Older readings add little once the newest pair is given.** `p3_ppg` given three pairs, minus the same
  weights given the newest pair alone, lies between -0.07 [-0.13, -0.02] (5 minutes) and
  +0.06 [-0.05, +0.18] (20 minutes) at every age. With readings alone (`p3_num`) three are behind the newest
  one while it is fresh, +0.54 [+0.46, +0.63] at 1 minute, and ahead at 10 minutes, -0.27 [-0.38, -0.18].
  In Table 12 the extra readings come from anywhere in the recording, not from further back in time, which
  may be why they help more there.

### Limits

* One training seed per run, except `p1_num` and `p1_ppg`, whose second seeds are in the next section. The
  general-model section shows that 0.25 mmHg between two runs can be run-to-run variation; the 0.06 of the
  attention layer and the differences under 0.1 among the three-reading rows of Table 14 are below that.
* The "reading" is the arterial line's own SBP and DBP for the reference segment, and the reference PPG
  comes from the same sensor in the same recording. A cuff has its own error, which is imitated only by the
  Gaussian noise of Table 13.
* Ages are lower bounds: one position is one kept 10 s segment, and the segments PulseDB removed are not
  counted. The scored segments also differ between the columns of Table 14, so compare within a column.
* Regression only in this section. The generators, which show through their spread how far to trust a
  reading, are in the next section.
* In Tables 12 and 13 the reading can come from after the target and from anywhere in the recording.
  Tables 14 and 15 are the setting a monitor would be in.
* `--cal far` picks the reading by the true pressure of the target, so it is a worst case, not something a
  monitor would meet at that rate.
* Three of the five readings-only runs had their lowest validation error at the first or second check
  (step 1,000 for `r1_num` and `r3_num`, 2,000 for `p1_num`), so their best point may lie before the first
  check. The runs with reference PPGs kept steps between 4,000 and 10,000.

## Results: generation, cuff error, waveform shape and an outside test

Same data and test segments as the previous section, five more questions. Does a generator given a past
reading with its PPG say how far to trust it (Tables 16 and 17)? Does the by-age result hold when the
reading has the error of a cuff (Tables 18 and 19)? Does the model with the pair beat the difference
baseline, which uses the same inputs and no training (rows in Tables 12, 14, 15 and 18)? What does the
waveform look like beyond SBP, DBP and MAP (Table 20)? And how do the models do on a test set we did not
design (Tables 21 and 22)? The second training seeds of `p1_num` and `p1_ppg` are rows of Tables 14 and 15.
All tables are printed by `python scripts/results_table.py`.

**Table 16. Generating the pressure from a past reading with its PPG: MAP by the age of the newest reading, 19 draws, 50 sampling steps (mmHg)**

| Model | Score | 10 s | 1 min | 5 min | 10 min | 40 min |
|---|---|---:|---:|---:|---:|---:|
| segments scored |  | 5,509 | 6,163 | 6,946 | 6,762 | 5,366 |
| hold, no model | MAE | 1.72 | 3.71 | 8.19 | 9.89 | 11.87 |
| `p1_ppg`, regression (Table 14) | MAE | 1.89 | 2.86 | 4.52 | 5.15 | 6.40 |
| `p1_ppg_gen_s45k` | MAE of the mean of the draws | 1.97 | 2.97 | 4.62 | 5.25 | 6.41 |
|  | CRPS | 1.37 | 2.09 | 3.24 | 3.70 | 4.54 |
|  | 90% coverage | 0.921 | 0.887 | 0.873 | 0.864 | 0.845 |
|  | 90% interval width | 10.5 | 13.8 | 19.9 | 22.0 | 25.2 |
| `p1_ppg_gen_robust_s45k` | MAE of the mean of the draws | 2.79 | 3.61 | 5.20 | 5.78 | 6.86 |
|  | CRPS | 1.93 | 2.51 | 3.60 | 4.02 | 4.79 |
|  | 90% coverage | 0.958 | 0.931 | 0.901 | 0.885 | 0.867 |
|  | 90% interval width | 17.4 | 19.6 | 24.1 | 25.8 | 28.4 |
| `p1_ppg_gen`, 15,000 steps | MAE of the mean of the draws | 2.05 | 3.04 | 4.78 | 5.41 | 6.55 |
|  | CRPS | 1.44 | 2.16 | 3.37 | 3.82 | 4.65 |
|  | 90% coverage | 0.933 | 0.885 | 0.875 | 0.878 | 0.854 |
|  | 90% interval width | 10.8 | 13.5 | 20.5 | 23.2 | 26.6 |
| `p1_ppg_gen_robust`, 15,000 steps | MAE of the mean of the draws | 2.91 | 3.71 | 5.36 | 6.03 | 7.02 |
|  | CRPS | 2.04 | 2.60 | 3.73 | 4.18 | 4.90 |
|  | 90% coverage | 0.968 | 0.941 | 0.907 | 0.890 | 0.880 |
|  | 90% interval width | 19.5 | 21.2 | 25.2 | 27.0 | 30.2 |

**Table 17. The generators when the reading is wrong, noisy or missing: MAP error of the mean of the draws, 90% coverage and interval width (mmHg; – = not evaluated)**

| Reading | 45k MAE | 45k coverage | 45k width | robust 45k MAE | robust 45k coverage | robust 45k width | 15k MAE | 15k coverage | 15k width | robust 15k MAE | robust 15k coverage | robust 15k width |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| same-patient reading of Table 12 (`--cal fixed`) | 7.58 | 0.802 | 26.0 | 7.05 | 0.859 | 28.2 | 7.88 | 0.814 | 27.7 | 7.46 | 0.865 | 30.0 |
| most different reading of the same patient (`--cal far`) | – | – | – | – | – | – | 9.67 | 0.785 | 31.6 | 9.46 | 0.829 | 33.9 |
| another patient's reading (`--cal other`) | 12.73 | 0.472 | 21.1 | 9.56 | 0.807 | 33.3 | 13.42 | 0.392 | 18.1 | 10.54 | 0.736 | 31.0 |
| reading at least 5 minutes old, as trained | 4.62 | 0.873 | 19.9 | 5.20 | 0.901 | 24.1 | 4.78 | 0.875 | 20.5 | 5.36 | 0.907 | 25.2 |
| the same reading with an error of 8 mmHg | – | – | – | – | – | – | 6.69 | 0.766 | 21.6 | 6.31 | 0.860 | 25.6 |
| the same reading without its PPG | – | – | – | – | – | – | 6.55 | 0.858 | 26.0 | 6.87 | 0.880 | 29.5 |
| no reading | – | – | – | – | – | – | 9.03 | 0.848 | 34.9 | 9.06 | 0.847 | 34.5 |

In Tables 16 and 17, "MAE" is the error of the mean of the draws and "coverage" how often the true MAP lies
inside the central 90% interval of the 19 draws. The 45,000-step runs were evaluated at five ages and with
the same-patient and another patient's reading; the other cells are marked "–".

**Table 18. A reading with an error of 8 mmHg SD: MAP MAE by the age of the newest reading (mmHg)**

| Age of the newest reading, at least | 10 s | 30 s | 1 min | 2.5 min | 5 min | 10 min | 20 min | 40 min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| segments scored | 5,509 | 6,158 | 6,163 | 6,884 | 6,946 | 6,762 | 6,299 | 5,366 |
| hold: the reading with its error, shown unchanged | 5.25 | 5.68 | 6.34 | 8.03 | 9.70 | 11.20 | 12.07 | 12.93 |
| hold without the error (Table 14) | 1.72 | 2.59 | 3.71 | 6.05 | 8.19 | 9.89 | 10.88 | 11.87 |
| no reading (`p1_ppg` given none) | 9.22 | 9.14 | 9.07 | 9.03 | 9.00 | 8.99 | 8.98 | 8.80 |
| difference baseline (B1) | 5.59 | 5.92 | 6.22 | 7.10 | 7.78 | 8.62 | 9.14 | 9.72 |
| `p1_num`: reading | 5.38 | 5.65 | 6.06 | 6.92 | 7.62 | 8.14 | 8.33 | 8.54 |
| `p1_ppg`: reading with its PPG | 5.47 | 5.61 | 5.86 | 6.30 | 6.56 | 6.83 | 7.15 | 7.56 |
| `p1_ppg_robust`: reading with its PPG, trained with wrong and noisy readings | 4.78 | 4.97 | 5.22 | 5.80 | 6.18 | 6.61 | 6.99 | 7.34 |

Table 19, the same for SBP, is printed by the script. The error is Gaussian with an SD of 8 mmHg, drawn
independently for SBP and DBP of every reading; the hold row shows that same noisy reading.

**Table 20. Waveform shape: what SBP, DBP and MAP leave out. Ratios are predicted over true; "one draw" is the average over three single draws**

| Model | Output | Segments | beat shape error | upstroke ratio | fine detail ratio | pulse pressure ratio | beats with a notch | true notches kept | PPV correlation | Frechet distance |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1, regression | its output | 2,400 | 0.091 | 1.025 | 0.669 | 0.937 | 0.228 | 0.321 | 0.251 | 0.418 |
| M1, diffusion | one draw | 2,400 | 0.068 | 1.000 | 0.984 | 0.982 | 0.614 | 0.736 | 0.411 | 0.010 |
| M1, diffusion | mean of 19 draws | 2,400 | 0.056 | 0.878 | 0.661 | 0.943 | 0.338 | 0.505 | 0.608 | 0.111 |
| M3, diffusion + reading | one draw | 2,400 | 0.063 | 0.991 | 0.997 | 0.988 | 0.578 | 0.720 | 0.479 | 0.010 |
| M3, diffusion + reading | mean of 19 draws | 2,400 | 0.053 | 0.879 | 0.679 | 0.950 | 0.351 | 0.524 | 0.650 | 0.093 |
| g1_twin, regression | its output | 2,400 | 0.064 | 0.951 | 0.720 | 0.944 | 0.315 | 0.467 | 0.438 | 0.183 |
| g1, general generator | one draw | 2,400 | 0.066 | 0.971 | 0.949 | 0.977 | 0.489 | 0.617 | 0.434 | 0.013 |
| g1, general generator | mean of 19 draws | 2,400 | 0.056 | 0.882 | 0.670 | 0.948 | 0.318 | 0.479 | 0.626 | 0.096 |
| `r1_num`, regression | its output | 2,400 | 0.081 | 1.040 | 0.729 | 0.935 | 0.235 | 0.333 | 0.276 | 0.308 |
| `r1_ppg`, regression | its output | 2,400 | 0.063 | 0.990 | 0.751 | 0.949 | 0.333 | 0.510 | 0.506 | 0.164 |
| `p1_num`, 5-minute reading | its output | 2,325 | 0.066 | 1.002 | 0.720 | 0.932 | 0.299 | 0.456 | 0.380 | 0.194 |
| `p1_ppg`, 5-minute reading | its output | 2,325 | 0.057 | 0.996 | 0.781 | 0.947 | 0.331 | 0.512 | 0.578 | 0.129 |
| `p1_ppg_gen_s45k`, 5-minute reading | one draw | 2,325 | 0.057 | 0.973 | 0.971 | 0.990 | 0.514 | 0.683 | 0.596 | 0.013 |
| `p1_ppg_gen_s45k`, 5-minute reading | mean of 19 draws | 2,325 | 0.050 | 0.880 | 0.688 | 0.953 | 0.368 | 0.562 | 0.708 | 0.067 |
| `p1_ppg_gen_robust_s45k`, 5-minute reading | one draw | 2,325 | 0.060 | 0.974 | 0.974 | 0.988 | 0.518 | 0.685 | 0.575 | 0.013 |
| `p1_ppg_gen_robust_s45k`, 5-minute reading | mean of 19 draws | 2,325 | 0.050 | 0.880 | 0.695 | 0.951 | 0.365 | 0.553 | 0.694 | 0.070 |
| `p1_ppg_gen` (15k), 5-minute reading | one draw | 2,325 | 0.059 | 0.976 | 0.971 | 0.987 | 0.524 | 0.689 | 0.542 | 0.012 |
| `p1_ppg_gen` (15k), 5-minute reading | mean of 19 draws | 2,325 | 0.052 | 0.872 | 0.651 | 0.945 | 0.347 | 0.521 | 0.683 | 0.084 |
| `p1_ppg_gen_robust` (15k), 5-minute reading | one draw | 2,325 | 0.061 | 0.978 | 0.975 | 0.983 | 0.524 | 0.681 | 0.526 | 0.012 |
| `p1_ppg_gen_robust` (15k), 5-minute reading | mean of 19 draws | 2,325 | 0.052 | 0.874 | 0.657 | 0.948 | 0.348 | 0.527 | 0.670 | 0.090 |
| true waveform |  | 2,400 |  |  |  |  | 0.597 |  |  | 0.021 |
| true waveform |  | 2,325 |  |  |  |  | 0.594 |  |  | 0.009 |

**PulseDB's AAMI test.** PulseDB ships a test built for the device standard for blood-pressure monitors:
`VitalDB_AAMI_Test_Subset` (666 segments of 116 patients, with the share of high and low pressures the
standard asks for) and `VitalDB_AAMI_Cal_Subset` (70,212 other segments of the same patients, meant for
calibration). No model was trained or tuned on them; the models are the ones above, as they are. None of
the 116 patients occurs in our training or validation split (checked by patient code and by the number in
the patient's name), and no calibration segment equals a test segment. In Table 21 the reading comes from a
random calibration segment of the patient, which can lie before or after the target, as for the `r` runs.
In Table 22 it is the calibration segment nearest to G positions before the target; 516 of the 666 targets
have at least one earlier calibration segment.

**Table 21. PulseDB's AAMI test: 666 segments of 116 patients, the reading from a random segment of the patient's calibration set (mmHg; ME = mean error, SD of the error)**

| Model | Given | SBP MAE | SBP ME ± SD | DBP MAE | DBP ME ± SD | MAP MAE |
|---|---|---:|---:|---:|---:|---:|
| B1, PPG alone (Stage 1 regression) | nothing | 20.65 | -14.67 ± 23.27 | 11.39 | -6.01 ± 13.11 | 13.88 |
| `r1_ppg` given no reading | nothing | 20.76 | -14.87 ± 23.23 | 11.53 | -6.56 ± 13.13 | 14.05 |
| hold, no model | the reading, shown unchanged | 31.60 | -20.60 ± 35.56 | 17.45 | -11.64 ± 19.33 | 23.31 |
| difference baseline (B1) | 1 reading with its PPG | 20.84 | -12.47 ± 25.63 | 11.35 | -6.39 ± 13.70 | 14.22 |
| `r1_num` | 1 reading | 24.38 | -19.63 ± 26.13 | 11.81 | -7.99 ± 13.65 | 15.84 |
| `r1_ppg` | 1 reading with its PPG | 16.48 | -12.04 ± 19.87 | 8.49 | -4.50 ± 10.93 | 10.81 |
| `r1_ppg_noattn` | 1 reading with its PPG | 17.17 | -12.74 ± 20.54 | 8.60 | -4.62 ± 11.29 | 11.09 |
| `r1_ppg_robust` | 1 reading with its PPG | 17.41 | -12.61 ± 20.43 | 8.88 | -4.72 ± 11.03 | 11.27 |
| `r3_num` | 3 readings | 24.34 | -19.71 ± 26.16 | 11.81 | -8.06 ± 13.48 | 15.75 |
| `r3_ppg` | 3 readings with their PPGs | 15.60 | -11.08 ± 19.05 | 7.84 | -3.76 ± 10.39 | 10.04 |
| hold, no model | the reading with 8 mmHg error | 32.34 | -20.80 ± 36.30 | 18.84 | -11.39 ± 21.42 | 24.03 |
| difference baseline (B1) | the same, with its PPG | 22.08 | -12.67 ± 26.75 | 13.34 | -6.14 ± 16.28 | 15.23 |
| `r1_num` | the same | 24.61 | -19.62 ± 26.47 | 13.03 | -8.22 ± 15.21 | 16.49 |
| `r1_ppg` | the same, with its PPG | 17.14 | -12.07 ± 20.51 | 10.24 | -4.73 ± 12.82 | 11.84 |
| `r1_ppg_robust` | the same, with its PPG | 17.71 | -12.55 ± 20.81 | 9.53 | -4.86 ± 11.76 | 11.74 |

**Table 22. PulseDB's AAMI test, the newest reading from the calibration set and at least G segments before the target: MAP by its age (mmHg; – = not evaluated)**

| Age of the newest reading, at least | 10 s | 30 s | 1 min | 2.5 min | 5 min | 10 min | 20 min | 40 min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| segments scored | 172 | 318 | 485 | 403 | 365 | 320 | 228 | 156 |
| hold: the reading shown unchanged, no model | 5.40 | 12.01 | 17.91 | 20.46 | 23.27 | 26.46 | 25.10 | 26.97 |
| no reading (`p1_ppg` given none) | 10.23 | 11.73 | 12.97 | 12.92 | 12.95 | 13.43 | 13.47 | 14.24 |
| difference baseline (B1) | 4.86 | 8.14 | 10.83 | 12.31 | 13.73 | 15.80 | 15.19 | 18.46 |
| `p1_num`: reading | 5.29 | 10.83 | 15.37 | 16.03 | 16.53 | 16.53 | 14.81 | 15.44 |
| `p1_ppg`: reading with its PPG | 3.96 | 6.36 | 8.26 | 8.86 | 9.54 | 10.87 | 10.16 | 12.67 |
| `p1_ppg_robust` | 4.15 | 7.15 | 9.40 | 10.03 | 10.95 | 12.14 | 12.14 | 13.09 |
| `p1_ppg_gen` (15k): MAE of the mean of the draws | 4.27 | – | 8.43 | – | 9.73 | 10.95 | – | 12.47 |
| `p1_ppg_gen` (15k): 90% coverage | 0.767 | – | 0.660 | – | 0.753 | 0.719 | – | 0.712 |
| `p1_ppg_gen_robust` (15k): MAE of the mean of the draws | 4.36 | – | 9.32 | – | 10.77 | 11.74 | – | 12.97 |
| `p1_ppg_gen_robust` (15k): 90% coverage | 0.919 | – | 0.781 | – | 0.767 | 0.738 | – | 0.724 |

### What the numbers show

Differences are on the same segments with 95% intervals from a bootstrap over patients, MAP unless stated;
the full output is in `results/comparisons/refcal_generators.txt`, `refcal_second_seed.txt`,
`refcal_difference_baseline.txt`, `refcal_cuff_error.txt`, `shape.txt` and `aami.txt`.

* **The generator's interval widens as the reading ages.** For `p1_ppg_gen_s45k` the 90% interval for MAP
  widens from 10.5 mmHg at 10 s to 25.2 at 40 minutes, +14.76 [+14.27, +15.25] on the segments scored at
  both ages, and coverage falls from 0.921 to 0.845, -0.084 [-0.106, -0.060]. Nominal is 0.90. A segment's
  spread says a little about its own error: the rank correlation between the SD of the draws and the
  absolute error is 0.28 at 5 minutes.
* **Its point error is the regression's, within 0.1 mmHg.** `p1_ppg_gen_s45k` minus `p1_ppg`:
  +0.08 [+0.04, +0.13] at 10 s, +0.10 [+0.05, +0.16] at 5 minutes, +0.01 [-0.09, +0.12] at 40 minutes. On SBP
  the generator is ahead by 0.13 to 0.26 (-0.20 [-0.33, -0.06] at 5 minutes; the intervals at 10 and
  40 minutes include zero).
* **Trained only on correct readings, the generator does not signal a wrong one.** Given another patient's
  reading, the interval of `p1_ppg_gen_s45k` narrows (-4.93 [-5.36, -4.51]) and its coverage falls from
  0.802 to 0.472 (-0.330 [-0.350, -0.310]). Trained with readings that can be wrong,
  `p1_ppg_gen_robust_s45k` widens instead (+5.10 [+4.79, +5.39]) and keeps 0.807 (-0.053 [-0.075, -0.032]).
  The price is a wider interval everywhere (17.4 against 10.5 at 10 s) and a higher error while the reading
  is fresh (2.79 against 1.97 at 10 s).
* **A reading with an 8 mmHg error lowers coverage with little widening** (15,000-step runs, 5-minute
  reading): -0.109 [-0.122, -0.096] with a width +1.10 mmHg for `p1_ppg_gen`, -0.047 [-0.055, -0.040] with
  +0.45 for the robust run.
* **Three times the training lowers the error a little.** 45,000 minus 15,000 steps: -0.07 to -0.16 for the
  plain run (-0.16 [-0.22, -0.09] at 5 minutes; at 40 minutes -0.14 [-0.28, +0.01]) and -0.10 to -0.25 for the
  robust run, with coverage within 0.013 of before. Both runs kept a checkpoint before their last step.
* **The second seed reproduces the previous section.** `p1_ppg` seed 1 minus seed 0 lies between -0.06 and
  +0.01 at every age and `p1_num` between -0.03 and +0.01, all intervals including zero. The reference PPG's
  share at 5 minutes, `p1_ppg` minus `p1_num` within a seed, is -2.00 [-2.24, -1.77] for seed 1 and
  -1.98 [-2.21, -1.75] for seed 0. On SBP the second `p1_ppg` is 0.08 to 0.10 higher at the three freshest
  ages, with intervals that exclude zero.
* **The model with the pair beats the difference baseline.** On the same-patient readings of Table 12 the
  baseline is at 7.76, level with the readings-only control (`r1_num` minus baseline +0.042 [-0.392, +0.490])
  and with M3 (+0.108 [-0.344, +0.583]); `r1_ppg` minus baseline is -1.770 [-2.050, -1.471]. With readings
  from the past, `p1_ppg` minus baseline is -0.74 [-0.87, -0.63] at 10 s, -1.30 [-1.52, -1.09] at 5 minutes
  and -1.88 [-2.33, -1.46] at 40 minutes. The baseline itself is behind `p1_num` at 10 s
  (`p1_num` minus baseline -0.55 [-0.69, -0.43]) and ahead of it at 5 minutes (+0.68 [+0.43, +0.93]).
* **With a cuff error of 8 mmHg the order of Table 14 holds, at a higher level** (Table 18). Shown unchanged,
  the noisy reading is off by 5.25 at 10 s and 9.70 at 5 minutes. `p1_ppg`, given that reading, is behind it
  at 10 s (+0.22 [+0.13, +0.30]), ahead from 1 minute (-0.48 [-0.64, -0.33]) and -3.14 [-3.58, -2.74] at
  5 minutes. `p1_ppg` minus `p1_num` at 5 minutes is -1.06 [-1.27, -0.85], against -1.98 without the error.
  Training with noisy readings pays off here: `p1_ppg_robust` minus `p1_ppg` is -0.69 [-0.82, -0.56] at 10 s
  and -0.38 [-0.53, -0.22] at 5 minutes with the error, and +0.75 [+0.61, +0.90] and +0.61 [+0.46, +0.78]
  without it.
* **A regression waveform is too smooth; single draws are not** (Table 20). B1 keeps 0.67 of the true power
  above 5 Hz and has a dicrotic notch in 23% of beats, where the true waveform has one in 60%; one draw of
  M1 keeps 0.98 and has a notch in 61%. B1 minus the first M1 draw on that power ratio: -0.322
  [-0.385, -0.273]. Averaging the draws removes the detail again: the mean of M1's 19 draws is level with
  B1 (+0.008 [-0.030, +0.046]). The same holds with a reading: `p1_ppg` minus the first draw of
  `p1_ppg_gen_s45k` is -0.206 [-0.246, -0.166]. Mean beats of single draws are about as close to the true ones as
  two halves of the true beats are to each other (Frechet distance 0.010 to 0.013 against a floor of 0.009
  to 0.021); the regressions' are not (0.13 to 0.42). The mean of the draws has the lowest beat shape error,
  as an average should.
* **On the AAMI test the reading with its PPG still helps most, and every model is far from the device
  standard** (Table 21). `r1_ppg` is at 16.48 SBP and 8.49 DBP. Against the same weights without a reading:
  -4.29 [-5.64, -2.95] and -3.05 [-4.02, -2.08]; against the difference baseline -4.36 [-5.46, -3.30] and
  -2.87 [-3.54, -2.20]; against the readings-only control -7.90 [-9.54, -6.37] and -3.33 [-4.20, -2.55]. Three
  pairs (`r3_ppg`) lower SBP by another 0.87 [0.36, 1.41]. For comparison, PPG-only networks on this test
  have been reported at 17.7 to 19.8 SBP and 11.4 to 12.3 DBP, and a constant prediction at 29.9 and 17.8
  (arXiv:2502.19167, Table III); B1 here is at 20.65 and 11.39. The standard asks for a mean error within
  5 mmHg of zero and an SD of at most 8; no row is inside on SBP or on DBP. Every model underestimates SBP
  by 11 to 21 mmHg on average, and the reading shown unchanged is off by 31.6, so this test's calibration
  segments are a poor guide to its targets.
* **By age on the AAMI test** (Table 22), `p1_ppg` is ahead of the unchanged reading from 10 s
  (-1.44 [-2.39, -0.43]) and of the difference baseline at every age (-0.91 [-1.66, -0.16] at 10 s,
  -4.20 [-5.44, -2.92] at 5 minutes). The generators are overconfident on this test: their 90% intervals
  cover 0.66 to 0.77 (plain) and 0.72 to 0.92 (robust) of the true values.

### Limits

* One training seed for every run of this section, and two for `p1_num` and `p1_ppg`.
* The "cuff" is still the arterial line's own SBP and DBP. The 8 mmHg error is Gaussian and independent for
  SBP and DBP; a real cuff's error is neither, and it differs between patients.
* The generators use 19 draws and 50 sampling steps; their coverage depends on the number of steps (Table 5).
* The difference baseline in this section uses B1 as its PPG-only model; Tables 25 to 27 try PPG2ABP and
  UniCardio in its place.
* Shape scores rest on our own beat and notch rules: a notch is a dip after the systolic peak followed by a
  rise of at least 0.5 mmHg and 2% of that beat's pulse pressure. By that rule the true waveform has a notch
  in 60% of beats. Pulse pressure variation is measured over one 10 s segment, about two breaths.
* The AAMI test has 666 segments from 116 patients, so its intervals are two to four times wider than on
  our test. In Table 22 few targets have a calibration segment at every age, so the columns score different
  segments (156 to 485). The test was not built for readings from the past, and ages there are lower bounds
  as on our test.

## Results: models of other groups

Two published models, scored on the same test segments with the same checker as ours:

* **PPG2ABP** (Ibtehaz et al. 2022), the baseline most PPG-to-ABP papers compare with: an approximation
  network followed by a refinement network. No weights were released, so we trained the published
  architecture, using the PyTorch implementation in the MD-ViSCo repository (Meyer et al. 2026), on our
  training split with our training loop and the 15,000 steps of `b1_s15k`. This is the published
  architecture, not the published training. The kept checkpoint is from step 7,000.
* **UniCardio** (Chen, Miao et al. 2025), a diffusion transformer over PPG, ECG and blood pressure, with
  the authors' released weights and sampler and no training on our data. Its rows are a transfer result,
  not a ranking of methods. It was trained on other recordings (the Cuffless BP set of the UCI
  repository) and works on 4 s windows: each of our 10 s segments is cut into three windows that share
  1 s, each window is sampled on its own, and the three are cross-faded over the shared second. Unless
  stated, it runs with its fast sampler (6 steps, the setting of its paper).

Each model is also used as the PPG-only model of the difference baseline (Tables 25 to 27). Table 28 checks
that we run UniCardio as its authors do, on their own data. All tables are printed by
`python scripts/results_table.py`.

**Table 23. Models of other groups, PPG alone: the 7,200 test segments of Table 3 (mmHg)**

| Model | Trained on | SBP MAE | DBP MAE | MAP MAE | MAP CRPS | MAP 90% coverage | Hypotension AUROC | Waveform MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B1, regression (Table 3) | our training split | 13.25 | 8.11 | 9.24 | – | – | 0.821 | 10.29 |
| M1, diffusion (Table 3) | our training split | 12.79 | 8.14 | 9.30 | 6.46 | 0.860 | 0.800 | 10.26 |
| PPG2ABP, published architecture | our training split, our recipe | 13.63 | 8.17 | 8.99 | – | – | 0.827 | 10.25 |
| UniCardio, released weights, 6-step sampler | its authors' data only | 18.05 | 10.48 | 12.24 | 10.18 | 0.409 | 0.560 | 22.47 |

**Table 24. Waveform shape of the models of other groups, the 2,400 segments of Table 20 (ratios are predicted over true; "one draw" is the average over three single draws)**

| Model | Output | beat shape error | upstroke ratio | fine detail ratio | pulse pressure ratio | beats with a notch | true notches kept | PPV correlation | Frechet distance |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1, regression | its output | 0.091 | 1.025 | 0.669 | 0.937 | 0.228 | 0.321 | 0.251 | 0.418 |
| M1, diffusion | one draw | 0.068 | 1.000 | 0.984 | 0.982 | 0.614 | 0.736 | 0.411 | 0.010 |
| M1, diffusion | mean of 19 draws | 0.056 | 0.878 | 0.661 | 0.943 | 0.338 | 0.505 | 0.608 | 0.111 |
| PPG2ABP | its output | 0.070 | 0.897 | 0.607 | 0.839 | 0.237 | 0.346 | 0.229 | 0.247 |
| UniCardio, 6-step sampler | one draw | 0.087 | 0.972 | 0.595 | 1.012 | 0.829 | 0.957 | 0.142 | 0.127 |
| UniCardio, 6-step sampler | mean of 19 draws | 0.092 | 0.810 | 0.371 | 0.944 | 0.159 | 0.181 | 0.273 | 0.248 |
| UniCardio, 50-step sampler | one draw | 0.088 | 0.890 | 0.679 | 1.026 | 0.323 | 0.394 | 0.102 | 0.092 |
| UniCardio, 50-step sampler | mean of 19 draws | 0.094 | 0.773 | 0.354 | 0.939 | 0.133 | 0.166 | 0.254 | 0.266 |
| true waveform |  |  |  |  |  | 0.597 |  |  | 0.021 |

**Table 25. The difference baseline, reading + F(PPG now) - F(PPG at the reading), with each PPG-only model F: the test segments (mmHg)**

| Reading | Model | Segments | SBP MAE | DBP MAE | MAP MAE |
|---|---|---|---:|---:|---:|
| same-patient reading of Table 12 | B1 alone (first-round checkpoint) | 7,200 | 12.75 | 7.98 | 9.10 |
| same-patient reading of Table 12 | PPG2ABP alone | 7,200 | 13.63 | 8.17 | 8.99 |
| same-patient reading of Table 12 | difference baseline with B1 | 7,200 | 11.46 | 6.34 | 7.76 |
| same-patient reading of Table 12 | difference baseline with PPG2ABP | 7,200 | 11.92 | 6.28 | 7.97 |
| same-patient reading of Table 12 | `r1_ppg`: reading with its PPG | 7,200 | 9.11 | 4.98 | 5.99 |
| reading at least 5 minutes old | hold: the reading shown unchanged | 6,946 | 11.23 | 6.09 | 8.19 |
| reading at least 5 minutes old | B1 alone | 6,946 | 12.71 | 7.94 | 9.07 |
| reading at least 5 minutes old | PPG2ABP alone | 6,946 | 13.56 | 8.12 | 8.94 |
| reading at least 5 minutes old | UniCardio alone | 6,946 | 17.95 | 10.41 | 12.17 |
| reading at least 5 minutes old | difference baseline with B1 | 6,946 | 8.36 | 4.78 | 5.82 |
| reading at least 5 minutes old | difference baseline with PPG2ABP | 6,946 | 8.66 | 4.66 | 5.88 |
| reading at least 5 minutes old | difference baseline with UniCardio | 6,946 | 13.16 | 6.43 | 8.39 |
| reading at least 5 minutes old | `p1_num`: reading | 6,946 | 9.90 | 5.09 | 6.50 |
| reading at least 5 minutes old | `p1_ppg`: reading with its PPG | 6,946 | 6.89 | 3.60 | 4.52 |

**Table 26. The difference baselines by the age of the newest reading, readings from the past only: MAP MAE (mmHg; – = not evaluated)**

| Age of the newest reading, at least | 10 s | 30 s | 1 min | 2.5 min | 5 min | 10 min | 20 min | 40 min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| segments scored | 5,509 | 6,158 | 6,163 | 6,884 | 6,946 | 6,762 | 6,299 | 5,366 |
| hold: the reading shown unchanged, no model | 1.72 | 2.59 | 3.71 | 6.05 | 8.19 | 9.89 | 10.88 | 11.87 |
| difference baseline with B1 (Table 14) | 2.63 | 3.13 | 3.66 | 4.79 | 5.82 | 6.87 | 7.50 | 8.28 |
| difference baseline with PPG2ABP | 2.03 | 2.61 | 3.27 | 4.62 | 5.88 | 6.96 | 7.63 | 8.56 |
| difference baseline with UniCardio | – | – | – | – | 8.39 | – | – | – |
| `p1_ppg`: reading with its PPG | 1.89 | 2.31 | 2.86 | 3.80 | 4.52 | 5.15 | 5.76 | 6.40 |

**Table 27. PulseDB's AAMI test with the models of other groups (mmHg; ME = mean error, SD of the error)**

| Reading | Model | Segments | SBP MAE | SBP ME ± SD | DBP MAE | DBP ME ± SD | MAP MAE |
|---|---|---|---:|---:|---:|---:|---:|
| none | B1 alone | 666 | 20.65 | -14.67 ± 23.27 | 11.39 | -6.01 ± 13.11 | 13.88 |
| none | PPG2ABP alone | 666 | 24.85 | -20.99 ± 24.72 | 11.60 | -5.28 ± 13.62 | 15.24 |
| none | UniCardio alone | 666 | 30.01 | -16.67 ± 33.31 | 15.16 | -7.69 ± 17.51 | 20.62 |
| random segment of the calibration set | difference baseline with B1 | 666 | 20.84 | -12.47 ± 25.63 | 11.35 | -6.39 ± 13.70 | 14.22 |
| random segment of the calibration set | difference baseline with PPG2ABP | 666 | 23.33 | -14.52 ± 27.63 | 12.13 | -7.49 ± 14.28 | 15.77 |
| random segment of the calibration set | difference baseline with UniCardio | 666 | 33.94 | -22.63 ± 37.50 | 16.64 | -11.44 ± 18.19 | 22.37 |
| random segment of the calibration set | `r1_ppg`: reading with its PPG (Table 21) | 666 | 16.48 | -12.04 ± 19.87 | 8.49 | -4.50 ± 10.93 | 10.81 |
| newest, at least 5 minutes old | hold: the reading shown unchanged | 365 | 30.37 | -21.51 ± 31.02 | 17.80 | -12.60 ± 18.28 | 23.27 |
| newest, at least 5 minutes old | difference baseline with B1 | 365 | 19.74 | -11.19 ± 22.60 | 10.99 | -5.80 ± 12.80 | 13.73 |
| newest, at least 5 minutes old | difference baseline with PPG2ABP | 365 | 22.10 | -13.75 ± 24.22 | 12.18 | -7.60 ± 13.46 | 15.42 |
| newest, at least 5 minutes old | difference baseline with UniCardio | 365 | 32.90 | -22.83 ± 34.65 | 16.44 | -11.15 ± 17.11 | 21.78 |
| newest, at least 5 minutes old | `p1_ppg`: reading with its PPG (Table 22) | 365 | 14.65 | -9.52 ± 17.58 | 7.39 | -3.39 ± 9.73 | 9.54 |

**Table 28. UniCardio's released weights through our code (p2a/outside.py) on its authors' own data and on ours: 4 s windows (mmHg)**

| Data | Windows | Sampler | Draws | Waveform MAE | Waveform RMSE | Waveform MAE, shift up to 1 s | Flat line at their training MAP | SBP MAE | DBP MAE | MAP MAE | MAP r | MAP MAE of the training mean (C: ours) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| its paper, Table 1 | – | – | – | 8.37 | 10.15 | 7.54 | – | – | – | – | – | – |
| their test batch (`batch.pth`) | 256 | 50 steps | 50 | 8.47 | 10.25 | 7.58 | 19.36 | 13.19 | 5.87 | 6.76 | 0.62 | 9.59 |
| their test batch (`batch.pth`) | 256 | 6 steps | 19 | 8.70 | 10.51 | 7.83 | 19.36 | 13.84 | 6.83 | 7.07 | 0.59 | 9.59 |
| their test split | 1,024 | 6 steps | 19 | 8.64 | 10.50 | 7.73 | 19.98 | 13.51 | 5.96 | 6.98 | 0.69 | 9.98 |
| our test, first 4 s of each segment | 1,024 | 6 steps | 19 | 23.74 | 28.58 | 12.69 | 20.09 | 18.77 | 11.43 | 12.22 | 0.03 | 11.48 |

### What the numbers show

Differences are on the same segments with 95% intervals from a bootstrap over patients, MAP unless stated;
the full output is in `results/comparisons/outside_models.txt`.

* **PPG2ABP lands among our PPG-only models** (Table 23). Its MAP error is 8.99 against 9.24 for B1,
  -0.256 [-0.487, -0.029]; on SBP +0.380 [-0.049, +0.767] and on DBP +0.062 [-0.306, +0.416], both
  intervals including zero. It underestimates SBP by 7.5 mmHg on average (B1 by 5.1). A published
  architecture trained on our data stays near the 9 mmHg of the PPG alone.
* **UniCardio with its released weights does not carry over to our segments** (Table 23). Its MAP error
  is 12.24: +2.994 [+2.145, +3.828] against B1 and +2.935 [+2.155, +3.703] against M1; on SBP
  +5.257 [+4.153, +6.333] against M1. Its draws are too narrow for its error: the 90% interval for MAP
  covers 0.41 of true values (M1 0.86; difference -0.451 [-0.483, -0.419]), and the SD of its draws is
  0.47 of M1's. It ranks hypotensive segments at an AUROC of 0.560 (M1 0.800).
* **The gap is not in how we run it** (Table 28). On its authors' held-out windows, through the same code,
  its waveform MAE is 8.47 with the 50-step sampler of their test script, against 8.37 in their paper
  (with up to 1 s of shift 7.58 against 7.54; RMSE 10.25 against 10.15). Our pressure scaling turns the
  windows of their test batch back into the rows of their data file to 0.000 mmHg. With the fast sampler it
  scores 8.70 on that batch and 8.64 on 1,024 windows of their test split. On the first 4 s of our segments
  the same code scores 23.74, more than a flat line (20.09). Two things do not carry over. The level: its
  MAP correlates with the true MAP at 0.03 on our windows against 0.69 on theirs, and its MAP error there
  (12.22) is above that of always predicting our training mean (11.48). The timing: allowing a shift of up
  to 1 s lowers its waveform error from 23.74 to 12.69 on our windows but only from 8.64 to 7.73 on theirs,
  so its waves are out of step with our true waves. Their split is by window, so their test windows come
  from recordings that are also in their training set; this check cannot tell how much of their
  correlation that accounts for.
* **Shape** (Table 24). PPG2ABP's output is smooth like B1's: a notch in 24% of beats (true 60%) and 0.61 of
  the true power above 5 Hz. Against B1 its upstroke ratio is lower by 0.128 [0.118, 0.137] and its pulse
  pressure ratio by 0.098 [0.085, 0.111]. One draw of UniCardio keeps less fine detail than one draw of M1
  (-0.386 [-0.448, -0.331] with the fast sampler, -0.316 [-0.379, -0.260] with the 50-step one), and its
  notch rate depends on the sampler: 83% of beats with the fast one, 32% with the 50-step one.
* **The difference baseline with PPG2ABP is close to the one with B1; with UniCardio it is weaker**
  (Tables 25 and 26). With PPG2ABP it is lower for fresh readings (2.03 against 2.63 at 10 s, 3.27 against
  3.66 at 1 minute) and level or higher for older ones (+0.058 [-0.068, +0.185] at 5 minutes; 8.56 against
  8.28 at 40 minutes); on the same-patient readings of Table 12 it is +0.212 [+0.054, +0.369]. Intervals
  for the difference between the two baselines by age were computed only at 5 minutes. With UniCardio
  the baseline is at 8.39 at 5 minutes, +2.573 [+2.145, +3.039] against the one with B1, and the reading
  shown unchanged is at 8.19 (no interval). `p1_ppg` stays ahead of every baseline: minus the PPG2ABP one
  -0.14 [-0.24, -0.04] at 10 s, -1.36 [-1.60, -1.10] at 5 minutes and -2.16 [-2.62, -1.69] at 40 minutes;
  minus the UniCardio one -3.87 [-4.42, -3.39] at 5 minutes. On SBP at 5 minutes: -1.77 [-2.13, -1.41] and
  -6.27 [-7.07, -5.48].
* **On the AAMI test** (Table 27), `r1_ppg` is ahead of all three difference baselines: on MAP by
  3.41 [2.65, 4.28] (B1), 4.96 [4.00, 6.05] (PPG2ABP) and 11.57 [9.74, 13.33] (UniCardio), on SBP by
  4.36 [3.30, 5.46], 6.85 [5.50, 8.39] and 17.46 [14.88, 19.89]. With the newest reading at least 5 minutes
  old, `p1_ppg` minus the PPG2ABP baseline is -5.88 [-7.28, -4.45] and minus the UniCardio baseline
  -12.25 [-14.90, -9.50]. PPG2ABP alone underestimates SBP by 21.0 mmHg on this test (B1 by 14.7), and the
  baseline with UniCardio has a higher error than UniCardio alone on the same segments (MAP 22.37 against
  20.62; no interval).

### Limits

* PPG2ABP: one training run, with our optimiser, schedule and step budget instead of the published
  training; the kept checkpoint is from step 7,000 of 15,000.
* UniCardio: the released weights only, with no fine-tuning on our data. The three windows of a segment
  are sampled independently and cross-faded, which can add beat-to-beat changes at the joins that the
  pulse pressure variation (PPV) score of Table 24 picks up.
* UniCardio's 50-step sampler was run only on the 2,400 segments of Table 24 (6.7 hours on one GPU). There
  its SBP, DBP and MAP errors are 19.38, 11.28 and 13.09, against 18.04, 10.39 and 12.22 with the fast
  sampler on the same segments (no interval).
* 128 of UniCardio's 136,800 draws on the 7,200 segments (0.09%) have a value outside 20 to 300 mmHg
  (lowest -626, highest 649); dropping them changes the MAE by at most 0.01.
* The difference baseline with UniCardio was run only with the reading at least 5 minutes old and, on the
  AAMI test, with the reading from a random calibration segment and at 5 minutes; with PPG2ABP at every
  age.
* Table 28 has no intervals. Its first two rows use the batch the authors ship with their test script:
  249 of its 256 windows lie in the validation part of the split their training script makes, and the
  other 7 occur more than once in their data file. The last row is the first 4 s of 1,024 of our 7,200
  test segments.

## Trained weights

The checkpoints behind these results are in a separate repository,
[pulse2abp-checkpoints](https://github.com/mikeee666jue/pulse2abp-checkpoints): 35 files of 73 to 82 MB,
covering B1, M1, M3 and the flow-matching runs (Tables 1 and 3), the general-model runs (Tables 6 to 11),
the eleven reference-model runs `r1_num` to `p3_ppg` of Tables 12 to 15, and the seven runs of the section
on generation, cuff error, shape and the AAMI test (the second seeds, `p1_ppg_robust` and the four
generators). Not included: the PaPaGei arms, and PPG2ABP, whose file of 165 MB is over GitHub's limit of
100 MB per file. UniCardio's weights are its authors' (see Sources). Pass a file to `--ckpt` in the
commands below.

## Run it

Self-test without any data, about 10 minutes on a laptop:

    pip install -r requirements.txt
    python -m pytest tests/test_core.py -q
    python scripts/make_synthetic.py --root /tmp/p2a_synth
    python scripts/train.py --data /tmp/p2a_synth --mode gen --use-cal --base 16 --bs 32 --steps 300 \
        --val-every 300 --val-n 64 --val-k 9 --val-steps 10 --workers 0 --out /tmp/p2a_run

Print the tables above from the metric files:

    python scripts/results_table.py

### Data

The data are not in this repository. We used the VitalDB subset files of PulseDB, which are on Kaggle
(https://doi.org/10.34740/KAGGLE/DS/2447469): `VitalDB_Train_Subset.mat` for training and validation, and
`VitalDB_CalFree_Test_Subset.mat`, PulseDB's calibration-free test set, for testing.

    export DATA=/path/to/p2a_vital
    python scripts/prep_pulsedb.py --mat VitalDB_Train_Subset.mat        --root $DATA --split train --val-frac 0.05
    python scripts/prep_pulsedb.py --mat VitalDB_CalFree_Test_Subset.mat --root $DATA --split test

Read the sanity report it prints: the ABP percentiles must look like mmHg, and the checker must agree with
the dataset's own SBP and DBP labels to within a few mmHg. On our copy the 1st, 50th and 99th percentiles
of the training ABP were 43.4, 78.3 and 147.6 mmHg, and the mean absolute difference from the labels was
1.33 mmHg for SBP and 0.65 for DBP.

### Train

    python scripts/train.py --data $DATA --mode reg           --out runs/b1
    python scripts/train.py --data $DATA --mode gen           --out runs/m1
    python scripts/train.py --data $DATA --mode gen --use-cal --out runs/m3

    # PaPaGei arms: clone https://github.com/Nokia-Bell-Labs/papagei-foundation-model into $PAPAGEI
    # and download papagei_s.pt from https://zenodo.org/records/13983110
    python scripts/train.py --data $DATA --mode gen --encoder lora --papagei-repo $PAPAGEI \
        --papagei-weights $PAPAGEI/weights/papagei_s.pt --out runs/m2_lora

The first round used the defaults (100,000 steps, batch 256, base width 64, learning rate 2e-4). The second
round added `--steps 15000 --val-every 1000 --val-n 2048`. Each run writes `best.pt`, the checkpoint with
the lowest validation MAP CRPS, and `last.pt` for `--resume`. Evaluate `best.pt`. The exact settings and
the training and validation history of every run are in `runs/<name>/args.json` and `log.jsonl`.

### Evaluate

    python scripts/evaluate.py --data $DATA --baselines-only --out results/b0.json
    python scripts/evaluate.py --data $DATA --ckpt runs/b1/best.pt --out results/b1.json
    python scripts/evaluate.py --data $DATA --ckpt runs/m1/best.pt --out results/m1.json
    python scripts/evaluate.py --data $DATA --ckpt runs/m3/best.pt --cal fixed --out results/m3.json

    # M3 with wrong, missing or re-weighted inputs (Table 4)
    python scripts/evaluate.py --data $DATA --ckpt runs/m3/best.pt --cal far   --out results/m3_far.json
    python scripts/evaluate.py --data $DATA --ckpt runs/m3/best.pt --cal other --out results/m3_other.json
    python scripts/evaluate.py --data $DATA --ckpt runs/m3/best.pt --cal fixed --ppg noise:0.5 --out results/m3_noise.json
    python scripts/evaluate.py --data $DATA --ckpt runs/m3/best.pt --cal fixed --w-ppg 2.0 --n 7200 --k 19 \
        --out results/n7200_k19_s50/m3_w2.json

    # what the pulse adds, as information
    python scripts/information.py --data $DATA --ckpt runs/m3/best.pt --cal fixed --out results/m3_info.json

Each evaluation writes a `.json` with the metrics and a `.npz` with the draws for every segment. The
defaults are 20,000 segments and 39 draws; `--n 7200 --k 19` gives the smaller setting, which we used for
the second round and wherever a guidance weight other than 1 triples the cost. `scripts/reanalyze.py`,
`scripts/steps_compare.py` and `scripts/pooled_noise.py` read the `.npz` files and produce Table 2 and the
paired comparisons without a GPU.

### General model

    # data with the ECG, into a new folder; then confirm it is the first-stage data plus the ECG
    export DATA3=/path/to/p2a_vital3
    python scripts/prep_pulsedb.py --mat VitalDB_Train_Subset.mat        --root $DATA3 --split train --val-frac 0.05 --ecg
    python scripts/prep_pulsedb.py --mat VitalDB_CalFree_Test_Subset.mat --root $DATA3 --split test --ecg
    python scripts/compare_roots.py --data $DATA3 --other $DATA

    python scripts/train_general.py --data $DATA3 --mode gen --out runs/g1
    python scripts/train_general.py --data $DATA3 --mode reg --out runs/g1_twin

    # one cell of the signal grid, one gap, and a filler without a model
    python scripts/evaluate_general.py --data $DATA3 --ckpt runs/g1/best.pt --target abp --visible ppg \
        --out results/general/g1/abp_from_ppg.json
    python scripts/evaluate_general.py --data $DATA3 --ckpt runs/g1/best.pt --target abp --gap 2 --visible ppg,ecg \
        --out results/general/g1/abp_gap2_others.json
    python scripts/evaluate_general.py --data $DATA3 --baseline copy --target abp --gap 2 \
        --out results/general/base/abp_gap2_copy.json

`--target abp` without `--gap` writes the first-stage output format, so `scripts/steps_compare.py` and
`scripts/reanalyze.py` compare the general model with M1 and M3 on the same segments.
`scripts/gaps_table.py` does the same for the gap cells. The self-test is
`python -m pytest tests/test_general.py -q`; `P2A_SLOW=1` adds a four-minute end-to-end run.

### Reference model

    # recording order, from PulseDB's Info files (links: Supplementary_Info_Files guide in the PulseDB repository)
    python scripts/add_segment_order.py --info VitalDB_Train_Info.mat        --root $DATA --splits train val
    python scripts/add_segment_order.py --info VitalDB_CalFree_Test_Info.mat --root $DATA --splits test

    python scripts/train_ref.py --data $DATA --no-ref-ppg --out runs/r1_num          # the reading as two numbers
    python scripts/train_ref.py --data $DATA --out runs/r1_ppg                       # the reading with its PPG
    python scripts/train_ref.py --data $DATA --pair past --ref-age --out runs/p1_ppg # past readings, age given

    # Tables 12 and 13: as trained, the same weights given the reading alone, another patient's reading
    python scripts/evaluate_ref.py --data $DATA --ckpt runs/r1_ppg/best.pt --out results/refcal/r1_ppg/fixed.json
    python scripts/evaluate_ref.py --data $DATA --ckpt runs/r1_ppg/best.pt --no-ref-ppg \
        --out results/refcal/r1_ppg/fixed_numbers.json
    python scripts/evaluate_ref.py --data $DATA --ckpt runs/r1_ppg/best.pt --cal other --out results/refcal/r1_ppg/other.json

    # Table 14: the newest reading is 30 segments old; then the same segments with no reading
    python scripts/evaluate_ref.py --data $DATA --ckpt runs/p1_ppg/best.pt --cal past --gap 30 \
        --out results/refcal/p1_ppg/past_g30.json
    python scripts/evaluate_ref.py --data $DATA --ckpt runs/p1_ppg/best.pt --cal past --gap 30 --blind \
        --out results/refcal/p1_ppg/past_g30_blind.json
    python scripts/staleness_table.py --data $DATA --runs p1_ppg --against p1_num

    # Tables 16 and 17: a generator, scored like the regressions with 19 draws and 50 sampling steps
    python scripts/train_ref.py --data $DATA --pair past --ref-age --mode gen --out runs/p1_ppg_gen
    python scripts/evaluate_ref.py --data $DATA --ckpt runs/p1_ppg_gen/best.pt --cal past --gap 30 \
        --out results/refcal/p1_ppg_gen/past_g30.json
    python scripts/refgen_table.py --data $DATA --runs p1_ppg_gen p1_ppg_gen_robust --reg p1_ppg p1_ppg_robust

    # Table 18: the same reading with an error of 8 mmHg SD
    python scripts/evaluate_ref.py --data $DATA --ckpt runs/p1_ppg/best.pt --cal past --gap 30 --cal-noise 8 \
        --out results/refcal/p1_ppg/past_g30_noise8.json

    # the difference baseline, on the segments and readings of evaluations that exist
    python scripts/diff_baseline.py --data $DATA --ckpt runs/b1/best.pt --name diff_b1 \
        --like results/refcal/r1_ppg/fixed.npz results/refcal/p1_ppg/past_g*.npz

    # Table 20: waveform shape, for a checkpoint of any stage
    python scripts/evaluate_shape.py --data $DATA --ckpt runs/m1/best.pt --out results/shape/m1.json
    python scripts/evaluate_shape.py --data $DATA --ckpt runs/p1_ppg/best.pt --cal past --gap 30 --out results/shape/p1_ppg_g30.json
    python scripts/shape_table.py --names m1 p1_ppg_g30

    # Tables 21 and 22: PulseDB's AAMI test subset and its calibration subset (both on Kaggle), joined into
    # one split; for readings from the past, add the recording order to both parts first and merge again
    python scripts/prep_pulsedb.py --mat VitalDB_AAMI_Test_Subset.mat --root $DATA --split aami_test
    python scripts/prep_pulsedb.py --mat VitalDB_AAMI_Cal_Subset.mat  --root $DATA --split aami_cal
    python scripts/add_segment_order.py --info VitalDB_AAMI_Test_Info.mat --root $DATA --splits aami_test
    python scripts/add_segment_order.py --info VitalDB_AAMI_Cal_Info.mat  --root $DATA --splits aami_cal
    python scripts/merge_splits.py --root $DATA --pool aami_cal --targets aami_test --out aami
    python scripts/evaluate_ref.py --data $DATA --split aami --ckpt runs/r1_ppg/best.pt --out results/refcal_aami/r1_ppg/fixed.json

`add_segment_order.py` writes `seg.npy` for a split only if the row count, the patient and the SBP and DBP
labels of every row agree with the Info file, and ends with `ORDER_OK`. The first step does not need it;
`--pair past`, `--ref-age` and `--cal past` do. Every evaluation also writes `<name>_hold.npz`, the same
segments "predicted" by the unchanged reading. `slurm/evalref.sbatch` runs the whole set of evaluations for
a list of runs (`SET=gen` for a generator, `SET=pastnoise` for the noisy readings, `SPLIT=aami` for the
AAMI test). `merge_splits.py` prints how many test patients also occur in the other splits of the folder
and ends with `MERGE_OK`. The self-tests are `python -m pytest tests/test_refcal.py tests/test_shape.py -q`;
`P2A_SLOW=1` adds end-to-end runs on synthetic data.

### Models of other groups

    # their code, outside this repository, at the commits we used; the packages their code imports
    export OUTSIDE=/path/to/outside
    git clone https://github.com/thu-ml/UniCardio $OUTSIDE/UniCardio && git -C $OUTSIDE/UniCardio checkout 980e63b
    git clone https://github.com/fr-meyer/MD-ViSCo $OUTSIDE/MD-ViSCo && git -C $OUTSIDE/MD-ViSCo checkout e8b3a7e
    pip install pyyaml hydra-core omegaconf

    # UniCardio: the folder linked under "Pretrained Model" in its README, as unicardio.zip, holds
    # no_compress799.pth; this writes two checkpoints (50-step and 6-step sampler) and checks them
    python scripts/outside_setup.py --repo $OUTSIDE/UniCardio --weights $OUTSIDE/weights/no_compress799.pth \
        --out $OUTSIDE/runs --data $DATA
    python scripts/evaluate.py --data $DATA --ckpt $OUTSIDE/runs/unicardio_ddim6/best.pt --n 7200 --k 19 \
        --out results/n7200_k19_s50/unicardio_ddim6.json

    # PPG2ABP, trained on our split
    python scripts/train.py --data $DATA --mode reg --arch ppg2abp --outside-repo $OUTSIDE/MD-ViSCo \
        --steps 15000 --val-every 1000 --val-n 2048 --out $OUTSIDE/runs/ppg2abp_s15k
    python scripts/evaluate.py --data $DATA --ckpt $OUTSIDE/runs/ppg2abp_s15k/best.pt --n 7200 --k 19 \
        --out results/n7200_k19_s50/ppg2abp_s15k.json

    # either one as the PPG-only model of the difference baseline (Tables 25 to 27)
    python scripts/diff_baseline.py --data $DATA --ckpt $OUTSIDE/runs/ppg2abp_s15k/best.pt --name diff_ppg2abp \
        --like results/refcal/r1_ppg/fixed.npz results/refcal/p1_ppg/past_g*.npz

    # Table 28: UniCardio on its authors' own data (Final_sig_combined.npy and batch.pth in the same zip)
    python scripts/outside_repro_unicardio.py --zip $OUTSIDE/weights/unicardio.zip --repo $OUTSIDE/UniCardio \
        --weights $OUTSIDE/weights/no_compress799.pth --data $DATA --out results/outside_repro/unicardio_own_data.json

No file of either repository is in this one. The path of the clone is stored in the checkpoint and can be
overridden with `P2A_OUTSIDE_UNICARDIO` or `P2A_OUTSIDE_PPG2ABP`. A checkpoint of either kind is used like
any first-stage checkpoint by `evaluate.py`, `evaluate_shape.py` and `diff_baseline.py`; for UniCardio
`--steps` has no effect, since its sampler is part of the checkpoint. `slurm/outside_setup.sbatch` fetches
both repositories at those commits and the weights, and `slurm/outside_eval.sbatch` runs every evaluation of
Tables 23 to 27. The self-test, with random weights on a CPU, is
`UNICARDIO_REPO=$OUTSIDE/UniCardio MDVISCO_REPO=$OUTSIDE/MD-ViSCo python -m pytest tests/test_outside.py -q`.

`slurm/` holds the job files we used to run all of this on a Slurm cluster, for example
`sbatch slurm/train.sbatch --mode gen --out runs/m1`. Their partition, QoS, GPU and path lines are
specific to that cluster.

## Layout

    p2a/checker.py     SBP, DBP and MAP from a waveform; the only place blood-pressure numbers are computed
    p2a/data.py        dataset, calibration pairing (the tests of Table 4 are pairing modes), synthetic data
    p2a/unet1d.py      1D U-Net shared by regression and generation
    p2a/diffusion.py   noise paths, loss with condition dropout, two-weight guidance, sampler, information estimate
    p2a/encoders.py    PaPaGei wrapper: frozen, LoRA, full, scratch
    p2a/evalcore.py    model construction and prediction shared by training and evaluation
    p2a/metrics.py     MAE, CRPS, coverage, hypotension AUROC, reference forecasts
    p2a/corrupt.py     PPG corruptions of known strength
    p2a/masks.py       general model: which samples are visible (whole signals, gaps, random training masks)
    p2a/general.py     general model: network with three signal channels and a mask, loss on hidden samples,
                       sampler, pointwise scores
    p2a/tri.py         dataset with the ECG; synthetic data with an ECG
    p2a/gapfill.py     gap fillers without a model: copy the neighbouring beat, straight line
    p2a/refcal.py      reference model: dataset with K references per segment (same patient, another patient,
                       most different, or from the past by age; a split may name its target and pool rows),
                       network, loss, sampler, prediction
    p2a/shape.py       waveform shape: beat template, upstroke, dicrotic notch, power above 5 Hz, pulse
                       pressure variation, Frechet distance between sets of beats
    p2a/outside.py     models of other groups behind the interface of a first-stage model: UniCardio (released
                       weights, three 4 s windows cross-faded), PPG2ABP (networks from MD-ViSCo, our training)
    scripts/           prep_pulsedb.py, train.py, evaluate.py, information.py, make_synthetic.py,
                       reanalyze.py, steps_compare.py, pooled_noise.py, results_table.py;
                       general model: train_general.py, evaluate_general.py, compare_roots.py, gaps_table.py;
                       reference model: train_ref.py, evaluate_ref.py, add_segment_order.py,
                       staleness_table.py, segment_overlap.py, refgen_table.py, diff_baseline.py;
                       shape: evaluate_shape.py, shape_table.py; AAMI test: merge_splits.py, export_ids.py;
                       models of other groups: outside_setup.py, outside_repro_unicardio.py;
                       recording order: pulsedb_info_segidx.py, partner_gap.py
    slurm/             job files for a Slurm cluster
    tests/             test_core.py, test_general.py, test_refcal.py, test_shape.py and test_outside.py
                       (seconds), test_information.py (minutes)
    results/           metric files of every evaluation; see results/README.md
    runs/              settings and training history of every run (checkpoints: see Trained weights)
    figures/poster/    poster figures (fig1 to fig5, slides/) with make_figures.py and make_slide_figures.py,
                       which draw them from poster_data.json and poster_data2.json; those two files are
                       written by extract_poster_data.py and extract_poster_data2.py from results/ and
                       from saved predictions that are not in this repository
    figures/arch/      architecture figure of the general model and the script that draws it

The per-file table is in the [Code map](#code-map).

## How to read the numbers

* **MAE** is the mean absolute error of the point prediction. For a generator the point prediction is the
  mean of its draws.
* **CRPS** (lower is better) scores a whole predictive distribution against the true value. For a single
  point prediction it equals the MAE, so it is left blank for B1 in Tables 1 and 3. "Point + fixed bar"
  in Table 2 puts one Gaussian error bar of fixed width around an arm's point prediction, which is the
  fair reference for a generator's own draws.
* **90% coverage** is how often the true value falls inside the central 90% interval of the draws, and
  **width** is how wide that interval is. With 19 or 39 draws a perfectly calibrated model scores exactly
  0.90. Both depend on the number of sampling steps (Table 5), so compare arms only at the same number.
* **Pulse-following and calibration-following** (Table 2) are computed within each patient, after removing
  the patient's mean from every variable: the prediction is regressed on the true pressure and on the
  calibration reading. A constant prediction scores (0, 0), repeating the calibration scores (0, 1), and
  a perfect predictor scores (1, 0).
* **Between-patient R2** is the share of the differences between patients' mean pressures that the
  predictions capture.
* **Hypotension AUROC** is how well a model ranks segments with a true MAP below 65 mmHg: a generator by
  the share of its draws below 65, a point prediction by its predicted MAP.
* **Error of mean** (general-model tables) is the absolute error of the mean of the draws at each hidden
  sample, averaged over the hidden samples. The **CRPS** in those tables is computed sample by sample in
  the same way. For the twin and the fillers, which return one prediction, the two are the same number.
  PPG and ECG have no physical unit, so their scores are in units of each segment's own standard deviation.
* **Hold** (Tables 12, 14 and 15) is the error of showing the reading unchanged as the prediction. It is
  what a monitor has between two cuff readings without any model.
* **No reading** rows give a model the current PPG and nothing else, on the same segments as the rows
  around them.
* **Age** of a reading (Tables 14 to 19 and 22) counts the kept 10 s segments between the reading and the
  target, so the true time between them is at least the stated one.
* **ME ± SD** (Table 21) is the mean error, predicted minus true, and the SD of the error: the two numbers
  the device standard for blood-pressure monitors (AAMI / ISO 81060-2) limits to 5 and 8 mmHg.
* **Shape scores** (Table 20), per segment and then summarised over segments. *Beat shape error*: RMS
  difference between the predicted and the true mean beat after removing level and height, as a fraction
  of the beat's height. *Upstroke*, *fine detail* and *pulse pressure ratio* (medians): predicted over true
  steepness of the systolic upstroke, share of power between 0.5 and 20 Hz that lies above 5 Hz, and pulse
  pressure; below 1 means too gentle, too smooth, damped. *Beats with a notch*: share of beats with a
  dicrotic notch. *True notches kept*: of the segments whose true waveform has a notch, the share where the
  prediction has one too. *PPV correlation*: rank correlation between predicted and true
  pulse pressure variation (100 (PPmax - PPmin) / mean(PPmax, PPmin) over one segment of at least five
  beats). *Frechet distance* between the sets of predicted and true mean beats, with the distance between
  two random halves of the true beats as its floor. For a generator "one draw" averages the scores of three
  single draws, and "mean of 19 draws" scores the average waveform.
* **Waveform MAE** (Tables 23 and 28) is the absolute difference between the mean of the draws and the true
  waveform, sample by sample, averaged, in mmHg. In Table 28, "shift up to 1 s" takes for each window the
  best time shift of the prediction against the truth (UniCardio's Min-MAE), the RMSE is computed per window
  and averaged, and "MAP r" is the correlation between predicted and true MAP over windows.
* The metric files also hold a `tracking_map` slope. We no longer use it: a constant prediction scores
  0.50 on it, so it cannot be read as "follows this share of a change".

## What has and has not been checked

Unit tests (`tests/`): the checker on waveforms with known SBP and DBP; CRPS against the Gaussian closed
form; coverage against its exact finite-sample target; AUROC and the tracking slope on constructed cases;
both noise paths invert exactly; guidance reduces to each of the four conditionals, and a dropped condition
cannot leak; LoRA starts as an exact no-op, its adapters receive gradient and the frozen base does not; the
pairing rules; the information estimate against a closed-form answer; the PulseDB reader on a file built to
mimic the MATLAB v7.3 layout.

Unit tests for the general model (`tests/test_general.py`): the training masks cover all eight
whole-signal patterns and a gap is a single span of the stated length; the loss has zero gradient at
visible samples; true values of hidden samples and noise at visible samples cannot reach the network; the
sampler returns visible samples unchanged; the pointwise CRPS equals the scalar one; the gap fillers on a
signal with a known period; `--ecg` writes the ECG and leaves PPG, ABP, labels and the patient split
identical; on synthetic data both scripts run, resume, and learn that the pulse helps and that a gap is
easier than a missing signal.

Unit tests for the reference model (`tests/test_refcal.py`): the first reference is exactly the first-stage
reading for every test segment; references are distinct, come from the right patient, and come from the
past with the right age when asked; the network ignores absent references and their order, reads a reading
without reading its PPG when told to, and uses the age only with `--ref-age`; the training dropout rates;
the order script on a file laid out like PulseDB's, including that it refuses a split whose labels do not
match. End to end on synthetic data with a known answer: the pair beats the reading alone, and on synthetic
recordings with drifting pressure a reading alone goes stale while the pair stays useful.

On real data: the reader's sanity report quoted above; the pretrained PaPaGei weights file, whose checksum
matches the Zenodo record and which loads into the wrapper without missing or unexpected weights; and for
the general model, that the data with the ECG equals the first-stage data plus the ECG and that every
evaluation used the same 7,200 test segments as Table 3.

On real data for the reference model: the order script accepted all three splits, so the patient and the
SBP and DBP labels of every row equal the Info file's. In the recovered order, MAP differs on average by
1.6 mmHg between neighbouring segments of a recording and by 11.2 between random segments of one patient
(train 1.62 and 11.13, validation 1.54 and 11.26, test 1.58 and 11.19). `scripts/segment_overlap.py` found
no shared samples between neighbouring test segments: sliding one ABP segment over the next, the best match
has a median difference of 1.25 mmHg, 2% of 300 pairs fall under 0.5 mmHg, and no shift is preferred. The
segments, the readings and the true values of Table 12 equal those in M3's file.

Unit tests for the shape scores and the baselines (`tests/test_shape.py`): heart rate, pulse pressure, notch
and pulse pressure variation of waveforms built with known values; the scores do not change when a waveform
is shifted or scaled; smoothing a waveform lowers the upstroke and fine-detail ratios, removes the notch and
raises the beat error and the Frechet distance; the Frechet distance against closed-form cases; the hold and
difference baselines with and without cuff error, and that the baseline's PPG-only prediction equals a
direct evaluation of that checkpoint. In `tests/test_refcal.py`, for a split with its own calibration rows:
only target rows are scored, and every reference is a calibration row of the right patient.

On real data for the AAMI test: the converted files' ABP lies between 47.5 and 169.8 mmHg (1st and 99th
percentile, median 97.9), and the checker agrees with the dataset's own labels to 2.10 mmHg for SBP and
1.03 for DBP. No test patient occurs in our training, validation or test split, by patient code or by the
number in the name; no calibration segment equals a test segment; the order script accepted both parts.

Unit tests for the models of other groups (`tests/test_outside.py`, with both clones and random weights, on
a CPU): the windows cover the segment and join back exactly; the window scaling is the authors' formula; a
weights file that does not fit is refused; the checkpoints are read by the usual loader and scored by the
usual prediction code; PPG2ABP's refinement loss does not reach the first network; a short training run
resumes and is scored by `evaluate.py` and `evaluate_shape.py`; runs made before `--arch` existed still
resume. On real data: UniCardio's released weights load into its code with no missing or extra weights, and
through our wrapper they give its paper's waveform error on its authors' data (Table 28).

Not done: MIMIC-III; tuning; more than two seeds, and more than one for most reference-model runs; a real
cuff reading; PaPaGei as the reference encoder; a beat-timing score for generated PPG and ECG; a checkpoint
rule that looks at gap filling; UniCardio fine-tuned on our data; PPG2ABP with its published training.

## Sources

* PulseDB: W. Wang, P. Mohseni, K. L. Kilgore, L. Najafizadeh, "PulseDB: A large, cleaned dataset based on
  MIMIC-III and VitalDB for benchmarking cuff-less blood pressure estimation methods", Frontiers in
  Digital Health, 2023. https://github.com/pulselabteam/PulseDB
* Published PPG-only results on PulseDB's AAMI test quoted in the AAMI bullet: arXiv:2502.19167, Table III.
* VitalDB: H.-C. Lee et al., "VitalDB, a high-fidelity multi-parameter vital signs database in surgical
  patients", Scientific Data, 2022. https://vitaldb.net
* PaPaGei: A. Pillai, D. Spathis, F. Kawsar, M. Malekzadeh, "PaPaGei: Open Foundation Models for Optical
  Physiological Signals", ICLR 2025. https://github.com/Nokia-Bell-Labs/papagei-foundation-model
* UniCardio: Chen, Miao et al., 2025, arXiv:2505.22306. Code and released weights:
  https://github.com/thu-ml/UniCardio (MIT licence).
* PPG2ABP: N. Ibtehaz et al., 2022. We use the PyTorch implementation of its two networks in MD-ViSCo:
  Meyer et al., 2026, https://github.com/fr-meyer/MD-ViSCo (MIT licence).

PaPaGei's code and weights, UniCardio's code and weights, MD-ViSCo's code and the PulseDB data are external
and are not included here.
