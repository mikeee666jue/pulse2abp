"""Print the result tables of the README from the metric files in results/.

    python scripts/results_table.py

Standard library only, no data and no GPU. Every number in the README tables is a line of this output.
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
QUANTITIES = ("sbp", "dbp", "map")


def load(name):
    return json.loads((R / f"{name}.json").read_text())


def num(v, digits=2):
    if v is None or v != v:
        return "–"
    s = f"{v:.{digits}f}"
    return s.lstrip("-") if float(s) == 0 else s


def table(title, header, rows, text_columns=1):
    """Markdown table; the first `text_columns` columns are left-aligned, the numbers right-aligned."""
    print(f"\n{title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" if i < text_columns else "---:" for i in range(len(header))) + "|")
    for r in rows:
        print("| " + " | ".join(r) + " |")


def cells(m, draws=True, width=False):
    """MAE of SBP, DBP and MAP; then CRPS and 90% coverage of MAP for arms that return draws."""
    out = [num(m[q]["mae"]) for q in QUANTITIES]
    out += [num(m["map"]["crps"]), num(m["map"]["cov90"], 3)] if draws else ["–", "–"]
    if width:
        out.append(num(m["map"]["width90"], 1) if draws else "–")
    return out


def first_round():
    b0 = load("b0")
    rows = [["B0 climatology", "nothing"] + cells(b0["climatology"]) + [num(b0["climatology"]["hypo"]["auroc"], 3)],
            ["B0 persistence", "calibration"] + cells(b0["persistence"]) + [num(b0["persistence"]["hypo"]["auroc"], 3)]]
    for name, label, given, draws in (("b1", "B1 regression", "pulse", False),
                                      ("m1", "M1 diffusion", "pulse", True),
                                      ("m3", "M3 diffusion", "pulse + calibration", True)):
        m = load(name)["metrics"]
        rows.append([label, given] + cells(m, draws) + [num(m["hypo"]["auroc"], 3)])
    n, k = b0["n"], b0["config"]["k"]
    table(f"Table 1. First round: {n:,} test segments, {k} draws per segment, 50 sampling steps (mmHg)",
          ["Arm", "Given", "SBP MAE", "DBP MAE", "MAP MAE", "MAP CRPS", "MAP 90% coverage", "Hypotension AUROC"], rows,
          text_columns=2)

    r = load("reanalysis_map")
    rows = []
    for name, label in (("b1", "B1 regression"), ("m1", "M1 diffusion"), ("m3", "M3 diffusion")):
        d, w = r["distribution"][name], r["within_between"][name]
        rows.append([label, num(d["mae"]), num(d["crps_constant_bar"]), num(d.get("crps_own_draws")),
                     num(w["pulse_following"]), num(w["calibration_following"]), num(w["between_r2"])])
    table(f"Table 2. Same {r['segments']:,} segments, MAP, read again from the saved draws ({r['patients']} patients)",
          ["Arm", "MAE", "CRPS, point + fixed bar", "CRPS, own draws", "Pulse-following", "Calibration-following",
           "Between-patient R2"], rows)
    print("\n95% intervals from a bootstrap over patients:\n")
    for key, v in r["bootstrap"].items():
        sign = "" if key.startswith("coverage") else "+"      # differences carry a sign, coverages do not
        print(f"    {key:42s} {v['value']:{sign}.2f}  [{v['lo']:{sign}.2f}, {v['hi']:{sign}.2f}]")


def second_round():
    arms = (("b1_s15k", "B1 regression", 0, False),
            ("m1_s15k", "M1 diffusion", 0, True), ("m1_s15k_seed1", "M1 diffusion", 1, True),
            ("m1_linear_s15k", "M1 flow matching", 0, True), ("m1_linear_s15k_seed1", "M1 flow matching", 1, True),
            ("m2_frozen_s15k", "M2 PaPaGei, frozen", 0, True),
            ("m2_lora_s15k", "M2 PaPaGei, LoRA", 0, True), ("m2_lora_s15k_seed1", "M2 PaPaGei, LoRA", 1, True),
            ("m2_full_s15k", "M2 PaPaGei, fully fine-tuned", 0, True),
            ("m2_scratch_s15k", "M2 same encoder, random start", 0, True),
            ("m3_s15k", "M3 diffusion + calibration", 0, True))
    rows, n, k = [], None, None
    for name, label, seed, draws in arms:
        d = load(f"n7200_k19_s50/{name}")
        assert d["train_args"]["seed"] == seed and d["train_args"]["steps"] == 15000, name
        n, k = d["n"], d["config"]["k"]
        rows.append([label, str(seed)] + cells(d["metrics"], draws))
    table(f"Table 3. Second round, 15,000 training steps: {n:,} test segments, {k} draws, 50 sampling steps (mmHg)",
          ["Arm", "Seed", "SBP MAE", "DBP MAE", "MAP MAE", "MAP CRPS", "MAP 90% coverage"], rows)


def input_tests():
    tests = (("m3", "as trained"),
             ("m3_far", "stale calibration (`--cal far`)"),
             ("m3_other", "another patient's calibration (`--cal other`)"),
             ("m3_noise", "noisy pulse (`--ppg noise:0.5`)"),
             ("n7200_k19_s50/m3_nocal", "no calibration (`--cal none`)"),
             ("n7200_k19_s50/m3_w0", "pulse switched off (`--w-ppg 0`)"),
             ("n7200_k19_s50/m3_w2", "pulse weight doubled (`--w-ppg 2`)"))
    rows = []
    for name, label in tests:
        d = load(name)
        rows.append([label, f"{d['n']:,}"] + cells(d["metrics"], width=True)[2:])
    table("Table 4. M3 (first-round checkpoint) when its inputs are removed, corrupted or wrong, MAP (mmHg)",
          ["Test", "Segments", "MAE", "CRPS", "90% coverage", "90% interval width"], rows)

    rows = []
    for steps, name in ((25, "n7200_k19_s25/m3"), (100, "n7200_k19_s100/m3")):
        d = load(name)
        assert d["config"]["steps"] == steps
        rows.append([str(steps), f"{d['n']:,}"] + cells(d["metrics"], width=True)[2:])
    table("Table 5. M3 with 25 and 100 sampling steps instead of 50, MAP (mmHg)",
          ["Sampling steps", "Segments", "MAE", "CRPS", "90% coverage", "90% interval width"], rows)


def general_model():
    """Stage 2: the general model over ABP, PPG and ECG (results/general/)."""
    G = "general"
    runs = (("g1", "g1, general generator", 0, True), ("g1_seed1", "g1, general generator", 1, True),
            ("g1_abpw", "g1_abpw, ABP from PPG trained more often", 0, True),
            ("g1_abpw_seed1", "g1_abpw, ABP from PPG trained more often", 1, True),
            ("s_ppg", "s_ppg, one mask only (PPG visible)", 0, True),
            ("g1_ft_ppg", "g1_ft_ppg, g1 fine-tuned on that mask", 0, True),
            ("g1_twin", "g1_twin, regression twin of g1", 0, False))
    rows = []
    for name, label, seed, draws in runs:
        d = load(f"{G}/{name}/abp_from_ppg")
        assert d["train_args"]["seed"] == seed and d["n"] == 7200, name
        rows.append([label, str(seed)] + cells(d["metrics"], draws))
    for name, seed in (("m1_s15k", 0), ("m1_s15k_seed1", 1)):
        rows.append(["M1, single-task diffusion (Table 3)", str(seed)] + cells(load(f"n7200_k19_s50/{name}")["metrics"]))
    table("Table 6. General model, ABP from PPG: 7,200 test segments, 19 draws, 50 sampling steps (mmHg)",
          ["Model", "Seed", "SBP MAE", "DBP MAE", "MAP MAE", "MAP CRPS", "MAP 90% coverage"], rows)

    rows = []
    for visible, shown in (("ppg", "PPG"), ("ecg", "ECG"), ("ppg+ecg", "PPG + ECG")):
        for cal, tag in (("no", ""), ("yes", "_cal")):
            g, t = load(f"{G}/g1/abp_from_{visible}{tag}")["metrics"], load(f"{G}/g1_twin/abp_from_{visible}{tag}")["metrics"]
            rows.append([shown, cal] + cells(g) + [num(t[q]["mae"]) for q in QUANTITIES])
    table("Table 7. Signal grid, ABP generated from other signals: g1 and its regression twin, 7,200 test segments (mmHg)",
          ["Visible", "Calibration", "g1 SBP MAE", "g1 DBP MAE", "g1 MAP MAE", "g1 MAP CRPS", "g1 MAP 90% coverage",
           "twin SBP MAE", "twin DBP MAE", "twin MAP MAE"], rows, text_columns=2)

    rows = []
    for target, cellnames in (("PPG", (("ABP", "ppg_from_abp"), ("ECG", "ppg_from_ecg"), ("ABP + ECG", "ppg_from_abp+ecg"))),
                              ("ECG", (("PPG", "ecg_from_ppg"), ("ABP", "ecg_from_abp"), ("PPG + ABP", "ecg_from_ppg+abp")))):
        for visible, name in cellnames:
            g, t = load(f"{G}/g1/{name}")["wave"], load(f"{G}/g1_twin/{name}")["wave"]
            rows.append([target, visible, num(g["crps"], 3), num(g["mae_mean"], 3), num(t["mae_mean"], 3)])
    table("Table 8. Signal grid, PPG and ECG generated from other signals (pointwise scores in units of each segment's SD)",
          ["Target", "Visible", "g1 CRPS", "g1 error of mean", "twin error"], rows, text_columns=2)

    for target, unit, key in (("abp", "mmHg", "_mmhg"), ("ppg", "units of each segment's SD", ""), ("ecg", "units of each segment's SD", "")):
        rows = []
        for gap in ("0.25", "1", "2", "4", "8"):
            w = lambda run, tag: load(f"{G}/{run}/{target}_gap{gap}_{tag}")["wave"]
            d = 2 if target == "abp" else 3
            rows.append([f"{gap} s",
                         num(w("g1", "alone")["crps" + key], d), num(w("g1", "alone")["mae_mean" + key], d),
                         num(w("g1", "others")["crps" + key], d), num(w("g1", "others")["mae_mean" + key], d),
                         num(w("g1_twin", "alone")["mae_mean" + key], d), num(w("g1_twin", "others")["mae_mean" + key], d),
                         num(w("g1_twin_last", "alone")["mae_mean" + key], d), num(w("g1_twin_last", "others")["mae_mean" + key], d),
                         num(w("base", "copy")["mae_mean" + key], d), num(w("base", "linear")["mae_mean" + key], d)])
        n = {"abp": 9, "ppg": 10, "ecg": 11}[target]
        table(f"Table {n}. Filling a gap in the {target.upper()}: error on the hidden span, 7,200 test segments ({unit})",
              ["Gap", "g1 alone, CRPS", "g1 alone, error of mean", "g1 others, CRPS", "g1 others, error of mean",
               "twin alone", "twin others", "twin at step 60,000, alone", "twin at step 60,000, others", "copy", "line"], rows)


def reference_model():
    """Stage 3: a reading together with its PPG (results/refcal/). Regression: one prediction per segment."""
    F = "refcal"

    def row(d, key="metrics"):
        m = d[key]
        return [num(m[q]["mae"]) for q in QUANTITIES] + [num(m["hypo"]["auroc"], 3)]

    def ref(run, name):
        d = load(f"{F}/{run}/{name}")
        assert d["n"] == 7200 and d["train_args"]["mode"] == "reg" and d["train_args"]["seed"] == 0, (run, name)
        return d

    diff = load(f"{F}/diff_b1/fixed")
    assert diff["n"] == 7200
    rows = [["hold, no model", "the reading, shown unchanged"] + row(ref("r1_num", "fixed"), "hold"),
            ["difference baseline, B1, no training", "1 reading with its PPG"] + row(diff),
            ["M3, diffusion (Table 3)", "1 reading"] + row(load("n7200_k19_s50/m3_s15k")),
            ["g1_twin, regression (Table 7)", "1 reading"] + row(load("general/g1_twin/abp_from_ppg_cal"))]
    for run, name, given in (("r1_num", "fixed", "1 reading"),
                             ("r1_ppg", "fixed", "1 reading with its PPG"),
                             ("r1_ppg", "fixed_numbers", "1 reading alone"),
                             ("r1_ppg", "none", "no reading"),
                             ("r1_ppg_noattn", "fixed", "1 reading with its PPG"),
                             ("r1_ppg_robust", "fixed", "1 reading with its PPG"),
                             ("r3_num", "fixed_n1", "1 reading"), ("r3_num", "fixed_n2", "2 readings"),
                             ("r3_num", "fixed", "3 readings"),
                             ("r3_ppg", "fixed_n1", "1 reading with its PPG"),
                             ("r3_ppg", "fixed_n2", "2 readings with their PPGs"),
                             ("r3_ppg", "fixed", "3 readings with their PPGs"),
                             ("r3_ppg", "fixed_numbers", "3 readings alone")):
        rows.append([f"`{run}`", given] + row(ref(run, name)))
    table("Table 12. A reading together with its PPG: the 7,200 test segments and readings of Table 3, "
          "one prediction per segment (mmHg)",
          ["Model", "Given", "SBP MAE", "DBP MAE", "MAP MAE", "Hypotension AUROC"], rows, text_columns=2)

    rows = []
    for run in ("r1_num", "r1_ppg", "r1_ppg_noattn", "r1_ppg_robust", "r3_num", "r3_ppg"):
        rows.append([f"`{run}`"] + [num(ref(run, name)["metrics"]["map"]["mae"]) for name in ("fixed", "none", "other", "far", "noise8")])
    table("Table 13. The same models when the reading should not be trusted, each given all of its references: MAP MAE (mmHg)",
          ["Model", "as trained", "no reading (`--cal none`)", "another patient's (`--cal other`)",
           "most different of the same patient (`--cal far`)", "8 mmHg error (`--cal-noise 8`)"], rows)

    gaps = (1, 3, 6, 15, 30, 60, 120, 240)
    ages = ["10 s", "30 s", "1 min", "2.5 min", "5 min", "10 min", "20 min", "40 min"]
    models = (("`r1_num`: reading", "r1_num", ""), ("`r1_ppg`: reading with its PPG", "r1_ppg", ""),
              ("`p1_num_noage`: reading, age not given", "p1_num_noage", ""),
              ("`p1_num`: reading", "p1_num", ""), ("`p1_ppg`: reading with its PPG", "p1_ppg", ""),
              ("`p3_num`: newest reading alone", "p3_num", ""), ("`p3_num`: three readings", "p3_num", "_r3"),
              ("`p3_ppg`: newest pair alone", "p3_ppg", ""), ("`p3_ppg`: three pairs", "p3_ppg", "_r3"),
              ("`p1_num`, second seed", "p1_num_seed1", ""), ("`p1_ppg`, second seed", "p1_ppg_seed1", ""),
              ("`p1_ppg_robust`: trained with wrong and noisy readings", "p1_ppg_robust", ""),
              ("difference baseline: reading + B1(PPG now) - B1(PPG at the reading)", "diff_b1", ""))
    for number, q in ((14, "map"), (15, "sbp")):
        past = lambda run, g, tag="": load(f"{F}/{run}/past_g{g}{tag}")
        base = [past("p1_ppg", g) for g in gaps]
        for d, g in zip(base, gaps):
            assert d["config"]["gap"] == g and abs(d["age_min"]["median"] * 6 - g) < 0.5, g
        rows = [["segments scored"] + [f"{d['n']:,}" for d in base],
                ["hold: the reading shown unchanged, no model"] + [num(d["hold"][q]["mae"]) for d in base],
                ["no reading (`p1_ppg` given none)"] + [num(past("p1_ppg", g, "_blind")["metrics"][q]["mae"]) for g in gaps]]
        for label, run, tag in models:
            cells_ = []
            for d0, g in zip(base, gaps):
                d = past(run, g, tag)
                assert d["n"] == d0["n"], (run, g)
                if "hold" in d:            # the difference baseline writes no hold of its own
                    assert abs(d["hold"][q]["mae"] - d0["hold"][q]["mae"]) < 1e-6, (run, g)
                cells_.append(num(d["metrics"][q]["mae"]))
            rows.append([label] + cells_)
        table(f"Table {number}. How fast a reading goes stale: {q.upper()} MAE by the age of the newest reading, "
              "readings from the past only (mmHg)", ["Age of the newest reading, at least"] + ages, rows)


GEN_AGES = (1, 6, 30, 60, 240)
GEN_AGE_LABELS = ["10 s", "1 min", "5 min", "10 min", "40 min"]
GENERATORS = (("p1_ppg_gen_s45k", "`p1_ppg_gen_s45k`"), ("p1_ppg_gen_robust_s45k", "`p1_ppg_gen_robust_s45k`"),
              ("p1_ppg_gen", "`p1_ppg_gen`, 15,000 steps"), ("p1_ppg_gen_robust", "`p1_ppg_gen_robust`, 15,000 steps"))


def generators():
    """Stage 3 generators (results/refcal/p1_ppg_gen*): 19 draws, 50 sampling steps."""
    F = "refcal"
    past = lambda run, g, tag="": load(f"{F}/{run}/past_g{g}{tag}")
    base = [past("p1_ppg", g) for g in GEN_AGES]
    rows = [["segments scored", ""] + [f"{d['n']:,}" for d in base],
            ["hold, no model", "MAE"] + [num(d["hold"]["map"]["mae"]) for d in base],
            ["`p1_ppg`, regression (Table 14)", "MAE"] + [num(d["metrics"]["map"]["mae"]) for d in base]]
    scores = (("MAE of the mean of the draws", "mae", 2), ("CRPS", "crps", 2), ("90% coverage", "cov90", 3),
              ("90% interval width", "width90", 1))
    for run, label in GENERATORS:
        ms = []
        for d0, g in zip(base, GEN_AGES):
            d = past(run, g)
            assert d["n"] == d0["n"] and d["train_args"]["mode"] == "gen" and d["config"]["k"] == 19, (run, g)
            assert abs(d["hold"]["map"]["mae"] - d0["hold"]["map"]["mae"]) < 1e-6, (run, g)
            ms.append(d["metrics"]["map"])
        for i, (score, key, digits) in enumerate(scores):
            rows.append([label if i == 0 else "", score] + [num(m[key], digits) for m in ms])
    table("Table 16. Generating the pressure from a past reading with its PPG: MAP by the age of the newest reading, "
          "19 draws, 50 sampling steps (mmHg)", ["Model", "Score"] + GEN_AGE_LABELS, rows, text_columns=2)

    conditions = (("same-patient reading of Table 12 (`--cal fixed`)", "fixed"),
                  ("most different reading of the same patient (`--cal far`)", "far"),
                  ("another patient's reading (`--cal other`)", "other"),
                  ("reading at least 5 minutes old, as trained", "past_g30"),
                  ("the same reading with an error of 8 mmHg", "past_g30_noise8"),
                  ("the same reading without its PPG", "past_g30_numbers"),
                  ("no reading", "past_g30_blind"))
    rows = []
    for label, name in conditions:
        r = [label]
        for run, _ in GENERATORS:
            if (R / F / run / f"{name}.json").exists():
                m = load(f"{F}/{run}/{name}")["metrics"]["map"]
                r += [num(m["mae"]), num(m["cov90"], 3), num(m["width90"], 1)]
            else:
                r += ["–"] * 3
        rows.append(r)
    short = {"p1_ppg_gen_s45k": "45k", "p1_ppg_gen_robust_s45k": "robust 45k", "p1_ppg_gen": "15k",
             "p1_ppg_gen_robust": "robust 15k"}
    table("Table 17. The generators when the reading is wrong, noisy or missing: MAP error of the mean of the draws, "
          "90% coverage and interval width (mmHg; – = not evaluated)",
          ["Reading"] + [f"{short[run]} {s}" for run, _ in GENERATORS for s in ("MAE", "coverage", "width")], rows)


def cuff_error():
    """The same readings with Gaussian error of 8 mmHg SD on SBP and DBP (`--cal-noise 8`), by age."""
    F = "refcal"
    gaps = (1, 3, 6, 15, 30, 60, 120, 240)
    ages = ["10 s", "30 s", "1 min", "2.5 min", "5 min", "10 min", "20 min", "40 min"]
    past = lambda run, g, tag="": load(f"{F}/{run}/past_g{g}{tag}")
    for number, q in ((18, "map"), (19, "sbp")):
        base = [past("p1_ppg", g, "_noise8") for g in gaps]
        for d, g in zip(base, gaps):
            assert d["config"]["cal_noise"] == 8.0 and d["n"] == past("p1_ppg", g)["n"], g
        rows = [["segments scored"] + [f"{d['n']:,}" for d in base],
                ["hold: the reading with its error, shown unchanged"] + [num(d["hold"][q]["mae"]) for d in base],
                ["hold without the error (Table 14)"] + [num(past("p1_ppg", g)["hold"][q]["mae"]) for g in gaps],
                ["no reading (`p1_ppg` given none)"] + [num(past("p1_ppg", g, "_blind")["metrics"][q]["mae"]) for g in gaps]]
        for label, run in (("difference baseline (B1)", "diff_b1"), ("`p1_num`: reading", "p1_num"),
                           ("`p1_ppg`: reading with its PPG", "p1_ppg"),
                           ("`p1_ppg_robust`: reading with its PPG, trained with wrong and noisy readings", "p1_ppg_robust")):
            cells_ = []
            for d0, g in zip(base, gaps):
                d = past(run, g, "_noise8")
                assert d["n"] == d0["n"], (run, g)
                if "hold" in d:
                    assert abs(d["hold"][q]["mae"] - d0["hold"][q]["mae"]) < 1e-6, (run, g)
                cells_.append(num(d["metrics"][q]["mae"]))
            rows.append([label] + cells_)
        table(f"Table {number}. A reading with an error of 8 mmHg SD: {q.upper()} MAE by the age of the newest reading (mmHg)",
              ["Age of the newest reading, at least"] + ages, rows)


SHAPE_COLS = (("beat shape error", "tmpl_rmse", 3), ("upstroke ratio", "upslope_ratio", 3), ("fine detail ratio", "hf_ratio", 3),
              ("pulse pressure ratio", "pp_ratio", 3), ("beats with a notch", "notch_rate", 3),
              ("true notches kept", "notch_kept", 3), ("PPV correlation", "ppv_corr", 3), ("Frechet distance", "frechet", 3))


def shape():
    """Waveform shape (results/shape/, scripts/evaluate_shape.py): every third of the 7,200 test segments."""
    models = (("b1_s15k", "B1, regression"), ("m1_s15k", "M1, diffusion"), ("m3_s15k", "M3, diffusion + reading"),
              ("g1_twin", "g1_twin, regression"), ("g1", "g1, general generator"),
              ("r1_num", "`r1_num`, regression"), ("r1_ppg", "`r1_ppg`, regression"),
              ("p1_num_g30", "`p1_num`, 5-minute reading"), ("p1_ppg_g30", "`p1_ppg`, 5-minute reading"),
              ("p1_ppg_gen_s45k_g30", "`p1_ppg_gen_s45k`, 5-minute reading"),
              ("p1_ppg_gen_robust_s45k_g30", "`p1_ppg_gen_robust_s45k`, 5-minute reading"),
              ("p1_ppg_gen_g30", "`p1_ppg_gen` (15k), 5-minute reading"),
              ("p1_ppg_gen_robust_g30", "`p1_ppg_gen_robust` (15k), 5-minute reading"))
    rows, truths = [], {}
    for name, label in models:
        d = load(f"shape/{name}")
        truths[d["n"]] = d["truth"]
        for view, vlabel in (("single", "one draw" if d["mode"] == "gen" else "its output"), ("mean", "mean of 19 draws")):
            if view in d["views"]:
                v = d["views"][view]
                rows.append([label, vlabel, f"{d['n']:,}"] + [num(v[key], digits) for _, key, digits in SHAPE_COLS])
    for n, t in sorted(truths.items(), reverse=True):
        rows.append(["true waveform", "", f"{n:,}", "", "", "", "", num(t["notch_rate_mean"], 3), "", "", num(t["frechet_floor"], 3)])
    table("Table 20. Waveform shape: what SBP, DBP and MAP leave out. Ratios are predicted over true; "
          "\"one draw\" is the average over three single draws",
          ["Model", "Output", "Segments"] + [c for c, _, _ in SHAPE_COLS], rows, text_columns=2)


def aami():
    """PulseDB's AAMI test subset with its calibration subset (results/refcal_aami/): 666 segments, 116 patients."""
    F = "refcal_aami"
    sign = lambda v: f"{v:+.2f}"

    def cols(m):
        return ([num(m["sbp"]["mae"]), f"{sign(m['sbp']['me'])} ± {m['sbp']['sd']:.2f}",
                 num(m["dbp"]["mae"]), f"{sign(m['dbp']['me'])} ± {m['dbp']['sd']:.2f}", num(m["map"]["mae"])])

    def get(run, name):
        d = load(f"{F}/{run}/{name}")
        assert d["n"] == 666, (run, name)
        return d

    diff = get("diff_b1", "fixed")
    rows = [["B1, PPG alone (Stage 1 regression)", "nothing"] + cols(diff["ppg_only"]),
            ["`r1_ppg` given no reading", "nothing"] + cols(get("r1_ppg", "none")["metrics"]),
            ["hold, no model", "the reading, shown unchanged"] + cols(get("r1_ppg", "fixed")["hold"]),
            ["difference baseline (B1)", "1 reading with its PPG"] + cols(diff["metrics"])]
    for run, given in (("r1_num", "1 reading"), ("r1_ppg", "1 reading with its PPG"),
                       ("r1_ppg_noattn", "1 reading with its PPG"), ("r1_ppg_robust", "1 reading with its PPG"),
                       ("r3_num", "3 readings"), ("r3_ppg", "3 readings with their PPGs")):
        rows.append([f"`{run}`", given] + cols(get(run, "fixed")["metrics"]))
    rows.append(["hold, no model", "the reading with 8 mmHg error"] + cols(get("r1_ppg", "noise8")["hold"]))
    rows.append(["difference baseline (B1)", "the same, with its PPG"] + cols(get("diff_b1", "noise8")["metrics"]))
    for run in ("r1_num", "r1_ppg", "r1_ppg_robust"):
        rows.append([f"`{run}`", "the same" + ("" if run == "r1_num" else ", with its PPG")] + cols(get(run, "noise8")["metrics"]))
    table("Table 21. PulseDB's AAMI test: 666 segments of 116 patients, the reading from a random segment of the "
          "patient's calibration set (mmHg; ME = mean error, SD of the error)",
          ["Model", "Given", "SBP MAE", "SBP ME ± SD", "DBP MAE", "DBP ME ± SD", "MAP MAE"], rows, text_columns=2)

    gaps = (1, 3, 6, 15, 30, 60, 120, 240)
    ages = ["10 s", "30 s", "1 min", "2.5 min", "5 min", "10 min", "20 min", "40 min"]
    past = lambda run, g, tag="": load(f"{F}/{run}/past_g{g}{tag}")
    base = [past("p1_ppg", g) for g in gaps]
    for d, g in zip(base, gaps):
        assert d["config"]["split"] == "aami" and d["config"]["gap"] == g, g
    rows = [["segments scored"] + [f"{d['n']:,}" for d in base],
            ["hold: the reading shown unchanged, no model"] + [num(d["hold"]["map"]["mae"]) for d in base],
            ["no reading (`p1_ppg` given none)"] + [num(past("p1_ppg", g, "_blind")["metrics"]["map"]["mae"]) for g in gaps]]
    for label, run in (("difference baseline (B1)", "diff_b1"), ("`p1_num`: reading", "p1_num"),
                       ("`p1_ppg`: reading with its PPG", "p1_ppg"), ("`p1_ppg_robust`", "p1_ppg_robust")):
        cells_ = []
        for d0, g in zip(base, gaps):
            d = past(run, g)
            assert d["n"] == d0["n"], (run, g)
            cells_.append(num(d["metrics"]["map"]["mae"]))
        rows.append([label] + cells_)
    for run in ("p1_ppg_gen", "p1_ppg_gen_robust"):
        for score, key, digits in (("MAE of the mean of the draws", "mae", 2), ("90% coverage", "cov90", 3)):
            cells_ = []
            for d0, g in zip(base, gaps):
                if (R / F / run / f"past_g{g}.json").exists():
                    d = past(run, g)
                    assert d["n"] == d0["n"], (run, g)
                    cells_.append(num(d["metrics"]["map"][key], digits))
                else:
                    cells_.append("–")
            rows.append([f"`{run}` (15k): {score}"] + cells_)
    table("Table 22. PulseDB's AAMI test, the newest reading from the calibration set and at least G segments before "
          "the target: MAP by its age (mmHg; – = not evaluated)", ["Age of the newest reading, at least"] + ages, rows)


def outside_models():
    """Models of other groups (p2a/outside.py): PPG2ABP trained on our split, UniCardio as released."""
    S1, F, A = "n7200_k19_s50", "refcal", "refcal_aami"
    sign = lambda v: f"{v:+.2f}"

    rows = []
    for name, label, trained, draws in (("b1_s15k", "B1, regression (Table 3)", "our training split", False),
                                        ("m1_s15k", "M1, diffusion (Table 3)", "our training split", True),
                                        ("ppg2abp_s15k", "PPG2ABP, published architecture", "our training split, our recipe", False),
                                        ("unicardio_ddim6", "UniCardio, released weights, 6-step sampler",
                                         "its authors' data only", True)):
        d = load(f"{S1}/{name}")
        assert d["n"] == 7200 and d["config"]["k"] == 19, name
        rows.append([label, trained] + cells(d["metrics"], draws) + [num(d["metrics"]["hypo"]["auroc"], 3), num(d["wave_mae"])])
    table("Table 23. Models of other groups, PPG alone: the 7,200 test segments of Table 3 (mmHg)",
          ["Model", "Trained on", "SBP MAE", "DBP MAE", "MAP MAE", "MAP CRPS", "MAP 90% coverage", "Hypotension AUROC",
           "Waveform MAE"], rows, text_columns=2)

    rows, truth = [], None
    for name, label in (("b1_s15k", "B1, regression"), ("m1_s15k", "M1, diffusion"), ("ppg2abp_s15k", "PPG2ABP"),
                        ("unicardio_ddim6", "UniCardio, 6-step sampler"), ("unicardio", "UniCardio, 50-step sampler")):
        d = load(f"shape/{name}")
        assert d["n"] == 2400, name
        truth = d["truth"]
        for view, vlabel in (("single", "one draw" if d["mode"] == "gen" else "its output"), ("mean", "mean of 19 draws")):
            if view in d["views"]:
                v = d["views"][view]
                rows.append([label, vlabel] + [num(v[key], digits) for _, key, digits in SHAPE_COLS])
    rows.append(["true waveform", "", "", "", "", "", num(truth["notch_rate_mean"], 3), "", "", num(truth["frechet_floor"], 3)])
    table("Table 24. Waveform shape of the models of other groups, the 2,400 segments of Table 20 "
          "(ratios are predicted over true; \"one draw\" is the average over three single draws)",
          ["Model", "Output"] + [c for c, _, _ in SHAPE_COLS], rows, text_columns=2)

    def mae3(m):
        return [num(m[q]["mae"]) for q in QUANTITIES]

    fixed = {f: load(f"{F}/{f}/fixed") for f in ("diff_b1", "diff_ppg2abp")}
    g30 = {f: load(f"{F}/{f}/past_g30") for f in ("diff_b1", "diff_ppg2abp", "diff_unicardio", "p1_num", "p1_ppg")}
    assert all(d["n"] == 7200 for d in fixed.values()) and all(d["n"] == 6946 for d in g30.values())
    same, old = "same-patient reading of Table 12", "reading at least 5 minutes old"
    rows = [[same, "B1 alone (first-round checkpoint)", "7,200"] + mae3(fixed["diff_b1"]["ppg_only"]),
            [same, "PPG2ABP alone", "7,200"] + mae3(fixed["diff_ppg2abp"]["ppg_only"]),
            [same, "difference baseline with B1", "7,200"] + mae3(fixed["diff_b1"]["metrics"]),
            [same, "difference baseline with PPG2ABP", "7,200"] + mae3(fixed["diff_ppg2abp"]["metrics"]),
            [same, "`r1_ppg`: reading with its PPG", "7,200"] + mae3(load(f"{F}/r1_ppg/fixed")["metrics"]),
            [old, "hold: the reading shown unchanged", "6,946"] + mae3(g30["p1_ppg"]["hold"]),
            [old, "B1 alone", "6,946"] + mae3(g30["diff_b1"]["ppg_only"]),
            [old, "PPG2ABP alone", "6,946"] + mae3(g30["diff_ppg2abp"]["ppg_only"]),
            [old, "UniCardio alone", "6,946"] + mae3(g30["diff_unicardio"]["ppg_only"]),
            [old, "difference baseline with B1", "6,946"] + mae3(g30["diff_b1"]["metrics"]),
            [old, "difference baseline with PPG2ABP", "6,946"] + mae3(g30["diff_ppg2abp"]["metrics"]),
            [old, "difference baseline with UniCardio", "6,946"] + mae3(g30["diff_unicardio"]["metrics"]),
            [old, "`p1_num`: reading", "6,946"] + mae3(g30["p1_num"]["metrics"]),
            [old, "`p1_ppg`: reading with its PPG", "6,946"] + mae3(g30["p1_ppg"]["metrics"])]
    table("Table 25. The difference baseline, reading + F(PPG now) - F(PPG at the reading), with each PPG-only model F: "
          "the test segments (mmHg)", ["Reading", "Model", "Segments", "SBP MAE", "DBP MAE", "MAP MAE"], rows, text_columns=3)

    gaps = (1, 3, 6, 15, 30, 60, 120, 240)
    ages = ["10 s", "30 s", "1 min", "2.5 min", "5 min", "10 min", "20 min", "40 min"]
    base = [load(f"{F}/p1_ppg/past_g{g}") for g in gaps]
    rows = [["segments scored"] + [f"{d['n']:,}" for d in base],
            ["hold: the reading shown unchanged, no model"] + [num(d["hold"]["map"]["mae"]) for d in base]]
    for label, run in (("difference baseline with B1 (Table 14)", "diff_b1"), ("difference baseline with PPG2ABP", "diff_ppg2abp"),
                       ("difference baseline with UniCardio", "diff_unicardio"), ("`p1_ppg`: reading with its PPG", "p1_ppg")):
        cells_ = []
        for d0, g in zip(base, gaps):
            if (R / F / run / f"past_g{g}.json").exists():
                d = load(f"{F}/{run}/past_g{g}")
                assert d["n"] == d0["n"], (run, g)
                cells_.append(num(d["metrics"]["map"]["mae"]))
            else:
                cells_.append("–")
        rows.append([label] + cells_)
    table("Table 26. The difference baselines by the age of the newest reading, readings from the past only: MAP MAE "
          "(mmHg; – = not evaluated)", ["Age of the newest reading, at least"] + ages, rows)

    def cols(m):
        return ([num(m["sbp"]["mae"]), f"{sign(m['sbp']['me'])} ± {m['sbp']['sd']:.2f}",
                 num(m["dbp"]["mae"]), f"{sign(m['dbp']['me'])} ± {m['dbp']['sd']:.2f}", num(m["map"]["mae"])])

    rows = []
    fx = {f: load(f"{A}/{f}/fixed") for f in ("diff_b1", "diff_ppg2abp", "diff_unicardio")}
    p30 = {f: load(f"{A}/{f}/past_g30") for f in ("diff_b1", "diff_ppg2abp", "diff_unicardio", "p1_ppg")}
    assert all(d["n"] == 666 for d in fx.values()) and all(d["n"] == 365 for d in p30.values())
    cal, old = "random segment of the calibration set", "newest, at least 5 minutes old"
    for f, label in (("diff_b1", "B1"), ("diff_ppg2abp", "PPG2ABP"), ("diff_unicardio", "UniCardio")):
        rows.append(["none", f"{label} alone", "666"] + cols(fx[f]["ppg_only"]))
    for f, label in (("diff_b1", "B1"), ("diff_ppg2abp", "PPG2ABP"), ("diff_unicardio", "UniCardio")):
        rows.append([cal, f"difference baseline with {label}", "666"] + cols(fx[f]["metrics"]))
    rows.append([cal, "`r1_ppg`: reading with its PPG (Table 21)", "666"] + cols(load(f"{A}/r1_ppg/fixed")["metrics"]))
    rows.append([old, "hold: the reading shown unchanged", "365"] + cols(p30["p1_ppg"]["hold"]))
    for f, label in (("diff_b1", "B1"), ("diff_ppg2abp", "PPG2ABP"), ("diff_unicardio", "UniCardio")):
        rows.append([old, f"difference baseline with {label}", "365"] + cols(p30[f]["metrics"]))
    rows.append([old, "`p1_ppg`: reading with its PPG (Table 22)", "365"] + cols(p30["p1_ppg"]["metrics"]))
    table("Table 27. PulseDB's AAMI test with the models of other groups (mmHg; ME = mean error, SD of the error)",
          ["Reading", "Model", "Segments", "SBP MAE", "SBP ME ± SD", "DBP MAE", "DBP ME ± SD", "MAP MAE"], rows, text_columns=3)

    rp = load("outside_repro/unicardio_own_data")
    paper = rp["paper_table1_ppg_to_bp"]["UniCardio"]
    rows = [["its paper, Table 1", "–", "–", "–", num(paper["mae"]), num(paper["rmse"]), num(paper["min_mae"])] + ["–"] * 6]
    for key, data, sampler in (("A batch.pth, 50-step (their test script)", "their test batch (`batch.pth`)", "50 steps"),
                               ("A batch.pth, 6-step, borrow 0", "their test batch (`batch.pth`)", "6 steps"),
                               ("B their test split, 6-step", "their test split", "6 steps"),
                               ("C our test, first 4 s, 6-step (their const)", "our test, first 4 s of each segment", "6 steps")):
        m = rp["runs"][key]
        const = m["const_mae_with_our_train_const"]["map"] if key.startswith("C") else m["map"]["const_mae"]
        rows.append([data, f"{m['n']:,}", sampler, str(m["draws"]), num(m["wave_mae"]), num(m["wave_rmse"]),
                     num(m["wave_min_mae_1s"]), num(m["wave_mae_flat_const"]), num(m["sbp"]["mae"]), num(m["dbp"]["mae"]),
                     num(m["map"]["mae"]), num(m["map"]["r"]), num(const)])
    table("Table 28. UniCardio's released weights through our code (p2a/outside.py) on its authors' own data and on ours: "
          "4 s windows (mmHg)",
          ["Data", "Windows", "Sampler", "Draws", "Waveform MAE", "Waveform RMSE", "Waveform MAE, shift up to 1 s",
           "Flat line at their training MAP", "SBP MAE", "DBP MAE", "MAP MAE", "MAP r",
           "MAP MAE of the training mean (C: ours)"],
          rows)


if __name__ == "__main__":
    first_round()
    second_round()
    input_tests()
    general_model()
    reference_model()
    generators()
    cuff_error()
    shape()
    aami()
    outside_models()
