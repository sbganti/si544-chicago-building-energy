"""
SI 544 Final Project - Does building age predict energy use intensity in Chicago buildings?
Reproducible script: download -> clean -> models -> diagnostics -> figures -> verification checks.

Run:  python analysis.py        (needs pandas, numpy, scipy, statsmodels, matplotlib)
Data: City of Chicago "Chicago Energy Benchmarking", Socrata dataset xq83-jr8c
      https://data.cityofchicago.org/Environment-Sustainable-Development/Chicago-Energy-Benchmarking/xq83-jr8c
      This script downloads reporting year 2021 into data/chicago_energy_2021.csv if it is not there yet.
Outputs: figures/*.png, output/results.json, output/log.txt
"""
import os, json, urllib.request
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(f"{HERE}/data", exist_ok=True)
os.makedirs(f"{HERE}/figures", exist_ok=True)
os.makedirs(f"{HERE}/output", exist_ok=True)
CSV = f"{HERE}/data/chicago_energy_2021.csv"
URL = ("https://data.cityofchicago.org/resource/xq83-jr8c.csv"
       "?$limit=50000&data_year=2021")
LOG = open(f"{HERE}/output/log.txt", "w")
R = {}  # results for the report


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.write(s + "\n")


# ------------------------------------------------------------------ 1. data
if not os.path.exists(CSV):
    urllib.request.urlretrieve(URL, CSV)
raw = pd.read_csv(CSV)
say("Rows downloaded for data_year 2021:", len(raw), "| unique building ids:", raw["id"].nunique())

# ------------------------------------------------------------------ 2. cleaning (every step counted)
EUI, YB, GFA, PT = ("site_eui_kbtu_sq_ft", "year_built",
                    "gross_floor_area_buildings_sq_ft", "primary_property_type")
steps = []
d = raw.copy()
steps.append(("Rows for reporting year 2021 (one row per property id)", len(d)))
n = len(d); d = d[d[EUI].notna()]; steps.append(("Removed: Site EUI missing (not submitted / exempt)", n - len(d)))
n = len(d); d = d[d[EUI] > 0]; steps.append(("Removed: Site EUI zero or negative", n - len(d)))
n = len(d); d = d[d[YB].notna()]; steps.append(("Removed: year built missing", n - len(d)))
n = len(d); d = d[d[GFA].notna() & d[PT].notna()]; steps.append(("Removed: floor area or property type missing", n - len(d)))
n = len(d); d = d[(d[YB] >= 1800) & (d[YB] <= 2021)]; steps.append(("Removed: implausible year built (<1800 or >2021)", n - len(d)))
LOW, HIGH = 5, 1000   # chosen before fitting: <5 is not believable for a heated Chicago building; >1000 is ~10x the median
n = len(d); d = d[(d[EUI] >= LOW) & (d[EUI] <= HIGH)]; steps.append((f"Removed: extreme Site EUI (<{LOW} or >{HIGH} kBtu/sq ft)", n - len(d)))
MINTYPE = 20
counts = d[PT].value_counts()
keep = counts[counts >= MINTYPE].index
rare = counts[counts < MINTYPE]
n = len(d); d = d[d[PT].isin(keep)]; steps.append((f"Removed: rare property types (<{MINTYPE} buildings; {len(rare)} types)", n - len(d)))
steps.append(("Buildings analysed", len(d)))
for s, k in steps:
    say(f"  {s}: {k}")
R["cleaning_steps"] = steps
R["rare_types_removed"] = {k: int(v) for k, v in rare.items()}

d = d.copy()
d["log_eui"] = np.log(d[EUI])
d["decade_num"] = (d[YB] - 1900) / 10.0      # 1 unit = one decade; 0 = year 1900
d["log_gfa"] = np.log(d[GFA])
d["ptype"] = d[PT].astype(str)
d["ptype"] = pd.Categorical(d["ptype"], categories=["Multifamily Housing"] + sorted(set(d["ptype"]) - {"Multifamily Housing"}))
R["n"] = len(d)
say("\nProperty types kept:\n", d["ptype"].value_counts().to_string())
say("\nSummary:\n", d[[EUI, YB, GFA]].describe().round(1).to_string())
R["eui_median"] = float(d[EUI].median()); R["eui_iqr"] = [float(d[EUI].quantile(.25)), float(d[EUI].quantile(.75))]
R["yb_median"] = float(d[YB].median())
R["gfa_median"] = float(d[GFA].median())

# ------------------------------------------------------------------ 3. models
m1 = smf.ols("log_eui ~ decade_num + log_gfa", data=d).fit()
m2 = smf.ols("log_eui ~ decade_num + log_gfa + C(ptype)", data=d).fit()
m0 = smf.ols("log_eui ~ decade_num", data=d).fit()   # age alone, for context


def pct(b):  # log-scale coefficient -> percent change
    return 100 * (np.exp(b) - 1)


def summarize(m, name):
    b = m.params["decade_num"]; ci = m.conf_int().loc["decade_num"]
    out = dict(model=name, b=float(b), se=float(m.bse["decade_num"]), p=float(m.pvalues["decade_num"]),
               ci=[float(ci[0]), float(ci[1])], pct=float(pct(b)), pct_ci=[float(pct(ci[0])), float(pct(ci[1]))],
               r2=float(m.rsquared), adj_r2=float(m.rsquared_adj), aic=float(m.aic), bic=float(m.bic), rse=float(np.sqrt(m.scale)), n=int(m.nobs))
    say(f"\n{name}: age coef {b:.4f} (SE {m.bse['decade_num']:.4f}), per decade {out['pct']:.2f}% "
        f"[{out['pct_ci'][0]:.2f}, {out['pct_ci'][1]:.2f}], p={out['p']:.3g}; "
        f"AIC={out['aic']:.1f}, BIC={out['bic']:.1f}, R2={out['r2']:.3f}, adjR2={out['adj_r2']:.3f}, resid SE={out['rse']:.3f}")
    return out


R["m0"] = summarize(m0, "Model 0: age only")
R["m1"] = summarize(m1, "Model 1: age + floor area")
R["m2"] = summarize(m2, "Model 2: age + floor area + property type")
R["area_pct_doubling_m2"] = float(100 * (2 ** m2.params["log_gfa"] - 1))
R["area_ci_m2"] = [float(x) for x in m2.conf_int().loc["log_gfa"]]
R["area_p_m2"] = float(m2.pvalues["log_gfa"])
R["area_pct_doubling_m1"] = float(100 * (2 ** m1.params["log_gfa"] - 1))
R["intercept_m2"] = float(m2.params["Intercept"])
say("Floor area coef M1:", round(m1.params["log_gfa"], 4), " M2:", round(m2.params["log_gfa"], 4))
# property type effects relative to multifamily
tt = m2.params.filter(like="C(ptype)")
tci = m2.conf_int().loc[tt.index]
R["type_effects"] = {k.split("T.")[1].rstrip("]"): [float(pct(v)), float(pct(tci.loc[k, 0])), float(pct(tci.loc[k, 1]))] for k, v in tt.items()}
say("Type effects (% vs multifamily):", {k: round(v[0], 1) for k, v in R["type_effects"].items()})

# non-linearity check: each decade as its own group (indicator variables)
d["decade_cat"] = (np.floor(d[YB] / 10) * 10).astype(int)
d["decade_cat2"] = d["decade_cat"].clip(lower=1880, upper=2010)
m2c = smf.ols("log_eui ~ C(decade_cat2) + log_gfa + C(ptype)", data=d).fit()
dec = m2c.params.filter(like="decade_cat2")
R["decade_means"] = {int(k.split("T.")[1].rstrip("]")): float(pct(v)) for k, v in dec.items()}  # vs 1880s
say("Decade effects vs 1880-89 (%), Model 2:", {k: round(v, 1) for k, v in R["decade_means"].items()})
# age effect within the three biggest types
for t in ["Multifamily Housing", "Office", "K-12 School"]:
    s = d[d["ptype"] == t]
    mm = smf.ols("log_eui ~ decade_num + log_gfa", data=s).fit()
    R[f"within_{t}"] = dict(n=int(len(s)), pct=float(pct(mm.params["decade_num"])), p=float(mm.pvalues["decade_num"]),
                           ci=[float(pct(x)) for x in mm.conf_int().loc["decade_num"]])
    say(f"Within {t}: n={len(s)}, per decade {pct(mm.params['decade_num']):.2f}% p={mm.pvalues['decade_num']:.3g}")

# sensitivity: no extreme-value removal, different thresholds, rare types kept as 'Other'
def refit(df, label):
    a = smf.ols("log_eui ~ decade_num + log_gfa", data=df).fit()
    b = smf.ols("log_eui ~ decade_num + log_gfa + C(ptype)", data=df).fit()
    r = dict(label=label, n=int(len(df)), m1=float(pct(a.params["decade_num"])), m2=float(pct(b.params["decade_num"])),
             m2_ci=[float(pct(x)) for x in b.conf_int().loc["decade_num"]])
    say(f"Sensitivity [{label}] n={r['n']}: Model1 {r['m1']:.2f}%/decade, Model2 {r['m2']:.2f}%/decade CI {r['m2_ci'][0]:.2f},{r['m2_ci'][1]:.2f}")
    return r
sens = []
base = raw[raw[EUI].notna() & (raw[EUI] > 0) & raw[YB].notna() & raw[GFA].notna() & raw[PT].notna()].copy()
base["log_eui"] = np.log(base[EUI]); base["decade_num"] = (base[YB] - 1900) / 10; base["log_gfa"] = np.log(base[GFA]); base["ptype"] = base[PT]
sens.append(refit(base[base[PT].map(base[PT].value_counts()) >= MINTYPE], "no extreme-EUI exclusion"))
b2 = base[(base[EUI] >= 10) & (base[EUI] <= 500)]
sens.append(refit(b2[b2[PT].map(b2[PT].value_counts()) >= MINTYPE], "stricter EUI window 10-500"))
oth = base[(base[EUI] >= LOW) & (base[EUI] <= HIGH)].copy()
vc = oth[PT].value_counts(); oth.loc[oth[PT].map(vc) < MINTYPE, "ptype"] = "Other (rare types pooled)"
sens.append(refit(oth, "rare types pooled as 'Other' instead of dropped"))
R["sensitivity"] = sens

# ------------------------------------------------------------------ 4. diagnostics
infl = m2.get_influence()
d["fitted"] = m2.fittedvalues; d["resid"] = m2.resid
d["cooks"] = infl.cooks_distance[0]; d["lev"] = infl.hat_matrix_diag
R["max_cooks"] = float(d["cooks"].max()); R["n_cooks_gt_4n"] = int((d["cooks"] > 4 / len(d)).sum())
say("\nMax Cook's D %.3f; rows with Cook's D > 4/n: %d" % (R["max_cooks"], R["n_cooks_gt_4n"]))
# does dropping the most influential 1% change the answer?
top = d.sort_values("cooks", ascending=False).head(int(0.01 * len(d))).index
m2_trim = smf.ols("log_eui ~ decade_num + log_gfa + C(ptype)", data=d.drop(top)).fit()
R["m2_trim_pct"] = float(pct(m2_trim.params["decade_num"])); R["m2_trim_ci"] = [float(pct(x)) for x in m2_trim.conf_int().loc["decade_num"]]
say("Model 2 age effect without top 1%% Cook's D rows: %.2f%% [%.2f, %.2f]" % (R["m2_trim_pct"], *R["m2_trim_ci"]))

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C1, C2 = "#1b6ca8", "#c4561c"

# Fig 1: distributions
fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
ax[0].hist(d[EUI], bins=60, color=C1); ax[0].set_xlabel("Site EUI (kBtu/sq ft)"); ax[0].set_ylabel("Buildings")
ax[1].hist(d["log_eui"], bins=60, color=C1); ax[1].set_xlabel("log(Site EUI)")
fig.tight_layout(); fig.savefig(f"{HERE}/figures/fig1_eui_distribution.png", dpi=200); plt.close(fig)

# Fig 2: EUI by decade (boxplot) + binned means
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.5, 1]})
dd = d.copy(); dd["dec"] = dd["decade_cat2"]
groups = [g["log_eui"].values for _, g in dd.groupby("dec")]
ax[0].boxplot(groups, tick_labels=[f"{k}s" if k > 1880 and k < 2010 else ("<1890" if k == 1880 else "2010+") for k in sorted(dd["dec"].unique())],
              showfliers=False, patch_artist=True, boxprops=dict(facecolor="#cfe0ee"), medianprops=dict(color=C2))
ax[0].set_ylabel("log(Site EUI)"); ax[0].set_xlabel("Decade built"); ax[0].tick_params(axis="x", labelsize=7, rotation=45)
ax[0].set_title("Raw pattern by decade", fontsize=9)
# adjusted: decade effects from m2c
labs = sorted(dd["dec"].unique()); eff = [0] + [R["decade_means"][k] for k in labs[1:]]
ax[1].plot(range(len(labs)), eff, "o-", color=C2); ax[1].axhline(0, color="grey", lw=.6)
ax[1].set_xticks(range(len(labs))); ax[1].set_xticklabels(["<1890" if k == 1880 else ("2010+" if k == 2010 else str(k)) for k in labs], rotation=60, fontsize=7)
ax[1].set_ylabel("% difference vs 1880s"); ax[1].set_title("Adjusted (Model 2, decades as groups)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{HERE}/figures/fig2_eui_by_decade.png", dpi=200); plt.close(fig)

# Fig 3: coefficient comparison
fig, ax = plt.subplots(figsize=(4.6, 1.9))
for i, (k, c) in enumerate([("m0", "grey"), ("m1", C1), ("m2", C2)]):
    r = R[k]; ax.errorbar(r["pct"], 2 - i, xerr=[[r["pct"] - r["pct_ci"][0]], [r["pct_ci"][1] - r["pct"]]], fmt="o", color=c, capsize=3)
ax.set_yticks([2, 1, 0]); ax.set_yticklabels(["Age only", "+ floor area", "+ floor area + type"]); ax.axvline(0, color="k", lw=.6)
ax.set_xlabel("% change in site EUI per decade newer (95% CI)")
fig.tight_layout(); fig.savefig(f"{HERE}/figures/fig3_age_effect_models.png", dpi=200); plt.close(fig)

# Fig 4: diagnostics (Model 2)
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
ax[0].scatter(d["fitted"], d["resid"], s=3, alpha=.35, color=C1); ax[0].axhline(0, color=C2, lw=.8)
ax[0].set_xlabel("Fitted log(EUI)"); ax[0].set_ylabel("Residual"); ax[0].set_title("Residuals vs fitted", fontsize=9)
sm.qqplot(d["resid"], line="s", ax=ax[1], markersize=2, markerfacecolor=C1, markeredgecolor=C1, alpha=.5)
ax[1].set_title("Normal Q-Q of residuals", fontsize=9); ax[1].set_xlabel("Theoretical quantiles"); ax[1].set_ylabel("Sample quantiles")
ax[2].scatter(d["lev"], d["cooks"], s=3, alpha=.35, color=C1)
ax[2].set_xlabel("Leverage"); ax[2].set_ylabel("Cook's distance"); ax[2].set_title("Leverage vs. Cook's distance", fontsize=9)
fig.tight_layout(); fig.savefig(f"{HERE}/figures/fig4_diagnostics.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------------ 5. VERIFICATION CHECK 1: simulation with known parameters
say("\n=== VERIFICATION 1: simulation with known parameters ===")
TRUE_AGE = -0.03      # true effect: -3% (log scale) per decade newer, WITHIN property type
TRUE_AREA = -0.05
TYPE_EFFECT = {"A": 0.0, "B": 0.35, "C": -0.20}   # B ~ hospital-like (high), C ~ low
# confounding: type B buildings are older on average, so leaving type out should bias the age coefficient
def simulate(rng, n=2576):
    typ = rng.choice(list(TYPE_EFFECT), size=n, p=[.5, .25, .25])
    base_dec = np.where(typ == "B", 6.0, np.where(typ == "A", 7.5, 7.0))      # decades since 1900 (mean)
    dec = np.clip(rng.normal(base_dec, 3.0), -1.5, 12)
    lg = rng.normal(11.7, 0.8, n)
    y = 4.3 + TRUE_AGE * dec + TRUE_AREA * (lg - 11.7) + np.vectorize(TYPE_EFFECT.get)(typ) + rng.normal(0, 0.45, n)
    df = pd.DataFrame(dict(log_eui=y, decade_num=dec, log_gfa=lg, ptype=typ))
    # complication: year built is missing for 10% of types A/B and 25% of type C (not completely at random), and those rows are dropped
    pmiss = np.where(typ == "C", 0.25, 0.10)
    return df[rng.random(n) > pmiss]
rng = np.random.default_rng(544)
sim = simulate(rng)
s1 = smf.ols("log_eui ~ decade_num + log_gfa", data=sim).fit()
s2 = smf.ols("log_eui ~ decade_num + log_gfa + C(ptype)", data=sim).fit()
for nm, s in [("Sim Model 1 (no type)", s1), ("Sim Model 2 (with type)", s2)]:
    ci = s.conf_int().loc["decade_num"]
    say(f"  {nm}: age coef {s.params['decade_num']:.4f}  95% CI [{ci[0]:.4f}, {ci[1]:.4f}]  (true {TRUE_AGE})  | area coef {s.params['log_gfa']:.4f} (true {TRUE_AREA})")
R["sim"] = dict(n=int(len(sim)), m1=[float(s1.params["decade_num"])] + [float(x) for x in s1.conf_int().loc["decade_num"]],
                m2=[float(s2.params["decade_num"])] + [float(x) for x in s2.conf_int().loc["decade_num"]],
                area_m2=float(s2.params["log_gfa"]), typeB=float(s2.params["C(ptype)[T.B]"]), typeC=float(s2.params["C(ptype)[T.C]"]))
say(f"  Sim Model 2 type effects: B {s2.params['C(ptype)[T.B]']:.3f} (true 0.35), C {s2.params['C(ptype)[T.C]']:.3f} (true -0.20)")
# repeat 1000 times: bias and CI coverage
est1, est2, cov1, cov2 = [], [], [], []
rng2 = np.random.default_rng(2026)
for _ in range(1000):
    sd = simulate(rng2)
    a = smf.ols("log_eui ~ decade_num + log_gfa", data=sd).fit(); b = smf.ols("log_eui ~ decade_num + log_gfa + C(ptype)", data=sd).fit()
    est1.append(a.params["decade_num"]); est2.append(b.params["decade_num"])
    ca, cb = a.conf_int().loc["decade_num"], b.conf_int().loc["decade_num"]
    cov1.append(ca[0] <= TRUE_AGE <= ca[1]); cov2.append(cb[0] <= TRUE_AGE <= cb[1])
R["sim_rep"] = dict(mean1=float(np.mean(est1)), mean2=float(np.mean(est2)), cov1=float(np.mean(cov1)), cov2=float(np.mean(cov2)))
say(f"  1000 repeats: mean age coef Model1 {np.mean(est1):.4f}, Model2 {np.mean(est2):.4f}; 95% CI covers truth {np.mean(cov1):.1%} (M1) vs {np.mean(cov2):.1%} (M2)")

# ------------------------------------------------------------------ 6. VERIFICATION CHECK 2: hand-scale trace of 12 rows
say("\n=== VERIFICATION 2: hand-scale trace, 12 rows ===")
rows = d.sample(12, random_state=544).sort_index()
beta = m2.params
b0, bd, bg = beta["Intercept"], beta["decade_num"], beta["log_gfa"]
tr = []
for idx, r in rows.iterrows():
    typ_term = 0.0 if r["ptype"] == "Multifamily Housing" else beta[f"C(ptype)[T.{r['ptype']}]"]
    # the same steps I did by hand: log(area), decades, then the model equation
    lg = np.log(r[GFA]); dec = (r[YB] - 1900) / 10
    fit = b0 + bd * dec + bg * lg + typ_term
    actual = np.log(r[EUI])
    tr.append(dict(row=int(idx), type=r["ptype"], year=int(r[YB]), gfa=int(r[GFA]), eui=float(r[EUI]), dec=dec, lg=lg, fit_hand=fit,
                   fit_code=float(m2.fittedvalues[idx]), actual=actual, res_hand=actual - fit, res_code=float(m2.resid[idx])))
tr = pd.DataFrame(tr)
say(tr.round(4).to_string(index=False))
sse12 = float((tr["res_hand"] ** 2).sum())
rmse12_hand = float(np.sqrt(sse12 / 12))
# the code's number for the same 12 rows:
rmse12_code = float(np.sqrt(np.mean(m2.resid[rows.index] ** 2)))
say(f"  Hand: sum of squared residuals = {sse12:.4f}; RMSE (12 rows) = sqrt({sse12:.4f}/12) = {rmse12_hand:.4f}")
say(f"  Code (m2.resid on same rows): RMSE = {rmse12_code:.4f}; max |fit_hand - fit_code| = {np.abs(tr['fit_hand'] - tr['fit_code']).max():.2e}")
# full-model residual standard error (uses n-p denominator)
rse_full = float(np.sqrt(m2.scale)); rmse_full_n = float(np.sqrt(np.mean(m2.resid ** 2)))
say(f"  Full data: sqrt(SSE/n)={rmse_full_n:.4f} vs residual standard error sqrt(SSE/(n-p))={rse_full:.4f} (n={int(m2.nobs)}, p={int(m2.df_model)+1})")
# percent-change by hand for the age coefficient
say(f"  Age: coef {bd:.5f} -> exp(coef)-1 = {np.exp(bd)-1:.5f} ({100*(np.exp(bd)-1):.3f}%), whereas 100*coef = {100*bd:.3f}%")
R["trace"] = dict(rows=tr.round(4).to_dict("records"), sse12=sse12, rmse12_hand=rmse12_hand, rmse12_code=rmse12_code,
                  rse_full=rse_full, rmse_full_n=rmse_full_n, p=int(m2.df_model) + 1)
tr.to_csv(f"{HERE}/output/hand_trace_12_rows.csv", index=False)

# ------------------------------------------------------------------ 6b. SENSITIVITY: single-building rows only
# some rows are properties with several buildings (of_buildings > 1): does the answer change without them?
multi = int((d["of_buildings"] > 1).sum()); single = d[d["of_buildings"] <= 1]
a_ = smf.ols("log_eui ~ decade_num + log_gfa + C(ptype)", data=single).fit()
R["multi_rows"] = multi
R["single_only"] = dict(n=int(len(single)), pct=float(pct(a_.params["decade_num"])), ci=[float(pct(x)) for x in a_.conf_int().loc["decade_num"]], p=float(a_.pvalues["decade_num"]))
say(f"  Rows with of_buildings > 1: {multi}. Model 2 on single-building rows only: n={len(single)}, {R['single_only']['pct']:.2f}% per decade, CI {R['single_only']['ci'][0]:.2f}, {R['single_only']['ci'][1]:.2f}, p={R['single_only']['p']:.3g}")

# ------------------------------------------------------------------ 7. other numbers used in the report
R["n_total_2021"] = int(len(raw)); R["by_status"] = raw["reporting_status"].value_counts().to_dict()
tmed = d.groupby("ptype", observed=True).agg(n=(EUI, "size"), eui=(EUI, "median"), yb=(YB, "median")).sort_values("eui")
R["type_table"] = tmed.round(1).reset_index().to_dict("records"); say("\n" + tmed.round(1).to_string())
# who is excluded: do missing-EUI buildings differ in age?
miss = raw[raw[EUI].isna() & raw[YB].notna()]
R["miss_eui_median_year"] = float(miss[YB].median()); R["has_eui_median_year"] = float(raw[raw[EUI].notna()][YB].median())
R["miss_eui_n_with_year"] = int(len(miss))
say(f"Median year built, buildings with no EUI: {R['miss_eui_median_year']:.0f} (n={len(miss)}), with EUI: {R['has_eui_median_year']:.0f}")
say("Rare types removed:", R["rare_types_removed"])
json.dump(R, open(f"{HERE}/output/results.json", "w"), indent=1, default=str)
LOG.close()
