"""Reproduces every number and figure in the paper from monza_laps.csv.

Usage:  python analysis.py            (numbers + figures, about 1 min)
        python analysis.py --stability (adds 50 seeds and 100 driver splits)

To check against your own merged dataset, replace monza_laps.csv with a file that
has the same columns, sorted by driver_number then lap_number. Row order matters:
the forests draw random samples of rows, so another order shifts their scores a little.
"""
import sys, os
os.makedirs("figures", exist_ok=True)
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             silhouette_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

SEED = 42
NUM = ["tyre_age", "lap_number", "track_temperature", "air_temperature", "humidity", "driver_number"]
df = pd.read_csv("data/monza_laps.csv")
y = df.lap_duration.values
X = df[NUM + ["compound"]]
out, inn, lap1 = df.is_pit_out_lap.values, df.is_pit_in_lap.values, (df.lap_number == 1).values

# ---------------------------------------------------------------- description
q1, q3 = np.percentile(y, [25, 75]); hi = q3 + 1.5 * (q3 - q1)
fast = y <= hi
clean = fast & ~out & ~lap1
ordinary = fast & ~out
print(f"n={len(y)} median={np.median(y):.2f} mean={y.mean():.2f} sd={y.std(ddof=1):.2f} "
      f"skew={df.lap_duration.skew():.2f} Q1={q1:.2f} Q3={q3:.2f} upper fence={hi:.2f}")
kind = np.select([out, inn, lap1], ["pit-out", "pit-in", "lap 1"], "other")
print("laps above fence:", dict(pd.Series(kind[~fast]).value_counts()))
print("tyre age of pit-out laps:", dict(df.tyre_age[out].value_counts()))
print("laps at tyre age 0:", int((df.tyre_age == 0).sum()), "of which pit-out", int((out & (df.tyre_age == 0)).sum()))
print("median by compound:", df.groupby("compound").lap_duration.median().round(2).to_dict())

# ---------------------------------------------------------------- tyre-age slope
def slope(mask):
    a, t = df.tyre_age.values[mask], y[mask]
    return np.polyfit(a, t, 1)[0], np.corrcoef(a, t)[0, 1]
def boot(mask, n=2000):
    rng, ids = np.random.default_rng(SEED), df.driver_number.unique()
    g = {i: np.flatnonzero(mask & (df.driver_number.values == i)) for i in ids}
    s = [np.polyfit(df.tyre_age.values[k], y[k], 1)[0]
         for k in (np.concatenate([g[i] for i in rng.choice(ids, len(ids))]) for _ in range(n))]
    return np.percentile(s, [2.5, 97.5])
hard = (df.compound == "HARD").values
SETS = [("All laps", np.ones(len(y), bool)), ("Without pit-out", ~out), ("Without pit-out, pit-in", ~out & ~inn),
        ("Without pit-out, pit-in, lap 1", ~out & ~inn & ~lap1), ("Clean", clean),
        ("Clean HARD", clean & hard), ("Clean MEDIUM", clean & ~hard)]
for n, m in SETS:
    s, r = slope(m); c = boot(m)
    print(f"{n:32s} n={m.sum():4d} slope={s:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}] r={r:+.2f}")
c = df[clean]; g = c.groupby(["driver_number", "stint_start"])
a = c.tyre_age - g.tyre_age.transform("mean"); b = c.lap_duration - g.lap_duration.transform("mean")
print(f"Within-stint slope on clean laps: {(a*b).sum()/(a*a).sum():+.3f} ({g.ngroups} stints)")

# ---------------------------------------------------------------- models
def features(scale):
    return ColumnTransformer([("n", StandardScaler() if scale else "passthrough", NUM), ("c", OneHotEncoder(), ["compound"])])
def forest(seed=SEED): return RandomForestRegressor(200, min_samples_leaf=5, random_state=seed, n_jobs=-1)
def clf(seed=SEED): return RandomForestClassifier(200, max_depth=9, class_weight="balanced", random_state=seed, n_jobs=-1)
tr, te = next(GroupShuffleSplit(1, test_size=.25, random_state=SEED).split(X, y, df.driver_number))
print("train", len(tr), "test", len(te), "held-out cars", sorted(df.driver_number.iloc[te].unique().tolist()))
models = {"Linear regression": make_pipeline(features(True), LinearRegression()),
          "Decision tree": make_pipeline(features(False), DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=SEED)),
          "Random forest": make_pipeline(features(False), forest())}
pred = {k: m.fit(X.iloc[tr], y[tr]).predict(X.iloc[te]) for k, m in models.items()}
pred["Training mean"] = np.full(len(te), y[tr].mean()); pred["Training median"] = np.full(len(te), np.median(y[tr]))
score = {}
for k, p in pred.items():
    o = ordinary[te]
    score[k] = (mean_absolute_error(y[te], p), mean_absolute_error(y[te][o], p[o]))
    print(f"{k:18s} MAE={score[k][0]:.2f} RMSE={mean_squared_error(y[te],p)**.5:.2f} R2={r2_score(y[te],p):+.2f} "
          f"| ordinary laps (n={o.sum()}) MAE={score[k][1]:.2f} | pit-out MAE={mean_absolute_error(y[te][out[te]],p[out[te]]):.1f}")
imp = permutation_importance(models["Random forest"], X.iloc[te], y[te], scoring="neg_mean_absolute_error", n_repeats=10, random_state=SEED)
print("permutation importance:", dict(zip(X.columns, imp.importances_mean.round(3))))
otr, ote = tr[ordinary[tr]], te[ordinary[te]]
p = make_pipeline(features(False), forest()).fit(X.iloc[otr], y[otr]).predict(X.iloc[ote])
print(f"forest trained on ordinary laps only: MAE={mean_absolute_error(y[ote],p):.2f} R2={r2_score(y[ote],p):.2f} "
      f"vs training median MAE={np.abs(y[ote]-np.median(y[otr])).mean():.2f}")
thr = np.percentile(y[tr], 75)
q = make_pipeline(features(False), clf()).fit(X.iloc[tr], y[tr] > thr).predict(X.iloc[te]); s = y[te] > thr
print(f"classifier threshold={thr:.3f} confusion={confusion_matrix(s,q).tolist()} acc={accuracy_score(s,q):.2f} "
      f"prec={precision_score(s,q):.2f} rec={recall_score(s,q):.2f} F1={f1_score(s,q):.2f}")
for n, m in (("pit-out", out[te]), ("pit-in", inn[te]), ("lap 1", lap1[te]), ("racing", ~(out | inn | lap1)[te])):
    print(f"   slow {n}: {int((q&s&m).sum())} of {int((s&m).sum())} caught")

# ---------------------------------------------------------------- clustering
Z = StandardScaler().fit_transform(df[["lap_duration", "tyre_age", "lap_number", "track_temperature", "air_temperature"]])
K = list(range(2, 9)); km = {k: KMeans(k, n_init=20, random_state=SEED).fit(Z) for k in K}
J = [km[k].inertia_ for k in K]; S = [silhouette_score(Z, km[k].labels_) for k in K]
print("silhouette:", dict(zip(K, np.round(S, 2))))
order = df.lap_duration.groupby(km[3].labels_).mean().sort_values(ascending=False).index
cl = pd.Series(km[3].labels_).map({v: i for i, v in enumerate(order)}).values
print(df.assign(cluster=cl).groupby("cluster")[["lap_duration", "tyre_age", "lap_number", "track_temperature", "air_temperature"]].mean().round(2)
      .assign(n=np.bincount(cl), pit_out=np.bincount(cl, out)))

# ---------------------------------------------------------------- stability
if "--stability" in sys.argv:
    A = features(False).fit_transform(X); r = []
    for sd in range(50):
        p = forest(sd).fit(A[tr], y[tr]).predict(A[te]); q = clf(sd).fit(A[tr], y[tr] > thr).predict(A[te])
        r.append((mean_absolute_error(y[te], p), r2_score(y[te], p), accuracy_score(s, q), recall_score(s, q)))
    print("50 seeds\n", pd.DataFrame(r, columns=["MAE", "R2", "accuracy", "recall"]).describe().loc[["min", "mean", "max"]].round(3))
    r = []
    for u, v in GroupShuffleSplit(100, test_size=.25, random_state=0).split(X, y, df.driver_number):
        mae = lambda p, k=slice(None): np.abs(y[v][k] - (p[k] if np.ndim(p) else p)).mean()
        p = forest().fit(A[u], y[u]).predict(A[v]); lr = make_pipeline(StandardScaler(), LinearRegression()).fit(A[u], y[u]).predict(A[v])
        dt = DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=SEED).fit(A[u], y[u]).predict(A[v])
        k = ordinary[v]; uo = u[ordinary[u]]; po = forest().fit(A[uo], y[uo]).predict(A[v])
        r.append((mae(p), mae(dt), mae(lr), mae(y[u].mean()), mae(np.median(y[u])), mae(p, k), mae(np.median(y[u]), k), mae(po, k), mae(np.median(y[uo]), k)))
    r = pd.DataFrame(r, columns=["forest", "tree", "linear", "mean", "median", "forest|ord", "median|ord", "forest_ord|ord", "median_ord|ord"])
    print("100 driver splits, MAE\n", r.describe().loc[["mean", "std"]].round(2).T)
    print("forest beats: mean", (r.forest < r["mean"]).sum(), "median", (r.forest < r["median"]).sum(), "tree", (r.forest < r.tree).sum(),
          "| linear beats mean", (r.linear < r["mean"]).sum(), "| ordinary: forest beats median", (r["forest|ord"] < r["median|ord"]).sum(),
          "| trained on ordinary: beats median", (r["forest_ord|ord"] < r["median_ord|ord"]).sum())

# ---------------------------------------------------------------- figures
INK, SEC, GRID, AX = "#191919", "#555555", "#e7e7e7", "#9a9a9a"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00a583", "#9aa3ad"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.edgecolor": AX, "axes.linewidth": .7,
    "axes.labelcolor": INK, "xtick.color": SEC, "ytick.color": SEC, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5,
    "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 8.5, "figure.constrained_layout.use": True, "pdf.fonttype": 42})
def save(f, n): f.savefig(f"figures/{n}.pdf"); plt.close(f)
def grid(ax, which="y"): ax.grid(axis=which, color=GRID, lw=.6); ax.set_axisbelow(True)
KIND = [("Pit-out laps", out, ORANGE, "o"), ("Pit-in laps", inn, BLUE, "^"), ("Lap 1", lap1, AQUA, "s")]
plain = ~(out | inn | lap1)

f, (u, v) = plt.subplots(1, 2, figsize=(6.27, 2.35), width_ratios=[1.5, 1])
u.hist(y, bins=np.arange(85, 115), color=BLUE, edgecolor="white", lw=.8); grid(u)
u.axvline(np.median(y), color=INK, lw=1.1); u.axvline(hi, color=INK, lw=1.1, ls="--")
u.text(np.median(y) - .3, 385, f"median {np.median(y):.2f} s", ha="right", fontsize=8, color=INK); u.text(hi + .4, 385, f"upper fence {hi:.2f} s", fontsize=8, color=INK)
u.set(xlabel="Lap time (s)", ylabel="Number of laps", title="(a) All 948 laps", ylim=(0, 410), xlim=(78, 115))
n = [int((~fast & m).sum()) for m in (out, inn, lap1, plain)]
v.barh(["Pit-out", "Pit-in", "Lap 1", "Other"][::-1], n[::-1], color=BLUE, height=.6)
for i, k in enumerate(n[::-1]): v.text(k + .6, i, k, va="center", fontsize=8.5, color=INK)
v.set(xlabel="Number of laps", title="(b) The 76 laps above the fence", xlim=(0, 30)); v.spines["left"].set_visible(False); v.tick_params(axis="y", length=0, labelcolor=INK)
save(f, "fig_distribution")

f, u = plt.subplots(figsize=(6.27, 2.65)); grid(u)
u.scatter(df.tyre_age[plain], y[plain], s=6, color=GREY, alpha=.55, lw=0, label="Other racing laps")
for n, m, c, k in KIND: u.scatter(df.tyre_age[m], y[m], s=24, color=c, marker=k, edgecolor="white", lw=.5, label=n, zorder=3)
xx = np.array([0, 38]); 
for m, ls, n in ((np.ones(len(y), bool), "--", "Fit, all laps (−0.077 s/lap)"), (clean, "-", "Fit, clean laps (+0.014 s/lap)")):
    u.plot(xx, np.polyval(np.polyfit(df.tyre_age[m], y[m], 1), xx), color=INK, ls=ls, lw=1.5, label=n, zorder=4)
u.set(xlabel="Tyre age (laps)", ylabel="Lap time (s)", xlim=(-1, 39), ylim=(83.5, 124)); u.legend(ncol=2, loc="upper right"); save(f, "fig_tyre_age")

f, u = plt.subplots(figsize=(6.27, 2.45)); grid(u)
for _, d in df.groupby("driver_number"): u.plot(d.lap_number, d.lap_duration, color=GREY, lw=.6, alpha=.7)
u.plot(df.groupby("lap_number").lap_duration.median(), color=INK, lw=1.7, label="Median across drivers")
for n, m, c, k in KIND: u.scatter(df.lap_number[m], y[m], s=20, color=c, marker=k, edgecolor="white", lw=.5, label=n, zorder=3)
m = (df.driver_number == 31) & (df.lap_number == 39); u.annotate("Car 31, lap 39", (39, y[m][0]), (43.6, 104), fontsize=8.5, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=SEC, lw=.7))
u.set(xlabel="Lap number", ylabel="Lap time (s)", xlim=(0, 52), ylim=(84, 119)); u.legend(ncol=4, loc="upper center", columnspacing=1.2, handletextpad=.4); save(f, "fig_race")

# correlation matrix (wind speed and pressure entries from the merged weather file)
L = ["Lap time", "Tyre age", "Lap number", "Track temp.", "Air temp.", "Humidity", "Wind speed", "Pressure"]
C = np.array([[1,-.17,-.13,.14,-.04,-.05,0,.10],[-.17,1,.63,-.45,.52,-.01,.03,-.34],[-.13,.63,1,-.71,.71,-.04,-.06,-.69],[.14,-.45,-.71,1,-.15,-.18,.12,.42],
              [-.04,.52,.71,-.15,1,-.13,.17,-.49],[-.05,-.01,-.04,-.18,-.13,1,.20,.03],[0,.03,-.06,.12,.17,.20,1,-.07],[.10,-.34,-.69,.42,-.49,.03,-.07,1]])
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list("d", ["#1757ac", "#84b9f3", "#f3f3f3", "#f5a48a", "#b3282a"])
f, u = plt.subplots(figsize=(4.3, 3.1)); M = np.where(np.tril(np.ones_like(C), -1) > 0, C, np.nan)[1:, :-1]
im = u.imshow(M, cmap=cm, vmin=-1, vmax=1, aspect="auto")
for i in range(7):
    for j in range(i + 1): u.text(j, i, f"{M[i,j]:+.2f}".replace("-", "−") if M[i, j] else "0.00", ha="center", va="center", fontsize=8, color="white" if abs(M[i, j]) > .85 else INK)
u.set_xticks(range(7), L[:-1], rotation=35, ha="right"); u.set_yticks(range(7), L[1:]); u.tick_params(length=0, labelcolor=INK); [s_.set_visible(False) for s_ in u.spines.values()]
cb = f.colorbar(im, shrink=.8, label="Pearson $r$"); cb.outline.set_visible(False); save(f, "fig_corr")

f, ax = plt.subplots(1, 2, figsize=(6.27, 2.6), sharex=True, sharey=True); o = out[te]
for u, k, t in zip(ax, ("Linear regression", "Random forest"), "ab"):
    grid(u, "both"); u.plot([84, 112], [84, 112], color=INK, ls="--", lw=1)
    u.scatter(y[te][~o], pred[k][~o], s=9, color=GREY, alpha=.6, lw=0, label="Other laps"); u.scatter(y[te][o], pred[k][o], s=26, color=ORANGE, edgecolor="white", lw=.5, label="Pit-out laps", zorder=3)
    u.set(title=f"({t}) {k}", xlabel="Actual lap time (s)", xlim=(84, 112), ylim=(84, 112))
ax[0].set_ylabel("Predicted lap time (s)"); ax[0].legend(loc="upper left"); save(f, "fig_pred")

f, u = plt.subplots(figsize=(3.35, 2.2)); grid(u, "x"); k = np.argsort(imp.importances_mean)
names = np.array(["Tyre age", "Lap number", "Track temp.", "Air temp.", "Humidity", "Driver no.", "Compound"])
u.barh(names[k], imp.importances_mean[k], xerr=imp.importances_std[k], color=BLUE, height=.62, error_kw=dict(ecolor=INK, lw=.8, capsize=2))
u.set(xlabel="Increase in test MAE (s)", xlim=(-.02, .95)); u.tick_params(axis="y", length=0, labelcolor=INK); save(f, "fig_importance")

f, (u, v, w_) = plt.subplots(1, 3, figsize=(6.27, 2.35), width_ratios=[1, 1, 1.75])
u.plot(K, J, "o-", color=BLUE, lw=1.6, ms=4.5); v.plot(K, S, "o-", color=BLUE, lw=1.6, ms=4.5); grid(u); grid(v)
u.set(title="(a) Inertia $J$", xlabel="Clusters $K$", ylim=(0, 3200)); v.set(title="(b) Silhouette", xlabel="Clusters $K$", ylim=(.32, .41)); u.set_xticks(K); v.set_xticks(K)
for a_, d in ((u, J), (v, S)): a_.plot(3, d[1], "o", ms=10, mfc="none", mec=INK, mew=1.1)
for i, (n, c, k_) in enumerate((("A: pit-out", ORANGE, "o"), ("B: earlier laps", GREY, "."), ("C: later laps", BLUE, "."))): w_.scatter(df.lap_number[cl == i], y[cl == i], s=16 if i == 0 else 10, color=c, marker=k_, lw=0, label=n, alpha=.85)
grid(w_); w_.set(title="(c) Clusters at $K=3$", xlabel="Lap number", ylabel="Lap time (s)", ylim=(84, 124)); w_.set_xlim(-1, 53); w_.legend(loc="upper right", ncol=3, columnspacing=.5, handletextpad=0, fontsize=7.5, borderaxespad=.1); save(f, "fig_clusters")
