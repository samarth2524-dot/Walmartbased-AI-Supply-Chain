"""Trains demand, ETA and delay models; writes models/*.joblib and models/metrics.json.   python -m nexus.train"""
import json, time, joblib, numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor as HGB, RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (r2_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix)
from sklearn.inspection import permutation_importance
from . import data
MD = data.ROOT / "models"; MD.mkdir(exist_ok=True)
FEATS = ["lag7", "lag14", "lag28", "r7", "r28", "dow", "month", "dom", "price", "price_chg", "snap", "event", "store_c", "item_c"]
LF = ["dist", "hour", "dow", "weather", "traffic", "load", "age"]; SPD = np.array([1, .88, .65])

_RAW = None
def get_raw():
    global _RAW
    if _RAW is None:
        raw, src = data.load(); raw = raw.drop_duplicates(["date", "store_id", "item_id"]).copy()
        raw["sales"] = raw.sales.clip(lower=0); raw["price"] = raw.price.fillna(raw.price.median()); _RAW = (raw, src)
    return _RAW[0].copy(), _RAW[1]

def score(y, p, scale=None):
    y, p = np.asarray(y, float), np.asarray(p, float); e = y - p
    d = dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()), WAPE=np.abs(e).sum() / max(y.sum(), 1),
             SMAPE=np.mean(2 * np.abs(e) / np.maximum(np.abs(y) + np.abs(p), 1e-9)), Bias=e.mean() / max(y.mean(), 1e-9), R2=r2_score(y, p))
    if scale: d["RMSSE"] = d["RMSE"] / scale
    return {k: float(v) for k, v in d.items()}

def make(df):  # all lag/rolling features use shift(>=1): no leakage from the target day
    d = df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True); k = [d.store_id, d.item_id]; g = d.groupby(k).sales
    for l in (7, 14, 28): d[f"lag{l}"] = g.shift(l)
    d["r7"] = g.transform(lambda x: x.shift(1).rolling(7).mean()); d["r28"] = g.transform(lambda x: x.shift(1).rolling(28).mean())
    d["price_chg"] = (d.price / d.groupby(k).price.transform(lambda x: x.shift(1).rolling(28, min_periods=1).mean())).fillna(1)
    d["dow"], d["month"], d["dom"] = d.date.dt.dayofweek, d.date.dt.month, d.date.dt.day
    d["store_c"] = d.store_id.map({s: i for i, s in enumerate(data.STORES)}); d["item_c"] = d.item_id.astype("category").cat.codes
    return d

def train_demand():
    raw, src = get_raw()
    last = raw.date.max(); nd = last + pd.Timedelta(days=1)
    fut = raw.sort_values("date").groupby(["store_id", "item_id"]).tail(1)[["store_id", "item_id", "price"]].assign(date=nd, sales=0, snap=0, event=0)
    d = make(pd.concat([raw, fut], ignore_index=True)); nxt = d[d.date == nd]; d = d[d.date <= last].dropna(subset=FEATS)
    H = pd.Timedelta(days=28); ts = last - H + pd.Timedelta(days=1); vs = ts - H
    tr, va, te, trva = d[d.date < vs], d[(d.date >= vs) & (d.date < ts)], d[d.date >= ts], d[d.date < ts]  # chronological split
    scale = float(np.sqrt((tr.groupby(["store_id", "item_id"]).sales.diff().dropna() ** 2).mean()))
    tune = []
    for lr in (.05, .1):
        for dep in (6, None):
            m = HGB(learning_rate=lr, max_depth=dep, max_iter=200, random_state=0).fit(tr[FEATS], tr.sales)
            tune.append(dict(learning_rate=lr, max_depth=dep, val_WAPE=score(va.sales, m.predict(va[FEATS]))["WAPE"]))
    bp = min(tune, key=lambda r: r["val_WAPE"]); bp = dict(learning_rate=bp["learning_rate"], max_depth=bp["max_depth"])
    vm = HGB(max_iter=200, random_state=0, **bp).fit(tr[FEATS], tr.sales); vd = va.assign(p=vm.predict(va[FEATS])).groupby("date")[["sales", "p"]].sum()
    sigma = float((vd.sales - vd.p).std())
    cands = {"Linear Regression": LinearRegression(), "Random Forest": RandomForestRegressor(60, max_samples=.3, min_samples_leaf=5, n_jobs=-1, random_state=0),
             "HistGradientBoosting (tuned)": HGB(max_iter=200, random_state=0, **bp)}
    try:
        import lightgbm as lgb; cands["LightGBM"] = lgb.LGBMRegressor(n_estimators=300, learning_rate=bp["learning_rate"], verbose=-1, random_state=0)
    except Exception: pass
    res = [dict(model="Naive (lag7 baseline)", **score(te.sales, te.lag7, scale))]; fitted = {}
    for n, m in cands.items():
        m.fit(trva[FEATS], trva.sales); fitted[n] = m; res.append(dict(model=n, **score(te.sales, np.clip(m.predict(te[FEATS]), 0, None), scale)))
    res.sort(key=lambda r: r["WAPE"]); best = res[0]["model"]; bm = fitted.get(best)
    pred = (lambda f: np.clip(bm.predict(f[FEATS]), 0, None)) if bm else (lambda f: f.lag7.values)
    q = {a: HGB(loss="quantile", quantile=a, max_iter=100, random_state=0, **bp).fit(trva[FEATS], trva.sales) for a in (.1, .9)}
    cov = float(((te.sales >= q[.1].predict(te[FEATS])) & (te.sales <= q[.9].predict(te[FEATS]))).mean())
    agg = te.assign(p=pred(te)).groupby("date")[["sales", "p"]].sum(); hist = d[(d.date < ts) & (d.date >= ts - pd.Timedelta(days=42))].groupby("date").sales.sum()
    imp = []
    if bm is not None:
        s = te.sample(min(4000, len(te)), random_state=0); r = permutation_importance(bm, s[FEATS], s.sales, n_repeats=3, scoring="neg_mean_absolute_error", random_state=0)
        imp = sorted([[f, float(v)] for f, v in zip(FEATS, r.importances_mean)], key=lambda x: -x[1])
    nxt = nxt.assign(p=pred(nxt)); sf = nxt.groupby("store_id").p.sum().round(1).to_dict()
    joblib.dump(dict(model=bm, name=best, feats=FEATS), MD / "demand_best.joblib"); json.dump(sf, open(MD / "store_forecast.json", "w"))
    return dict(source=src, n_rows=int(len(d)), n_series=int(d.groupby(["store_id", "item_id"]).ngroups), split=dict(train_end=str(vs.date()), val_end=str(ts.date()), test_end=str(last.date())),
                models=res, best=best, tuning=tune, best_params=bp, interval_coverage_q10_q90=cov, sigma=sigma,
                chart=dict(hist_dates=[str(x.date()) for x in hist.index], hist=hist.tolist(), dates=[str(x.date()) for x in agg.index], actual=agg.sales.tolist(), pred=agg.p.tolist()),
                importance=imp, next_day_by_store=sf)

def logistics_data(n=40000, seed=1):
    r = np.random.default_rng(seed)
    d = pd.DataFrame(dict(dist=r.uniform(20, 1800, n), hour=r.integers(0, 24, n), dow=r.integers(0, 7, n), weather=r.choice(3, n, p=[.7, .22, .08]),
                          traffic=r.beta(2, 3, n), load=r.uniform(.1, 1, n), age=r.integers(0, 12, n)))
    sp = 65 * (1 - .35 * d.traffic) * SPD[d.weather] * (1 - .01 * d.age) * (1 - .06 * d.load)
    d["actual_h"] = d.dist / sp * r.lognormal(0, .08, n) + .5 * ((d.hour >= 7) & (d.hour <= 9)); d["delayed"] = (d.actual_h > d.dist / 65 * 1.2 + .25).astype(int)
    return d

def train_logistics():
    d = logistics_data(); k = int(len(d) * .8); tr, te = d[:k], d[k:]; out = {}
    reg = {"Linear Regression": LinearRegression(), "HistGradientBoosting": HGB(max_iter=300, random_state=0)}
    rr = []
    for n, m in reg.items():
        m.fit(tr[LF], tr.actual_h); p = m.predict(te[LF]); rr.append(dict(model=n, MAE_hours=float(np.abs(te.actual_h - p).mean()), RMSE_hours=float(np.sqrt(((te.actual_h - p) ** 2).mean())), R2=float(r2_score(te.actual_h, p))))
    rb = min(rr, key=lambda r: r["MAE_hours"])["model"]; joblib.dump(reg[rb], MD / "eta_model.joblib")
    clf = {"Logistic Regression": LogisticRegression(max_iter=1000), "Random Forest": RandomForestClassifier(150, min_samples_leaf=5, n_jobs=-1, random_state=0)}
    cr = []
    for n, m in clf.items():
        m.fit(tr[LF], tr.delayed); p = m.predict(te[LF]); pp = m.predict_proba(te[LF])[:, 1]
        cr.append(dict(model=n, Accuracy=float(accuracy_score(te.delayed, p)), Precision=float(precision_score(te.delayed, p)), Recall=float(recall_score(te.delayed, p)), F1=float(f1_score(te.delayed, p)), ROC_AUC=float(roc_auc_score(te.delayed, pp)), confusion=confusion_matrix(te.delayed, p).tolist()))
    cb = max(cr, key=lambda r: r["ROC_AUC"])["model"]; joblib.dump(clf[cb], MD / "delay_model.joblib")
    return dict(eta=dict(models=rr, best=rb), delay=dict(models=cr, best=cb, positive_rate=float(d.delayed.mean())), rows=len(d), note="Logistics data is SIMULATED (no public truck telemetry).")

def train_all():
    t = time.time(); m = dict(demand=train_demand(), logistics=train_logistics(), market=train_market(), trained_at=time.strftime("%Y-%m-%d %H:%M:%S"), version=int(t))
    m["seconds"] = round(time.time() - t, 1); json.dump(m, open(MD / "metrics.json", "w"), indent=1); return m

# ---------------- Market predictor: 28-day recursive multi-horizon forecast per state + network, plus price/season insights
MF = ["t", "dow", "month", "dom", "event", "snap", "price_idx", "lag7", "lag14", "lag28", "r7", "r28"]
def _mrow(h, i, dt, t, ev, sn, pi):
    return [t, dt.dayofweek, dt.month, dt.day, ev, sn, pi, h[i - 7], h[i - 14], h[i - 28], float(np.mean(h[i - 7:i])), float(np.mean(h[i - 28:i]))]

def _series(raw):
    raw = raw.assign(state=raw.store_id.str[:2], pidx=raw.price / raw.groupby(["store_id", "item_id"]).price.transform("mean"))
    g = raw.groupby(["state", "date"]).agg(sales=("sales", "sum"), ev=("event", "max"), sn=("snap", "max"), pi=("pidx", "mean")).reset_index()
    out = {"ALL": raw.groupby("date").agg(sales=("sales", "sum"), ev=("event", "max"), sn=("snap", "mean"), pi=("pidx", "mean")).reset_index().sort_values("date")}
    for s, d in g.groupby("state"): out[s] = d.sort_values("date").reset_index(drop=True)
    return raw, out

def _mfit(kind, S, end):
    if kind == "Seasonal naive": return None
    s, d = S.sales.values.astype(float), S.date.values
    X = [_mrow(s, i, pd.Timestamp(d[i]), i, S.ev.values[i], S.sn.values[i], S.pi.values[i]) for i in range(28, end)]
    m = LinearRegression() if kind == "Linear Regression" else HGB(max_iter=200, learning_rate=.05, max_depth=4, random_state=0)
    return m.fit(pd.DataFrame(X, columns=MF), s[28:end])

def _mforecast(kind, m, S, end, H):
    h = list(S.sales.values[:end].astype(float)); last = pd.Timestamp(S.date.values[end - 1]); pf = float(S.pi.values[max(0, end - 28):end].mean())
    for k in range(H):  # calendar flags come from 364 days earlier (same weekday); future price index = recent mean
        i = end + k; j = i - 364
        if kind == "Seasonal naive": p = h[i - 7]
        else: p = m.predict(pd.DataFrame([_mrow(h, i, last + pd.Timedelta(days=k + 1), i, S.ev.values[j], S.sn.values[j], pf)], columns=MF))[0]
        h.append(max(float(p), 0.))
    return np.array(h[end:])

def train_market():
    raw, src = get_raw(); raw, SER = _series(raw); H = 28; kinds = ["Seasonal naive", "Linear Regression", "HistGradientBoosting"]; res = {k: {} for k in kinds}
    for name, S in SER.items():
        end = len(S) - H; y = S.sales.values[end:]
        for k in kinds: res[k][name] = score(y, _mforecast(k, _mfit(k, S, end), S, end, H))
    rows = sorted([dict(model=k, WAPE=res[k]["ALL"]["WAPE"], MAE=res[k]["ALL"]["MAE"], Bias=res[k]["ALL"]["Bias"], mean_state_WAPE=float(np.mean([res[k][s]["WAPE"] for s in SER if s != "ALL"]))) for k in kinds], key=lambda r: r["WAPE"])
    best = rows[0]["model"]; fc = {}
    for name, S in SER.items():
        end = len(S) - H; ph = _mforecast(best, _mfit(best, S, end), S, end, H); sig = float(np.std(S.sales.values[end:] - ph))
        pf = _mforecast(best, _mfit(best, S, len(S)), S, len(S), H); band = 1.64 * sig * (1 + .5 * np.arange(H) / H); last = pd.Timestamp(S.date.values[-1]); l28 = S.sales.values[-28:]
        fc[name] = dict(hist=S.sales.values[-56:].tolist(), forecast=pf.tolist(), lo=np.maximum(pf - band, 0).tolist(), hi=(pf + band).tolist(), dates=[str((last + pd.Timedelta(days=k + 1)).date()) for k in range(H)],
                        trend_pct=float(pf.mean() / l28.mean() - 1), total=float(pf.sum()), peak_day=str((last + pd.Timedelta(days=int(pf.argmax()) + 1)).date()), peak=float(pf.max()))
    A = SER["ALL"].copy(); A["dow"] = A.date.dt.dayofweek; A["m"] = A.date.dt.month; A["adj"] = A.sales / A.groupby("dow").sales.transform("mean")
    up = lambda col: float(A.adj[A[col] > .5].mean() / A.adj[A[col] <= .5].mean() - 1) if (A[col] > .5).any() else 0.
    r = raw.assign(y=np.log1p(raw.sales), x=np.log(raw.pidx)); g = r.groupby(["store_id", "item_id"])
    r["y"] -= g.y.transform("mean"); r["x"] -= g.x.transform("mean"); r = r.sample(min(300000, len(r)), random_state=0)
    X = np.column_stack([r.x, pd.get_dummies(r.date.dt.dayofweek, drop_first=True).values.astype(float), r.snap, r.event]); el = float(np.linalg.lstsq(X, r.y.values, rcond=None)[0][0])
    return dict(source=src, horizon=H, models=rows, best=best, per_state_WAPE={k: {s: v["WAPE"] for s, v in res[k].items()} for k in kinds}, series=fc,
                insights=dict(dow_index=(A.groupby("dow").sales.mean() / A.sales.mean()).tolist(), month_index=(A.groupby("m").adj.mean() / A.adj.mean()).round(3).to_dict(),
                              event_uplift=up("ev"), snap_uplift=up("sn"), elasticity=el,
                              note="Elasticity is an observed association (log sales vs relative price, with item-store fixed effects), not a causal estimate."),
                method="Recursive 28-day forecast; models scored on a true 28-day holdout; interval = 1.64 x holdout error std, widened with horizon (heuristic).")

def ensure_market():  # add market forecasts to an existing metrics.json without retraining everything
    f = MD / "metrics.json"
    if f.exists():
        m = json.load(open(f))
        if "market" not in m: m["market"] = train_market(); json.dump(m, open(f, "w"), indent=1)

if __name__ == "__main__":
    m = train_all(); print("source:", m["demand"]["source"], "| best demand model:", m["demand"]["best"], "| %.0fs" % m["seconds"])
    for r in m["demand"]["models"]: print("  %-30s WAPE %.3f  MAE %.2f" % (r["model"], r["WAPE"], r["MAE"]))
