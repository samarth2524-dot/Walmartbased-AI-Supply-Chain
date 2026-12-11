"""Data loading. Uses real Walmart M5 files if present in data/raw, otherwise a clearly-labelled synthetic stand-in."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
STORES = {"CA_1": ("Los Angeles", 34.05, -118.24), "CA_2": ("San Diego", 32.72, -117.16), "CA_3": ("Sacramento", 38.58, -121.49),
          "CA_4": ("San Jose", 37.34, -121.89), "TX_1": ("Houston", 29.76, -95.37), "TX_2": ("Dallas", 32.78, -96.80),
          "TX_3": ("Austin", 30.27, -97.74), "WI_1": ("Milwaukee", 43.04, -87.91), "WI_2": ("Madison", 43.07, -89.40),
          "WI_3": ("Green Bay", 44.52, -88.02)}
DCS = {"DC-West": (36.7, -119.8), "DC-South": (31.9, -97.1), "DC-North": (43.0, -88.6)}
N_ITEMS = 30  # top-selling items per store (keeps training fast; raise for more scale)

def load():
    """Returns (DataFrame[date,store_id,item_id,sales,price,snap,event], source_label)."""
    have = [p for p in ("sales_train_evaluation.csv", "sales_train_validation.csv") if (RAW / p).exists()]
    if have and (RAW / "calendar.csv").exists() and (RAW / "sell_prices.csv").exists():
        return _m5(RAW / have[0]), "Walmart M5 (real)"
    return _synth(), "SYNTHETIC stand-in (put M5 CSVs in data/raw for real data)"

def _m5(f):
    cols = pd.read_csv(f, nrows=0).columns
    dcols = [c for c in cols if c.startswith("d_")]
    s = pd.read_csv(f, dtype={c: "int16" for c in dcols})
    top = s.set_index("item_id")[dcols[-365:]].sum(axis=1).groupby(level=0).sum().nlargest(N_ITEMS).index
    s = s[s.item_id.isin(top)].melt(id_vars=["item_id", "store_id"], value_vars=dcols, var_name="d", value_name="sales")
    cal = pd.read_csv(RAW / "calendar.csv", usecols=["d", "date", "wm_yr_wk", "event_name_1", "snap_CA", "snap_TX", "snap_WI"])
    s = s.merge(cal, on="d").merge(pd.read_csv(RAW / "sell_prices.csv"), on=["store_id", "item_id", "wm_yr_wk"], how="left")
    st = s.store_id.str[:2]
    s["snap"] = np.select([st == "CA", st == "TX"], [s.snap_CA, s.snap_TX], s.snap_WI)
    s["event"] = s.event_name_1.notna().astype(int)
    s["date"] = pd.to_datetime(s.date)
    s = s.sort_values(["store_id", "item_id", "date"])
    s["price"] = s.groupby(["store_id", "item_id"]).sell_price.transform(lambda x: x.ffill().bfill())
    return s[["date", "store_id", "item_id", "sales", "price", "snap", "event"]].reset_index(drop=True)

def _synth(days=1100, seed=7):
    r = np.random.default_rng(seed); dates = pd.date_range("2023-01-01", periods=days); out = []
    ev = np.isin(dates.dayofyear, [1, 185, 332, 359]).astype(int); snap = (dates.day <= 10).astype(int)
    w = np.array([.85, .8, .85, .9, 1.1, 1.35, 1.3])[dates.dayofweek]
    for s in STORES:
        sz = r.uniform(.7, 1.5)
        for it in range(N_ITEMS):
            base, p0 = r.uniform(2, 25) * sz, r.uniform(1, 12)
            pr = p0 * (1 - .15 * (r.random(days) < .08))
            lam = base * w * (1 + .25 * np.sin(2 * np.pi * dates.dayofyear / 365 + it)) * (1 + .3 * ev) * (1 + .1 * snap) * (1.5 - .5 * pr / p0) * (1 + .0004 * np.arange(days))
            out.append(pd.DataFrame({"date": dates, "store_id": s, "item_id": f"ITEM_{it:03d}", "sales": r.poisson(lam), "price": pr, "snap": snap, "event": ev}))
    return pd.concat(out, ignore_index=True)

# --- Extra SIMULATED stores (M5 only has 10). Their demand = M5 average x a size factor. Clearly flagged in the UI.
EXTRA = {"NY_1": ("New York", 40.71, -74.01), "NY_2": ("Buffalo", 42.89, -78.88), "FL_1": ("Miami", 25.76, -80.19), "FL_2": ("Orlando", 28.54, -81.38),
         "GA_1": ("Atlanta", 33.75, -84.39), "IL_1": ("Chicago", 41.88, -87.63), "WA_1": ("Seattle", 47.61, -122.33), "AZ_1": ("Phoenix", 33.45, -112.07),
         "CO_1": ("Denver", 39.74, -104.99), "MO_1": ("Kansas City", 39.10, -94.58), "OH_1": ("Columbus", 39.96, -83.00), "PA_1": ("Philadelphia", 39.95, -75.17),
         "MA_1": ("Boston", 42.36, -71.06), "MN_1": ("Minneapolis", 44.98, -93.27)}
ALL_STORES = {**STORES, **EXTRA}
DCS.update({"DC-East": (40.0, -82.9), "DC-Southeast": (33.7, -84.4)})
SUPPLIERS = [("Pacific Foods", 33.8, -118.2, .95), ("Midwest Goods", 41.9, -87.6, .90), ("Gulf Imports", 29.7, -95.0, .85), ("Atlantic Trading", 40.0, -75.1, .92)]
REGIONS = ["West", "South", "Central", "East"]
_R = {"CA": "West", "WA": "West", "AZ": "West", "CO": "West", "TX": "South", "FL": "South", "GA": "South", "WI": "Central", "IL": "Central", "MO": "Central", "MN": "Central",
      "OH": "East", "PA": "East", "NY": "East", "MA": "East"}
def region(sid): return _R[sid[:2]]
