"""Live supply-chain simulation: 24 stores, 5 warehouses, 4 suppliers, trucks. Trained models drive reorder timing, ETA and delay risk. State persists in SQLite."""
import json, math, random, sqlite3, joblib
from collections import deque
import numpy as np, pandas as pd
from . import data, train
DB = data.ROOT / "data" / "nexus.db"
SCN = {"normal": dict(d=1, w=0, tr=.2, f=1, dc=None, sup=1), "festival": dict(d=1.8, w=0, tr=.35, f=1, dc=None, sup=1),
       "storm": dict(d=1, w=2, tr=.5, f=1.1, dc=None, sup=1), "traffic": dict(d=1, w=0, tr=.85, f=1.2, dc=None, sup=1),
       "supplier_failure": dict(d=1, w=0, tr=.2, f=1, dc=None, sup=.1), "dc_shutdown": dict(d=1, w=0, tr=.2, f=1, dc="DC-South", sup=1),
       "fuel_spike": dict(d=1, w=0, tr=.2, f=1.8, dc=None, sup=1)}
DOWF = [.85, .8, .85, .9, 1.1, 1.35, 1.3]; PRICE = 7.0; CAP_TRUCK = 3000; CATS = ["FOODS", "HOUSEHOLD", "HOBBIES"]; MIX = [.55, .30, .15]
def hav(a, b, c, d):  # great-circle km x 1.25 road factor
    p = math.pi / 180; x = math.sin((c - a) * p / 2) ** 2 + math.cos(a * p) * math.cos(c * p) * math.sin((d - b) * p / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(x)) * 1.25

class Sim:
    def __init__(s):
        if not (train.MD / "delay_model.joblib").exists() or not (train.MD / "store_forecast.json").exists(): train.train_all()
        s.load_models(); DB.parent.mkdir(exist_ok=True); s.db = sqlite3.connect(DB, check_same_thread=False)
        s.db.executescript("create table if not exists shipments(id text primary key,store text,dc text,qty int,created real,planned_h real,actual_h real,status text);"
                           "create table if not exists events(id integer primary key autoincrement,t real,msg text);create table if not exists kv(k text primary key,v text)")
        s.paused, s.speed, s.scn, s.ai = False, 5, "normal", True; s.reset(restore=True)
    def load_models(s):
        try: s._load()
        except Exception:  # models pickled by a different scikit-learn version: retrain locally
            print("Saved models are incompatible with this scikit-learn version - retraining (1-3 min)..."); train.train_all(); s._load()
    def _load(s):
        s.eta = joblib.load(train.MD / "eta_model.joblib"); s.dly = joblib.load(train.MD / "delay_model.joblib"); s.fc = json.load(open(train.MD / "store_forecast.json"))
    def reset(s, restore=False):
        s.t, s.n, s.seq, s.feed, s.trucks, s.series, s.day = 0., 0, 0, [], [], deque(maxlen=90), 0
        s.k = dict(rev=0., lost=0., cost=0., hold=0., delivered=0, late=0); s.weather, s.traffic = 0, .2
        base = float(np.mean(list(s.fc.values()))) if s.fc else 400.; s.stores = {}
        for i, v in data.ALL_STORES.items():  # the 10 M5 stores use the trained forecast; the extra 14 are scaled from the M5 average (simulated)
            r = random.Random(i); fc = s.fc.get(i) or base * r.uniform(.6, 1.4); mix = np.array(MIX) * np.array([r.uniform(.8, 1.2) for _ in MIX])
            s.stores[i] = dict(name=v[0], lat=v[1], lon=v[2], region=data.region(i), sim=i not in s.fc, fc=fc, cap=fc * 6, inv=fc * random.uniform(3, 5), mix=(mix / mix.sum()).tolist())
        s.tot = sum(v["fc"] for v in s.stores.values()); s.dcs = {}
        for n, v in data.DCS.items():
            cap = s.tot * 2.8; s.dcs[n] = dict(lat=v[0], lon=v[1], cap=cap, cat=[cap * .7 * m for m in MIX], capc=[cap * m for m in MIX])
        s.sups = {n: dict(lat=la, lon=lo, rel=r, down=0, up=0, tot=0) for n, la, lo, r in data.SUPPLIERS}
        s.perf = dict(store={i: [0., 0., 0.] for i in s.stores}, cat=[0.] * 3, daily=[], acc={})
        row = s.db.execute("select v from kv where k='state'").fetchone() if restore else None
        if row:
            st = json.loads(row[0]); s.t, s.seq = st["t"], st["seq"]; s.k.update(st["k"]); s.day = int(s.t // 1440)
            for i, v in st["inv"].items():
                if i in s.stores: s.stores[i]["inv"] = v
            for i, v in st.get("perf", {}).get("store", {}).items():
                if i in s.perf["store"]: s.perf["store"][i] = v
            if "perf" in st: s.perf["cat"], s.perf["daily"] = st["perf"]["cat"], st["perf"]["daily"]
            for n, c in st.get("dcs", {}).items():
                if n in s.dcs: s.dcs[n]["cat"] = c
            s.db.execute("update shipments set status='cancelled' where status='in_transit'"); s.log("Restored state from database")
        else:
            s.db.executescript("delete from shipments;delete from events;delete from kv"); s.log("Simulation started")
        s.db.commit()
    def log(s, msg):
        s.feed.insert(0, [round(s.t / 60, 1), msg]); del s.feed[30:]; s.db.execute("insert into events(t,msg) values(?,?)", (s.t, msg))
    def save(s):
        s.db.execute("insert or replace into kv values('state',?)", (json.dumps(dict(t=s.t, k=s.k, seq=s.seq, inv={i: v["inv"] for i, v in s.stores.items()},
                     perf=dict(store=s.perf["store"], cat=s.perf["cat"], daily=s.perf["daily"]), dcs={n: d["cat"] for n, d in s.dcs.items()})),)); s.db.commit()
    def rows(s, items):  # items: (dist,hour,dow,load,age)
        return pd.DataFrame([[d, h, w, s.weather, s.traffic, l, a] for d, h, w, l, a in items], columns=train.LF)
    def tick(s):
        if s.paused: return
        dt = 6.0 * s.speed; s.t += dt; s.n += 1; hr = (s.t / 60) % 24; dw = int(s.t // 1440) % 7; sc = SCN[s.scn]
        s.weather = sc["w"]; s.traffic = min(1., sc["tr"] + .25 * (7 <= hr <= 9 or 16 <= hr <= 18))
        for n, sp in s.sups.items():  # supplier outages (random)
            sp["tot"] += 1
            if sp["down"] > 0:
                sp["down"] -= 1
                if sp["down"] == 0: s.log(f"Supplier {n} recovered")
            elif random.random() < .004: sp["down"] = random.randint(30, 80); s.log(f"Supplier {n} outage - inbound supply reduced")
            sp["up"] += sp["down"] == 0
        sf = sum(v["rel"] for v in s.sups.values() if v["down"] == 0) / sum(v["rel"] for v in s.sups.values())
        for d in s.dcs.values():
            r = 1.3 * s.tot / len(s.dcs) / 1440 * dt * sc["sup"] * sf
            for c in range(3): d["cat"][c] = min(d["capc"][c], d["cat"][c] + r * MIX[c])
        inbound = {t["store"] for t in s.trucks}
        for sid, st in s.stores.items():
            dem = st["fc"] / 1440 * dt * DOWF[dw] / np.mean(DOWF) * sc["d"] * random.uniform(.85, 1.15)
            sold = min(st["inv"], dem); st["inv"] -= sold; v = sold * PRICE; lost = (dem - sold) * PRICE; s.k["rev"] += v; s.k["lost"] += lost
            p = s.perf["store"][sid]; p[0] += v; p[1] += lost; s.perf["acc"][st["region"]] = s.perf["acc"].get(st["region"], 0) + v
            for c, m in enumerate(st["mix"]): s.perf["cat"][c] += v * m
            if sid in inbound or st["inv"] > st["fc"] * 4: continue
            qty = min(CAP_TRUCK, st["cap"] - st["inv"]); mx = st["mix"]
            cands = [(hav(st["lat"], st["lon"], d["lat"], d["lon"]), n) for n, d in s.dcs.items() if n != sc["dc"] and all(d["cat"][c] >= qty * mx[c] for c in range(3))]
            if not cands: continue
            dist, dcn = min(cands); daily = st["fc"] * sc["d"]
            lead = float(s.eta.predict(s.rows([(dist, hr, dw, .8, 5)]))[0]) if s.ai else 0.  # AI: reorder point uses model-predicted lead time
            rop = daily * (lead / 24 + .35) if s.ai else daily * .25
            if st["inv"] < rop:
                for c in range(3): s.dcs[dcn]["cat"][c] -= qty * mx[c]
                s.seq += 1; tid = f"TRK-{s.seq:04d}"
                s.trucks.append(dict(id=tid, store=sid, dc=dcn, qty=qty, dist=dist, cov=0., t0=s.t, planned=dist / 65, noise=random.uniform(.95, 1.05), age=random.randint(0, 10), eta=lead, dp=0.))
                s.db.execute("insert or replace into shipments values(?,?,?,?,?,?,null,'in_transit')", (tid, sid, dcn, int(qty), s.t, dist / 65)); inbound.add(sid)
                s.log(f"{tid} dispatched {dcn} -> {st['name']} ({int(qty)} units, {dist:.0f} km)")
        s.k["hold"] += (sum(v["inv"] for v in s.stores.values()) * .02 + sum(sum(d["cat"]) for d in s.dcs.values()) * .01) * dt / 1440
        if s.trucks:
            X = s.rows([(max(t["dist"] - t["cov"], 1), hr, dw, t["qty"] / CAP_TRUCK, t["age"]) for t in s.trucks])
            for t, e, p in zip(s.trucks, s.eta.predict(X), s.dly.predict_proba(X)[:, 1]): t["eta"], t["dp"] = max(float(e), 0), float(p)
            for t in s.trucks:
                v = 65 * (1 - .35 * s.traffic) * train.SPD[s.weather] * t["noise"] * (1 - .01 * t["age"]) * (1 - .06 * t["qty"] / CAP_TRUCK)
                step = v * dt / 60; t["cov"] += step; c = step * 1.8 * sc["f"]; s.k["cost"] += c; s.perf["store"][t["store"]][2] += c
            for t in [t for t in s.trucks if t["cov"] >= t["dist"]]:
                st = s.stores[t["store"]]; st["inv"] = min(st["cap"], st["inv"] + t["qty"]); act = (s.t - t["t0"]) / 60; late = act > t["planned"] * 1.2 + .25
                s.k["delivered"] += 1; s.k["late"] += int(late); s.trucks.remove(t)
                s.db.execute("update shipments set status=?,actual_h=? where id=?", ("late" if late else "delivered", act, t["id"]))
                s.log(f"{t['id']} delivered to {st['name']} in {act:.1f} h" + (" (LATE)" if late else ""))
        if int(s.t // 1440) > s.day:
            s.day = int(s.t // 1440); a = s.perf["acc"]; s.perf["daily"].append(dict(day=s.day, **{r: round(a.get(r, 0)) for r in data.REGIONS})); del s.perf["daily"][:-40]; s.perf["acc"] = {}
        if s.n % 10 == 0: s.series.append([round(s.t / 60, 1), round(s.k["rev"]), round(s.k["lost"]), len(s.trucks)])
        if s.n % 40 == 0: s.save()
    def state(s):
        out, outc = [], {n: 0 for n in s.dcs}
        for t in s.trucks:
            a, b, p = s.dcs[t["dc"]], s.stores[t["store"]], min(t["cov"] / t["dist"], 1); outc[t["dc"]] += 1
            out.append(dict(id=t["id"], dc=t["dc"], store=b["name"], qty=int(t["qty"]), p=round(p, 3), eta_h=round(t["eta"], 2), delay_prob=round(t["dp"], 3),
                            lat=a["lat"] + (b["lat"] - a["lat"]) * p + math.sin(math.pi * p) * .03 * (b["lon"] - a["lon"]), lon=a["lon"] + (b["lon"] - a["lon"]) * p - math.sin(math.pi * p) * .03 * (b["lat"] - a["lat"])))
        stores, reg = [], {r: dict(rev=0, lost=0, profit=0) for r in data.REGIONS}
        for i, v in s.stores.items():
            r, l, c = s.perf["store"][i]; pr = r * .22 - c
            stores.append(dict(id=i, name=v["name"], lat=v["lat"], lon=v["lon"], region=v["region"], sim=v["sim"], inv=round(v["inv"]), cap=round(v["cap"]), health=round(v["inv"] / v["cap"], 2), rev=round(r), lost=round(l), fill=round(100 * r / max(r + l, 1), 1), profit=round(pr)))
            g = reg[v["region"]]; g["rev"] += round(r); g["lost"] += round(l); g["profit"] += round(pr)
        n = max(s.k["delivered"], 1); per_dc = s.tot / len(s.dcs) * SCN[s.scn]["d"]
        dcs = [dict(name=k, lat=d["lat"], lon=d["lon"], stock=round(sum(d["cat"]) / d["cap"], 2), units=round(sum(d["cat"])), cap=round(d["cap"]), cat=[round(d["cat"][c] / d["capc"][c], 2) for c in range(3)],
                    cover_days=round(sum(d["cat"]) / max(per_dc, 1), 1), out=outc[k]) for k, d in s.dcs.items()]
        sups = [dict(name=k, lat=v["lat"], lon=v["lon"], rel=v["rel"], uptime=round(100 * v["up"] / max(v["tot"], 1), 1), down=v["down"] > 0) for k, v in s.sups.items()]
        return dict(t_h=round(s.t / 60, 1), clock=f"Day {int(s.t // 1440)} {int(s.t // 60 % 24):02d}:{int(s.t % 60):02d}", paused=s.paused, speed=s.speed, scenario=s.scn, ai=s.ai, weather=["clear", "rain", "storm"][s.weather], traffic=round(s.traffic, 2),
                    stores=stores, dcs=dcs, sups=sups, trucks=out,
                    kpi=dict(revenue=round(s.k["rev"]), lost=round(s.k["lost"]), cost=round(s.k["cost"]), hold=round(s.k["hold"]), profit=round(s.k["rev"] * .22 - s.k["cost"] - s.k["hold"]),
                             fill=round(100 * s.k["rev"] / max(s.k["rev"] + s.k["lost"], 1), 1), delivered=s.k["delivered"], on_time_pct=round(100 * (1 - s.k["late"] / n), 1), active=len(s.trucks)),
                    perf=dict(regions=reg, cats=[round(x) for x in s.perf["cat"]], cat_names=CATS, daily=s.perf["daily"]), series=list(s.series), feed=s.feed[:12])
