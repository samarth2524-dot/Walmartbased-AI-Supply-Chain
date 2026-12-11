import numpy as np
from nexus import train, data
def test_score_perfect():
    r = train.score([1, 2, 3], [1, 2, 3]); assert r["WAPE"] == 0 and r["MAE"] == 0
def test_logistics_data_is_learnable():
    d = train.logistics_data(2000); assert d.actual_h.min() > 0 and 0 < d.delayed.mean() < 1
def test_make_features_no_leak():
    df = data._synth(days=60); df = df[df.store_id == "CA_1"]; f = train.make(df)
    row = f[(f.item_id == "ITEM_000")].iloc[40]; prev = f[(f.item_id == "ITEM_000")].iloc[33]
    assert row.lag7 == prev.sales
