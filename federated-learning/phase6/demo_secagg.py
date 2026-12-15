"""Phase VI: secure aggregation on the real PhysioNet 2019 data (aggregate results only).

    python -m phase6.demo_secagg --data <PhysioNet> --cache <stage-2 cache> --ids <phase5/verify> \
        --sig <signature_rows.npz> --w3 <kept W3 trees folder> --work <scratch> --out <results>

1 Networks   the Event-LSTM demo federation of demo_security (2,500 train_dev patients per hospital,
             4 rounds) is trained twice: with the Phase-VI protocol (server decrypts each update)
             and with secure aggregation (server sees only masked updates). Same seeds, so the two
             runs must give the same model. Then the secure run is repeated under attack (tampering,
             forgery, replay, a server swapping a mask key, a hospital dropping out, a 20x poisoned
             update) and audited from the ledger.
2 Privacy    what the server receives from Hospital A: plain protocol = A's exact update;
             secure aggregation = numbers with no relation to it (correlation, share of values that
             could even be a model change).
3 Trees      the adopted model's bin edges are recomputed with securely aggregated histograms and
             compared with the edges inside the signed bundle; then trees are grown from securely
             aggregated gradient histograms, plainly added histograms and pooled data (all train_dev
             rows, 343 features) and compared split by split."""
from __future__ import annotations

import argparse
import json
import os
import time

import joblib
import numpy as np
import torch

from fedsepsis.data import load_hospital
from fedsepsis.fedstats import federated_preprocessor
from phase3.stage2_data import FOLDERS, load_cache
from phase3.stage2_neural import Stage2Unit

from .crypto import Identity, canonical, seal, unseal
from .fed_trees import apply_bins, federated_bin_edges
from .secagg_trees import HistGBDT, secure_federated_bin_edges, to_codes
from .secure_agg import (MaskingSession, audit_secagg, decode, encode, flatten, prg, secagg_federated_training,
                         secure_sum)
from .secure_fl import secure_federated_training


def units_for(a, log):
    ids = {h: json.load(open(os.path.join(a.ids, f"{h}_dev_ids.json")))["train_dev"] for h in "AB"}
    units = []
    for h in "AB":
        rng = np.random.default_rng(6)                                  # same patients as demo_security
        pick = sorted(rng.choice(ids[h], a.patients, replace=False))
        allp = {p.pid: p for p in load_hospital(os.path.join(a.data, FOLDERS[h]))}
        pats = [allp[p] for p in pick]
        cut = int(len(pats) * 0.8)
        units.append(Stage2Unit(h, {"train_core": pats[:cut], "val": pats[cut:]}))
        log(f"hospital {h}: {len(pats)} train_dev patients")
    prep, _ = federated_preprocessor([u.train for u in units])
    for u in units:
        u.prepare(prep)
    neg = sum(len(u.train) - u.train.labels.sum() for u in units); pos = sum(u.train.labels.sum() for u in units)
    return units, float(neg / pos)


def max_diff(s1, s2):
    return float(max((s1[k].double() - s2[k].double()).abs().max() for k in s1))


def part_networks(a, log):
    units, pw = units_for(a, log)
    ids = {h: Identity(h) for h in "AB"}; server = Identity("server")
    res = {"model": "event_lstm_w16", "patients_per_hospital": a.patients, "rounds": a.rounds}
    # plain Phase-VI protocol vs secure aggregation, same seeds
    torch.manual_seed(0); t0 = time.perf_counter()
    best_p, hist_p, _ = secure_federated_training(units, "event_lstm_w16", a.rounds, server, ids, os.path.join(a.work, "plain_ledger.jsonl"), 1, pw, 0.01, None, log)
    tp = time.perf_counter() - t0
    torch.manual_seed(0); t0 = time.perf_counter()
    best_s, hist_s, srv_s, glob_s, views = secagg_federated_training(units, "event_lstm_w16", a.rounds, server, ids, os.path.join(a.work, "secagg_ledger.jsonl"), 1, pw, 0.01, None, log, keep_view=True)
    ts = time.perf_counter() - t0
    auc_p = [h["weighted_val_auroc"] for h in hist_p]; auc_s = [h["weighted_val_auroc"] for h in hist_s if "training_round" in h]
    res["same_model"] = {"val_auroc_plain": auc_p, "val_auroc_secure": auc_s,
                         "max_auroc_difference": float(np.max(np.abs(np.array(auc_p) - np.array(auc_s)))),
                         "max_parameter_difference": max_diff(best_p, best_s),
                         "parameters": int(sum(v.numel() for v in best_p.values())),
                         "seconds_plain": round(tp, 1), "seconds_secure": round(ts, 1)}
    log(f"same model check: {res['same_model']}")
    # privacy: what the server sees of Hospital A's first update
    v = views["A"]; true, seen = v["true"], v["seen_by_server"]
    corr = float(np.corrcoef(true, seen)[0, 1])
    res["privacy"] = {"what_plain_protocol_server_sees": "Hospital A's exact update (correlation 1.0 after decryption)",
                      "correlation_true_vs_seen_secure": corr,
                      "share_of_seen_values_within_true_range": float(np.mean(np.abs(seen) <= np.abs(true).max())),
                      "typical_true_value": float(np.median(np.abs(true))), "typical_seen_value": float(np.median(np.abs(seen)))}
    log(f"privacy: {res['privacy']}")
    # attacks
    attacks = {2: [("mitm_modify", "A")], 3: [("forged", "B")], 4: [("replay", "B")], 5: [("key_swap", "A")], 6: [("dropout", "B")], 8: [("scale", "B")]}
    torch.manual_seed(0)
    ledger = os.path.join(a.work, "secagg_attack_ledger.jsonl")
    best_a, hist_a, srv_a, glob_a, _ = secagg_federated_training(units, "event_lstm_w16", a.rounds, server, ids, ledger, 1, pw, 0.01, attacks, log)
    res["attacks"] = [{k: h[k] for k in ("attempt", "attacks", "client_events", "decisions", "round_decision") if k in h} for h in hist_a]
    aud = audit_secagg(srv_a, ledger, server.public, glob_a)
    # an insider at the server changes one value of a stored masked update
    r1 = next(h["server_round"] for h in hist_a if h["round_decision"] == "aggregated")
    hid, env = srv_a.store[r1][0]
    hdr, payload = unseal(server, ids[hid].public, env)
    vec = np.frombuffer(payload, np.uint64).copy(); vec[0] += np.uint64(1 << 20)
    forged = seal(Identity(hid), server.public, {k: x for k, x in hdr.items() if k not in ("sender", "payload_sha256")}, vec.tobytes())
    srv_a.store[r1][0] = (hid, forged); aud_t = audit_secagg(srv_a, ledger, server.public, glob_a); srv_a.store[r1][0] = (hid, env)
    res["audit"] = {"ok": aud["ok"], "chain_ok": aud["chain"]["ok"], "rounds": aud["rounds"],
                    "insider_edits_stored_masked_update_detected": not aud_t["ok"]}
    log(f"audit ok {aud['ok']}; insider edit detected {not aud_t['ok']}")
    # cost
    keys = sorted(best_s); x = flatten(best_s, keys)
    t0 = time.perf_counter(); sess = MaskingSession(ids["A"], 1, "x"); other = MaskingSession(ids["B"], 1, "x")
    km = {"A": sess.key_message(), "B": other.key_message()}
    for _ in range(5):
        sess.mask(x, km, {h: ids[h].public for h in "AB"})
    res["cost"] = {"parameters": len(x), "plain_update_bytes": int(sum(v.numel() * v.element_size() for v in best_s.values())),
                   "masked_update_bytes": int(len(x) * 8), "mask_ms_per_update": round((time.perf_counter() - t0) / 5 * 1000, 1),
                   "secure_round_seconds": [h["round_seconds"] for h in hist_s], "plain_round_seconds": [h["round_seconds"] for h in hist_p]}
    log(f"cost {res['cost']}")
    return res


def part_trees(a, log):
    ids = {h: json.load(open(os.path.join(a.ids, f"{h}_dev_ids.json")))["train_dev"] for h in "AB"}
    sig = np.load(a.sig); X, y = {}, {}
    for h in "AB":
        c = load_cache(a.cache, h, "train_core"); m = np.isin(c["pid"], np.array(ids[h]))
        X[h] = np.concatenate([c["base"][m], sig[f"train_{h}"]], 1); y[h] = c["y"][m]; del c
    log(f"train_dev rows A {len(y['A'])}, B {len(y['B'])}, {X['A'].shape[1]} features")
    idn = {h: Identity(h) for h in "AB"}
    res = {}
    t0 = time.perf_counter()
    e_sec, info = secure_federated_bin_edges([X["A"], X["B"]], idn)
    e_pl, _ = federated_bin_edges([X["A"], X["B"]])
    bundle = joblib.load(os.path.join(a.w3, "trees_W3_s0.joblib"))["edges"]
    same = lambda E1, E2: all(len(p) == len(q) and np.array_equal(p, q) for p, q in zip(E1, E2)) and len(E1) == len(E2)
    seen = decode(info["seen_by_server"]["A"]); true = info["local"]["A"].ravel().astype(np.float64)
    res["bin_edges"] = {"features": len(e_sec), "secure_equals_plain": same(e_sec, e_pl), "secure_equals_signed_bundle": same(e_sec, bundle),
                        "histogram_sum_exact": bool(np.array_equal(info["sum"], info["local"]["A"] + info["local"]["B"])),
                        "correlation_true_vs_seen_A": float(np.corrcoef(true, seen)[0, 1]), "seconds": round(time.perf_counter() - t0, 1)}
    log(f"bin edges: {res['bin_edges']}")
    codes = {h: to_codes(apply_bins(X[h], e_sec)) for h in "AB"}
    del X
    calls = {"n": 0}

    def plain(name, d):
        return sum(d.values())

    def secure(name, d):
        calls["n"] += 1
        return secure_sum(d, idn, round_=calls["n"], base=name)[0]

    fits, times = {}, {}
    for mode in ("pooled", "plain", "secure"):
        t0 = time.perf_counter()
        if mode == "pooled":
            fits[mode] = HistGBDT(a.trees).fit({"P": (np.concatenate([codes["A"], codes["B"]]), np.concatenate([y["A"], y["B"]]))}, lambda n, d: d["P"])
        else:
            fits[mode] = HistGBDT(a.trees).fit({h: (codes[h], y[h]) for h in "AB"}, plain if mode == "plain" else secure)
        times[mode] = round(time.perf_counter() - t0, 1)
        log(f"trees grown from {mode} histograms in {times[mode]}s")
    allc = np.concatenate([codes["A"], codes["B"]])
    pm = {k: f.predict_margin(allc) for k, f in fits.items()}
    st = {k: f.structure() for k, f in fits.items()}
    splits = sum(1 for t in st["secure"] for lv in t for s in lv if s is not None)
    res["tree_growing"] = {"trees": a.trees, "depth": 3, "rows": int(len(allc)), "splits": splits,
                           "secure_splits_equal_plain": st["secure"] == st["plain"], "secure_splits_equal_pooled": st["secure"] == st["pooled"],
                           "max_score_difference_secure_vs_plain": float(np.abs(pm["secure"] - pm["plain"]).max()),
                           "max_score_difference_secure_vs_pooled": float(np.abs(pm["secure"] - pm["pooled"]).max()),
                           "secure_aggregations": calls["n"], "seconds": times}
    log(f"tree growing: {res['tree_growing']}")
    return res


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--cache", "--ids", "--sig", "--w3", "--work", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--patients", type=int, default=2500); ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--trees", type=int, default=10); ap.add_argument("--part", default="all")
    a = ap.parse_args(); torch.set_num_threads(2)
    os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    f = os.path.join(a.out, "secure_aggregation.json")
    res = json.load(open(f)) if os.path.exists(f) else {}
    if a.part in ("all", "networks"):
        res["networks"] = part_networks(a, log)
    if a.part in ("all", "trees"):
        res["trees"] = part_trees(a, log)
    res["protocol"] = {"name": "pairwise additive masking (Bonawitz et al., ACM CCS 2017)", "fixed_point": "64-bit, 2^-32 resolution, modulo 2^64",
                       "mask": "X25519 + HKDF-SHA256 per hospital pair and round, ChaCha20 expansion", "min_hospitals": 2}
    json.dump(res, open(f, "w"), indent=1, default=str)
    log("written " + f)


if __name__ == "__main__":
    main()
