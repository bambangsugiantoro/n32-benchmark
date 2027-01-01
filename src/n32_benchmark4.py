#!/usr/bin/env python3
"""n32 Opsi A (RESUMABLE: ulangi perintah yang sama untuk melanjutkan; checkpoint di <out>/checkpoint.jsonl)
n32 Opsi A: benchmark transfer lintas-jaringan (CPU saja, tanpa GPU).
Input: dua CSV dengan kolom fitur SAMA (sudah diselaraskan) + kolom 'label' (0=benign, 1=serangan).
  python n32_benchmark.py --cic cic_aligned.csv --unsw unsw_aligned.csv --out hasil --seeds 5
Protokol: latih HANYA pada benign jaringan sumber; threshold dari validasi benign sumber dengan beberapa aturan pembanding (p90, p95, p99, mean+3sd; baseline biasa 'fixed-FPR percentile', BUKAN kontribusi),
TIDAK memakai label target. Threshold 'oracle' (memakai label target) hanya untuk audit selisih.
Metode: IsolationForest, PCA-recon, kNN-distance, OneClassSVM(subsampel), LOF(novelty).
Varian preprocessing: scaler dari sumber (src) vs dari data target tanpa label (tgt_unlabeled).
"""
import argparse, json, os, time, signal, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, roc_curve

def read_any(path):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)

def scorer(name, Xtr, seed):
    if name == "iforest":
        m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xtr)
        return lambda X: -m.score_samples(X)
    if name == "pca":
        m = PCA(n_components=0.95, random_state=seed).fit(Xtr)
        return lambda X: ((X - m.inverse_transform(m.transform(X))) ** 2).sum(1)
    if name == "knn":
        m = NearestNeighbors(n_neighbors=5, n_jobs=-1).fit(Xtr)
        return lambda X: m.kneighbors(X)[0].mean(1)
    if name == "ocsvm":
        m = OneClassSVM(gamma="scale", nu=0.05).fit(Xtr[:20000])
        return lambda X: -m.score_samples(X)
    if name == "lof":
        m = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1).fit(Xtr[:50000])
        return lambda X: -m.score_samples(X)
    if name == "ae":
        m = MLPRegressor(hidden_layer_sizes=(32, 8, 32), activation="relu", solver="adam", batch_size=256,
                         learning_rate_init=1e-3, max_iter=20, random_state=seed).fit(Xtr[:50000], Xtr[:50000])
        return lambda X: ((X - m.predict(X)) ** 2).sum(1)
    raise ValueError(name)

def prep(kind, Xs, Xt):
    if kind == "std_src":
        s = StandardScaler().fit(Xs); return s.transform(Xs), s.transform(Xt)
    if kind == "std_tgt_unlabeled": # hanya fitur target, tanpa label
        return StandardScaler().fit_transform(Xs), StandardScaler().fit_transform(Xt)
    if kind == "quantile_src":
        q = QuantileTransformer(output_distribution="normal", random_state=0).fit(Xs)
        return q.transform(Xs), q.transform(Xt)
    raise ValueError(kind)

def sub(df, n, rng):
    return df.iloc[rng.choice(len(df), min(n, len(df)), replace=False)]

def run_one(src, tgt, method, pre, seed, nmax):
    rng = np.random.default_rng(seed)
    feats = [c for c in src.columns if c != "label"]
    ben = src[src.label == 0]
    ben = ben.iloc[rng.permutation(len(ben))]
    ntr = int(0.8 * min(len(ben), nmax))
    tr, va = ben.iloc[:ntr], ben.iloc[ntr:min(len(ben), nmax)]
    te = sub(tgt, nmax, rng)
    Xa, Xt = prep(pre, tr[feats].values, te[feats].values)
    if pre == "std_tgt_unlabeled":
        Xv = StandardScaler().fit(tr[feats].values).transform(va[feats].values)
    else:
        _, Xv = prep(pre, tr[feats].values, va[feats].values)
    t0 = time.time(); f = scorer(method, Xa, seed); cost = time.time() - t0
    st, sv, y = f(Xt), f(Xv), te.label.values
    rules = {"p90": np.percentile(sv, 90), "p95": np.percentile(sv, 95), "p99": np.percentile(sv, 99),
             "mean3sd": sv.mean() + 3 * sv.std()} # semua dari validasi benign SUMBER, tanpa label target
    fpr, tpr, th = roc_curve(y, st)
    k = np.argmax(tpr - fpr); oracle = th[k] # hanya audit (memakai label target)
    fpr95 = fpr[np.searchsorted(tpr, 0.95)] if (tpr >= 0.95).any() else np.nan
    out = dict(auroc=roc_auc_score(y, st), auprc=average_precision_score(y, st),
               f1_oracle=f1_score(y, st > oracle), fpr_at_tpr95=fpr95, fit_seconds=cost,
               n_test=len(te), attack_rate=float(y.mean()))
    for name, thr in rules.items():
        pred = st > thr
        out[f"f1_{name}"] = f1_score(y, pred)
        out[f"fpr_{name}"] = float((pred & (y == 0)).sum() / max((y == 0).sum(), 1)) # FPR aktual pada benign target
    out["f1_src_thr"] = out["f1_p95"] # nama lama dipertahankan
    return out

def boot_ci(x, n=2000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x)
    m = [r.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+"); ap.add_argument("--out", default="hasil")
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--nmax", type=int, default=100000)
    ap.add_argument("--methods", default="iforest,pca,knn,ocsvm,lof,ae")
    ap.add_argument("--pre", default="std_src,std_tgt_unlabeled,quantile_src")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    D = {p.split("=")[0]: read_any(p.split("=")[1]) for p in a.data}
    # RESUME: setiap hasil langsung ditulis ke checkpoint.jsonl; saat dijalankan ulang, konfigurasi yang sudah selesai dilewati.
    ck = f"{a.out}/checkpoint.jsonl"
    rows, done = [], set()
    if os.path.exists(ck):
        for line in open(ck):
            try:
                r = json.loads(line)
            except json.JSONDecodeError: # baris terakhir bisa terpotong saat job dimatikan
                continue
            rows.append(r); done.add((r["direction"], r["method"], r["pre"], r["seed"]))
        print(f"RESUME: {len(done)} konfigurasi sudah selesai, dilewati.", flush=True)
    stop = {"flag": False}
    def _stop(*_):
        stop["flag"] = True; print("Sinyal berhenti diterima: selesaikan konfigurasi berjalan lalu keluar (kode 75).", flush=True)
    signal.signal(signal.SIGTERM, _stop); signal.signal(signal.SIGUSR1, _stop)
    fck = open(ck, "a")
    for s_name, t_name in [(x, y) for x in D for y in D if x != y]:
        for m in a.methods.split(","):
            for p in a.pre.split(","):
                for seed in range(a.seeds):
                    if stop["flag"]:
                        fck.close(); sys.exit(75)
                    key = (f"{s_name}->{t_name}", m, p, seed)
                    if key in done:
                        continue
                    r = run_one(D[s_name], D[t_name], m, p, seed, a.nmax)
                    row = dict(direction=key[0], method=m, pre=p, seed=seed, **r)
                    rows.append(row); fck.write(json.dumps(row) + "\n"); fck.flush(); os.fsync(fck.fileno())
                    print(row, flush=True)
    fck.close()
    df = pd.DataFrame(rows); df.to_csv(f"{a.out}/per_seed.csv", index=False)
    g = []
    for (d, m, p), x in df.groupby(["direction", "method", "pre"]):
        lo, hi = boot_ci(x.auroc)
        g.append(dict(direction=d, method=m, pre=p, auroc_mean=x.auroc.mean(), auroc_sd=x.auroc.std(ddof=1),
                      ci_lo=lo, ci_hi=hi, f1_src_thr=x.f1_src_thr.mean(), f1_oracle=x.f1_oracle.mean(),
                      gap_oracle_minus_src=(x.f1_oracle - x.f1_src_thr).mean(),
                      **{f"gap_{r}": (x.f1_oracle - x[f"f1_{r}"]).mean() for r in ("p90", "p95", "p99", "mean3sd")},
                      **{f"fpr_{r}": x[f"fpr_{r}"].mean() for r in ("p90", "p95", "p99", "mean3sd")},
                      fit_s=x.fit_seconds.mean()))
    pd.DataFrame(g).to_csv(f"{a.out}/summary.csv", index=False)
    # sensitivitas preprocessing: Wilcoxon berpasangan (seed) std_src vs varian lain
    tests = []
    for (d, m), x in df.groupby(["direction", "method"]):
        base = x[x.pre == "std_src"].sort_values("seed").auroc.values
        for p in set(x.pre) - {"std_src"}:
            o = x[x.pre == p].sort_values("seed").auroc.values
            if len(base) >= 5 and not np.allclose(base, o):
                tests.append(dict(direction=d, method=m, pre=p, p_wilcoxon=wilcoxon(base, o).pvalue,
                                  delta=float((o - base).mean())))
    pd.DataFrame(tests).to_csv(f"{a.out}/preprocessing_tests.csv", index=False)
    # stabilitas peringkat metode antar varian preprocessing (Kendall tau) + apakah juara berganti
    from scipy.stats import kendalltau
    rk = []
    for d, x in df.groupby("direction"):
        mean = x.groupby(["pre", "method"]).auroc.mean().unstack("method")
        pres = list(mean.index)
        for i in range(len(pres)):
            for j in range(i + 1, len(pres)):
                tau = kendalltau(mean.loc[pres[i]], mean.loc[pres[j]])[0]
                rk.append(dict(direction=d, pre_a=pres[i], pre_b=pres[j], kendall_tau=tau,
                               winner_a=mean.loc[pres[i]].idxmax(), winner_b=mean.loc[pres[j]].idxmax(),
                               winner_changes=mean.loc[pres[i]].idxmax() != mean.loc[pres[j]].idxmax()))
        # peringkat antar arah
    dmean = df.groupby(["direction", "method"]).auroc.mean().unstack("direction")
    if False:
        rk.append(dict(direction="CIC->UNSW vs UNSW->CIC", pre_a="all", pre_b="all",
                       kendall_tau=kendalltau(dmean.iloc[:, 0], dmean.iloc[:, 1])[0],
                       winner_a=dmean.iloc[:, 0].idxmax(), winner_b=dmean.iloc[:, 1].idxmax(),
                       winner_changes=dmean.iloc[:, 0].idxmax() != dmean.iloc[:, 1].idxmax()))
    pd.DataFrame(rk).to_csv(f"{a.out}/rank_stability.csv", index=False)
    json.dump(vars(a), open(f"{a.out}/config.json", "w"))
