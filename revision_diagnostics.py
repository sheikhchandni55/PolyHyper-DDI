import os, re, time, random, itertools
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42

def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def set_keys(S, se, n_drug, n_se):
    lo = np.minimum(S[:, 0], S[:, 1]).astype(np.int64)
    hi = np.maximum(S[:, 0], S[:, 1]).astype(np.int64)
    return (lo * n_drug + hi) * n_se + se

def logit_np(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

# 1. Issue 5 Diagnostic: Cold-Drug Substructure Vocabulary Coverage
def run_cold_drug_vocab_diagnostic(tw_root: Path):
    rng = np.random.RandomState(SEED)
    sm = pd.read_csv(tw_root / 'drug_smiles.csv')
    drug_ids, smiles = sm['drug_id'].tolist(), sm['smiles'].tolist()
    cat = pd.CategoricalDtype(drug_ids)
    d = pd.read_csv(tw_root / 'ddis.csv', usecols=['d1', 'd2', 'type', 'Neg samples'],
                    dtype={'d1': cat, 'd2': cat, 'Neg samples': cat, 'type': 'int32'})
    ND = len(drug_ids)
    a, b, t, n = d['d1'].cat.codes.values.astype(np.int64), d['d2'].cat.codes.values.astype(np.int64), d['type'].values.astype(np.int64), d['Neg samples'].cat.codes.values.astype(np.int64)
    NT_all = int(t.max()) + 1
    all_pos_keys = np.sort(set_keys(np.stack([a, b], 1), t, ND, NT_all))
    perm = rng.permutation(len(t))
    chosen = perm[pd.Series(perm).groupby(t[perm]).cumcount().values < 3000]
    a, b, t, n = a[chosen], b[chosen], t[chosen], n[chosen]
    pos_S = np.stack([np.minimum(a, b), np.maximum(a, b)], 1)
    keep = n != a
    neg_S, neg_se = np.stack([np.minimum(a, n), np.maximum(a, n)], 1)[keep], t[keep]
    nk = set_keys(neg_S, neg_se, ND, NT_all)
    ok = ~np.isin(nk, all_pos_keys)
    neg_S, neg_se, nk = neg_S[ok], neg_se[ok], nk[ok]
    _, uniq = np.unique(nk, return_index=True); uniq = np.sort(uniq)
    S_tw = np.concatenate([pos_S, neg_S[uniq]])

    rng_sp = np.random.RandomState(SEED)
    gd = rng_sp.choice(3, size=ND, p=np.array([0.837, 0.082, 0.081]))
    rk = np.where(S_tw >= 0, gd[np.clip(S_tw, 0, None)], -1).max(1)
    tr_idx, te_idx = np.where(rk == 0)[0], np.where(rk == 2)[0]

    fps = rdFingerprintGenerator.GetMorganGenerator(radius=2)
    sparse = [dict(fps.GetSparseCountFingerprint(Chem.MolFromSmiles(smi)).GetNonzeroElements()) for smi in smiles]
    tr_drugs = np.unique(S_tw[tr_idx])
    te_drugs = np.setdiff1d(np.unique(S_tw[te_idx]), tr_drugs)
    cnt = Counter()
    for i in tr_drugs: cnt.update(sparse[i].keys())
    max_df = max(2, int(0.3 * len(tr_drugs)))
    vocab = set([k for k, c in sorted(cnt.items(), key=lambda kv: -kv[1]) if 2 <= c <= max_df][:2048])

    tr_cov = [len(set(sparse[i].keys()) & vocab) / max(1, len(sparse[i])) for i in tr_drugs]
    te_cov = [len(set(sparse[i].keys()) & vocab) / max(1, len(sparse[i])) for i in te_drugs]
    te_zero = sum(len(set(sparse[i].keys()) & vocab) == 0 for i in te_drugs)
    print(f"[Diagnostic 1] Train drugs: {len(tr_drugs)} (cov {100*np.mean(tr_cov):.1f}%) | Unseen test drugs: {len(te_drugs)} (cov {100*np.mean(te_cov):.1f}%, zero-match: {te_zero})")

 Baseline: HODDI v2 Trivial Empirical Priors
def run_hoddi_trivial_priors(hd_root: Path):
    hd_base = hd_root / "dataset" / "HODDI_v2"
    dict_path = hd_base / "dictionary" / "DrugBankID2SMILES.csv"
    DB_RE, CUI_RE = re.compile(r"DB\d{5}"), re.compile(r"C\d{7}")
    frames = []
    for lab, sub in [(1, "positive_samples"), (0, "negative_samples")]:
        for f in sorted((hd_base / "HODDI" / "HGNN" / sub).glob("*.csv")):
            m = re.match(r"(\d+)_drug", f.name)
            if not m or not (2 <= int(m.group(1)) <= 8): continue
            df_tmp = pd.read_csv(f)
            frames.append(pd.DataFrame({
                "drugs": df_tmp["DrugBankID"].astype(str).map(lambda s: sorted(set(DB_RE.findall(s)))),
                "se": df_tmp["SE_above_0.9"].astype(str).map(lambda s: sorted(set(CUI_RE.findall(s)))),
                "y": lab
            }))
    df_hd = pd.concat(frames, ignore_index=True).explode("se").dropna(subset=["se"])
    df_hd = df_hd[df_hd["drugs"].map(len).between(2, 8)]
    df_hd["combo"] = df_hd["drugs"].map(lambda l: "|".join(l))
    t_smi = pd.read_csv(dict_path)
    mp = dict(zip(t_smi.iloc[:, 0].astype(str).str.extract(r"(DB\d{5})")[0], t_smi.iloc[:, 1].astype(str)))
    valid = {k for k, v in mp.items() if isinstance(k, str) and Chem.MolFromSmiles(v) is not None}
    df_hd = df_hd[df_hd.drugs.map(lambda l: all(x in valid for x in l))]
    g = df_hd.groupby(["combo", "se"])["y"].nunique()
    df_hd = df_hd[~df_hd.set_index(["combo", "se"]).index.isin(set(g[g > 1].index))].drop_duplicates(subset=["combo", "se", "y"])
    if len(df_hd) > 300000:
        df_hd = pd.concat([x.sample(n=min(len(x), 150000), random_state=SEED) for _, x in df_hd.groupby("y")])
    vc = df_hd.se.value_counts()
    df_hd = df_hd[df_hd.se.isin(vc[vc >= 50].index)].reset_index(drop=True)

    se_codes = pd.Categorical(df_hd["se"], categories=sorted(df_hd["se"].unique())).codes
    strata = se_codes * 2 + df_hd["y"].values.astype(int)
    rng_hd = np.random.RandomState(SEED); perm_hd = rng_hd.permutation(len(strata))
    s_hd = pd.Series(strata[perm_hd])
    u_hd = (s_hd.groupby(s_hd).cumcount().values + 0.5) / s_hd.groupby(s_hd).transform('size').values
    split_hd = np.empty(len(strata), dtype=np.int64)
    split_hd[perm_hd] = np.where(u_hd < 0.70, 0, np.where(u_hd < 0.85, 1, 2))

    tr_hd, te_hd = df_hd.iloc[split_hd == 0], df_hd.iloc[split_hd == 2]
    y_te = te_hd["y"].values
    se_prior = tr_hd.groupby("se")["y"].mean().to_dict()
    p_se = te_hd["se"].map(lambda s: se_prior.get(s, tr_hd["y"].mean())).values

    drug_pos, drug_tot = {}, {}
    for drugs, y in zip(tr_hd["drugs"], tr_hd["y"]):
        for dr in drugs:
            drug_tot[dr] = drug_tot.get(dr, 0) + 1
            drug_pos[dr] = drug_pos.get(dr, 0) + y
    drug_rate = {dr: (drug_pos[dr] + 1.0) / (drug_tot[dr] + 2.0) for dr in drug_tot}
    p_pop = te_hd["drugs"].map(lambda l: np.mean([drug_rate.get(dr, tr_hd["y"].mean()) for dr in l])).values

    for name, p in [("Constant Prior (75.1%)", np.full(len(y_te), tr_hd["y"].mean())),
                    ("Per-Effect Prior", p_se),
                    ("Drug-Popularity Rule", p_pop)]:
        print(f"[HODDI Prior] {name:22s} | Acc={accuracy_score(y_te, p>=0.5):.4f} | AUROC={roc_auc_score(y_te, p):.4f} | AUPRC={average_precision_score(y_te, p):.4f}")

if __name__ == "__main__":
    work = Path(r"E:\ddi_work\ddi_work") if os.name == "nt" else Path("/mnt/e/ddi_work/ddi_work")
    run_cold_drug_vocab_diagnostic(work / "Twosides")
    run_hoddi_trivial_priors(work / "HODDI")
