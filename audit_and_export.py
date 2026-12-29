import os
import re
import json
import hashlib
import itertools
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

SEED = 42
TW_CAP = 3000
HD_MAX = 300000
HD_MIN_SE = 50
KMAX_HD = 8
FRAC = (0.70, 0.15, 0.15)
DB_RE = re.compile(r"DB\d{5}")
CUI_RE = re.compile(r"C\d{7}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_keys(S, se, n_drug, n_se):
    lo = np.minimum(S[:, 0], S[:, 1]).astype(np.int64)
    hi = np.maximum(S[:, 0], S[:, 1]).astype(np.int64)
    return (lo * n_drug + hi) * n_se + se


def stratified_assign(strata, seed=SEED, frac=FRAC):
    rng = np.random.RandomState(seed)
    N = len(strata)
    perm = rng.permutation(N)
    s = pd.Series(np.asarray(strata)[perm])
    rank = s.groupby(s).cumcount().values
    n = s.groupby(s).transform("size").values
    u = (rank + 0.5) / n
    out = np.empty(N, dtype=np.int64)
    out[perm] = np.where(u < frac[0], 0, np.where(u < frac[0] + frac[1], 1, 2))
    return out


def fit_vocab(smiles_list, train_drugs, max_vocab):
    fps = rdFingerprintGenerator.GetMorganGenerator(radius=2)
    sparse = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        sparse.append(
            {}
            if (mol is None or mol.GetNumAtoms() == 0)
            else dict(fps.GetSparseCountFingerprint(mol).GetNonzeroElements())
        )
    fit = np.unique(train_drugs)
    cnt = Counter()
    for i in fit:
        cnt.update(sparse[i].keys())
    max_df = max(2, int(0.3 * len(fit)))
    return [int(k) for k, c in sorted(cnt.items(), key=lambda kv: -kv[1]) if 2 <= c <= max_df][:max_vocab]


def run_audit_and_export(work_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    checksums = {}

    # 1. TWOSIDES Audit & Splits
    tw_root = work_dir / "Twosides"
    for fn in ["ddis.csv", "drug_smiles.csv"]:
        p = tw_root / fn
        checksums[f"Twosides/{fn}"] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    rng = np.random.RandomState(SEED)
    sm = pd.read_csv(tw_root / "drug_smiles.csv")
    drug_ids, smiles_tw = sm["drug_id"].tolist(), sm["smiles"].tolist()
    cat = pd.CategoricalDtype(drug_ids)
    d = pd.read_csv(
        tw_root / "ddis.csv",
        usecols=["d1", "d2", "type", "Neg samples"],
        dtype={"d1": cat, "d2": cat, "Neg samples": cat, "type": "int32"},
    )
    nd = len(drug_ids)
    a = d["d1"].cat.codes.values.astype(np.int64)
    b = d["d2"].cat.codes.values.astype(np.int64)
    t = d["type"].values.astype(np.int64)
    n = d["Neg samples"].cat.codes.values.astype(np.int64)
    nt_all = int(t.max()) + 1
    all_pos_keys = np.sort(set_keys(np.stack([a, b], 1), t, nd, nt_all))

    perm = rng.permutation(len(t))
    chosen = perm[pd.Series(perm).groupby(t[perm]).cumcount().values < TW_CAP]
    a, b, t, n = a[chosen], b[chosen], t[chosen], n[chosen]
    pos_S = np.stack([np.minimum(a, b), np.maximum(a, b)], 1)

    keep = n != a
    neg_S, neg_se = np.stack([np.minimum(a, n), np.maximum(a, n)], 1)[keep], t[keep]
    nk = set_keys(neg_S, neg_se, nd, nt_all)
    ok = ~np.isin(nk, all_pos_keys)
    neg_S, neg_se, nk = neg_S[ok], neg_se[ok], nk[ok]
    _, uniq = np.unique(nk, return_index=True)
    uniq = np.sort(uniq)
    neg_S, neg_se = neg_S[uniq], neg_se[uniq]

    S_tw = np.concatenate([pos_S, neg_S])
    se_tw = np.concatenate([t, neg_se])
    y_tw = np.concatenate([np.ones(len(pos_S)), np.zeros(len(neg_S))]).astype(int)
    split_tw = stratified_assign(se_tw * 2 + y_tw, SEED)
    tr_tw = S_tw[split_tw == 0]
    vocab_tw = fit_vocab(smiles_tw, tr_tw[tr_tw >= 0], 2048)

    np.savez_compressed(
        out_dir / "twosides_splits_and_vocab.npz",
        train_idx=np.where(split_tw == 0)[0],
        val_idx=np.where(split_tw == 1)[0],
        test_idx=np.where(split_tw == 2)[0],
        substructure_vocab=np.array(vocab_tw, dtype=np.int64),
    )

    # 2. HODDI v2 Audit, 10 Conflicting Pairs & Splits
    hd_base = work_dir / "HODDI" / "dataset" / "HODDI_v2"
    dict_path = hd_base / "dictionary" / "DrugBankID2SMILES.csv"
    checksums["HODDI_v2/dictionary/DrugBankID2SMILES.csv"] = {
        "bytes": dict_path.stat().st_size,
        "sha256": sha256_file(dict_path),
    }

    frames = []
    for lab, sub in [(1, "positive_samples"), (0, "negative_samples")]:
        for f in sorted((hd_base / "HODDI" / "HGNN" / sub).glob("*.csv")):
            m = re.match(r"(\d+)_drug", f.name)
            if not m or not (2 <= int(m.group(1)) <= KMAX_HD):
                continue
            checksums[f"HODDI_v2/{sub}/{f.name}"] = {"bytes": f.stat().st_size, "sha256": sha256_file(f)}
            df_tmp = pd.read_csv(f)
            frames.append(
                pd.DataFrame(
                    {
                        "drugs": df_tmp["DrugBankID"].astype(str).map(lambda s: sorted(set(DB_RE.findall(s)))),
                        "se": df_tmp["SE_above_0.9"].astype(str).map(lambda s: sorted(set(CUI_RE.findall(s)))),
                        "y": lab,
                        "source_file": f"{sub}/{f.name}",
                    }
                )
            )

    df = pd.concat(frames, ignore_index=True).explode("se").dropna(subset=["se"])
    df["k"] = df["drugs"].map(len)
    df = df[(df.k >= 2) & (df.k <= KMAX_HD)]
    df["combo"] = df["drugs"].map(lambda l: "|".join(l))

    t_smi = pd.read_csv(dict_path)
    mp = dict(zip(t_smi.iloc[:, 0].astype(str).str.extract(r"(DB\d{5})")[0], t_smi.iloc[:, 1].astype(str)))
    valid = {k for k, v in mp.items() if isinstance(k, str) and Chem.MolFromSmiles(v) is not None}
    df = df[df.drugs.map(lambda l: all(x in valid for x in l))]

    g = df.groupby(["combo", "se"])["y"].nunique()
    conflict = sorted(g[g > 1].index.tolist())
    conflict_rows = df[df.set_index(["combo", "se"]).index.isin(conflict)].sort_values(["combo", "se", "y"])
    conflict_summary = (
        conflict_rows.groupby(["combo", "se"])
        .agg(
            drug_count=("k", "first"),
            labels_present=("y", lambda x: sorted(set(x))),
            source_files=("source_file", lambda x: sorted(set(x))),
        )
        .reset_index()
    )
    conflict_summary.to_csv(out_dir / "hoddi_v2_conflicting_pairs.csv", index=False)

    if conflict:
        df = df[~df.set_index(["combo", "se"]).index.isin(set(conflict))]
    df = df.drop_duplicates(subset=["combo", "se", "y"])
    if len(df) > HD_MAX:
        df = pd.concat([x.sample(n=min(len(x), HD_MAX // 2), random_state=SEED) for _, x in df.groupby("y")])
    vc = df.se.value_counts()
    df = df[df.se.isin(vc[vc >= HD_MIN_SE].index)]

    drug_ids_hd = sorted(set(itertools.chain.from_iterable(df.drugs)))
    di = {d_id: i for i, d_id in enumerate(drug_ids_hd)}
    se_ids_hd = sorted(df.se.unique())
    si = {s_id: i for i, s_id in enumerate(se_ids_hd)}
    S_hd = -np.ones((len(df), KMAX_HD), dtype=np.int64)
    for r, l in enumerate(df.drugs):
        S_hd[r, : len(l)] = [di[x] for x in l]
    se_hd, y_hd = df.se.map(si).values.astype(np.int64), df.y.values.astype(int)
    split_hd = stratified_assign(se_hd * 2 + y_hd, SEED)
    tr_hd = S_hd[split_hd == 0]
    vocab_hd = fit_vocab([mp[d_id] for d_id in drug_ids_hd], tr_hd[tr_hd >= 0], 4096)

    np.savez_compressed(
        out_dir / "hoddi_v2_splits_and_vocab.npz",
        train_idx=np.where(split_hd == 0)[0],
        val_idx=np.where(split_hd == 1)[0],
        test_idx=np.where(split_hd == 2)[0],
        substructure_vocab=np.array(vocab_hd, dtype=np.int64),
    )

    with open(out_dir / "dataset_checksums.json", "w") as f:
        json.dump(checksums, f, indent=2)


if __name__ == "__main__":
    default_work = Path(r"E:\ddi_work\ddi_work") if os.name == "nt" else Path("/mnt/e/ddi_work/ddi_work")
    run_audit_and_export(default_work, Path("reproducibility_artifacts"))
