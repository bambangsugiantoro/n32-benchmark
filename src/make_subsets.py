import sys, pandas as pd
FLOOR, SEED = 2000, 42
src, dst, target = sys.argv[1], sys.argv[2], int(sys.argv[3])
df = pd.read_parquet(src); frac = min(1.0, target / len(df)); keep = []
for _, g in df.groupby("Attack"):
    k = int(round(len(g) * frac))
    if len(g) <= FLOOR or k >= len(g): keep.extend(g.index)
    else: keep.extend(g.sample(n=max(k, min(len(g), FLOOR)), random_state=SEED).index)
out = df.loc[keep].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
out.to_parquet(dst); print(dst, len(out), "rows; attack share", out["Label"].mean())
