import pandas as pd, os
FLOOR, SEED, TARGET = 2000, 42, 1500000
common = [c for c in pd.read_parquet('data/cic_mid.parquet').columns if c != 'label']
R = 'data_ext/'
src = {'ton': R + '02934b58528a226b_NFV3DATA-A11964_A11964/data/NF-ToN-IoT-v3.csv',
       'bot': R + 'd509c9db7490cf92_NFV3DATA-A11964_A11964/data/NF-BoT-IoT-v3.csv'}
os.makedirs('data_four', exist_ok=True)
for k, p in src.items():
    df = pd.read_csv(p, engine='pyarrow'); frac = min(1.0, TARGET / len(df)); keep = []
    for _, g in df.groupby('Attack'):
        kk = int(round(len(g) * frac))
        if len(g) <= FLOOR or kk >= len(g): keep.extend(g.index)
        else: keep.extend(g.sample(n=max(kk, min(len(g), FLOOR)), random_state=SEED).index)
    o = df.loc[keep].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    print(k, len(df), '->', len(o), o['Attack'].value_counts().to_dict(), flush=True)
    X = o[common].astype('float64').replace([float('inf'), float('-inf')], 0).fillna(0)
    X['label'] = o['Label'].astype(int).values
    X.to_parquet('data_four/' + k + '_mid.parquet'); print(k, X.shape, 'attack share', X.label.mean(), 'benign', int((X.label == 0).sum()), flush=True)
    del df, o, X
