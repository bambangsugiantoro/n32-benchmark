"""Writes tab1.tex and tab2.tex for the n32 paper from the benchmark output folder:
    python make_tables.py path/to/hasil_four"""
import sys, os, pandas as pd
folder = sys.argv[1] if len(sys.argv) > 1 else "results_four"
s = pd.read_csv(os.path.join(folder, "summary.csv"))
s["src"] = s.direction.str.split("->").str[0]; s["tgt"] = s.direction.str.split("->").str[1]
METH = ["iforest", "pca", "knn", "ocsvm", "lof", "ae"]
MN = {"iforest": "Isolation Forest", "pca": "PCA", "knn": "kNN", "ocsvm": "One-class SVM", "lof": "LOF", "ae": "Autoencoder"}
NETS = ["CIC", "UNSW", "TON", "BOT"]
NN = {"CIC": "CIC", "UNSW": "UNSW", "TON": "ToN", "BOT": "BoT"}
DIRS = [f"{a}->{b}" for b in NETS for a in NETS if a != b]
PRE = ["std_src", "quantile_src", "std_tgt_unlabeled"]
x = s[s.pre == "std_src"]
A = {(m, d): x[(x.method == m) & (x.direction == d)].auroc_mean.iloc[0] for m in METH for d in DIRS}
best = {d: max(METH, key=lambda m: A[(m, d)]) for d in DIRS}
mx_sd = x.auroc_sd.max()
L = [r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{3.2pt}",
     r"\caption{Mean AUROC over 10 seeds on the target network under source-only standardisation (the protocol that uses no target data at all; best per column in bold; 0.5 is chance). Columns are grouped by target network; the source network is named in the second header row. Cells below 0.5 are in italics. Seed-to-seed SD is at most %.2f; 95\%% bootstrap intervals and the two other preprocessing schemes are in Figure~\ref{fig:auroc} and the released \texttt{summary.csv}.}\label{tab:auroc}" % mx_sd,
     r"\begin{tabular}{l" + "ccc" * 4 + r"c}\toprule",
     " & " + " & ".join(r"\multicolumn{3}{c}{target: %s}" % NN[t] for t in NETS) + r" & \\",
     "Detector & " + " & ".join(NN[a] for t in NETS for a in NETS if a != t) + r" & Mean\\\midrule"]
for m in METH:
    cells = []
    for d in DIRS:
        v = f"{A[(m, d)]:.2f}"
        if A[(m, d)] < 0.5: v = r"\textit{" + v + "}"
        if best[d] == m: v = r"\textbf{" + v + "}"
        cells.append(v)
    L.append(MN[m] + " & " + " & ".join(cells) + f" & {sum(A[(m, d)] for d in DIRS) / 12:.2f}" + r"\\")
L.append(r"\bottomrule\end{tabular}\end{table*}")
open("tab1.tex", "w").write("\n".join(L) + "\n")
# Table 2: mean AUROC over the 12 directions per scheme and number of directions in which the detector ranks first
M = s.pivot_table(index="method", columns="pre", values="auroc_mean")
w = s.loc[s.groupby(["direction", "pre"]).auroc_mean.idxmax()]
W = w.groupby(["method", "pre"]).size().unstack(fill_value=0).reindex(index=METH, columns=PRE, fill_value=0)
L = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}",
     r"\caption{Mean AUROC over the 12 transfer directions (10 seeds each) and number of directions (out of 12) in which the detector ranks first, for each preprocessing scheme. Std.\ (source) and Quantile use source statistics only; Std.\ (target) uses unlabelled target features.}\label{tab:pre}",
     r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lcccccc}\toprule",
     r" & \multicolumn{3}{c}{Mean AUROC} & \multicolumn{3}{c}{Wins (of 12)}\\",
     r"Detector & Std.\ (src) & Quant. & Std.\ (tgt) & Std.\ (src) & Quant. & Std.\ (tgt)\\\midrule"]
for m in METH:
    L.append(MN[m] + " & " + " & ".join(f"{M.loc[m, p]:.2f}" for p in PRE) + " & " + " & ".join(str(int(W.loc[m, p])) for p in PRE) + r"\\")
L.append(r"\bottomrule\end{tabular}}\end{table}")
open("tab2.tex", "w").write("\n".join(L) + "\n")
print(open("tab1.tex").read()); print(open("tab2.tex").read())
