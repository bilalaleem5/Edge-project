"""Generate LaTeX tables from results_full.csv / bpw.txt so no number is typed by hand."""
import pandas as pd
d=pd.read_csv("../results/results_full.csv"); bpw={l.split()[0]:float(l.split()[2]) for l in open("../results/bpw.txt")}
d["bpw"]=d.quant.map(bpw); f=d.iloc[0]
tx=lambda q:q.replace("_","\\_")
# Table: quality
r=["\\begin{tabular}{@{}lrrrrrr@{}}\\toprule","Quant & MiB & bits/w & Comp. & $\\Delta$PPL (\\%) & KLD$\\times10^{3}$ & Top-1 (\\%)\\\\\\midrule"]
for _,x in d.iterrows():
    dp="--" if x.quant=="F16" else f"{x.dppl_pct:+.3f}$\\pm${x.dppl_err:.3f}"
    kl="--" if x.quant=="F16" else f"{x.mean_kld*1000:.2f}"
    r.append(f"{tx(x.quant)} & {x.size_mb:.2f} & {x.bpw:.2f} & {x.compression_x:.2f}$\\times$ & {dp} & {kl} & {x.same_top_p:.2f}\\\\")
r.append("\\bottomrule\\end{tabular}"); open("tables/quality.tex","w").write("\n".join(r))
# Table: speed
r=["\\begin{tabular}{@{}lrrrrr@{}}\\toprule","Quant & pp32 r1 & pp32 r2 & tg64 r1 & tg64 r2 & RSS (MiB)\\\\\\midrule"]
for _,x in d.iterrows(): r.append(f"{tx(x.quant)} & {x.pp32_tps:,.0f} & {x.pp32_tps_run2:,.0f} & {x.tg64_tps:,.0f} & {x.tg64_tps_run2:,.0f} & {x.peak_rss_mb:.1f}\\\\".replace(",","\\,"))
r.append("\\bottomrule\\end{tabular}"); open("tables/speed.tex","w").write("\n".join(r))
# Table: speedup ratios vs same-run F16
r=["\\begin{tabular}{@{}lrrrr@{}}\\toprule","Quant & pp r1 & pp r2 & tg r1 & tg r2\\\\\\midrule"]
for _,x in d.iloc[1:].iterrows(): r.append(f"{tx(x.quant)} & {x.pp32_tps/f.pp32_tps:.2f}$\\times$ & {x.pp32_tps_run2/f.pp32_tps_run2:.2f}$\\times$ & {x.tg64_tps/f.tg64_tps:.2f}$\\times$ & {x.tg64_tps_run2/f.tg64_tps_run2:.2f}$\\times$\\\\")
r.append("\\bottomrule\\end{tabular}"); open("tables/ratios.tex","w").write("\n".join(r))
# Table: TTFT
r=["\\begin{tabular}{@{}lr@{}}\\toprule","Quant & TTFT est. (ms)\\\\\\midrule"]
for _,x in d.iterrows(): r.append(f"{tx(x.quant)} & {x.ttft_ms_32tok:.2f}\\\\")
r.append("\\bottomrule\\end{tabular}"); open("tables/ttft.tex","w").write("\n".join(r))
print(open("tables/quality.tex").read())
