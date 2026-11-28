"""Paper figures + paired-PPL table inputs. Run from project root after 04_bench.py and 05_parse.py."""
import re, math, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d=pd.read_csv("results/results.csv"); s=pd.read_csv("results/speed_run2.csv"); rows=[]
for q in d.quant:
    L=open(f"results/ppl_{q}.log").read(); m=re.search(r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*(-?[\d.]+)\s*±\s*([\d.]+)",L); x,e=float(m.group(1)),float(m.group(2))
    rows.append((q,(math.exp(x)-1)*100,e*100,x/e if e else 0))
p=pd.DataFrame(rows,columns=["quant","dppl_pct","dppl_err","z"]); p.to_csv("results/paired_dppl.csv",index=False)
d=d.merge(p,on="quant").merge(s[["quant","pp32_tps_run2","tg64_tps_run2","tg64_std"]].rename(columns={"tg64_std":"tg64_std2"}),on="quant"); d.to_csv("results/results_full.csv",index=False)
q=d.quant.tolist(); O="paper/figures/"; plt.rcParams.update({"font.size":9})
fig,ax=plt.subplots(figsize=(5.2,3.3)); ax.errorbar(d.compression_x[1:],d.dppl_pct[1:],yerr=d.dppl_err[1:],fmt="o-",capsize=3)
for _,r in d.iloc[1:].iterrows(): ax.annotate(r.quant,(r.compression_x,r.dppl_pct),textcoords="offset points",xytext=(-4,7),fontsize=8,ha="right" if r.quant=="Q2_K" else "center")
ax.set(xlabel="Compression vs F16 (x)",ylabel="Paired $\\Delta$PPL vs F16 (%)",title="Perplexity change (paired, $\\pm$1 s.e.)"); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig(O+"fig_dppl.png",dpi=200); plt.close()
fig,ax=plt.subplots(figsize=(5.2,3.2)); ax.bar(q[1:],d.mean_kld[1:],color="#4c72b0"); ax.set_yscale("log"); ax.set(ylabel="Mean KLD vs F16 (nats, log)",title="Output-distribution drift"); ax.tick_params(axis="x",rotation=40); ax.grid(alpha=.3,axis="y"); plt.tight_layout(); plt.savefig(O+"fig_kld.png",dpi=200); plt.close()
fig,ax=plt.subplots(figsize=(5.2,3.2)); ax.bar(q,d.same_top_p,color="#55a868"); ax.set_ylim(85,100.5)
for i,v in enumerate(d.same_top_p): ax.text(i,v+.2,f"{v:.1f}",ha="center",fontsize=7)
ax.set(ylabel="Same top-1 token as F16 (%)",title="Top-1 agreement"); ax.tick_params(axis="x",rotation=40); plt.tight_layout(); plt.savefig(O+"fig_top1.png",dpi=200); plt.close()
fig,ax=plt.subplots(figsize=(5.4,3.3)); w=.38; xi=range(len(q))
ax.bar([i-w/2 for i in xi],d.tg64_tps,w,yerr=d.tg64_std,label="run 1 (5 reps)",capsize=2); ax.bar([i+w/2 for i in xi],d.tg64_tps_run2,w,yerr=d.tg64_std2,label="run 2 (10 reps)",capsize=2)
ax.set_xticks(list(xi)); ax.set_xticklabels(q,rotation=40); ax.set(ylabel="tokens/s (1 thread)",title="Generation speed (tg64), two independent runs"); ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(O+"fig_speed.png",dpi=200); plt.close()
fig,ax=plt.subplots(figsize=(5.2,3.2)); ax.bar(q,d.peak_rss_mb,color="#c44e52"); ax.bar(q,d.size_mb,color="#8172b2"); ax.set(ylabel="MiB",title="Peak RSS (red) vs file size (purple)"); ax.tick_params(axis="x",rotation=40); plt.tight_layout(); plt.savefig(O+"fig_mem.png",dpi=200)
