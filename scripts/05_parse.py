"""Fill PPL/KLD columns from llama-perplexity logs, add deltas vs F16, make plots."""
import re, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
df=pd.read_csv("results/results.csv")
def g(log,pat):
    m=re.search(pat,log); return (float(m.group(1)),float(m.group(2) or 0)) if m else (None,None)
for i,q in enumerate(df.quant):
    L=open(f"results/ppl_{q}.log").read()
    df.loc[i,["ppl","ppl_err"]]=g(L,r"Mean PPL\(Q\)\s*:\s*([\d.]+)\s*±\s*([\d.]+)")
    df.loc[i,["mean_kld","kld_err"]]=g(L,r"Mean\s+KLD:\s*([\d.]+)\s*±\s*([\d.]+)")
    df.loc[i,"kld_p99"]=g(L,r"99\.0%\s+KLD:\s*([\d.]+)\s*()0?")[0]
    df.loc[i,["same_top_p","same_err"]]=g(L,r"Same top p:\s*([\d.]+)\s*±\s*([\d.]+)")
    df.loc[i,["rms_dp","rms_err"]]=g(L,r"RMS Δp\s*:\s*([\d.]+)\s*±\s*([\d.]+)")
b=df.loc[df.quant=="F16"].iloc[0]
df["ppl_delta_pct"]=(df.ppl/b.ppl-1)*100; df["size_vs_f16_pct"]=df.size_mb/b.size_mb*100
df["compression_x"]=b.size_mb/df.size_mb
df.to_csv("results/results.csv",index=False); print(df[["quant","size_mb","compression_x","ppl","ppl_delta_pct","mean_kld","same_top_p","tg64_tps","pp32_tps","peak_rss_mb"]].round(4).to_string())
fig,ax=plt.subplots(1,3,figsize=(15,4.2))
ax[0].errorbar(df.size_mb,df.ppl,yerr=df.ppl_err,fmt="o-")
for _,r in df.iterrows(): ax[0].annotate(r.quant,(r.size_mb,r.ppl),textcoords="offset points",xytext=(4,6),fontsize=8)
ax[0].set(xlabel="Model size (MiB)",ylabel="Test perplexity",title="Quality vs size")
ax[1].bar(df.quant,df.mean_kld); ax[1].set_yscale("log"); ax[1].set(ylabel="Mean KL divergence vs F16 (log)",title="Output distribution drift"); ax[1].tick_params(axis="x",rotation=45)
ax[2].bar(df.quant,df.same_top_p); ax[2].set_ylim(85,100.5); ax[2].set(ylabel="Same top-1 token as F16 (%)",title="Top-1 agreement"); ax[2].tick_params(axis="x",rotation=45)
plt.tight_layout(); plt.savefig("results/quality_vs_size.png",dpi=140)
fig,ax=plt.subplots(1,2,figsize=(10,4)); x=range(len(df))
ax[0].bar(x,df.tg64_tps,yerr=df.tg64_std); ax[0].set_xticks(list(x)); ax[0].set_xticklabels(df.quant,rotation=45); ax[0].set(ylabel="tokens/s (1 thread)",title="Generation speed (tg64)")
ax[1].bar(x,df.pp32_tps,yerr=df.pp32_std); ax[1].set_xticks(list(x)); ax[1].set_xticklabels(df.quant,rotation=45); ax[1].set(ylabel="tokens/s (1 thread)",title="Prompt processing (pp32)")
plt.tight_layout(); plt.savefig("results/speed.png",dpi=140)
