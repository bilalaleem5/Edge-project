"""Quantization sweep with llama.cpp: size, speed (llama-bench, 5 reps), peak RSS, perplexity + KL-divergence vs F16 baseline on held-out book."""
import subprocess, json, re, os, sys, resource, csv
B="llama.cpp/build/bin/"; M="model/"; TEST="data/test.txt"
QUANTS=["F16","Q8_0","Q6_K","Q5_K_M","Q4_K_M","Q4_0","Q3_K_M","Q2_K"]
def run_rss(cmd):
    import tempfile
    with tempfile.TemporaryFile("w+") as o:
        pr=subprocess.Popen(cmd,stdout=o,stderr=subprocess.DEVNULL); _,st,ru=os.wait4(pr.pid,0); o.seek(0); return o.read(),ru.ru_maxrss/1024
def run(cmd,**k): return subprocess.run(cmd,capture_output=True,text=True,**k)
for q in QUANTS:
    out=f"{M}model-{q.lower()}.gguf"
    if not os.path.exists(out): r=run([B+"llama-quantize",M+"model-f32.gguf",out,q,"1"]); print(q,"quantized",r.returncode,flush=True)
# baseline logits (F16) for KL divergence
base=f"{M}f16.kld"
r=run([B+"llama-perplexity","-m",M+"model-f16.gguf","-f",TEST,"-c","256","-t","1","--kl-divergence-base",base]); open("results/ppl_f16_base.log","w").write(r.stdout+r.stderr)
rows=[]
for q in QUANTS:
    f=f"{M}model-{q.lower()}.gguf"; size=os.path.getsize(f)
    r=run([B+"llama-perplexity","-m",f,"-f",TEST,"-c","256","-t","1","--kl-divergence-base",base,"--kl-divergence"]); log=r.stdout+r.stderr; open(f"results/ppl_{q}.log","w").write(log)
    ppl=re.search(r"Mean PPL\(Q\)\s*:\s*([\d.]+)\s*\+/-\s*([\d.]+)",log); kld=re.search(r"Mean\s+KLD:\s*([\d.]+)\s*\+/-\s*([\d.]+)",log)
    same=re.search(r"Same top p:\s*([\d.]+)",log); rmsdp=re.search(r"RMS Δp\s*:\s*([\d.]+)",log); p99=re.search(r"99.0%\s+KLD:\s*([\d.]+)",log)
    bout,rss=run_rss([B+"llama-bench","-m",f,"-t","1","-p","32","-n","64","-r","5","-o","json"])
    d=json.loads(bout[bout.index("["):bout.rindex("]")+1])
    pp=[x for x in d if x["n_prompt"]>0][0]; tg=[x for x in d if x["n_gen"]>0][0]
    rows.append(dict(quant=q,size_mb=round(size/2**20,3),ppl=float(ppl.group(1)) if ppl else None,ppl_err=float(ppl.group(2)) if ppl else None,
        mean_kld=float(kld.group(1)) if kld else None,same_top_p=float(same.group(1)) if same else None,rms_dp=float(rmsdp.group(1)) if rmsdp else None,
        kld_p99=float(p99.group(1)) if p99 else None,pp32_tps=round(pp["avg_ts"],1),pp32_std=round(pp["stddev_ts"],1),tg64_tps=round(tg["avg_ts"],1),tg64_std=round(tg["stddev_ts"],1),
        ttft_ms_32tok=round(32/pp["avg_ts"]*1000+1000/tg["avg_ts"],2),peak_rss_mb=round(rss,1)))
    print(rows[-1],flush=True)
w=csv.DictWriter(open("results/results.csv","w"),fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
