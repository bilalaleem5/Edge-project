"""Train a ~5.5M-param Llama-architecture LM from scratch on CPU with JAX (RMSNorm, interleaved RoPE, SwiGLU, no bias, untied head)."""
import sys, time, math, pickle, numpy as np, jax, jax.numpy as jnp, sentencepiece as spm
STEPS=int(sys.argv[1]); BS=int(sys.argv[2]) if len(sys.argv)>2 else 16
V,D,L,H,F,CTX=4096,256,4,4,768,256; HD=D//H; LR=3e-3; EPS=1e-5; THETA=10000.0
np.random.seed(0)
sp=spm.SentencePieceProcessor(model_file="data/tok.model")
def enc(p):
    import os
    c=p.replace(".txt",".npy")
    if os.path.exists(c): return np.load(c)
    a=np.array(sp.encode(open(p).read()),dtype=np.int32); np.save(c,a); return a
tr,va=enc("data/train.txt"),enc("data/val.txt"); enc("data/test.txt"); print("train tok",len(tr),"val tok",len(va),flush=True)
def init(key):
    ks=iter(jax.random.split(key,64)); n=lambda s,sc=0.02: sc*jax.random.normal(next(ks),s,jnp.float32)
    p={"emb":n((V,D)),"out_norm":jnp.ones(D),"output":n((V,D)),"layers":[]}
    for _ in range(L):
        p["layers"].append({"attn_norm":jnp.ones(D),"wq":n((D,D)),"wk":n((D,D)),"wv":n((D,D)),"wo":n((D,D),0.02/math.sqrt(2*L)),
            "ffn_norm":jnp.ones(D),"w_gate":n((F,D)),"w_up":n((F,D)),"w_down":n((D,F),0.02/math.sqrt(2*L))})
    return p
def rms(x,g): return x*jax.lax.rsqrt(jnp.mean(x*x,-1,keepdims=True)+EPS)*g
inv=1.0/(THETA**(jnp.arange(0,HD,2)/HD))
def rope(x,T):  # interleaved pairs (2i,2i+1): llama.cpp "norm" rope for arch llama
    ang=jnp.arange(T)[:,None]*inv[None,:]; c,s=jnp.cos(ang)[None,:,None,:],jnp.sin(ang)[None,:,None,:]
    x1,x2=x[...,0::2],x[...,1::2]; return jnp.stack([x1*c-x2*s,x1*s+x2*c],-1).reshape(x.shape)
def fwd(p,tok):
    B,T=tok.shape; x=p["emb"][tok]; mask=jnp.tril(jnp.ones((T,T),bool))
    for l in p["layers"]:
        h=rms(x,l["attn_norm"]); q=(h@l["wq"].T).reshape(B,T,H,HD); k=(h@l["wk"].T).reshape(B,T,H,HD); v=(h@l["wv"].T).reshape(B,T,H,HD)
        q,k=rope(q,T),rope(k,T); a=jnp.einsum("bthd,bshd->bhts",q,k)/math.sqrt(HD); a=jnp.where(mask,a,-1e30); a=jax.nn.softmax(a,-1)
        x=x+(jnp.einsum("bhts,bshd->bthd",a,v).reshape(B,T,D))@l["wo"].T
        h=rms(x,l["ffn_norm"]); x=x+(jax.nn.silu(h@l["w_gate"].T)*(h@l["w_up"].T))@l["w_down"].T
    return rms(x,p["out_norm"])@p["output"].T
def loss_fn(p,x,y):
    lg=fwd(p,x); lp=jax.nn.log_softmax(lg,-1); return -jnp.mean(jnp.take_along_axis(lp,y[...,None],-1))
def lr_at(s,w=30): return LR*(s+1)/w if s<w else 0.1*LR+0.9*LR*0.5*(1+math.cos(math.pi*(s-w)/max(1,STEPS-w)))
@jax.jit
def step(p,m,v,t,lr,x,y):
    ls,g=jax.value_and_grad(loss_fn)(p,x,y)
    gn=jnp.sqrt(sum(jnp.sum(a*a) for a in jax.tree_util.tree_leaves(g))); sc=jnp.minimum(1.0,1.0/(gn+1e-6)); g=jax.tree_util.tree_map(lambda a:a*sc,g)
    b1,b2=0.9,0.95; m=jax.tree_util.tree_map(lambda a,b:b1*a+(1-b1)*b,m,g); v=jax.tree_util.tree_map(lambda a,b:b2*a+(1-b2)*b*b,v,g)
    def upd(pp,mm,vv):
        mh=mm/(1-b1**t); vh=vv/(1-b2**t); wd=0.1*pp if pp.ndim==2 else 0.0
        return pp-lr*(mh/(jnp.sqrt(vh)+1e-8)+wd)
    return jax.tree_util.tree_map(upd,p,m,v),m,v,ls
evl=jax.jit(loss_fn)
def batch(d,bs):
    ix=np.random.randint(0,len(d)-CTX-1,bs); return (np.stack([d[i:i+CTX] for i in ix]).astype(np.int32),np.stack([d[i+1:i+CTX+1] for i in ix]).astype(np.int32))
def val(p):
    rng=np.random.RandomState(1); ls=[]
    for i in range(0,16):
        j=rng.randint(0,len(va)-CTX-1,8); x=np.stack([va[a:a+CTX] for a in j]); y=np.stack([va[a+1:a+CTX+1] for a in j]); ls.append(float(evl(p,x,y)))
    return float(np.mean(ls))
p=init(jax.random.PRNGKey(0)); print("params %.2fM"%(sum(a.size for a in jax.tree_util.tree_leaves(p))/1e6),flush=True)
m=jax.tree_util.tree_map(jnp.zeros_like,p); v=jax.tree_util.tree_map(jnp.zeros_like,p); t0=time.time()
for s in range(STEPS):
    x,y=batch(tr,BS); p,m,v,ls=step(p,m,v,float(s+1),lr_at(s),x,y)
    if s%20==0: print(f"step {s}/{STEPS} loss {float(ls):.3f} elapsed {time.time()-t0:.0f}s",flush=True)
    if (s%100==0 and s>0) or s==STEPS-1:
        vl=val(p); print(f"  VAL loss {vl:.3f} ppl {math.exp(vl):.1f}",flush=True)
        pickle.dump(jax.tree_util.tree_map(np.asarray,p),open("model/params.pkl","wb"))
print("DONE",time.time()-t0,flush=True)
