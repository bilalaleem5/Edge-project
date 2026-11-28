"""Export the JAX-trained Llama model + SentencePiece vocab to GGUF (F32). Quantized variants come from llama-quantize."""
import pickle, numpy as np, gguf, sentencepiece as spm
V,D,L,H,F,CTX=4096,256,4,4,768,256
p=pickle.load(open("model/params.pkl","rb")); sp=spm.SentencePieceProcessor(model_file="data/tok.model")
w=gguf.GGUFWriter("model/model-f32.gguf","llama")
w.add_name("edge-llm-5m"); w.add_context_length(CTX); w.add_embedding_length(D); w.add_block_count(L); w.add_feed_forward_length(F)
w.add_head_count(H); w.add_head_count_kv(H); w.add_layer_norm_rms_eps(1e-5); w.add_rope_dimension_count(D//H); w.add_rope_freq_base(10000.0)
w.add_file_type(gguf.LlamaFileType.ALL_F32); w.add_vocab_size(V)
toks,scores,types=[],[],[]
for i in range(V):
    t=sp.id_to_piece(i); toks.append(t.encode("utf-8")); scores.append(sp.get_score(i))
    types.append(2 if sp.is_unknown(i) else 3 if sp.is_control(i) else 6 if sp.is_byte(i) else 1)
w.add_tokenizer_model("llama"); w.add_tokenizer_pre("default") if hasattr(w,"add_tokenizer_pre") and False else None
w.add_token_list(toks); w.add_token_scores(scores); w.add_token_types(types)
w.add_bos_token_id(1); w.add_eos_token_id(2); w.add_unk_token_id(0); w.add_add_bos_token(True); w.add_add_eos_token(False); w.add_add_space_prefix(True)
a=lambda n,x: w.add_tensor(n,np.asarray(x,dtype=np.float32))
a("token_embd.weight",p["emb"]); a("output_norm.weight",p["out_norm"]); a("output.weight",p["output"])
for i,l in enumerate(p["layers"]):
    for k,n in [("attn_norm","attn_norm"),("wq","attn_q"),("wk","attn_k"),("wv","attn_v"),("wo","attn_output"),("ffn_norm","ffn_norm"),("w_gate","ffn_gate"),("w_up","ffn_up"),("w_down","ffn_down")]:
        a(f"blk.{i}.{n}.weight",l[k])
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); print("wrote model/model-f32.gguf")
