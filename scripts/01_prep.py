"""Build train/val/test text splits (by whole book) and train a SentencePiece tokenizer."""
import glob, os, re, sentencepiece as spm
HOLD_VAL  = ["austen-persuasion.txt"]
HOLD_TEST = ["chesterton-brown.txt"]
def clean(t): return re.sub(r"[ \t]+"," ",re.sub(r"\r","",t)).strip()
tr, va, te = [], [], []
for f in sorted(glob.glob("gutenberg/*.txt")):
    b = os.path.basename(f); t = clean(open(f, encoding="latin-1").read())
    (va if b in HOLD_VAL else te if b in HOLD_TEST else tr).append(t)
for n, d in [("train", tr), ("val", va), ("test", te)]:
    open(f"data/{n}.txt", "w").write("\n\n".join(d)); print(n, sum(map(len, d)), "chars")
spm.SentencePieceTrainer.train(input="data/train.txt", model_prefix="data/tok", vocab_size=4096,
    model_type="bpe", character_coverage=1.0, byte_fallback=True, split_digits=True,
    pad_id=-1, unk_id=0, bos_id=1, eos_id=2, input_sentence_size=2000000, shuffle_input_sentence=True,
    train_extremely_large_corpus=False, normalization_rule_name="identity", add_dummy_prefix=True)
