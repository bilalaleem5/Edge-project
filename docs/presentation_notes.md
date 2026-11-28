# 15-minute presentation: speaker notes

**Slide 1** (0:30) Introduce yourself and the question: how much quality do we give up when we compress an LLM so it fits an edge device?

**Slide 2** (1:00) Four motivations from the proposal. The constraint: a 7B model at FP16 needs about 14 GB just for weights, so compression is the key lever.

**Slide 3** (1:30) Six representative works. Each solves one layer of the stack; none compares deployment choices across accuracy, latency, memory together.

**Slide 4** (1:00) Be explicit that this project answers RQ2 only, in depth, rather than touching everything in the proposal.

**Slide 5** (1:30) Walk left to right. State the deviation upfront: this is not TinyLlama. Every script is in the GitHub repository.

**Slide 6** (1:15) Llama architecture: RMSNorm, RoPE, SwiGLU. Validation perplexity fell from 241.6 to 93.7. The model is under-trained, which I list as a limitation.

**Slide 7** (1:00) Why not perplexity alone: PPL differences between variants are tiny. KL divergence and top-1 agreement are far more sensitive.

**Slide 8** (1:30) Q8_0 is indistinguishable from F16 on perplexity. Q4_K_M: 3.08 times smaller for +0.15%. Note Q2_K is really 3.58 bits per weight because llama.cpp keeps the output matrix at higher precision.

**Slide 9** (1:15) Key insight. Perplexity moves about 1 percent while the top token changes at 12 percent of positions. This is why KL divergence and top-1 agreement should accompany perplexity.

**Slide 10** (1:15) Quantized variants were consistently faster than F16, but the ranking among them changed between runs on this shared single core, so I only claim the direction.

**Slide 11** (1:15) Be direct about limitations. The curve shape is the finding, not the absolute numbers.

**Slide 12** (1:00) Close with the practical takeaway and the next steps. Leave time for questions.

