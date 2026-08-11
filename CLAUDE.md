# diffusionVAE — notes for Claude

scvi-tools spatial-genomics model: infers 2D cell position from feature-barcode tag counts
via a Fick's-law diffusion decoder. Two inference paths:
- **grid** (`position_inference="grid"`): exact per-cell marginalisation over a lattice; optional
  sub-grid refinement `get_latent_representation(refine="gaussian" | "local_grid")`.
- **encoder** (`position_inference="encoder"`): amortised NN, supervised-pretrained
  (`pretrain_encoder`, signals `"synthetic" | "distill" | "both"`; sequential synth→distill is best).

Detailed method rationale and empirical findings live in
[`examples/encoder_pretraining_notes.md`](examples/encoder_pretraining_notes.md).

Current practical recommendation (per user's datasets): **grid + local-grid mode refine** for the
position map — it is per-cell (no amortisation shrinkage) and fast enough; the encoder is
forward-looking (for when experiments become abundant and even a coarse grid is a bottleneck).

---

## Research notes / future work — NOT implemented

### Center-shrinkage of uncertain cells in the amortized encoder, and whether a richer posterior (normalizing flow / MDN) would fix it

**Problem.** The encoder pulls uncertain cells toward the array/tissue center (radial slope ~0.78
on the TC03 S2T1 real data). This is the Bayes-optimal *point* estimate under ambiguity: for an
input consistent with a range of positions (diffuse/low-count, or spatial-fringe cells with sparse
spot coverage), the loss-optimal prediction is the conditional **mean** `E[z|x]`, which is central.
Same reason the grid's own `xy_map` (posterior mean) shrinks; the **mode** (`xy_mle`) does not. It's
heteroscedastic (worst for uncertain cells), so a global de-shrink makes things worse. Distilling
against *mode* targets (lever 1) barely helps (slope 0.76→0.78) because the encoder still **averages
aliased inputs**.

**Would a normalizing-flow (or MDN) posterior solve it "within the encoder-only approach"?**
Separate two choices: (i) expressiveness of `q(z|x)`, (ii) which point you extract (mean/mode/sample).

- **Multimodal ambiguity (discrete aliasing → 2–3 separated candidate positions):** a Gaussian `q`
  collapses to a blob whose mean sits *between* the modes (non-physical/central). A **flow/MDN can
  represent the modes**, and extracting the **mode or samples** lands on a real peak → un-shrinks.
  ✅ Genuine, elegant win — the "physical VAE with expressive posterior" done right. But the **mean**
  of that flow still averages the modes → still central; the fix requires abandoning the mean.
- **Unimodal-diffuse ambiguity (low count, sparse coverage → single broad/near-uniform blob):** no
  hidden mode to recover; the mode ≈ mean ≈ central for a bounded-domain broad posterior. A flow
  adds no information. ❌ The Bayes optimum point estimate is genuinely central — this is honest
  uncertainty, not a representation defect.

**"Would the Bayesian optimum still shrink?"** For the **mean** (squared-error loss) — yes,
necessarily. For the **mode** (0/1 loss) — no. Shrinkage is a property of the loss/estimator read
off the posterior, not of amortization per se: a well-trained flow encoder can in principle match
the grid's per-cell posterior *exactly*, so the Gaussian head — not amortization — was the barrier.

**Prior vs posterior (user asked "richer prior"):** a **flow posterior head** `q(z|x)` is the one
that addresses multimodality. A **flow prior** `p(z)` (e.g. learned to match tissue density) only
moves the fallback for ambiguous cells from geometric slide-center toward tissue mass — cosmetic,
prior-driven, not new evidence.

**How to decide if worth it (empirical, from data we already compute):** histogram the number of
significant peaks in the grid `logpostprob` for the shrunk/fringe cells. Many multi-peak cells → a
flow would meaningfully un-shrink the amortized path; mostly single broad peaks → it won't (intrinsic
uncertainty; flag those cells as low-confidence instead).

**Note:** the current **grid + local-grid mode refine** path already reaps the multimodal benefit
per-cell (it extracts the dominant mode), so a flow is relevant *only* to the forward-looking
encoder-only path. Not implemented.
