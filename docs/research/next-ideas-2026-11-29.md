# Next ideas to raise ROUGE-L (2026-11-29)

Scope: Qwen3.5-2B, LoRA SFT + on-policy DPO, dev .664 greedy. Web research was shallow (8 searches, mostly abstracts/snippets; numbers below are author-reported, not verified by reading full papers). Evidence is mostly adjacent-domain; none is legal/Vietnamese/verbatim-quote specific. Ranked by expected value / effort.

## 1. GRPO with ROUGE-L (+ extent-aware) reward, from the DPO checkpoint
- Mechanism: sample G=8 answers/question, reward = ROUGE-L F vs reference (optionally + small bonus for correct "khoan X Dieu Y" header, minus length-mismatch penalty). Group-normalised advantage. Optimises the metric directly, including the extent problem.
- Fit: DPO pairs only encode best-vs-worst; GRPO uses dense graded reward on all samples, directly penalises over/under-quoting because ROUGE-L F moves with extent.
- Evidence: GRPO + ROUGE-L composite reward in summarisation/report tasks, e.g. radiology GRPO-RAD, thesis reporting ~16% over SFT with ROUGE-L+length reward (https://fse.studenttheses.ub.rug.nl/36470/1/bAI2025SteringaQE.pdf); Qwen3-4B legal summarisation RLVR with BLEU/ROUGE rewards (https://ceur-ws.org/Vol-4038/paper_17.pdf); 0.5B policy multi-doc summ GRPO (https://arxiv.org/html/2509.09852v1). Caveat: PrefBERT paper argues ROUGE/BERTScore rewards discriminate poorly for open-ended output (https://arxiv.org/html/2506.15068v1) - but our task is near-extractive, so ROUGE is a good proxy. Gains are not clean/comparable; weak evidence for "beats strong DPO".
- Effort: ~6-10 h, 1-2 L40S (TRL GRPOTrainer or verl; 2B LoRA, 1.4k prompts x 8 samples, ~300-500 steps). Reward is cheap (CPU LCS).
- Risk: medium. Reward hacking via length (mitigate with length penalty / Dr.GRPO-style no length normalisation), KL drift, vLLM rollout setup. Start LR low, beta KL>0. Compare vs dpo_a2 on dev + test.

## 2. Context-faithful / copy-boost decoding (training-free), tune on dev
- Mechanism: at each step boost logits of tokens that continue an n-gram present in retrieved context (copy bias / "Context-Faithful Boosting"), or CAD/AdaCAD-style contrast vs no-context logits (needs 2 forward passes, cheap for 2B).
- Fit: reference answers are near-verbatim; wrong paraphrase or drifting from clause text costs ROUGE. Bias to copy sharpens quotes and could help clause continuation. Does not fix wrong-clause selection.
- Evidence: CFB (ACL Findings 2026, https://aclanthology.org/2026.findings-acl.473.pdf or .2121), AdaCAD/CoCoA (https://arxiv.org/html/2508.17670v1), DAGCD (https://arxiv.org/html/2501.01059v2), ACD for noisy retrieval (https://arxiv.org/html/2408.01084v2). Reported on knowledge-conflict/faithfulness benchmarks, not ROUGE; gain for an already-SFT'd model that quotes well is uncertain (likely small, +0 to +.01).
- Effort: 3-5 h (logits processor in HF/vLLM; 1 hyperparameter sweep on dev). 1 GPU.
- Risk: low cost; may yield nothing since SFT model already copies. Risk of repetition/over-long copies; combine with length cap.

## 3. Learned ROUGE predictor / reranker over MBR-8 samples (trained selector)
- Mechanism: for each train question, sample N=16 from model; compute true ROUGE-L vs ref; train small cross-encoder (or the LM itself with a regression/pairwise head) on (question, context, candidate) -> ROUGE. At inference choose argmax among samples (optionally blend with MBR score).
- Fit: MBR picks consensus; a learned scorer can see the context and judge extent/clause correctness, which consensus cannot when samples are all wrong the same way. Oracle best-of-8 headroom is probably large (measure it first: cheap and decisive).
- Evidence: learned QE reranking vs MBR (https://ar5iv.labs.arxiv.org/html/2309.10966), learned metric reranking in MT with +2.0 to +5.1 BLEURT at 2-32 candidates (cited in search; MT, not ROUGE), ListMLE metric->ranker distillation (https://arxiv.org/pdf/2210.11708). MBR-with-ROUGE is weak vs judge-MBR in instruction following (https://arxiv.org/html/2410.02902v4) - suggests a learned selector may beat ROUGE-MBR. Weak direct evidence.
- Effort: 5-8 h (generate 1.4k x 16 samples, train scorer ~1 h, eval). 1-2 GPU. Risk: train-sample overfit (model saw those answers in SFT; sample from held-out folds or the SFT-before-DPO model for diversity); only 1.4k questions. Medium.
- First step (30 min): compute oracle best-of-8 ROUGE-L and MBR-gap on dev. If oracle < .72, drop.

## 4. Length-regularised preference loss (R-DPO / SamPO / SimPO-style) in the on-policy DPO round
- Mechanism: add length penalty (R-DPO) or length-normalised implicit reward (SimPO), or down-sample token logps (SamPO), plus build pairs where chosen/rejected differ in extent but are matched on clause (explicit extent contrast pairs: truncated vs over-long variants of the reference).
- Fit: DPO round 3 degrading is plausibly length/likelihood-displacement drift; extent is exactly a length-like axis. Constructed extent pairs target the stated error source.
- Evidence: R-DPO (https://arxiv.org/html/2403.19159v2), SamPO (https://arxiv.org/html/2406.10957v2), SimPO (https://arxiv.org/html/2405.14734v3), LN-DPO (https://arxiv.org/html/2407.15229v1). All on chat/AlpacaEval; no ROUGE/extractive evidence. Weak.
- Effort: 3-5 h per variant, 1 GPU (reuse pipeline). Risk: low-medium; but "anchored DPO lost" already, so expect modest gains. Most promising piece is synthetic extent-contrast pairs, not the loss swap.

## 5. Quote-then-answer / two-stage "extract span first" formatting (distinct from clause-hint and ReAct)
- Mechanism: train model to first emit the exact cited span (clause id + verbatim text, copied token-for-token from context), then the final answer = header + span. Or span-extraction head to choose start/end of clause, with the LM only writing the header. Loss on span part could use constrained decoding (trie over context text) so the quote cannot deviate.
- Fit: converts extent/selection to a span-selection problem; constrained decoding guarantees verbatim.
- Evidence: LLMQuoter (3B, quote-then-answer; ICAART 2025; https://scitepress.org/Papers/2025/133587/133587.pdf), Pleias-RAG literal quotes in small models (https://arxiv.org/abs/2504.18225), VerbatimRAG-style extraction by small encoder-decoder beating zero-shot LLM (https://arxiv.org/pdf/2605.21102). Reported on QA quality, not ROUGE-L against paraphrased-ish refs.
- Effort: 8-14 h (data reformat is easy: refs already quote clauses; align via LCS; SFT again). 1 GPU. Risk: medium-high; extent errors move into the span stage, and refs are not always exact quotes, so constrained decoding could hurt. Thinking-mode and clause-hint results suggest explicit intermediate steps gave little.

## 6. Dr.GRPO / DAPO-style fixes if running idea 1
- Not a separate idea: use no length-normalisation and token-level loss to avoid length bias in the ROUGE-reward setting (Dr.GRPO, https://arxiv.org/abs/2503.20783, from memory, not re-verified here). Include in idea 1 config.

## 7. Training-free layer looping (Qwen3.5-2B mid-block repeat)
- Mechanism: re-apply a middle block of layers at inference.
- Evidence: Chain-of-Layers (https://arxiv.org/html/2507.07996v1), inner looping "modest but consistent" (https://arxiv.org/pdf/2602.14759v2), training-free looped transformers (https://arxiv.org/html/2605.23872v1), mid-block repeat on Qwen3-8B on MMLU-Pro (https://arxiv.org/pdf/2609.31360). Reasoning benchmarks only; single-model; gains block-dependent. Qwen3.5 has hybrid linear-attention layers, so repeating blocks may break state handling.
- Effort: 2-3 h scan of block choices on dev, 1 GPU. Risk: high of zero/negative gain for a LoRA-tuned model on quote task. Low priority; fun lottery ticket only. Activation steering: no solid evidence found for extent control; skip.

## 8. Universal self-consistency (LLM-as-selector)
- Mechanism: prompt the model to pick the most consistent among N samples (https://arxiv.org/pdf/2311.17311). Evidence is for 100B+ models; a 2B selector is unlikely to beat ROUGE-MBR. Included for completeness; skip. Idea 3 is the trained version of this.

## Suggested order (within 1 day)
1. 30 min: oracle best-of-8 headroom on dev (decides idea 3).
2. Idea 2 sweep (3 h, parallel on GPU1) while launching idea 1 GRPO on GPU0.
3. Idea 3 if headroom is large.
4. Idea 4 extent-contrast pairs only if GRPO is blocked.
Honest priors: GRPO with metric reward is the most likely to give >+.01; decoding tricks and layer looping probably <= +.005.
