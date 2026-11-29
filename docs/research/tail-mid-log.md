# Tail / mid log (night of 2026-11-25 → 26). Metric = `rouge_l` column of data/runs/results.tsv (NOT jaccard). Each run's model verified via config.yaml generate.model.

## Correction (2026-11-26 00:10)
Earlier chat numbers for D3c used the jaccard column by mistake, and "C1" was actually run q35_D_pissa_last (old D). Correct ROUGE-L, dev300 / test200:
| model | dev | test |
|---|---|---|
| C PiSSA (V_pissa, data C) | .6414 | .6307 |
| C rsLoRA | .6319 | .6165 |
| D3c PiSSA last | .6320 | .6252 |
| D3c rsLoRA best-val / last | .6258 / .6258 | .6233 / .6201 |
| D3c PiSSA best-val | .6225 | .5987 |
| dpo_a2 (from v3b, older pipeline, CHANGELOG) | .6637 | .6433 |
Stages on dev (n / rouge_l), C PiSSA vs D3c rsLoRA: gold not in passages 25 / .323 vs .331; ref cites no article 36 / .574 vs .521; retrieved but cites another Điều 24 / .408 vs 31 / .413; retrieved and cited 211 / .724 vs 206 / .714. Refusal rate 1.0% vs 0.7%. => D3 data does not beat C on ROUGE-L; weak spot common to all models = "retrieved but cites another Điều".

## Research agent conclusions (sonnet55-med-tailmid-research, search-summary level evidence, gains are estimates)
- Group a (gold in context, model quotes another plausible article; ~10% of dev, mean .41): RAFT-style neighbour-distractor SFT (gold + Điều N±1..3 of the same law + same-concept article of another law; KG builds contexts, no LLM); Trust-Align-style DPO pairs (chosen = gold-citing answer, rejected = on-policy answer citing the plausible wrong article, length matched). Estimated +.005..+.015 overall.
- Group b (gold missing, 25 dev): do not add refusals (refusal ~0 ROUGE-L); keep teacher refusal <=5%.
- Group c (reference cites no article, 36 dev): only train a no-cite style if a predictable question cue exists; classify the 36 first; cap <=10%.
- Free diagnostics first: answer length ratio by group, ROUGE by number of gold articles, wrong-cite counts; length-matched DPO if a length bias shows. MBR/selector previously null in this project.
- Haiku designs (later, slowly): A sibling contrast (question only the gold answers; second call checks the distractor does not answer), B minimal pairs (two questions on the same entity needing different articles), C no-cite style (only if step 0 finds a pattern). Common filters: train-split articles only, drop dev/test gold articles, question-overlap filter vs dev/test, verify every Điều and number against the article text, verbatim quote check, cited Điều == gold Điều.
- Ranked: 1) step-0 diagnostics 2) neighbour-distractor SFT (config beside A/B/C) 3) wrong-article on-policy DPO pairs 4) Haiku Design B pilot (~300 rows) 5) length-calibrated DPO reward if a length bias exists.

## CPT v2 data (2026-11-26 00:31)
data/cpt/mix.npy = 102,132 sequences x 2048 = 209.2M tokens (real tokenizer): raw laws 8.0M, DeepSeek augmentation 6.7M, external law 174.8M (th1nhng0 55M est., tmquan 35M, court judgments 30M PII-masked, Pháp điển 19.8M, án lệ 12M, UTS 6M, Wikisource 3M), general replay 11.4M (FineWeb-2 vie, Wikipedia vi), SFT D3 replay 8.0M. All chunks decontaminated (13-gram) vs dev/test questions and references. CPT v2 starts when both GPUs are free; SFT-from-CPT queues (PiSSA on data C and on D3) start automatically after cpt_report.json.

## DPO round 1 on D3c rsLoRA best-val (dpo_D3c_a), dev300 — 2026-11-26 00:48
rouge_l dev **.6195** vs base D3c rsLoRA .6258 (-.0063, inside seed noise ~.015 but NOT an improvement). Refusal 0.7% (same), len ratio 1.03 (base 1.02). Stages (n / rouge_l), DPO vs base: gold not in passages 25 / .340 vs .331; ref cites no article 36 / .510 vs .521; retrieved cites other Điều 27 / .425 vs 31 / .413; cites none 2 / .358 vs .390; retrieved and cited 210 / .699 vs 206 / .714. => DPO helps the weak groups slightly (+.01) but loses on the large "retrieved and cited" group (-.015). Pairs: 1347 (margin .39, chosen 1585 vs rejected 1931 chars). Test eval running next; PiSSA DPO (dpo_D3cP_a) train finishing ~00:52.

## DPO round 1 on D3c rsLoRA best-val (dpo_D3c_a), test200 — 2026-11-26 00:53
rouge_l test **.6016** vs base D3c rsLoRA .6233 (**-.022**); dev .6195 vs .6258 (-.006). DPO round 1 from D3c rsLoRA is worse on both splits => do NOT run round 2 from it. PiSSA-last DPO (dpo_D3c_pissa_a, train done in 60.8 min) evals running on GPU1.

## DPO round 1 on D3c PiSSA last-epoch (dpo_D3c_pissa_a) — 2026-11-26 01:05
rouge_l dev **.6405** vs base .6320 (+.0085); test **.6279** vs base .6252 (+.0027). Small gain, inside noise but positive on both splits (rsLoRA DPO was negative on both). Dev stages (n / rouge_l) DPO vs base: gold not in passages 25 / .370 vs .330; ref cites no article 36 / .505 vs .530; retrieved cites other Điều 24 / .461 vs 27 / .430; cites none 2 / .318 vs .323; retrieved and cited 213 / .718 vs .716. Refusal 1.3% (base 2.0%), len ratio 1.03. Pairs 1123 (margin .36). Reading: DPO helps the weak groups (a +.03, b +.04) without hurting the main group, for PiSSA but not for rsLoRA; effect size ~ +.003..+.009 overall, far below dpo_a2's +.03 on v3b. For comparison C PiSSA SFT alone: dev .6414 / test .6307.
## CPT v2 launched 2026-11-26 01:05
torchrun 2 GPU, mix.npy 209.2M tokens, 6320 steps at ~2.77 s/it => ~4h50, ETA ~05:55. SFT queues 1126-001308 (PiSSA data C, GPU0) and 1126-001311 (PiSSA data D3, GPU1) start automatically after cpt_report.json.

## CPT v2 finished — 2026-11-26 05:58
q35_cpt_v2: 1 epoch, 101,111 train sequences (209M tokens), 293 min on 2 GPU, train loss 1.228, eval loss 1.155 (v1 eval 1.293 was on a different mix, not comparable). SFT-from-CPT queues started 05:58: PiSSA on data C (GPU0, session train-q35cptC_pissa) and PiSSA on data D3 (GPU1, train-q35cptD3_pissa), 3 epochs, then dev/test of best-val and last. Reference: V_pissa (no CPT, data C) dev .6414 / test .6307; D3c PiSSA last (no CPT, D3) .6320 / .6252. Cloze probe of CPT v2 postponed until a GPU is free (probe needs ~6 GB; GPUs hold the SFT runs).

## SFT from CPT v2, PiSSA, data C (q35_cptC_pissa) — 2026-11-26 07:35
rouge_l (dev300 / test200): best-val **.6272 / .6112**; last-epoch **.6359 / .6298**. No-CPT reference V_pissa (same data/recipe): **.6414 / .6307**. => CPT effect: best-val -.014 / -.020, last -.005 / -.001 => decision rule (keep CPT only if dev >= +.01 and test not worse) FAILS. Training val loss was lower (best .309 vs .345) but that did not carry over to ROUGE-L.
Dev stages (n / rouge_l), V_pissa -> cptC best-val -> cptC last: gold not in passages 25 / .323 -> .279 -> .311; ref cites no article 36 / .574 -> .570 -> .585; retrieved cites other Điều 24 / .408 -> 26 / .462 -> 21 / .459 (+.05); retrieved cites none 4 / .299 -> 7 / .079 -> 7 / .256; retrieved and cited 211 / .724 -> .719 -> .713. Refusal rate 1.0% -> 5.3% -> 2.3% (CPT raised refusals, probably because the replay SFT rows / legal text taught "context lacks X"); len ratio 1.01.
Closed-book cloze of CPT v2 (209M tokens): train articles 51.0% (v1 54.1%, base 37.7%), dev/test gold raw-only 52.3% (v1 50.5%, base 34.5%): knowledge gain same as v1 despite 8x more tokens.
Reading: CPT injects facts (cloze +15 pts) and slightly helps the "cites another Điều" group (+.05) but adds refusals and loses elsewhere; net ROUGE-L neutral-to-negative. data-effect (C vs D3 from CPT) pending: cptD3_pissa training ends ~07:50, evals after.

## Diagnoses of 2026-11-26 (D3c rsLoRA dev300; scripts/analysis/diag_cited_group.py, scripts/analysis/diag_coverage.py)
- Cited-correct group (206): ROUGE-L by answer/reference length ratio: 0.7-1.3x n=116 F .841; >1.3x (over-quoting) n=64 F .546 (P .42 R .82); <0.7x n=26 F .561 (P .91 R .42). Reference names a khoản in 47/64 and 22/26 of the mismatches. Ceiling if mismatches reached .84: ~+.09 overall. V_pissa shows the same pattern (69 / 30 mismatches).
- Gold coverage by the context (article level): all gold retrieved 164 q .703; >=50% 46 q .635; <50% 29 q .557; none 25 q .331 (41% of lost points are in the 100 not-fully-covered questions; ceiling +.055). Mean gold-article recall .744.
- Long gold articles: ROUGE-L by longest gold article: <1000 chars n=68 .737; 1000-2000 n=59 .722; 2000-4000 n=52 .627; >4000 n=83 .515. 44% of dev gold articles are >2000 chars (all articles 20%). Reference 4-gram coverage by context vs full gold: <=2000 chars no loss; 2000-4000 .677 vs .756; >4000 .602 vs .699 (only 33% of a >4000-char article's text is in the context).
## Full-Điều context test (no chunk cutting), dev300 rouge_l, 2026-11-26 08:25
D3c rsLoRA: chunks (k=5) .6258 | 203 (whole articles of the top-5 chunks) .6123 | 201 (5 distinct articles of top-15 chunks, whole) .6173 | 202 (8 articles) .6097. V_pissa: chunks .6414 | 201 .6306. => whole-article context is WORSE (-.009..-.016) for both models, so "do not cut long articles" does not help in this pipeline (more text per article -> more over-quoting / noise). Not pursued; sentence-boundary cut not tested.
## SFT from CPT, data D3 (cptD3_pissa), 2026-11-26 08:25
best-val dev .5987 / test .5603; last dev .6200 / test .5824 — clearly worse than no-CPT D3c PiSSA (.6225-.6320 / .5987-.6252). CPT (209M tokens) hurts ROUGE-L here; CPT closed as a negative result.
## dpo_a2 re-eval under today's pipeline: dev .6637 / test .6433 (identical to CHANGELOG) => best model so far; pipeline comparable.

## DPO on V_pissa and extent-aware control, 2026-11-26 09:45 (rouge_l)
- dpo_vb_ext (v3b + extent-aware pairs, round 1; same cands as dpo_a): dev .6526 / test .6298. dpo_a (standard pairs, round 1): dev .6514/.6543 (CHANGELOG). => no gain from the khoản/length reward in round 1 on v3b.
- dpo_Vp_A (V_pissa + standard pairs, 1175 pairs, round 1): dev **.6493** (V_pissa .6414, +.008) / test **.6226** (V_pissa .6307, -.008). Comparable with dpo_a round 1 (.6514-.6543 dev); dpo_a2 needed round 2 to reach .6637/.6433. Round 2 from dpo_Vp_A queued on GPU1 (queue dpoVp2_g1: sample n=8, pairs, DPO, dev/test); dpo_Vp_B (extent-aware pairs) training on GPU0.

## 10:45 — dpo_Vp_B and paired bootstrap (scripts/analysis/paired_bootstrap.py, dev+test pooled n=500, rouge_l)
dpo_Vp_B (V_pissa + extent-aware pairs): dev .6450 / test .6154 (dpo_Vp_A std pairs .6493 / .6226) => the khoản/length reward does NOT help (also null on v3b: dpo_vb_ext .6526/.6298 vs dpo_a .6514-.6543).
Pooled dev+test mean rouge_l and paired-bootstrap difference vs dpo_a2 (mean .6556): V_pissa .6371 (-.0185 [-.0327,-.0042]); dpo_Vp_A .6386 (-.0170 [-.0306,-.0035]); dpo_Vp_B .6331 (-.0224 [-.0365,-.0081]); dpo_vb_ext .6435 (-.0121 [-.0240,-.0007]); D3c PiSSA last + DPO .6354 (-.0202 [-.0347,-.0060]); D3c PiSSA last .6293 (-.0263 [-.0417,-.0111]); D3c rsLoRA .6248 (-.0308 [-.0457,-.0157]). => dpo_a2 is significantly better than every other candidate (95% CIs exclude 0, dpo_vb_ext borderline). Round 2 from dpo_Vp_A (dpo_Vp_A2) training, ETA eval ~11:10. Wide-context (k=102..105) eval of dpo_a2 queued on GPU0 (queue 1126-104116).

## 11:10 — NEW BEST on dev: dpo_Vp_A2 (V_pissa -> DPO round 1 -> DPO round 2, standard pairs), rouge_l
dev **.6743** / test **.6435** vs dpo_a2 dev .6637 / test .6433 (dev +.0106, test +.0002). Pooled dev+test (n=500) .6620 vs dpo_a2 .6556: +.0064 [-.0066,+.0197] (not significant); vs dpo_Vp_A (round 1) +.0234 [+.0112,+.0355] (round 2 is what matters, as with dpo_a -> dpo_a2). Pairs of round 2: 1043 (margin .284, chosen is greedy 12%).
Wide-context eval of dpo_a2 (dev, retrieve.k markers): base k=5 .6637 | 102 (gate->top10) .6609 | 103 (gate->top15) .6629 | 104 (always top15) .6545 | 105 (oracle widen) .6667 => widening context does not help dpo_a2 (oracle upper bound only +.003).
Seed replicates queued: round 2 with DPO seed 777 (GPU1, dpo_Vp_A2s2) and a full second chain (round 1 + sampling + round 2, seed 777, GPU0, dpo_Vp_As2 / dpo_Vp_As2_r2).

## 12:05 — seed replicate of round 2, soup (rouge_l)
- **dpo_Vp_A2s2** (round 2, DPO seed 777, same pairs/base dpo_Vp_A): dev **.6782** / test **.6472** (dpo_Vp_A2: .6743 / .6435; dpo_a2 .6637 / .6433). The round-2 step reproduces (dev spread .004, test .004). Pooled dev+test .6658 vs dpo_a2 .6556: +.0102 [-.0020,+.0231] (p~.1); dpo_Vp_A2 +.0064. Tail/mid dev (n / rouge_l): cited-correct 214 / .754, cites other 21 / .475, gold missing 25 / .371, ref no article 36 / .591, refusal .3%, len ratio .97.
- dpo_Vp_As2 (round 1, seed 777; the replicate chain on GPU0): dev .6544 (dpo_Vp_A .6493). Test pending; round 2 of that chain follows.
- **soup_a2 = mean(dpo_a2, dpo_a2s2)**: dev .6632 / test .6346 (dpo_a2 .6637/.6433, dpo_a2s2 .6623/.6377); pooled .6518 vs dpo_a2 -.0038 [-.0111,+.0032] => weight averaging of the DPO seeds does NOT help (dropped).
- MBR8 of dpo_Vp_A2 (A6_mbr, shots 2) running on GPU1.

## 12:31 — MBR8 of dpo_Vp_A2, round 1 seed replicate
- **dpo_Vp_A2 + MBR8** (A6_mbr: greedy + 7 x T0.7, ROUGE-L consensus, shots 2): dev **.6822** (greedy .6743, +.008) / test **.6446** (greedy .6435, +.001). dpo_a2 + MBR8 had test .6521 (+.009 over greedy .6433). => MBR adds ~+.001..+.009; on the best model it does not move test. Not worth 8x inference cost unless accuracy mode is wanted.
- dpo_Vp_As2 (round 1, seed 777): dev .6544 / test .6263 (dpo_Vp_A .6493 / .6226): round 1 also reproduces (spread +.005 / +.004).
- GPU0: dpo_Vp_As2_r2 (round 2 of the second chain) training; GPU1: round 3 sampling from dpo_Vp_A2 (queue 1126-122633).
- Disk 67G after deleting the CPT models and soup_a2 with the user's approval (31G freed).

## 2026-11-26 13:00 — pair coverage by bucket (pref_Vp2 cands, pairs_mix 1323)
Bucket = mean ROUGE-L of the 8 samples (tail <.45, mid .45–.65, head ≥.65).
| bucket | prompts | pairs | pairs/prompt | no pair | extent/synth pairs |
|---|---|---|---|---|---|
| tail | 346 | 292 | 0.84 | 73 | 101 |
| mid | 299 | 402 | 1.34 | 56 | 239 |
| head | 807 | 629 | 0.78 | 310 | 283 |
Read: tail under-covered (0.84/prompt, 21% no pair); head wastes 283 extent pairs. Gap for tail+mid ≈ 130 prompts with no pair (+ ~150 more tail pairs for parity). Haiku 5.5 low candidate targets: those prompts (chosen = Haiku answer verified by rougeL vs gold ≥ .65, rejected = model's worst); decontaminate vs dev/test (train split is disjoint by qid; also check question text). Queued dpo_Vp_A2m (queue 1126-125335) on GPU0 after chain-2.

## 2026-11-26 13:40 — full chain-2 replicate and round 3 (rouge_l; models verified via config.yaml)
| model | dev | test | pooled n=500 | diff vs dpo_a2 (95% CI) | dev len ratio |
|---|---|---|---|---|---|
| dpo_Vp_A2 (chain 1) | .6743 | .6435 | .6620 | +.0064 [-.0066,+.0197] | .96 |
| dpo_Vp_As2_r2 (chain 2, all seeds 777, from scratch) | .6586 | .6299 | .6471 | -.0085 [-.0216,+.0049] | .99 |
| dpo_Vp_A3 (round 3 from A2) | .6453 | .6166 | .6338 | -.0217 [-.0351,-.0085] | 1.11 |
Read: the two-round chain does NOT reproduce from scratch (chain 2 is -.016 dev vs chain 1; round-1 did reproduce .6544/.6263). Round-2 gain depends on the round-1 sample set (seed noise ~±.01-.015). Round 3 is significantly worse and over-long (len ratio 1.11, ref-cites-no-article .554, other-Điều .445) → stop at 2 rounds. dpo_Vp_A2m (mixed extent pairs) is running on GPU0.

## 2026-11-26 14:10 — Haiku 5.5 low pilot on tail/mid prompts without a pair (129 targets, 0 in dev/test)
Blind answers (prompt only, no gold) for batches 0–1 (12 prompts): gate rougeL(gold) ≥ .6, length .75–1.3× gold, ≥ .1 over the model's worst sample → kept 1/12 (8%). Typical failures: answers 2.5–11× gold length, or low ROUGE (.1–.5) = same label-ambiguity (which khoản/extent) that hurts the model. ~15k Haiku tokens per prompt (context read). Verdict: not worth the remaining 117 prompts (≈1.8M tokens for ~10 pairs). Cheaper alternative: gold answer as chosen vs the model's worst sample for these 129 prompts (no Haiku). Note queue 1126-125335 stalled: `wait ! tmux ls | grep lawrag-run-dpo-VpA2m` matched `...VpA2ms2`; eval resumed as queue 1126-140025.

## 2026-11-26 14:20 — dpo_Vp_A2m (round 2 from dpo_Vp_A on pairs_mix: 700 standard + 323 real extent/hard + 300 synthetic, shuffled; model verified via config.yaml)
dev .6642 / test .6418 (len ratio .97); pooled .6553, −.0003 vs dpo_a2 [−.0136,+.0133]; vs dpo_Vp_A2 (.6743/.6435) −.010 dev. Stage table dev: other-Điều 18 / .490 (A2: 22 / .501), retrieved-and-cited 218 / .734 (A2 .752). Read: balanced length-direction + extent pairs with fewer standard pairs ≈ same as the plain recipe (no gain, no loss); fewer prompts-with-cite-info did not help. Seed replicate dpo_Vp_A2ms2 and gold-tail variant dpo_Vp_A2g queued on GPU1.

## 2026-11-26 14:35 — models deleted on the box with the user's approval (kept: V_pissa, dpo_Vp_A/A2/A2s2/A2m/A2ms2/A2g(training), dpo_a2/a2s2, q35_v3b): dpo_Vp_A3, dpo_Vp_As2(+_r2), dpo_Vp_B, dpo_D3c_a, dpo_D3c_pissa_a, q35_D3c_{pissa,rslora}(+_last), dpo_vb_ext, q35_C_s1, q35_V_rslora. dpo_Vp_A2m to go after A2ms2 evals.

## 2026-11-26 14:45 — dpo_Vp_A2ms2 (seed 777 replicate of A2m; model verified)
dev .6663 / test .6410, pooled .6561 (+.0006 vs dpo_a2 [−.0136,+.0143]); A2m pooled .6553 → the mixed-pair recipe reproduces across seeds (spread .0008 vs .0147 for plain-recipe A2 vs A2s2/As2_r2 chains) but sits at dpo_a2 level, below dpo_Vp_A2 (.6620, within noise). Stage table dev: other-Điều 22/.471, retrieved-and-cited 214/.741, len ratio .95. Read: mix = more stable, not better. dpo_Vp_A2m deleted (replicate kept: A2ms2). Next: dpo_Vp_A2g (gold tail/mid pairs) training on GPU1.

## 2026-11-26 15:35 — dpo_Vp_A2g (round 2 from dpo_Vp_A on pairs_mix_gold: pairs_mix + 129 gold-as-chosen tail/mid pairs; model verified)
dev .6363 / test .6376, pooled .6368, −.0188 vs dpo_a2 [−.0334,−.0042] (significantly worse; −.019 vs A2ms2). Stage table dev: retrieved-and-cited 205/.716 (A2ms2 214/.741), cites-none 8/.424 (was 3), other-Điều 26/.459, len ratio .94. Read: off-policy gold as chosen (not the model's own style) hurts the already-good cited group and raises "cites none"; do NOT add gold-chosen pairs. Keep on-policy chosen only.
WSP agent round 1 (so far): feedback baseline at max_new_tokens 1024: tail/mid .440/.448 (disc/conf), head .831; EOS-bias/stop-probe levers too small (+.003..+.005); first L15 rank-one edit (+4·d(gold−own)) hurt: −.041±.017 on 64 rows. Still running (6 forward / 22 analyses used).

## 2026-11-26 17:45 — WSP agent, search 1 round 1 result: keep original weights
23/50 forward, 48 analyses. No edit >2 SE on confirmation rows. Best: EOS-logit bias +2: +.0049±.0035 (disc), +.0038±.0053 (confirm), head +.0031±.0036 (0 regressions) → not kept. Diagnosis (tail/mid, feedback rows): gold article not in context 26%, gold present but another Điều cited 15%, reference cites no article 20%; LCS precision .51/recall .46; reference copies less of the context than answers (5-gram .43 vs .66; head .77 vs .81); repetition costs ~0. Controls: random same-norm direction +.006±.009; 64-row screens move ±.01–.016 (too noisy). Round 2 (budgets reset): screen only edits with predicted effect ≥.02, on ≥150 rows; families: gate/decay of the linear-attention layers, question-conditional proxies. Search 2 (run2, GPU1) running in parallel.

## 2026-11-26 18:00 — WSP search 1 round 2: keep original (8/50 forward, 10/300 analyses; teacher-forced proxy only)
Proxy = change of mean gold log-prob on tail/mid rows 0–149 / head 300–399 (SE ≈.001, deterministic) and gold-vs-own margin. Linear-attention decay ×0.5: −.014/−.002/−.005; ×1.5: −.004/−.002/−.001. Gate shifts: full-attn output gate +1: −.055/−.017/−.037; −0.5: −.010/−.003/+.003; linear-attn output gate −0.5: −.109/−.026/−.052; +0.3: −.050/−.012/−.032. Every global edit hurts, tail/mid 2–4× more than head. Both rounds (31 requests): no confirmed gain; best = stop-token bias +.004±.005. Agent's read: residual tail/mid loss = retrieval (gold article missing in 26%) + per-question article/extent choice; not reachable by global weight edits. Kernel 1 stopped (GPU0 free). Search 2 (run2, GPU1) still running.

## 2026-11-26 18:35 — retrieval ceiling for dpo_Vp_A2 (dev, retrieve.oracle=true = gold passage at rank 1 when top-k misses; model verified via config.yaml)
dev .6815 vs .6743 without oracle: +.0072 [+.0011,+.0142]. Groups (same stage labels as without oracle): gold-not-in-passages 25 questions .350 → .428 (+.078 → ≈ +.006 overall), the other groups unchanged (cited .752→.753, other-Điều .501→.488). Read: a perfect retriever would add < .01 ROUGE-L overall; the 26% "gold missing" in the tail/mid feedback rows is mostly the reference quoting text the context cannot show and still the model scores .43 there. Decision: ceiling << +.03 → STOP retrieval/rerank work for ROUGE-L (consistent with earlier oracle +.004 for SFT and the fine-tuned reranker that raised Điều@1 .587→.712 without a generation gain). RFT eval (dpo_Vp_A_rft) is next on GPU0.

## 2026-11-26 19:05 — dpo_Vp_A_rft (best-of-8 rejection-sampling SFT from dpo_Vp_A on 921 own best samples, lr 2e-5, 1 epoch; model verified)
dev .6546 / test .6200, pooled .6408, −.0148 vs dpo_a2 [−.0289,−.0004] (worse), vs Vp_A2 −.021. Stage table dev: cited group .730 (A2 .752), other-Điều 23/.467, len ratio 1.02. Read: self-distillation on best samples lowers the retrieved-and-cited group; DPO's contrast (rejected examples) matters. RFT closed. Next on GPU0: DPO round 2 with n=16 samples (queue dpoVp_A2n16_g0).

## 2026-11-26 19:10 — WSP search 2 (run2, GPU1): keep original (11/50 forward, 27 analyses; nothing saved)
Loss accounting on tail/mid discovery rows 0–149: 40% answers cite the right Điều, 34% another Điều, 24% reference cites no article; reference's Điều not in context for 47/150 rows (ROUGE-L .39; reference shares only 5% of its 6-grams with the context); right Điều in context but another cited: 27 rows (.38; ambiguous: amended vs original law, sibling articles); logit gap to the correct Điều digit −2.9; no earlier-passage bias (15 earlier/12 later). Quote extent and template already balanced (too much/too little 18/11; simulations of earlier/later stop, +1–2 lines, cutting 'Như vậy', restating question, dropping citation header all lose: −.0005…−.10). Edits (n=150): 15 MLP 'difficulty neurons' −.0006±.0042; copy heads L15h7/L19h5/L23h0 ×0.7 +.0021±.0068, ×1.3 −.0052±.0050, ×0.5 −.0024±.0074; 'gold-pick' heads ×1.5 −.0002±.0074, ×2.5 −.0440±.0144 (random-head control ×2.5 −.0440±.0135 → no specific signal; those heads are generic anti-copy heads). Verdict: remaining tail/mid loss = per-question ambiguity + gold missing; the agent suggests on-policy DPO pairs built on the wrong-article cases → cite-contrast pairs (queued next on GPU1).

## 2026-11-26 20:25 — dpo_Vp_A2c (cite-contrast: round 2 from dpo_Vp_A on 1043 standard + 143 cite-contrast pairs, shuffled; model verified)
dev .6728 / test .6413, pooled .6602, +.0046 vs dpo_a2 [−.0082,+.0178] (≈ dpo_Vp_A2 .6620). Stage table dev: other-Điều 22 / .512 (A2 .501), retrieved-and-cited 212 / .746 (A2 .752), gold-not-in-passages 25 / .376 (A2 .350), len ratio .96. Read: no measurable gain on the targeted wrong-article group (+.011 on n=22) and none overall; not worse than plain A2 → recipe is a safe equal. Seed-777 replicate queued on GPU1 (dpo_Vp_A2cs2).

## 2026-11-26 21:00 — why does retrieval miss the gold article? (scripts/analysis/diag_retrieval_miss.py; dev, 264 questions with a gold (law, Điều); cached dense→rerank top-5 and dense top-50 pool)
| class | n | share | rougeL dpo_Vp_A2 | rougeL with oracle injection | question names a law number |
|---|---|---|---|---|---|
| hit (gold pair in top-5) | 239 | 90.5% | .722 | .722 | 47/239 |
| dropped by rerank/k (gold in dense top-10) | 9 | 3.4% | .329 | .459 | 0/9 |
| law ok, other article (sibling/amended) | 9 | 3.4% | .367 | .457 | 2/9 |
| law in pool, article not | 3 | 1.1% | .232 | .232 | 0/3 |
| law not in corpus | 4 | 1.5% | .443 | .443 | 1/4 |
| law in corpus but not in dense top-50 | 0 | 0% | - | - | - |
Read: corpus gap is only 1.5%; the dense top-50 contains the gold LAW for every question that has it in the corpus; the real retrieval losses are rerank/k cut (9) and wrong sibling article (9) = 6.8%, and even with the gold passage injected they only reach .46 against .72 for hits → the missed questions are intrinsically harder (answer extent/phrasing), so fixing them is worth ≈ +.006 overall (consistent with oracle +.0072). Questions that name a law number: 20% among hits, 0–2 of the missed ones (misses are questions without an explicit law reference).

## 2026-11-26 21:30 — extent post-process test (scripts/analysis/postprocess_extent.py; dev predictions of dpo_Vp_A2, 2e66c86a, no GPU)
Rule: align answer lines to the lines of the passage they quote (token F1 ≥ .8) and, when some but not all lines of a unit (khoản line + its a)/b) items) were quoted, add the missing lines in passage order. Results (mean rouge_l, n=300): complete every unit: .6743 → .6680 (−.0063 [−.0137,+.0013]; 94 changed, 23 better / 71 worse); only when ≥60% of the unit is already quoted and ≤1 line missing: −.0020 [−.0042,−.0001] (22 changed, 7/15); ≥75% and ≤2 missing: −.0015 (17, 4/13); ≥50% and ≤3 missing: −.0049 (51, 12/39). Read: completing the quoted unit makes it worse in every setting → when the model quotes only part of a list, the reference usually does too; extent errors are not "stopped too early" in a way a structural rule can fix. A trim rule (over-quoting) needs the reference's choice and was not tried.

## 2026-11-26 21:40 — dpo_Vp_A2n16 (round 2 from dpo_Vp_A, n=16 samples/prompt → 1197 pairs vs 1043; model verified)
dev .6589 / test .6475, pooled .6544, −.0012 vs dpo_a2 [−.0146,+.0122] (≈ plain A2 .6620 within noise). Stage table dev: other-Điều 26 / .449, retrieved-and-cited 210 / .739, gold-missing 25 / .343, len ratio .97. Read: more samples per prompt (better best/worst selection) gives no gain. MBR8 of dpo_Vp_A2c queued on GPU0.

## 2026-11-26 21:15 — dpo_Vp_A2cs2 (seed 777 replicate of cite-contrast) and MBR8 of dpo_Vp_A2c (models verified)
A2cs2: dev .6653 / test .6403, pooled .6553 (−.0003 vs dpo_a2 [−.0141,+.0133]); A2c .6602 → seed spread .005. Stage table dev: other-Điều 22/.470 (A2c .512), retrieved-and-cited 213/.743, gold-missing 25/.348 → the +.011 on the wrong-article group of A2c was seed noise. MBR8 of A2c: dev .6767 / test .6465 (greedy .6728/.6413: +.004/+.005), pooled .6646 (+.0090 vs dpo_a2 greedy [−.0043,+.0226]).
State of all recipes (pooled dev+test, n=500, greedy): dpo_a2 .6556 | Vp_A2 .6620 | Vp_A2c .6602 / A2cs2 .6553 | A2m .6553 / A2ms2 .6561 | A2n16 .6544 | As2_r2 .6471 | A2g .6368 | A_rft .6408 | A3 .6338. With MBR8: Vp_A2 ≈ .666, Vp_A2c .6646. Every sound recipe sits at .655–.662 greedy (seed spread ≈ .005–.015); no recipe is distinguishable from another. Both GPUs idle: no justified experiment left (all remaining ideas are inside noise); decision needed from the user: recipe for the final train+dev → DPO → test.

## 2026-11-26 22:00 — clause hint (lexical khoản selector) check; correction of the earlier "top-1 47% / top-3 82%" figure
Implemented src/generate/clause_hint.py (khoản units + idf-weighted overlap with the question; 4 tests) and scripts/analysis/clause_hint_eval.py. Dev, 174 questions whose reference names "khoản K Điều N": gold khoản is among the khoản units of the 5 retrieved passages for 129 (74%); hint top-1 37/174 (21%; 29% of those present), top-2 56 (32%), top-3 80 (46%; 62% of those present), Điều-level top-3 117 (67%). The model's OWN answer (dpo_Vp_A2) names the gold khoản in 90/174 (52%). So the lexical hint is far less accurate than the model's own choice → a hint line would mislead more than help; the earlier 47%/82% was measured on a different, easier definition (not reproduced here). Hint experiment closed without training. A learned khoản scorer would have to beat 52% with ~1.4k labelled questions: not plausible.

## Version-twin diagnostic (dev, run A5_v3b__2e66c86a = dpo_Vp_A2, scripts/analysis/diag_version.py)
Source passage = the retrieved passage with the largest token overlap with the answer (heuristic); twin = near-duplicate (5-gram Jaccard >= .6) of the in-context gold passage.
| class | n | share | mean rougeL |
|---|---|---|---|
| right source | 176 | 66.7% | .763 |
| wrong law, other | 43 | 16.3% | .556 |
| no gold passage in context | 25 | 9.5% | .350 |
| wrong Điều, same law | 11 | 4.2% | .648 |
| wrong law, version twin of the gold passage | 9 | 3.4% | .808 |
Reading: law-version duplicates are NOT the problem (3.4% of questions and their answers score .808: the twin text is as good as the gold). The biggest loss class is quoting a passage of ANOTHER law while the gold passage is in context (16%, .556). Not yet inspected case by case.

## 2026-11-28 15:30–16:40 — khoản (clause) experiment, dev only
Design: B = keep the k Điều, add "### Các khoản liên quan nhất :" with ONE khoản (doc title + Điều heading + khoản text) chosen by the reranker, only when its top score ≥ 3.205 (dev median → half the questions); A = drop the Điều, context = top-N khoản units. Code: generate/clause_pick.py, generate.hints / generate.contexts files, SFTData --hint-threshold / --clause-context, train/retrieval/clause_rerank_data.py.
- Clause choice on dev (132 questions whose reference khoản is in the top-5): zero-shot reranker top-1 53% (55% with Điều heading in the unit), confident half 73%; model's own choice dpo_a2 41%, dpo_Vp_A2 61%.
- B, no retraining, dpo_a2 (dev .6637): oracle khoản +.006 [−.002,+.015], rr1g +.004, rr3g +.004, rr1 +.001, rr3 .000, rr1g25 −.002 → the trained model ignores the hint.
- B on the RAW Qwen3.5-2B: no shots (.3991) oracle +.013 [+.006,+.020], rr1g +.012 [+.003,+.022], rr3 +.005; 2 shots (.4426) oracle +.025 [+.015,+.035], rr1g +.032 [+.020,+.044]; with Điều heading in the hint: oracle .4645, rr1g .4663. → the raw model uses the hint; training on Điều-only prompts removes it.
- SFT test (running): q35_v3h = v3b data + B hints (671/1688 rows hinted; prompts identical to v3b otherwise) vs q35_v3b_r = v3b retrained, same seed; evals with and without hints queued.
- khoản reranker FT (crr_s0: 490 train groups, explicit labels, gold doc resolves same-Điều twins): dev MRR@10 .647 → .813 (71 groups; checkpoint picked on these, so optimistic). crr_s0.7 (+781 silver groups by LCS coverage ≥ .7) training.
- 17:20 khoản reranker top-1 on dev (125 groups, explicit labels): base 48.8% (confident half 64.5%) → crr_s0 68.8% (82.3%). crr_s0.7 (silver) MRR@10 .784 < crr_s0 .813 → keep crr_s0. crr_s0 dev hint threshold (median) −2.406.
- q35_v3b_r (v3b retrained, no hints in training) dev: plain .6290; + base-reranker rr1g hints .6399, +.011 [+.000,+.022] (p .024) — an SFT-only model does use the hint (dpo_a2 did not: +.004 n.s.).
- Option A on the raw model (2 shots, .4426): khoản-only context N=10 .4304, −.012 [−.027,+.002]; N=20 running.

### 17:38 — khoản experiment, bootstrap (dev n=300, paired, diff = second − first)

| comparison | ROUGE-L | diff [95% CI] |
|---|---|---|
| v3h+hint (e7d722f3) vs v3b_r+hint (1e726872) | .6298 vs .6399 | v3b_r +.010 [−.004, +.025] n.s. |
| v3h plain (3bf2fa09) vs v3b_r plain (124d78ce) | .6201 vs .6290 | v3b_r +.009 [−.005, +.024] n.s. |
| raw + FT-reranker hint hints_v4 (365b7153) vs raw (a8bdce48) | .4762 vs .4426 | hint +.034 [+.021, +.046] sig |
| raw + hints_v4 vs raw + base-reranker hint v2 (dae40496) | .4762 vs .4663 | v4 +.010 [+.000, +.020] borderline |
| option A ctx_n20 (a7d5dfc4) vs raw (a8bdce48) | .4232 vs .4426 | A −.019 [−.035, −.005] sig worse |

- Training with hints (v3h) does not beat SFT without hints (v3b_r); the hint at inference is enough.
- Option A (khoản-only context) hurts: dropped.
- FT reranker (crr_s0) hint is the strongest lead. Queued: v3b_r + hints_v4 (GPU0), dpo_a2 + hints_v4 (GPU1).

### 17:51 — FT-reranker hint (hints_v4) on trained models (dev n=300, paired)

| run | ROUGE-L | vs |
|---|---|---|
| dpo_a2 + hints_v4 (3ba87db3) | .6662 | dpo_a2 (8a44be36, .6637): +.002 [−.009, +.014] n.s.; rr1g base-reranker hint (c3a1cd19, .6682): −.002 n.s. |
| v3b_r + hints_v4 (843c1eb6) | .6378 | v3b_r plain (124d78ce, .6290): +.009 [−.004, +.022] n.s.; hints_v3 (1e726872, .6399): −.002 n.s. |

- The FT reranker raises the raw model's hint gain (+.034) but trained models gain nothing from it: SFT already learned to find the khoản inside the full Điều.
- Summary of the khoản experiment: no recipe beats dpo_a2 significantly. A dropped, v3h dropped, v3a not run. No DPO chain overnight.

### 21:53 — option A retry with FT reranker (user asked)

- Raw A failing (n10 −.012, n20 −.019) may just be format shock; train on it before dropping.
- Contexts hints_v4/ctx_n{3,5,10}: top-N khoản units of the top-10 Điều, ranked by crr_s0 (new `sft-data --clause-model`).
- GPU0: SFT q35_v3a (v3b recipe, `--clause-context 10 --clause-model data/models/crr_s0`) → eval dev with ctx_n10, ctx_n5.
- GPU1: raw Qwen3.5-2B with ctx_n3 / n5 / n10 (baseline a8bdce48 .4426).

### 22:06 — raw option A with crr_s0 khoản ranking (vs raw a8bdce48 .4426)

| ctx | ROUGE-L | diff [95% CI] |
|---|---|---|
| n3 (b0f1f261) | .4238 | −.019 [−.037, −.000] |
| n5 (6a585a35) | .4293 | −.013 [−.031, +.005] n.s. |
| n10 (39a736bd) | .4135 | −.029 [−.045, −.014] |

- A on the raw model still loses at every N, even with the better reranker; n5 least bad. v3a SFT training (63/318 steps at 22:06, ETA ~22:55).

### 22:51 — SFT v3a (khoản-only context, crr_s0, N=10) vs v3b_r plain (124d78ce .6290)

| eval ctx | ROUGE-L | diff [95% CI] |
|---|---|---|
| n10 (2c0a09af) | .5894 | −.040 [−.063, −.016] |
| n5 (0187af3b) | .5762 | −.053 [−.078, −.027] |

- Option A loses after training too: cutting the Điều into khoản removes text the answer quotes (neighbouring khoản, điểm lists) and the reranker's top-N misses the gold khoản often enough. A closed.
- Khoản experiment closed: no variant beats dpo_a2 (.6637).

### 11-29 — why the khoản ideas failed (dev, per question; script .cache/tmp/why_khoan.py)

**A (khoản-only context) cuts text the reference needs.**
- LCS recall of the reference inside the context: full Điều top-5 .779; khoản n10 .696; n5 .606.
- 100/300 questions lose >10 pts of reachable reference with n10. On those v3a drops −.135 vs v3b_r; on the other 200 it is +.008 (equal).
- The gold khoản is in n10 for 116/125 labelled questions, so the loss is the *other* text: references average 343 words and quote several khoản / điểm lists / lead-in text, not one khoản.
- The training is fine; the context format is the problem.

**B (hint) — trained models ignore a hint that disagrees with them; the ceiling is small anyway.**

| model | hint right & model alone wrong: n, follows hint, dROUGE | hint right & model right: follows | all hinted dROUGE |
|---|---|---|---|
| raw | 37, 38%, +.087 | 85% | +.061 |
| dpo_a2 | 31, 13%, +.052 | 97% | +.008 |
| v3b_r | 39, 15%, +.060 | 96% | +.014 |

- After SFT/DPO the model follows the hint only when it already agrees (~97%); when the hint corrects it, it follows 13–15%.
- Ceiling: only ~31–39/300 questions have a correct hint that the model gets wrong. Even full adoption at the raw model's +.087 per question ≈ +.01 overall, too small to see at n=300.
- Caveat: "chosen khoản" = unit the answer quotes most; references quote several units, so the single-khoản labels are noisy.

## 11-29 08:35 clause→article remap, loop ceiling, scorer launched

**Clause→article remap (dpo_a2, dev, context = articles ranked by their best crr_s0 khoản, same-article khoản merged).** All ≤ base5 (.6617): top5 .6528, max5 .6501, top10 .6475, top15 .6551. Remapping does not beat the article reranker's own top 5. Closed.

**Loop ceiling (dpo_a2, full dev n=300, two shards merged).**

| pool | ROUGE-L |
|---|---|
| greedy | .6638 |
| MBR (greedy + 7 samples) | .6737 |
| oracle greedy + 3 clause-forced | .7068 |
| oracle greedy + 7 samples (T=.7) | .7444 |
| oracle all 11 | .7589 |

- Headroom oracle − greedy = +.095 ≥ .04 gate → train a scorer.
- Clause-forced prefixes add little beyond samples (+.015 on top of samples). Most of the headroom is extent (where the quote stops), not which khoản.

**Scorer ("decision model")**: Qwen3.5-0.8B + LoRA r16 + linear head on the last token of prompt+candidate, ListNet over each group (target softmax(ROUGE/.05)). Train data: pref_dpoa2 (1452 q → ~86% kept after dropping flat groups, 10% q holdout). scorer_a = pref_dpoa2 (GPU1, 290 steps); scorer_b = + pref_Vp3 (GPU0, 593 steps). Started 08:25, ~15 s/step.

## 11-29 09:15 scorer v1 not learning; feature ranker = MBR

- scorer_a/b (0.8B LoRA, ListNet): loss flat at ~2.0 after 150 steps (uniform-score loss 1.95, floor = target entropy 1.48) → not learning. scorer_b stopped; GPU0 runs an overfit sanity check (≈34 groups × 10 epochs) to tell a pipeline bug from a hard signal.
- Cheap decision-model baseline (GBM on hand features of context + candidate + other candidates; trained on pref_dpoa2 train groups, dev 300):

| pool | greedy | feature ranker | MBR | oracle | ranker − greedy | ranker − MBR |
|---|---|---|---|---|---|---|
| greedy + 7 samples | .6637 | .6722 | .6713 | .7444 | +.009 [−.002,+.019] | +.001 [−.006,+.008] |
| all 11 (+3 clause-forced) | .6637 | .6707 | .6731 | .7588 | +.007 [−.004,+.019] | −.002 [−.010,+.006] |

- Top features: agreement with other candidates (MBR gap .37), relative length (.15). Context-copy and khoản/điểm counts carry little. The ranker rediscovers MBR; the ~.08 oracle gap is not visible from surface features.

## 11-29 10:25 scorer_a on dev: no gain

- Overfit check (30 groups × 10 epochs): loss 2.10 → 1.50 (floor 1.48) → training code works; v1 was just too slow (lr 1e-4, 1 epoch, loss 2.07 → 1.92).
- scorer_a holdout (128 train-q): first .674, MBR .679, scorer .686, oracle .758.
- Dev (300, dpo_a2 candidates):

| pool | greedy | scorer_a | MBR | oracle | scorer − greedy | scorer − MBR |
|---|---|---|---|---|---|---|
| greedy + 7 samples | .6637 | .6657 | .6737 | .7444 | +.002 [−.008,+.012] | −.008 [−.020,+.005] |
| all 11 (+3 clause-forced) | .6637 | .6481 | .6731 | .7588 | −.016 [−.032,+.001] | −.025 [−.043,−.007] |

- Gate (regenerate for the lowest-scored x% greedy, pick by scorer): 10% .6640, 20% .6608, 30% .6550, 100% .6481 — never above greedy.
- The clause-forced candidates are out of distribution (training had samples only) and the scorer prefers them wrongly.
- Next: scorer_c (lr 3e-4, 2 epochs, max-len 4096, GPU0) and scorer_d (+pref_Vp3 data, lr 3e-4, 1 epoch, GPU1).

## 11-29 11:55 scorer_c (lr 3e-4, 2 epochs) worse

- Loss stayed ~1.93–2.03 for both epochs (uniform 1.95). Holdout: scorer .669 < first .674 < MBR .679.
- Dev: [g+7 samples] .6493 (−.015 vs greedy, −.024 [−.038,−.012] vs MBR); [all 11] .6150 (−.058 vs MBR). Gate never above greedy (10% .6604).
- "Learning too slow" ruled out: more lr/epochs overfits noise. Working explanation: which candidate wins depends on the reference's quotation extent, which the prompt does not reveal; MBR already captures the predictable part (consensus extent).

## 11-29 12:40 scorer_d (+pref_Vp3, 2× groups) worse; decision model closed

- Holdout (262): first .638, MBR .651, scorer .618, oracle .717.
- Dev: [g+7 samples] .6469 (−.017 [−.034,−.001] vs greedy, −.027 vs MBR); [all 11] .5945 (−.079 vs MBR). Gate never above greedy.
- "Not enough data" ruled out too: doubling groups (from another generator) made it worse.
- Summary of the decision-model line (dev, greedy .6637, MBR .6737): feature GBM .672, scorer_a .666, scorer_c .649, scorer_d .647. Nothing beats MBR; the clause-forced candidates hurt every learned picker. Closed; the submitted system stays dpo_a2 (greedy / MBR-8).

## 11-29 16:00 on-policy distillation from the 9B DPO model (plan, pre-stated rule)

- Teacher: q9b_dpo (dpo_a2 recipe on Qwen3.5-9B; dev .700, test .677; same tokenizer, vocab 248320), frozen on GPU1. Student: dpo_a2 + LoRA r32 on GPU0.
- Data: the student's own samples (pref_dpoa2/cands.jsonl, 3 distinct per train prompt ≈ 4.3k sequences) → on-policy at step 0. Loss: reverse KL(student‖teacher), full vocabulary, every completion token. lr 2e-5, accum 16, 1 epoch.
- Rule (stated before the run): keep only if dev greedy ROUGE-L beats dpo_a2 (.6637) with the bootstrap lower bound > 0; test only after the user approves.

## 11-29 17:15 OPD follow-up queue (configs/queues/distill/opd_g1.txt)
GPU1 runs MBR-8 dev of opd_a while GPU0 runs greedy dev. Then opd_b (same recipe, lr 5e-5) trains on both GPUs and gets dev greedy and MBR-8. Rule, stated before results: keep only if dev beats dpo_a2, greedy .6637 (A5_v3b__35ff9780) or MBR-8 .6855 (A6_mbrv3b__0aca542f), with bootstrap lower bound > 0. Test needs user OK.

## 11-29 17:27 opd_a dev greedy: not kept
A5_v3b__6724dd84 (opd_a, config verified) has dev ROUGE-L **.6595** (results.tsv col 9). dpo_a2 (A5_v3b__35ff9780) has .6637. Δ −.0042, CI [−.0196, +.0112], p(B not better) .70. This fails the pre-stated rule. The MBR-8 dev run is still going. opd_b (lr 5e-5) stays queued, with the same rule.

## 2026-11-29 17:38: opd_a dev MBR-8: not kept

- A6_mbrv3b__5801743f (config: data/models/opd_a) .6749 vs dpo_a2 A6_mbrv3b__0aca542f .6855: Δ −.0106 [−.0275, +.0061], p(not better) .89. Rule fails (greedy and MBR both lose). opd_b (lr 5e-5) continues in queue-1129-170122.

## 2026-11-29 20:45: opd_b (lr 5e-5) dev: not kept

- First launch crashed (queue `sh` line saw one GPU; teacher needs cuda:1); relaunched by hand with CUDA_VISIBLE_DEVICES=0,1, 82 min. MBR ran on GPU1 in parallel with greedy (queue opd_b_par).
- Greedy A5_v3b__9fa11460 .6573 vs .6637: Δ −.0065 [−.0224, +.0092], p .79.
- MBR-8 A6_mbrv3b__0b445b40 .6780 vs .6855: Δ −.0075 [−.0240, +.0088], p .82.
- Both configs show data/models/opd_b. OPD closed: dpo_a2 stays the submitted system.
