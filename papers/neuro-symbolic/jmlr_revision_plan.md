# JMLR-26-0181 revision plan: cut to ~40 pages and answer the reports

Scope: "A tensor network formalism for neuro-symbolic AI" (Goessmann, Schütte, Fröhlich, Eigel).
Source of truth: `papers/neuro-symbolic/jmlr_submission_draft/jmlr_submission.tex` + `../sections`, `../examples`, `../appendix`. (The directory was renamed from `neuro_symbolic` on 2026-09-23. Build entry points still use the old macro imports, see below.)
Submitted PDF: 68 pages, the one the referees read (JMLR-26-0181-1-review1/2).

## 0. Ground truth and build (do this before touching content)

The tree as checked in does **not** rebuild. `macros/` was split into `macros/tensor-notation/*` on 2026-06-10 and the neuro-symbolic entry points still `\input` the four old topic files, so `\catorder` and the other tensor-notation macros are undefined. Also `blindtext.sty` is missing from BasicTeX and unused.

Fixed in this commit in `jmlr_submission.tex`:

- drop `\usepackage{blindtext}`
- replace the four `\input{../../../macros/*.tex}` by `\usepackage{import}` + `\subimport{../../../macros/}{all-macros.tex}`

Verified in a scratch copy: **68 pages, 0 undefined references**, identical to the submitted PDF. Remaining build noise is `minted` only (needs `pip install latexminted`, 51 errors, code typeset unhighlighted). Install it if code stays in the paper, otherwise irrelevant since Appendix B goes.

Trap, observed the hard way: `pdflatex` deletes the output PDF at the start of a run. Building in place with a failing run wiped the tracked `jmlr_submission.pdf` (restored with `git checkout`). **Never build in the source directory.** Build in a scratch copy or with `-output-directory`.

Reproduction recipe used for every page number below:

```
rsync -a --exclude .git ~/work/Paper/tnreason-notes/ /tmp/jmlr/
cd /tmp/jmlr/papers/neuro-symbolic/jmlr_submission_draft
pdflatex -shell-escape jmlr_submission.tex && bibtex jmlr_submission && pdflatex -shell-escape jmlr_submission.tex (twice)
pdfinfo jmlr_submission.pdf | grep Pages
```

## 1. Page audit (measured, from the .aux, submitted build)

| Part | Pages |
|---|---|
| 1 Introduction (incl. related work) | 3 |
| 2 Foundations (tensors, TN, contractions, normalisation, basis encodings, CompActNet) | 6 |
| 3 Probabilistic paradigm | 13 |
| 4 Neural paradigm | 7 |
| 5 Logical paradigm | 12 |
| 6 Hybrid Logic Networks | 6 |
| 7 Implementation | 3 |
| 8 Conclusion | 1 |
| References | 5 |
| A Proofs (HC, Fisher–Neyman) | 5 |
| B Code listings | 8 |
| **Total** | **68** |

Sections 2–5 are 38 of the 68 pages. That is the whole problem: the tutorial is the paper, and the new material (Def. 7 CompActNet, Thm. 25, Def. 35/HLN, Alg. 4, Thm. 36) occupies roughly 8 pages inside it.

Measured deletions on the unmodified source (whole `\input` blocks removed, so the surrounding prose that describes them also goes):

| Trial | Pages | Delta |
|---|---|---|
| baseline | 68 | – |
| A: remove Appendix B | 61 | −7 |
| B: A + m-adic pair, sudoku decomposition/message-passing, TT example | 54 | −7 |
| C: B + implementation listings | 54 | ≈0 (sub-page, absorbed by float placement) |

So 14 pages are free with zero loss of mathematical content. The remaining 14 pages have to come out of rewritten prose.

## 2. What is actually new (be honest, this decides the framing)

Load-bearing new material, in decreasing strength:

1. **Thm. 36 (probabilistic entailment = logical entailment of the hard part).** Correct, short, useful. Reviewer 2 calls it a good result. This should be the headline theorem, not a subsection at the end.
2. **CompActNet as a factorization of a statistic (Def. 7) and the constructive basis-encoding theorem (Thm. 25).** The *idea* (computation shared across a family, activation model-specific) is Fisher–Neyman, and the contraction identity is the deterministic-factor-graph fact in basis-encoding form. What is added is the explicit core construction (CP/TT cores of the statistic, reused by the library) and the separation of the two networks as a design principle. Say exactly that in a remark after Thm. 25 and stop claiming more.
3. **The unified message-passing view** (Alg. 1/2/3 as one contraction-message scheme, tree BP exactness, directed BP exactness on DAGs, arc consistency as support propagation). The tree case is classical, the DAG case is a clean lemma, the GAC correspondence is known in the CSP literature. Correctly labelled as "restated/adapted", this is a useful synthesis.
4. **HLN (Def. 35) + AMM (Alg. 4) + the software.** HLN is a propositional MLN in a different parameterization. AMM is iterative proportional fitting. Both statements must be made *as equivalences*, which is cheap and turns a weakness into a precise contribution.
5. **tnreason.** Real, executable, and the referees like it.

The honest frame after the cut: a formalism paper with a representation theorem, two exactness results, one entailment theorem, an equivalence to MLN/IPF, and a software release. That is publishable at 35–40 pages. It is not a 68-page survey.

Optional cheap addition that buys real novelty: **HLNs are closed under conditioning.** Conditioning on evidence e is adding the indicator of e as a hard coordinate of the activation (the statistic gains one deterministic core). Then conditioning costs no new inference primitive, and Thm. 36 extends to conditional entailment. Five lines of proof, half a page, and it makes HLN look like a calculus rather than a definition. Recommended.

## 3. Target budget

| Part | now | after deletions | target core | target with scaling study |
|---|---|---|---|---|
| 1 Introduction + related work | 3 | 3 | 4.5 | 4.5 |
| 2 Foundations | 6 | 6 | 3.5 | 3.5 |
| 3 Probabilistic paradigm | 13 | 12 | 5.5 | 5 |
| 4 Discrete function decomposition | 7 | 5 | 2.5 | 2.5 |
| 5 Logical paradigm | 12 | 8 | 4.5 | 4 |
| 6 Hybrid Logic Networks | 6 | 6 | 7.5 | 7.5 |
| 7 Implementation | 3 | 2 | 1 | 1 |
| 8 Scaling study | – | – | – | 2.5 |
| 9 Conclusion | 1 | 1 | 0.5 | 0.5 |
| References | 5 | 5 | 7 | 7 |
| A Proofs | 5 | 5 | 3 | 3 |
| B Code | 8 | 0 | 0 | 0 |
| **Total** | **68** | **54** | **≈40** | **≈41** |

References grow because the revision adds about 15 citations. Section 6 grows because that is where the reviewers want the space spent.

## 4. Cut list, in order (anchors are current file:line)

Mechanical, no content loss (measured −14 pages):

1. Delete the `\input{../appendix/algorithms_implementation}` line at the end of `jmlr_submission.tex`. Appendix B is 8 pages of listings, the referees say it belongs in the repository. Replace with one line in §7 pointing at the repo tag and the notebook. Fix the two dangling pointers: `sections/implementation.tex:10` and `sections/probabilistic_paradigm.tex:376` (`\secref{sec:propAlgsImplementation}`).
2. `sections/neural_paradigm.tex:179` and `:255` delete the m-adic representation and propagation examples. This also deletes the false sentence at `examples/neural_paradigm/m_adic_propagation.tex:54` ("directed belief propagation Algorithm 1 is exact even if the hypergraph fails to be a tree", double period, wrong algorithm number), which is review 2, comment 9. A one-sentence pointer to the notebook is enough if the construction is wanted at all. Kills review 2 minors 8 and 15 too.
3. `sections/logical_paradigm.tex:173` and `:292` delete `sudoku_decomposition` and `sudoku_message_passing`. `sudoku_entailment` (:122) stays only as a 5-line entailment example, or goes as well if the page budget is tight. The 4×4 Sudoku carries no utility claim after the abstract rescope.
4. `sections/notation.tex:100` delete the TT example. One worked format (CP) is enough to define the objects.
5. `sections/implementation.tex:29-139` keep the architecture sketch, the four subpackage sentences, and one five-line snippet. Delete every other listing and the commented block at 86-139.

Prose compression (estimated, this is the real work, −14 pages):

6. §2: keep Def. 1/2/3/4 verbatim (they are the notation), shrink the delta-tensor example to one sentence, cut the "traditional tensor notation" motivation paragraphs, merge §2.4 (normalisation) into §2.2, and add the new complexity subsection (§5 below). 6 → 3.5.
7. §3: the Hammersley–Clifford and Fisher–Neyman proofs are already in Appendix A, so in the main text keep statement + two remark sentences + citation. Delete the degrees-of-freedom arithmetic at 63-94 (redundant once independence is defined as a tensor-product decomposition). Delete the coin-toss family/HC/FN/exp examples (:33, :204, :267, :339) and `sufstat_probability` (:223). Keep the student network as the single running example for HC and BP. Compress Def. 20 (exponential families, 280-307) to the standard form plus one line saying it is an elementary-activation CompActNet. 12 → 5.5.
8. §4: rename to "Discrete function decomposition" (see §6). Move the Thm. 25 induction to Appendix A. Fold Algorithm 2 into Algorithm 1 as a directed variant (this also answers review 2 minor 14, the two different E-arrow definitions), or keep the box and delete its proof to the appendix. 5 → 2.5.
9. §5: delete the CP-decomposition paragraph and `prop_formula_basCP` (34-47), fold Def. 28 (syntactic decomposition) into Def. 24, move the KB-decomposition proof to Appendix A, cut the entailment-by-contraction motivation to two sentences. Rename Alg. 3 to generalised arc consistency and add the correspondence remark (§5 below). 8 → 4.5.
10. §6: keep Def. 35 and the one-to-one parametrisation, delete two of the three accounting blocks (`hln_accounting_rep` stays, `hln_accounting_amm` shrinks to the six-line run, `hln_accounting_entailment` goes or becomes one sentence). Spend the space on the MLN proposition and the AMM analysis. 6 → 7.5.
11. Conclusion: delete the LLM paragraph (`sections/conclusion.tex:25-29`, review 2 comment 12) and the "powerful, versatile" adjectives. 1 → 0.5.
12. Appendix A: keep the hypergraph HC proof (it is the only non-textbook piece) but merge the two lemmas where possible. Replace the Fisher–Neyman appendix by the finite-state proof only and delete the data-processing/mutual-information branch (Theorem 39, `appendix/factorization_proofs.tex:206-313`). That branch is exactly what review 2 comment 8 attacks (densities, "almost all", continuous Z). 5 → 3.

## 5. What to add, and where (the spend side)

1. **Table 1, status of every result.** Columns: result, status (restated / adapted / new), classical source. Rows: HC, Fisher–Neyman, exponential families, tree BP, basis-encoding decomposition (Thm. 25), directed BP, arc consistency, HLN≅MLN, Thm. 36, AMM≅IPF. This is the single cheapest answer to review 1 comment 1 and review 2 comment 1. Half a page, in the introduction.
2. **Table 2, framework comparison.** Rows: CompActNet/HLN, MLN, weighted model counting, SPN/probabilistic circuits, LTN, LNN, TensorLog, DeepProbLog. Columns: semantics (exact Boolean / graded / fuzzy), logic fragment, learning, inference, perception interface. Answers review 2 comment 2 and prevents the "the title's neural side is carried by systems you never cite" objection. Three quarters of a page.
3. **§1.1 related work, rewritten around the six missing clusters.** Model counting by contraction (Kourtis et al. 2019, Dudek et al. 2019/2020), probabilistic circuits (Darwiche 2003, Poon–Domingos 2011, Choi et al. 2020, Peharz et al. 2020, Loconte et al. 2025), TN inference on graphical models (Roa-Villescas et al. 2024, Wenig et al. 2024), neural architectures as TN (Cohen et al. 2016, Novikov et al. 2015, Stoudenmire–Schwab 2016), Boolean tensor encodings of logic (Grefenstette 2013, Sato 2017), approximate contraction and loopy BP (Alkabetz–Arad 2021, Pan et al. 2020, Gray–Chan 2024, Evenbly et al. 2024), and the NeSy systems (DeepProbLog, NeurASP, LTN, LNN, TensorLog, Domingos 2025). Cut the quantum-many-body and parametric-PDE paragraph to two sentences. `kourtis_fast_2019`, `choi_probabilistic_2020`, `stoudenmire_supervised_2016`, `cohen_tensorlog_2020`, `robeva_duality_2019`, `mackworth_consistency_1977`, `richardson_markov_2006` are already in `references.bib`. The rest need entries.
4. **§2.4 Complexity (new, three quarters of a page).** Storage of a CompActNet = sum over edges of the product of leg dimensions, separately for computation and activation networks. Contraction cost for a fixed elimination order = sum over eliminated variables of the product of the dimensions of the variable and its neighbours, i.e. O(d^(tw+1)) with tw the treewidth of the moral graph, and #P-hard in general. Tree message passing costs one local contraction per directed edge, linear in the network size. Consequence, stated as a sentence: the representation is efficient only if (i) the statistic has a small-arity decomposition and (ii) the activation hypergraph has small treewidth, and these are two independent assumptions. This is review 1 comment 5 and review 2 comment 6, and it is also the honest replacement for "efficiently scaling".
5. **§6.2 HLN vs MLN (new, three quarters of a page).** Proposition: (i) every HLN is a grounded propositional MLN whose features are the Boolean statistics, with canonical parameters as weights and the hard coordinates as infinite-weight constraints on those features, (ii) every grounded MLN with finite weights and formula features is an HLN after adding its hard clauses to the statistic, so the two classes coincide up to the parameterization and the number of statistics, (iii) HLNs contain no first-order lifting and no perception interface. Proof: the log-linear forms coincide coordinatewise, the hard support is the conjunction of feature literals used in Thm. 36. This is review 1 comment 2 and review 2 comment 4, and it makes §6 look deliberate instead of unaware.
6. **§6.3 AMM done properly (new, 1.5 pages).** Fix the objective sign (see §7), state per-iteration cost (one contraction per soft coordinate, so the marginal computation is the bottleneck, as the paper already says), identify the sweep as iterative proportional fitting on the same exponential family, and state a convergence proposition: if the empirical moment vector lies in the relative interior of the marginal polytope of the statistic, the iterates converge to the MLE, otherwise they diverge and no HLN matches the moments. Proof via the standard KL monotonicity argument, cite Darroch–Ratcliff 1972, Csiszár 1975, Ganapathi et al. 2008. This preserves the paper's "if and only if" intuition while replacing the unrefereed citation (review 1 comment 4, review 2 comment 10).
7. **§5.5 arc consistency (three sentences).** Name the algorithm generalised arc consistency, cite Mackworth, state that it terminates because supports shrink, and characterise completeness: complete for 2-SAT and Horn, incomplete in general (review 2 comment 11).
8. **Remark after Thm. 25 (five lines).** Concede that a deterministic computation graph is a factor graph with deterministic factors, and state what the theorem adds: the explicit basis-encoding cores of the node functions, their reuse across a family, and the sparsity inherited from the syntactic decomposition. This is review 1 comment 1 and review 2 comment 3 at once.
9. **Conditioning proposition (optional, half a page).** See §2.

## 6. Correctness fixes, with anchors

1. **NLL sign** (`sections/hybrid_activation.tex:68` and `:90-92`). The loss is displayed as `<mu_D, theta> - log Z`, which is the negative of the NLL. Write `L(theta) = log Z(theta) - <mu_D, theta>` and minimise. The coordinate update at 98-107 is *correct* and does not change (it is the stationarity condition E[t_i] = mu_i). Add the two-line derivation so the sign cannot be misread again. Review 1 comment 4.
2. **Monotonicity, Thm. 32** (`sections/logical_paradigm.tex:182-185`). The theorem is *true as stated*: KB' ⊆ KB and KB' ⊨ f implies KB ⊨ f. Reviewer 1 read the reverse (KB ⊆ KB' and KB' ⊨ f implies KB ⊨ f), whose counterexample is theirs. The line break in the submitted PDF dropped the subset symbol onto the previous line, which invited the misreading. Do not "fix" the theorem. Spell out the quantifiers, add a remark that the converse fails, give their counterexample, and credit the reviewer for it. Keep the proof. Response-letter wording is in §9.
3. **Def. 13 (Markov network)** `sections/probabilistic_paradigm.tex:130-146`: add the non-degeneracy assumption Z > 0. Review 2 minor 4.
4. **Def. 4 (normalisation)** `sections/notation.tex:143-152`: add the remark that the uniform fallback is only taken on zero-mass slices and that all later uses (Thm. 18, Def. 13) assume positive mass where it matters. Review 2 minor 5.
5. **Finite value sets only** (`sections/notation.tex:35`, `:214-227`, `sections/probabilistic_paradigm.tex:249-251`, Appendix A.2). Delete the "occasionally infinite" remark, delete the "arbitrary non-degenerate marginal" corollary sentence, and state once that all results are for finite val(Z). Review 2 comment 8, and it saves a page in Appendix A.
6. **Def. 1** `sections/notation.tex:29`: say at first use that boolean and positive are mutually exclusive (positive is strict). Review 2 minor 9.
7. **Delta symbol** `sections/notation.tex:53`: add one clause that this equality tensor is not the Kronecker or Dirac delta. Review 2 minor 11. Renaming the macro globally is not worth the risk.
8. **Clique-capturing** `sections/probabilistic_paradigm.tex:170-174`: add the remark that on graphs (all edges of size two) the condition is the classical clique condition. Review 2 minor 12.
9. **Entailment intractability at the definition** `sections/logical_paradigm.tex:106-113`: one sentence that the contraction is intractable in general, moved from the conclusion. Review 2 minor 13.
10. **Def. 7 worked example** `sections/notation.tex:232-245`: point to Example 9/10 right after the definition. Review 2 minor 10.
11. **Code snippet bugs** `sections/implementation.tex:39` (`"X2"` instead of `"X_2"` in three places) and `:48` (assertion indexes `{"X_0":0,"X_1":1,"X_2"}` with no value for X_2). Review 1 minor comment on reproducibility.
12. **"Algorithm Algorithm 2"** `sections/neural_paradigm.tex:219`: `Algorithm \algoref{...}` duplicated by the macro.
13. **Typo batch**: `binominal` (coin_toss_exp, deleted with the example), `leafs` (student_bp), `on a on tree` (`neural_paradigm.tex:183`), `we here proof` (`factorization_proofs.tex:10`), `which coordinates` (`probabilistic_paradigm.tex:20`), `an CompActNet` (caption of fig:expdistElementary), the double period in the deleted m-adic sentence.
14. **Citation style**: switch textual `\cite` to `\citep` throughout, one mechanical pass. Review 2 minor 1.
15. **Bibliography hygiene**: `goessmann_tensor-network_2025` is `@misc` pointing at GitHub, and it currently carries the AMM convergence claim. After §5.6 it no longer carries any theorem. Fix `colelough_neuro-symbolic_2024` (empty booktitle, BibTeX warns) and check the "Ali (2025)" author parsing. Review 2 minor 7.

## 7. Review disposition matrix

Verdicts: D = done in the revision, P = partially (scope or one experiment), A = argue in the response.

| ID | Issue | Verdict | Where |
|---|---|---|---|
| R1.1 | separate known / new | D | Table 1, contributions list, remark after Thm. 25 |
| R1.2 | HLN vs MLN | D | §6.2 proposition, Table 2 |
| R1.3 | Thm. 32 false | A | §6 item 2, remark + counterexample, theorem unchanged |
| R1.4 | NLL sign, learning theory | D | §6 items 1, 6 + appendix proof |
| R1.5 | complexity guarantees | D | §2.4 |
| R1.6 | empirical evidence | P | abstract rescope + one scaling study (or Tier 0) |
| R1.7 | "neural" overstated | D | retitle §4, scope paragraph, retitle paper |
| R2.1 | missing literature | D | §1.1 six clusters, ~15 refs |
| R2.2 | LTN, TensorLog, LNN one sentence each | D | Table 2 + paragraph, fix LTN description (fuzzy) |
| R2.3 | neural paradigm not delivered | D | same as R1.7 |
| R2.4 | HLN vs MLN, AMM analysis | D | §6.2, §6.3, Thm. 36 as payoff |
| R2.5 | empirical claims unsupported | P | abstract rescope + scaling study |
| R2.6 | loopy / approximate contraction | D | §2.4 + §1.1 (Alkabetz–Arad, Pan, Gray–Chan, Evenbly) |
| R2.7 | 68 pages, tutorial | D | this plan, ≈40 pages |
| R2.8 | infinite value sets | D | finite-only, delete App. A.2 branch |
| R2.9 | unproven exactness claim | D | deleted with the m-adic block |
| R2.10 | AMM convergence citation | D | §6.3 proposition + IPF refs |
| R2.11 | Alg. 3 is arc consistency | D | rename + remark + completeness sentence |
| R2.12 | LLM paragraph | D | deleted |
| minors | 16 items | C | §6 items 3-15, plus deletions make 8 and 15 moot |

## 8. Title, abstract, claims

- Title: keep the brand but drop the overreach. Recommended: "A tensor network formalism for discrete neuro-symbolic reasoning". If the co-authors insist on the current title, add a scope sentence in the abstract instead ("we treat finite-valued, discrete computation").
- Abstract: delete "formulates efficiently scaling reasoning algorithms". Replace by "identifies contraction as the common inference operation and states when message passing is exact". Add one clause naming the scope: finite-valued variables, propositional logic, discrete function decompositions. Add the MLN equivalence and the software release.
- §4: "Discrete function decomposition" with a first paragraph saying explicitly that this is the discrete counterpart of a neural architecture, that parameters are discretized as additional variables, and that continuous representations are out of scope. Reviewers 1.7 and 2.3 both accept this if it is stated.
- Conclusion: no LLM paragraph, no "powerful, versatile". State the two limitations: exact inference only on trees/DAGs, first-order absent.

## 9. Response letter: the two paragraphs that must be exactly right

Monotonicity (do not concede an error that is not there, but do not sound defensive):

> We thank the reviewer for checking this point. The statement in the submitted version is the monotonicity direction, "if KB' ⊆ KB and KB' ⊨ f then KB ⊨ f", and it is correct. The reviewer's counterexample (KB = ∅, KB' = {X}, f = X) refutes the converse, "if KB ⊆ KB' and KB' ⊨ f then KB ⊨ f", which we neither state nor use. Because the subset symbol fell at a line break in the submitted PDF, the direction was easy to misread. In the revision the quantifiers are explicit, and a remark states that the converse fails, with the reviewer's example credited to the report. The proof is unchanged. Since the theorem is used for the soundness of constraint propagation, no dependent result changes.

Sign (concede plainly):

> The reviewer is right. The displayed expression was the negative of the negative log-likelihood. The revision defines L(θ) = log Z(θ) − ⟨μ_D, θ⟩ and minimises it. The coordinate update was derived from the stationarity condition and is unchanged, which we now show in two lines. We also added the per-iteration cost and a convergence proposition with proof.

Everything else is a bullet per matrix row, each naming the new section and page.

## 10. Execution order and gates

Phase 0 (0.5 d) — build fix (done), freeze the submitted PDF as a git tag, snapshot `.aux` label→number map for the response letter. Old map needed for cross-references: Thm. 25 = `the:functionDecompositionRep`, Thm. 26 = `the:directedBeliefPropagationExactness`, Thm. 32 = `the:monotonicityPL`, Thm. 34 = `the:constraintPropagationSoundness`, Thm. 36 = `the:hybridEntailment`, Thm. 39 = `the:generalFactorizationFisherNeyman`, Def. 7 = `def:compActNets`, Def. 13 = `def:markovNetwork`, Def. 17 = `def:sufStatistic`, Alg. 3 = `alg:constraintPropagation`, Alg. 4 = `alg:AMM_HLN`.

Phase 1 (0.5 d) — mechanical deletions 1-5. Gate: ≤54 pages, 0 undefined refs after rewriting the pointers (implementation §7 and the two `\secref`s).

Phase 2 (3 d) — compression 6-12, one section per commit. Gate: ≤44 pages. This is where the paper's quality is decided: every paragraph that survives must either define an object used later or state a result. The test is the reference graph, not taste.

Phase 3 (2 d) — additions §5.1-5.8. Gate: ≤42 pages, 0 undefined refs.

Phase 4 (1 d) — correctness and typo pass §6, `\citep` sweep, bib cleanup. Gate: 0 `!`, 0 undefined refs, 0 overfull boxes above 25pt, page count.

Phase 5 (optional, 2-3 d) — scaling study. Only if the co-authors want it: n×n Sudoku and random 3-SAT model counting, exact contraction vs tree message passing vs a stock #SAT solver (sharpSAT), wall-clock and peak memory, plus one learning comparison (AMM vs pseudo-likelihood vs exact-likelihood gradient ascent on two UAI networks, test log-likelihood). Label it as what it is: a scaling comparison, not an MLN system benchmark. If it is not run, the abstract must not contain a scaling claim.

Phase 6 (1 d) — final build, response letter, label→number table after renumbering, PDF diff against the submission.

## 11. Open decisions (yours, not mine)

1. **Experiments or rescope.** Reviewers 1.6 and 2.5 both demand numbers. Rescoping the abstract and adding §2.4 is defensible ("formalism and software contribution"), and reviewer 2 explicitly allows it. One scaling study is stronger. It costs about 3 days and 2.5 pages, and it forces the tighter example cuts in §3-5.
2. **Title.** Retitle, or keep and add the scope sentence.
3. **Appendix A.** Keep the hypergraph HC proof (5 pages of the classical argument in the new notation) or replace it by a citation plus a one-paragraph remark. Keeping it after compression costs 3 pages.
4. **Conditioning proposition.** Half a page, real novelty, low risk. Recommended.
5. **HLN section size.** It grows from 6 to 7.5 pages while everything else shrinks. That is the right trade but the co-authors should agree, since it shifts the paper's centre of gravity from "three paradigms" to "hybrid models".

## 12. Risks

- After the cut the paper is a 40-page methods note. If a co-author expects the survey, the revision will feel like a different paper. Decide before Phase 2.
- Renumbering: every theorem number in the reviews changes. The response letter must map old to new explicitly, or the editor will not be able to check the fixes.
- Deleting the running examples removes the material the software section points at. §7 must be rewritten in the same commit as the deletions, not after.
- The HLN growth is where a co-author is most likely to object. Prepare the MLN table early as the argument.
