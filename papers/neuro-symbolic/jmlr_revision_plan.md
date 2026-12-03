# JMLR-26-0181 revision plan (v2)

Scope: "A tensor network formalism for neuro-symbolic AI" (Goessmann, Schütte, Fröhlich, Eigel).
Source of truth: `papers/neuro-symbolic/jmlr_submission_draft/jmlr_submission.tex` + `../sections`, `../examples`, `../appendix`. The directory was renamed from `neuro_symbolic` on 2026-09-23.
Submitted PDF: 68 pages, the one the referees read.

v2 corrects six things in v1, listed in §13. The substantive ones: the figure defect is layout, not punctuation, the conditioning corollary is bookkeeping rather than novelty, the AMM convergence claim is wrong for a reason the reviewer did not spot, and JMLR's real thresholds are 35/50 with appendices included.

## 0. Ground truth and build

The tree did not rebuild. `macros/` was split into `macros/tensor-notation/*` on 2026-06-10 and all three entry points still `\input` the four old topic files, leaving `\catorder` and the tensor-notation macros undefined. `blindtext.sty` is also required by the old JMLR entry point and absent from BasicTeX.

Repaired in this commit, all three entry points (`jmlr_submission_draft`, `arXiv_preprint`, `wias_preprint`):

- drop `\usepackage{blindtext}` (JMLR file only, unused template cruft)
- replace the four macro `\input`s with `\usepackage{import}` + `\subimport{../../../macros/}{all-macros.tex}`

Verified in scratch copies: JMLR **68 pages, 0 undefined references**, identical to the submitted PDF. The arXiv and WIAS entry points now compile with only minted errors. Remaining noise everywhere is `minted` needing `pip install latexminted`, irrelevant once Appendix B goes.

Trap: `pdflatex` deletes the output PDF at the start of a run. A failing build in the source directory wiped the tracked `jmlr_submission.pdf` once (restored with `git checkout`). Build in a scratch copy or with `-output-directory`.

```
rsync -a --exclude .git ~/work/Paper/tnreason-notes/ /tmp/jmlr/
cd /tmp/jmlr/papers/neuro-symbolic/jmlr_submission_draft
pdflatex -shell-escape jmlr_submission.tex && bibtex jmlr_submission
pdflatex -shell-escape jmlr_submission.tex   (twice)
```

## 1. What JMLR actually asks (checked, not assumed)

- **35 pages**: "papers longer than 35 pages will take a longer time to review and may be rejected if an AE and reviewers cannot be found".
- **50 pages**: requires justification in the cover letter and may be desk rejected.
- **Appendices count** toward both. Moving proofs into an appendix buys nothing at the limit, so Appendix A has to shrink, not just move.
- **No unsolicited surveys**: "JMLR occasionally publishes surveys by invitation; we do not consider unsolicited survey papers". A 68-page tutorial is a scope risk, not only a length risk. After the cut the paper must read as a framework/methods paper with the classical results as background.
- **Support requirement**: "all claims should be clearly articulated and supported either by empirical experiments or theoretical analyses". This is the hook for the referees' empirical demand and the reason a "we present a formalism" abstract will not survive.
- **MLOSS**: the software track has a 4-page limit and separate criteria. That is the natural home for a tnreason paper, and a better use of it than 8 pages of listings.

Consequence: aim at 36-39 pages, not 40+, and keep the software section to one page plus a tagged release.

## 2. Page audit (measured from the .aux)

| Part | Pages |
|---|---|
| 1 Introduction (incl. related work) | 3 |
| 2 Foundations | 6 |
| 3 Probabilistic paradigm | 13 |
| 4 Neural paradigm | 7 |
| 5 Logical paradigm | 12 |
| 6 Hybrid Logic Networks | 6 |
| 7 Implementation | 3 |
| 8 Conclusion | 1 |
| References | 5 |
| A Proofs | 5 |
| B Code listings | 8 |
| **Total** | **68** |

Sections 2-5 are 38 pages. Reviewer 2's "roughly forty of the sixty-eight pages restate classical results" is accurate as a page count, though not all of those pages are restatement: Def. 7, the basis-encoding theorem and the HLN material sit inside them. The new material spans about 7 pages, estimated from the spans (Def. 7 on p. 10, Thm. 25 on p. 25-26, HLN on p. 42-47).

Measured deletions on the unmodified source:

| Trial | Pages | Delta |
|---|---|---|
| baseline | 68 | - |
| A: remove Appendix B | 61 | -7 |
| B: A + m-adic pair, sudoku decomposition/message-passing, TT example | 54 | -7 |
| C: B + implementation listings | 54 | ~0 (sub-page, absorbed by float placement) |

14 pages are free. The other ~15 come out of prose. Trial C saving nothing is a warning: float placement absorbs small deletions, so section page targets only hold after the text is rewritten.

## 3. What is actually new

1. **CompActNet (Def. 7) and the basis-encoding decomposition (Thm. 25).** The contraction identity is the deterministic-factor-graph fact in basis-encoding form. What is added is the explicit construction of the cores for a statistic, their reuse across a family, and the consequence that the statistic's syntactic decomposition *is* the computation network. Reviewer 1's objection is correct in substance: concede it in a remark and say what the construction buys.
2. **Thm. 36 (probabilistic entailment = logical entailment of the hard part).** A two-line proof: p(f) = 1 iff the support of p is contained in the models of f, and the support of an HLN is its hard formula. Value is conceptual, not technical. Present it as the payoff of §6, not as a deep theorem, and do not oversell it in the letter.
3. **HLN = propositional MLN up to parameterization.** A reparameterization observation, not a new model class. Its value is that HLN inherits MLN semantics and offers a different inference and learning route. State it as an equivalence and move on.
4. **AMM = iterative proportional fitting, with a corrected convergence statement.** Here the revision can improve on the submission rather than merely repair it, see §6.6. The submitted "converges iff an HLN matches the empirical moments" is not just under-cited, it is false.
5. **tnreason.** Real, executable, liked by both referees.

There is no hidden large theorem in the current material. That is the strategic fact v1 danced around. Two consequences.

- The revision is a **framework paper**: formalism, two exactness results, two equivalence results, an entailment theorem, software. JMLR's scope explicitly admits "development of new analytical frameworks", so this is publishable at 36-39 pages, provided the framing is not "survey".
- If the co-authors want a *result* paper, they need a new theorem and that is a different project. The cheapest genuine candidate is an **expressivity hierarchy**: with statistic t, elementary activation ⊂ activation on G ⊂ maximal activation, strictness by example, and with injective t the maximal class is all positive distributions. Ten lines, true, and it gives the pair (t, G) a meaning. It does not carry a paper on its own.

Rejected as a novelty pillar: closure under conditioning. p(x | e) is an HLN only after the statistic is extended by the observed variables, so it is a normalization identity, not a new result. One sentence in §6.

## 4. Target budget

| Part | now | after deletions | target | lean |
|---|---|---|---|---|
| 1 Introduction + related work | 3 | 3 | 4.5 | 4 |
| 2 Foundations | 6 | 6 | 3.5 | 3.5 |
| 3 Probabilistic paradigm | 13 | 12 | 6 | 5.5 |
| 4 Discrete function decomposition | 7 | 5 | 2.5 | 2.5 |
| 5 Logical paradigm | 8 after B | 8 | 4.5 | 4 |
| 6 Hybrid Logic Networks | 6 | 6 | 7.5 | 7 |
| 7 Implementation | 3 | 2 | 1 | 1 |
| 8 Conclusion | 1 | 1 | 0.5 | 0.5 |
| References | 5 | 5 | 6 | 6 |
| A Proofs | 5 | 5 | 3 | 2.5 |
| B Code | 8 | 0 | 0 | 0 |
| **Total** | **68** | **54** | **39** | **36.5** |

Everything except "now" and "after deletions" is an **estimate with about ±3 pages of slack**. The route to a number is rewrite, compile, re-cut, not the other way round.

Arithmetic for the two open options: adding the 2-page scaling study on top of the target needs one further 1.5-page cut (drop the student example) to stay at 39.5. Going under the 35-page review threshold costs the hypergraph HC appendix, which is its own decision (§11.3).

## 5. Cut list (anchors are current file:line)

Mechanical, measured -14 pages. No theorem, definition or proof is lost. Five worked examples are deliberately dropped and the sentences that introduce them must be rewritten in the same commit:

1. Delete the `\input{../appendix/algorithms_implementation}` line at the end of `jmlr_submission.tex`. Appendix B is 8 pages of listings that the referees say belong in the repository. Replace by one line pointing at the repo tag and a notebook. Fix the dangling pointers `sections/implementation.tex:10` and `sections/probabilistic_paradigm.tex:376` (`\secref{sec:propAlgsImplementation}`).
2. `sections/neural_paradigm.tex:179` and `:255` delete the m-adic representation and propagation examples. This removes the false sentence at `examples/neural_paradigm/m_adic_propagation.tex:54` ("directed belief propagation Algorithm 1 is exact even if the hypergraph fails to be a tree", double period, wrong algorithm number), which is review 2 comment 9. It also removes the only demonstration of enumeration maps for non-Boolean sets, cited at `sections/notation.tex:228`: rewrite that sentence, do not leave a dangling `\exaref`. Kills review 2 minors 8 and 15.
3. `sections/logical_paradigm.tex:173` and `:292` delete `sudoku_decomposition` and `sudoku_message_passing`. `sudoku_entailment` (:122) stays only if a 5-line example is wanted, otherwise delete all three. The 4x4 Sudoku cannot carry a utility claim.
4. `sections/notation.tex:100` delete the TT example. CP is enough to define the objects.
5. `sections/implementation.tex:29-139` keep the architecture sketch, the four subpackage sentences, and one five-line snippet. Delete the other listings and the commented block at 86-139.

Prose compression, estimated -15 pages. This is the work that decides the paper:

6. §2: keep Def. 1-4 (the notation), shrink the delta-tensor example to a sentence, delete the motivation paragraphs, merge §2.4 into §2.2, add the complexity subsection. 6 to 3.5.
7. §3: HC and Fisher-Neyman become statement + two remark sentences + citation, proofs stay in Appendix A. Delete the degrees-of-freedom arithmetic at 63-94. Delete `coin_toss_family`, `coin_toss_hc`, `coin_toss_fn`, `coin_toss_exp`, `sufstat_probability`. Keep the student network as the single running example for HC and BP. Compress Def. 20 to the standard form plus one line. 12 to 6.
8. §4: rename to "Discrete function decomposition". Move the Thm. 25 induction to Appendix A. Fold Algorithm 2 into Algorithm 1 as a directed variant (also fixes review 2 minor 14). 5 to 2.5.
9. §5: delete the CP-decomposition paragraph and `prop_formula_basCP` (34-47), fold Def. 28 into Def. 24, move the KB proof to Appendix A, cut the entailment motivation to two sentences. 8 to 4.5.
10. §6: keep Def. 35 and the one-to-one parametrization, reduce the accounting material to one representation block plus a six-line run. 6 to 7.5.
11. Conclusion: delete the LLM paragraph (`sections/conclusion.tex:25-29`) and the adjectives. 1 to 0.5.
12. Appendix A: keep the hypergraph HC proof, merge the two lemmas where possible, and replace the Fisher-Neyman appendix by the finite-state proof. Delete the data-processing/mutual-information branch (Theorem 39, `appendix/factorization_proofs.tex:206-313`), which is exactly what review 2 comment 8 attacks. 5 to 3.

## 6. What to add

1. **Table 1, status of every result.** Columns: result, status (restated / adapted / new), classical source. Rows: HC, Fisher-Neyman, exponential families, tree BP, Thm. 25, directed BP, arc consistency, HLN-MLN, Thm. 36, AMM-IPF. Answers review 1 comment 1 and review 2 comment 1 at once. Half a page in the introduction.
2. **Table 2, framework comparison.** Rows: CompActNet/HLN, MLN, weighted model counting, SPN/probabilistic circuits, LTN, LNN, TensorLog, DeepProbLog. Columns: truth values, probability semantics, logic fragment, learning, inference, perception interface, exactly the axes reviewer 2 asked for. Three quarters of a page.
3. **§1.1 rewritten around the six clusters** the referees name: model counting by contraction (Kourtis 2019, Dudek et al. 2019, Dudek-Vardi 2020), probabilistic circuits (Darwiche 2003, Poon-Domingos 2011, Choi et al. 2020, Peharz et al. 2020, Loconte et al. 2025), TN inference on graphical models (Roa-Villescas 2024, Wenig 2024), neural architectures as TN (Cohen et al. 2016, Novikov et al. 2015, Exponential Machines 2016, Stoudenmire-Schwab 2016), Boolean tensor encodings (Grefenstette 2013, Sato 2017, Onaka 2025), approximate contraction (Alkabetz-Arad 2021, Pan et al. 2020, Gray-Chan 2024, Evenbly et al. 2024), and the NeSy systems (DeepProbLog, NeurASP, LTN, LNN, TensorLog, Domingos 2025). Give Robeva-Seigal a paragraph, not a mention: it is the premise of the duality. Fix the name "Logical Tensor Networks" to "Logic Tensor Networks" and describe their fuzzy semantics correctly. Cut the quantum-many-body and PDE paragraph to two sentences. Already in `references.bib`: `kourtis_fast_2019`, `choi_probabilistic_2020`, `stoudenmire_supervised_2016`, `cohen_tensorlog_2020`, `robeva_duality_2019`, `mackworth_consistency_1977`, `richardson_markov_2006`.
4. **§2.4 Complexity.** Storage per network, contraction cost for a fixed elimination order as a function of the moral graph's treewidth, #P-hardness of exact contraction, the fact that every algorithm in the paper depends on a contraction order (cite opt_einsum, and Gray-Chan for hyper-optimization), and the honest scope: exact only on trees and DAGs. Three quarters of a page. Answers review 1 comment 5 and review 2 comment 6.
5. **§6.2 HLN vs MLN.** Proposition: every HLN is a grounded propositional MLN with the Boolean statistics as features, canonical parameters as weights, and hard coordinates as infinite-weight constraints on those features. Conversely every grounded MLN with finite weights and formula features becomes an HLN once its hard clauses are added to the statistic. Scope sentence: no first-order lifting, no perception interface. Call it a reparameterization explicitly, or a referee will call it for you.
6. **§6.3 AMM, corrected.** More than a citation fix.
   - Objective: `L(θ) = log Z(θ) - <μ_D, θ>`. The submitted expression is its negative. The coordinate update is correct and unchanged.
   - Per-iteration cost: one contraction per soft coordinate. The marginal computation is the bottleneck, as the paper already says.
   - The sweep is iterative proportional fitting on the same log-linear model. Cite Darroch-Ratcliff 1972 and Csiszár 1975.
   - The convergence statement must change. The submitted "converges iff there is an HLN matching the empirical moments" is false: μ_D always lies in the convex hull of {t(x)}, and the hard-coordinate step only removes coordinates whose empirical mean is 0 or 1. μ_D can still sit on a *joint* face, e.g. two features with f_1 + f_2 = 1 on every datum while the model space allows f_1 + f_2 = 2. Then the fitted distributions converge while the parameters diverge along the unidentified direction. Correct statement: the fitted distributions converge to the KL projection of the empirical distribution onto the model family, and the parameters converge iff μ_D lies in the relative interior of the marginal polytope of the soft statistics. The existence criterion is two lines to prove. The general convergence is cited, not re-proved: a self-contained proof is a page, not five lines.
7. **§5.5 arc consistency.** Name it generalised arc consistency, cite Mackworth, say it terminates because supports shrink, and characterise completeness. Verify the completeness claim before writing it: 2-SAT is decided by the implication graph, not by plain arc consistency, so the honest statement may be narrower than "complete on 2-SAT". No CSP benchmark if no utility claim is made.
8. **Remark after Thm. 25.** Concede the deterministic-factor equivalence and state what the construction adds: explicit cores, reuse, sparsity inherited from the syntax.
9. **Optional: expressivity hierarchy.** See §3, ten lines.
10. **One sentence on conditioning.** p(x | e) is an HLN after the statistic is extended by the observed variables. No proposition.

## 7. Correctness fixes, with anchors

1. **NLL sign** (`sections/hybrid_activation.tex:68`, `:90-92`). Write `L(θ) = log Z(θ) - <μ_D, θ>` and minimise. Add the two-line stationarity derivation. Review 1 comment 4.
2. **Monotonicity, Thm. 32** (`sections/logical_paradigm.tex:182-185`). The theorem is true as stated: KB' ⊆ KB and KB' ⊨ f implies KB ⊨ f. Reviewer 1 read the converse, whose counterexample is theirs. Do not change the theorem. Spell out the quantifiers, add a remark that the converse fails, credit the reviewer, keep the proof. Constraint-propagation soundness (Thm. 34) uses exactly the stated direction: the local sub-network is a subset of the full network. Nothing downstream changes.
3. **Def. 13** (`sections/probabilistic_paradigm.tex:130-146`): add Z > 0.
4. **Def. 4** (`sections/notation.tex:143-152`): remark that the uniform fallback is taken only on zero-mass slices and that later uses assume positive mass where it matters.
5. **Finite value sets only** (`sections/notation.tex:35`, `:214-227`, `sections/probabilistic_paradigm.tex:249-251`, Appendix A.2): delete the "occasionally infinite" remark and the "arbitrary non-degenerate marginal" sentence, state the restriction once. Review 2 comment 8.
6. **Figure 1.** The commas are present in the PDF text layer ("(Def. 24, Thm. 25)"), so the reviewer's transcription is a raster artefact. The real defect is layout: the dashed boxes overlap each other, the logical box's left edge runs through its own text, and several labels sit outside their box. Redraw with three non-overlapping boxes and one reference per line, then check the render at full size. Review 2 minor 3.
7. **Bracket notation** (review 2 minor 16): contraction and normalization brackets are distinguished only by the subscript convention. Add a notation table in §2 and one remark at first use. A global macro rename is not worth the risk before resubmission.
8. **Def. 1** (`sections/notation.tex:29`): say that boolean and positive are mutually exclusive.
9. **Delta symbol** (`:53`): one clause that it is not the Kronecker or Dirac delta.
10. **Clique-capturing** (`sections/probabilistic_paradigm.tex:170-174`): remark that on graphs it is the classical clique condition.
11. **Entailment intractability at the definition** (`sections/logical_paradigm.tex:106-113`): one sentence, moved from the conclusion.
12. **Def. 7** (`sections/notation.tex:232-245`): point to a worked example immediately after.
13. **Code snippet bugs** (`sections/implementation.tex:39`, `:48`): `"X2"` instead of `"X_2"` in three places, and the assertion indexes `{"X_0":0,"X_1":1,"X_2"}` with no value.
14. **"Algorithm Algorithm 2"** (`sections/neural_paradigm.tex:219`).
15. **Typos**: `leafs` (student_bp), `on a on tree` (`neural_paradigm.tex:183`), `we here proof` (`factorization_proofs.tex:10`), `which coordinates` (`probabilistic_paradigm.tex:20`), `an CompActNet` (caption of fig:expdistElementary), `binominal` (deleted with coin_toss_exp).
16. **Citations**: `\citep` sweep. Add Besag 1974 alongside Clifford-Hammersley 1971. Fix the `colelough_neuro-symbolic_2024` empty booktitle and the "Ali (2025)" author parsing. `goessmann_tensor-network_2025` is `@misc` GitHub and must not carry any theorem after §6.6.

## 8. Disposition matrix

Verdicts: D done, P partial, A argue.

| ID | Issue | Verdict | Where |
|---|---|---|---|
| R1.1 | separate known / new | D | Table 1, remark after Thm. 25 |
| R1.2 | HLN vs MLN | D | §6.2 |
| R1.3 | Thm. 32 false | A | §7.2 |
| R1.4 | NLL sign, learning theory | D | §6.6, §7.1 |
| R1.5 | complexity guarantees | D | §2.4 |
| R1.6 | empirical evidence | P | abstract rescope + scaling study |
| R1.7 | "neural" overstated | D | rename §4, scope paragraph, retitle |
| R2.1 | missing literature | D | §1.1, Table 2, ~15 refs |
| R2.2 | LTN, TensorLog, LNN | D | Table 2 + paragraph, fix LTN name and semantics |
| R2.3 | neural paradigm not delivered | D | same as R1.7 |
| R2.4 | HLN vs MLN, AMM analysis | D | §6.2, §6.6, Thm. 36 as payoff |
| R2.5 | empirical claims | P | abstract rescope + scaling study |
| R2.6 | loopy / approximate contraction | D | §2.4, §1.1 |
| R2.7 | 68 pages | D | §4, §5 |
| R2.8 | infinite value sets | D | finite-only, delete A.2 branch |
| R2.9 | unproven exactness claim | D | deleted with the m-adic block |
| R2.10 | AMM convergence citation | D | §6.6, corrected statement |
| R2.11 | Alg. 3 is arc consistency | D | §6.7 |
| R2.12 | LLM paragraph | D | deleted |
| minors | 16 | C | §7.3-7.16, plus deletions make 8 and 15 moot |

## 9. Response letter: the four passages that must be exact

Monotonicity:

> We thank the reviewer for checking this point. The submitted statement is the monotonicity direction, "if KB' ⊆ KB and KB' ⊨ f then KB ⊨ f", and it is correct. The reviewer's counterexample (KB = ∅, KB' = {X}, f = X) refutes the converse, "if KB ⊆ KB' and KB' ⊨ f then KB ⊨ f", which we neither state nor use. The subset symbol fell at a line break in the submitted PDF, which invited the misreading. In the revision the quantifiers are explicit and a remark states that the converse fails, with the reviewer's example credited. The proof is unchanged, and constraint propagation relies on the stated direction only, so no dependent result changes.

Sign:

> The reviewer is right. The displayed expression was the negative of the negative log-likelihood. The revision defines L(θ) = log Z(θ) − ⟨μ_D, θ⟩ and minimises it, with the stationarity derivation shown in two lines. The coordinate update is unchanged.

Convergence (goes beyond the report):

> The reviewer is also right that the claim needed either a proof or removal, and in checking it we found the statement itself was too strong. The fitted distributions converge to the KL projection of the empirical distribution onto the model family, while the parameters converge only if the empirical moments lie in the relative interior of the marginal polytope of the soft statistics. The submitted "if and only if" failed on joint boundary cases, for example two features that sum to one on every datum while the model allows the sum to be two. Section 6.3 states and proves the corrected criterion and cites Darroch-Ratcliff and Csiszár for the convergence of the iteration. We thank the reviewer for a comment that led to a sharper result.

Figure 1:

> The reference lists are correct in the text layer of the submitted PDF. What the reviewer saw is a rendering defect: the dashed boxes overlap and several labels fall outside their box. The figure has been redrawn and checked at full size.

## 10. Phases and gates

Final slots total 39, of which about 3.75 pages are new material (intro tables 1.25, complexity 0.75, HLN additions 1.75). So after compression the tree should sit near 35-36, and the additions bring it to 39.

- **Phase 0 (0.5 d)**: build fix (done), tag the submitted PDF, export the label-to-number map, circulate the cut list to the co-authors. Old map: Thm. 25 = `the:functionDecompositionRep`, Thm. 26 = `the:directedBeliefPropagationExactness`, Thm. 32 = `the:monotonicityPL`, Thm. 34 = `the:constraintPropagationSoundness`, Thm. 36 = `the:hybridEntailment`, Thm. 39 = `the:generalFactorizationFisherNeyman`, Def. 7 = `def:compActNets`, Def. 13 = `def:markovNetwork`, Def. 17 = `def:sufStatistic`, Alg. 3 = `alg:constraintPropagation`, Alg. 4 = `alg:AMM_HLN`.
- **Phase 1 (0.5 d)**: mechanical cuts 1-5 plus the pointer rewrites. Gate: 54 pages, 0 undefined refs.
- **Phase 2 (4-5 d)**: compression 6-12, one section per commit. Gate: ≤36 pages, 0 undefined refs. The test for each surviving paragraph is whether it defines an object used later or states a result. Check the reference graph, not taste.
- **Phase 3 (2 d)**: additions §6.1-6.8. Gate: ≤39 pages.
- **Phase 4 (1 d)**: fixes §7, `\citep` sweep, bib cleanup. Gate: 0 `!` besides minted, 0 undefined refs, 0 overfull boxes above 25pt.
- **Phase 5 (optional, 1-3 d)**: scaling study. Gate: ≤39 pages including it, which requires one further 2-page cut.
- **Phase 6 (1 d)**: response letter with the old-to-new number table, PDF diff against the submission.

## 11. Decisions

1. **Empirical evidence.** Minimum defensible: one figure with runtime and peak memory for exact contraction vs tree message passing vs a stock #SAT solver on random 3-SAT and n×n Sudoku, 1.5 pages, one day, no new dependencies. That converts "no evidence" into "one measured scaling law" and satisfies the letter of both reports. The full study with an MLN learning baseline is 3 days and optional. If neither is done, the abstract loses every scaling word and the paper says it reports no runtime comparison.
2. **Framing and title.** Keep the brand and add the scope, or retitle. Recommended: "A tensor network formalism for discrete neuro-symbolic reasoning and learning". If the title stays, the abstract must carry the scope sentence. This is now a scope question, not only style, because JMLR does not take unsolicited surveys.
3. **Appendix A.** Keep the hypergraph HC proof at 3 pages, or cite and drop to 1. Keeping it is affordable at 39 pages, not under 35.
4. **Expressivity hierarchy.** Ten lines, real content, gives (t, G) a meaning. Recommended.
5. **MLOSS.** If the co-authors want the software to count, submit a separate 4-page MLOSS note and keep one page plus a DOI here. Not a substitute for the revision, and not required.

## 12. Risks

- **Framing risk, now first order.** If the 39-page version still reads as a tour of three paradigms, the scope objection survives the length fix. The introduction has to claim the formalism and the equivalence results, not the breadth.
- **Co-author ownership.** Schütte and Fröhlich wrote much of §§3-5. Circulate the cut list before Phase 2, not after. No section is deleted without its author's agreement.
- **Renumbering.** Every theorem number cited in the reports shifts. The response letter needs an explicit old-to-new table.
- **Example deletion vs software section.** §7 demonstrates examples that Phase 1 deletes. Rewrite §7 in the same commit, and check the notebook links.
- **Float absorption.** Trial C saved zero pages. Small cuts do not show up until the surrounding text is rewritten, so never promise a page count that has not been compiled.

## 13. What v2 corrects in v1

1. **Figure 1**: v1 repeated the reviewer's "malformed parentheses". The text layer is correct, the defect is overlapping boxes and labels outside them. Verified by extracting the PDF text and by rendering.
2. **Conditioning closure**: v1 called it "real novelty". It is a normalization identity after extending the statistic. Demoted to one sentence.
3. **AMM convergence**: v1 treated it as a citation problem and proposed a five-line proof. The submitted "iff" is false on joint faces, and a self-contained proof is a page. Replaced by the correct statement, a two-line existence criterion, and citations for the rest.
4. **Novelty**: v1 implied a 40-page revision would satisfy the reports. It satisfies length and literature, not the novelty objection, unless the framing becomes a framework paper. Added the strategic fork and the expressivity-hierarchy option.
5. **Page limits**: v1 used the reviewers' 50-page guideline. JMLR's actual rule is 35 for normal review and 50 with justification, appendices included, plus no unsolicited surveys. Targets adjusted to 36-39.
6. **Budgets and gates**: references grow by 1 page, not 2. Phase 2 was gated at 44 pages while the slots summed to 39.5, and the 35-page column did not sum. Gates recomputed against the 3.75 pages of new material. Compression effort raised from 3 to 4-5 days.
7. **"No content loss"**: v1's wording. Five worked examples are dropped, and two sentences citing them must be rewritten. No theorem, definition or proof is lost.
