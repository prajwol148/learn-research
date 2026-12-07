# Helper Functions Hide Data Leakage: How a Routine Refactoring Silences a Static Leakage Detector

**Prajwol Tiwari**

**Abstract**—Static data-leakage detectors aim to catch, before a model is evaluated, code in which test data shapes training, a well-documented source of biased ML evaluation. We show that a routine refactoring, designed to preserve behavior under explicit assumptions, silences one such detector at scale. We moved scikit-learn preprocessing calls in 962 Kaggle notebooks into one-line helper functions and ran the detector of Yang et al. (ASE 2022) on the original and refactored programs. At 925 of 3,679 matched affected train/test sites (25.1%; 95% CI 21.1–29.6%), the detector dropped a preprocessing-leakage warning it had reported on the original. 24.2% of notebooks lost at least one warning. No matched affected site gained a warning. Thirteen additional train/test pairs appeared only in the refactored code (11 clean, 2 leaky). Adding type annotations to the helpers restored the original verdict at all 925 sites. The detector's own rules explain every outcome. Method calls are named after the receiver's inferred type, and preprocessing taint sources match exact class names. An estimator passed through an unannotated parameter therefore becomes `Unknown` and is never a taint source. This rule predicts all 925 flips and all 636 non-flips. Exploratory evidence supports the correctness of the lost warnings in the cases examined. The original warning was correct in 3/3 and 9/9 execution-verified cases. A GPT-generated static-code assessment, without human validation, judged all 30 sampled lost warnings correct. The mitigation requires no detector modification. We provide a ground-truth-free consistency harness for leakage detectors, to be released with the replication package. Detectors should report unresolved types as uncertainty rather than as safety.

**Index Terms**—data leakage, static analysis, metamorphic testing, machine learning pipelines, type inference, refactoring.

## I. Introduction

Data leakage, where information from evaluation data influences model training, biases model evaluation. Kapoor and Narayanan found it affecting at least 294 papers across 17 scientific fields [1].

Several approaches detect it in code:

- Yang et al. found leakage pervasive in public notebooks and built a static detector that flags it from code alone [2].
- Subotić et al. and Urban et al. propose analyses based on abstract interpretation [3]–[5].
- Draoui et al. combine static slicing with LLM prompts [9] and study how leakage manifests in real notebooks [10].

Static detectors are attractive because they run before training, need no data, and fit into notebooks and CI.

A warning from such a tool is useful only if it is stable. The same program should get the same verdict regardless of how its code is organized. Developers routinely extract repeated calls into helper functions. If that step silently removes a correct leakage warning, users get false reassurance exactly when their pipelines become better organized.

We test this property with metamorphic rewrites designed to preserve behavior under explicit, checked assumptions (Section III-B). We wrap each eligible scikit-learn preprocessing call in a one-line helper (H). A second variant adds type annotations to that helper (Ht). We then compare the detector's verdicts on the original (S), H and Ht for 962 Kaggle notebooks.

Under these assumptions, a change in verdict is a detector inconsistency, which we count without ground truth. We trace the cause through the detector's own rules and provenance facts. We then report exploratory execution and code-assessment evidence on which verdict is correct.

We answer five research questions:

- **RQ1 (Consistency):** how often does helper extraction change the detector's verdict?
- **RQ2 (Restoration):** do type annotations on the helpers restore the original verdict?
- **RQ3 (Mechanism):** what in the detector causes the changes?
- **RQ4 (Correctness):** when verdicts change, which warning is correct?
- **RQ5 (Prevalence):** how common is the risky helper shape in real notebooks, and does annotating natural helpers matter?

**Contributions.**

1. **A metamorphic consistency study of an ML data-leakage detector.** It covers 962 real notebooks and 3,679 matched affected sites, with preregistered descriptive estimates. A quarter of these sites lose a preprocessing-leakage warning under a one-line refactoring, and none gains one.
2. **A source-level mechanism that predicts every flip and non-flip.** Preprocessing taint sources depend on the estimator's resolved class name, which an unannotated helper parameter erases.
3. **A mitigation requiring no detector modification.** Type annotations on helpers restored the original verdict at every lost warning.
4. **Supporting evidence that the lost warnings were real in the cases examined,** from execution-verified cases and a stratified, GPT-generated static assessment, both exploratory.
5. **A consistency harness to be released.** It includes an AST audit, frozen pipelines and all per-site results.

Prior work tests general-purpose static analyzers with semantic-preserving rewrites [6], [7] and taint analyzers with equivalence-modulo-taint variants [8]. Leakage-specific work improves or characterizes detection on fixed programs [2]–[5], [9], [10]. To our knowledge, based on the literature search described in Section VII, no prior work tests whether a leakage detector's verdicts are stable under controlled refactoring.

## II. Background and Motivating Example

**Preprocessing leakage.** A preprocessor such as `StandardScaler` learns statistics, such as means and variances, when it is fit. If it is fit on rows that later serve as test data, test information reaches training and evaluation becomes optimistic. Yang et al. call this *preprocessing leakage* and distinguish it from *overlap leakage*, where the same rows appear in training and test data, and *multi-test leakage* [2].

**The detector.** Yang et al.'s analyzer (commit a7d038b, MIT license) converts a notebook to Python and infers types with a fork of pyright 1.1.188 [11]. It emits Datalog facts and evaluates leakage rules in Soufflé [12]. The analysis is two-call-site-sensitive and tracks data flow across user functions [2].

**Metamorphic testing.** When the correct output is unknown, metamorphic testing checks relations between outputs on related inputs [13]. Our relation is equality: behavior-identical programs should receive identical leakage verdicts.

**Motivating example.** Fig. 2 shows the effect. In the original, `X = scaler.fit_transform(X)` runs before `train_test_split`, and the detector correctly reports preprocessing leakage. The refactored version calls `X = _m2_fit_transform(scaler, X)`, where the helper simply returns `est.fit_transform(data)`. Under our assumptions the program computes the same values, yet the warning disappears. Adding `est: "StandardScaler"` to the helper's signature brings it back.

## III. Study Design

![Fig. 1](Paper_A_figures/fig1_funnel.png)

*Fig. 1. Notebook selection funnel (Section III-C). The side branch shows the RQ5 natural-helper path. 3,679 affected sites in 758 notebooks enter RQ1.*

![Fig. 2](Paper_A_figures/fig2_mechanism.png)

*Fig. 2. Mechanism, S vs. H vs. Ht, on a synthetic example. Fact generation names each call after the receiver's inferred type (`factgen.py:474-478`); preprocessing taint sources match class names (`main.dl:484-487`); data flow through the helper is type-free (`main.dl:838-853`). The rule predicts all 925 flips and 636 non-flips.*

### A. Versions

For each notebook we analyze three programs (Fig. 2).

**TABLE I. The three versions of each notebook**

| Version | Change | Example |
|---|---|---|
| S | none (original) | `Z = sc.fit_transform(X)` |
| H | each eligible call wrapped in a pure one-line helper | `Z = _m2_fit_transform_1(sc, X)` with `def _m2_fit_transform_1(est, data): return est.fit_transform(data)` |
| Ht | H plus string annotations, with names imported only under a never-true `TYPE_CHECKING` guard | `def _m2_fit_transform_1(est: '_M2_StandardScaler', data)` |

Ht annotation types come from the detector's own type output for S at each call site. An argument typed `Unknown` in S stays unannotated.

### B. Behavior preservation under explicit assumptions

A call is wrapped only if all of the following hold:

- it is a whole assignment value or expression statement at module scope;
- its receiver is a name or dotted attribute bound to a preprocessing constructor;
- it has one or two positional arguments, each a name, attribute or simple subscript (we assume evaluating them does not change the receiver, i.e., no side-effecting user-defined properties or `__getitem__`);
- the notebook uses no introspection (`globals`, `eval`, `inspect`, `__annotations__`, and similar);
- no name collides with the `_m2_` prefix.

Under these rules, the helper calls the same bound method with the same argument values. String annotations under the guard are never evaluated. Behavior is therefore preserved provided that:

1. argument evaluation does not mutate the receiver;
2. nothing observes stack depth or new module globals.

Names, attributes and simple subscripts make these assumptions plausible but do not guarantee them. In Python, a property or `__getitem__` can run arbitrary code.

An AST audit of all 962 notebooks checked the structure of the rewrite. H differs from S only by the helper block and call substitutions, with identical argument expressions. Ht differs from H only by annotations and guarded imports. The audit found 0 violations and detected all 6 planted defects. It verifies the transformation's structure, not runtime equivalence. H and Ht were not executed.

### C. Frame and eligibility

The frame is 7,039 Kaggle notebooks from Meta Kaggle Code [14] collected in an earlier study, analyzed as code only. After excluding pilot seeds and removing exact and near duplicates (token 5-gram Jaccard ≥ 0.8), 6,938 remain. A notebook is eligible when:

- it imports scikit-learn and calls `train_test_split`;
- it has at least one supported `fit`, `fit_transform` or `transform` call from `sklearn.preprocessing`, `.impute`, `.feature_selection` or `.decomposition`;
- the detector analyzes S without error.

In total, 962 notebooks are eligible (Fig. 1).

### D. Sites and verdicts

A site is a train/test call pair reported by the detector, matched across versions by exact line maps. A site is *affected* if a wrapped call lies on its data path in S's flow facts. A site's verdict is the normalized set of (leak type, verdict) tuples. A *flip* is a different set at a matched affected site. Unmatched sites are reported separately and never counted as flips.

### E. Execution and statistics

The detector ran unmodified in a network-isolated, read-only container, once per version. A seeded 10% subsample was run three times to check determinism. All analyses use estimates with 95% intervals and no hypothesis tests:

- site rates: notebook-cluster percentile bootstrap (2,000 resamples), with a dataset-cluster sensitivity analysis;
- notebook shares: Clopper-Pearson;
- prevalence: Wilson.

### F. Study sequence, evidential status and question mapping

P1, M1 and M2 were each preregistered before they ran, and their deviations were logged. M2x is a post hoc analysis that was not preregistered.

**TABLE II. Study sequence and evidential status**

| Study | Role | Status |
|---|---|---|
| P1 pilot | Execution-verified feasibility | Preregistered gate failed: 21/22 upstream detector tests after a permitted environment fix, 1 unresolved. Continued as a disclosed exploratory run. |
| M1 | Execution-verified replication with annotations | INCONCLUSIVE by preregistered rule (13 usable notebooks). Its hypothesis tests are reported as exploratory only. |
| M2 | S/H/Ht consistency at scale | Preregistered and frozen. Descriptive estimates with intervals; no hypothesis tests. |
| M2x | Mechanism, non-flips, rewrite audit, code assessment | Post hoc, not preregistered. Read-only on frozen M2 outputs. |

M2 reused P1's fixed detector image without further modification.

In P1 and M1, an execution oracle confirmed behavior equivalence on the compared outputs (fitted attributes within relative 1e-9; identical held-out predictions). It also established which verdict was correct, using row hashes recorded at each fit and predict call.

The manuscript's research questions map to the preregistered M2 questions as follows.

**TABLE III. Mapping of research questions to preregistered M2 questions**

| RQ | Source | Status |
|---|---|---|
| RQ1 | M2 Q1 (primary) | Preregistered |
| RQ2 | M2 Q2 | Preregistered |
| RQ3 | M2 Q3 (`Unknown` share), plus M2x rule tracing | Q3 preregistered; tracing post hoc |
| RQ4 | M2 §8 (reused P1/M1 oracle results), plus M2x code assessment | Exploratory; assessment post hoc |
| RQ5 | M2 Q4 and Q5, plus M2x helper-shape analysis | Q4/Q5 preregistered; shape analysis post hoc |

## IV. Results

The runs were clean:

- the detector analyzed 1,055 S versions and 2,004 rewritten versions without a single error;
- all 302 versions in the determinism subsample (103 notebooks) gave identical judgments across three runs;
- 13 train/test pairs appeared only in H (11 clean, 2 preprocessing-leaky). Their training line lies inside a helper body (Section IV-C), so they have no S counterpart. They are reported separately and never counted as flips.

### A. RQ1: Helper extraction silences a quarter of affected warnings

**TABLE IV. RQ1: verdict changes from S to H**

| Measure | Flips / total | Rate | 95% interval |
|---|---|---|---|
| Affected sites (758 notebook clusters) | 925 / 3,679 | 25.1% | 21.1–29.6% |
| Affected sites (209 dataset clusters) | 925 / 3,679 | 25.1% | 20.3–29.8% |
| Eligible notebooks with ≥ 1 flip | 233 / 962 | 24.2% | 21.5–27.1% |
| Notebooks with ≥ 1 matched affected site | 233 / 758 | 30.7% | 27.5–34.2% |

![Fig. 3](Paper_A_figures/fig3_outcomes.png)

*Fig. 3. Primary outcomes. (a) Verdicts at the 3,679 matched affected sites in S, H and Ht; the 13 unmatched H-only pairs are not shown. (b) Supporting evidence on warning correctness (RQ4, exploratory): agreement of a GPT-generated static-code assessment with S, with execution-verified counts from P1 and M1.*

Every flip removes a warning:

- 914 sites go from preprocessing-leaky to clean;
- 11 lose the preprocessing warning but keep an overlap warning;
- among matched affected sites, no S-clean site (n = 1,506) and no overlap-only site (n = 612) changes, so no matched site gains a warning.

Post hoc, 925 of the 1,561 sites with an S preprocessing warning flip (59.3%). The most frequent wrapped calls at flips are `StandardScaler.fit_transform` (734), `MinMaxScaler.fit_transform` (176) and `StandardScaler.fit` (97) (Fig. 3).

### B. RQ2: Annotations restore every lost warning

With string annotations (Ht), the verdict matches S at all 925 flips. That covers all 233 flip notebooks (Clopper-Pearson 98.4–100%) and all 3,679 affected sites. Restoration held at the 431 flips where the data argument stayed unannotated because S itself typed it `Unknown`. At every flip, a known estimator annotation was present. Restoration here means verdict agreement with S; RQ4 addresses correctness.

### C. RQ3: The detector names calls by inferred type and matches taint sources by class (exploratory)

The cause lies in three rules of the detector:

1. Fact generation records each method call as `<receiver's inferred type>.<method>` (`factgen.py:474-478`). Inside an unannotated helper, `scaler.fit_transform(X)` becomes `Unknown.fit_transform`.
2. Preprocessing taint sources are full-string class patterns such as `(...|StandardScaler|MinMaxScaler|RobustScaler)[.]fit_transform` (`main.dl:484-531`). `Unknown.fit_transform` matches none of them.
3. The overlap rule's data-overlap and duplicate-row facts do not depend on the preprocessing-estimator class names that our rewrite hides. Its duplicate-row sources are oversampler classes, which we never wrap. Its identification of training calls does use those class names (`main.dl:597-603`); this is what creates the H-only pairs, and no matched overlap-only site changed (Section IV-A). Parameter and return flow through user functions is also type-free (`main.dl:838-853`), so the data still flows; only the class name is lost.

We traced each S preprocessing warning to the taint-source invocations that produced it in the detector's provenance output. Rule: *a warning is lost exactly when all of its sources are wrapped and become `Unknown`.* This rule matches all 925 flips and all 636 non-flips. Four alternative explanations account for no flip:

- untracked parameter flow;
- position-based matching;
- the method alone (`transform` is never a source);
- pairing or line-map artifacts.

**Why 41% of warnings survived.** Each of the 636 non-flips keeps a source that the rewrite never touched:

- a pandas statistic such as `fillna(df.mean())`, which the rules accept regardless of type (74.1%);
- an estimator call left unwrapped under the behavior-preservation rules (22.3%);
- a class outside the four modules (4.6%);
- a call inside a user function (2.0%).

These categories overlap. The same rules also explain the 13 H-only sites: training calls are recognized by method name and excluded only for known preprocessing classes, so an `Unknown.fit` inside a helper is treated as model training.

The preregistered Q3 measure therefore did not discriminate: wrapper parameters were `Unknown` at 100% of affected H sites, flipped or not. The discriminating fact is whether every leak source loses its class name.

### D. RQ4: Supporting evidence on warning correctness (exploratory)

*Execution evidence.* In P1, at 3 of 3 helper flips on execution-verified leaky sites, the original warning was correct. In M1, it was correct at 9 of 9, and annotations restored all 9.

*GPT-generated static-code assessment.* A stratified, notebook-balanced sample was drawn with seed 20261205: 30 flip sites, 10 unflipped warning sites and 10 S-clean sites, one site per distinct notebook.

GPT assessed each item from code alone. It saw an excerpt and the full converted notebook; verdicts, strata and versions were sealed. The question was whether a data-dependent preprocessing step feeding the marked test input was fit on rows that include test rows. Stateless steps do not count, and vocabulary encoders count only when test rows add labels.

**TABLE V. RQ4: GPT-generated static-code assessment by stratum**

| Stratum | yes | no | cannot tell | Agreement with S (determinate) | 95% CI |
|---|---|---|---|---|---|
| Flips (S warns, H silent) | 30 | 0 | 0 | 30/30 | 88.4–100% |
| Unflipped S warnings | 10 | 0 | 0 | 10/10 | 69.2–100% |
| S-clean affected sites | 3 | 6 | 1 | 6/9 | 29.9–92.5% |

The labels are a GPT-generated static-code assessment. GPT performed the substantive review and a second-pass recheck, with no independent human validation (Section VI).

The intervals are conditional:

- on the sampled notebooks within each stratum, unweighted to sites;
- on the rater being correct.

This evidence supports, but does not establish, the correctness of the 925 lost warnings. Only 30 were assessed, and none of M2's own flips was executed.

The results concern preprocessing warnings, not every judgment at a site, and are static inspection, not execution. Two clean-stratum *no* labels are visualization-grid calls derived from training data, judged under the literal marked-call rule.

The three *yes* labels in the clean stratum are possible original false negatives. We report them as an observation, not an estimate.

### E. RQ5: The risky shape is rare in the wild; annotating natural helpers rarely matters

- **Unannotated helpers in general.** 135 of 4,132 scikit-learn notebooks (3.3%; Wilson 2.8–3.9%) already place preprocessing in user functions that receive data or estimators through unannotated parameters.
- **Where the estimator comes from.** In 143 of those 160 helpers, the estimator is built inside the helper, so its type stays visible. Only 9 helpers, in 9 notebooks (0.2% of scikit-learn notebooks), take the estimator itself as an unannotated parameter, the shape that H creates.
- **Annotating natural helpers.** Adding annotations changed 2 of 237 matched sites (0.8%) in 1 of 55 notebooks. That change traced to a pandas `.unique()` source, not to the helper's estimator, and by unverified code inspection it appears to have removed a false positive (the exact missing flow edge was not traced).

The mechanism of RQ3 predicts this: data annotations do not feed estimator taint rules.

## V. Discussion

**Silence is not safety.** At matched sites the detector's failure is one-directional: refactoring removed warnings and added none. A clean report after refactoring therefore carries less information than it appears to, and the user cannot tell. This matters because leakage detectors act as gates, and a notebook that “passes” is trusted.

**Implications for tool builders.**

- *Report uncertainty.* A leak-relevant call whose receiver type is unresolved should produce an explicit “could not analyze” notice rather than no finding.
- *Degrade gracefully.* When the class is unknown, taint rules can fall back to method names or known fit/transform protocols. The detector already does this for pandas statistics, which is why those warnings survived the rewrite.
- *Type across calls.* The data flow through helpers is already tracked; only the receiver's type is lost. Inferring parameter types from call sites would close the gap.
- *Separate training from preprocessing by more than class name.* An untyped `fit` is treated as model training, which created 13 spurious train/test pairs.
- *Test with consistency.* Our harness needs no labels, so detector authors can run it in continuous integration.

**Implications for users.** Annotating helper parameters that carry estimators restored every lost verdict in our data. It requires no detector modification, and string annotations under `TYPE_CHECKING` are not evaluated at run time. We did not measure runtime overhead. The same habit helps any type-dependent analyzer.

**Scope of the risk.** Our rewrite is one controlled way to hide a receiver's type. Real code can hide types in other ways that we did not measure: estimators returned from factories, stored in containers, loaded from disk, or typed as unions such as `StandardScaler | None`. The exact helper shape we created is rare in our frame (0.2% of scikit-learn notebooks). Our results therefore establish a fragility of type-dependent leakage detection, which helper extraction triggers reliably, rather than a miss rate in today's notebooks.

**Beyond this detector.** Any leakage detector that ties sources to library types inherits this dependency. The consistency harness transfers directly; deciding which version is right requires execution or review, which we provide only for this detector.

## VI. Threats to Validity

**Construct validity.**

- **Behavior preservation.** It rests on construction rules plus an AST audit, not on executing H and Ht. It assumes that evaluating names, attributes and simple subscripts does not mutate the receiver, which Python does not guarantee. Remaining differences are: evaluation order of an attribute lookup, one extra stack frame, and extra module globals. The rewriter wrapped calls inside module-level blocks too (61 of 2,364 wrapped calls). Under the same assumptions, behavior is preserved either way, but this is broader than “top-level” in a strict reading.
- **Detector inconsistency, warning correctness and restoration are distinct.** RQ1 and RQ2 measure inconsistency and verdict restoration without ground truth. RQ4 addresses correctness, for preprocessing warnings only.
- **Annotation forms differ.** M1 restored warnings with evaluated annotations, and M2 with string annotations under `TYPE_CHECKING`.

**Internal validity.**

- **Exploratory correctness evidence.** Execution evidence comes from P1 and M1, both of which missed their preregistered criteria and are reported as exploratory. That evidence covers 12 cases.
- **The static review is exploratory and post hoc.** One AI rater produced it, and that rater had also reviewed the study design. It was blind to verdicts and strata but not to the hypothesis. There is no human validation or inter-rater agreement, and the intervals exclude rater error.
- **Post hoc analyses.** The 59.3% preprocessing-site rate, the mechanism tracing and the review are post hoc, computed only from frozen, hashed M2 outputs.
- **Exclusions.** The frozen introspection rule also matched PyTorch's `model.eval()`, conservatively excluding 4 notebooks (1 from RQ1).
- **Logging.** There was one logged deviation, a bookkeeping script that changed no estimate.
- **Detector environment (G1).** In P1, the detector's upstream tests passed 21 of 22 after a permitted environment fix (added library dependencies); one test remained unresolved. M2 reused that fixed image unchanged. We have not established which detector rules the unresolved test exercises, so we cannot exclude environment effects on the rules traced in RQ3. **[Verify the test's scope.]**
- **Different statistical status across studies.** M1's hypothesis tests are exploratory, given its INCONCLUSIVE outcome. M2 reports only descriptive estimates with intervals. M2x analyses are post hoc.

**External validity.**

- **One detector, one version.** We studied one detector at one version (a7d038b with pyright 1.1.188). We could not run the implementation of Draoui et al. [9] as published: it depends on a retired LLM, an unpinned slicer and a dataset that was not available to us. Other detectors and newer type checkers may behave differently.
- **The notebooks.** Kaggle notebooks may differ from production pipelines. The rewrite shape is rare in the frame (Section IV-E).
- **The review sample.** It is one site per notebook and is not weighted to sites. The clean stratum (n = 10) supports no false-negative rate.

**Reliability.**

- **Determinism.** It was verified on a 10% subsample.
- **Frozen inputs.** Detector image digests, the frozen scripts and the result files are hashed.
- **Code production.** The analysis code was written and executed with AI assistance under logged, sandboxed rules (Section VIII).

## VII. Related Work

**Testing static analyzers with equivalent programs.**

- **Statfier** [6] generates semantic-preserving variants of seed programs drawn from analyzers' test suites and documentation, and reports inconsistencies; it found 79 bugs in five analyzers.
- **AnnaTester** [7] studied 246 annotation-induced issues in six Java analyzers and derived metamorphic relations that revealed 43 new faults.
- **TaintCC** [8] introduces Equivalence Modulo Taint: its variants preserve source-sink flows rather than full semantics, so a single taint analyzer can be tested without labels.

These works establish metamorphic consistency as an oracle for analyzers. Their subjects are general-purpose rule checkers and taint analyzers, exercised mostly with synthetic or test-suite seeds.

**Static detection of data leakage.**

- **Yang et al.** [2] introduced the detector we study and documented leakage across public notebooks.
- **Subotić et al.** [3] proposed a lightweight leakage analysis.
- **Drobnjaković et al.** [4] and **Urban et al.** [5] derived a sound abstract-interpretation analysis and evaluated it on 2,111 Kaggle notebooks.
- **Draoui et al.** [9] isolate provenance-aware slices with a Datalog analysis and pass them to structured LLM prompts to improve detection accuracy.
- **Draoui et al.** [10] study how leakage manifests in real-world notebooks. **[Full text not yet reviewed; confirm the scope.]**

These works build or characterize detection on fixed programs. Our study differs in design: a controlled consistency experiment that holds behavior fixed and varies only code organization and type information. It asks whether a verdict is stable, not whether it is accurate on a benchmark.

**Leakage in practice.** Kapoor and Narayanan document leakage-driven reproducibility failures across 17 fields [1].

**Our position.** We bring metamorphic consistency testing to ML data-leakage detection. This domain differs in three ways that shape the results:

1. Taint sources are library-specific and type-dependent, which creates the failure mode we characterize.
2. Errors are asymmetric and consequential: a lost correct warning means an overoptimistic model result accepted as sound.
3. The subjects are thousands of real notebooks, not curated seeds.

Beyond detecting inconsistency, we explain every flip at the rule level, provide a mitigation that restored every lost verdict, and report exploratory correctness evidence.

**Search scope.** Our priority claim rests on targeted web searches (November–December 2026) for leakage detectors and for testing static analyzers with equivalent programs, including work citing Yang et al. [2]. The searches were not a systematic review.

## VIII. Conclusion

Moving a preprocessing call into a one-line helper is among the most ordinary refactorings in data science code. Across 962 Kaggle notebooks, it made a published leakage detector drop a preprocessing-leakage warning at a quarter of matched affected sites, and no matched site gained one. The cause is precise: the detector's taint sources need the estimator's resolved class name, and an unannotated helper parameter erases it. Type annotations restored every lost verdict without modifying the detector. Exploratory execution evidence and a GPT-generated code assessment support the correctness of the lost warnings in the cases examined.

Leakage detectors should treat unresolved types as uncertainty, not safety. Their users should annotate helpers that carry estimators. Behavior-preserving rewrites give tool builders a label-free test for the stability that users assume.

**Data availability.** We plan to release an anonymized replication package with the submission **[link to be added once the package exists]**. Its planned contents:

- the preregistrations for P1, M1 and M2, with freeze hashes and deviation logs;
- the detector commit, container digest and copied rules;
- the rewrite, audit and scoring code;
- per-site results with SHA-256 manifests;
- the mechanism-tracing tables;
- the adjudication protocol, packet, sealed key, labels and provenance statement;
- Kaggle notebook identifiers.

No datasets are redistributed.

**Use of generative AI.** Generative AI tools were used under the authors' direction:

- **Claude (Anthropic).** Used for: drafting study designs and preregistrations, and drafting all manuscript sections. Extent: substantial drafting; the authors revised the text.
- **Claude Code (Anthropic).** Used for: implementing and executing all pipelines and analyses behind Sections III–IV, under logged, sandboxed rules. Extent: all code and runs.
- **ChatGPT (OpenAI).** Used for: reviewing the designs and manuscript, numerically cross-checking the M2 counts, and producing the 50 code-assessment labels in Section IV-D. Extent: all RQ4 assessment labels.

The authors made all scientific decisions and take full responsibility for the content. No AI-produced label or analysis is presented as human judgment.

## References

[1] S. Kapoor and A. Narayanan, “Leakage and the reproducibility crisis in machine-learning-based science,” *Patterns*, vol. 4, no. 9, p. 100804, 2023. [Online]. Available: <https://doi.org/10.1016/j.patter.2023.100804>

[2] C. Yang, R. A. Brower-Sinning, G. A. Lewis, and C. Kästner, “Data leakage in notebooks: Static detection and better processes,” in *Proc. ASE*, 2022. [Online]. Available: <https://doi.org/10.1145/3551349.3556918>

[3] P. Subotić, U. Bojanić, and M. Stojić, “Statically detecting data leakages in data science code,” in *Proc. SOAP*, 2022. [Online]. Available: <https://doi.org/10.1145/3520313.3534657>

[4] F. Drobnjaković, P. Subotić, and C. Urban, “An abstract interpretation-based data leakage static analysis,” in *Proc. TASE*, ser. LNCS, 2024. [Online]. Available: <https://doi.org/10.1007/978-3-031-64626-3_7>

[5] C. Urban, P. Subotić, and F. Drobnjaković, “Static analysis by abstract interpretation against data leakage in machine learning,” *Science of Computer Programming*, vol. 246, p. 103338, 2025. [Online]. Available: <https://doi.org/10.1016/j.scico.2025.103338>

[6] H. Zhang, Y. Pei, J. Chen, and S. H. Tan, “Statfier: Automated testing of static analyzers via semantic-preserving program transformations,” in *Proc. ESEC/FSE*, 2023, pp. 237–249. [Online]. Available: <https://doi.org/10.1145/3611643.3616272>

[7] H. Zhang, Y. Pei, S. Liang, and S. H. Tan, “Understanding and detecting annotation-induced faults of static analyzers,” *Proc. ACM Softw. Eng.*, vol. 1, no. FSE, 2024, art. 33. [Online]. Available: <https://doi.org/10.1145/3643759>

[8] M. Christakis, A. Isychev, S. Pilz, F. Tesarek, and V. Wüstholz, “Testing static taint analyzers with equivalence modulo taint,” *Proc. ACM Softw. Eng. (ISSTA)*, pp. 3201–3222, 2026. [Online]. Available: <https://doi.org/10.1145/3832231>

[9] T. Draoui, M. W. Mkaouer, and C. Newman, “Improving data leakage detection in machine learning notebooks through static slicing and structured LLM prompts,” *Proc. ACM Softw. Eng. (FSE)*, 2026. [Online]. Available: <https://doi.org/10.1145/3808199>

[10] T. Draoui *et al.*, “Understanding how data leakage manifests in real-world machine learning notebooks,” *Information and Software Technology*, vol. 200, p. 108336, 2026. [Online]. Available: <https://doi.org/10.1016/j.infsof.2026.108336>

[11] Microsoft, “Pyright static type checker, version 1.1.188,” <https://github.com/microsoft/pyright>, fork used by [2].

[12] H. Jordan, B. Scholz, and P. Subotić, “Soufflé: On synthesis of program analyzers,” in *Proc. CAV*, ser. LNCS, vol. 9780, 2016, pp. 422–430. [Online]. Available: <https://doi.org/10.1007/978-3-319-41540-6_23>

[13] T. Y. Chen, F.-C. Kuo, H. Liu, P.-L. Poon, D. Towey, T. H. Tse, and Z. Q. Zhou, “Metamorphic testing: A review of challenges and opportunities,” *ACM Comput. Surv.*, vol. 51, no. 1, 2018, art. 4. [Online]. Available: <https://doi.org/10.1145/3143561>

[14] Kaggle, “Meta Kaggle code (dataset),” <https://kaggle.com/datasets/kaggle/meta-kaggle-code>.

---

## Internal review notes (remove before submission)

**Status.** This draft is not the submission. The notes below are copied from the manuscript's working notes (“Items for your personal verification” and the References status column), with items found during production added and marked *[production]*. Every box below is open unless it is marked done in the manuscript itself.

### A. Reference verification status (from the manuscript's References table)

| # | Reference | Status |
|---|---|---|
| 1 | Kapoor, Narayanan, Patterns 2023 | Checked |
| 2 | Yang et al., ASE 2022 | Checked |
| 3 | Subotić et al., SOAP 2022 | Checked |
| 4 | Drobnjaković et al., TASE 2024 | Checked |
| 5 | Urban et al., SCP 246:103338, 2025 | Checked once; **needs a second check** |
| 6 | Zhang et al., Statfier, ESEC/FSE 2023 | Checked |
| 7 | Zhang et al., AnnaTester, PACMSE 1(FSE) 2024 | Checked |
| 8 | Christakis et al., EMT, ISSTA 2026 | Checked; authors and title re-checked |
| 9 | Draoui, Mkaouer, Newman, FSE 2026 | Checked |
| 10 | Draoui et al., IST 200:108336, 2026 | Checked once; **full author list not confirmed** (BibTeX uses “and others”) |
| 11 | Pyright 1.1.188 | Source |
| 12 | Jordan et al., Soufflé, CAV 2016 | Checked |
| 13 | Chen et al., Metamorphic Testing review, CSUR 2018 | Checked |
| 14 | Kaggle, Meta Kaggle Code (dataset) | Source: **confirm the URL and license** |

### B. Items for the researcher's personal verification (open, from the manuscript)

**Claims to confirm in the source and records**

- [ ] Rule locations cited in RQ3 and Fig. 2: `factgen.py:474-478`, `main.dl:484-531`, `main.dl:838-853`. Open `m2x/detector_src/src/` and check that the quoted lines say what the paper says. *[production] Preliminary check: all line numbers correct; see SOURCE_CHECK.md. This does not close the item.*
- [ ] “Predicts all 925 flips and all 636 non-flips”: check `m2x/out/ab_summary.json`.
- [ ] The 13 H-only sites are explained by `Unknown.fit` being treated as training (`main.dl:568-570`, `597-603`).
- [ ] RQ5's single natural-helper flip “reads as a false positive”: this is a preliminary reading only. Read notebook 126335942 yourself or soften the wording.
- [ ] M1 used evaluated annotations and M2 used string annotations (M2X §8).
- [ ] Every number in the Abstract and RQ1–RQ5 against `M2_RESULTS.md`, `M2X_EXPLORATORY.md` and the scorer output.

**Novelty and positioning**

- [ ] The “first metamorphic consistency study of an ML data-leakage detector” claim. Run a focused search for 2025–2026 work, including LeakCheck and anything citing Yang et al. 2022.
- [ ] The TaintCC/EMT description against the paper itself, and whether it covers Python ML code.

**Bibliography**

- [ ] Re-check [5], [8] and [10], which were checked only once. For [10], add the full author list and read the full text to confirm how Section VII describes it.
- [ ] Confirm the Meta Kaggle Code URL and license for [14].
- [ ] Confirm that the implementation of Draoui et al. [9] is the “LeakCheck” examined in check 4.

**Venue and ethics**

- [ ] Which upstream test was unresolved in G1 (`test_applymap`), and whether it bears on preprocessing taint rules. Section VI marks this “[Verify the test's scope]”. *[production] Records (`pilot_p1/P1_RESULT.md`) say the test is `test_preprocessing.py::test_applymap`; it expects a preprocessing leak in an input whose label is built from a full-data `.mean()`; cause not diagnosed. Whether it touches the pandas-statistic taint rules was not established.*
- [ ] The search-scope sentence in Section VII matches the searches actually done.
- [ ] Authorship and affiliation.
- [ ] The AI-use statement matches what happened. *[production] Figures, the LaTeX conversion and the replication-package assembly were also done by Claude Code; the statement does not mention this yet.*

**Artifact**

- [ ] Licenses: detector MIT; Meta Kaggle Code terms; whether the notebook snippets in figures and the package may be redistributed or only referenced by ID. *[production] Fig. 2 now uses a synthetic example; the package ships notebook IDs only; see LICENSES.md.*
- [ ] Anonymize the package: remove names, emails, local paths and token files (`m1/.kaggle/` must never be included). *[production] Done on an exported copy; final search hit count is reported in BLOCKERS.md. Researcher review still needed.*

### C. Open items found during production

- [ ] *[production]* Overlap-rule wording in IV-C was qualified: the overlap rule's training-call identification uses class names (`main.dl:597-603`). Confirm the new wording (TEXT_CHANGES.md #C5).
- [ ] *[production]* Page count not measured: no LaTeX on the production machine. Compile on Overleaf and apply the cut order in the working notes if over 10+2 pages.
- [ ] *[production]* Figure fonts (Times, Courier, Symbol) are referenced, not embedded. Check the compiled PDF with the venue's checker; re-render before camera-ready if required.
- [ ] *[production]* Data availability: the anonymized package exists locally (`production/replication_package/`) and is not uploaded. An anonymous mirror link is needed.
- [ ] *[production]* The Data-availability list in the Conclusion promises the adjudication “packet”. Under the no-notebook-code rule the package ships `PACKET_STRUCTURE.md` (item IDs and marked lines, no code) instead of `PACKET.md`. The P1/M1 seed rewrite specs (`tools/variant_specs.py`) are also withheld; the M2 rewrite code is shipped. Decide whether to reword the list (not changed in production).
- [ ] *[production]* The package ships identifier-level facts derived from notebooks (variable and function names, line numbers, assessment reasons). Decide whether that is acceptable (LICENSES.md, item 4).
