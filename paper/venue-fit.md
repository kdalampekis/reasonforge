# Publication judgment · 13 December 2026

**Pursue a specialist empirical XAI paper. Hold a general ML journal submission.** The defensible result concerns the probability that an already known prediction flip preserves source identity after matching edit count. The effect is large and auditable on a deliberately small domain. That suffices for a focused discussion about how explanation policies should be compared. Priority, broader search superiority and operational impact remain unestablished.

## What would a reviewer learn beyond related work?

| Published comparison | What carries over | What the present paper measures separately |
|---|---|---|
| [Ignatiev, Narodytska and Marques-Silva, NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/7392ea4ca76ad2fb4c9c3b6a5c6e31e3-Abstract.html) and [contrastive and abductive explanations](https://alexeyignatiev.github.io/assets/pdf/inams-kr21-ea.pdf) | Established dualities make minimal prediction-changing sets familiar. | We ask about the fraction of such edits that pass a distinct source test. The subset criterion and its enumeration are established tools. |
| [Pawelczyk et al., AISTATS 2022](https://proceedings.mlr.press/v151/pawelczyk22a.html) and [Zhu et al., ICML 2021](https://proceedings.mlr.press/v139/zhu21a.html) | Counterfactual and adversarial methods can target similar changes. Sparsity and magnitude are distinct constraints. | The within-anchor control resamples a successful prediction flip at exactly the realized edit count. No comparative claim about these optimizers follows. |
| [Olivier and Raj, ICML 2023](https://proceedings.mlr.press/v202/olivier23a.html) | Perturbation availability matters beyond a binary robustness indicator. | We know the finite local family and measure semantic yield inside it. The paper does not estimate the cost of finding perturbations in high dimensions. |
| [Morris et al., Findings of EMNLP 2020](https://aclanthology.org/2020.findings-emnlp.341/) | Stronger meaning constraints can overturn estimates of attack success. | Here validity is exactly checkable by construction. This removes perception uncertainty at the cost of realism. The speech probe lacks the human evidence needed to bridge that gap. |
| [Qiu, Kuang and Goel, ICML 2024](https://proceedings.mlr.press/v235/qiu24e.html) | Boolean nuisance tasks permit controlled study of learned shortcuts. | The question concerns selection among post-training flips. No training-dynamics or representation mechanism is inferred. |

The potentially useful insight is that controlling for edit count leaves a measurable difference even when a competing policy can nominate every minimal witness. The identity in §6 is elementary mixture accounting. A reviewer could reasonably view the magnitude as specific to a task where many fields are immutable and nuisance coordinates are cheap to alter. This targeted comparison with published work cannot establish the absence of an identical study elsewhere.

## Venue decision

**Preferred audience.** The [IJCAI 2026 XAI workshop call](https://sites.google.com/view/xai-workshop-ijcai-2026/call-for-papers) is a concrete precedent for computational evaluation of explanations and a seven-page long paper plus references. A comparable future specialist call is the best fit. The cited edition is a precedent only. No open submission window or archival status is assumed. The relevant audience designs or evaluates formal explanation methods. For a seven-page limit, keep Tables 1–5, Figure 1 and the external evidence in the main text. Move Table 6 with its worked example to the supplement if needed. Reflow using the selected call's required template and check its anonymity and prior-publication rules.

**Conditional alternative.** [TMLR acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html) and [reviewer guidance](https://www.jmlr.org/tmlr/reviewer-guide.html) ask whether evidence supports the claims and whether the findings interest readers. The first criterion is defensible for the conditional contrast. The second is less secure. A reader may already expect extensions of flips to disturb source identity. The comparison offers a concrete magnitude and a control design, but only one fixed semantic geometry. The external probes do not resolve this concern. This is a judgment about fit, not a venue requirement for multiple datasets or a prediction of rejection.

**Before any submission.** The current anonymous PDF is venue-neutral. [TMLR author instructions](https://www.jmlr.org/tmlr/author-guide.html) require the official LaTeX format and double-blind preparation. Human authors must verify references, numbers, disclosures, authorship, ethical obligations and applicable AI-use rules. See the [editorial policy](https://www.jmlr.org/tmlr/editorial-policies.html). Drafting and verification code used AI assistance. Numerical evidence comes from executable replay and the archived results. This package has no independent laboratory sign-off. External distribution of the package, model weights or manuscript requires a separate release decision.

## Likely objections and disposition

* **The control depends on the proposed policy.** Correct. The estimand is explicitly conditional on its size law. Every minimum is reachable, including the actual chosen mask. No post-validation overlap exclusion or retry is allowed. A different length law or a search that pays for queries may rank policies differently.
* **The filter may just favor nuisance coordinates.** That is a plausible explanation. Conditioning on edit count preserves coordinate, margin and composition differences. No separate causal effect of the proof is identified.
* **The apparent sample size is inflated.** Twenty paired seeds determine inference per architecture. All share the split. The sign reference is conditional, and the bootstrap cannot capture between-task uncertainty.
* **The external tie makes the result irrelevant.** The receipt support contained no competing invalid nonempty errors. All rules succeeded whenever success was possible. That limits real-world conclusions while leaving the synthetic contrast intact.

If a venue demands a novel algorithm or equal-compute real-world wins, decline that framing. The present recommendation involves no new experiments or submission.
