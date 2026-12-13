# Experiment ledger after transfer and robustness studies

The [original specification](architecture.md) remains authoritative. **Development** means the stated development comparison was executed. **Partial** means the listed subset ran. **Tool only** means infrastructure exists without the proposed comparison. **Pending** means no such experiment was claimed. None of these statuses closes a research family or represents a sealed test.

The execution and validation columns describe the scope of the listed evidence as of 2026-12-12. Tool checks cover the executed subset only. Tool-only entries have interface tests without a research comparison. Pending entries have no claimed implementation of that experiment. [Current report](../results/interaction/report.md) and [replay procedure](interaction-reproduction.md) cover the latest additions.

|ID|Implementation|Execution|Validation|Evidence and remaining work|
|---|---|---|---|---|
|A1|Subset|Partial|Scoped checks|Exact hand-built triple and learned composites. No spontaneous pure three-pixel reproduction established.|
|A2|Subset|Partial|Scoped checks|Blind R0, matched-size random masks and oracle checks on D1. D2 margins are known.|
|A3|Subset|Partial|Scoped checks|Uniform border background. RGB importer and metadata split passed fixture tests. Y6 adds real RGB border interventions.|
|A4|Subset|Partial|Scoped checks|Redundant and XOR training, overlap and paired dependence. Additional three-bit mixed differences and cross-layer ablations executed.|
|A5|Subset|Partial|Scoped checks|Unplanted handwriting and Fashion translation screens, 25-point dyadic grids. Y6 adds Waterbirds group analysis. Natural shortcut claims remain unconfirmed.|
|A6|Subset|Partial|Scoped checks|Finite, SMT and occlusion comparisons. Matched occlusion regions and blind acquisition also evaluated. Broader portfolio pending.|
|B1|Pending|None|None|Multimodal diagnosis.|
|B2|Implemented|Development|Scoped checks|Marker, nuisance and constant controls.|
|B3|Pending|None|None|Matched diagnosis yield by correctness.|
|B4|Tool only|No comparison|Interface tests|Fabricated-claim rejection tested. No agent benefit evaluation.|
|B5|Subset|Partial|Scoped checks|Read-only summary retrieval, paired sequential mock comparison and Y5 local model summaries on five seeds.|
|B6|Subset|Partial|Scoped checks|Mock generalist and specialist policies compared. Y5 adds role prompts and menu reversal.|
|C1|Implemented|Development|Scoped checks|Same-source transplants with replay and oracle checks.|
|C2|Implemented|Development|Scoped checks|Mutable-literal reversal and paired endpoints.|
|C3|Subset|Partial|Scoped checks|Finite constraint searches. Solver versus random yield study pending.|
|C4|Pending|None|None|Generative editing.|
|C5|Subset|Partial|Scoped checks|Size and source controls, common search evidence. Blind search and privileged feasibility ablation executed under X1.|
|C6|Implemented|Development|Scoped checks|D0 saturation and F2 1–500 sweep.|
|D1|Implemented|Development|Scoped checks|Witness training, continuation and random controls.|
|D2|Implemented|Development|Scoped checks|Targeted edits and random controls including image comparisons.|
|D3|Subset|Partial|Scoped checks|Gradient and hybrid penalties. Full oracle/random mask grid pending.|
|D4|Implemented|Development|Scoped checks|Matched ordinary and verified training with and without consistency plus region means and worst cases.|
|D5|Implemented|Development|Scoped checks|Normalized representation contrast and supervised pair control.|
|D6|Subset|Partial|Scoped checks|Last-margin influence and actual upweighting vs random. Removal study pending.|
|D7|Implemented|Development|Scoped checks|Head, partial, early, staged and full gradients.|
|D8|Subset|Partial|Scoped checks|Bounded head integer repair, CEGIS, symbolic projection. Affine infeasibility at all caps and expanded witnesses replayed. X3 certifies minima in a two-feature library. Further soft optimization pending.|
|D9|Subset|Partial|Scoped checks|Input disconnection and group DRO. Learned bottlenecks pending.|
|D10|Subset|Partial|Scoped checks|Hybrid ablations, coefficient sweeps. Mock component-menu training executed. Open-ended design pending.|
|E1|Implemented|Development|Scoped checks|Original literal rechecks on finite repair campaigns.|
|E2|Subset|Partial|Scoped checks|Direct independence tools and synthetic nuisance pairs. D4 protected and proxy interventions checked on synthetic admissions.|
|E3|Implemented|Development|Scoped checks|Rule synthesis, conflict checks, exact local alignment, invariant head feasibility.|
|E4|Subset|Partial|Scoped checks|Greedy re-extraction, migration and retained rules. More deletion orders needed.|
|E5|Implemented|Development|Scoped checks|Local, finite and full-domain comparisons with explicit verifier boundaries.|
|F1|Subset|Partial|Scoped checks|Equal updates for iterative repair, variable pool sizes.|
|F2|Implemented|Development|Scoped checks|Paired residual dependence and one-code ablations. Saturation limits migration inference.|
|F3|Subset|Partial|Scoped checks|Three round traces, no long campaign.|
|F4|Pending|None|None|Plateau policies.|
|F5|Implemented|Development|Scoped checks|C/I partitions, anchors and newly failing source audit.|
|F6|Pending|None|None|Learned selection.|
|G1|Subset|Partial|Scoped checks|D0 linear, tree, forest and MLP. D2 MLP and CNN, new D1 CNN and D4 MLP.|
|G2|Subset|Partial|Scoped checks|Synthetic to MNIST and Fashion-MNIST. Local transfer completed, Y6 adds D3 RGB training from scratch. RGB transfer pending.|
|G3|Subset|Partial|Scoped checks|Binary and ten-class runs, no task-matched sweep across class counts.|
|G4|Implemented|Development|Scoped checks|Same dyadic reasons on binary and real unit boxes.|
|G5|Subset|Partial|Scoped checks|D1 CNN, D4 MLP and learned circuits executed with scoped checks. No public tabular runs.|
|G6|Pending|None|None|Transformers.|
|H1|Pending|None|None|Agent hypothesis novelty.|
|H2|Tool only|No comparison|Interface tests|Allowlisted proposals only. Novel agent code not enabled.|
|H3|Pending|None|None|Adaptive experiment ordering.|
|H4|Pending|None|None|Strategy transfer.|
|H5|Subset|Partial|Scoped checks|Mock invalid claims, timeout, conflicts and tamper tests. Y5 adds menu sensitivity. No noisy-label campaign.|
|H6|Subset|Partial|Scoped checks|20 one-round mock campaigns and 15 adaptive-budget offline campaigns. Y5 adds 30 bounded episodes. Open-ended autonomy pending.|

Evidence is distributed across [P2](../results/pilot/report.md), [P3](../results/p3/report.md) and [the follow-up](../results/next/report.md). Remaining P3 variants stay open. P4 is offline infrastructure. P5–P7 have no release or autonomy claim.

## Additional experiments

These IDs extend the original 51. [Measurements and limitations](../results/discovery/report.md) apply throughout.

|ID|Implementation|Execution|Validation and limits|
|---|---|---|---|
|X1|Blind contrast and feasibility filter|Five seeds, three conditions, two query budgets|Witness labels and finite reasons replayed. Parity shift saturated.|
|X2|Gradient and region coverage audit|Ten prior CNN parents|Double-precision reductions recomputed. No causal identification.|
|X3|Layer diagnostics, collision, margins, additions|Five D0 parents, 25 gradient trials|Exact branch and bound certificates replayed for restricted problems.|
|X4|Gate differences, Shapley, derivatives, patching|1,280 coalitions, 15 trained models|All ablations replayed via activation masking. Restricted eight-gate game.|
|X5|Transfer and local RGB import|40 native classifiers before Y6|Replayed grids, import fixture only.|
|X6|Adaptive JSON provider bridge|15 local baseline campaigns|SQLite and checkpoint checks, live arms disabled until Y5.|
|PR1|Threshold search|15 target and prior pairs|Exact probability replay, greedy logical reference.|
|PR2|SAT, SMT, right-linear SDD and PSDD|Five targets|Class countermodels excluded, weighted mass checked.|
|PR3|Joint risk ranking|Eight regions per parent over three priors|Independent Boolean labels, overlapping supports.|
|PR4|Maximum-mass counterexamples|15 comparisons|Random and SMT tied witness mass throughout.|
|PR5|Active circuit-guided acquisition|Five seeds and eight control conditions|Four-label budgets, post-inspection controls.|
|PR6|Distribution sensitivity|Three specified priors|Full finite sums. Real priors unknown.|
|PR7|Weighted invariant table repair|Count and mass variants|Exact on repair fibers, negative shifted utility.|
|PR8|Discriminative arithmetic classifier|D0 and D4|Normalized joint test and checkpoint replay.|
|PR9|PSDD parameter repair|Ten learned constrained models|Positive tilting, exact support equality.|
|PR10|Neural and circuit comparison|Ten paired tasks|Shared development rows, unmatched training histories.|
|PR11|Hybrid circuit with frozen neural feature|Ten paired tasks|Replay on development inputs, no end-to-end joint learning.|
|PR12|Deterministic logical and probability selectors|Paired PR5 trials|Y5 adds model-selected tools on separate tasks. Direct PR5 LLM replication pending.|

## Integrated comparisons, 12 December 2026

These six studies extend the 51 original families, X1–X6 and PR1–PR12. Earlier rows retain their historical scope.

|ID|Implementation|Execution|Validation and limits|
|---|---|---|---|
|Y1|Six discovery signals|340 paired fits|Replayed witnesses and reachable ceiling. Shared exhaustive enumeration.|
|Y2|Conditional envelopes and minimax training|Five parents, 30 fits, 25 small circuit audits|Finite prior family and oracle labels.|
|Y3|Information, head feasibility and added bits|Three layers per D0 parent|Independent connectivity check. Eight-bit library only.|
|Y4|Generative, discriminative and neural hybrids|100 model-task-seed evaluations|Finite missing-input replay. Positive support, no scale guarantee.|
|Y5|Constrained local model bridge|30 episodes, 90 training branches, 15 menu reversals|One model. Menu reversal removes discovery advantage.|
|Y6|RGB border probes and sampling|15 parents, 30 continuations, 25 balancing fits|Training pools only. Tiny minority group and privileged oracle.|

## Discovery and robustness, 12 December 2026

Four new study families extend the existing 75. The stronger-provider comparison is pending within Z4.

|ID|Implementation|Execution|Validation and limits|
|---|---|---|---|
|Z1|Group-blind vision diagnosis, finite masks, proxy risks and repairs|15 CNNs, 918,320 intervention decisions, 60 additional Waterbirds fits|Checked stored mask lattices, sampled reconstruction and development predictions. Real background causality unresolved.|
|Z2|Reason intersection and minimality controls|Archived and deeper parents, 160 anchors, 26 rankings per anchor|Replayed 14 historical hits and 17 deeper hits. Same Boolean domain.|
|Z3|Bayesian priors, shifted reliability, minimax and preservation|Five deeper parents, 30 fitted branches, four evaluation distributions|Exact finite reliability, empirical optimization and preservation.|
|Z4|Presentation stress and bounded provider bridge|75 local episodes, 225 candidate fits and 225 Qwen calls|Ledger and action replay. Paid adapter tested offline only.|

### Follow-ups within the same 79 families

[Depth study](../results/depth/report.md) extends Z1 with blind operator selection, mask interactions, posterior diagnosis and readout repair. Z2 now includes all minimal supports, weighted and sparse controls, prioritization and matched objectives. Z3 includes the full 160-anchor census, stricter support requirement and controlled architecture comparison. Z4 includes 130 additional local episodes with a factorial presentation design and a disabled two-stage provider proposal. Earlier outcomes and pending scope remain in place.

### Mechanism follow-up, unchanged scope

Z2 now includes 20 fresh paired seeds and 317 matched witness pairs, with separate discovery, set repair and single-example comparisons. Z3 includes margin and offset ablations and exact feasibility obstructions for the original 33 failures. Z4 records the historical repeat-policy comparison only. Z1 results are unchanged. [Results](../results/mechanism/report.md).

Decision 042 extends Z2 and Z3 with one prospective selection experiment. All 79 families remain. The learned selector predicted individual value but failed the joint repair criterion on 20 paired transfer seeds. [Study](../results/utility/report.md) · [Protocol](decisions/042-prospective.md).

[Decision 043](decisions/043-conditional-utility.md) preregisters a mechanism study and contingent prediction test within Z2 and Z3. Stage A ran on 24 development parents with all 216 authorized fits. Three of 12 paired seeds met the late-interaction condition, below four required. Projection never activated. [Stop decision](../results/interaction/report.md). The owner [closed Decision 043 after Stage A](decisions/043-closure.md). Stages B and C remain unauthorized. All 79 families remain. See the [scientific synthesis and claims audit](scientific-synthesis.md) for scope, limitations and open questions.
