# GRAIN: Individual Language Texture Analysis

[Optional Rust CPU engine: install, replay and paired benchmarks](docs/GRAIN_NATIVE_ENGINE.md) · `python -m grain_core.native`

[Measurement: group reference, individual change, power and sampling](docs/GRAIN_MEASUREMENT_POWER.md) · `grain_core.measurement`

**Group-Referenced Analysis of Individual Natural-Language Expression**

**English** | [日本語](README.ja.md) | [简体中文](README.zh.md)

**Start here: [GRAIN user manual](docs/GRAIN_USER_MANUAL.md).** Build an instrument from text, score new authors against an independent reference, follow an interaction, and interpret the result. Includes an offline worked study and instructions for your own corpus.

Optional instrument: [frozen liquid trajectories on the native GRAIN node map](docs/GRAIN_LIQUID_TOOL.md) · [Riccati-Möbius flows & dynamic trajectory bounds](docs/GRAIN_RICCATI_AND_INTERPERSONAL_UPDATE.md) · [2026-11 notes](docs/RELEASE_NOTES_202611_LIQUID_RICCATI.md) · [Supplement V2](docs/paper/GRAIN_LIQUID_RICCATI_SUPPLEMENT_EN_V2.md).

Optional analysis tools: [addressed correction uptake and the two-view incremental-information audit](docs/GRAIN_EVENT_AND_VIEW_INCREMENT.md). Neither changes the frozen factor scores.

[Current toolchain and offline checks](docs/GRAIN_CURRENT_TOOLCHAIN.md): native and liquid scoring, [streaming evidence panels](docs/GRAIN_EVIDENCE_PANEL.md), [open-stream operators](docs/GRAIN_OPEN_STREAM_OPERATORS_G1_G6.md), and [calibrated response profiles](docs/GRAIN_RESPONSE_PROFILE.md). Use the evidence panel for participation, actual choices and collection coverage; use the response profile for a predefined behavior and its opportunities.

GRAIN is a foundational analysis method for text-based measurement research.
It treats a person's natural-language events as local grains observed at
multiple resolutions, then studies their reproducible distribution,
orientation, conditional response, and path structure relative to an explicit
reference population. Their organized multiscale pattern is the person's
**language texture**. GRAIN is not a scale and does not require the current
corpora to become one. Future text-based assessments may be constructed on
this foundation only after their own construct, population, validity, and use
evidence is supplied.

The earlier watermelon/rind metaphor remains part of the method's development
history: topic and situation are not packaging to strip away, because
condition selection and condition-specific response can carry person-relevant
information. The current GRAIN name generalizes that insight beyond one
slicing metaphor. See the [binding naming and compatibility policy](docs/GRAIN_NAMING_MIGRATION.md).
The public migration is recorded in the [v1.1.0 release notes](docs/RELEASE_NOTES_V110.md).
The tag-gate correction is recorded in [v1.1.1](docs/RELEASE_NOTES_V111.md).

## 2026-11 Update: Liquid Trajectories, Riccati-Möbius Flows & Supplement V2

Recent additive updates promote frozen continuous-time trajectory tools (`grain_core.liquid_*`),
exact Riccati-Möbius flows & dynamic trajectory bounds (`grain_core.riccati_mobius`), runnable
practitioner manuals, machine-checked Lean 4 correspondence, and trilingual Supplement V2:

- **Exact ZOH Möbius flow & episodic duality** ([manual](docs/GRAIN_RICCATI_AND_INTERPERSONAL_UPDATE.md)):
  `ConstrainedRiccatiCell` enforces strict `[-B, B]` confinement, `dt = 0` identity preservation,
  time-subdivision semigroup consistency (`1.73e-18`–`2.52e-18` 2x subdivision error vs. `30.68%`
  in `ncps LTCCell` on 108 real trajectories), and $O(\log T)$ parallel prefix scan agreement
  (`1.388e-17`). `DualPathwayRiccatiObserver` restores opening-event sensitivity over idle gaps
  (`wall_first_at_end_median = 2.710e-4` vs. `0.0`).
- **Dynamic set inversion & contrast stacking**: `estimate_cross_view_lag1_rates`,
  `solve_axis_trajectory_lp`, and `stack_transition_contrasts` shrink shared-trajectory polytopes
  when common/private rates separate (`4.949 -> 0.1070`, `0.0216x`) while honoring the equal-rate
  non-identifiability counterexample (`3.8343`) and returning `None` on conformal infeasibility.
- **Trilingual Supplement V2, formal verification & cohort boundaries**:
  [`Supplement V2 (EN)`](docs/paper/GRAIN_LIQUID_RICCATI_SUPPLEMENT_EN_V2.md)
  ([`中文`](docs/paper/GRAIN_LIQUID_RICCATI_SUPPLEMENT_ZH_V2.md) ·
  [`日本語`](docs/paper/GRAIN_LIQUID_RICCATI_SUPPLEMENT_JA_V2.md) ·
  [Provenance](docs/paper/GRAIN_LIQUID_RICCATI_EVIDENCE_PROVENANCE.md) ·
  [Release notes](docs/RELEASE_NOTES_202611_LIQUID_RICCATI.md) ·
  [Guardrails G13–G16](docs/AI_ANALYST_GUIDE.md)) indexes `58` Lean 4 theorems (`0` `sorryAx` in
  companion `project-persona`) and bounded evaluations across four disjoint public cohorts
  (`RealPersonaChat` mixed post-dialogue ratings, cross-panel `B_full22` pooled `R²=+0.3388` / `ΔR²=+0.1306` / cross-panel
  `r=0.4031` vs. self-report `S_self28 R²=-0.0719` & `0/252` questionnaire FDR; `ESConv` outcome
  null `p>=0.309`; `PSE-Database v1.0` holdout `r=+0.2831`; `Bar-Anan` 0-DoF consensus
  `ΔR²=+0.0442/+0.0266`). None of these additions alters V1 manuscripts or makes GRAIN a clinical
  scale.

## Whole-Path Author Belief (HM281, 2026-10-14)

[Frozen plan](docs/GRAIN_AUTHOR_BELIEF_PLAN_HM281.md) and
[theory/results](docs/GRAIN_AUTHOR_BELIEF_THEORY_V1.md) add a SOURCE-defined
complete-path belief constructor without LLM judgments.386 SOURCE/120 held
authors, both18-event windows/all8 states/all32 profiles retained. Own early
history beats start-matched stranger history (+.118/.138 nats/transition),
but carrying it hurts relative to a fresh start (-.059/-.080): relevance is not safe
transport. Author/kernel updates interact negatively (-.0515), not two additive
improvements. Source anchors stay fixed while posterior readings move; this
distinguishes epistemic updating from an assumed personality/state change.
One6.133s CPU run, no new neural/API/private/train; two engineering failures
preserved, separate read-only2880-endpoint audit PASS. No accuracy/weight/prior
search; goalactive/nojob,original18/100/44OPEN. Upstream encoding remains neural.

## Same-Evidence Measuring Operations (HM280, 2026-10-14)

[Frozen plan](docs/GRAIN_OBSERVER_OPERATION_PLAN_HM280.md) and
[theory/results](docs/GRAIN_MEASURING_OPERATION_THEORY_V1.md) compare usual-author
and sample-expression judgments on the SAME48 actual pairs/all50 public items.
Log-odds joint difference RMS=.0452-.0561: not only a constant item offset.
Yet19287/19300 greedy outputs are no; a balanced probability key near.5 can
conceal common rejection, not identify a moderate personality. N SOURCE
contacts are positive in probability but negative in log odds; neither sign
is correctness. Retain all scales/components. One finite1169.314s local run
plus1.085s preserved technical failure, below original1500s cap. Cold numeric
head/seals/29focused tests pass; encoding remains neural. No accuracy/prompt
rescue; goalactive/nojob,original18/100/44OPEN. Next source/operation meaning.

## Same-Evidence Criterion and Reader (HM279, 2026-10-14)

[Plan](docs/GRAIN_CRITERION_READER_PLAN_HM279.md) and
[theory/results](docs/GRAIN_CRITERION_READER_THEORY_V1.md) connect retained
SOURCE criterion components to the SAME48 archived behavioral observations.
GRAIN15 within N contact remains negative in both banks/windows:
total-28.704e-6=shared-2.376e-6+within-26.328e-6; conditional p=.105,
Holm10=1. This is a signed observer contact, not accuracy or a calibrated
personality posterior. The actual observer predicts plausible self-description.
New cold two-event scoring retains all source components without application
labels/LLM answers. Upstream encoding remains neural. One1.782453s CPU run,
zero new neural/API/private/training,23focused tests/seals PASS; goalactive,
nojob,original18/100/44OPEN. Next observer-meaning transport,not precision.

## Criterion Meaning Components (HM278, 2026-10-14)

[Frozen plan](docs/GRAIN_CRITERION_COMPONENTS_PLAN_HM278.md) and
[theory/results](docs/GRAIN_CRITERION_COMPONENTS_THEORY_V1.md) separate each
paired SOURCE criterion reading into retained configuration and conditional
components, without deleting text or needing application criteria.
All386 authors/old F-J weights/geometry remain. N's original r=.102146 is
unchanged; within-configuration conditional r=.066983, assignment p=.225,
ten-cell Holm p=1.000: exploratory tendency, not target-specific confirmation.
O's raw positive link mainly reflects configuration, while E's configuration
partly opposes its within component; no universal removal rule is justified.
One1.015041s CPU run,0new neural/API/private/training; cold CLI,25 focused
tests, alternate covariance/finite-orbit checks and seals PASS.
Goalactive/nojob; original18/100/44OPEN. Next same-evidence vector actions
with qualified source meaning, not prediction/precision/sign rescue.

## Author Criterion Link (HM277, 2026-10-14)

[Frozen plan](docs/GRAIN_AUTHOR_PAIR_CRITERION_PLAN_HM277.md) and
[theory/results](docs/GRAIN_AUTHOR_PAIR_CRITERION_THEORY_V1.md) connect
opposite-bank paired readings to historical author criteria on 386 public
PANDORA authors. GRAIN15 F-J neuroticism r=.1021, conditional CI
[.00095,.20108], nominal p=.045, ten-cell adjusted p=.450: an exploratory
candidate, not a confirmed family-wide finding or fresh paper benchmark.
Both banks/windows have positive readings; same-author window r=.5608.
Full N reading r=-.0621 while the paired increment is positive and only about
2% of background SD. All signs/components retained, no fitted rescue weights.
Frozen historical geometry, opposite-bank source weights, all five criteria,
full32 profiles; one9.712119s CPU run, zero new neural/API/private/training.
Cold numerical scoring/alternate checks/seals pass. Goalactive/nojob;
original18/100/44OPEN. Next target-qualified choice/response/pairing functionals,
not precision grids or geometry-only psychological naming.

## Joint Behavior Construction (HM276, 2026-10-14)

[Frozen plan](docs/GRAIN_BEHAVIOR_COUPLING_PLAN_HM276.md) and
[joint behavior theory/results](docs/GRAIN_JOINT_BEHAVIOR_COUPLING_THEORY_V1.md)
add a source-calibrated paired-outcome interface beyond marginal means.
All authors have .5/.5 marginal means, yet couplings differ [-.048,0,+.048]
or [+.024,0,-.024] under two declared behavioral criteria on the SAME vectors.
Single-score products miss the general meaning; breaking pairing loses it.
All12 exact simulator cases/two source mixtures/cold CLI verified; no new
neural/API/private/training use. Mature mathematical construction, not a new
theorem or human trait discovery. Goalactive/nojob;original18/100/44OPEN.
Next inventory same-event public vectors and independent operational outcomes;
no precision grid or another known-identity toy variant.

## Current Measuring-Rule Correction (HM275, 2026-10-14)

[Finite plan](docs/GRAIN_MEASURING_RULE_PLAN_HM275.md) and
[common-law theory and result](docs/GRAIN_COMMON_LAW_MEASURING_RULE_THEORY_V1.md)
separate adding an evidence event from replacing its observation model.
An exact same-target conditional reader has negative contact (-.003850) in a
fixed redundant world; a complement-target reader has positive contact.
Contact sign is therefore not a target-correctness criterion. Actual HM274
negatives remain unchanged and their cause is not established by this example.
The cold rule returns left/right/F/J full32profiles, all five SOURCE target
functions and separate evidence/model updates; native behavioral likelihoods
are not treated as SOURCE-label probabilities. All528 cached pairs/386 source
authors, two spaces/three banks; old F/J exactly retained, no new neural calls.
One2.638682s CPU run;35tests/5Python lintformat/sealsPASS, same-agent verification.
Mature conditional expectation/Bayes/proper risk, not new mathematics or human
accuracy. Goalactive/nojob;original18/100/44OPEN. Next source-qualified target
and observable-criterion inventory, not precision/contact-sign rescue.

## Current Same-Regime Reader Result (HM274, 2026-10-14)

[Finite plan](docs/GRAIN_SAME_REGIME_READER_PLAN_HM274.md) and
[theory/results](docs/GRAIN_SAME_REGIME_READER_THEORY_V1.md) connect complete
behavioral reads to actual same-window next-cached comment pairs. GRAIN15 N/A
exchange-even source pairing recurs (cosine .404682/.301252, fixed label-relink
-.155402/-.495252), while N's joint-read contact is negative and A changes
across windows. Source structure and conditional reading are separate objects;
more numerical fidelity does not automatically supply their meaning bridge.
24historical authors/48pairs/four contexts/50complete items;487.893605total model
seconds under the original900cap,including one explicit mechanical recovery.
Original failures retained; readonly numerical/direct-seal checks PASS,
30tests/8Python lintformat PASS. The companion check subcommand remains broken,
as documented; it is not evidence of failed scientific arithmetic or success.
Goalactive/nojob;original18/100/44OPEN. Mature mathematics,not accuracy/newtheorem.
Consolidate candidate measuring rules before a new experiment,no precision rescue.

## Current Observed-Pair Construction (HM273, 2026-10-14)

[Declared finite plan](docs/GRAIN_SOURCE_EVENT_COUPLING_PLAN_HM273.md) and
[theory, executed result and cold use](docs/GRAIN_SOURCE_EVENT_COUPLING_THEORY_V1.md)
distinguish actual chronological paired evidence, within-author products and
within-profile products while preserving role marginals. GRAIN15's N/A paired
increments recur across source banks (cosine .262504/.281373; fixed label-relink
-.223469/-.303098); full E5's paired fields are weak. Statistical recurrence
does not specify neural target reading: all signed cross-regime contacts remain.
New addressed pair cold scorer returns all four laws/full32profiles/five targets,
without LLM calls or application labels; upstream embeddings remain neural.
386source/24application authors,8492/528 overlapping pairs, not independent
subjects. One8.274839s CPU run;40tests/4Python/sealsPASS,0newmodel/API/private/train.
Mature covariance/kernel tools, not a new theorem or accuracy promotion.
Goalactive/nojob;original18/100/44OPEN. Stop pair/width/bandwidth/precision grids;
inventory source-qualified target valuation and reading before a new construction.

## Current Evidence Composition Mechanism (HM272, 2026-10-14)

[Declared single-operation plan](docs/GRAIN_EVIDENCE_ALLOCATION_PLAN_HM272.md),
[equivalent-logit recovery](docs/GRAIN_EVIDENCE_ALLOCATION_LOGITS_RECOVERY_HM272.md)
and [theory with actual result](docs/GRAIN_EVIDENCE_UNIT_COMPOSITION_THEORY_V1.md)
separate relative evidence-bank allocation from retained within-bank selection.
On the SAME isolated encoders/source panel, equal bank shares reverse N contacts
in all four contracts/both orders while E/O remain positive. One dependent panel,
not eight replications or an accuracy gain; all null/signed contacts remain.
Recursive queries adapt, so this is not a unique pure-weight mediation claim.
One1344-batch/9600-sequence recovery,743.109100model seconds;745.153674 including
the preserved primary failure and one native support diagnosis.32tests/sealsPASS.
The prepare augmentation and original readout failures remain; a sealed readonly
companion completes analysis without recollection or frozen-code edits.
Mature probability/attention tools, not a new theorem. Goalactive/nojob;
original18/100/44OPEN. Stop allocation/precision grids; require a new
source-supported valuation/composition construction before further science.

## Current Encoding/Reader Mechanism (HM271, 2026-10-14)

[Frozen single-operation plan](docs/GRAIN_JOIN_ENCODING_PLAN_HM271.md) and
[theory with actual result](docs/GRAIN_EVENT_ENCODING_AND_JOINT_READING_THEORY_V1.md)
separate cross-event prefix encoding from later joint reading on SAME natural
comments. Both complete banks stay available to every behavioral read.
Source-linkage N contacts survive in all four contracts/both orders; encoding
increments can oppose them. All signs/null/common/cross-target contacts remain.
One1344-batch/9600-sequence arm,501.730511model seconds;28tests/3Python/sealsPASS.
Mature causal dependency/difference tools, not a new theorem or accuracy gain.
Goalactive/nojob;original18/100/44OPEN. Stop precision/mask/head grids; next work
must identify a source-supported joint-valuation rule, not generic interaction.

## Current Source-Linkage Discriminator (HM270, 2026-10-14)

[Frozen same-evidence plan](docs/GRAIN_LINKED_JOIN_PLAN_HM270.md) and
[source-linked behavior theory](docs/GRAIN_SOURCE_LINKED_BEHAVIOR_JOIN_THEORY_V1.md)
separate posterior normalization from extra shared-author linkage while keeping
single-event marginals and profile priors fixed. Nonadditivity alone is not
linkage evidence. E5/pooled N linkage contact is positive in both native orders,
but E/A contacts are negative across all contracts and GRAIN15/pooled N flips.
All signed/null/cross-target contacts remain; no accuracy or parameter fitting.
The pooled source law is order invariant and cannot explain native order-odd
behavior by itself. Registered-window sensitivity is input-slot sensitivity,
not human psychological change. A cold four-event interface returns both laws
and the linkage correction. Mature Bayes/covariance tools, not a new theorem.
One .604279sCPU/39focused tests/4Python/sealsPASS;0newmodel/API/private/train.
Goalactive/nojob;original18/100/44OPEN. Stop precision/fidelity grids; next work
must discriminate linkage, qualification and reader meaning on actual evidence.

## Current Whole-Target Meaning (HM269, 2026-10-14)

[Frozen whole-target plan](docs/GRAIN_EVENT_TARGET_ORDER_PLAN_HM269.md) and
[whole-target measurement theory](docs/GRAIN_WHOLE_TARGET_MEANING_THEORY_V1.md)
explain the SAME evidence's binary/continuous A disagreement without tuning a
score. E5/comment use1: declared-cut contact +.000207215, continuous -.000331481;
complete increasing-valuation interval [-.001650084,+.000761341]. The cold numeric
edit interface now returns the full SOURCE-target distribution action, not only
a scalar. All60 actual matched contacts and their nulls cross directions, so
crossing alone is not a personality signature. No new stochastic-order theorem.
One .393088sCPU/49focused tests/4Python/sealsPASS,0newneural/API/private/train.
Goalactive/nojob;original18/100/44OPEN. Stop cutoff/calibrator/precision rescue;
require a new measuring construction or distinct mechanism before another packet.

## Current Joint Source-Meaning Result (2026-10-13, HM259)

[Frozen full-text route plan](docs/GRAIN_CONTINUATION_ROUTES_PLAN_HM259.md) and
[source-meaning theory with actual results](docs/GRAIN_SOURCE_MEANING_ROUTE_THEORY_V1.md)
connect identical-address graph interventions to SAME-event SOURCE meaning.
C's isolated direct/relay pooled contacts are positive, but interaction is
negative; E's pooled combined sign changes through interaction. Preserve joint
observation rules rather than select the biggest or separately favorable path.
864new batches/3168sequences once945.292644s on24historical authors;not r/AUC
or new-person psychological validation. Original reader failure retained;
separately sealed CPU-only recovery, no neural rerun.25tests/6Python/sealsPASS.
Goalactive/nojob;original18/100/44OPEN. Next NEW measuring-function construction,
not head/layer/prompt/route/precision grids. Tools are mature, not new theorems.

## Current Shared-Memory Observation (2026-10-13, HM258)

[Frozen same-event plan](docs/GRAIN_LATE_CONDITION_PLAN_HM258.md) and
[shared-memory observing theory](docs/GRAIN_TARGET_BLIND_MEMORY_THEORY_V1.md)
encode a real comment once BEFORE specific target descriptions, then reuse its
exact K/V for eleven complete real-next-comment observations. C's SOURCE
contact is positive in both directions and choice/within parts; pooled E/N/O
change from positive to negative relative to HM257. Preserve all signs and
cross-target contacts. Stronger action does not guarantee target meaning;
early/late serialization is not a pure mediation intervention.
SAME24historical authors,96prefixes/288batches/1056sequences+4native once
293.269096s,0exact venue matches;no new generation/labels/answer fit.
19tests/4Python lintformat/sealsPASS;source encoder/reader remain neural,
cold accounts numeric. Goalactive/nojob,original18/100/44OPEN. Next identical
serialization/evidence-address mechanism,not head/layer/prompt/precision grids.

## Previous Real-Author Evidence Link (2026-10-13, HM257)

[Frozen full-comment plan](docs/GRAIN_AUTHOR_PREDICTIVE_LINK_PLAN_HM257.md) and
[conditional predictive-link theory](docs/GRAIN_AUTHOR_PREDICTIVE_LINK_THEORY_V1.md)
add a SAME-event GRAIN/actual-token probability interface, not an accuracy grid.
24historical authors,92full comments including matched strangers,528batches/
2112conditional sequences once797.402866modelseconds. Target/context effects
have .528--1.246nats RMS; SOURCE E/N/O contacts positive in both directions,
A/C pooled contacts negative. O choice positive/within negative; preserve both.
Different controls change meaning contacts.0exact venue matches;not pure
author identification or human validity.28tests/6Python lintformat PASS;
allseals preserved. Cold numeric stage torch-free, observation still neural.
Mature PICLe/authorship likelihood tools;OpenAI independent-kernel theorem
not transferred. Goalactive/nojob;original18/100/44OPEN,no training/API/private use.

## Previous Writer/Inverse Interface (2026-10-13, HM256)

[Frozen probability-bridge plan](docs/GRAIN_PROBABILITY_BRIDGE_PLAN_HM256.md) and
[writer/inverse compatibility theory](docs/GRAIN_WRITER_INVERSE_COMPATIBILITY_THEORY_V1.md)
add source-only cold Bayes and two native reverse contracts on SAME972 exact
historical32-token outcomes. All108 conditions have compatibility defects;
mean cycle RMS1.969745/1.911970 versus cache discrepancy4.96e-5. No constant
prior repairs this interface. Post-outcome ordering agreement53.52%/56.53%
is not personality accuracy/significance. All3888 inquiries once/927.993343s;
17focusedtests/5newPython lintformat PASS. Existing conditional effects remain.
Close automatic inversion and precision rescue;next qualified target-observer
construction. Goalactive/nojob,original18/100/44OPEN;no training/API/private use.

## Previous Behavioral Observation Bridge (2026-10-13, HM255)

[Frozen item plan](docs/GRAIN_ITEM_BRIDGE_PLAN_HM255.md) and
[same-evidence observing theory](docs/GRAIN_ITEM_OBSERVATION_BRIDGE_THEORY_V1.md)
add complete public A/C item responses on the SAME192 real input families.
C balanced probability action-.004654 (CI[-.009821,.001199],6/12positive),
log-odds-.019077: the SOURCE projection does not automatically supply a
positive behavioral key. Similar named/item means hide author-action r=-.016521.
All items, poles, endorsement and signed orders remain;not human accuracy.
Original zero-outcome MPS failure is preserved; separately sealed CPU64
normalizer companion completes3840 inquiries within the SAME2200s total cap.
17tests/6Python/sealsPASS;Goalactive/nojob,original18/100/44OPEN.
Close fixed-anchor/metric/mean rescue;next context-qualified observing operators.

## Previous observation-design decision (2026-10-13, HM254)

[Frozen block-observation plan](docs/GRAIN_BLOCK_OBSERVATION_PLAN_HM254.md) and
[estimand/uncertainty theory](docs/GRAIN_BLOCK_OBSERVATION_THEORY_V1.md)
construct exact complementary-view moments and label-free conditional score
variance on the SAME386 public authors/all36 events. Bank-corrected proxy
moments equal whole-bank mean regression; close that precision branch.
A stipulated iid world separates generating propensity from the bank mean
(slopes1 versus6/7), so no universal natural-proxy correction is claimed.
Choice/state/relational evidence and all old signed results remain.
35focusedtests/5Python/sealsPASS;0new neural/API/private/training;Goalactive,
nojob,original18/100/44OPEN. Next target-qualified joint-response construction,
not more mean/rank/partition precision.

## Previous natural observation-law result (2026-10-13, HM253)

[Frozen three-view plan](docs/GRAIN_NATURAL_PROXY_PLAN_HM253.md) and
[observation-law theory](docs/GRAIN_NATURAL_PROXY_OBSERVATION_THEORY_V1.md)
connect386 PUBLIC PANDORA authors to historical five binary Big5 criteria,
without LLM-answer fitting. Same-author score agreement survives separate
events (bridge r .323--.587, ordinary .452--.712), while general third-view
criterion links are weak. An O candidate r=.12439 is retained with both folds
positive; no cycle, rank, sign or regularization rescue. Source equation fit
is not measurement-meaning transport. Next explicit finite-bank observation
design, not more inverse precision.45tests/5Python/sealsPASS;0new models/API/
private/training;Goalactive/nojob and original18/100/44OPEN.

## Previous paired-proxy measurement construction (2026-10-13, HM252)

[Frozen finite plan](docs/GRAIN_PROXY_MEASUREMENT_PLAN_HM252.md) and
[measurement bridge theory](docs/GRAIN_PAIRED_PROXY_MEASUREMENT_THEORY_V1.md)
add an observed conditional-moment compiler and a cold vector-law scorer.
Two SOURCE mixtures yield the same24 stable-world behavioral mean readings;
ordinary regression changes by mean absolute .228500. No hidden kernel,
application Y, LLM answers or arbitrary-text decoder is constructor input.
This is exact simulated construction, not new human accuracy or a new theorem.
Nonunique bridge functions/identified author readings are separated from
copied proxies, no-bridge criteria and changed-channel failures. Choice and
condition means remain.36focusedtests/5Pythonlintformat/sealsPASS;Goalactive,
nojob,0new neural/API/private/training. Original18/100/44OPEN;next public
same-author paired-observation inventory, not another precision grid.

## Previous behavior-key meaning result (2026-10-13, HM251)

Public IPIP ten-item keys define independent, query-free behavioral SOURCE
covectors. Twelve OTHER historical authors/16 real inputs each provide a
prospective target-meaning experiment, not an accuracy optimization.
[Frozen plan](docs/GRAIN_BEHAVIOR_ANCHOR_PLAN_HM251.md) and
[meaning construction and input/measurement type distinction](docs/GRAIN_BEHAVIOR_KEY_MEANING_THEORY_V1.md).
All242source rows completed in200.479s; twelve positive C contrasts were
sealed before A/C outcomes, holding event-slot margins/four rival means/full
coarse count law equal. All192nativebatches/384inquiries completed once in
655.457totalmodelsec within ONE shared2000s cap. Native C mean-.0189298
CI[-.0436899,.0062197],4/12positive;C-A .0005905 CI[-.0241256,.0271034].
Independent meaning construction is available;common C reader bridge is not
confirmed.25focusedtests/3Python/sealsPASS;Goalactive/nojob.
Upstream states are neural and old cue-mask data qualified;18/100/44OPEN.
Next typed input-action/measuring-covector inventory, not metric/sign rescue.

## Previous positive joint-evidence construction (2026-10-13, HM250)

SOURCE-only positive arms over REAL comment inputs balance all96event-at-slot
marginals and four rival F/B/D SOURCE means, while preserving positive C
evidence. Any separable event/slot reader cancels by design; native C/A
actions test the usable joint evidence, not psychological accuracy.
[Frozen finite plan](docs/GRAIN_BALANCED_EVIDENCE_PLAN_HM250.md) and
[positive construction, proofs and prior art](docs/GRAIN_POSITIVE_EVIDENCE_INTERVENTION_THEORY_V1.md).
12fixedauthors/318newbatches636inquiries/6exactoldinputs;allcompletedonce
in677.041s,nojob. Bothendpoints12/12 absoluteeffects>conditionalnumeric4h:
RMSA/C.06940/.03877. CommonpositiveC NOTconfirmed:6positive/6negative,
mean-.003460CI[-.025792,.015227]. Thisisnotpersonalityaccuracy/newfactor.
26focusedtests/3Pythonlintformat/sealsPASS,sourcebalance6.01e-15.
InheritedHM218cue-mask inputs,not a new rawembedding
replication. Noaccuracy/weight/kernel/headrescue or capextension/retry.
Goalactive/nojob;nextindependentSOURCEcriterionmeaning,notweight/kernelrescue.
Original18/100/44OPEN;noAPI/private/train/Git/Claude/automation.

## Previous source-to-reader order decision (2026-10-13, HM249)

The post-HM248 compatibility check fits no scorer. All24 authors/all5 targets/
all3 SOURCE accounts conflict with BOTH scalar orientations, even allowing
author-specific arbitrary nonlinear ordered scales. D-account mean union
bounds E/N/A/C/O .322/.175/.535/.261/.427 nats are not correlations or human
prediction errors. The fixed5D shared-order competitor is only partly
observed;not all multivariate/shared mechanisms are rejected.
[Frozen diagnostic plan](docs/GRAIN_ORDER_COMPATIBILITY_PLAN_HM249.md) and
[derivation, actual findings, prior art and construction decision](docs/GRAIN_SOURCE_READER_ORDER_THEORY_V1.md).
Keep HM248's positive evidence locator;next qualified evidence valuation,
not calibrator/kernel/head precision rescue.228unique inputs/12aliases/1200
old readings,0newmodel/API/private/train/fit;19tests/3Python/sealsPASS.
Goalactive/nojob,original18/100/44OPEN,all historical failures retained.

## Previous source-selected evidence actions (2026-10-13, HM248)

All five SOURCE selectors now operate on the SAME24 authors/third12-comment
window and cross all five reader judgments. New E,N,C selectors move their
own endpoints +.184/+.180/+.258 nats;18/24 positive each. Old A replays exactly,
not new confirmation. C moves A +.641,more than its own C:effective evidence
is not generally target-exclusive. The fixed-evaluation four-new-row surplus
is -.0070[-.0678,.0565];E residual +.1453 is a secondary positive clue.
Shared and differentiated actions coexist,signed bank contact +.02260.
[Frozen plan](docs/GRAIN_SELECTOR_MATRIX_PLAN_HM248.md) and
[formula,findings,prior art and stop decision](docs/GRAIN_SOURCE_SELECTOR_ACTION_THEORY_V1.md).
180newbatches/900inquiries/1050.207s,55oldroles/5newaliases;no model fit or
accuracy search.33focusedtests/3Python/sealsPASS,0API/private/train,Goalactive/
nojob. Next SOURCE meaning versus reader meaning,not precision rescue;
original18/100/44OPEN,previous failures preserved.

## Previous continuous event links (2026-10-13, HM247)

The new cold interface reads full1024D within-window event links, retaining
endpoint composition and dependence as PP/PR/RP/RR. It does not optimize
prediction accuracy.386 source authors/fixed203183 banks yield3/5 positive
target products for both predeclared kernels;all-five exchange upper ranks
.420/.425,localN .085/.080 exploratory. Fixed-kernel product cosine .999663
is descriptive,not a personality correlation or two distinct mechanisms.
All24 cold authors/48 windows/7680 readings complete. Endpoint/condition
preserving relinking keeps PP fixed and changes RR,so the scorer reads links.
[Frozen plan](docs/GRAIN_EVENT_LINK_WITNESS_PLAN_HM247.md) and
[formula,results,prior art and stop decision](docs/GRAIN_EVENT_LINK_WITNESS_THEORY_V1.md).
Close kernel/bandwidth/rank/window/precision rescue;next source-qualified
target observation/action law.17tests/3Python/sealsPASS,0newmodel/API/private/
train;Goalactive/nojob,original18/100/44OPEN,old failures preserved.

## Previous source-valued event scoring (2026-10-13, HM246)

Cold numeric scoring now connects the exact first/two-window events to
SOURCE-linked author-relative evidence indices, preserving composition and
attested succession separately. No native answers/current author labels.
This is not an official Big5 score or a whole-author posterior. All24 whole
histories supported;262/264 finite records complete,one missing edited history
and its display copy retained. Display invariance is a contract,not validation.
[Frozen construction plan](docs/GRAIN_OBSERVATION_REGIME_TARGET_PLAN_HM246.md) and
[formula, qualifiers, results and theory delta](docs/GRAIN_OBSERVATION_REGIME_TARGET_THEORY_V1.md).
Adjacent-order same-target cross-bank products are positive2/5,old permutation
4/5. Keep the interface,close coarse-field/bin/order/precision/answer-fit rescue;
next recurring source-target relation mechanism. 0newneural/API/private/train/
app-label calls;38focusedtests/3Python/sealsPASS. Goalactive/nojob,
original18/100/44OPEN;previous failures and incompleteHM243 preserved.

## Previous ordered evidence construction (2026-10-13, HM245, complete)

Keeping all comments and vector means fixed while reversing seven interior
companion events changes the SAME evidence action:five-target RMS.0259-.0404
log-odds nats,4/120 sign reversals.119/120 exceed a separate conservative
head readback bound;one tiny action is retained. These are model observables,
not personality accuracy. Mean-only action approximation cannot recover the
distinction. [Frozen plan](docs/GRAIN_EVENT_ORDER_PLAN_HM245.md) and
[formulas, outcome and next source-supported construction](docs/GRAIN_ORDERED_OBSERVATION_THEORY_V1.md).
All50newbatches/250inquiries/874.296s completed once;12authors/24groups,
48oldownbatches reused.Collector exited/PID94728 gone,no job.32focusedtests,
3Pythonlintformat and sealsPASS. Existing Chen algebra supplies an addressed
depth3 interaction input,not a fitted target score or native circuit.
The source-qualified reader must distinguish actual history from display
order.Close permutation/depth/precision grids. Goalactive,original18/100/44OPEN;
HM243's original primary remainsINCOMPLETE,no oldqueue or caprenewal.

## Previous conditional evidence valuation (2026-10-13, HM244)

The SAME48 paired groups now have a cold SOURCE-defined explanation of
background-dependent edits:posterior-profile composition plus within-profile
author response,both retained. Independent I already reverses2/240 and5/240
actions;paired J reverses5/240 and9/240,with within-profile RMS larger for
all5targets/banks. These are not psychological accuracy or independent people.
On the actual partial native26 reversals,J overlap is0/1 by bank,so the old
conditional Gaussian SOURCE law does not automatically explain native action.
[Frozen plan](docs/GRAIN_CONDITIONAL_EVIDENCE_VALUATION_PLAN_HM244.md) and
[formula, results and next mechanism decision](docs/GRAIN_CONDITIONAL_EVIDENCE_VALUATION_THEORY_V1.md).
All laws/targets/signs retained,no native fitting;SOURCE compute.794sCPU,
0new model/API/private/training calls,28focusedtests/3Pythonlintformat/sealsPASS.
Next event-level observation/target-meaning inventory,not precision rescue.
Goalactive/nojob,original18/100/44OPEN;HM243 fullprimary remains INCOMPLETE.

## Previous aligned companion observation (2026-10-13, HM243, partial)

The old paired source operators used two windows while the native query saw
only one. HM243 actually aligns those evidence sets through own/foreign
companion x selected/control deletion,all5queries and both old source banks.
It asks how context changes evidence action,not how to raise prediction
accuracy. Collection stopped at1800.339modelsec,99/192batches/495endpoints;
PID86785 exited,no caprenewal. The full primary is INCOMPLETE. Separate
pre-read registered partial audit uses12authors/bothviews/480endpoints:
26/120target edit signs reverse under background substitution;all5queries
have representation-account RMS.088-.268 vs reader.009-.036. Old frozen
SOURCE pair contacts disagree;next conditional evidence field,not precision
rescue. Goalactive/nojob,original18/100/44OPEN. Equal coarse-condition counts hold for
25/48focal edits,10/48companion substitutions,4/48both,not universal matching.
[Plan](docs/GRAIN_COMPANION_OBSERVATION_PLAN_HM243.md) and
[formula/observation contracts](docs/GRAIN_COMPANION_OBSERVATION_THEORY_V1.md).
[Terminal partial-readout contract](docs/GRAIN_COMPANION_PARTIAL_AUDIT_HM243.md).
HM207/208alreadyhad complete-vector operators;HM242 adds reference,
decomposition and support comparisons,not the first such relation interface.

## Previous complete-vector target relations (2026-10-13, HM242)

A source-only bilinear cold witness separates within-profile author pairing
and between-profile location in full1024D,retaining both. SAME386SOURCE/
203183banks:common within operator cosine.614158;target ENACO-.058981/
.001049/.030280/-.027471/.053146. On SAME24authors' full histories,common
witness agreement.985311 and O.617590 contrast with E-.703786/A-.212846.
Operator alignment and functional agreement on observed support are distinct;
these are not personality r,accuracy or new trait axes. All5targets/all9frames
remain,with source reference and addressed events,no LLM answer input.
[Exact construction, findings and reproduction](docs/GRAIN_TARGET_RELATION_OPERATOR_THEORY_V1.md).
7new/27focused tests/3Python/sealsPASS;ambient covariance and cold process
verified. Compute.604s,0new neural/API/private/train/application-label calls.
Close unconditional covariance family;next condition-qualified target-use
construction,not precision/rank/regularizer rescue. Original18/100/44OPEN,
goalactive/nojob;existing E5 inputs remain neural.

## Previous SOURCE-qualified author comparisons (2026-10-13, HM241)

The cold numeric interface returns a partial order across an entire declared
two-SOURCE mixture family. SAME24authors/2760full-history target pairs:
1425(51.63%)retain order,1335cross;all endpoint-consensus pairs retain their
interior order. These are dependent comparisons,not personality accuracy.
SOURCE evidence normalizers are preserved;posterior averaging is a different
law. All24840full+edited accounts remain,no lambda/kernel/precision fit.
[Theory and reproduction](docs/GRAIN_REFERENCE_MIXTURE_THEORY_V1.md).
34focused tests/3Python/sealsPASS;compute1.014sCPU/0new neural/API/private/
train/application-label calls. Goalactive/nojob,original18/100/44OPEN.
Close this reference question;next author-observation/target-meaning bridge,
not another reference or sorting grid. Existing E5 inputs remain neural.

## Previous source likelihood updates (2026-10-13, HM240)

The cold numeric interface retains complete32-profile laws alongside five
mean changes and26joint-configuration accounts,using unchanged SOURCE386
and24historical authors. Joint score-energy ratio.809140 is NOT a personality
fraction:the joint residual has26dimensions versus five marginal directions.
Its frozen finite tilt changes marginal means by only.67%-1.06% of the full
RMS change. Post-outcome SOURCE-bank five-mean update cosine.383511 contrasts
with joint configuration.038845;retain both uses,do not name a new factor
from large geometry alone. All1200dependent updates remain,not1200 people.
[Exact construction, findings, boundaries and reproduction](docs/GRAIN_LIKELIHOOD_TRANSPORT_THEORY_V1.md).
21focused tests/fourPython lintformat/seals pass;2400literal node accounts
and separate cold process verified. Compute.0753s,0new neural/API/private/
training/application-label calls. Nojob,goalactive,original18/100/44OPEN.
Next reusable SOURCE-target meaning on same evidence,not precision grids.

## Previous author identity and target moments (2026-10-13, HM239)

The SAME386-author/two-view/full32-profile SOURCE atlas now retains actual
author-index moments alongside its unchanged reader. Old positive products
31/31 become13/31 for the distinct-author full-space moment;26joint modes
sum-.000082761 with conditional199-exchange upper rank.720. This is not
prediction loss or removal of individual information. Origin changes alter
same-author diagonal accounts,not nonconstant target moments;diagonal shares
are not psychological noise fractions. A fixed re-pairing keeps the mean
atlas unchanged while changing its author-identity account. All signed32x32
relations and fold-singleton missing estimators remain.
[Exact equations, findings and measurement contracts](docs/GRAIN_AUTHOR_DIAGONAL_THEORY_V1.md).
9new/27focused tests/threePython checks and seals pass,2976literal values;
compute.223s,0new neural/API/private/application labels/training. Next direct
source-supported condition-linked target use,not precision/kernel/null grids.
Goalactive/nojob;original18/100/44OPEN,upstream vectorization still neural.

## Previous whole-path construction (2026-10-13, HM238)

A classical separator chain connects positioned overlapping observations to
a whole-profile law without multiplying shared evidence twice. SOURCE clique
agreement is by construction,not a discovered human Markov assumption.
Complete actual support is1/240held windows,0/24native histories;the target-
free pooled descriptor gives60/240,8/24,showing generic path sparsity too.
All missing histories retained;stop the positioned hard32-profile density
route,not smooth or shorten it for a support/accuracy score.
[Construction, support failure and next capability](docs/GRAIN_OVERLAP_CHAIN_THEORY_V1.md).
46focusedtests/primaryPython/seals pass;sealed descriptor F401 kept.0new
neural/API/private/application-label/training;original18/100/44OPEN,nojob.

## Previous event-resolved evidence edits (2026-10-13, HM237)

The cold interface now distinguishes removing old evidence from constructing
new adjacency:SAME386SOURCE,240held windows and24existing native histories,
five targets/actual+old permutation. Blind vs known cached-record gaps change
342/1185 complete held window-target signs(28.9%). Null354/1185 is comparable,
so this is an observation-construction finding,not personality validity or
a better predictor. Destroyed/splice/normalization/gap-law accounts are signed
and retained;the original adjacent SOURCE field is unchanged EXACTLY.
[Equations, findings, scope and reproduction](docs/GRAIN_PATH_EDIT_THEORY_V1.md).
All24native comparisons/237of240held supported;three missing histories kept.
Fourauthors overlap the two panels:140distinct authors,not264 scoring records.
1048literal accounts/38focused tests/threePython checks pass,allstagesonce.
No new neural/API/private/train/application-label call;upstreamE5neural.
Goalactive/nojob;original18/100/44OPEN,alloldfailures/seals retained.
Nextjoint-source target use with declared event/observation contract,
notmoregap/r/head/layer/precision or ordinarycontext/binding rediscovery.

## Previous path-functional construction (2026-10-13, HM236)

The complete adjacent profile meanings and common ABC path law do not
determine the margin-only target reader on these actual histories:1198/1200
window-target readings have positive-law witnesses,mean gaps.006-.007 and
largest.043822,with other four targets unchanged.72cases straddle the same
SOURCE reference. The FULL stored joint F distinguishes these laws;this is
compressed-interface loss,not all-data/human-trait unidentifiability. Keep
target-by-joint-path assignment instead of refining a marginal solver.
The new cold contract emits the unchanged empirical point,a source-fixed
additive account,retained joint account and feasible witnesses. Old-permutation
ambiguity remains;analytic outer ranges are valid but too loose for use as CIs.
[Functional equations, all findings and boundaries](docs/GRAIN_PATH_FUNCTIONAL_THEORY_V1.md).
SAME386SOURCE/120held/240windows/allfive targets,no new neural/API/private/
training or application-label call. Original dtype failure preserved;separate
exact0/1 conversion leaves formulas unchanged.37focused tests/fivePython checks
and2400 direct accounts pass. HM235 primaryNOT_COMPUTED unchanged.
Goalactive/nojob;original18/100/44OPEN;upstream vectorization remains neural.
Next SAME-event joint-source evidence -> qualified target-use capability,
not more fiber/rank/bin/predictor/bound or numerical precision tables.

## Previous observed-path mechanism (2026-10-13, HM235, Partial)

Real chronological three-event observations connect to a SOURCE-only cold
reading without model-answer fitting.SOURCE386authors/12,352overlappingtriples
and120disjoint held authors/240windows;triples are not independent participants.
Observed/pooled-Markov meanKL.608223 becomes.328565 with the empirical author
mixture reference;old permutation gives a similar change. C total signed
recurrence+.000710 combines remaining-.000643,mixture+.000493 andcross+.000860.
Standard covariance/KL accounts locate author heterogeneity and interactions;
the remaining field is not automatically a dynamic personality factor.
The original entropy-reference primary is still NOT_COMPUTED after its fixed
IPF budget failed;the completed separate secondary does not replace it.
[Observation laws, signed mechanisms and complete boundaries](docs/GRAIN_OBSERVED_PATH_MEMORY_THEORY_V1.md).
35focusedtests pass;6Pythonlint pass,one sealed UP034 retained,7format checks
pass;all cold windows supported,not personality-validity evidence.0newneural/
API/private/train/fit;goalactive/nojob;original18/100/44OPEN.
Next source-supported target history functions,not IPF/rank/history precision grids.

## Previous author observation and integration (2026-10-13, HM234)

Holding SAME24authors/288events/32edges and SOURCE386 fixed,the old three
integration rules produce different author/target relations:E-N cosine
-.525668(mean)/-.541533(target-iid)/-.020236(shared-author). NativeN contact
turns positive,while shared-author E/N removal contacts turn negative.
This is a measurement-law effect,not an accuracy promotion;old permutation
and all off-target/signed contacts are retained. One-event averages return
B g with B=T*T;more iid events need not recover g. A fixed two-window catalogue
pair garbles to the single observation and increases the centered PIC
.389389->.604747,but also increases permuted-label information accounts.
[Observation operators, integration and full evidence](docs/GRAIN_AUTHOR_OBSERVATION_CHANNEL_THEORY_V1.md).
Standard PIC/Blackwell/Bayes tools;OpenAI fiber work is inspiration only.
240history/2250tensor replays,max2.331e-15;42tests/3Python/seals pass.
0newneural/API/private/train/fit;historical geometry overlap17 retained.
Next actual qualified joint observation law,not head/rank/precision grids.
Goalactive/nojob;original18/100/44OPEN;input vectorization remains neural.

## Previous common-event source meaning bridge (2026-10-13, HM233)

Frozen GRAIN source meanings and model actions now share the SAME24 authors/
288events/32edges. The five source/application fields retain rank5;GRAIN E/N
edge cosine-.530 differs from native+.693. Same-name positive contacts are
1/5 for full comparison,4/5 for matched deletion,2/5(E/O) for criterion action.
All signed/off-target entries remain;an old permuted law also gives positive
contacts,so neither rank nor action is sufficient target meaning. The386-author
target calibration is disjoint,but historical geometry overlaps17 panel people.
[Source meaning, measurement geometry and complete action accounts](docs/GRAIN_SOURCE_MEANING_BRIDGE_THEORY_V1.md).
3750entries/29focusedtests/3Python/seals pass,max2.78e-17,0newneural/API/private/
label/train calls. Next author-configuration/conditional meaning,not precision
or teacher fitting. Goalactive/nojob;original18/100/44OPEN.

## Previous source/reader criterion checkpoint (2026-10-13, HM232)

On SAME24authors/288events/32edges,the complete5x5 evidence-action matrix
detects source-criterion discrimination RMS .070845 and reader xsource
interaction .024190;mean-action/action-of-mean gap is only .003926.
Common action remains. Yet ALL25 pooled cold/native-body-increment contacts
are negative;matching-minus-other +.002017 does not make either faithful.
Individual edges have mixed signs. Evidence transport,criterion use and
source meaning are different construction requirements,not one accuracy score.
[Full accounts, formula and historical continuity](docs/GRAIN_TARGET_CROSSED_EVIDENCE_THEORY_V1.md).
All128source+386cold batches/2570endpoints finish in2754.359modelseconds
below3200cap;28tests/5Python/seals pass,all processes terminal. No training/
API/private/Git/grid or score rescue. Next SAME-event GRAIN/source-supported
meaning connection;neural compiler/reader remain. Original18/100/44OPEN.

## Previous shared-reference checkpoint (2026-10-13, HM231)

One shared SOURCE exponential race supplies globally coherent comparisons
with every author's joint five-target law unchanged.900coldpair laws on the
SAME386SOURCE/24application/288events/3arms complete in1.510sCPU,no model/fit.
Full160native-graph directions stay fixed;shared/independent edge cosines
exceed.99999.Only2/4140mathdirections change across arms,all graphs acyclic.
This does not explain the native A cycle/target alias. Reference-draw variance
can fall~94% WITHOUT a personality-reliability or directional-evidence gain.
A post-outcome local expansion explains first-order directional agreement.
[Common-reference construction and theory](docs/GRAIN_SHARED_REFERENCE_THEORY_V1.md).
39focusedtests/4Python/seals pass;all terminal,no grid or next job.
Next target-qualified evidence use versus shared comparison-task action.
Goalactive;original18/100/44 scope OPEN;E5 input remains neural.

## Previous absolute-context checkpoint (2026-10-13, HM230)

The SAME24 addressed histories and original absolute task are retained under
alone/duplicate-own/other quotation contracts. E/N log-odds contacts remain
negative(-.349747/-.392491/-.207953), unlike prior comparison+.749677.
Duplicate mean scores rise on all five targets without adding unique human
events. Background affects levels, but does not reproduce the old all-positive
target organization on this panel. Keep SOURCE own-evidence law and observer
conditions distinct; SOURCE invariance here is a contract, not a discovery.
[Qualified observer theory and full accounts](docs/GRAIN_ABSOLUTE_CONTEXT_OBSERVATION_THEORY_V1.md).
72batches/360readings/1126.661modelseconds;38focusedtests/3Python/seals pass.
Conditional cyclic-row bands are not population CIs. All processes stopped;
no background/precision grid. Next SOURCE-supported comparative target
functional. Goalactive/nojob; original18/100/44 scope OPEN.

## Previous SOURCE-law construction (2026-10-13, HM229)

One joint SOURCE-supported five-target law now yields means, CDFs, covariance,
reference positions, and pair comparisons in a separate numeric cold process.
The SAME386 SOURCE authors/24 application authors/288 events/3 arms retain
old binary scores without fitting or new neural calls. Mean and probability-
superiority directions differ in8/160 full-history target-edge cells; binary
and continuous-law comparisons differ in31/160. All mathematical SOURCE pair
graphs remain acyclic, unlike the old neural A comparison cycle. This is a
scalar-compression/interface finding, not a new theorem or accuracy promotion.
SOURCE masses are broad (effective375-381/386), and distribution spread is
not a measurement CI. See [joint-law theory and cold interface](docs/GRAIN_SOURCE_TARGET_LAW_THEORY_V1.md).
35focused tests/fourPython lint-format/seals pass. No background or parameter
grid; next source-qualified target meaning, not observer-fidelity optimization.
Existing E5 input remains neural. Goalactive; original18/100/44 scope OPEN.

## Previous observation-law checkpoint (2026-10-12, HM228)

The complete335-endpoint SAME24-author graph separates additive position,
non-additive relationship, and presentation. All five targets have cardinal
remainders; only A has the strict observed ordinal cycle15->16->17->15.
On the SAME histories, E/N target cosine changes from standalone-.349749 to
comparison-position+.749677; raw odd edges already show+.693144. All ten
comparison target cosines are positive; equal-column first singular energy
is.797664, not a human factor or personality information fraction. Context,
wording, alphabet, and readout change together; counterpart-only causality
is not asserted. See [observation-law theory](docs/GRAIN_COMPARISON_OBSERVATION_LAW_THEORY_V1.md).
The separate recovery inherits135 and captures200 endpoints once. Failed
HM226 resource and HM227 state gates stay sealed. No fitting/precision grid
or full-project closure. Next target-meaning transport and usable author
observation construction. Goalactive/nojob; original18/100/44OPEN.

## Previous author measurement checkpoint (2026-10-12, HM225/HM226)

The SAME-author anchor interface separates source-referenced position from
observer response. A response-to-response r+.385199 does not settle author A
measurement (SOURCE level+.094961, native level-.073345). Preserve the observed
cross-target SOURCE A-level/human-N contact+.695631, family250 tail.031; do not
rename or refit the target. See [position/response theory](docs/GRAIN_AUTHOR_POSITION_RESPONSE_THEORY_V1.md).

The fixed32-edge inter-author comparison implementation is resource-stopped,
not scientifically completed:27/67 batches,135/335 endpoints,830.147643seconds
including interrupted batch027. All full-history inputs and saved native arrays
are retained in author_comparison_geometry_r1/resource_stop_receipt.json.
No incomplete graph was promoted as a trait axis. Next plan equivalent
low-memory observation, not higher r or floating-point accuracy; no automatic
retry of the uncertain attempt. See [fixed design](docs/GRAIN_AUTHOR_COMPARISON_GEOMETRY_PLAN_HM226.md).
Goalactive/nojob; original18/100/44OPEN, no full-project closure.

## Previous author evidence assembly checkpoint (2026-10-12, HM224)

The SAME24-author evidence operation does not commute with independent block
compilation and unit-weight addition. Anonymous joint/summed capsule actions
are+.556249/+.859944 nats. Compiler substitution is-.303695,95%author interval
[-.463198,-.141715],19/24negative; recipient assembly is-.020898,interval
[-.039224,-.007927]. Retain signed compiler/reader terms and joint context or
source-supported conditional updates. This is an assembly constraint,not
prediction improvement,new nonlinearity mathematics,or a refutation of fitted
weighted FV models. HM174 already studied subset composition. Length/position/
context change under re-encoding;H is not a psychological information share.
338newbatches/2028endpoints/659.686783model seconds,48jointbatches inherited;
14tests/3Python/sealsPASS,allterminal/nojob. Source and reader remain neural.
See [theory and full measured accounts](docs/GRAIN_CAPSULE_ASSEMBLY_THEORY_V1.md).
Next SAME-event source/author observation-law construction,not weights/splits/
heads/dose/accuracy grids. Goalactive/original18/100/44OPEN.

## Previous criterion capsule checkpoint (2026-10-12, HM223)

SOURCE-observed author evidence increments now act in a separate excerpt-free
reader process, with no source attention replay. Anonymous aligned/swapped/common
criterion actions are+.556249/-.250891/+.153196 nats; aligned-minus-swapped
+.807139,95%author interval[.534756,1.125321],23/24positive. The common action
remains; criterion-specific transport is not merely generic score calibration.
This is a reusable numeric evidence action,not personality accuracy or an
LLM-free scorer. Source encoder and recipient reader remain frozen neural models.
242newbatches/1452endpoints/584.263350model seconds;17focusedtests/4Python and
all seals PASS;source replay/zero injection0,4088prefixchecks. Allterminal/nojob.
See [criterion capsule theory](docs/GRAIN_CRITERION_CAPSULE_THEORY_V1.md).
Next source-supported compiler/observer law and SAME-event author composition,
not dose/head/layer/accuracy grids. Goalactive/original18/100/44OPEN.

## Previous criterion route checkpoint (2026-10-12, HM222)

SAME evidence and definitions now have a complete direct/relay graph observer.
Anonymous cooperation-minus-exploration action is direct+.154981,relay+2.005725,
native+1.366014 nats. The registered interaction is-.818915,95%author interval
[-1.227121,-.455185],17/24negative. Relay remains usable,but adding separately
observed routes fails to reproduce native. These are model evidence actions,
not higher personality accuracy or a rejection of all body-only algorithms.
Keep signed coupling,output curvature and the length-conditioned closed
reference;no score/precision rescue. 24authors,192selected events from288
candidate events;148newbatches/888endpoints/606.482874model seconds.
[Construction, signed formula and prior art](docs/GRAIN_CRITERION_ROUTE_THEORY_V1.md).
18focusedtests/3Python/allsealsPASS;native replay and closed perturbation0;
allterminal/nojob. Next SOURCE-supported criterion-conditioned evidence
carrier,not a head/layer or5-to-6-query port. Goalactive/original18/100/44OPEN.

## Previous target contract checkpoint (2026-10-12, HM221)

The SAME SOURCE-selected evidence distinguishes cooperation and exploration
without a familiar personality name: anonymous action difference+1.366014
nats,95% author interval[.897311,1.892058],23/24positive. Familiar names
alter this difference; named interaction-.351680,CI[-.595608,-.109529].
This provides a versioned name/criterion-indexed evidence/vector interface,
not higher prediction accuracy. All six positive actions and shared effects
remain; criteria are operational subdescriptions, not complete Big5 traits.
[Construction and theory](docs/GRAIN_TARGET_CONTRACT_THEORY_V1.md).
49new batches/294endpoints/176.837143model seconds;25focusedtests/3Python
and all seals PASS, all terminal. Generic label-definition permutations
are prior art; OpenAI/math is design inspiration, not a transferred theorem.
Next criterion-qualified use of the same carrier,not definition/prompt/head
or accuracy grids. Goalactive/nojob;original18/100/44OPEN.

## Previous qualified choice checkpoint (2026-10-12, HM220)

The SAME SOURCE-selected real evidence now has a trait-word-free behavioral
menu observation, indexed by beneficiary, cost and label order. Its planned
other-versus-self action+.016570 nats has CI[-.014078,.043108]; cost interaction
-.004372 has CI[-.012943,.003450]. All4 cell intervals include zero.
Direct A judgment action is retained, not equated with this behavior.
Recipient action correlation.952451 is descriptive model-response structure,
not questionnaire prediction. Both order means are small positive; generic
offset calibration cancels in the contrast and cannot rescue the result.
[Construction and theory](docs/GRAIN_BENEFICIARY_CHOICE_THEORY_V1.md).
48new batches/384endpoints/245.474755model seconds;23focusedtests/3Python,
literal odds/characters/compliance audits and all seals PASS, all terminal.
Next investigate target valuation on the same evidence after inventory,
not menu/prompt/order/head precision or predictor optimization.
Goalactive/nojob;original18/100/44OPEN. No full-project closure claimed.

## Previous evidence/background checkpoint (2026-10-12, HM219)

SOURCE-selected evidence works alone: A +.899793, CI [.318956,1.491786].
Background attenuates the declared shared direction -.291704, but the
primary A-relative change -.033598 has CI [-.225358,.170409], not equivalence.
Keep all targets and background, including linear mean-pooling dilution
and length/position alternatives; this is not r/AUC or pure semantic causality.
[Construction and theory](docs/GRAIN_EVIDENCE_BACKGROUND_THEORY_V1.md).
48new batches/240endpoints/141.793983model seconds;72old batches reused.
14focused tests/3Python and all seals pass, no active job.
Next inventory qualified behavioral endpoints, not numerical optimization.
Goalactive; original18/100/44OPEN.

## Previous prospective evidence checkpoint (2026-10-12, HM218)

A SOURCE-only mathematical rule now selects actual evidence BEFORE native
answers, on the SAME24 panel authors' third12-comment windows (288 events).
Natural A action is +.641299 nats, 20/24 positive; predeclared A-minus-common
action +.316467, 95% author-bootstrap interval [.114024,.541787],18/24 positive.
This is new evidence-navigation capability,not r/AUC/prediction optimization.
[Construction and theory](docs/GRAIN_PROSPECTIVE_EVIDENCE_THEORY_V1.md).
O also rises +.577903;retain shared and all signed target actions,not an
exclusive A path or full five-target transport. 72local batches/360endpoints,
492.838725model seconds,0API/private/train/fit/retry;E5/Qwen still neural.
26focused tests/3Python lint-format and all seals pass;all stages terminal.
Next distinguish shared valuation from target-qualified reading with new
actual operations after inventory,not kernel/head/precision grids.
Goalactive/nojob;original18/100/44OPEN,not full research completion.

## Previous anchor-law checkpoint (2026-10-12, HM217)

The common386-author positive SOURCE law now separates actual target-label
binding from retained joint-profile association on the SAME evidence edits.
A recipient-framework departure covariance+.000922158,199 inherited assignment
references/two-sided rank.010/Holm5.050;other targets1/.44/.93/1. No accuracy
search. At source-frequency reference,A contact stays chiefly in departure;
native O chiefly in association and native E cancels across signed accounts.
[Theory and cold construction](docs/GRAIN_ANCHOR_LAW_DISINTEGRATION_THEORY_V1.md).
No context/choice/state deletion;uniform single/joint orbit action0 is a
construction identity,not empirical specificity. Product law retains sample
covariance. Primary cache-axis failure preserved;separate transpose-only
compatibility run completed,33tests/7PythonPASS,alternate/cold checks sealed.
0new neural/API/private/train/fit/draws;historical diagnostic,not independent
replication/human-prediction r. Goalactive/nojob;original18/100/44OPEN.

## Previous source-catalogue checkpoint (2026-10-12, HM216)

The old203/183 SOURCE banks are hash-profile splits of ONE386-author catalogue,
not independently sampled populations. Their SAME-evidence response discrepancy
is ordinary among199 alternative full-profile-preserving allocations:
all5 cross-ratio RMS .045337949,reference median.046504567,upper rank.700.
Exact-condition exchange gives rank.400,but only77 authors can move;309 frozen
authors cannot establish invariance. These are conditional allocation diagnostics,
not personality prediction or a new natural-population response mechanism.
[Theory and interpretation correction](docs/GRAIN_SOURCE_CATALOGUE_RESPONSE_THEORY_V1.md).
New whole-author group-exchange/exact orbit-density construction separates
source-catalogue sampling from reference calibration and observation law,
retaining choice/state/full vectors and signed product-sampling covariance.
HM215 arithmetic and HM212/214 target-contact findings survive at their scopes.
9new/26tests,3Python lint/format,197376literal values and all seals passed.
0new neural/API/private/train/fit;goalactive/nojob,original18/100/44OPEN.
Stop bank/seed/scale/r precision grids;next new target-evidence relationship.

## Previous reference-transport checkpoint (2026-10-12, HM215)

Two frozen SOURCE rules match ALL32 control profile readings exactly, yet
the SAME comment edit retains .956742-1.060410 of the original bank-action
gap RMS. All5 conditional evidence cross-ratios are nonzero. Reference
calibration and evidence-response transport are different construction
contracts,not a new invariance theorem or questionnaire-accuracy result.
[Theory and usable transport certificate](docs/GRAIN_SOURCE_REFERENCE_ACTION_THEORY_V1.md).
The cold API needs only two SOURCE instruments and addressed vectors;native
outputs/current labels are not read. Same386source/24panel/2x12/full1024,
all3laws/bothdirections,0new neural/API/fit/search;27focused tests and
28,810literal checks passed,all stages/seals terminal. Sparse sampling,
author-catalogue and condition mechanisms remain to discriminate,not fit away.
Goalactive/nojob;original18/100/44OPEN. No next job at this closeout.

## Previous source-defined action checkpoint (2026-10-12, HM214)

Frozen SOURCE rules now produce all five finite evidence-edit actions without
native answers/current labels, on the SAME events as the cached framework probe.
A action agrees with the recipient-framework contrast in both banks: centered
action cosines .697158/.516715, not personality-prediction r. The two SOURCE
A actions agree only .292546; other targets mix signs or are weak. Do not turn
this contact into a universal vector. The midpoint remainder is .01665%-.05320%
of action RMS: stop curvature/precision grids, examine source/observation rules.
[Theory and construction advance](docs/GRAIN_DIAGNOSTIC_ACTION_BRIDGE_THEORY_V1.md).
386SOURCE/24panel/2x12/full1024;0new neural/API/answerfit/search,10new/33tests,
literal/cold checks and all seals terminal. Paired-window protocols remain
distinct from what the native model saw. Mature Bayes/gradient,not new theorem.
Goalactive/nojob;original18/100/44OPEN. No next experiment at this closeout.

## Previous evidence/framework checkpoint (2026-10-12, HM213)

Actual SOURCE-target assignments now qualify cached mechanism differences,
not just native correlations. A recipient-framework contrast is+2.71378
exact-orbit SD(rank.010/Holm10.100); native body increment+2.25700
(.035/.315). ALL10 adjusted primary ranks>.05: exploratory mechanisms,
not a confirmed psychological mediator or prediction-accuracy gain.
Zero-I retains A contact; foreign whole-V reverses the specific account.
Preserve evidence/framework binding and remaining routes,not one universal vector.
[Theory, results and construction consequences](docs/GRAIN_ANCHOR_CARRIER_THEORY_V1.md).
SAME386source/24panel/2x12/full1024,995 old assignments,0new neural/draws/fit;
12new/32tests,all scientific outputs/seals terminal. Old native-cache difference
kept,not calibrated. Next source-supported measurement construction,not head/r grids.
Goalactive/nojob;original18/100/44OPEN. Mature mathematics,not a new theorem.

## Previous source-anchor checkpoint (2026-10-12, HM212)

The actual A label/author assignment qualifies the old SAME-event source/native
contact beyond other4 binary anchors: +3.10924 exact-orbit SD,199 fixed
references none as extreme,two-sided rank.005/five-primary Holm.025.
All other4 rows and all32 profile counts remain fixed;source views share one
author permutation. Old A action-r.699/.532 is unchanged,not prediction r.
E/N/C/O primary Holm ranks1/.2/1/1;negative/cross-target contacts stay.
[Theory and findings](docs/GRAIN_SOURCE_ANCHOR_ASSIGNMENT_THEORY_V1.md).
386source/24panel,0new neural/API/raw/private/fit/search;12new/30tests,
one literal audit and all stages/seals terminal. This is exploratory source
qualification,not causal traits/unique paths/full fingerprint exclusion.
Next SAME HM202/203 carrier/action inventory,not precision or more references.
Goalactive/nojob;original18/100/44OPEN. Conditional permutation is prior art.

## Previous vector memory checkpoint (2026-10-12, HM211)

Actual16-comment prefixes now have a bank/frame/event-bound resumable memory.
Resetting within-profile weights keeps all32 CURRENT profile scores equal,
but SAME next8 comments change allfive targets. Held RMS.000478-.001605 is
probability difference,not r/AUC. O small log gains do not erase E/C/N/A
negatives. This develops the observation-memory interface,not a new state
sufficiency theorem or two naturally reachable equal-score prefixes.
[Theory and executed findings](docs/GRAIN_VECTOR_MEMORY_THEORY_V1.md).
386source/24cold authors,3balanced8blocks,0new neural/API/fit/search;
12new/33tests,one literal audit,all stages/fresh-process cold once terminal.
Next SAME-event target-qualified action versus source fingerprint inventory,
not memory/bandwidth/rank/score optimization. Goalactive/nojob;18/100/44OPEN.

## Previous target evidence routing checkpoint (2026-10-12, HM210)

The SAME five-target update now separates conditional evidence,other-profile
routing and signed interaction,with all80 hypothetical conditional cells in
the cold interface. O's tiny positive change is chiefly conditional;C bank1
shows conditional/routing cancellation. Original scores/negative signs stay.
Mixed conditional signs in all held authors reflect this declared source law,
not new universal personality axes or an accuracy promotion.
[Theory and findings](docs/GRAIN_TARGET_EVIDENCE_ROUTING_THEORY_V1.md).
386source/24cold authors,0new neural/API/answerfit/search;10new/21tests,
one literal audit,all stages once and terminal. Next same-event source-anchor
and query-action qualification,not derivative/profile-weight/accuracy rescue.
Goalactive/nojob;original18/100/44OPEN. UpstreamE5 remains neural.

## Previous relational diagnostic checkpoint (2026-10-12, HM209)

Paired versus profile-marginal positive source laws now give five target
updates on the SAME full1024D evidence. Common dependence cancels from target
posteriors,not from the observation account. O has small positive held-source
log-score changes in both banks/references;N's balanced reference can reverse
and E/A/C mixed signs stay. No accuracy promotion or recovered neural pathway.
[Theory and executed findings](docs/GRAIN_RELATIONAL_DIAGNOSTIC_UPDATE_THEORY_V1.md).
386source/24cold authors,0new neural/API/answerfit/search;historical scale and
cohorts,not fresh nested CV.11new/43focused tests,one literal audit,all stages
once and terminal. Next same-event target-assignment/observable-anchor
inventory,not bandwidth/r/weight grids. Goalactive;original18/100/44OPEN.

## Previous conditional relation checkpoint (2026-10-12, HM208)

The SAME relation is now addressed by composition, relative expression and
mixed accounts without discarding a component or changing the full score.
Two frozen source template references retain O expression agreement
3.038/3.246e-7 versus coarse composition-only3.884e-10; N's mixed accounts
reduce full agreement and E/C reversals remain. Full five-target rank .340
is unchanged,not a measurement gain or personality-information fraction.
[Theory and executed findings](docs/GRAIN_CONDITION_RELATIONAL_OPERATOR_THEORY_V1.md).
386source/24old contacts,0new neural/API/fit; all stages once and terminal.
Next source-qualified conditional target evidence operation inventory,not
template/condition/EE/r precision grids. Goalactive;original18/100/44OPEN.

## Previous relational mechanism checkpoint (2026-10-12, HM207)

A source-only cross-window target operator now keeps profile-mean, pairing
and mixed accounts separately, with a callable label-free companion field.
386source authors/24historical native-contact authors;0new neural/API/fits.
The five-target pair sum has199-reference upper rank .340,not a universal
pairing promotion. O is a local exploratory candidate (+3.235e-7/rank .015;
native contacts .062/.352 vs stranger -.215/-.088);E/C negative results stay.
These are not human prediction accuracy or population significance claims.
[Theory and findings](docs/GRAIN_RELATIONAL_TARGET_OPERATOR_THEORY_V1.md).
8new/34focused tests,one literal/field audit,all scientific stages once.
Next qualify same-event condition/opportunity and fingerprint alternatives,
not companion/rank/character/accuracy grids. Goalactive/nojob;18/100/44OPEN.

## Previous acquisition checkpoint (2026-10-12, HM206)

Target-directed archive access differs from identity-directed access, but
all5target gains are negative on held authors despite positive source forecasts.
The entropy-only recovery preserves the original failed stage and all scores.
[Theory](docs/GRAIN_TARGET_OBSERVATION_DESIGN_THEORY_V1.md).No rescue grids.

## Previous completed construction checkpoint (2026-10-12, HM205)

A provenance-bound covariance pushforward now reads the SAME existing events
through disjoint/overlapping/aliased grouping programs. Lossless location-law
readings agree; a diagonal dependence-blind reader can change relative target
signs with no new evidence. This is a usable measurement construction,not
accuracy optimization or a new sufficiency theorem. Two declared worlds have
identical12-event mean laws but distinct4/8-event readings; neither is promoted
as identified natural text noise.24historical authors,480reused frames,0neural
calls,14new/28focused tests,all jobs terminal. Original18/100/44 remain OPEN.
See [theory and results](docs/GRAIN_OBSERVATION_PARTITION_THEORY_V1.md).
Next source-supported conditional relations,not Gaussian precision grids.

## Previous completed construction checkpoint (2026-10-12, HM204)

A frozen positive source-vector law now supplies numeric five-target readings,
joint profiles and local gradients after E5 encoding,without application labels
or native answer fits.386source/24disjoint historical apps,480coldframes,
0new neural calls. Local/global field cosines .983-.990 and ESS366-381/386
show near-global reweighting at the fixed scale,not a new nonlinear mechanism.
A native action contacts .686/.465 are NOT human prediction r. Source-linked
probability construction and neural target-conditioned evidence organization
remain separate. [Theory](docs/GRAIN_VECTOR_LIKELIHOOD_THEORY_V1.md),
[plan](docs/GRAIN_VECTOR_LIKELIHOOD_PLAN_HM204.md).
14tests/4PythonPASS,one literal audit;five stages once in7.137s,all jobs terminal.
Next common-observation+reader versus target-conditioned construction,not forced
query-dependent weights or bandwidth/r/fidelity tuning.
Goalactive/nojob;18/100/44OPEN. No API/private/training/Claude/Git/lockbox.

## Previous completed mechanism checkpoint (2026-10-12, HM203)

Keeping recipient B and exchanging only body-access I=V-B preserves A contact
.674/.601 versus native .699/.532,unlike whole-V .178/.085. Covariance amplitude
still falls46.97%/36.34%,with the second change interval crossing zero. This
separates template/evidence/readout and ordering/gain,not personality accuracy.
Original MPS failure retained;one formula-preserving dtype companion finishes
385new+1reused batches in2116.323 total seconds.29tests/one alternate audit;
all jobs terminal. [Theory](docs/GRAIN_BODY_ACCESS_SUMMARY_THEORY_V1.md),
[construction inventory](docs/GRAIN_SUMMARY_TO_MEASUREMENT_CONSTRUCTION_INVENTORY_HM203.md).
Next source-supported measurement construction,not another fidelity grid.
Goalactive/nojob;18/100/44OPEN. No API/private/training/Claude/Git/lockbox.

## Previous completed mechanism checkpoint (2026-10-12, HM202)

With ALL final-row attention probabilities frozen, identical-surface query-tail
V replacement changes SOURCE A contact: native .699/.532, common .722/.543,
foreign .178/.085. Common r increases while geometric covariance amplitude
falls42.386%/42.457%,with both change intervals negative. Higher r is not a
measurement gain. Value-carried sensitivity is distinguished from changed final
routing;task/lexical/position contents and native neural p remain conditions.
290batches/1450inquiries/1579.121s,no fit/grid/retry;18tests/3PythonPASS preseal,
one1440endpoint/45000contact alternate audit;all jobs terminal.
[Plan](docs/GRAIN_RELAY_VALUE_SUMMARY_PLAN_HM202.md),
[fixed-reading summary theory](docs/GRAIN_FIXED_READING_SUMMARY_THEORY_V1.md).
Next inventory same-event body-visible/blind V before a body-induced summary
construction,not another head/layer/suffix/r fidelity grid.
Goalactive/nojob;18/100/44OPEN. No API/private/training/Claude/Git/lockbox.

## Latest completed checkpoint (2026-10-12, HM201)

SAME-natural-evidence all-layer body-to-pre-answer relay cut is complete;
the final endpoint retains direct body reading. Full SOURCE A contacts
.699/.532 become .338/.392;complement contacts .479/.488 become -.107/-.148,
with both conditional covariance-change intervals negative. N pooled positive
contacts persist. These are vector-action/model-response contacts,NOT human
personality accuracy. Vector position must be paired with its reading operator;
generic normalization remains a competing mechanism.
194new batches/970inquiries/1085.798s,no fit/grid/retry;23focused tests,
3PythonlintformatPASS and one numerical audit. All jobs terminal.
[Plan](docs/GRAIN_QUERY_RELAY_CUT_PLAN_HM201.md),
[observation construction](docs/GRAIN_QUERY_RELAY_OBSERVATION_THEORY_V1.md).
Goalactive/nojob;18/100/44OPEN. Next inventory SAME-event relay/carrier/valuation
before conditional-summary construction,not mask/layer/query/r tuning.
No API/private/new training/Claude/Git/lockbox.

## Latest completed checkpoint (2026-10-12, HM200)

On SAME public natural evidence, final-slot body-selector exchange changes
score actions (A RMS=.015185) while retaining SOURCE A contact .699/.532->
.714/.535 and complement .479/.488->.475/.479. Native N/A selection TV=.189223.
This is a mechanism discriminator,NOT personality accuracy optimization.
Content values, preceding body-conditioned query tokens and target reading
remain competing routes;attention addresses alone are not the full carrier.
194actual batches/970inquiries/1045.350s,no fit/retry/cap extension;29tests,
3PythonlintformatPASS and one960account/18000contact alternate audit.
All controls and signs retained;[theory](docs/GRAIN_TARGET_SELECTOR_EXCHANGE_THEORY_V1.md).
Goalactive/nojob;18/100/44OPEN. Inventory existing SAME-event content/query
relay interfaces before a NEWcold construction;no head/layer/intensity grid.

## Previous execution checkpoint (2026-10-12, HM199)

The missing SAME-natural-event five-target interface is now observed. SOURCE
A action contacts new native A at r=.699/.532 and inherited N at -.386/-.370.
These are model-response contacts,NOThuman personality accuracy. A complement
space r=.479/.488 versus retained .236/.124 preserves target-related readings
outside the fixed GRAIN15 interface. Positive query-specific accounts are
descriptive,not proof of independent circuits or exclusion of shared gains.
240new batches/960enquiries/911.079s,oldN240 reused,no fit/retry;31tests and
3PythonlintformatPASS,one alternate audit. All off-diagonals remain.
[Theory](docs/GRAIN_SAME_EVENT_MULTITARGET_THEORY_V1.md).
Goalactive/nojob;18/100/44OPEN. Inventory SAME-event cross-query interventions
to distinguish carrier/gain from target-dependent use,not an accuracy grid.

## Previous execution checkpoint (2026-10-12, HM198)

Sixteen NEW fixed-word-bag records now compare native person-qualified AND/OR
observations with independent soft-score composition.224enquiries/43.608s;
AND expected direction0/4,OR4/4,J1/4;positive product4/4 does not reproduce
the native joint field. Remainder RMS.090627 is NOTpsychometric error or
accuracy. Do not promote this compound query as a joint-personality oracle
or tune its prompt/product. This is a rejected interface construction,
not discovery of LLM logical inconsistency or a new mathematical theorem.
26focused tests/3PythonPASS,one numeric audit,old seals untouched.
[Theory](docs/GRAIN_JOINT_TARGET_PERSON_OBSERVATION_THEORY_V1.md).
Goalactive/nojob;18/100/44OPEN. Retain empirical target law,person/event
qualification and neural answer channel as distinct objects.

## Previous execution checkpoint (2026-10-12, HM197)

Acquisition-conditioned fields now separate fixed-reader evidence changes
from protocol-reader drift on SAME addressed comments.386SOURCE/9264events/
all5targets;local difference RMS.0189-.0284,crossed N coherence-.1548,
E/A/C negative,O weak positive. Top4 recalibration does NOT explain the
source/native connection;close that rescue branch rather than tune it.
24applications/all9native endpoints retained;N deletion contacts
-.0699/-.2008/-.2036 for fixed/protocol/total,NOTpersonality accuracy.
49tests/3PythonPASS,one audit,3preseal prepare failures preserved.
[Theory](docs/GRAIN_ACQUISITION_OBSERVATION_THEORY_V1.md).
Goalactive/nojob;18/100/44OPEN. Source raw/native cue;all48top4 addresses
match but4mask-changed views remain. Missing source token lengths mean
no fabricated length-matched control law. No new model/fit/precision queue.

## Previous execution checkpoint (2026-10-12, HM196)

Reusable propensity and consumable record inventory now have separate
evidence-state laws on IDENTICAL source observations and target anchors.
Singletons agree;480old families from24authors differ by posterior RMS.042272,
with96/2400 prior-relative direction reversals. NOTaccuracy/personalitychange
or a new theorem;finite-inventory application is a counterfactual rival,not
the measured natural sampling law. 42tests/3PythonPASS,one alternate audit.
Prepared metadata incorrectly says2authors;sealed original is retained and
metadata_erratum.json corrects it to24. [Theory](docs/GRAIN_EVIDENCE_SAMPLING_THEORY_V1.md).
Goalactive/nojob;18/100/44OPEN. No new neural/API/training/private material.

## Previous execution checkpoint (2026-10-12, HM195)

An actual directed publication-continuation interface now joins current vector
observations with SOURCE target evidence. The matched comparator preserves
single-current target ANDobservable next-record predictions;differences concern
conditional evidence,not accuracy. 386SOURCE/13124transitions/32profiles/all5.
All-five crossed action account -6.84231e-5,199upper rank.550;E/Opositive,
N/A/Cnegative retained,no universal-law promotion or precision rescue.
30tests/4Python lintformatPASS,one audit;[theory and cold CLI](docs/GRAIN_OBSERVED_TRANSITION_TARGET_THEORY_V1.md).
Goalactive/nojob,18/100/44OPEN,upstreamE5 remains neural.

## Previous execution checkpoint (2026-10-12, HM194)

The three-law source comparison now has a usable frozen author instrument.
120historical held authors/4080unique vector events produce relative readings,
route/within accounts and addressed single/paired evidence actions. No new
labels,LLM reasoning,training,weights or co-batch standardization. UpstreamE5
remains neural;this pair-functional is NOT a full34-event personality posterior.
Route/within signs oppose in52-74authors,not r or an accuracy gain.
27testsPASS,one audit;[theory and cold CLI](docs/GRAIN_PAIR_MEASUREMENT_THEORY_V1.md).
Goalactive/nojob;18/100/44OPEN. This is development/use,not a new theorem.

## Previous execution checkpoint (2026-10-12, HM193)

Three matched observation laws separate routing/conditional marginal selection
from relations within condition pairs. Nothing is removed or recentered.
N within-route action coherence+.297 versus routing+.014;E's positive routing
and negative within/mixed accounts cancel. NOTpersonality r/accuracy gains.
All5targets/4routes retained;the inherited HM192 total stays exactly unchanged.
Venue bits do not encode full actor/volition/semantic opportunity qualification.
9new/44tests/3PythonPASS,one audit,no new model/fit/precision search.
[Theory](docs/GRAIN_ROUTE_RELATION_THEORY_V1.md).
Goalactive/nojob;18/100/44OPEN. Next SAME-event qualified vector action and
observable target anchor,not finer conditions or native-answer fitting.

## Previous execution checkpoint (2026-10-12, HM192)

Aggregate two-event updates do not store a386-source-person catalogue.
The SAME386source/32profiles/203-183folds are crossed with disjoint9/8event
subsets of both17-event windows. All5within-bank actions recur;cross-person
E/N/A/O positive,C negative. Primary+.000267834,199matched upper rank.120;
keep clues but do not promote a universal action bank. O coherence+.286 is
NOTpersonality r. Fullprofile/singleton laws and all4condition blocks stay.
9new/35tests/3PythonPASS,one audit,no new model/cold CLI/answer fitting.
[Theory](docs/GRAIN_TRANSFER_UPDATE_THEORY_V1.md).
Goalactive/nojob;18/100/44OPEN. Next distinguish person-specific update laws
from a coarse alphabet mixing observable qualifications,not precision rescue.

## Previous execution checkpoint (2026-10-12, HM191)

Present target reading and future-evidence update state are separate objects.
Full32-profile posterior plus next8-event law stays equal in all40 source-law
witnesses,while one-event targets differ .070729-.160116. Even ALLone-step
profile/next-law responses stay equal in180two-event witnesses with gaps
.017532-.098663. Positive counterfactual weights,not realized histories or
accuracy gains;their sign is construction-defined. Target-evidence association
is now an executable interface,replayed on480oldstreams/3456events;it is NOT
a closed history compressor.386 distinct empirical laws are not personality
types.8new/51tests/3PythonPASS,one audit,no native fitting/new model/cold CLI.
[Theory](docs/GRAIN_TARGET_ASSOCIATION_MEMORY_THEORY_V1.md).
Goalactive/nojob;18/100/44OPEN. Next transportable association law,not more
precise catalogue, polynomial/rank grid or teacher-fidelity rescue.

## Previous execution checkpoint (2026-10-12, HM190)

Source population geometry and native response laws are separate objects.
Frozen same-event N/U contact r=-.298618 (199 upper rank.840), same-reader
dispersion/count V+.433226;24oldauthors retained,14completeviews/11authors.
Deletion exactly includes choice change,survivor normalization and removed
pairs;their natural contact r=-.388137/-.307887/+.003005. This describes OUR
fixed mathematical observer,not LLM attention mediation or human accuracy.
Keep V and source HM189 evidence;STOP K sign/weight rescue or fitting native
answers.7new/33tests/3PythonPASS,one audit,no new model or cold interface.
[Theory](docs/GRAIN_DISTINCT_EVENT_TARGET_CONTACT_THEORY_V1.md).
Goalactive/nojob;18/100/44OPEN. Next qualified target-response mechanism,
not more precise source calibration. No next queue has started.

## Previous execution checkpoint (2026-10-12, HM189)

Distinct-event geometry retains the choice/response pairing clue without
self-products alone:registered K_U=+1.69524e-8,199 upper ranks.005/.010/.005
for pairing/profile/condition references. SAME386authors/15D/two12comments;
matched support170/186views/124both. M=U+V and two negative cross terms
(-4.11595e-9 total) remain. Different events are not automatically independent;
all356indefiniteU operators are retained,not clipped into personality axes.
No prediction tuning or new cold deployment;6new/34tests/3PythonPASS.
[Theory](docs/GRAIN_DISTINCT_EVENT_GEOMETRY_THEORY_V1.md).
Goalactive/nojob;18/100/44OPEN. Next SAME-event target-action/interface inventory,
not count/rank/weight/precision rescue. Mature math,not a transferred theorem.

## Previous execution checkpoint (2026-10-12, HM188)

Choice, displacement geometry and coupling are separate fixed-reference
observations on SAME386SOURCE/two12-comment views,not a predictor grid.
Registered J(full)-J(product)=+2.24311e-8,pairing upper rank.300.
The joint-minus-product field has a separate exploratory recurrence clue
(+1.93485e-8,.025);do not substitute it for net enhancement.
Keep coverage and all16signed cross terms;missing geometry is null,not neutral0.
182cells/308movableauthors;choice/geometry/product pairing ranks are invariant.
480old frames/40880readings,232missing;11new/41tests/4PythonPASS;no new models.
[Theory](docs/GRAIN_CHOICE_GEOMETRY_COUPLING_THEORY_V1.md).
Goalactive/nojob;18/100/44OPEN. Next common conditional displacement versus
author response versus count-linked estimation,SAME-event inventory first;
no net-score/rank/weight/precision rescue. Mature math,not a transferred theorem.

## Previous execution checkpoint (2026-10-12, HM187)

Conditional shape now has a source-constructible cold observation interface.
On SAME386authors/two12-comment views/fixed15D span,it recurs above condition-
count-matched strangers(+1.17509e-7,tail.010),but the all-five target primary
is negative(-3.46299e-8,.985/.995),not a promoted personality bank.
The prelisted D=(1-2p)B choice-displacement account has an exploratory positive
target SUM(+3.70189e-8,.010/.005),not confirmation of all five traits.
Separate post-outcome traceless geometry supplies a direction-specific clue;
pooled covariance relink ranks are invariant/uninterpretable float-order artifacts.
All components remain.480old coldframes/86720values,232missing contrasts,
142dispersion-supported;15new/41tests/6PythonPASS,same-agent alternate audit.
[Theory](docs/GRAIN_CONDITION_SHAPE_OBSERVATION_THEORY_V1.md).
Goalactive/nojob;18/100/44OPEN. Next p modulation versus B geometry and SAME-event
target qualification,not precision/rank/weight rescue;no new model/API/train.

## Previous execution checkpoint (2026-10-12, HM186)

Condition-expression pairing is an explicit author observation beside vector
level and condition prevalence,not text/context deletion. SAME386numericSOURCE
and fixed203/183author folds;all five targets/full-retained-complement kept.
Primarypairing+8.25712e-7,label/relink tails.430/.435:not promoted or tuned.
N positive secondaryclue.095/.025 remains exploratory;C/O negatives retained.
The condition is coarse TOP20venue,not a full situation or causal response.
480old coldframes/101280values;232unobserved deltas stay missing,notneutral0.
17new/45focusedtests,4PythonPASS;alternate max8.07e-17,sameagentnotblind.
[Theory](docs/GRAIN_CONDITION_PAIRING_OBSERVATION_THEORY_V1.md).
Goalactive/nojob;original18/100/44OPEN. Next SAMEevent qualification/target action,
not pairing/precision/granularity rescue;no new model/API/private/train.

## Previous execution checkpoint (2026-10-12, HM185)

The complete five-target SOURCE atlas constructs32 modes and80conditional
edges/view from one bank. Its mathematical reconstruction works,while the
cross-author joint primary is -4.081652e-5(exchange tail .565). Within-family
cross-view recurrence is +.002982116:stable author repetition is a different
estimand from transferable target structure. All31 within-family modes are
positive,but only16/31 across authors. No promotion or fold/order/rank rescue.
386SOURCE/32profiles,fixed203/183folds;480historicalframes/325440coldvalues,
9new/28focusedtests,4Pythonlint/format PASS;0newmodel/API/answerfit.
[Theory](docs/GRAIN_JOINT_TARGET_OBSERVATION_ATLAS_THEORY_V1.md).
Goalactive/nojob;original18/100/44OPEN. Next event-qualified target evidence
and conditional realization,not profile-mean or prediction optimization.

## Previous execution checkpoint (2026-10-12, HM184)

The frozen GRAIN15 linear interface now has source-qualified target companions.
On SAME natural comments,N query semantic deletion contact is r .353 retained,
.421 complementary(full.571). Whole endpoint patch contacts oppose each other:
.283/-.222(full-.058). Different actions are not one precision-tuning target.
All5SOURCE targets/4reference components remain;matchedN full contact.437/.400.
Squared-norm retention.076684 is geometry,not personality information;this does
not judge all nonlinear/tensor GRAIN observations.120source+3queryfields,
480cold/59040values;9new/43tests,4Python lint/format PASS.
[Theory](docs/GRAIN_TARGET_OBSERVATION_COMPLEMENT_THEORY_V1.md).
No new model or native fit. Goalactive/nojob;original18/100/44OPEN.
Next inventory SAME-event multi-target semantic/source companion relations.

## Previous execution checkpoint (2026-10-12, HM183)

Source-law updates retain BOTH author sampling and conditional evidence laws,
not an unqualified personality-vector motion. All32profile masses remain fixed,
while individual author masses change. Their E update projections .621-.696
and N .261-.287 are operational contributions,not psychological fractions.
Negative cross-view updates coexist with positive unchanged natural target
states(E .549,N .681). A response is not the state it changes.
All6actions/5targets/4laws;960fields cold-read240frames/230400values,
42missing opportunities kept.10new/36tests,4Python lint/format PASS.
[Theory](docs/GRAIN_SOURCE_SAMPLING_UPDATE_THEORY_V1.md).
No new model,accuracy grid or native fit. Goalactive/nojob;18/100/44OPEN.
Next fixed-reader evidence action versus source-calibration update on SAME events.

## Previous execution checkpoint (2026-10-11, HM182)

Conditional target readers retain all other-label profiles and shared reference.
Global contrast cos .934-.989;32/160local directions oppose the global field,
79/80same-condition cross-view edges positive. These are not80psychological
factors. Native N contact .065/-.116 remains weak. Original float64 reporting
failure is preserved; compatibility continuation retains identical coefficients.
[Theory](docs/GRAIN_CONDITIONAL_TARGET_READER_THEORY_V1.md).

## Previous execution checkpoint (2026-10-11, HM181)

HM181 lifts source target actions to SAME observed conditional vectors,without
fabricated text/vector corners. Coarse isolation survives,but40/40fine cross-
target moments change in each first/pair/triple sector. Joint moments are not
target-posterior changes or causal personality interventions. All15coordinates
and4096tensor terms retained;E5 all1024role-first moments checked separately.
SOURCE386/two4+4+4views;five functions cold-read240inputs/2400values using
vectors only,42missing triple opportunities kept. Source-view matching cosines
E/N/A/C/O=-.512/-.276/+.048/+.426/+.191;no sign alignment or best-view selection.
Separate post-outcome native N contact ordinal cosines+.079/+.072;not replacement.
13new/36focusedtests,6Pythonlint/format and alternate-form audit PASS;not blind.
[Theory](docs/GRAIN_ACTUAL_VECTOR_OBSERVER_THEORY_V1.md).
Next source-supported conditional target reader,not kernel/template/step or
precision rescue. Goalactive/nojob;18/100/44OPEN;upstream encoder remains neural.

## Previous execution checkpoint (2026-10-11, HM180)

HM180 adds a source-supported three-evidence operation preserving GAB/GAC/GBC/
ABC margins. Each of five target components leaves the other four readouts
unchanged.386SOURCE/32profiles;no new model,raw text,application labels or fit.
The initial maximum-entropy constructor FAILED10000sweeps;failure retained.
A separately planned one-step finite cube action preserves support and has an
explicit entropy-increase bound,not an optimum or complete Markov basis.
Fixed author folds:13/20negative,7positive Brier differences;pooled7negative/
3positive,maxabs4.79e-7. No accuracy promotion or entropy-step rescue.
480cold inputs,4720/4800finite values,84no-triplet inputs;all missing cases kept.
23new/49focusedtests,4new Python lint/format and alternate arithmetic audit PASS.
[Theory](docs/GRAIN_TERNARY_TARGET_ACTION_THEORY_V1.md).
Next source-supported action lift to SAME actual vectors,not fabricated corners.
Goalactive/nojob;18/100/44OPEN;upstream encoder remains neural.

## Previous execution checkpoint (2026-10-11, HM179)

HM179 adds exact all-increasing-valuation bounds,not a best-score search.
N-specific author-mean [-.072398,+.018210] is scale-dependent;view0 is universally
positive and view1 negative. A separate frozen-source crossing keeps view1
negative under both SOURCE fields;view0 is positive or mixed. The next missing
link is condition-indexed target interpretation,not greater vector precision.
24authors,one native N query;all5 SOURCE targets and negatives retained.
17new/67focusedtests,5Pythonlint/format and alternate finite audit PASS.
[Theory](docs/GRAIN_ORDERED_TARGET_LINK_THEORY_V1.md).
Goalactive/nojob;18/100/44OPEN;0newneural/API/private/train,no favorable-scale fit.

## Previous execution checkpoint (2026-10-11, HM178)

HM178 built SOURCE6+6 fields for SAME12-comment native inputs,not a false join
with17+17 observations. SOURCE target meaning,response distribution and valued
scalar are distinct;N-specific ordinal cosine -.180 but all9 odds positive.
480cold/7200values,50focusedtests,no new neural calls or application labels.
[Theory](docs/GRAIN_SAME_EVENT_CONTEXT_ACTION_THEORY_V1.md).
Post-outcome exact readout decomposition retains the negative link;old seals kept.

## Previous execution checkpoint (2026-10-11, HM177)

HM177 preserves every profile's single-event meaning,condition-pair masses AND
the pooled two-event distribution while separating common association from its
target-profile assignment. SAME386SOURCE/32profiles/17+17windows;199fixed
author-exchange tails KL.955,E/N/A/C/O=.950/.015/.145/.740/.935. N has one
exploratory aligned relation field,not uniform effect or improved accuracy.
All120old held authors cold-scored with no outcomes,1800values supported.
13new/31focusedtests,5Python lint/format and alternate pair/law audit PASS.
[Theory](docs/GRAIN_JOINT_RELATION_TARGET_MEANING_THEORY_V1.md).
Goalactive/nojob,18/100/44OPEN. Next SAME-family joint-unit/action inventory;
do not glue old12-comment native patches to17+17-event fields or tune N r.

## Previous execution checkpoint (2026-10-11, HM176)

HM176 adds an actual disjoint-window joint law beyond full Big5 binary profiles.
386 SOURCE authors,17+17 identified events,profile/distinct-author/same-author
laws with identical singleton marginals. Matched199late-author exchange tails:
all.005;E/N/A/C/O=.060/.045/.010/.185/.045. Choice and conditional expression
remain separate;negative cross eigenvalue is retained.120old held authors are
cold-scored without outcomes,1800pair-target values supported. These are pair
expectations,NOT whole-history posteriors or accuracy gains.18new/37focusedtests,
5Python lint/format and alternate observed-pair audit PASS;all commands terminal.
[Theory](docs/GRAIN_CROSS_WINDOW_AUTHOR_RELATION_THEORY_V1.md).
Next SAME-evidence target-specific joint valuation,not recurrence/precision grids.
Goalactive,nojob;original18/100/44OPEN;upstream encoder remains neural.

## Previous execution checkpoint (2026-10-11, HM175)

HM175 retained full five-target priors/singleton values while pooling author
profiles. Context reversals44/320 versus85shared-author,nonmonotonic changes.
Within-profile covariance was retained rather than removed as noise.
[Theory](docs/GRAIN_TARGET_PROFILE_DEPENDENCE_THEORY_V1.md).
HM176 now distinguishes this pooled geometry from disjoint-window relation.

## Previous execution checkpoint (2026-10-11, HM174)

HM174 adds an explicit SAME-event joint-evidence law without changing singleton
target meaning. Native9-axis digit log odds have composition RMS.564nats across
48/48 nonzero views;24-author-mean RMS.393. This is not onlysoftmax curvature,
but does not uniquely identify a shared-author mechanism. SOURCE64contexts x5
give85 increment sign reversals,not human change or accuracy. SharedNprobability
composition r=.171,not promoted. Mean-model roundoff correlations are explicitly
undefined in post-outcome notes;frozen CSV/science unchanged.
[Theory](docs/GRAIN_CONTEXTUAL_EVIDENCE_COMPOSITION_THEORY_V1.md).
480cold families/25new/52focusedtests/5Pythonlintformat/alternate audit;0newmodel
calls or native fitting. Next SOURCE target-profile/fingerprint law inventory;
no posterior temperature/rank/prior rescue. Goalactive,nojob,18/100/44OPEN.

## Previous execution checkpoint (2026-10-11, HM173)

HM173 connects SOURCE Big5 meaning to historical natural-comment deletion and
query-end vector patches on the SAME24 authors;386 nonpanel source calibrators.
Signed query semantics relates to natural deletion r=.571 but whole patch=-.058;
SOURCE Neuroticism=.135 natural and .360 patch(CI[-.034,.664],absolute signs11/23).
Different action/meaning layers,not accuracy promotion or complete causal proof.
Cross-target A inverse links,permutation,raw secondary and all contrasts remain.
[Theory](docs/GRAIN_SAME_EVENT_TARGET_ACTION_THEORY_V1.md).
38tests/4Pythonlintformat/alternate replay;0newneural/API/train/private raw reads.
Mask-view inventory correction4/48 is documented without changing the frozen
plan or rerunning results. Next same-event target specificity/shared evidence
and source-supported action composition inventory,not a precision grid.
Goalactive,nojob,original18/100/44OPEN.

## Previous execution checkpoint (2026-10-11, HM172)

SAME624 author target functions now pair with directed publication-event laws.
HeldE ordered r=.378/.274;fixed-bag/end=.400/.271;extra cycle=-.054/-.024.
Publication chronology is not token/attention movement.49tests/all5 targets,
0newneural calls;no order/cycle rescue.
[Theory](docs/GRAIN_SOURCE_TRAIT_PATH_THEORY_V1.md).

## Previous execution checkpoint (2026-10-11, HM171)

HM171 orients the unchanged HM170 author-event family using existing Big5-only
OOF source labels. Held Extraversion r=.385/.260;validation=.299/.172,source-half
direction cosine=.740. Retain choice and within-condition expression. Anonymous
reliability is not target meaning:Agreeableness continuity=.806 with negative
trait links,Openness does not beat the fixed permuted-source diagnostic.
[Theory](docs/GRAIN_SOURCE_TRAIT_OBSERVATION_THEORY_V1.md).
Supervised source calibration,not intrinsic unsupervised trait discovery or
accuracy promotion;source binary-group positivity is constructed,not validation.
All5 targets/roles/windows retained;exact author/label join,1248 cold windows.
51tests/5Pythonlintformat/alternate audit PASS,CPU.148s,0newneural/API/train/raw
questionnaire reads. Standard Bayes/density-contrast tools,new same-family
measurement connection. Goalactive,nojob,18/100/44OPEN;next SAME-event qualified
action/target interface inventory,not r/cutoff/coordinate/kernel grids.

## Previous execution checkpoint (2026-10-11, HM170)

HM170 connects a source-observed conditional law to author-relative cold scores
on624 natural authors,without a predictor grid. Source403;validation101/held120;
all1248 windows supported. Held early-score/later-observed r .414/.810/.582;
score continuity .702/.814/.647. The anchors are recorded venue/anonymous vector
coordinate continuity,not psychology. Keep condition-choice and conditional
composition;exact-venue comparisons and all negative cells remain visible.
[Theory](docs/GRAIN_OBSERVED_AUTHOR_FUNCTION_THEORY_V1.md).
37tests/5Pythonlintformat/alternate audit PASS,0newneural/API/train/private
reads,CPU.409s. Standard probability mathematics,new executable connection,
not a novel theorem. Stop r/cutoff/dimension grids;next SAME-event target anchors.
Goalactive,nojob,original18/100/44OPEN;old failures/seals retained.

## Previous execution checkpoint (2026-10-11, HM169)

HM169 constructs signed source-event/group action ledgers on the SAME matched
article observations in three fixed views. Blocked probability-even evaluation
dependence tail ranks GRAIN/input/block16=.130/.020/.005,but full directed
correspondence is positive6/8,3/8,5/8;source blocked tails all>=.160. Dependence
does not identify polarity or source transport. Block16 planning-known E within
+.673/between-.650/full-.630 is a signed source-composition opposition,not a
precision defect. Preserve both,all conditions,order fields and native units.
[Theory](docs/GRAIN_SIGNED_SOURCE_ACTION_OBSERVATION_THEORY_V1.md).
POST-OUTCOME42source/108application/54pairs;7refusals/105truncations retained.
0newforwards/fit/API/train/private;CPU.488s,27tests/4Pythonlintformat/alternate
audit PASS. No human personality or new mathematical theorem claim. Goalactive,
nojob,18/100/44OPEN. Close encoder/kernel/distance/precision grids;next build a
qualified oriented observation family and author composition,not a higher score.

## Previous execution checkpoint (2026-10-11, HM168)

HM168 constructs the SAME email->diary operation on source/application bodies;
all864 application starts have protocol support, versus0 shared old operations.
Full probability-even action correspondence is positive6/8 but weak(-.115..+.219),
within2/8;none of the six positive full cells exceeds all five relinks. Response
level is not a universal context-change action. Keep all within/between/order
accounts;stop task/prompt/covariance precision repair.
[Theory](docs/GRAIN_SOURCE_OBSERVATION_ACTION_THEORY_V1.md).
1056new inputs/144exactsource reuses/33batches/432.985s;54pairs,40focusedtests
and alternative arithmetic. Destination outcomes already known,not untouched
validation. Goalactive,nojob,18/100/44OPEN;HM165 stayspartial. Next inventory
representation/event-relation loss versus source observation-family support
must change construction,not fidelity. No new mathematics/human accuracy claim.

## Previous execution checkpoint (2026-10-11, HM167)

HM167 changes only retained task context at the SAME article body.50/432 paired
response gaps reverse;log-odds gap-change RMS .208 cannot be reduced to a shared
output offset.21 source-only function accounts and108 numeric cold readings
were sealed before864 new application inputs. Common within social linkage is
positive(.440/.458/.557/.466),but delta transport5/8evaluationnegative.
Response level and context-change action are different construction objects.
[Theory](docs/GRAIN_OBSERVATION_INDEXED_RESPONSE_THEORY_V1.md).
1056new native inputs/33batches/419.637s,54pairs complete,33focusedtests and
alternate arithmetic. Model counterfactual histories include position/genre
changes;not human trait accuracy or a new mathematical theorem. Goalactive,
nojob,18/100/44OPEN;HM165 stays partial. Keep all conditions/order/components
and old seals. Next SAME-unit source-supported transition construction needs
a new finite plan,not precision tuning or old queue recovery.

## Previous execution checkpoint (2026-10-11, HM166)

HM166 compiles actual source-response cross-moments into a numeric-only GRAIN
program, freezes108 cold readings, then observes864 new choice inputs in344.830
model seconds. All54 pairs complete. Full probability-even witness aligns
negatively in all8 evaluation cells;within-condition social functions align
positively(E .413/.409,N .517/.397),with opposing between terms. Development
and planning disagreements remain;no component is selected as a final scorer.
[Theory](docs/GRAIN_RESPONSE_FUNCTION_CONSTRUCTION_THEORY_V1.md).
Responses are opportunity-specific model laws,not human personality accuracy.
Source42/E-only prefix;HM165 staysPARTIAL_BUDGET.39tests/alternate arithmetic,
Goalactive,nojob,18/100/44OPEN. Next same-body context intervention,not another
Ridge/inverse/precision grid. Primary seals and failed companion output retained.

## Previous execution checkpoint (2026-10-11, HM165)

HM165 connects historical generated article bodies to new self-choice protocols,
crossing current persona policy with text history. Neutral-policy history shifts
free/required social choices +.039841/+.035245 in the captured E prefix. Keep
output-link curvature separate from response interaction, and order-even/odd
fields together;these are not new psychological factors or personality accuracy.
[Theory](docs/GRAIN_WRITER_RESPONSE_OBSERVATION_THEORY_V1.md).
**PARTIAL_BUDGET:**1184/5904 inputs,168/864 complete tables,21/108 pairs;
source program/cold application/N not executed.37batches/493.199781modelseconds,
no cap renewal/retry/private/API/training.39focusedtests and alternate replay.
Goalactive,nojob,18/100/44OPEN. Preserve all primary seals;do not restart source
or replace the original full scope with this prefix. Next step is an explicit
finite vector-to-observed-response construction,not another fidelity grid.

## Previous execution checkpoint (2026-10-11, HM164)

HM164 constructs observed expression anchors from the actual702 historical
generated article bodies and their SAME cached vectors. Source-only cross-
moments do not fit persona labels or model answers. Some first-person witness
directions correspond under new tasks,but social/worry forms are context-sensitive
or sparse;actual raw-count reversals exist before any vector scorer. Retain
within AND between condition terms and signed opportunity accounts. This is
an operational text-observable interface,not a new personality scale/theorem.
[Theory](docs/GRAIN_OBSERVED_EXPRESSION_MEANING_THEORY_V1.md).
CPUonly,0newmodel/private/API/train calls;Goalactive,nojob,18/100/44OPEN.
The HM162 same-event author endpoint bridge is stillOPEN;do not stitch different
worlds by endpoint type. No more dictionary/predictor/fidelity grids.

## Previous execution checkpoint (2026-10-11, HM163)

HM163 finds a same-report edit composition defect despite exact individual
inversion. Both local update families have32/32 nonzero attribution loops;
adding marginal components does not repair the mixed-support incompatibility.
An implemented shared-sector potential compiles coherent edit paths while its
local version remains incomplete. Separate coherent operations,full evidence
correspondence,and source-supported author meaning.
See [report-edit consistency theory](docs/GRAIN_REPORT_EDIT_CONSISTENCY_THEORY_V1.md).
Finite CPU6.798seconds,zero new neural/API/private/train calls;direct-corner
replay verified. No human-dynamics or personality-accuracy claim. Goalactive,
nojob;original18/100/44OPEN. Close this loop/support branch;the same-event
observable-author meaning bridge remains open.

## Previous finite checkpoint (2026-10-11, HM140)

HM140 adds a tested relative-author conditional-choice interface to the frozen
GRAIN vector dictionary without fitting native teacher targets. Under its stated
response law, common menu bias cancels; personal-context effects can exactly
imitate stable author contrasts. Full15 source geometry has rank12/null3, while
the numerical posterior example is explicitly2D, not a full personality model.
See the [conditional author-comparison theory](docs/GRAIN_CONDITIONAL_AUTHOR_COMPARISON_THEORY_V1.md).
324 declared-world profiles/108 law enumerations replay,60 tests/3 Python checks
pass,0 new neural calls/no job. Goal active, full scope open. Keep this as one
expression channel alongside composition/state/path work; next test event/offer
qualification and personal-context mechanisms, not scoring-accuracy grids.

## Previous finite checkpoint (2026-10-11, HM139)

HM139 separates preserving source contrasts from constructing a reusable target
action. Real and random30-dimensional conditional dictionaries both interpolate
24 source contrasts. On96 fresh expressions, real context has action cosine.183
but error1.245 times the zero-action reference; new wording banks disagree. An
outcome-free audit gives6 unidentified coefficient directions in each conditional
dictionary. This is not a human personality correlation or a new SVD theorem.
See the [source/action transport theory](docs/GRAIN_SOURCE_CONDITIONAL_ACTION_TRANSPORT_THEORY_V1.md).
1344 actual endpoints, cold-before-native seals and69 focused tests verified.
Primary code lint/format passed; sealed companion retains one style warning.
No job; goal active, full scope open. Stop tuning this minimum-norm extension;
retain conditional accounts and develop qualified event-to-target operations.

## Previous finite checkpoint (2026-10-11, HM138)

HM138 distinguishes context-mixing loss from within-context higher-order claims.
Corpus- or wording-associated joint first moments resolve the9 HM137 mean-fiber
directions on the restricted24-direction support. Two reader programs share a
tiny, fact-expectation-neutral actor-trait account action on a1-dimensional
remaining fiber, but broader response-functional agreement fails. These are
finite interface findings, not new human factors or natural-text sufficiency.
See the [context-associated account theory](docs/GRAIN_CONTEXT_ASSOCIATED_ACCOUNT_THEORY_V1.md).
0 new neural calls/fits;420 rows/111 positive-law pairs replay,17 focused tests,
3 Python Ruff check/format pass. Goal active, full scope open, no job. Preserve
condition association and choice mass; construct qualified target operations
on new evidence, not another reader/rank/precision search.

## Previous finite checkpoint (2026-10-11, HM137)

HM137 compares the deployed frozen15 anonymous GRAIN coordinates with the native
target observer on the identical96 public histories. Mean-only accounts leave
9 conditional-law directions hidden while all material/b/c margins are fixed;
every original trait/fact/program/actor/unit column has a separate positive-law
witness. Full second moments resolve this restricted24-direction fiber, not all
natural text or psychological truth. This is a joint-organization mechanism,
not accuracy optimization or a new linear-algebra theorem. See the
[conditional account theory](docs/GRAIN_CONDITIONAL_ACCOUNT_GEOMETRY_THEORY_V1.md).
96 E5 evaluations/12 batches,0 target fits/new Qwen; numerical replay and54 tests
pass. No background job; full goal remains open. Keep joint conditional evidence
and qualified target operations separate; no CKA/rank/prompt rescue grid.

## Previous execution checkpoint (2026-10-11, HM136)

HM136 compared all96 sealed causal/availability bodies under the normal full
reader and the prior H-only program, with identical queries/model/token support.
Conditional operations survive, but their field and factual mixing depend on
the reading program. Positive evidence-account comparisons can reverse, so a
different reader is not automatically a more accurate instance of one measure.
The [observation-program note](docs/GRAIN_OBSERVATION_PROGRAM_THEORY_V1.md)
binds encoder/query/access-recursion/composer/reference as one construction.
108 actual batches/1512 endpoints, numerical replay and48 focused tests pass.
No fit, new materials, API/private data, training or publication. No background
job; parent goal active, full scope open. Stop mask/prompt/fidelity rescue and
check existing target-conditioned evidence composition before another mechanism.

## Previous execution checkpoint (2026-10-11, HM135)

HM135 tests unchosen-option availability while the performed act and voluntariness
remain fixed. An internal conditional operation exists, but non-actor effects
are larger and unchanged action facts move. The simple relative-choice diagnostic
pattern is not supported across the two wording banks. The
[offered-set observation note](docs/GRAIN_OFFERED_SET_OBSERVATION_THEORY_V1.md)
keeps real opportunities separate from proposed alternatives and reader scores.
196 actual batches / 2744 endpoints, full numerical replay and33 focused tests
passed; no fit, training, API/private data or publication. No background job
remains; parent goal active, original full scope open. Stop fidelity/wording rescue;
new experiments must distinguish diagnostic meaning, not merely alter a score.

## Previous execution checkpoint (2026-10-11, HM134)

HM134 tested how a later chosen/assigned causal clarification changes native
behavioral trait judgments. Conditional K/V operation exists, but it also moves
the non-actor's judgment and unchanged action-fact readings. The
[diagnostic observation note](docs/GRAIN_DIAGNOSTIC_OBSERVATION_THEORY_V1.md)
therefore separates recognized evidence, the vector observer and a psychological
observation likelihood; teacher-score fidelity is not the next objective.
196 actual batches / 2744 endpoints and32 focused tests passed, with no fit,
training, API/private data or publication. No background job remains. Parent
goal active, original full scope open; numerical control PASS is not a claim of
human personality validity or global novelty.

## Historical execution checkpoint (2026-10-09)

The finite HM61 mixed-evidence composition experiment completed 128 accounts /
768 passive local readings. Most response is additive, but interactions also
exist before the answer-probability link; copying higher-order source terms does
not improve aggregate transport across the two material families. This is an
observation-law result, not new human personality accuracy. The
[evidence-to-measurement bridge](docs/GRAIN_EVIDENCE_COMPOSITION_AND_MEASUREMENT_BRIDGE_V1.md)
keeps vector observations separate from author, condition-response and state
parameters. Parent goal active, original full scope open, no background job.
No reader-fidelity rescue, API/private data/training or publication was performed.

## Historical execution checkpoint (2026-09-12)

The user authorized [predecessor integration I0-I4](docs/GRAIN_PREDECESSOR_INTEGRATION_STAGE_V1.md).
The [first execution report](reports/grain_vector_mechanisms/PREDECESSOR_INTEGRATION_REPORT_V1.md)
covers 624 source authors, eight local references, label-blind structure checks,
and standard process/shared-structure estimators. [Method cards](docs/GRAIN_PREDECESSOR_METHOD_CARDS_V1.md)
separate inherited methods, local adaptations, and open gaps. The E5 adapter's
0.6 item threshold rejects no candidates: calibration precedes further fusion;
this is not a negative result for native SIMPA. The scoped stage remains active;
old queues, lockboxes, and MEPS training remain excluded.

## Planning record before authorization (2026-09-12)

Start with the [scientific target and research program V5](docs/GRAIN_SCIENTIFIC_TARGET_AND_RESEARCH_PROGRAM_V5.md)
and [four additional Codex/Claude rounds](docs/GRAIN_BREAKTHROUGH_SEMINAR_SYNTHESIS_20260912.md).
The single publication objective is a reusable methodology for constructing
text-based personality, behavioral-tendency and state measures. Its test is
whether common construction rules yield interpretable, psychologically valid
local measurement demonstrations across different observation settings, not
whether one predictor or LLM reader works. The candidate scientific advance is
target-linked person-context response structure that predicts which evidence or
observation changes improve measurement. Meaningful interactions are retained,
not forced away for invariance. The [source dossier](docs/GRAIN_BREAKTHROUGH_SOURCE_DOSSIER_20260912.md)
compares existing selection/interaction IRT, semantic measurement and mathematical
tools. GRAIN and vector-path methods remain early prototypes to improve or rebuild.
Begin with G0/G1: specify the additional contribution and test mechanism worlds,
then develop the architecture and local constructions. Shared procedure, comparable
constructs and a common numeric scale are separate claims. V4 and older plans are
background. This is an agreed research direction, not established novelty;
experiments await user authorization.

Research execution is paused at completed pass79/NEXT90; NEXT91 has not run.
The user requested a whole-project retrospective and a finite completion plan,
not another experimental iteration. Start with the
[system history and architecture](docs/GRAIN_SYSTEM_RETROSPECTIVE_AND_ARCHITECTURE_20260911.md),
[completion plan](docs/GRAIN_COMPLETION_PLAN_V1.md),
[literature map](docs/GRAIN_COMPLETION_LITERATURE_MAP_V1.md), and
[read-only Claude review packet](docs/GRAIN_COMPLETION_REVIEW_PACKET_V1.md).
The plan awaits user execution authorization. It separates GRAIN measurement,
native-model mechanism, and independent text-to-score computation; none substitutes
for the others. Historical results below remain unchanged.

## Historical whole-system logic integration (2026-09-10)

Earlier milestone: the [fifteenth finite pass](reports/grain_vector_mechanisms/MATERIAL_GEOMETRY_LOGIC_REPORT_V1.md)
separates same-material spread from alignment. Openness/F03 alignment links to
self-report at r=-.272, compared with .044 after a fixed pairing shift and .009
for the spread product. Agreeableness query spread has a separate r=.224 link.
A reusable author/view cross-covariance operator C now gives all local compiled
query values through Cw:828 matrices,15,804 values, replay error1.11e-16.
These are exploratory fixed-E5 interface results, not a full native-model closure.
64 scoped tests and9 exact replays pass, with no new fits or neural calls.

The [fourteenth finite pass](reports/grain_vector_mechanisms/SAME_MATERIAL_INTERPRETATION_REPORT_V1.md)
joins frozen GRAIN slices and query-functional readings on the same9,165 comments
from276 existing source authors. T/F/F02 within-material correlation is-.297.
Simple salience weighting shows no general gain, while Openness/F03 signed
co-variation links to self-report at r=-.264 (BH p=.0175 across180 exploratory
links), compared with its unweighted mean r=.076. The new object is local joint
variation, not an automatically improved predictor. A source-backed research
interpretation schema keeps evidence addresses and fixed scores separate from
candidate explanations; no clinical/LLM coding run is implied.46 scoped tests and
seven exact replays pass; no new neural calls, participants or release changes.
The [thirteenth pass](reports/grain_vector_mechanisms/ACTION_GEOMETRY_LOGIC_REPORT_V1.md)
and its conditional-action/input-dependency questions remain part of the mainline.
The [active ledger](docs/GRAIN_LOGIC_RESEARCH_GOAL_V1.md) records the remaining
construction and input-dependency questions, not an exhausted theory claim.

The [logic atlas](docs/GRAIN_SYSTEM_LOGIC_ATLAS_V1.md) now connects 31 explicit
inference edges across the measurement, model-query and interpretation systems.
The [first empirical review](reports/grain_vector_mechanisms/SYSTEM_LOGIC_REVIEW_V1.md)
compares 1,530 level-specific associations and 162 coordinate re-expressions,
without new neural calls. Same-level T/F comparison distinguishes F02 mean
linkage to the model (r=-.548) from F02 dispersion linkage to self-report
(exploratory r=.375; model-level r=.073). Existing native intervention mainly
measures a common unit response. That remains compatible with a useful shared
axis. The [next actual-material test](reports/grain_vector_mechanisms/NATURAL_TRANSPORT_LOGIC_REPORT_V1.md)
now finds fixed query-function/native deletion response r=.886 (T/F) and .681
(neuroticism) on12 source-disjoint authors. Historical GRAIN changes transfer
less well; query-position configuration residuals retain r=.775/.642 and have
explicit source-fixed reference scores. These are model-response results, not
human-trait accuracy. The [lightweight extraction experiment](reports/grain_vector_mechanisms/CONFIGURATION_EXTRACTION_LOGIC_REPORT_V1.md)
now obtains part of the neuroticism configuration remainder from a fixed E5
mean/ridge program: deletion-change fidelity r=.841 and native-response r=.733
on the same12 authors, with attenuated amplitude. The token-only control reads
some level information but not this response. Exact comment-functional and
residual-transport identities connect the programs; nine-query relations are
analyzed within their separate5/4-query populations. E5 still requires an
encoder. The [criterion connection](reports/grain_vector_mechanisms/CONFIGURATION_CRITERION_LOGIC_REPORT_V1.md)
now finds T/F residual/self-report r=.305, with E5 author-OOF r=.249; E/A/O
residual links are .227/.186/.176. N's reading-response success coexists with
a weak residual/self-report link (.055), motivating distinct mechanism and
criterion channels. Signed accounting locates T/F criterion association still
left in readout error. All are source exploratory results, not new blind scores.
The [reading-level experiment](reports/grain_vector_mechanisms/READING_LEVEL_LOGIC_REPORT_V1.md)
now finds that simple amplitude error accounts for only+.007 of T/F's+.147
unextracted criterion contribution. Between-only fitting does not rescue it.
The same fixed E5 program extends to all nine queries and retains exploratory
E/A/O residual-criterion r=.189/.148/.206, without label training. Separate
view-change readers do not automatically improve author-level measurement.
The [paired-support factorial](reports/grain_vector_mechanisms/PAIRED_SUPPORT_LOGIC_REPORT_V1.md)
separates ordered input from conditional supervision:180 forwards/273 seconds,
55 focused tests. T/F obtains a local response gain, not a general early-context
or author-criterion gain. Original-order and presentation-averaged native scores
retain different criterion links; averaging is not automatically better.

The [teacher-target account](reports/grain_vector_mechanisms/TEACHER_TARGET_LOGIC_REPORT_V1.md)
now reconciles all nine queries without new model calls. Same-observer T/F
native/self-report r=.348 falls to .201 in the fixed formula despite fidelity
r=.911; a mixed-runtime comparison had hidden that loss. Affine projection
separates amplitude from retained criterion association. Query-specific losses
occur at different stages, so better imitation alone is not the next objective.
The [clock/target contract](docs/GRAIN_CLOCK_AND_TARGET_CONTRACT_V1.md) connects
stable population position, actual expression dynamics and model presentation
without collapsing them into one score.72 focused tests and five exact numerical
replays pass. These remain exposed-source mechanism results, not a new release.

The [scalar/conditional follow-up](reports/grain_vector_mechanisms/SCALAR_CONDITIONAL_LOGIC_REPORT_V1.md)
now tests seven fixed maps on276 authors without new neural calls. Scalar
curvature and the existing three components do not clearly recover the gap.
An old/current exact-function crosswalk connects measured conditional anchors
to the remaining criterion association. On the anchored intervention family,
all current inputs are constant while native outputs vary: a direct limit of
scalar-only reconstruction on that family. The [conditional function interface](docs/GRAIN_CONDITIONAL_FUNCTION_LOGIC_V1.md)
develops the missing baseline/response objects without replacing GRAIN's
population references, real paths or earlier successes with one total score.

The [conditional factorial/kernel experiment](reports/grain_vector_mechanisms/CONDITIONAL_FACTORIAL_KERNEL_LOGIC_REPORT_V1.md)
now localizes different remaining terms: T/F conditional background and N
mean-preserving configuration. A new explicit odd/even distribution-contrast
family is implemented and tested without new neural calls. It has local action
and criterion links, not a universal improvement over its fixed Taylor control.
113 scoped tests pass. The
[comment/carrier follow-up](reports/grain_vector_mechanisms/COMMENT_CARRIER_LOGIC_REPORT_V1.md)
now measures the missing quartets: local joint-action RMS is4%-10% of pair
action, with internal logit interaction distinct from output-link curvature.
T/F retained non-body states have action RMS .0187 versus body-mean .0168 on20
non-reference source authors. The [new interface](docs/GRAIN_CONDITIONAL_INTERACTION_OPERATOR_V1.md)
separates local features, joint reading and output mapping.119 scoped tests,
5 exact numerical replays;410 suffix calls/231 seconds, no prefix or training.
Those shared functions and their follow-up are now available in the
[action-geometry report](reports/grain_vector_mechanisms/ACTION_GEOMETRY_LOGIC_REPORT_V1.md).
One reference-only correction lowers T/F action error/zero .854->.814;
calibration support averages only .009129. Saved gradients locate most missing
reference action in displacement-dependent R-path adaptation, rather than layout
slopes. N adjacent amplitude has within-fold fidelity .501/.363. The
[complete input contract](docs/GRAIN_CONDITIONAL_INPUT_DEPENDENCIES_V1.md) distinguishes
conditional B from full F, and separates existing raw-text runtimes from newer
readers still using model states/exact endpoints.83 scoped tests and15 exact
file replays pass;0 new neural calls. Next develop those specific interfaces,
not another personality-accuracy grid. See the [active ledger](docs/GRAIN_LOGIC_RESEARCH_GOAL_V1.md).

The [same-comment reversal test](reports/grain_vector_mechanisms/INPUT_ORDER_LOGIC_REPORT_V1.md)
now gives an actual invariant-input mismatch: unchanged E5 bags produce native
T/F/N changes of RMS .105/.034. A fixed ordinal extension does not recover the
response, despite slightly better source teacher fitting. The
[target distinction](docs/GRAIN_INPUT_QUOTIENT_AND_TARGET_THEORY_V1.md) separates
presentation-stable author measurement from order-sensitive expression dynamics.
52 forwards/82 seconds, zero endpoint replay error; no new E5 embeddings.
The [active research plan](docs/GRAIN_LOGIC_RESEARCH_PLAN_V1.md) develops the
remaining interfaces; finite algebraic closure is not complete identification.

## Dynamic factor / query interface (2026-09-10)

The [dynamic-channel report](reports/grain_vector_mechanisms/DYNAMIC_PATH_CHANNEL_REPORT.md)
([offline reading version](reports/grain_vector_mechanisms/DYNAMIC_PATH_CHANNEL_REPORT.html))
separates within-comment flow from comments sampled across years. On the same
276 authors, whole:F02 changes track T/F query-function changes at r=-.336,
including observed-context adjustment. A source-fitted change direction shifts
the native T/F output in the same direction for all 12 held authors; its mean
absolute effect is 4.87 times one norm-matched shuffled direction (60 new calls).
Within-comment F02 dispersion has an exploratory real-T/F link r=.375. The
later same-level comparison above, not its near-zero query co-change alone,
supports separating model-linked and questionnaire-linked statistics.
All-nine nested comparisons and predictive
gap accounting are complete; universal dynamic concatenation is not promoted.
[Plan and mathematical objects](docs/GRAIN_DYNAMIC_PATH_CHANNEL_PLAN_V1.md).
GRAIN reference norms, release scoring and existing lockboxes remain unchanged.

## GRAIN factors and query paths (2026-09-10, preceding round)

The [four-route pilot](reports/grain_vector_mechanisms/FACTOR_PATH_ALL_ROUTES_REPORT.md)
connects 12 actual frozen GRAIN factors to all nine Big5/MBTI queries, real
criteria, source-only prediction and native vector interventions. On 276
reference-disjoint authors, 29/108 factor/function links survive BH correction;
real questionnaire links are weaker. On 12 separate authors, one of eight
tested factor/query directions exceeds a norm-matched shuffled-direction
control. Extraversion joint prediction reaches r=.238 versus path-only .189,
but there is no all-trait concatenation promotion. The advance is a concrete
factor-to-model interpretation interface, not automatic construct naming.
[Plan, equations and identity correction](docs/GRAIN_FACTOR_PATH_ALL_ROUTES_PLAN_V1.md).
Released GRAIN scoring and reference norms remain unchanged.

## Conditional functional construction (2026-09-09)

The [five-piece extension](reports/grain_vector_mechanisms/SHARED_AUTHOR_FUNCTIONAL_CONSTRUCTION_REPORT.md)
now connects query-coordinate intervention, matched-query relationships, fixed
author positions, and a reusable suffix-free mathematical readout. On12 held
authors, natural model-response agreement is .796/.678/.827 across T/F,
neuroticism and confirmation queries. These are mechanism metrics, not human
questionnaire accuracy. N/confirmation response structure is retained at r=.322
versus native .374; signed condition-specific covariance separates common action
from query-specific effects. The [build/API guide](docs/GRAIN_FUNCTIONAL_PROFILE_BUILD_V2.md)
provides a432-state exact replay and fixed, batch-independent author coordinates.
Full functional matrices are retained; low-rank SVD and a universal scalar shared
factor are not promoted. Released deterministic scoring remains unchanged.

## Earlier real-author mechanism result (2026-09-08)

The [reference-function framework v1](docs/GRAIN_REFERENCE_FRAMEWORK_DELIVERY_V1.md)
now connects fixed author-text states, query-specific mathematical readouts,
complete scores/natural changes, reference author configurations, and existing
psychological associations. Three-query full-score agreement is .817/.761/.920
on12 new construction-evaluation authors; these are **model agreement**, not human
personality correlations. A277-author source connection retains part of the
teacher's external association. Directional and symmetric configuration effects
both carry source links, but the finite directional-reader family remains weak.
The [theory](docs/GRAIN_REFERENCE_FUNCTION_FRAMEWORK_V1.md) separates exact
functional identities from usable approximations and their errors; the
[build/replay guide](docs/GRAIN_REFERENCE_FRAMEWORK_BUILD_V1.md) provides a frozen
API and zero-neural replay. No new scale, universal predictor, or unique neural
reasoning chain is claimed. Earlier results below remain historical evidence.

The autonomous [S5 follow-up](reports/grain_vector_mechanisms/S5_STUDENT_REMAINDER_REPORT.md)
and [S6/S7 configuration experiments](reports/grain_vector_mechanisms/S7_ORBIT_RESPONSE_REPORT.md)
are complete. Preserving comment means still permits measurable decoder-response
changes. N/confirmation sharing localizes mainly to nonlinear distribution
response (r=.973 on8 authors), rather than ordering response. These are internal
intervention metrics. [Theory V3](docs/GRAIN_AGGREGATE_CONFIGURATION_THEORY_V3.md)
develops the corresponding group-average and curvature/covariance operators.

The [functional S0-S4 loop](reports/grain_vector_mechanisms/S0_S4_FUNCTIONAL_LOOP_REPORT.md)
is now complete. Functional-coordinate operators transfer to24 new authors at
TF/N response r=.842/.871. A teacher-score-only E5/PCA/Ridge student reaches
TF AUC=.717 versus its paired teacher .659 on2328 source authors; neuroticism
does not show the same benefit. These are distinct response and psychological
connection results. The [updated theory](docs/GRAIN_FUNCTIONAL_MECHANISM_THEORY_V2.md)
separates local function, evidence interactions, and trait-specific remainder.
No questionnaire labels trained the student; existing D1 outcomes remain
exploratory. The following D1-D4 results retain their original scope.

The finite [D1-D4 mainline](docs/GRAIN_MAINLINE_MECHANISM_THEORY_V1.md) is complete:
real-author trait-query associations, query-guided evidence organization,
intermediate-vector intervention, and a compact response formula tested on new
authors. The [final32-author packet](reports/grain_vector_mechanisms/D3B_MAINLINE_CLOSURE_REPORT.md)
gives TF/neuroticism intervention-response r=.392/.369, with MSE reduced13%/50%
against a zero-response predictor. These are model-response metrics, distinct from
D1's questionnaire associations (native Big5 mean r=.199, TF AUC=.660).

Retain the simple per-query operator; current GRAIN gain conditioning does not
improve MSE. The [shared/specific-path extension](docs/GRAIN_SHARED_AND_TRAIT_SPECIFIC_PATHS_V1.md)
finds partial overlap of query-specific vector spaces with different functional
readout directions, and extends the research scope to narrower traits. Released
deterministic GRAIN scoring is unchanged; old long queues remain parked.

## Earlier vector inference research loop (2026-09-06)

Latest: the [Essays/X context and geometry packet](reports/grain_vector_mechanisms/VM06_DOMAIN_CONTEXT_GEOMETRY_REPORT.md)
is complete on167 frozen cases. Correct context improves the supplied-text
likelihood; independent embedding similarity tracks this benefit. English X's
E5 association is .899 before and .490 after exploratory lexical/length/cell
conditioning. These are model-function associations, not personality accuracy;
Japanese adjusted evidence remains underresolved. Three saved-data audits pass.
The [working mechanism atlas](reports/grain_vector_mechanisms/MECHANISM_ATLAS.md)
separates these findings from still-pending full-source and bridge validation.

The [complete MEPS fixed/free comparison](reports/grain_vector_mechanisms/VM06_FIXED_FREE_REPORT.md)
uses all46 people,264 views and1,609 lossless windows. User-only fixed/free
correspondence is modest (.5908 percentile), whereas user/assistant matching
inside the same conversation is .9942 and does not establish personality validity.
Naive token-weighted mixing mostly follows the assistant channel. The
[current Essays/X inventory](reports/grain_vector_mechanisms/VM06_DOMAIN_INVENTORY_REPORT.md)
shows material is available but silent document truncation, duplicated text,
and Japanese coverage in English encoders require explicit handling.
The bounded neural domain comparison now handles these constraints explicitly;
complete source/bridge comparisons remain pending.

[Continued context access](reports/grain_vector_mechanisms/VM06_RESPONSE_ACCESS_REPORT.md)
and [exact final-readout geometry](reports/grain_vector_mechanisms/VM06_RESPONSE_READOUT_REPORT.md)
are complete on the fixed 44 MEPS replies, without psychological labels.
Intermediate body states are not automatically self-contained context summaries.
Mean-state cosine remains .9918 while actual-context tail logp improves .4197
nat/token; exact softmax/KL identities separate target alignment and vocabulary
normalization. Independent audits and 209 focused tests pass. These are scoped
model-function results, not personality validity. The short-reply RC packet is now
closed; [remaining requirements](docs/GRAIN_VECTOR_REMAINING_REQUIREMENTS.md)
include full source comparisons, bridge evaluation, and final VM07 synthesis.

The active research program studies how an LLM's internal representations use
author context and combine evidence during personality inference. The
[project retrospective](docs/GRAIN_PROJECT_RETROSPECTIVE_20260905.md) connects
Project Persona, MCD, the historical method versions, and the current GRAIN
theory. The [experiment plan](docs/GRAIN_VECTOR_INFERENCE_MECHANISM_PLAN_V1.md)
specifies layer measurements, context contrasts, activation interventions,
external links, resource limits, and deliverables. The first instrument cycle
is complete: 192 synthetic fact prompts, layer probes, 3,264 activation-patch
forwards, and an execution-shape numerical audit. See the
[research log](docs/GRAIN_VECTOR_RESEARCH_LOG.md) and
[VM01 report](reports/grain_vector_mechanisms/VM01_RESEARCH_REPORT.md).
The first natural-text pilot is also complete: 24 authors, matched histories,
shared-current controls, and nonoverlapping-history follow-ups. See the
[context report](reports/grain_vector_mechanisms/VM02_VM03_CONTEXT_REPORT.md).
It separates retained context from cross-comment author correspondence; it
does not establish personality validity. Historical release and lockbox
results retain their original scope.

The [same-material baseline comparison](reports/grain_vector_mechanisms/VM02_SAME_MATERIAL_BASELINES.md)
does not establish LLM superiority over E5 or TF-IDF. A new
[relational-binding pilot](reports/grain_vector_mechanisms/VM03_RELATIONAL_BINDING_REPORT.md)
separates additive pooling, contextual interaction, output calibration, and
distributed causal use. Explicit product kernels recover the controlled relation
without language-model training. These are synthetic mechanism results, not
improved real-person personality prediction. The full VM02-VM07 program remains open.

The [independent multi-comment discovery](reports/grain_vector_mechanisms/VM02_MULTICOMMENT_DISCOVERY_REPORT.md)
now covers 144 development authors (48 reference, 96 comparison), drawn from a
new 240-author cohort. That comparison did not use the remaining 96 authors;
the later scope audit below opens 48 calibration authors, leaving 48 mechanism
holdout authors initially unopened; the independent confirmation below now opens them.
With 12 comments per view, Qwen content mean (.950 author rank) is not clearly
better than E5 (.947), while its decision-position representation is much weaker.
The frozen full GRAIN score refuses this material outside its reference envelope;
the report quantifies observation-volume effects without relaxing that gate.

The [natural-memory audit](reports/grain_vector_mechanisms/VM03_NATURAL_MEMORY_REPORT.md)
adds source-checked summaries, retrieval, and 1,080 natural/controlled prompts.
Citation correctness does not ensure faithful propositions; changes in question
wording can improve some event decisions while damaging others. The numerical
observer passed exact token-boundary and causal-prefix controls. These findings
locate evidence-selection and readout problems, not improved personality accuracy.

The [evidence-scope audit](reports/grain_vector_mechanisms/VM03_EVIDENCE_SCOPE_REPORT.md)
separates enacted speech acts from reported past behavior. Answer ranking and
decision calibration differ, with sparse and uncertain natural positive evidence.
The first [natural-history activation pilot](reports/grain_vector_mechanisms/VM04_NATURAL_PATCH_REPORT.md)
is complete, including post-BF16 random-norm repair. Leading geometric directions
are not established as stable functional or personality directions. Fixed GRAIN
scoring is unchanged; independent mechanism confirmation and new external
personality links remain open.

The [local-sensitivity follow-up](reports/grain_vector_mechanisms/VM04_SENSITIVITY_REPORT.md)
separates high-variance contextual displacement from task-sensitive directions.
Small early-layer history-state interventions have reasonably predictable local
effects; amplified directions also change collateral judgments. These are
model-access results on six discovery authors, not personality accuracy or a
validated scoring channel. Open-ended direction search on those authors is now
closed in favor of independent confirmation and external links.

The [independent confirmation](reports/grain_vector_mechanisms/VM04_INDEPENDENT_ACCESS_REPORT.md)
has now opened the 48 reserved authors: 44 meet the frozen token budget and
complete all interventions. Cross-current historical access exceeds matched
random controls, but answer-code/semantic controls are weak (5/8 and 4/8).
This supports repeatable internal access, not personality-specific interpretation.
The [second-observer check](reports/grain_vector_mechanisms/VM03_SECOND_OBSERVER_REPORT.md)
is now complete. Neither Qwen nor Llama passes answer recoding; Llama's apparent
fact failures are predominantly output-format failures, not wrong leading answers.
The [full-source preparation](reports/grain_vector_mechanisms/VM05_FULL_SOURCE_MATERIAL_REPORT.md)
also completed: 636 Big5-only, 6,453 MBTI-only and 254 bridge authors meet the
36-comment rule. Source identities and folds pass independent checks, while
unequal personality cues and shared discussion threads require explicit controls.
The [same-evidence preflight and initial source readouts](reports/grain_vector_mechanisms/VM05_PREFLIGHT_AND_SOURCE_REPORT.md)
are now complete on 7,266 common eligible authors. Three observers pass numerical
qualification; full vector collection is running in bounded serial shards.
Initial lexical source heads show a TF association that survives the specified
cue masking, while other axes are more cue-sensitive. These intermediate heads
are not the full GRAIN scoring system, and LLM superiority is not established.
Bridge outcomes remain unopened; source controls and full observer comparisons
are still required. See the [frozen execution supplement](docs/GRAIN_VM05_FULL_RUN_AND_CONTROLS_V1.md).

The [source-control follow-up](reports/grain_vector_mechanisms/VM05_SOURCE_CONTROLS_AND_NULL_REPORT.md)
now completes all 102 source-control conditions and 15 full 199-draw nulls.
Shared-discussion sensitivity differs by axis; cue-masked TF remains readable
(AUC .6712 after thread purging), but this is not a verified personality mechanism.
All 510 saved control fold models replay within 1.12e-16. Big5 controls reveal that
pooled correlation changes also depend on fold-specific prediction dispersion;
an exact covariance decomposition prevents interpreting all loss as lost signal.
All raw Monte Carlo p values hit .005; Holm across 15 gives .075, not familywise
support at .05. EI sparse raw/cue/placebo AUCs are .6722/.6727/.6740, with all
paired difference intervals spanning zero and near-chance balanced accuracy at .5.
The remaining sparse MBTI axes and full observer collection remain in progress.
No test predictions were recalibrated and bridge outcomes remain unopened.

The [frozen geometry comparison](reports/grain_vector_mechanisms/VM05_GEOMETRY_INFORMATION_REPORT.md)
separates intermediate author vectors, identified landmark distances, sorted
profiles and normalized shapes on the same supported authors. The 16 landmarks
span only 15 dimensions of the 48-dimensional space: perpendicular direction is
not generally recoverable from distances. The source readouts also distinguish
information removal from coordinate-dependent PCA and regularization. These are
component-level exploratory findings, not a replacement scorer or proof of a
personality-specific residual subspace.

## Theory manuscript (2026-09-01)

The completed theory is now expressed as a journal-neutral theoretical and
methodological article in [English](docs/paper/GRAIN_THEORY_MANUSCRIPT_EN_V1.md),
[Japanese](docs/paper/GRAIN_THEORY_MANUSCRIPT_JA_V1.md), and
[Chinese](docs/paper/GRAIN_THEORY_MANUSCRIPT_ZH_V1.md). The
[trilingual crosswalk](docs/paper/GRAIN_THEORY_MANUSCRIPT_CROSSWALK.md) fixes
section, equation, terminology, and claim equivalence across the three drafts.
[Evidence provenance](docs/paper/GRAIN_THEORY_EVIDENCE_PROVENANCE.md) maps each
headline number to its primary repository report.
These drafts do not claim that GRAIN is a validated scale or clinical tool.

## What is in the legacy sealed release (v0.2.1)

The v0.2.1 release and its identifiers were sealed under the former project
name. They remain unchanged as historical evidence and are interpreted under
the current GRAIN theory.

- **V7 technical core** — operator-indexed relative text geometry, frozen
  geometry bundles, refusal rules, multiview calibration, uncertainty and
  future-data gates. The highest supported claim is
  `OPERATOR_INDEXED_RELATIVE_TEXT_GEOMETRY_WITHIN_DECLARED_DOMAIN`; it is not a
  personality, reliability, clinical, universal-language, or market claim.
- **Method** — `docs/THEORY.md` (rind model, three channels: choice / style /
  react), `docs/RULEBOOK.md` (binding experiment-design rules, each traced to
  measured evidence), `docs/VALIDATION_PLAN.md` (the P0-P5 falsification
  framework).
- **Worked example** — `docs/WORKED_EXAMPLE_MANUAL.md`: the complete,
  audited construction of a 19-construct battery + 12 choice axes on PANDORA
  (Reddit), with development-tier anchor performance (e.g., MBTI
  thinking-feeling ridge CV r = 0.346; Essays Big5 transport mean r ~ 0.144
  from 19 interpretable scores) and score-interpretation rules.
- **Audit trail** — `docs/CLAIMS_LEDGER.md`: every claim with status, seven
  adversarial audit rounds, retractions included. The ledger is the
  authoritative record; prose may not exceed ledger status.
- **AI operating standard** — `docs/AI_ANALYST_GUIDE.md`: role separation
  (scorer/builder/coder/auditor/interpreter/human), fixed prompts, guardrails
  G1-G11 (each traceable to a caught failure).
- **Sealed preregistration** — `docs/PREREGISTRATION.md`: the seal is the
  initial commit hash of this repository. **Opening #1 was performed on
  2026-07-07** under the frozen rules (commit-pinned script, adversarial
  pre-audit): the preregistered success rule **FAILED** (2/7 hypotheses at
  BH-FDR q<.05; the rule required >=4/7) — recorded in full in
  `reports/suica_lockbox_opening_1.md`. H2 (first-person -> Neuroticism,
  r=+0.111, q=.002) and H6 (politics/news choice -> Openness, r=+0.096,
  q=.006) confirmed at lockbox tier. One opening remains; the Essays
  confirm-half labels are still untouched, though its text was read by V8
  realtext loaders on 2026-07-29..30 and it is no longer a text-blind cohort
  (`docs/V8_PUSH_REMEDIATION_20260803.md`, item 2).
- **Code** — new work imports `grain_core/` and `grain_sim/`; the
  `suica_core/`, `suica_sim/`, and `run_suica_*` names remain compatibility
  identifiers for frozen experiments. The V7 release lockbox is independently
  verifiable without restricted corpora.

## State of main after the sealed release (2026-08-03)

> **Update (2026-08-10) — the identity era.** Main now also carries the
> Identity Theory (IDT, T1–T10 with appendices A–V:
> `docs/SUICA_IDENTITY_THEORY_V1.md`), its two empirical lines (M4-K,
> twelve legs; M4-L, three legs), a completed defense phase
> (prospective seal → adversarial verification with zero refutations →
> portable artifact lockbox → real-text governance R-G1..R-G8 → rule
> replay → the seal OPENED measure-first at 3/5 predicted), and the
> repaired level law. Two laws are now PREDICTIVE grade (the η-floor
> law hit 3/3 at unseen dimensions; the taxometer read a novel cell to
> 0.0042); the F2/F4/F5 attributions were corrected by dated notes; the
> map of it all is `docs/SUICA_V8_IDT_INTEGRATION.md`. Standing rules
> 1–24; defect registry #1–#42. Everything EXPLORATORY, synthetic,
> instrument-world — no person claims, ever.

> **Theory synthesis (2026-08-17) — the 4W person-interpreter map.**
> `docs/SUICA_4W_PERSON_INTERPRETER_THEORY.md` integrates the development
> lineage and the latest selection work as `Where` (opportunity/selection),
> `What` (conditional expression), `Who` (reference-relative reproducible
> deviation), and `When` (state/path dynamics). The four terms are analytical
> roles, not four factors. The document also incorporates M4-T1's exploratory
> finding that selection identity contains nested conditional innovations plus
> a continuous or higher-order tail; neither object is licensed as personality.

Main has moved past v0.2.1 in three tracked layers (the sealed release above
is unchanged and remains the verification anchor):

- **V8 unified theory system** — `docs/SUICA_UNIFIED_THEORY_SYSTEM_V8.md`
  (typed measurement chain with V/R/P output types and refusal-first
  governance), with the M3 micro–meso–macro event-kernel layer and the M4
  condition-manifold / composition-grammar layer;
  `docs/SUICA_THEORY_ROUTE_INDEX.md` is the navigable map,
  `docs/V8_THEORY_PAPER.md` the paper-form draft, `docs/V8_MANUAL.md` the
  practitioner manual, and `docs/V8_DEVELOPMENT_REPORT_JA.md` the development
  history (Japanese).
- **M4-D/E/F experimental line (closed)** — 16 registered experiments
  dissecting the composite-loop transport wall into four parts, with two
  constructive repairs (two-stage route-then-refit; lambda~1/n de-biasing),
  a typed R→V relation bridge with a perfect designed-null refusal record,
  and the D3 panel sizing law (size-only rescue infeasible at ~10^14×;
  composition must change). Ledger rows M4-D.1..M4-F1 in
  `docs/CLAIMS_LEDGER.md`.
- **Governance** — the V8 drop was adversarially reviewed before publication;
  all findings and their dispositions are in
  `docs/V8_PUSH_REMEDIATION_20260803.md` (notably: the PANDORA cross-scale
  bridge headline is POST_HOC_OPERATOR_SELECTED_EXPLORATORY and must be cited
  with its same-day null; the Essays confirm-half is no longer text-blind). A
  v0.3.0 numeric lockbox over V8-era headline numbers is queued.

## Quickstart (no data required)

```bash
pip install -r requirements.txt
python -m grain_core.event_response examples/event_response.json
python -m grain_core.dual_view_increment examples/dual_view_increment.json
python -m pytest -q tests/test_event_and_view_increment.py tests/test_event_view_documentation.py tests/test_liquid_*.py tests/test_riccati_mobius.py tests/test_trilingual_theory_manuscript.py tests/test_trilingual_liquid_riccati_supplement.py
python -m pytest -q tests/test_suica.py          # 39 passed
python scripts/verify_grain_v021_lockbox.py       # portable v0.2.1 seal
python scripts/run_grain_synthetic_ground_truth_v2.py   # P0: estimator
python scripts/run_grain_p0b_thin_cell_regime_v3.py     # P0-B: thin cells
```

These synthetic harnesses verify the entire estimator layer against planted
ground truth without any real data. To reproduce the worked example, obtain
the datasets per `docs/DATA_ACCESS.md` (this release ships no user text, no
user IDs; SHA-256 manifests allow byte-identical preparation checks).

### Full public test suite

In a fresh CPython 3.12 or 3.14 environment, install the **test** dependencies
separately from the ordinary tool. On Linux x86-64, matching CI:

```bash
python -m pip install -r requirements-lock-main.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
python -m pip install -r requirements-ci-research.txt
python -m pip check
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q -rs -p no:cacheprovider -n 3 --dist=loadfile
```

On Apple Silicon use `python -m pip install torch==2.11.0` instead of the Linux
wheel command. Omit `-n 3 --dist=loadfile` for serial execution. The Rust
comparison job builds [the optional extension](docs/GRAIN_NATIVE_ENGINE.md)
in its own environment. No weights or author data are downloaded by the tests.

The repository does not distribute historical experiment runs or the
coordination checkout. [Collection rules](tests/conftest.py) defer modules that
load absent archives at import. In mixed modules only [named replay cases](tests/local_artifacts.json)
require local inputs. With the run directory present, missing or corrupt files
inside it still fail. Use `--require-local-artifacts` for archive audits;
public CI is not a reproduction of those runs. Standalone C2 event selection
and hashing need no other checkout; for the archived MCD fit set
`GRAIN_PERSONA_ROOT` to the coordination checkout.

## Current development route and foundation contract

The canonical integrated statement of the current system is
`docs/SUICA_UNIFIED_THEORY_SYSTEM_V8.md`. It defines GRAIN's type system,
reference-relative measurement spine, micro/meso/macro formulas, residual and
applicability theory, version lineage, evidence boundaries, and the procedure
for building future study-specific natural-language measurement systems.

The development-first map is
`docs/SUICA_THEORY_ROUTE_INDEX.md`. It reconstructs the MCD/H-MCD/V-HMCD,
V3/V4, V6, V7, V8, and M3 lineage; links every retained mathematical object;
and defines the next mechanism program around composition algebra, endogenous
opportunity, condition-manifold discovery, dynamic generators, multiscale
coarse-graining, residual discovery, and the individual-to-relation bridge.
The evidence constitution below constrains those experiments, but it does not
select the scientific development route.

The first mechanism-program result, M4-A, is now implemented as a finite
third-order mechanism-composition grammar. Across 8 repetitions of 9
synthetic worlds it
separated genuine synergy from redundancy and suppression, recovered sparse
pair/triple hyperedges (support F1 1.00), preserved planted author-parameter
geometry (mean Spearman 0.736), identified gate direction, refused perfect
aliases, and remained null-calibrated. The new object is an author
mechanism-composition signature rather than another factor score. This is a
matched multilinear discovery, not yet a general joint-kernel algebra. See
`docs/SUICA_M4_MECHANISM_COMPOSITION_THEORY.md`.

The M4-A dynamic extension then estimated condition-only and history-only
transition kernels and compared both composition orders on held-out joint
paths. It recovered resolvable order with 0.828 accuracy, planted commutator
geometry at 0.940, temporal gate strength at Spearman 1.00, and an independent
panel dynamic-signature AUC of 0.856. A commuting control retained marginal
author structure but correctly lost order and gate effects; a calibration-free
role alias refused. This is a designed synthetic kernel result, not automatic
identification from uncontrolled text.

M4-B then made the opportunity set endogenous. Its three-role estimator fits
selection, opportunity generation, expression response, return, and history
gate kernels on calibration data, selects a registered family on a separate
panel, and opens final evaluation only once. Across 8 repetitions, mechanism
macro F1 was 0.991, feedback-loop geometry was 0.920, and selection versus
creation remained 0.998 distinguishable despite matched raw-menu
half-\(L_1=0.006\) and choice TV 0.013. Return and recovery geometry exceeded
0.94, active author-signature AUC was 0.830, hidden-source aliases refused,
and null false positives were zero. The scalar spectral-radius ranking failed
(Spearman 0.473), so it remains diagnostic while the full ecology loop is
retained. See `docs/SUICA_M4_ENDOGENOUS_OPPORTUNITY_ECOLOGY_THEORY.md`.

M4-C now removes the planted-condition-coordinate assumption for one bounded
conversion edge. A response-safe chart is selected only from pre-response
context on independent reference panels, represented through source-specific
PCA/Isomap or a landmark geodesic atlas, and frozen before any response is
opened. Across 8 repetitions of 8 worlds, identifiable-chart resolution was
22/24, held-out geodesic geometry was 0.913, local-neighbour Jaccard was
0.774, and cross-source relation geometry was 0.963. The frozen chart retained
0.925 of oracle conditional-response \(R^2\) and 0.960 author-response
geometry. Declared author/response leakage, no-manifold worlds, condition
aliases, and a branched topology conflict were all refused or routed
correctly; response permutation changed no chart output. Topology labels
remain a registered graph/MST diagnostic (0.833 match), not a general topology
theorem. Full chart-covariant transport of M4-B selection, creation, return,
recovery, and history-gate operators was tested next in M4-C.2. See
`docs/SUICA_M4_CONDITION_MANIFOLD_THEORY.md`.

M4-C.2 V2 corrected two defects exposed by its preserved V1 development
NO-GO: realized rather than expected matched menus, and truth-open condition
alias information loss rather than an absolute skill cutoff. Across 8 fresh
repetitions of 15 worlds, the corrected alias audit passed 8/8; matched
condition, environment, and union-menu paths were exactly equal; source alias,
null, basis invariance, and response safety all passed. Atomic action transport
was supported for choice (.790), creation (.774), return (.845), and recovery
(.977). The composite loop failed (.652 versus the frozen .70 gate), however,
and only 2/8 repetitions passed every substantive gate. The frozen decision is
`M4_C2_NO_GO_CHART_TRANSPORT`: atomic edge recovery does not imply recovery of
their plug-in product. M4-D remains blocked. M4-C.3 now audits the physical
creation, response, and choice edges and nonlinear loop definition without
reopening V2. See
`docs/SUICA_M4_CHART_COVARIANT_ECOLOGY_THEORY.md` and
`docs/SUICA_M4_PHYSICAL_EDGE_COMPOSITION_THEORY.md`.

M4-C.3 showed that the physical product is algebraically correct and that
Jacobian-versus-finite geometry exceeds .998, but an absolute edge-error
budget did not match the author-relation endpoint. M4-C.3.1 repaired that
statistical-object mismatch: its centered relational Möbius budget predicted
composition loss at Spearman .9868 and allocated about 80% of symmetric loss
to creation. A shared RBF chart remapping then failed all 12 development arms.
The sealed cross-fitted Fisher-Wiener creation intervention gave a real but
incomplete improvement: loop geometry .7198 -> .7699 (gain .0501, clustered
LCB .0051), creation geometry .7347 -> .8054, hazard degradation 1.30%,
permutation gain negative, and null false success zero. It recovered only
25.4% of oracle headroom and qualified in 5/8 repetitions, so the frozen
decision remains `M4_C32_NO_GO_FISHER_WIENER_CREATION`. This supports a
partial author-derivative estimation-noise mechanism while redirecting the
next experiment to opportunity-budget scaling rather than more kernel or
embedding replacement.

M4-C.3.3 then increased observable creation information through nested
passive occasions and balanced orthogonal response excitation. The high/low
Fisher-information ratio was 13.04 (LCB 12.41), geometry rose with
log-information (slope LCB .0222), and the frozen endpoint improved by .0802
(LCB .0611) to geometry .7523. This establishes a real information-dose
effect, but not sufficiency: only 44.0% of oracle headroom was recovered and
5/8 repetitions passed, below the frozen 50% and 6/8 gates. Passive
opportunity supplied most of the gain (+.0611); excitation added +.0192 at
K=8; performance saturated by K=4 and varied sharply by mechanism world.
The decision is `M4_C33_NO_GO_INFORMATION_LIMIT`. The next bounded target is
creation/history heterogeneity, not more `K`, kernels, or embeddings. M4-D
remains blocked. See
`docs/SUICA_M4_RELATIONAL_ERROR_BUDGET_THEORY.md`,
`docs/SUICA_M4_CREATION_ESTIMATOR_INTERVENTION_THEORY.md`, and
`reports/SUICA_M4_C33_MECHANISM_DECOMPOSITION.md`.

M4-C.3.4 then held the gate-zero creation estimand fixed and crossed condition
chart (`C`), history/source observation likelihood (`S`), and cross-author
pooling (`P`) in an eight-cell attribution cube. The full cube recovered only
34.1% of oracle headroom, so the frozen decision is
`M4_C34_NO_GO_THREE_FACTOR_INCOMPLETE`. The decomposition is nevertheless
informative: `C` alone recovered 78.5% of headroom and was the separated
Shapley leader (`+.0727`, leading-margin LCB `+.0396`); `P` was small
(`+.0090`); and `S` was harmful (`-.0434` overall, target-world effect
`-.0844`, LCB `-.1581`, positive in `0/8` repetitions). Thus omitted
history/source likelihood is rejected as the dominant residual mechanism,
while condition-chart distortion becomes the next bounded target. The
positive `C` cell is truth-open and nondeployable, and the alias audit reached
only `7/8`, so no chart repair or transport closure has yet been demonstrated.
M4-C.3.5-R1 then confirmed a response-safe replicated-CCA quotient chart using
pre-response source/author views only. R2B tested that frozen chart in a
strictly separated downstream experiment. The conditional chart effect was
large and stable in the three registered accessible worlds (eligible gain
`.1227`, cluster LCB `.0934`; oracle-headroom recovery `.8146`, LCB `.6798`;
accessible efficiency `.9874`, LCB `.9801`). It also beat both equal-rank
controls, passed all CKA/permutation, history, compensation, null, alias,
source, gauge, and hazard gates, and produced zero false successes in 120 null
cells (Wilson upper `.0310`).

The frozen decision is nevertheless
`M4_C35_R2B_PARTIAL_CONDITIONAL_EFFECT`, not GO. Two of 160 native cells
triggered the preregistered `SUPPORT_SHIFT` refusal, including one of 40 main
cells, so the zero-refusal gate failed.

R2C then implemented the exact pre-response policy
`Pi = A R + (1-A) B0`. Its fresh 16-cell development replay was exact, but
all cells were accepted, so `Pi=R` and routing utility was unidentified. A
separate paired boundary-ecology intervention then crossed the frozen `.80`
coverage boundary while holding response truth fixed. The scalar gate was
counterproductive: refused cells had larger forced-`R` gain than accepted
cells (`.0880` versus `.0301`), and fallback lost `.0528` relative to always
using `R` (development interval `[-.0824,-.0232]`). Harm discrimination was
only AUC `.554`. Coverage remains an out-of-support warning, but no longer
licenses automatic `R/B0` routing.

A post-seal 24-component pre-response applicability signature improved
leave-one-world-out harm AUC from `.450` to `.588`, but its OOF
`R2=-.691` and routing value remained negative (`-.0616`). The signature is
therefore not resolved. The fresh fixed-coverage experiment then crossed
radial-dispersed, high-leverage-concentrated, tangential, and
source-asymmetric departures at exact counts `12/16` and `13/16`. Its audited
432-cell result is `M4_C35_PRE_RESPONSE_DOMAIN_NOT_IDENTIFIED`: all 72 null
gains and all replay errors were zero, but LOWO `Q` harm AUC was only `.533`
(LCB `.464`), gain `R2=-1.616`, and routing value over always-`R` was `-.0243`
(LCB `-.0417`). LORO likewise failed (AUC `.512`, `R2=-.195`, routing value
`-.0134`). The scalar learner selected `R` for every cell, while the historical
threshold lost `.0503` relative to always-`R`.

The current observables therefore do not identify a cell-level `R/B0` utility
gate. Applicability is frozen as a study-design license: inside an independently
supported design class use the registered chart; outside it report `B0/R`
sensitivity or refuse. No outcome-driven threshold tuning is authorized, and
M4-D remains blocked. See
`docs/SUICA_M4_C35_R2B_CONDITIONAL_CHART_PROTOCOL.md`,
`docs/SUICA_M4_C35_R2B_LOCKBOX_SEAL.md`, and
`reports/SUICA_M4_RESPONSE_SAFE_CHART_REPLACEMENT_R2B_CONFIRMATION.md`,
`reports/SUICA_M4_RESPONSE_SAFE_BOUNDARY_ECOLOGY_DEVELOPMENT.md`, and
`reports/SUICA_M4_VECTOR_APPLICABILITY_SIGNATURE_PILOT.md`,
`docs/SUICA_M4_C35_R2C_DIRECTIONAL_APPLICABILITY_DEVELOPMENT_PROTOCOL.md`,
`reports/SUICA_M4_DIRECTIONAL_APPLICABILITY_DEVELOPMENT.md`, and
`reports/SUICA_M4_DIRECTIONAL_APPLICABILITY_AUDIT_NOTE.md`.

The binding pre-experiment constitution is
`docs/SUICA_FOUNDATIONAL_CLOSURE_STANDARD.md`; known empirical openings are
tracked in `docs/SUICA_FOUNDATION_GAP_LEDGER.md`. It separates human process,
expression behavior, stored text, representation, anonymous technical
objects, reference-relative measurements, psychological interpretation, and
use/decision into eight licensed layers. Unknowns may remain open, but no
study may cross an open edge implicitly.

Validate a study contract before data or compute access:

```bash
python scripts/validate_suica_foundation_study.py \
  --contract configs/suica_foundation_study.smoke.json
```

Copy `configs/suica_foundation_study.template.json` for a new study. The
unfilled template intentionally returns `REFUSE_EXPERIMENT_START`.

The first bounded L4-to-L5 implementation is documented in
`docs/SUICA_L45_REFERENCE_FRAME_PROTOCOL.md`. Validate its contract and
reproduce the opened synthetic discovery with:

```bash
python scripts/validate_suica_foundation_study.py \
  --contract configs/suica_foundation_study.l45_reference_frame.json
python scripts/run_suica_l45_reference_frame.py \
  --config configs/suica_l45_reference_frame.discovery_v3.json
```

V3 passed all registered opened-discovery gates, including a minimum
condition-specific uncertainty-coverage lower bound of 0.925 and five
mandatory refusal rates of 1.0. The maximum licensed layer remains L4:
this is not a validated human score, personality construct, or application.

## Honest summary of evidence status

Confirmed at held-out grade (T3): choice-axis stability (5/5 axes,
shrinkage 0.027), 15/15 legacy operational score families on unseen users,
react signatures for 2 operational families under the stranger null.
Falsified and retired:
condition-mean centering (three independent ways), affect word-rates as
trait or occasion-state measures, attention-weight interpretation as
measurement evidence. Confirmatory (T4, lockbox opening #1, 2026-07-07):
the preregistered success rule FAILED (2/7; recorded in full, no
re-analysis) — first-person -> Neuroticism (r=+0.111) and politics/news
choice -> Openness (r=+0.096) are the two lockbox-confirmed relations;
tension, novelty, directive, venue entropy and gaming choice did not
confirm. One opening remains sealed. Scope: English, one platform + student
essays; dialogue and clinical use are designed but untested (OPEN_PROBLEMS
OP-7/8/14 — OP-7a register-proxy and OP-8 stage 1 closed 2026-07-07, see
CLAIMS_LEDGER).

V6 raw-text factor rediscovery (2026-07-13) did **not** promote a new factor
inventory. A discovery-only, label-free 24-dimensional text basis retained
distributed author information after opportunity control (Static
own-vs-stranger AUC 0.691), but Static, Hybrid, and Dynamic factor spaces all
failed author-disjoint confirmation. This is recorded as a boundary result,
not converted into post-hoc named constructs; see
`reports/V6_FACTOR_DISCOVERY_REPORT.md`.

V6 nonlinear-path audit (2026-07-14): a phase-coupled synthetic world proves
that linear mean/covariance/lag summaries need not exhaust path information;
however, neither the degree-two/three path-signature screen nor a held-out RFF
conditional-transition embedding detected an order-stable signal in unseen
PANDORA authors. The nonlinear object is therefore a validated **theoretical
candidate**, not a detected human-text construct. See
`docs/V6_NONLINEAR_PATH_OBJECTS.md`.

V7.2 operator-indexed multiview audit (2026-07-15): fixed cross-comment
slicing did not show a robust universal precision advantage, so slicing is
retained as one observation view rather than promoted as a universal best
operator. On a fresh 600-author, label-free condition/opportunity audit, total
source-disjoint author geometry (AUC .916 [.890, .938]), observed context
selection recurrence, and a **within-stratum exchangeable** matched partial
screen (AUC .834 [.766, .896], 86/109 retained authors) reproduced. The
matched screen’s selected Jaccard caliper was 0.0, so it is conditional on
metadata balance rather than proof of literal same-topic equivalence. The
recorded primary subreddit/time surface itself explained only R2=.0045
[.00024, .00768] and did not robustly transport to the total configuration.
This is evidence for operator-indexed author-relative text geometry with
unresolved condition accounting, **not** a personality factor, causal context
effect, or clinical score. See
`docs/V7_OPERATOR_INDEXED_MULTIVIEW_V71.md` and
`reports/V7_CONDITION_OPPORTUNITY.md`.

V7.2 registered operator family (2026-07-15): on 240 new authors excluding
all 1,020 earlier V7 authors, five operators and word/char representations
showed same-source transport in a synchronized max-T family. The decisive
boundary is source-disjoint replication: fine-grained linear coordinate maps
did not transport, but source-disjoint own-vs-stranger position alignment did
(AUC .719--.805; 48-comment sensitivity .791--.862). GRAIN therefore has
evidence for reproducible **relative text geometry**, not fixed named axes or
personality measurement. See `reports/V7_OPERATOR_FAMILY.md`.

V7.3 theoretical closure audit (2026-07-15): the primary object is no longer
an unidentified factor coordinate. It is a frozen, identifier-free landmark
distance profile under an operator- and reference-indexed regularized
Mahalanobis geometry. A real held-out smoke scored 98.6% of discovery, 92.2%
of calibration, and 79.2% of confirmation authors; out-of-reference rows are
explicit radial-envelope refusals, not a general OOD diagnosis. Corrected W2 simulations separate nonlinear geometry from
linear coordinates, W3 uses 25 random partitions, W4 uses split-specific null
spectra and paired method-difference intervals, and W7 proves that unpaired
cross-domain coordinates are not identified. All six corrected evidence
bundles passed their original run-manifest/inventory audit and are distributed
as deidentified aggregate snapshots with source hashes. Version 0.2.1 seals
`V7_THEORETICAL_CORE_CLOSED_WITH_EMPIRICAL_GATES`. Reliability, external
construct validity, and paired cross-domain transport remain separate
future-data gates. See `reports/V7_THEORY_CLOSURE_AUDIT.md`,
`docs/V7_EVIDENCE_STATUS_LATTICE.md`, and `docs/V7_LOCKBOX_V020.md`.

## V8 development line

V8 development has started on `main` after the sealed `v0.2.1` remediation
release. Its target is an **LLM-native, evidence-carrying assessment
framework**, not direct LLM personality judgment. A frozen LLM may become an
observation-level semantic transducer, while deterministic code remains the
final aggregator. Human-readable explanations must bind to numerical
artifacts, positive and counterevidence, counterfactual tests, support status,
joint uncertainty, and an explicit claim license. Adaptation agents may
propose new versioned candidates but cannot mutate or validate the active
instrument.

The authoritative integration map for the complete V8 mathematical line,
including V3.7G/H, the H.4D/R2 residual-completion sequence, and M3, is
`docs/V8_MATHEMATICAL_RESEARCH_ROUTE.md`. It distinguishes opened development,
sealed confirmation, real-text technical evidence, psychological construct
validity, and clinical use. The current integrated status is
`V8_EVENT_TO_RELATION_SEAM1B_SUPPORTED_SYNTHETIC__M3_V4_FORMAL_CONFIRMATION_OPEN__HUMAN_CONSTRUCT_VALIDITY_OPEN`.

M3-V4 mathematical development (2026-07-28) has reached
`M3_CROSS_FAMILY_V4_READY_FOR_CLEAN_SEAL`. A generator-blind battery recovered
author-dependent distribution, nonlinear response-operator, renewal-hazard,
time-reversal-current, and nonlinear-dynamics objects across a 12-seed
synthetic preflight while low-order controls, target knockouts, exact
observational aliases, and null worlds remained controlled. This is a
development-power result only: the 32-repeat external-randomness confirmation
is not sealed or opened, and it makes no human-text or psychological claim.
See `docs/SUICA_M3_CROSS_FAMILY_CONFIRMATION_PROTOCOL_V4.md` and
`reports/SUICA_M3_CROSS_FAMILY_PREFLIGHT_V4.md`.

Full-PANDORA exploratory external connection (2026-07-28): frozen,
label-blind V8 scoring covered 10,090 authors and retained 7,523
geometry-ready profiles. The invariant canonical score did not support
direct Big Five prediction (official-fold mean r=-.005) and was weak for
MBTI (mean AUC=.544). It did recover the held-out Big5-to-MBTI relation
matrix (element r=.498, permutation p=.0086, bootstrap 95% CI
[.383,.582]), exceeding a text-volume/format nuisance view by .289
[.125,.430]. This is an exploratory cross-scale structural connection on
previously opened labels, not a named construct or confirmatory personality
validity result. See `reports/V8_PANDORA_EXTERNAL_CONNECTION_REPORT.md`.

The hierarchical follow-up keeps the upstream author representation,
canonical relation geometry, and opportunity surface separate. Source-only
nested routing matched the upstream MBTI head (AUC .608 versus .607) but was
unstable and noninferior-failing for Big Five (mean r=.049 versus .062).
Its bridge relation was nonzero (element r=.463; source-head/bridge-author
refit CI [.140,.621]) but did not outperform upstream. The current decision is
`LAYER_SPECIALIZATION_PARTIAL_EXPLORATORY`: task-local layer access is a
supported architecture candidate, while hard winner-take-all routing and a
universal combined person score are rejected. See
`docs/V8_HIERARCHICAL_EVIDENCE_STACK_THEORY.md` and
`reports/V8_HIERARCHICAL_EVIDENCE_STACK_PANDORA.md`.

The subsequent label-free synthetic identifiability line now treats V8 as a
typed graph rather than a single score chain. `V8-HJIC-1` passed recovery,
commutation, coverage, alias refusal, frozen-map information order,
route-nonontology, confound refusal, and reference specificity, but remained
partial because its shared-relation gate was logically too strong. HJIC-1A
then separated a relation-matrix license from a unique-mode license; it
preserved a partial result after `SIMPSON_MIXTURE` was falsely licensed in
8/60 repetitions. The prospective HJIC-1B correction passed all 10 gates:
shared relation/mode license rates were .983/.800, low-gap relation/mode rates
were 1.000/.000, both global and localized Simpson effects were detected in
all repetitions with zero final licenses, high-dimensional irrelevant
nuisance caused zero vetoes, collider sensitivity was always vetoed, and
synthetic truth was never read by licensing. HJIC-1B licenses only a
condition-invariance veto, not causal deconfounding or personality validity.
HJIC-1C then implemented the context-fibered relation field and an explicit
ecological decomposition. In 60 frozen repetitions with 999 null permutations
and 999 author bootstraps, all 13 gates passed. The covariance identity
\(J_T=J_W+J_B\) held to q95 error \(1.94\times10^{-15}\); pooled nominal 95%
coverage was .943. Global invariance, sign-reversal cancellation, ecological-
only structure, composition reweighting, in/out-of-sieve nuisance behavior,
low-singular-gap relation without a unique mode, and the context-reliability
frontier were all classified at or above their registered gates. Ecological-
only worlds received zero individual-relation licenses, and truth usage by
licensing was zero.

The subsequent event-to-relation seam preserved two informative partial
results before reaching a pass. SEAM-1 passed 9/10 gate families but detected
ecological structure in only .850 of repetitions because it incorrectly
reused the max-context local null for the single between-context operator.
SEAM-1A introduced a separate D0 between-null and raised ecological detection
to .967 with zero individual, held-out-null, or mismatch false ecological
licenses; it remained partial because the simulation had also silently
changed the latent-to-event measurement support between D0 and confirmation.
SEAM-1B made that assumption observable. It calibrates the worst principal-
angle alignment of raw replicated M3 supports, separately refuses support
non-invariance and support underresolution, and accepts rotations inside the
same support. In the independent 60x999 formal run, all 13 gate families
passed: clean seam and ecological detection were 1.000, both support-drift
worlds were detected 1.000 with zero final seam licenses, support
underresolution was detected 1.000, within-support-gauge false refusal was
.017, population coverage was .924, and truth usage remained zero.

This closes the registered synthetic event-to-M3-to-macro relation seam under
an auditable support-invariance requirement. It does not close M3-V4's
separate formal confirmation, identify a transport map after support drift,
or establish psychological validity. See
`docs/V8_HIERARCHICAL_IDENTIFIABILITY_PROTOCOL.md`,
`docs/V8_RELATIONAL_LIFT_SUPPORT_PROTOCOL.md`,
`docs/V8_NUISANCE_INVARIANCE_VETO_PROTOCOL.md`,
`docs/V8_CONTEXT_FIBERED_RELATION_PROTOCOL.md`,
`docs/V8_M3_HJIC_SEAM_PROTOCOL.md`,
`docs/V8_M3_HJIC_SEAM_1A_PROTOCOL.md`,
`docs/V8_M3_HJIC_SEAM_1B_PROTOCOL.md`, and the corresponding reports.

The current mathematical measurement object is formalized in
`docs/V8_CONDITIONAL_RESPONSE_GEOMETRY_THEORY.md`. It separates C1 opportunity
selection, C2 shared-condition response, population hierarchy/topology,
stable residual structure, uncertainty, and evidence. Anonymous technical
objects are not personality constructs until a later external-validity
mapping is supported.
The complete event-to-relation type graph, assumptions, estimands, and refusal
branches are consolidated in
`docs/V8_MICRO_MESO_MACRO_SEAM_CLOSURE.md`.

The initial V8.0 theory and executable refusal contract are documented in
`docs/V8_LLM_NATIVE_ASSESSMENT_THEORY.md` and
`docs/V8_EXECUTION_PLAN.md`. This is a technical development scaffold; it
adds no personality, state, reliability, clinical, or external-validity
result. The dev3 contract binds the prompt, semantic event schema,
deterministic aggregator, active/candidate manifests, promotion ledger, and
auditor attestation to verified hashes and an external active-bundle trust
root. Auditor, language-license, evidence-ledger, and clinical-signoff
artifacts require Ed25519 verification against a caller-supplied authority
registry, with signatures scoped to the exact contract, bundle, evidence root,
certificate, and claims they authorize. Its explanation certificate uses
typed evidence nodes, closed provenance links, paired counterfactual tests,
controlled language templates, and artifact-bound evidence licenses.
The V8.0 scaffold passed its independent adversarial contract audit; this
closes the technical boundary only and does not establish psychological or
clinical validity.

The full currently executable V8.1-V8.4 battery was completed on 2026-07-24.
The overall decision is `V8_TECHNICAL_CORE_NOT_CLOSED`. V8.2 explanation
fidelity and V8.3 planted-world component identification passed. V8.1 achieved
200/200 valid outputs, macro-F1 0.9981, minimum ICC 0.9734, and cross
prompt/model CKA 0.9992, but failed the frozen run-drift gate
(0.1196 > 0.10), so the LLM remains renderer-only. In V8.4, the semantic
channel did not improve frozen PANDORA V7 geometry
(\(\Delta\)AUC=-0.0368, 95% CI [-0.1658, 0.0895]) and all four real-text run
CKAs were below 0.70. MEPS showed a local +0.1061 AUC increment
[0.0076, 0.2273], but its run CKA was only 0.5534 and the result is not
promoted. See `reports/V8_FULL_TECHNICAL_EXPERIMENT_REPORT.md` and
`reports/V8_FULL_PROVENANCE_AUDIT.md`; the provenance audit passed 70/70
checks. See also `docs/V8_EXECUTION_PLAN.md`. V8.5 human repeated-measurement
and external construct validation were not run.

A subsequent constrained-interpreter experiment implemented the corrected
role split in which GRAIN is the sole numerical channel and the LLM only
observes explicit behavior, renders compiled evidence-bound atoms, and audits
them. The 200-profile planted formal gate passed (observer macro-F1 0.943,
Fleiss kappa 0.988, interpretation coverage 0.988, evidence-edge F1 lower
bound 0.967). PANDORA runtime and repeated-input checks also passed, but the
formal real-text decision remained `V8_INTERPRETER_RENDERER_ONLY`: all 14
discovery links collapsed to `novelty_expression`, only 3/80 held-out
half-profiles had candidates, same-author AUC was 0.500, and neighbor AUC was
0.525. The interpreter exactly passed through the deterministic candidate set,
so it added no demonstrated selection information. Secondary corpora were
stopped after the primary gate failed. See
`reports/V8_INTERPRETER_STABILITY_REPORT.md`.

The next label-free method audit localized an upstream geometry bottleneck.
The frozen sorted landmark-distance profile had effective rank 1.446 and
discarded which structurally distinct landmark generated each distance. A
permutation- and Euclidean-isometry-invariant canonical coordinate was built
from intrinsic landmark-distance fingerprints; all 16 current landmarks had
unique fingerprints. Its scale-residual form reached source-disjoint
same-author cosine AUC 0.774, with author-cluster estimate 0.796
[0.687, 0.886], versus 0.498 for sorted distances. The paired delta was
+0.280 [0.154, 0.387], scale-matched AUC was 0.754, and topology-coupling
shuffle reduced AUC by 0.271 to 0.503. This is an opened-panel exploratory
mechanism result, not a personality or clinical-validity result. A fresh
registered author panel is required before changing the frozen V7 geometry or
reconnecting the behavior interpreter. See
`reports/V8_CANONICAL_ORBIT_GEOMETRY_REPORT.md`.

That fresh internal gate has now been run. All 240 V7 eligible authors were
excluded before deterministic sampling from the PANDORA raw-comment pool.
Among 156 source-eligible authors, 89 passed frozen geometry support.
Canonical scale-residual cosine AUC was 0.691, with author-cluster estimate
0.689 [0.636, 0.740] and permutation p=0.00010; sorted distance was 0.497.
The paired gain was +0.190 [0.118, 0.261], the gain over spectral energy was
+0.109 [0.056, 0.161], and topology shuffling removed 0.190 AUC. Decision:
`V8_CANONICAL_SCALE_RESIDUAL_INTERNAL_FRESH_PASS`. This confirms the
author-geometry mechanism within PANDORA; it still does not establish a
personality construct, cross-corpus transport, or clinical validity. The next
bounded step is to reconnect this frozen geometry to the existing behavior
cache without new LLM calls.

That reconnection is complete. Canonical geometry self-author AUC was 0.735,
but the unchanged three-segment/six-event behavior view remained at 0.556.
Cross-modal AUC was 0.547 [0.447, 0.616], distance alignment was 0.143
(p=0.073), and no stable registered links survived. Decision:
`V8_CANONICAL_GEOMETRY_PASS_BEHAVIOR_VIEW_STOP`. The geometry mechanism is no
longer the active bottleneck; the current explicit behavior object is. Prompt
or renderer tuning is not justified. See
`reports/V8_CANONICAL_BEHAVIOR_BRIDGE_REPORT.md`.

The behavior bottleneck has now been decomposed. A 24-author,
12-comment-per-half high-resolution observer pilot achieved repeated atomic
event macro-F1 0.849, but the preregistered condition-residual object failed
(AUC 0.385 at twelve comments). No-call diagnostics showed that strict
observer intersection and sparse exact-subreddit residualization removed the
stable author structure. A deterministic five-family hierarchy over the same
explicit evidence reached opened-panel AUC 0.699 [0.554, 0.798], p=0.0010;
the two observer repetitions were 0.669/0.683 and cross-model macro-F1 was
0.771. Its nested 3/6/9/12-comment curve rose
0.589/0.639/0.679/0.699.

Decision:
`V8_BEHAVIOR_V21_CANDIDATE_FROZEN_CONDITION_UNRESOLVED`. The result supports
a technical author-relative choice-and-expression candidate, not personality,
emotion, diagnosis, or condition-invariant response. Human coding and a fresh
author panel are required before any geometry bridge. See
`reports/V8_BEHAVIOR_V21_CANDIDATE_REPORT.md`.

The next gate is executable without more model calls. Its blind human-coding
packet contains 48 training, 336 natural-prevalence, and 192
boundary-enriched segments; each coder receives 528 opaque items, and 192
segments have hidden independent-model predictions for audit. The evaluator
has explicit waiting, adjudication, pass, and stop states and cannot calculate
observer accuracy from blank files. Fresh-author and C1/C2 thresholds are
frozen in `configs/v8_behavior_v21_fresh_protocol.json`. Human coding has not
yet been performed, so the scientific result remains the opened technical
candidate. See `docs/V8_BEHAVIOR_V21_HUMAN_AND_FRESH_PROTOCOL.md`.

A no-call fresh-panel preflight also passed the author/thread support gate:
300/300 scanned candidates supported two `link_id`-disjoint 32-comment
halves, and 190 authors were frozen as 60/20/80/30
discovery/calibration/confirmation/reserve. However, exact-condition C2 is not
identifiable in Reddit: only five supported subreddits covered 15.8% of
discovery segments, and confirmation structural completeness under those
shared conditions was 0%. The fresh run may therefore test only the joint/C1
object after human coding; C2 requires fixed-condition material. See
`reports/V8_BEHAVIOR_V21_FRESH_PREFLIGHT_REPORT.md`.

The available 46-person MEPS material was also audited without reading raw
text. It has three shared prompts and exactly three direct-answer slots per
participant/condition, but no independent repeat of a condition. Zero
participants meet the six-opportunity minimum across all prompts; only 2/46
meet six AI-chat turns across all prompts. MEPS is therefore an ontology and
procedure pilot only, not C2 confirmation. See
`reports/V8_BEHAVIOR_V21_MEPS_C2_SUPPORT_AUDIT.md`.

The C2 estimator itself has now passed an independent final planted-world
battery: `V8_BEHAVIOR_C2_PLANTED_WORLD_PASS` (70/70 registered checks).
The frozen binary score used exactly six observations per condition and
excluded author-specific standard errors. At SNR 0.50 it achieved same-author
AUC 0.951, while the separate Firth link-scale inference track recovered the
planted operator with median cosine 0.843, author-distance Spearman 0.660,
recovery slope 0.993, analytic CI coverage 0.968, and bootstrap-t coverage
0.904. C1-only information remained null on the C2 score (AUC 0.499), and
unshared, insufficient, or inconsistent condition coordinates refused
output. This is a technical identification result only; human observer
accuracy and real fixed-condition C2 remain open. See
`reports/V8_BEHAVIOR_C2_PLANTED_WORLD_REPORT.md`.

A further hierarchical limit experiment tested whether apparent author
structure survives when within-group individuality tends to zero:

\[
B_u=B_0+G_{k(u)}+\varepsilon D_u.
\]

All registered core checks passed. In the group-only world, ordinary
same-author AUC remained 0.864 but within-group same-author AUC was 0.500,
proving that ordinary author matching can be entirely explained by group
membership. In the individual-only world, within-group AUC was 0.866. Stable
residual energy followed the expected square law at the oracle level
(\(\varepsilon^{1.999}\)) and a compressed but monotone law in the estimated
score (\(\varepsilon^{1.687}\)); the current design's minimum detectable
individuality was \(\varepsilon=0.50\). C1-only group structure and
single-observer artifacts were both correctly separated from C2 individual
structure. That experiment left the discrete-versus-continuous topology
comparison unresolved. See `reports/V8_VANISHING_INDIVIDUALITY_REPORT.md`.

That topology question has now been closed in planted space, but not in real
text. The first topology-margin rule stopped after ring-to-curve errors; the
revised independent-seed open-set rule passed at its registered low-noise
margin. Minimum clear-world accuracy was 0.894 at N=320 and 0.926 at N=640,
all registered ambiguous primary worlds were refused, and the primary
wrong-decisive/null one-sided 95% upper bounds were 0.00597. Conditional
affine/permutation invariance was 0.974-0.982. Sensitivity is deliberately
reported as a boundary: at noise ratio 0.25 every clear world was refused.
Decision: `V8_C2_TOPOLOGY_MARGIN_PLANTED_PASS`. This distinguishes technical
population geometries in simulation; it does not discover personality types
or establish real-text topology. See `reports/V8_TOPOLOGY_MARGIN_REPORT.md`
and `reports/V8_TOPOLOGY_MARGIN_INDEPENDENT_AUDIT.md`.

The next affine response-set experiment represented each author as a bounded
line, surface, or volume under shared conditions rather than one point. Its
audited code gate passed: same-condition/free-image AUC 1.000/1.000, relation
balanced accuracy 0.9657, finite-scale dimension error 0.0863,
map-equivalence graph F1 1.000, cross-view Jaccard 0.9979, and attack refusal
1.000. A shared condition anchor generated a complete 120-edge raw graph but
zero pair-specific map-equivalence edges, so geometric intersection alone
cannot be interpreted as interpersonal affinity. Independent methodology
decision: `PARTIAL`; the gate covers fixed low-noise affine templates only,
and nonlinear persistence, transversality, real text, and psychological
interpretation remain closed. See
`reports/V8_RESPONSE_SET_INCIDENCE_REPORT.md`.

The nonlinear incidence-multiplicity extension has now passed its final
V2.3 planted battery. Four clear response-group worlds had minimum median
AUC/F1/ARI 1.000/1.000/1.000 and minimum claim rate 0.950; five null worlds
each had 0/160 group claims (worst one-sided upper 0.0185), isolated
transverse contacts had 0/160 claims, and all registered attacks refused.
A global common anchor connected all 24 author trajectories but produced no
group claim, while true groups were recovered at multiplicity 6. Thus
intersection degree alone is not similarity; the candidate object is a
condition-matched, scale-persistent, cross-view-stable, population-specific
incidence hyperedge. Decision:
`V8_INCIDENCE_MULTIPLICITY_PLANTED_PASS`. This remains a simulated technical
code-gate result, not evidence that real-text intersections are personality
similarity. Independent methodology decision is `PARTIAL`: a fitted
whole-map distance baseline also obtained AUC 1.0 in every clear and
challenge world, so incidence has not yet shown incremental information.
See `reports/V8_INCIDENCE_MULTIPLICITY_REPORT.md` and
`reports/V8_INCIDENCE_MULTIPLICITY_INDEPENDENT_AUDIT.md`.

The distance-matched V3/V3.1 battery has now isolated what that object adds.
Positive and counterfactual path populations were constructed with identical
whole-map distance geometry: whole-map AUC was 0.501-0.504, while
condition-aligned persistent-subset AUC, F1, and ARI were all 1.000 in three
registered positive worlds. Positive group claims were 600/600;
asynchronous, overlap-chain, rotating-membership, and two null worlds each
had 0/200 group claims (one-sided 95% upper 0.01487). V3.1 also repaired
hidden persistent-subset recovery and required cross-view support at the same
condition and radius. Independent decision:
`PASS_TECHNICAL_PLANTED_ONLY`.

The result is narrower than “intersections are personality similarity.”
Minimum same-condition distance and a soft local kernel also achieved AUC
approximately 1.0 in the positive worlds. What is established is that local
condition-aligned structure can survive after integrated whole-path distance
has been neutralized, and that a no-chaining hypergraph can express a
simultaneous multi-author core. Raw line count is not informative: a common
anchor can connect all authors without a group-specific claim. See
`reports/V8_INCIDENCE_INCREMENTAL_V31_REPORT.md`.

The V3.2/V3.3 strong-chain sequence then separated higher-order geometry from
simple information loss. V3.2 showed that collapsing condition-indexed
recurrence into one aggregate pair matrix destroys concurrency information.
V3.3 gave three pairwise comparators the complete condition-radius adjacency
tensor; all three recovered 500/500 simultaneous cores and rejected 500/500
strong chains. The accepted theorem is therefore about retaining condition
indices, not generic hypergraph superiority. See
`reports/V8_INCIDENCE_STRONG_CHAIN_V32_INDEPENDENT_AUDIT.md` and
`reports/V8_INCIDENCE_GRAPH_FAIRNESS_V33_INDEPENDENT_AUDIT.md`.

V3.4 isolated one genuinely higher-order object. Two paired worlds had
exactly the same author-pair adjacency in every condition, radius, and
observer view. In one, each planted six-author set fit inside one common
ball; in the other, all pairs were still adjacent but the six points had no
common ball. Over 500 fresh pairs, tensor mismatches were 0, pairwise outputs
matched 500/500, the common-ball estimator recovered the feasible six-author
sets 500/500, and made 0/500 six-author claims in the infeasible world
(one-sided 95% upper 0.00597). All four 200-run controls passed.
Decision: `V8_COMMON_BALL_INCREMENTAL_V34_PASS`.

This gives a precise meaning to an intersection: it is a recurring
multi-author joint-feasibility relation, not a count of incident lines.
Multiplicity alone is not similarity, and even this stronger relation is
not yet personality similarity. Full continuous pairwise distances already
determine minimum-enclosing-ball geometry; the incremental result is only
beyond a finite thresholded binary adjacency tensor in the registered
two-dimensional simulator. Real-text existence and psychological validity
remain closed. See `reports/V8_COMMON_BALL_INCREMENTAL_V34_REPORT.md` and
`reports/V8_COMMON_BALL_INCREMENTAL_V34_INDEPENDENT_AUDIT.md`.

V3.5 executed the previously missing planted-world geometry controls.
Exact common-ball birth scales agreed with numerical truth to
`8.88e-16`; continuous decisions agreed with 9/17/33-point radius grids in
all cases; persistent groups were recovered 200/200 while matched nulls
produced 0/200 group claims. Local curve/surface relations were correctly
classified 2200/2200, all 400 boundary cases were refused, and held-out
nonlinear sheets had AUC 1.000. Decision:
`V8_SCALE_NULL_TRANSVERSAL_MANIFOLD_V35_PASS`; independent decision:
`PARTIAL_TECHNICAL_PASS`. The nonlinear AUC is a local transversality score,
not general manifold reconstruction, and intersection dimension was not
independently recovered. These perfect low-noise planted results validate a
narrow estimator battery, not real-text geometry.
See `reports/V8_SCALE_NULL_TRANSVERSAL_MANIFOLD_V35_REPORT.md`.

V3.6 then separated a junction's geometry from its temporal routing kernel.
The same spacetime junctions supported pass-through, random, and cue-guided
routing, each recovered 500/500. Static marginals could not identify the
world (accuracy 0.316), while event-level transition information did.
Spatial coordinates alone collapsed three repeated stages (accuracy 0.333);
adding time recovered their order perfectly. Cue-guided routing made all 27
depth-three leaves addressable; random routing visited almost the whole tree
but had near-zero channel capacity and goal accuracy near `1/27`. A guided
near-miss retained perfect cue routing while failing the common-junction
gate. The tree/addressability result is partly entailed by the deterministic
generator, and explicit time recovery is a construction check. The supported
statement is that the registered common-ball criterion and cue routing are
logically independent; it is not a thought or intelligence claim. Frozen
decision: `V8_SPACETIME_JUNCTION_FLOW_V36_PASS`; independent decision:
`REGISTERED_DGP_TECHNICAL_PASS / TREE_CAPACITY_PARTIAL`. See
`reports/V8_SPACETIME_JUNCTION_FLOW_V36_REPORT.md`. The V3.6.1 post-seal
scope audit removed sparse path-MI bias: random raw conditional MI 0.411
became -0.0001 after matched permutation correction, while cue-guided routing
retained adjusted MI 0.451 and generalized perfectly to held-out cue-path
combinations. This remains deterministic simulator evidence, not planning or
intelligence; see
`reports/V8_SPACETIME_JUNCTION_FLOW_V361_SCOPE_CORRECTION_REPORT.md`.

V3.7A then made routing author-specific. In a sealed hidden-low-rank synthetic
world, the anonymous author-relative routing operator reached truth
correlation 0.862, split-session reliability 0.650, unseen-context reliability
0.824, and within-group AUC 0.963 across 200 confirmation populations.
Group-only structure raised ordinary author AUC to 0.848 but left within-group
AUC at 0.500, demonstrating why group-conditioned scoring is necessary.
Independent decision: `PASS_WITH_MAJOR_CAVEATS`. The core low-rank recovery
result stands, but variance-source attribution, formal single-author
confidence intervals, fully group-free recovery, and an information-theoretic
sample limit remain open. See
`reports/V8_AUTHOR_ROUTING_OPERATOR_V37A_REPORT.md`.

V3.7B removed the oracle junction window. A geometry-and-order-only locator
recovered the registered pause-plus-perpendicular-cusp family with F1 0.9996
and P95 location error one sample. The blind operator correlated 0.959 with
the oracle-window operator and retained 1.001 of its held-out predictive gain;
cue-leak author claims were 0/200. Canonical decision:
`V8_BLIND_JUNCTION_LOCALIZATION_V37B_PASS`; independent decision:
`PASS_WITH_CAVEATS`. This is a narrow synthetic signature-localization
result. The oracle/blind comparison reused the same events, mask stress was
negligible, and the planted signature closely matched the locator. It is not
open-world event discovery or evidence for thought nodes, intelligence,
personality, clinical meaning, or real text. See
`reports/V8_BLIND_JUNCTION_LOCALIZATION_V37B_REPORT.md` and
`reports/V8_BLIND_JUNCTION_LOCALIZATION_V37B_INDEPENDENT_AUDIT.md`.

V3.7C then removed true-group centering, separated blind and oracle event
panels, added transported path families, and registered MAR/MNAR analyses.
All 20 sealed canonical gates passed. In the core arm, group-free operator
truth correlation was 0.963, independent-oracle correlation 0.935,
split-session reliability 0.740, unseen-context reliability 0.936, and
hard-neighbor author AUC 0.932. A 32-event arm fell to truth correlation
0.526 and unseen-context reliability 0.363, establishing a finite-budget
boundary. Out-of-family and high-noise locator F1 remained 0.984 and 0.962.
Under registered MAR, AIPW excess NRMSE was 0.021 versus 0.103 for
available-case estimation.

The key V3.7C result is a separation between operator recovery and individual
identification. Across true ranks 2/4/6/8, truth correlation stayed near 0.96,
while hard-neighbor AUC changed from 0.777 to 0.961, 0.992, and 0.998.
Low-dimensional author spaces can therefore be measured accurately yet remain
locally crowded. Independent decision: `PASS_WITH_CAVEATS`. Rank 8 and lambda
0.3 are working hyperparameters, MNAR remains a broad sensitivity envelope,
and transport is limited to registered synthetic path families. See
`reports/V8_GROUP_FREE_ROUTING_TRANSPORT_V37C_REPORT.md` and
`reports/V8_GROUP_FREE_ROUTING_TRANSPORT_V37C_INDEPENDENT_AUDIT.md`.

V3.7D mapped the finite-sample boundary between recovery and identity. An
initial in-cohort analysis was rejected after showing mean hard-AUC optimism
of 0.098. The corrected exploration and sealed 40-world confirmation fitted
the stable basis on 96 authors and evaluated entirely disjoint, nested author
sets. All 13 confirmation gates passed. At 128 events, rank-2 truth
correlation stayed near 0.98 while hard-neighbor AUC fell from 0.892 to 0.605
as evaluation authors increased from 32 to 192; the paired AUC loss was
0.288 [0.281, 0.294]. Conversely, a fixed rank-8 estimator retained rank-12
identity AUC above 0.93 while truth correlation stayed near 0.77; a
true-rank sensitivity restored truth correlation to 0.940. At rank 8,
recovery and identity both passed in every 128-event population. Recovery and
identity are therefore bidirectionally separable, not nested, in the
registered synthetic design. This is not personality or real-text evidence.
See
`reports/V8_DIMENSION_DENSITY_EVENT_BUDGET_V37D_CONFIRMATION_REPORT.md` and
`reports/V8_DIMENSION_DENSITY_EVENT_BUDGET_V37D_INDEPENDENT_AUDIT.md`.

V3.7E then tested the strongest alternative explanation for the reverse
rank-12 result: fixed estimator under-capacity. A four-fold author-level
one-standard-error selector used 128 calibration authors, while 256
external-reference and 96 evaluation authors remained disjoint. All 16
sealed gates passed. In 60 flat-spectrum worlds, rank 4/8/12/16 was selected
exactly. At rank 12, fixed rank8 truth correlation was 0.783 and
identity-without-recovery occurred in 93.3% of worlds; adaptive rank raised
truth correlation to 0.952 and changed all worlds to
recovery-plus-identity. Opportunity standardization reduced eight-panel
systematic drift by 0.686 [0.669, 0.703], and a planted population shift was
recovered with direction cosine 0.998 and projected amplitude 1.006. Decision:
`PASS_MISSPECIFICATION_EXPLAINED`. The V3.7D reverse example was a valid
fixed-rank counterexample but did not persist under adaptive capacity. The
external router supports contrast transport; because the projection center
still comes from calibration authors, absolute external norms and
single-author uncertainty remain open. See
`reports/V8_ADAPTIVE_RANK_FIXED_REFERENCE_V37E_REPORT.md` and
`reports/V8_ADAPTIVE_RANK_FIXED_REFERENCE_V37E_INDEPENDENT_AUDIT.md`.

V3.7F replaced the calibration-cohort origin with disjoint router and
zero/norm reference panels, then added event/reference/rank-subspace
uncertainty and an explicit residual-sufficiency test. All 25 sealed gates
passed across 30 fresh four-world populations. Event-only and full-pipeline
Monte Carlo coverage were 0.944 and 0.952. In an exact rank-12 control, the
scorer-only omitted-space AUC was 0.498; in a 48-direction power-law world,
the finite-budget residual AUC was 0.863 [0.844, 0.882]. A registered
full-space-or-soft rule reduced dense hard capacity floor by 35.0%, while
event-only asymptotic error was 0.0035 and a planted state-alias world retained
a 0.243 positive floor. Decision:
`PASS_EVENT_NOISE_ZERO_TOTAL_FLOOR_POSITIVE`; independent ruling:
`PASS_WITH_MAJOR_CAVEATS`. This supports information-preserving reliability
weighting, not the claims that every token contains personality or that total
prediction error is zero. See
`reports/V8_EXTERNAL_ZERO_UNCERTAINTY_V37F_REPORT.md` and
`reports/V8_EXTERNAL_ZERO_UNCERTAINTY_V37F_INDEPENDENT_AUDIT.md`.

## V8 real-text density-resolution update (2026-07-29)

A label-free three-corpus audit now distinguishes local replicated density,
capacity resolution, cross-corpus spectral order, and psychological meaning.
PANDORA and Essays each confirmed scale-free resolution regions for anonymous
order-free marginal M and order-specific transition K families. PANDORA
confirmed 671/835 M and 464/755 K capacity-sharpness cells; Essays confirmed
700/835 M and 393/755 K cells. All four D0 internal Haar tests had p=.01 and
effective ranks were about 35--41. X was refused because its D1/D2 author
counts, 46/42, were below the frozen 48-author gate.

The apparent opposite PANDORA/Essays mask nesting did not survive a
pair-symmetric shared-gauge replay with equal D0/D1/D2 counts of
420/296/269. The registered M direction reversed at the point-estimate level,
and the K direction remained only a weak trend whose simultaneous band did
not clear zero. The accepted result is therefore
`LOCAL_SCALE_FREE_RESOLUTION_CONFIRMED__CROSS_CORPUS_SPECTRAL_ORDER_NOT_SUPPORTED`.
This is technical real-text structure, not a factor inventory, personality,
emotion, state, diagnosis, or clinical validity. See
`reports/V8_SUPPORT_RESOLUTION_SCALE_FREE.md` and
`reports/V8_SPECTRAL_ORDER_REPLAY.md`.

## V8 permutation-orbit correction (2026-07-29)

The K family is no longer treated as one presumed dynamic axis. Every
four-event path is enumerated over all 24 permutations and decomposed into:

- event-set susceptibility \(V\): what the fixed utterance multiset permits
  under reordering;
- observed phase \(q\): where the author's actual order lies after
  regularized within-orbit whitening.

The apparent common PANDORA--Essays event-set geometry is robust against a
block-Haar null that preserves the four K feature blocks and all spectra,
D1/D2 HS excess is .093/.159 and fidelity excess is .116/.170; all four
max-family \(p=.002\), with positive bootstrap lower bounds.

Observed-order phase is not supported. The full raw-K statistic-level null
has maxT \(p=.762\)--.966. After orbit whitening, D1 remains only a trend
(\(p=.211/.249\)) and D2 is below its random-order mean
(\(p=.967/.955\)). The current headline is therefore:

An additional composition knockout preserved corpus, split, context, event
position, every event vector marginal, and local text-length rank while
breaking natural within-author co-occurrence. These pseudo sets reproduced
the common geometry: D1 maxT \(p=.635/.405\), D2
\(p=.750/.755\). The final headline is therefore:

`K_OPERATOR_MARGINAL_BACKGROUND_IDENTIFIED__NATURAL_COMPOSITION_AND_OBSERVED_PHASE_NOT_DETECTED`

The final corpus-local signed residual test also finds no stable author
composition increment. PANDORA D1/D2 maxT \(p=.865/.800\); Essays
\(p=.995/.995\). No positive-part projection was used. The K branch is
therefore closed at the **Conditional Marginal Orbit-Susceptibility
Operator (CMOSO)**:

\[
\mathcal T_{K,c}
=
E_Z E_{\prod_j P_c(x_j\mid Z,j)}
\operatorname{Cov}_{\pi\in S_4}[K(\pi\{x_1,\ldots,x_4\})].
\]

This is an operator calibration/background object, not an author
condition/opportunity response, personality factor, time-arrow result,
cognitive mechanism, diagnosis, or clinical score. See
`reports/V8_ORDER_STATISTIC_NULL.md`,
`reports/V8_PERMUTATION_ORBIT_PHASE.md`, and
`reports/V8_EVENT_SET_COMPOSITION_KNOCKOUT.md`, and
`reports/V8_CORPUS_LOCAL_COMPOSITION_RESIDUAL.md`.

## V8 background-quotient concordance update (2026-07-30)

The order-free M family was then tested against pseudo authors that preserve
corpus, split, context, event slot, local length rank, and complete event
vectors while perturbing natural author grouping. An audit found that the
historical nonzero cyclic shift was a valid generative knockout but not an
exact permutation null: it excluded fixed points and the observed identity
assignment. The complete M analysis was therefore rerun with uniform
within-block permutations whose support includes both.

Under the corrected exchangeable null, normalized signed concordance survives
in all three corpora. D1/D2 link excess is .01650/.01533 in PANDORA,
.06299/.07299 in Essays, and .20973/.22887 in X-market; every paired lower
bound is positive. The corresponding same-author AUCs (.560/.559,
.691/.710, and .788/.786) remain descriptive technical statistics.

Declared opportunity, template, and collection profiles were then fitted on
D0 and applied unchanged. Signed concordance remains positive in all three
corpora after this sensitivity filtration: PANDORA D1/D2
\(.01354/.01741\), Essays \(.05526/.06491\), and X-market
\(.07391/.10854\), with positive lower bounds and corrected significance.
This is not subtraction of noise; it is survival relative to a declared
opportunity model.

The filtered spectrum resolves no stable global linear axis in any corpus.
The earlier X rank-3 M and rank-1 strict-shape axes are therefore retained
only as historical raw-quotient findings; they do not survive the declared
opportunity layer. A subsequent axis-free relation audit finds:

- PANDORA: short-scale RBF relation correspondence at multiplier .5;
- X-market: multi-scale RBF relation correspondence at .5 and 1.0;
- Essays: signed scalar concordance only;
- no corpus: a replicated linear axis or a closed RBF-minus-linear nonlinear
  increment.

The result is a stronger **separation theorem for the empirical claims**:
signed concordance, stable factor axes, and reproducible author-relation
geometry are different objects. PANDORA and X preserve pairwise author
relations in context-stratified block aggregates without furnishing a common
coordinate chart. These aggregates weight retained within-context author
pairs and contain no cross-context relation.

The same-author cross-context follow-up remains underresolved. A subsequent
strictly nested audit fixed the same 120 authors, the same twelve-event source
pool, and one twelve-event-fitted operator while revealing 4/6/8/10/12-event
subsets. In the primary twelve-minus-eight contrast, five of six relation
cells increased, but D1 AskReddit decreased by .0848 and every pointwise and
simultaneous interval crossed zero. Across all 15 possible eight-event
pair-compositions, cross-context excess increased in 15/15 schedules in both
held panels (median deltas .0620/.0637), whereas within-context directions
varied by composition. This replaces the earlier informal “all cells rise”
reading: event count and event composition are separate measurement facets,
and neither transport nor a universal minimum text budget is established.
The entire RGC/transport/budget chain remains opened-panel development. See
`docs/V8_EXCHANGEABLE_BACKGROUND_AUDIT_PROTOCOL.md`,
`reports/V8_EXCHANGEABLE_BACKGROUND_AUDIT.md`,
`docs/V8_CBQ_CONCORDANCE_SPECTRUM_THEORY.md`,
`reports/V8_NUISANCE_FILTRATION.md`,
`reports/V8_FILTERED_CONCORDANCE_SPECTRUM.md`,
`reports/V8_RESIDUAL_GEOMETRY_CORRESPONDENCE.md`,
`reports/V8_CONTEXT_GEOMETRY_TRANSPORT.md`, and
`reports/V8_CONTEXT_TRANSPORT_RESOLUTION_FRONTIER.md`,
`docs/V8_NESTED_INFORMATION_BUDGET_PROTOCOL.md`, and
`reports/V8_NESTED_INFORMATION_BUDGET.md`.

A historical scale-development alignment audit stress-tests GRAIN against
representative design, Generalizability Theory, construct validation,
state-trait theory, invariance, and argument-based validation. GRAIN is a
methodology foundation rather than a scale-development project. Its most important
unclosed technical requirements are a declared generalization universe,
frozen reference-population scoring, person-by-facet error decomposition,
conditional score uncertainty, response-process evidence, and invariance.
See `docs/SUICA_SCALE_DEVELOPMENT_ALIGNMENT_AUDIT.md`.

Current real-text state:

`K_BRANCH_CLOSED_AT_CMOSO__M_SIGNED_CONCORDANCE_ALL_THREE__FILTERED_GLOBAL_AXES_NONE__PANDORA_SHORT_SCALE_AND_X_MULTI_SCALE_CONTEXT_STRATIFIED_RELATION_CORRESPONDENCE__CONTEXT_TRANSPORT_INFORMATION_BUDGET_UNDERRESOLVED__HUMAN_CONSTRUCT_VALIDITY_OPEN`

## Provenance

Frozen from the private development repository `project persona` at commits
`154822a`, `05be394`, `cad83d5`, `c27727b`, `1c417fa`, `8447541`, `5189168`,
`b9f65a6`, `0650936`, `5485a02` (+ the freeze commit recorded in
`docs/FREEZE_NOTES.md`). Built with AI-assisted research under the
builder/auditor protocol documented in the guide; seven audit rounds caught
and corrected real artifacts in five of them — the audit trail is part of
the method.
