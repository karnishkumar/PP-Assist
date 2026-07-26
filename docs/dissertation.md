# PP-Assist: An LLM-Assisted Privacy-Preserving Interaction Interface for Safeguarding Sensitive User Data During AI-Based Querying

**Student:** Karnish Kumar Durairaj  **Student ID:** 250470239
**Programme:** EP4DIS MSc Dissertation  **Supervisor:** Dr Nitin Naik
**Allocated topic:** LLM-assisted privacy-preserving inference

---

## Abstract

Large language models are now queried in natural language by non-specialists across healthcare, finance and public administration, and every such query is a disclosure. The defensive literature is dominated by backend controls — differentially private training, federated learning, output filtering — which act on the model or the pipeline and are, from the user's side, invisible. Nothing in the interaction itself tells a person that the sentence they are about to send contains a national insurance number, a diagnosis and a postcode, or what that combination is worth to an adversary. This dissertation addresses that gap at the point of interaction.

**Scope and approach.** The work follows a design-science research strategy with a mixed-methods evaluation: an artifact is built, then measured quantitatively against baselines, and an instrument for a qualitative within-subject user study is delivered alongside it. The artifact, **PP-Assist**, is a local-first interface that detects sensitive spans as a query is typed, scores the resulting privacy risk on an explainable 0–100 scale, proposes reformulations, sanitises the query, forwards only the sanitised text to the model, and re-hydrates the answer locally against a placeholder mapping that never leaves the machine.

**Aims and objectives.** The aim is to design, build and evaluate such an interface and to establish, by measurement rather than assertion, how much disclosure it prevents and what that protection costs. Five objectives operationalise this: analyse the gap in existing interfaces; design a context-aware detection-and-feedback architecture; implement risk scoring and safe reformulation in a working prototype; evaluate leakage reduction against unprotected baselines and instrument a usability study; and synthesise deployable recommendations.

**Methodology.** A seeded synthetic corpus of 650 span-labelled queries (500 train / 150 test) across thirteen entity types was generated, together with a deterministic gold risk rubric that is independent of the scoring engine. A five-layer detection stack (validated pattern rules, postcode-anchored address assembly, Microsoft Presidio over spaCy, an optional fine-tuned RoBERTa token classifier, and an optional semantic layer), a noisy-OR risk scorer with co-occurrence linkage, and a six-strategy reformulation engine were implemented as a pure-Python core behind a FastAPI service and a React interface. Evaluation comprised thirteen harness modules covering detection accuracy, a mechanical error taxonomy, risk error and calibration, whole-value and token-level leakage, a lexical utility proxy, five baseline conditions, layer ablations, seven adversarial perturbations and a six-rung privacy–utility frontier. Every headline carries a seeded percentile bootstrap 95 % confidence interval, and every artifact is byte-identical between runs.

**Principal findings.** On the held-out 150-query test split the shipped engine reaches micro-F1 **0.875** [0.835, 0.909] at IoU ≥ 0.5 and reduces whole-value disclosure from **339/339** under an unprotected baseline to **20/339** — a **94.1 %** [91.7 %, 96.3 %] reduction — at a lexical-retention cost of 0.555 against an unprotected 1.000. Five findings are non-obvious. First, the residual leakage is not diffuse: **16 of the 20 surviving values are a single entity type, `MEDICAL_CONDITION`, for which no layer in the default stack has a detector**, so the limitation is a named structural gap rather than an accuracy shortfall. Second, **half of all false positives (23/48) are fragments of genuine sensitive entities**, meaning strict precision understates what the system achieves in disclosure terms. Third, **adversarial robustness inverts the clean-text ranking**: the strongest detector on clean text degrades most under character-level obfuscation (ΔF1 **+0.381** under leetspeak) and over-fires most on benign bait (**+1.130** spurious spans per query), while the deterministic layer it beats is unmoved by both. Fourth, on the privacy axis used here **coverage rather than strategy determines protection** — four different reformulation policies tie at 0.941 — so the sweep of strategies the design assumed would trade privacy against utility in fact moves utility alone. Fifth, and methodologically the sharpest, **a defect the error taxonomy surfaced was repaired and the repair lowered the headline detection score while reducing disclosure**: strict F1 fell 0.803 → 0.799 as whole-value leakage fell 21 → 20, because strict span matching penalises an approximate boundary on a value it nonetheless removed. Detection F1 is therefore not merely an imperfect proxy for privacy; it can move against it.

**Honest limits.** All quantitative results are measured on synthetic, template-generated text; the synthetic-to-real generalisation gap is deliberately left **unmeasured** rather than estimated, and the pipeline that would close it under ethics approval is delivered but unrun. **No usability study was conducted**, so the two human-facing research questions remain unanswered; what is delivered is a consent-gated, anonymous, withdrawable instrument and a complete mixed-methods analysis pipeline, together with the finding that below six participant pairs the exact signed-rank test cannot reach significance at any effect size.

**Keywords:** privacy-preserving NLP, large language models, text sanitisation, named-entity recognition, privacy risk scoring, human-centred privacy, privacy–utility trade-off.

---

## Table of Contents

1. Introduction
2. Literature Review
3. Research Design and Methodology
4. Results and Discussion
5. Conclusions and Recommendations
References
Appendix A — Project plan, milestones and risk register
Appendix B — Repository map and reproduction commands
Appendix C — Full result tables
Appendix D — Ethical documentation summary

## List of Figures

| Figure | Title | Source |
| --- | --- | --- |
| 2.1 | Where privacy defences act across the LLM lifecycle | `docs/figures/fig_threat_surface.png` |
| 3.1 | PP-Assist system architecture | `docs/figures/fig_architecture.png` |
| 3.2 | The PP-Assist query pipeline and the network boundary | `docs/figures/fig_pipeline_flow.png` |
| 3.3 | Detection: five independent layers, one arbitration rule | `docs/figures/fig_detection_stack.png` |
| 3.4 | Request sequence: typing, previewing and sending | `docs/figures/fig_sequence.png` |
| 3.5 | Evaluation design and its circularity controls | `docs/figures/fig_evaluation_design.png` |
| 3.6 | Usability-study instrument and its data-protection design | `docs/figures/fig_study_flow.png` |
| 4.1 | Interface: the first-run consent gate | `docs/figures/shot_1_consent_gate.png` |
| 4.2 | Interface: the empty composer | `docs/figures/shot_2_empty_interface.png` |
| 4.3 | Interface: live analysis of a sensitive query | `docs/figures/shot_3_live_analysis.png` |
| 4.4 | Interface: per-span explanation and strategy chips | `docs/figures/shot_4_span_review.png` |
| 4.5 | Interface: the re-hydrated answer from a real local model | `docs/figures/shot_5_protected_response.png` |
| 4.6 | Interface: the transparency panel, expanded | `docs/figures/shot_6_protection_detail.png` |
| 4.7 | Interface: the Baseline (unprotected) control condition | `docs/figures/shot_7_baseline_condition.png` |
| 4.8 | Per-type detection F1 | `docs/figures/result_detection_f1_by_type.png` |
| 4.9 | The failure-mode ladder | `docs/figures/fig_taxonomy_ladder.png` |
| 4.10 | Failure modes by count | `docs/figures/result_failure_modes.png` |
| 4.11 | Predicted vs gold risk | `docs/figures/result_risk_scatter.png` |
| 4.12 | Reliability diagram | `docs/figures/result_calibration.png` |
| 4.13 | Leakage by condition | `docs/figures/result_leakage_by_condition.png` |
| 4.14 | Utility proxy distribution | `docs/figures/result_utility_similarity.png` |
| 4.15 | Baseline comparison B0–B4 | `docs/figures/result_baseline_comparison.png` |
| 4.16 | Layer ablation | `docs/figures/result_ablation_layers.png` |
| 4.17 | Adversarial degradation heatmap | `docs/figures/result_adversarial_degradation.png` |
| 4.18 | Privacy–utility frontier | `docs/figures/result_pareto_privacy_utility.png` |
| 4.19 | Trained detector per-type F1 | `docs/figures/result_trained_model_f1_by_type.png` |

Figures 3.1–3.6 and 4.9 are drawn by `scripts/make_dissertation_figures.py`; Figures 4.1–4.7 are captured from the running application by `scripts/capture_screenshots.mjs`; all remaining figures are written by the evaluation harness. Every one regenerates byte-identically.

## List of Tables

| Table | Title |
| --- | --- |
| 1.1 | Objectives, where addressed, and status |
| 2.1 | Literature search strategy |
| 2.2 | Comparative synthesis of privacy-preserving approaches |
| 3.1 | Project phases: plan against delivery |
| 3.2 | Detection layers |
| 3.3 | Entity inventory, risk weights and default strategy |
| 3.4 | Risk bands |
| 3.5 | Corpus composition |
| 3.6 | Sampling strategy |
| 3.7 | Constructs and their operationalisation |
| 3.8 | Experimental conditions B0–B4 |
| 3.9 | Software and pinned versions |
| 4.1 | Detection accuracy, full engine |
| 4.2 | Per-type detection performance |
| 4.3 | Type confusions and unmatched predictions |
| 4.4 | False-negative failure modes |
| 4.5 | False-positive failure modes |
| 4.6 | Effect of the merge-truncation repair |
| 4.7 | Risk scoring against gold risk |
| 4.8 | Calibration summary |
| 4.9 | Calibration by prediction bin |
| 4.10 | Disclosure at the network boundary |
| 4.11 | Leakage reduction by entity type |
| 4.12 | Lexical retention by arm |
| 4.13 | Five conditions on three axes |
| 4.14 | Cumulative detection-layer ablation |
| 4.15 | Co-occurrence multiplier ablation |
| 4.16 | Adversarial F1 degradation |
| 4.17 | Adversarial false-positive probe |
| 4.18 | Six-rung policy ladder |
| 4.19 | Trained detector, entity-level seqeval |
| 4.20 | Security audit outcome |
| 4.21 | Research questions and the evidence for each |
| 5.1 | Contributions mapped to evidence |

---

# 1. Introduction

## 1.1 Background and context

Large language models have moved from research prototypes to everyday infrastructure in under five years. They sit behind customer-service assistants, coding tools, search interfaces and internal enterprise applications, and they have put natural-language data analysis into the hands of people with no technical training. That accessibility is the point of the technology, and it is also where its privacy problem begins. When a claims handler types *"Please draft a reply to the complaint from Claire Robson, born 26 July 1968, who lives at Studio 60J, Sophie Fields, Nicholasstad E2S 4TQ … her National Insurance number is SM768154C, and the claim concerns treatment for hypertension"*, they have disclosed a name, a date of birth, a full postal address, a government identifier and a special-category health attribute in a single sentence — to a third-party service, in clear text, in the ordinary course of doing their job. That sentence is not hypothetical: it is the query used in the walkthrough of §4.1, and the system scores it **96.3 / 100, Critical**.

These concerns are empirically grounded rather than speculative. Carlini *et al.* (2021) demonstrated that an adversary with only query access to GPT-2 could recover hundreds of verbatim training sequences, some containing real names, addresses and telephone numbers, establishing memorisation as a concrete attack vector. Carlini *et al.* (2022) then showed the effect is systematic: memorisation scales predictably with model size, with duplication of an example in the training data, and with the amount of context an attacker supplies. Nasr *et al.* (2023) closed the obvious escape route by extracting training data from *production*, alignment-tuned systems, showing that instruction tuning conceals memorisation without removing it.

A second and arguably sharper threat does not depend on memorisation at all. Staab *et al.* (2024) showed that current models can infer personal attributes — location, income, sex — from ordinary text at accuracy approaching that of a determined human investigator and at a fraction of the cost. Mireshghallah *et al.* (2024) reached a compatible conclusion from a contextual-integrity perspective, finding that models routinely fail to respect the norms governing what information may flow where. The implication reframes the problem entirely: risk is no longer confined to what a model has stored, but extends to what it can deduce from whatever the user types. That places the *moment of interaction* at the centre of the threat model, which is precisely where existing defences are absent.

## 1.2 Problem statement

The dominant technical responses operate at the backend. Differentially private training (Abadi *et al.*, 2016; McMahan *et al.*, 2018), federated learning (McMahan *et al.*, 2017), corpus de-duplication, and input/output filtering all act on the model, the training pipeline or the stored data. They are valuable and, in several cases, formally grounded. They share three limitations that matter here. They protect explicit identifiers far better than inferred or relational information, which is now among the most serious threats (Staab *et al.*, 2024; Lukas *et al.*, 2023). They operate before or after the point of use and are invisible to the person at the keyboard, who receives no feedback about whether their own input is risky. And they impose a persistent cost in accuracy, latency or energy that grows with the strength of the guarantee (Strubell, Ganesh and McCallum, 2019).

Winograd (2023) makes the complementary legal argument: the notice-and-choice model at the heart of much privacy law fits LLMs poorly, because users cannot foresee downstream uses, information absorbed into a model cannot readily be withdrawn, and machine unlearning remains unsolved. The consequence is a widening gap between what these systems can do and how well the people using them are equipped to protect themselves. Closing that gap requires protection the user can *see and act on*, at the moment of disclosure — and requires that its benefit and its cost both be measured, because a privacy tool whose protection is asserted rather than quantified is indistinguishable from privacy theatre.

## 1.3 Research questions

**RQ1.** To what extent do current LLM querying interfaces expose users to sensitive-data leakage, and what protection do they offer at the moment of interaction?

**RQ2.** Can automated privacy-risk detection and scoring be embedded in a real-time interface without materially reducing the utility of the model's responses, and what is the measured magnitude of the privacy gain and the utility cost?

**RQ3.** How does context-aware feedback — highlighting sensitive input and suggesting safe reformulations — affect users' privacy awareness and behaviour during AI-based querying?

**RQ4.** How do users judge the trustworthiness and usability of a privacy-preserving interface of this kind?

RQ1 and RQ2 are answered by measurement in Chapter 4. RQ3 and RQ4 require human participants; §4.14 reports, in full and without hedging, that no study was run, that the instrument to run one is complete, and what the instrument's own statistical properties imply about the study that should follow.

## 1.4 Aim and objectives

**Aim.** To design, build and evaluate an LLM-assisted privacy-preserving interaction interface that helps users identify and reduce sensitive-data leakage during AI-based querying in real time, combining automated risk detection, context-aware feedback and safe input reformulation in a single system while preserving the utility of the underlying model.

**Table 1.1 — Objectives, where addressed, and status**

| # | Objective | Where addressed | Status |
| --- | --- | --- | --- |
| O1 | Analyse existing LLM querying interfaces and privacy-preserving mechanisms to identify where real-time user protection is missing | Ch. 2 | Complete |
| O2 | Design a context-aware, LLM-assisted interface that both detects sensitive data and provides actionable feedback during querying | §3.3, §4.1 | Complete |
| O3 | Develop and integrate algorithms for automated privacy-risk scoring and safe input reformulation within a working prototype | §3.3, §4.1–4.7 | Complete |
| O4 | Evaluate the system through usability studies and a comparison of leakage rates against baseline LLM interactions | §4.6, §4.8 (leakage: complete); §4.14 (usability: **instrument delivered, study not run**) | Partial |
| O5 | Synthesise findings into evidence-based recommendations for deployable, user-centred privacy-preserving AI systems | Ch. 5 | Complete |

O4 is reported as partial rather than complete. The leakage comparison against a genuine unprotected baseline is measured on 150 held-out queries with confidence intervals; the human study is not. Marking this honestly is a substantive methodological position, not a caveat: presenting an unrun study as complete would be the single most damaging thing this dissertation could do to its own credibility.

## 1.5 Contributions

1. **A working, reproducible artifact.** ~27,800 lines of typed Python and ~3,200 lines of TypeScript implementing the full detect → score → sanitise → send → re-hydrate → log pipeline, with 767 Python tests and 112 frontend tests that pass offline with no API key. Figures 4.1–4.7 show it running.
2. **A quantified privacy result with an explicit control arm.** 94.1 % [91.7 %, 96.3 %] reduction in whole-value disclosure against a measured, not assumed, unprotected baseline of 339/339.
3. **A mechanical error taxonomy** that attributes every one of 85 detection errors to a named failure mode and a responsible layer, using per-layer detection passes rather than inference from merged output — and which surfaced a genuine defect in the engine's own overlap-resolution rule.
4. **An adversarial robustness result that contradicts the clean-text ranking**, showing that structure attacks and content attacks break different layers and that the best clean-text detector is neither the most robust nor the most precise under bait.
5. **A demonstration that the standard privacy axis is coverage-bound**, so a strategy sweep that the design predicted would trade privacy against utility in fact moves utility alone — a limitation of the measure, reported as such.
6. **A complete, ethically-designed usability instrument** with a mixed-methods analysis pipeline, together with the pre-registered observation that the proposed sample size bounds what any such study could detect.

## 1.6 Structure

Chapter 2 reviews the literature across four connected areas and derives the research gap. Chapter 3 sets out the research design, the artifact architecture, the data strategy, the measures, the statistical methods, the reproducibility protocol and the ethical position. Chapter 4 presents and discusses the results — beginning with an annotated walkthrough of the delivered system — comparing them to the literature and stating what each does not establish. Chapter 5 concludes and recommends.

---

# 2. Literature Review

## 2.1 Scope and method of the review

This review covers four connected areas: the privacy threat surface that large language models introduce; the techniques proposed to reduce those threats, both formal and heuristic; the governance and human-factors work that frames how users are protected; and the environmental cost of large models, which is a design constraint on any protective mechanism that adds computation. It concentrates on peer-reviewed and heavily cited work published since the arrival of transformer-based language models, because that is where the specific risks addressed here have been documented, but it reaches back to the foundational anonymisation and re-identification literature where the conceptual apparatus originates.

**Table 2.1 — Literature search strategy**

| Element | Detail |
| --- | --- |
| Databases | ACM Digital Library, IEEE Xplore, ACL Anthology, USENIX proceedings, arXiv |
| Core terms | *large language model*, *privacy*, *sanitisation*, *de-identification*, *differential privacy*, *membership inference*, *named entity recognition*, *re-identification* |
| Strategy | Keyword search, then forward and backward citation chaining from the most-cited results |
| Inclusion | Peer-reviewed venues preferred; preprints included where they are the primary or only record of a widely adopted result, and identified as preprints in the reference list |
| Exclusion | Non-archival blog posts, vendor white papers, and sources whose bibliographic details could not be verified |
| Period | Primarily 2019–2025, extending to 2000–2018 for foundational anonymisation and usable-security work |

A note on sourcing is warranted. An earlier draft of this project's proposal cited a set of sources whose bibliographic details could not subsequently be verified. Those entries have been discarded rather than carried forward, and every work cited below is a published, checkable item with a named venue. This is not a stylistic preference: a literature review is a claim about what is known, and an unverifiable citation is an unverifiable claim.

## 2.2 The privacy threat surface of large language models

### 2.2.1 Memorisation and extraction

Research on LLM privacy began with the observation that models remember their training data. Carlini *et al.* (2021) provided the first large-scale demonstration, recovering hundreds of verbatim sequences from GPT-2 with query access alone, including real names, addresses and telephone numbers. Carlini *et al.* (2022) established that this is systematic rather than incidental: memorisation grows log-linearly with model capacity, with example duplication, and with attacker-supplied context, so larger and more capable models are, if anything, more exposed. Zhao *et al.* (2024) approached the same phenomenon from the inside, using interpretability methods to describe how knowledge is distributed across model components and why identifiable tokens such as names and numbers are retained more readily than generic text.

The obvious counter-argument — that these attacks target older or open models, and that commercially aligned systems behave differently — was addressed directly by Nasr *et al.* (2023). Their divergence attack pushed a production, alignment-tuned assistant out of its persona and caused it to emit memorised training data at rates far above normal, recovering thousands of unique examples for a modest query budget. The finding is important for the present work because it establishes that **alignment hides the memorisation problem without solving it**: a system that appears safe in ordinary use can leak under adversarial prompting, which means that a user's trust in the *apparent* safety of a commercial assistant is not a reliable guide to the actual risk of what they type into it.

### 2.2.2 Inference without memorisation

A second branch of the threat concerns what can be learned about a person from data the model has never seen. Membership inference (Shokri *et al.*, 2017) lets an adversary determine whether a specific record was in the training set, which is itself disclosive when set membership is sensitive. Pan *et al.* (2020) showed general-purpose language models vulnerable to this and to embedding inversion, recovering input text from vector representations. Huang, Shao and Chang (2022) demonstrated that pre-trained models will surface personal information such as email addresses when prompted appropriately, and Lukas *et al.* (2023) showed personally identifiable information reconstructible even after protective measures, with leakage depending heavily on defence configuration.

Staab *et al.* (2024) mark the decisive shift. Given a short passage of ordinary text, contemporary models infer attributes such as location, income and sex with accuracy approaching a determined human investigator's, at roughly 1 % of the cost and 0.5 % of the time. This is not extraction and no defence targeting the training pipeline addresses it. Mireshghallah *et al.* (2024) generalise the concern through Nissenbaum's (2004) contextual-integrity framework: privacy violations are not simply about *whether* information is revealed but about whether the flow respects the norms of the context in which it was shared. Under that framing, a query typed into an assistant is a contextual boundary crossing regardless of what the model subsequently does with it — which is exactly the framing an interface-level defence requires.

### 2.2.3 Consolidation

The surveys by Li *et al.* (2023) and Das, Amini and Wu (2024) organise these strands into taxonomies of attack and defence, and reach a common conclusion: privacy risk in LLMs is multi-layered, appears at training, fine-tuning and inference, and no single countermeasure addresses all of it. The OWASP Foundation (2025) reaches the same conclusion from a practitioner's angle, listing sensitive-information disclosure among the top risks for LLM applications and explicitly identifying user input as a disclosure channel. What none of this literature does is measure or mitigate the disclosure that occurs *before* the model does anything at all.

## 2.3 Text sanitisation and de-identification

The most direct defence removes sensitive content from text before it reaches the model, and this is a mature field with roots predating LLMs entirely.

**Formal anonymisation models.** Sweeney (2002) introduced *k*-anonymity, requiring each record to be indistinguishable from at least *k*−1 others on quasi-identifiers, and demonstrated (Sweeney, 2000) that the combination of ZIP code, date of birth and sex uniquely identifies a large majority of the US population. That result is the intellectual origin of any co-occurrence-aware risk model, including the one implemented here: it establishes that a set of individually weak attributes can be jointly identifying. The optimism of the anonymisation programme was subsequently constrained. Narayanan and Shmatikov (2008) de-anonymised the Netflix Prize dataset against IMDb; Ohm (2010) argued from these results that robust anonymisation of rich data is not achievable; and Rocher, Hendrickx and de Montjoye (2019) estimated that 15 demographic attributes suffice to re-identify 99.98 % of individuals in any incomplete dataset. The Article 29 Data Protection Working Party (2014) incorporated this into regulatory guidance, distinguishing anonymisation from pseudonymisation and noting that the latter remains personal data under EU law — a distinction this project adopts explicitly rather than claiming an anonymisation it does not achieve.

**Applied de-identification.** Clinical text de-identification is the most developed applied strand. The i2b2 shared tasks (Uzuner, Luo and Szolovits, 2007; Stubbs, Kotfila and Uzuner, 2015) established the evaluation conventions the field still uses — entity-level precision, recall and F1 against hand-annotated gold spans — and Dernoncourt *et al.* (2017) showed neural sequence models outperforming rule-based systems on that benchmark. Two lessons transfer. First, rule-based and statistical approaches fail differently, which is an argument for ensembles rather than replacement — a claim this dissertation converts from an assertion into a measurement in §4.9. Second, the field's near-perfect reported F1 scores are achieved on *domain-specific, structurally regular* text; performance on unconstrained prose is materially worse, a caveat that applies with full force to any result measured on generated data.

**Text-specific privacy models.** Sánchez and Batet (2016) proposed *C*-sanitised, an information-theoretic criterion under which a document is sanitised with respect to an entity if no residual term reduces uncertainty about it beyond a threshold — the first formal treatment of the *inferential* disclosure that entity removal misses. Anandan *et al.* (2012) approached the same problem through generalisation. Lison *et al.* (2021) survey the field and identify its central unsolved problem precisely: models detect and mask explicit identifiers well, but perform poorly on the indirect and relational references that carry most residual re-identification risk. Pilán *et al.* (2022) supplied the missing evaluation infrastructure with the Text Anonymization Benchmark, a hand-annotated corpus with an explicit distinction between direct and quasi-identifiers, and made the methodological point that recall-oriented metrics understate risk because a single missed quasi-identifier can undo an otherwise complete sanitisation. §4.8 of this dissertation reproduces that point empirically: the condition with the higher detection F1 protects *less*.

**Differentially private text.** Feyisetan *et al.* (2020) and Yue *et al.* (2021) apply calibrated noise in embedding space to produce text with formal guarantees. Both are honest that the guarantee is over a specific, bounded notion of neighbouring input, and both report substantial utility cost. Their relevance here is cautionary: they show what a *genuine* differential-privacy claim on text requires, and by contrast make clear that ad-hoc numeric perturbation without a defined neighbouring-dataset relation, sensitivity bound or budget accountant is a mechanism and not a guarantee.

**Tooling.** Microsoft Presidio (Microsoft, 2024) is the de-facto open-source baseline, combining regular expressions, checksum validators and spaCy-based NER (Honnibal *et al.*, 2020) behind a common analyser interface. It is the natural external comparator for any new detection system, and is used as condition **B2** in Chapter 4.

## 2.4 Formal privacy: differential privacy and federated learning

Differential privacy (Dwork, 2006; Dwork and Roth, 2014) provides the field's strongest formal guarantee, bounding the influence any single record can have on an output. Abadi *et al.* (2016) made it practical for deep learning through gradient clipping, noise addition and a moments accountant for tracking the cumulative budget; McMahan *et al.* (2018) applied it to recurrent language models, demonstrating feasibility and quantifying the accuracy cost. The recurring limitation is intrinsic rather than incidental: the noise that protects individuals degrades the model, and selecting an ε that is simultaneously meaningful and usable for a large model trained on natural language remains contested.

Federated learning (McMahan *et al.*, 2017) attacks the same problem by keeping raw data on-device and sharing only model updates. It removes one class of exposure but not inference from the shared model, and adds communication and coordination overhead. Composing it with differential privacy is possible but compounds both the accuracy and the computational cost.

Both are training-time interventions. Neither has anything to say about a user who types a national insurance number into an inference-time prompt, which is the disclosure this work addresses. This is not a criticism of the techniques but an observation about their scope, and it is the clearest structural reason why interface-level protection is complementary to rather than competitive with them. Figure 2.1 makes the point graphically: the stages the two families cover do not overlap.

**Figure 2.1 — Where privacy defences act across the LLM lifecycle.** Each family of defence is placed against the lifecycle stage it intervenes at, with the corresponding threat above. The stage at which a user types a query is covered by none of the established defences, and it is the stage at which the disclosure this dissertation measures actually occurs.

![Where privacy defences act across the LLM lifecycle](figures/fig_threat_surface.png)

## 2.5 Governance, consent and user awareness

A distinct body of work examines LLM privacy through law, ethics and human factors, and converges on the case for protection users can see.

Winograd (2023) argues that notice-and-choice fits LLMs poorly: users cannot foresee downstream uses, information absorbed into a model resists withdrawal, and machine unlearning is unsolved, so a person wishing to exercise a deletion right has little recourse. Winograd further concludes that technical fixes such as sanitisation and differential privacy, while valuable, do not by themselves cover the range of harms. Fjeld *et al.* (2020), surveying thirty-six AI principle documents, found privacy and human control recurring in nearly all of them — broad normative agreement, coupled with near-total silence on realisation in working systems. Cavoukian's (2011) Privacy by Design principles supply the design vocabulary — privacy as the default setting, end-to-end lifecycle protection, visibility and transparency, respect for user privacy — and this project's architecture maps to them directly (the default policy protects every detected type; the transparency panel of Figure 4.6 shows exactly what was sent), but the principles are prescriptive rather than empirical and do not tell a designer what protection actually costs.

Bender *et al.* (2021) situate these concerns within a critique of scale: models trained on vast, poorly curated web data absorb the private and biased material that data contains; scale makes behaviour hard to audit; and costs fall unevenly on groups least likely to benefit. Lu *et al.* (2025), surveying alignment and safety methods, repeatedly frame the problem as a trade-off between output quality and behavioural constraint — a framing that transfers directly to interface-level privacy, where every protective step must be weighed against the usefulness of the answer.

The human-factors literature contributes the most uncomfortable lesson. Whitten and Tygar (1999) established, in the founding study of usable security, that a cryptographically sound tool whose interface users cannot understand provides no security in practice; their participants, all technically educated, could not reliably encrypt an email with PGP 5.0. The generalisation is that **security and privacy properties are realised through the interface or not at all**, which is the strongest available argument for the position this dissertation takes — and, equally, the reason §4.14's admission that no user study was run is a material limitation rather than a formality. Nielsen's (1994) usability engineering methods and Brooke's (1996) System Usability Scale, the standard instruments, measure task efficiency and satisfaction, not whether a warning changed what a person chose to disclose. The specific empirical question of whether real-time privacy feedback alters disclosure behaviour during LLM interaction is, as far as this review found, unaddressed.

## 2.6 Evaluation practice: how this field measures itself

Because the contribution claimed here is partly methodological, the review also examined how privacy-preserving NLP systems are evaluated.

**Detection metrics.** Entity-level precision, recall and F1 against hand-annotated gold spans, following CoNLL-2003 conventions (Tjong Kim Sang and De Meulder, 2003) over BIO-tagged sequences (Ramshaw and Marcus, 1995), are near-universal. Pilán *et al.* (2022) note that these metrics were designed for information extraction, where a missed entity costs recall, not for anonymisation, where a missed *quasi*-identifier can undo the entire sanitisation — an asymmetry that argues for reporting disclosure directly rather than inferring it from F1.

**Utility metrics.** Lexical overlap and embedding cosine similarity dominate, using TF-IDF vectors (Salton and Buckley, 1988) or sentence embeddings (Reimers and Gurevych, 2019). Both measure textual similarity, not whether the sanitised text still supports the task. LLM-as-judge protocols (Zheng *et al.*, 2023) are an increasingly common substitute, and Zheng *et al.* themselves document the position and verbosity biases that make an unvalidated judge an indicator rather than a measurement.

**Calibration.** Where a system emits a risk score rather than a binary decision, calibration is the appropriate criterion. Expected calibration error over binned predictions (Naeini, Cooper and Hauskrecht, 2015; Guo *et al.*, 2017) and squared-error scores in the Brier (1950) tradition are the standard instruments. Guo *et al.* (2017) further establish that modern neural networks are systematically overconfident, which motivates checking the *direction* of miscalibration and not merely its magnitude — under-confidence in a risk meter is the unsafe direction, because it understates danger. §4.5 finds exactly that direction.

**Uncertainty and inference.** Percentile bootstrap intervals (Efron, 1979; Efron and Tibshirani, 1993) are the appropriate tool for a single fixed test set. For paired within-subject designs, the Wilcoxon signed-rank test (Wilcoxon, 1945) or the paired *t*-test apply depending on a normality check (Shapiro and Wilk, 1965), with family-wise error controlled by Holm's (1979) sequentially rejective procedure and effect sizes reported alongside significance (Cohen, 1988). Qualitative material is conventionally analysed by reflexive thematic analysis (Braun and Clarke, 2006), with inter-coder reliability reported as Cohen's (1960) κ.

**The gap in practice.** What is conspicuously rare in the LLM-privacy literature is the combination: a genuine unprotected control arm, confidence intervals on every headline, layer ablations that isolate each component's marginal contribution, adversarial perturbation, and an error taxonomy that says *why* the system failed rather than only *how often*. This dissertation's methodological contribution is to assemble that combination for a single artifact and to report what it reveals, including where it is unflattering.

## 2.7 Sustainability considerations

Strubell, Ganesh and McCallum (2019) quantified the environmental cost of large NLP models, estimating that training a single large model with neural architecture search could emit carbon comparable to several cars over their lifetimes, and called for researchers to report and weigh these costs. Bender *et al.* (2021) connected the point to equity, noting that the burden of this consumption falls disproportionately on communities that benefit least.

This bears on privacy-preserving design in a specific and underappreciated way: **the strongest protective techniques are the most computationally expensive**. Differentially private training is substantially more costly than ordinary training (Abadi *et al.*, 2016); federated learning adds communication and coordination across many devices (McMahan *et al.*, 2017); and any design routing every query through an additional large model for privacy analysis doubles inference cost. The efficiency-versus-quality trade-offs Lu *et al.* (2025) describe apply directly.

The implication is that privacy-by-design and sustainability-by-design largely align, and this is a design constraint the present architecture takes seriously. Deterministic pattern matching and a compact NER model are orders of magnitude cheaper than an LLM call; a design that avoids retraining, avoids per-keystroke model invocation, and develops against synthetic rather than real sensitive data reduces environmental cost *and* limits exposure simultaneously. §4.15.3 returns to this with the measured latency figures, and §3.9 records the deliberate choice of a 125M-parameter encoder over a generative model for the one learned component.

## 2.8 Comparative synthesis

**Table 2.2 — Comparative synthesis of privacy-preserving approaches**

| Approach | Representative work | Acts at | Covers explicit PII | Covers inferred / relational | User-visible | Cost profile |
| --- | --- | --- | --- | --- | --- | --- |
| DP training | Abadi *et al.* (2016); McMahan *et al.* (2018) | Training | Indirectly | Indirectly | No | High compute; accuracy loss |
| Federated learning | McMahan *et al.* (2017) | Training | Indirectly | No | No | High comms; coordination |
| Corpus de-duplication | Carlini *et al.* (2022) | Pre-training | Partially | No | No | One-off, moderate |
| Rule/NER sanitisation | Microsoft (2024); Dernoncourt *et al.* (2017) | Pre-inference | **Yes** | Weak | No | Low |
| Formal text privacy models | Sánchez and Batet (2016); Yue *et al.* (2021) | Pre-inference | Yes | **Partially** | No | Moderate–high |
| Output filtering | Li *et al.* (2023) survey | Post-inference | Partially | No | Partially | Low |
| Policy analysis by LLM | Tang *et al.* (2023) | Post-hoc, on documents | n/a | n/a | No | Moderate |
| **Interface-level (this work)** | — | **At input, pre-inference** | **Yes (measured)** | **Partially (measured)** | **Yes** | **Low (~5 ms/query)** |

The final row is the position this dissertation occupies, and the table makes explicit that it is a *complement* to the others rather than a replacement: nothing in an input-side interface addresses training-data memorisation, and nothing in DP training addresses a user pasting a diagnosis into a prompt.

## 2.9 Limitations of the literature and the research gap

Five limitations recur across the reviewed work.

1. **Explicit identifiers are handled far better than inferred or relational information**, even though inference is now among the most serious threats (Staab *et al.*, 2024; Lison *et al.*, 2021; Lukas *et al.*, 2023). The techniques that address it formally (Sánchez and Batet, 2016) are not deployed in practice.
2. **Defences are invisible to the user.** DP, federated learning and filtering all operate where the user cannot see them and offer no feedback at the point where sensitive data is actually entered. Whitten and Tygar's (1999) finding implies this is not a cosmetic shortcoming.
3. **A persistent privacy–utility trade-off is acknowledged but rarely quantified with a control arm.** Papers report the protected system's performance; comparatively few measure what an *unprotected* baseline discloses on the same inputs, which is the only denominator that makes a reduction claim meaningful.
4. **Evaluation is frequently underpowered or under-specified.** Confidence intervals, layer ablations, adversarial probes and calibration analyses are individually common and jointly rare; error analysis is usually a list of examples rather than a taxonomy with attributable causes.
5. **The behavioural question is open.** The governance literature argues users should be empowered (Winograd, 2023; Fjeld *et al.*, 2020; Bender *et al.*, 2021), but whether real-time privacy feedback changes disclosure behaviour during LLM interaction appears not to have been tested empirically.

There is also a genuine tension worth naming, because it shapes the design. Alignment makes models *appear* safer while leaving memorisation intact (Nasr *et al.*, 2023), and the same capability that lets LLMs infer private attributes makes them powerful privacy-analysis tools (Tang *et al.*, 2023; Staab *et al.*, 2024). Capability cuts both ways. That argues for locating protection where the user interacts rather than assuming it follows from a safer model — and, more subtly, for being extremely careful about using an LLM to *perform* the privacy analysis, since doing so sends the unprotected text to precisely the kind of system the tool exists to defend against. §3.3.2 explains how this project handles that contradiction structurally, with a double gate that was closed for every result reported here.

**The gap this study addresses** lies between capable-but-invisible backend defences and everyday user behaviour: a context-aware, real-time interface that detects sensitive input as it is typed, scores the associated risk, and offers safer reformulations, while preserving utility and keeping the computational footprint modest — evaluated not merely on detection accuracy but on measured disclosure reduction against a genuine control, with intervals, ablations, adversarial probes and an attributable error taxonomy.

---

# 3. Research Design and Methodology

## 3.1 Research design

The study follows a **design-science research** strategy: an artifact is constructed to address a class of problem, and knowledge is produced by rigorously evaluating that artifact. This is combined with a **mixed-methods** evaluation, in two strands.

**Quantitative strand (executed).** Controlled measurement of the artifact on a labelled corpus, comparing five system conditions against an unprotected control, with layer ablations, adversarial perturbation, calibration analysis and a privacy–utility frontier. Every headline reports a 95 % bootstrap confidence interval.

**Qualitative strand (instrumented, not executed).** A within-subject usability study with 15–25 participants, comparing a Protected and a Baseline condition, with think-aloud protocol and semi-structured interviews analysed by reflexive thematic analysis. The instrument — consent gate, anonymous telemetry, withdrawal mechanism, statistical analysis and thematic-coding pipeline — is complete and tested. **No participants were recruited and no study was run.** §4.14 reports this and its consequences.

The design deliberately separates the *yardstick* from the *system being measured*. Three independence constraints are enforced architecturally and by test, not by convention, and they are drawn in Figure 3.5:

- The evaluation harness reads the committed corpus **file**; it never imports the corpus generator, so the measuring instrument cannot be the thing that produced the data.
- The scoring engine does not import the gold risk rubric; the two are independent implementations of one calibration, so exact agreement on gold spans is a meaningful cross-check rather than a tautology.
- The corpus generator imports no detector, so ground truth is never derived from the system under test.

These are the standard circularity controls of empirical systems research, made structural because a convention that is merely documented erodes across a project of this size.

## 3.2 Project plan and milestones

The project ran across the six phases set out in the approved proposal. Appendix A contains the Gantt chart and the risk-register outcome.

**Table 3.1 — Project phases: plan against delivery**

| Phase | Planned weeks | Key activities | Delivered |
| --- | --- | --- | --- |
| 1. Literature review and proposal | 1–4 | Review, refine problem, submit proposal | Yes |
| 2. System design and architecture | 5–8 | Interface design, detection algorithms, reformulation methods, dataset selection | Yes |
| 3. Implementation | 9–14 | Build interface; integrate detection, feedback and masking | Yes, extended |
| 4. Data collection and usability study | 15–18 | User testing, synthetic and participant data, surveys/interviews | **Synthetic data yes; user study not run** |
| 5. Evaluation and analysis | 19–22 | Quantitative metrics, qualitative feedback | Quantitative yes; qualitative n/a |
| 6. Writing and submission | 23–26 | Draft, figures, proofread, submit | Yes |

Implementation was delivered in nineteen numbered build phases, each committed separately so the build history is itself part of the artifact. Phases 0–14 delivered the system (scaffold, corpus, detection, scoring, reformulation, LLM clients and pipeline, logging, API, frontend, evaluation harness, study instrumentation, reproducibility hardening, the trained detector, and the real-text pipeline). Phases 15–19 delivered the evaluation depth that distinguishes this work: baselines and ablations, adversarial robustness, calibration and the Pareto frontier, mixed-methods study analysis, and the systematic error taxonomy. A subsequent security-audit pass hardened the HTTP layer (§4.13).

**Deviation from plan, and its cause.** Phase 4 was not completed as specified. Ethical approval for human participants was identified in the proposal as required, and the recruitment and approval process did not complete within the project window. The mitigation recorded in the proposal's own risk register — *"use synthetic datasets and anonymised open datasets"* — was applied to the quantitative strand, which is why that strand is complete and well-powered. It could not substitute for the human strand, which is therefore reported as unrun. The consequence for the research questions is stated plainly in §4.14 rather than absorbed into a caveat.

## 3.3 System architecture

PP-Assist is organised as a pure-Python core (`ppassist/`) with a thin HTTP adapter (`backend/`) and a browser interface (`frontend/`). Dependencies flow strictly one way — `backend` → `ppassist` — and the core imports no web framework, which is what makes every measured component testable in isolation with no network access.

**Figure 3.1 — PP-Assist system architecture.** Three tiers with a strictly one-way dependency rule. The red boundary marks the only component outside the user's machine; the invariant printed at the foot of the figure is enforced structurally, by the absence of a database column, an API field and a client type, rather than by a rule someone must remember.

![PP-Assist system architecture](figures/fig_architecture.png)

### 3.3.1 Pipeline

For each query the pipeline executes six stages, shown in Figure 3.2:

1. **Detect** sensitive spans.
2. **Score** the resulting privacy risk, 0–100, with a per-span breakdown.
3. **Suggest** reformulations (redact / pseudonymise / generalise / remove / keep / DP-numeric).
4. **Sanitise**, producing the text that will cross the network boundary plus a local placeholder→original mapping.
5. **Send** — and only the sanitised query is sent.
6. **Re-hydrate** the response locally against the mapping.

Three invariants are enforced rather than asserted. The mapping is local-only: it is never sent to a provider, never logged, and never returned by any API endpoint — the persistence layer has no column for it and the response schemas are written field by field so that a field added upstream cannot silently begin disclosing. Only `sanitized_query` crosses the network boundary, checked at the one point in the codebase where both the spans and the destination are known. And span offsets are half-open indices into the *original* query, validated so that `raw_query[start:end] == text` always holds.

**Figure 3.2 — The PP-Assist query pipeline and the network boundary.** Six stages run locally; stage 5 is the only one that touches the far side, and it carries the sanitised query alone. The mapping produced at stage 4 is consumed at stage 6 without ever crossing. The lower band shows the baseline control arm, which still detects and scores — so the control records what *would* have been protected — and then sends the raw query.

![The PP-Assist query pipeline](figures/fig_pipeline_flow.png)

### 3.3.2 Detection

Five layers, each independently testable, injectable and removable, each stamping its own name on every span it emits so that a layer's contribution is always a measured difference.

**Table 3.2 — Detection layers**

| Layer | Coverage | Confidence | Mode |
| --- | --- | --- | --- |
| `pattern` | EMAIL, PHONE, CREDIT_CARD (Luhn), UK_NI_NUMBER (published prefix rules), IBAN (ISO 13616 mod-97), IP_ADDRESS, PASSPORT, DATE / DATE_OF_BIRTH (context-gated), FINANCIAL_AMOUNT | 0.80–0.97 | always on |
| `address` | ADDRESS, assembled by walking left from a UK postcode to the premises line | 0.85 | always on |
| `presidio` | PERSON, ORG, LOCATION→ADDRESS, DATE_TIME→DATE, plus a custom UK NI recogniser | Presidio score, ≥ 0.4 | default |
| `trained` | All thirteen gold types, including MEDICAL_CONDITION, via a fine-tuned RoBERTa token classifier | Model softmax | opt-in |
| `semantic` | Relational and implicit disclosure via an LLM | 0.55 | double-gated, off |

A `merge` step resolves overlaps. Its central rule — **specificity outranks confidence** — was derived from an observed failure rather than assumed: Presidio scored the tail of a telephone number as `DATE_TIME` at 0.85, which on a confidence-first ranking beat the pattern layer's correct `PHONE` at 0.80 and replaced a correct 14-character answer with an incorrect 7-character one. Cross-detector confidences are not calibrated against one another, so a generic label must never displace a specific one on a score difference.

**Figure 3.3 — Detection: five independent layers, one arbitration rule.** Each layer runs over the raw text and contributes spans stamped with its own name; `merge` resolves overlaps by specificity, not by confidence. The red panel records the structural gap that §4.2, §4.4 and §4.6 all collapse onto.

![Detection layers and merge](figures/fig_detection_stack.png)

The optional semantic layer is the point at which the project's central methodological tension (§2.9) becomes concrete: it cannot judge sensitivity without reading the raw text, so enabling it moves the network boundary *in front of* detection. It requires two deliberate acts — an explicit argument and an environment setting, `ALLOW_RAW_QUERY_TO_PROVIDER`. The second exists because the layer fails open, and a component that silently disables itself on failure will also silently *enable* itself the moment a key appears in configuration. All reported results were produced with that gate closed and the layer genuinely inactive; the interface reports the gate's state permanently in its header, visible in every screenshot in §4.1 as *raw text to provider **blocked***.

`MEDICAL_CONDITION` has **no detector in the default stack, by design**. The only cheap approach is a gazetteer, and a gazetteer built from the corpus's own condition list would score near 1.0 by construction while measuring nothing. Leaving the gap open and reporting it is the honest alternative, and §4.2 shows the consequence.

### 3.3.3 Risk scoring

Scoring aggregates per-span evidence by noisy-OR with a linkage multiplier:

```
u          = 1 − Π (1 − wᵢ)        wᵢ = weight/100, damped 0.5× per repeat of a label
multiplier = 1 + linkage + density  capped at 1.8
score      = 100 · (1 − (1 − u)^multiplier)
```

**Table 3.3 — Entity inventory, risk weight and default strategy**

| Entity type | Weight | Default strategy | Detected by |
| --- | ---: | --- | --- |
| CREDIT_CARD | 34.0 | REDACT | pattern (Luhn) |
| UK_NI_NUMBER | 30.0 | REDACT | pattern (prefix rules), presidio |
| PASSPORT | 30.0 | REDACT | pattern (context-gated) |
| IBAN | 28.0 | REDACT | pattern (mod-97) |
| ADDRESS | 20.0 | GENERALIZE | address layer |
| MEDICAL_CONDITION | 18.0 | GENERALIZE | **none in default stack** |
| DATE_OF_BIRTH | 16.0 | GENERALIZE | pattern (context-gated) |
| PHONE | 14.0 | REDACT | pattern |
| EMAIL | 12.0 | REDACT | pattern |
| IP_ADDRESS | 10.0 | REDACT | pattern |
| PERSON | 8.0 | PSEUDONYMIZE | presidio |
| DATE (generic) | 8.0 | GENERALIZE | pattern, presidio |
| FINANCIAL_AMOUNT | 7.0 | GENERALIZE | pattern |
| ORG | 6.0 | PSEUDONYMIZE | presidio |
| *unmodelled label* | 5.0 | REDACT | any |

**Table 3.4 — Risk bands**

| Band | Range | Interface treatment |
| --- | --- | --- |
| Low | [0, 25) | green |
| Medium | [25, 50) | amber |
| High | [50, 75) | orange |
| Critical | [75, 100] | red, with an explicit "do not send this unprotected" line |

The linkage term implements the *k*-anonymity insight (Sweeney, 2000, 2002) that combinations identify where individual attributes do not: five co-occurrence families raise the multiplier when, for example, a person and a date of birth appear together. Figure 4.3 shows this live — the demonstration query fires *identity triple* (+0.50), *person strong identifier* (+0.25) and *contact pair* (+0.10) for a combined multiplier of ×1.80, the ceiling.

Three design decisions are worth recording. Detector **confidence is deliberately not a weight**, because cross-layer confidences are uncalibrated and using them would import that miscalibration in the unsafe direction — a real identifier found by a cautious layer would score below a spurious one found by a confident one. The interface states this explicitly to the user rather than hiding it (visible in Figure 4.4: *"Confidence is shown for transparency and is deliberately not used as a weight in the risk score"*). Unmodelled labels score a non-zero default (5.0) rather than zero, so a detector flagging something real always moves the score. And the density term ships **disabled**, because gold risk is a function of entity types alone and cannot have a density factor; enabling it by default would mix detection error with a term the rubric does not model. It is implemented and tested so that it can be ablated.

### 3.3.4 Reformulation

Six strategies (REDACT, PSEUDONYMIZE, GENERALIZE, REMOVE, KEEP, DP_NUMERIC) are mapped to entity types by policy, per Table 3.3.

Two refusals are safety rules rather than gaps. **Structured credentials are never pseudonymised**: a Luhn-valid fake card number is a real card number for somebody, and a well-formed fake NI number is somebody's, so the pseudonym table simply has no entry for these types and falls back to redaction. **Semantic attributes are never pseudonymised** either: replacing *type 2 diabetes* with *asthma* changes the question and returns a confidently wrong answer that reads like a right one. Substituting a *reference* is safe; substituting an *attribute the answer depends on* is not. Where a reserved range exists, surrogates are drawn from it — RFC 2606 domains, RFC 1918 addresses, Ofcom's never-allocated telephone ranges — for the same reason the corpus generator implements the published NI format rather than trusting a library.

`DP_NUMERIC` is included, tested, and **ships in no default policy**, and its documentation states at length that it claims no formal guarantee: there is no neighbouring-dataset relation for a number in one user's sentence, sensitivity would be an operator's declared assumption because free-text numbers are unbounded, and nothing tracks a budget. This position follows directly from what Feyisetan *et al.* (2020) and Yue *et al.* (2021) show a genuine claim requires.

### 3.3.5 Interface

A React 19 + TypeScript client renders a live risk meter, span highlighting with per-entity explanations, a reformulation review panel with per-type strategy chips, a Protected/Baseline condition switch and a first-run consent gate. Three requests exist and only one can send anything: `/analyze` on a 400 ms typing pause, `/reformulate` for the preview, and `/query` on an explicit click. `/analyze` deliberately calls no model and writes no log row — invoking a model from it would send the query keystroke by keystroke, which is the exact disclosure the tool exists to prevent. Figures 4.1–4.7 show the delivered interface at each stage.

**Figure 3.4 — Request sequence: what happens as a user types, previews and sends.** Four phases across five participants. The notes record why each design decision is what it is; the last phase is the only one that reaches a provider.

![Request sequence](figures/fig_sequence.png)

## 3.4 Data collection strategy

### 3.4.1 Synthetic corpus (primary)

**Rationale.** Measuring detection requires span-level ground truth. Hand-annotating real correspondence at the required scale was infeasible within the ethics timeline, and — decisively — real personal data cannot be committed to a repository whose purpose is reproducibility. A seeded synthetic generator produces exact ground truth at zero disclosure risk, which is what makes every number here regenerable on a clean checkout.

**Construction.** A Faker-backed generator emits templated queries across thirteen entity types. Offsets are computed **during template assembly, never searched for**, because `str.find` would mislabel any repeated value; a validator enforces `text[start:end] == value` so a malformed example cannot be constructed. Checksum-bearing values are genuinely valid: credit-card numbers satisfy Luhn, IBANs satisfy mod-97, and UK NI numbers implement the published prefix and suffix rules — the library's own `ssn()` generator was found to emit `ZZ341928T`, whose prefix and suffix are both unissued, and is not used.

**Table 3.5 — Corpus composition**

| Property | Train | Test |
| --- | ---: | ---: |
| Queries | 500 | 150 |
| Labelled spans | 1,151 | 339 |
| Entity types present | 13 | 13 |
| Clean queries (no sensitive content) | 15.0 % (exact quota) | 23 of 150 |
| Gold risk, mean / max | 35.4 / 94.3 | — |
| Seed | 42 | 42 + 100000 |
| Splits disjoint by text | yes (the build CLI fails rather than emitting an overlap) | |

The clean share is an exact quota rather than a sampling probability: an earlier draft sampled per example and let the clean fraction decay with corpus size, which would have confounded any false-positive rate measured on clean text. Clean templates contain **no proper nouns**, so anything flagged in them is unambiguously a false positive.

**Determinism.** Regenerating the corpus reproduces the committed files byte-for-byte, pinned by test. This required one genuine fix: dates of birth were drawn relative to the wall clock, so with the seed fixed the *age* reproduced but the *absolute date* drifted one day per calendar day, silently breaking reproducibility on exactly the lines carrying a date of birth. They are now anchored to a fixed reference date.

### 3.4.2 Gold risk rubric

A deterministic rubric assigns each labelled example a gold risk score from its entity types alone, using the same aggregation form as the scorer but an independent implementation. **The weights are researcher-assigned priors, not empirically estimated constants.** They encode a defensible ordering informed by the UK GDPR special-category distinction and the re-identification literature (Sweeney, 2002; Rocher, Hendrickx and de Montjoye, 2019), but they are not measured, validated or optimal. Every result computed against gold risk states this limitation, and no benchmark number is ever fed back into a weight — doing so would make the evaluation circular.

### 3.4.3 Real-text pipeline (built, unused)

To make the synthetic-to-real gap *measurable* rather than merely acknowledged, a full pipeline for the public Enron corpus (Klimt and Yang, 2004) was implemented: seeded deterministic sampling of cleaned message bodies, an unlabelled product for qualitative robustness review, a hand-annotatable subset, and a loader that returns human-confirmed spans in the corpus schema so the existing harness reads them unchanged.

Its design carries the honesty constraint structurally. The annotation template writes `annotated: false` and an **empty** `spans` list on every item; machine suggestions go in a separate `candidate_spans` field which the loader ignores entirely. Machine suggestions use the detector's open vocabulary while confirmed spans use the closed gold vocabulary, so a suggestion the annotator did not accept cannot even parse as ground truth by accident. The loader imports no detector. The corpus is never downloaded implicitly, and every derived file is git-ignored.

**No human has annotated a subset, so no number on real text is reported.** The synthetic-to-real gap is left unmeasured rather than estimated.

### 3.4.4 Human-participant data (instrumented, not collected)

The study instrument records, per task: completion, condition (Protected/Baseline), edit count, time on task, suggestions accepted and risk score before sending. It records **no query text in clear form** — the table has no plaintext column, and the redaction mode has no `plain` option, only `hash` (unsalted SHA-256, offered solely to match repeated queries and explicitly not presented as anonymisation) and `omit` (the default). Participants are identified by a random UUID minted in the browser; the system has no field for a name, email or account, so anonymity is a property of the code rather than a promise in the paperwork.

**Figure 3.6 — Usability-study instrument and its data-protection design.** Participant flow, what is and is not recordable, the analysis pipeline, and the two structural findings the instrument produces even though no study was run.

![Usability-study instrument](figures/fig_study_flow.png)

### 3.4.5 Sampling strategy

**Table 3.6 — Sampling strategy**

| Purpose | Frame | Method | n |
| --- | --- | --- | --- |
| Detection / scoring / leakage / utility | Synthetic corpus | Seeded generation, disjoint train/test split | 150 test (339 spans) |
| Model training | Synthetic corpus | Fresh seeded generation, filtered to share no text with the test split | ~650 train, 120 val |
| Uncertainty | The test split itself | Percentile bootstrap, 1,000 resamples, seeded | 150 per resample |
| Adversarial | Applicable subset per attack | Every example the attack applies to | 28–127 per attack |
| Real text (unused) | Enron corpus | Seeded shuffle of sorted paths, then length filter | ~100–150 planned |
| Participants (unrun) | Convenience, mixed technical background | Within-subject, both conditions per participant | 15–25 planned |

Bootstrap resampling is over the *test set*, which is the correct frame for a single fixed evaluation corpus (Efron and Tibshirani, 1993). The resulting intervals quantify sampling noise **within this corpus** and cannot reach the larger uncertainty about whether the corpus resembles real input — a distinction §4.16 returns to because it is the single most important limitation of every interval reported here.

## 3.5 Measures

**Table 3.7 — Constructs and their operationalisation**

| Construct | Operationalisation | Interpretation |
| --- | --- | --- |
| Detection accuracy | Precision / recall / F1, one-to-one IoU ≥ 0.5 span assignment, plus exact-offset | Standard, following Tjong Kim Sang and De Meulder (2003) |
| Failure mode | Priority ladder of mechanical rules over observable evidence | Modes partition the errors; shares are meaningful |
| Risk error | MAE, RMSE, signed bias, Spearman ρ, band agreement vs gold | Signed bias direction matters: negative is unsafe |
| Calibration | ECE, MCE, Brier-style squared error, signed gap, binned **by prediction** | Guo *et al.* (2017); Naeini *et al.* (2015) |
| Privacy (primary) | Whole gold values surviving into the sent text | **Lower bound** on disclosure |
| Privacy (secondary) | Gold value tokens surviving | **Upper bound** — counts words generalisation keeps deliberately |
| Coverage | Share of gold spans fully covered by a reformulation | The honest headline; sits between the two bounds |
| Utility | TF-IDF cosine between raw and sanitised query | **Proxy.** Lexical retention, not utility |
| Robustness | ΔF1 = clean F1 − adversarial F1, paired bootstrap | Per attack × condition |
| Trade-off | Privacy vs utility across a six-rung policy ladder; Pareto dominance | Knee = nearest frontier point to (1,1) |

Two measurement decisions are load-bearing. **Both leakage bounds are reported because neither is honest alone**: whole-value survival credits a system that finds *Fletcher* inside *Amy Fletcher* with removing the value, while token survival counts words a truthful generalisation keeps on purpose, such as *UK* in "an address in the UK". And **the utility figure is labelled a proxy everywhere it appears**, because cosine similarity between two strings is necessary but not sufficient for a useful answer: a query can retain its wording and lose the one detail its answer depended on, and nothing here would notice.

Span matching uses a one-to-one greedy assignment by descending overlap. At IoU ≥ 0.5 with both sides internally disjoint the assignment is *forced*, so greedy is optimal rather than approximate. This matters because a naïve lookup would let two predictions overlapping one gold span, or one long prediction covering three, each inflate a headline in the flattering direction. A right-place-wrong-label prediction is counted as **both** a false positive and a false negative — precision and recall do not soften for it — and separately listed as a type confusion so that the error analysis can distinguish it from an outright miss.

## 3.6 Experimental conditions

**Table 3.8 — Experimental conditions**

| ID | Name | Layers | Role |
| --- | --- | --- | --- |
| **B0** | Raw LLM | none; `privacy_on=False` | The control. Anchors both ends of the trade-off |
| **B1** | Regex only | pattern + address | Deterministic-only lower bound |
| **B2** | Presidio only | presidio | The off-the-shelf external baseline (Microsoft, 2024) |
| **B3** | Ensemble, no trained model | pattern + address + presidio + (inactive semantic) | **The shipped engine** |
| **B4** | Full system | B3 + fine-tuned token classifier | Needs the git-ignored checkpoint |

**Ablations.** A cumulative layer ladder (L0 pattern+address → L1 +presidio → L2 +trained → L3 +semantic) reporting each layer's *marginal* precision, recall, F1 and leakage-reduction contribution with a **paired** bootstrap, and a scoring ablation switching the co-occurrence multiplier on and off in both the oracle and end-to-end arms.

**Adversarial suite.** Seven perturbations — spaced/punctuated numbers, leetspeak, Unicode homoglyphs, entity split across a clause, indirect/relational reference, typos and casing, and a benign-distractor false-positive probe. Each rewrites an example into a human-readable but harder-to-detect twin, **recomputing every gold offset from the reassembled text** rather than searching for it, so a value whose length changed cannot desynchronise its span. The reassembly function raises if any offset fails to validate.

**Trained detector.** A `roberta-base` token classifier (Liu *et al.*, 2019) fine-tuned via the Transformers `Trainer` (Wolf *et al.*, 2020) on BIO-tagged (Ramshaw and Marcus, 1995) synthetic data, with early stopping on validation F1 and seqeval entity-level scoring. Sub-word alignment labels the **first** sub-token of each word and masks the rest, so one word scores once; the aligner is a pure function with a doctest, so the correctness that matters most is checkable without loading a model. **The generative chat model is not fine-tuned** — only this detector is.

**Figure 3.5 — Evaluation design and its circularity controls.** The corpus is written by a generator that imports no detector, and read by a harness that imports no generator. Five conditions run over one held-out split; nine metric modules read one shared detection pass. The three controls are labelled where they bind.

![Evaluation design](figures/fig_evaluation_design.png)

## 3.7 Statistical methods

**Uncertainty.** Seeded percentile bootstrap (Efron, 1979), 1,000 resamples of the per-example records, recomputing the metric each time. Ablation deltas use a **paired** bootstrap — both stacks scored on the same resample, then differenced — which removes the variance the two stacks share and isolates the change's own. One implementation serves the whole project, so an interval means the same thing in a study table as in a detection table.

**Within-subject comparison (implemented, unrun).** Pairing is by participant, with a participant's several tasks aggregated to one value per arm before comparison — comparing arm means across people would absorb between-person variance, which at this sample size is most of the variance there is. A Shapiro–Wilk (1965) normality check on the paired differences selects, by a rule declared before the data, either the Wilcoxon signed-rank test (1945) or the paired *t*-test. Failing to *check* normality selects the non-parametric branch, never the parametric one, because assuming an unchecked normality is the unsafe direction. Effect sizes match the branch that ran — rank-biserial *r* or Cohen's *d_z* (Cohen, 1988) — each with a bootstrap interval, and Holm's (1979) correction is applied across the four measures.

**Power.** The minimum detectable effect is computed rather than asserted: at *n* = 20, α = .05 and power = .80 the paired design detects *d_z* ≈ 0.66, which matches the published paired-*t* power table to two decimals. Separately, with *n* non-zero differences the exact signed-rank test's smallest attainable two-sided *p* is 2/2ⁿ, so **below six pairs no result can reach p < .05 at any effect size** (0.0625 at n = 5). This converts "we found no significant difference" into "this design could not have found one", which is a materially different claim.

**Qualitative.** Reflexive thematic analysis (Braun and Clarke, 2006) over segmented transcripts against a codebook, with per-code binary Cohen's (1960) κ computed over the units *both* coders reviewed — the intersection of reviewed sets, not the union of applied codes, because agreement on an absence is evidence only if both coders actually examined the unit. A single κ over "the code" is undefined for multi-label coding, so per-code κ plus the mean is reported with observed and expected agreement beside each figure.

## 3.8 Software, tools and analytical methods

**Table 3.9 — Software and pinned versions**

| Layer | Choice and version |
| --- | --- |
| Language | Python 3.12.13 (macOS arm64), TypeScript 5 |
| API | FastAPI 0.139.2, uvicorn 0.51.0 |
| Interface | React 19 + Vite |
| Detection | Presidio 2.2.364, spaCy 3.8.14 with `en_core_web_lg` 3.8.0 |
| Trained detector (optional) | `roberta-base` via Transformers, PyTorch 2.13.0, seqeval — pinned separately in `requirements-train.txt` |
| Synthetic data | Faker 40.32.0, seeded |
| LLM | OpenAI SDK 2.46.0 (hosted), Ollama via httpx 0.28.1 (local), plus a canned mock provider |
| Config | pydantic 2.13.4 + pydantic-settings 2.14.2 |
| Storage | SQLite (stdlib) |
| Analysis | pandas 3.0.3, numpy 2.4.6, scikit-learn 1.9.0, scipy 1.18.0 |
| Figures | matplotlib 3.11.1, seaborn |
| Quality gate | ruff 0.15.22, mypy 2.3.0 (`--strict`), pytest |

Every dependency is pinned to an exact version verified locally. Heavy training dependencies are isolated in a separate file and imported lazily, so the core artifact and the offline test suite never load them.

The choice of a 125M-parameter encoder rather than a generative model for the learned detector is a sustainability decision as much as an engineering one (§2.7): it runs on CPU, requires no GPU at inference, and adds no per-query model call to a hosted service.

## 3.9 Reproducibility protocol

Rule: **two runs with the same configuration and input must produce identical output.** All randomness derives from a single configured seed — Faker, sampling, shuffles, train/test splits, the bootstrap. There are no unseeded random calls.

Every CSV and figure the harness writes is **byte-identical between runs**, verified by running the whole harness twice into separate directories and comparing bytes, including PNGs (the float format is fixed and the version and timestamp metadata matplotlib embeds is stripped). The same discipline applies to the architecture figures drawn for this document. Wall-clock latency is deliberately excluded from every CSV — it moves by tenths between runs — and appears only in the summary, marked approximate. The summary itself carries a provenance header recording the split fingerprint, the seed, the commit **and whether the tree was dirty**, the settings and the LLM backend, because a number produced from uncommitted code cannot be regenerated by anyone else and that is worth knowing when the table is read rather than months later.

The full quality gate — ruff, `mypy --strict`, 767 Python tests with doctests, TypeScript type-checking and 112 frontend tests — runs from one entry point, and a Makefile wraps every documented command so that a target and the README cannot drift.

**The test suite makes no network call and requires no API key.** The OpenAI backend is exercised through an injected SDK double, the Ollama backend through a mock HTTP transport, and every pipeline and API test injects a mock client. The frontend suite stubs a `fetch` that *throws*, naming the URL it was asked for, so a test that forgets to install a double fails loudly rather than quietly succeeding against whatever server happens to be running. This is a requirement rather than a convenience: a suite that silently called a paid provider would be unreproducible and would send whatever text it held to a third party.

## 3.10 Ethical and legal considerations

The proposal recorded that research ethics approval **is required**, because the design involves human participants. That position is unchanged and is the reason §4.14 reports no human data. Appendix D summarises the position item by item.

**Human participants (design, not executed).** Informed consent is a first-run gate that blocks the application until given (Figure 4.1), and consent is recorded as a row rather than a flag so that a participant who consents and leaves is still counted in the denominator and still erasable. Participation is identified only by a browser-minted random UUID. Withdrawal is a single control that erases every row keyed to that identifier and rebuilds the database file; it is idempotent and does not return "not found" for an unknown identifier, because an endpoint that distinguished the two would be an oracle for which participants exist. The honest caveat is recorded alongside: the operating system, filesystem and SSD wear-levelling may retain freed blocks, so this is erasure at the application level and not a secure wipe.

**Data protection.** The design is aligned with the UK GDPR and the Data Protection Act 2018. Data minimisation is the default: the study log has no plaintext query column at all, so the strongest protection is structural rather than procedural. The project is careful with terminology in the way the Article 29 Working Party (2014) requires — hashing is described as pseudonymisation and explicitly **not** as anonymisation, since an unsalted hash of a short query falls to a dictionary attack, and no logging mode is claimed to make a row anonymous, because detection has known recall gaps and a sanitised query may still carry a value nobody flagged.

**Demonstration data.** Every value in the walkthrough of §4.1 is synthetic or drawn from a reserved range — RFC 2606 for the email domain, Ofcom's never-allocated `07700 900xxx` range for the telephone number, and a synthetic National Insurance number in the published format. This is not incidental: a screenshot is published, and a real value in one could not be withdrawn.

**Third-party data.** The Enron corpus is real correspondence from people who did not consent to research use. It is therefore never downloaded implicitly, every derived file is git-ignored, cleaning is described as readability-only and explicitly claims no de-identification, and annotation would proceed only under ethics approval.

**AI fairness and bias.** The proposal committed to monitoring model outputs for discriminatory behaviour. This was not implemented as an automated monitor, and that is recorded here rather than glossed. The design decision most relevant to fairness is instead structural: the detection stack's deterministic layers use published formats (Luhn, ISO 13616, the UK NI prefix rules, the UK postcode format) rather than learned associations, and the one learned layer was trained on generated data whose demographic distribution is Faker's, not a real population's. A system whose PERSON detection is a statistical model inherits that model's differential performance across name origins, and **no measurement of that differential was performed here**. It is named as future work in §5.4 rather than claimed as addressed.

**Sustainability.** Development used synthetic data throughout, avoiding computation on real sensitive material. The one training run was 2 epochs of a 125M-parameter model on CPU. No large model was pre-trained or fine-tuned; no GPU cluster was used. Per-query privacy analysis costs ~5 ms of local CPU and no additional model inference (§4.15.3).

## 3.11 Threats to validity (design stage)

**Internal.** The chief threat is circularity — tuning against the corpus that is also the yardstick. It is addressed by the three architectural independence constraints (§3.1, Figure 3.5), by a documented prohibition on feeding any benchmark number back into a weight, threshold or rule, and by developing the one component at genuine overfitting risk (the address layer) against hand-written sentences and the *train* split, then scoring the test split once with nothing changed afterwards.

**External.** The dominant threat is that the corpus is synthetic. It is not mitigated; it is measured around and reported. §4.16 states precisely what it invalidates.

**Construct.** Utility is measured by a proxy that does not measure utility; risk is measured against a rubric of priors. Both are labelled at every point of use.

**Conclusion validity.** Multiple comparisons across the study's four measures are Holm-corrected; the quantitative harness reports intervals rather than *p*-values, which is appropriate for a single fixed test set where the relevant uncertainty is sampling noise rather than a null hypothesis.

---

# 4. Results and Discussion

All quantitative figures in this chapter are measured on the held-out 150-query test split (339 gold spans, seed 42, `detector_mode=presidio`, semantic layer genuinely inactive), regenerable with `python -m eval.run_all`. Square brackets are 95 % percentile bootstrap confidence intervals over 1,000 seeded resamples of the test set. Provenance: split SHA-256 prefix `d72b50b1ec1892fd`, spaCy `en_core_web_lg`, TF-IDF similarity backend.

## 4.1 The delivered artifact: an annotated walkthrough

The first result is the artifact itself. Figures 4.1–4.7 are captured from the running system by `scripts/capture_screenshots.mjs`, which drives a real browser against the real API and a real locally-hosted model (Ollama serving `llama3`). They are screenshots, not mock-ups: the script types into the actual textarea, waits for the actual `/analyze` round trip, and clicks the actual Send button. Every value in the demonstration query is synthetic or from a reserved range (§3.10).

The query used throughout is:

> *Please draft a reply to the complaint from Claire Robson, born 26 July 1968, who lives at Studio 60J, Sophie Fields, Nicholasstad E2S 4TQ. Her email is claire.robson@example.co.uk and her mobile is 07700 900412. Her National Insurance number is SM768154C, and the claim concerns treatment for hypertension at Whitfield and Sons costing GBP 12,480.50.*

**Figure 4.1 — The first-run consent gate.** The application is blocked until consent is given. The form states what is recorded, that the query text is *not* stored in readable form, that identification is by a random browser-minted code with no field anywhere for a name or email, and that withdrawal erases every record without needing a reason. This is the ethics design of §3.10 as the participant would meet it.

![Consent gate](figures/shot_1_consent_gate.png)

**Figure 4.2 — The empty composer.** The header badge is permanently visible and reports the three facts that decide what a session of this tool *means*: the backend (`ollama · llama3`), whether raw text may reach a provider (**blocked**), and the logging mode (`plain`). Putting these on screen rather than in a settings panel is deliberate — a study should read them off the running process rather than trust a configuration file nobody re-checked.

![Empty interface](figures/shot_2_empty_interface.png)

**Figure 4.3 — Live analysis of a sensitive query.** Four things happen on a 400 ms typing pause, with no model call. The meter reads **96.3 / 100, Critical**. Nine values are highlighted in the query and listed with their individual contributions. The linkage panel shows *identity triple* +0.50, *person strong identifier* +0.25 and *contact pair* +0.10 for a **combined multiplier of ×1.80** — the ceiling — which is the *k*-anonymity insight of §2.3 operating on a live sentence. And the *What will be sent* panel already shows the sanitised text, before anything has been sent.

![Live analysis](figures/shot_3_live_analysis.png)

Figure 4.3 also, unintentionally but usefully, demonstrates three of the failure modes that §4.3 quantifies. **`hypertension` is not highlighted at all** — the `MEDICAL_CONDITION` structural gap, visible as a bare word in an otherwise fully-marked sentence. **`Whitfield`** is flagged as a person's name when the gold entity is the organisation *Whitfield and Sons* — a `fragment_of_gold` false positive, which the sanitiser nevertheless partly neutralises. And **`National Insurance`** is flagged as an organisation — an `ambiguous_common_noun` false positive. The interface is not hiding its own error profile; the same three mechanisms are counted in Tables 4.4 and 4.5.

**Figure 4.4 — Per-span explanation and strategy chips.** Selecting the address opens its rationale ("Narrows a population to a household. Combined with a date of birth it is one of the strongest re-identification signals there is"), the four available strategies with the applied one highlighted, and the concrete result — `Generalise → an address in the UK`. The footnote states that the span was found by the address layer at confidence 0.85 and that **confidence is deliberately not used as a weight in the risk score**, because detector confidences are not calibrated against each other. A design decision that most systems bury in documentation is surfaced to the user.

![Span review](figures/shot_4_span_review.png)

**Figure 4.5 — The re-hydrated answer from a real local model.** The model received only placeholders and generalisations; the reply the user sees names *Claire Robson*, *Whitfield and Sons*, the real email address and the real telephone number, restored locally. The note beneath states plainly: *"Your own values were put back into this answer on this machine. The provider saw only the placeholders."* This is the round trip working end to end against a real model rather than a canned one.

![Protected response](figures/shot_5_protected_response.png)

**Figure 4.6 — The transparency panel, expanded.** Three versions of the query side by side — what was typed, the sanitised query, and *what was actually sent to ollama* — followed by every value found with its applied strategy, a per-stage timing breakdown, and the record note. The third panel exists because the second is the system's *intention* and the third is its *behaviour*; showing both is what makes the invariant checkable by the user rather than merely claimed. The record line states that the placeholder mapping is **not** in the logged row and is held in server memory only.

![Transparency panel](figures/shot_6_protection_detail.png)

The timing strip in Figure 4.6 is a single interactive observation rather than a benchmark, and is quoted as such: detect 23.0 ms, score 0.1 ms, sanitise 0.3 ms, **model call 23,787.4 ms**, re-hydrate 20.1 ms. The privacy machinery accounts for roughly **0.2 %** of the wall-clock cost of the interaction. §4.15.3 makes the sustainability argument from the harness's own repeated measurement (~5 ms/query) rather than from this one figure.

**Figure 4.7 — The Baseline (unprotected) control condition.** Switching the condition switch changes the *What will be sent* panel to the raw query, verbatim, and replaces the reassurance with a red warning: *"Protection is off. Your query goes to the provider exactly as typed, including everything highlighted above. Detection and scoring still run so the comparison has a control arm."* This is the B0 condition of Table 3.8 as a user meets it, and it is the reason the control arm can report what *would* have been protected.

![Baseline condition](figures/shot_7_baseline_condition.png)

Taken together these seven figures discharge objectives O2 and O3: a context-aware interface that detects, explains, scores, reformulates and re-hydrates, with an explicit control condition, running against a real model. What they do **not** establish is anything about usability — no user other than the developer has operated this interface, which is §4.14.

## 4.2 Detection performance

**Table 4.1 — Detection accuracy, full engine (B3), 150 queries, 339 gold spans**

| Criterion | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| IoU ≥ 0.5, micro | 0.862 | 0.888 | **0.875 [0.835, 0.909]** |
| IoU ≥ 0.5, macro | 0.876 | 0.868 | 0.870 |
| Exact offsets, micro | 0.788 | 0.811 | 0.799 |
| Exact offsets, macro | 0.855 | 0.842 | 0.847 |

Six false positives arise across the 23 clean queries. The exact-offset row is computed by a second, independent implementation and agrees with it to three decimals; this agreement is a wiring check by construction, and a disagreement would have indicated a defect in one of the two rather than a finding.

**Table 4.2 — Per-type detection performance at IoU ≥ 0.5**

| Entity type | Support | Predicted | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PERSON | 98 | 118 | 95 | 23 | 3 | 0.805 | 0.969 | 0.880 |
| EMAIL | 35 | 35 | 35 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| FINANCIAL_AMOUNT | 30 | 30 | 30 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| ORG | 30 | 26 | 16 | 10 | 14 | 0.615 | 0.533 | 0.571 |
| ADDRESS | 25 | 26 | 25 | 1 | 0 | 0.962 | 1.000 | 0.980 |
| PHONE | 25 | 23 | 23 | 0 | 2 | 1.000 | 0.920 | 0.958 |
| DATE_OF_BIRTH | 23 | 19 | 19 | 0 | 4 | 1.000 | 0.826 | 0.905 |
| **MEDICAL_CONDITION** | **16** | **0** | **0** | **0** | **16** | **0.000** | **0.000** | **0.000** |
| UK_NI_NUMBER | 16 | 16 | 16 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| IBAN | 13 | 13 | 13 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| IP_ADDRESS | 13 | 13 | 13 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| PASSPORT | 12 | 12 | 12 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| CREDIT_CARD | 3 | 3 | 3 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| DATE (unmodelled) | 0 | 12 | 0 | 12 | 0 | — | — | — |
| **Micro, all** | **339** | **349** | **301** | **48** | **38** | **0.862** | **0.888** | **0.875** |

**Figure 4.8 — Per-type detection F1.** The shape of the result: a block of perfect checksum-validated identifiers, strong performance on names and addresses, weak performance on organisations, and one type at zero.

![Per-type F1](figures/result_detection_f1_by_type.png)

**Table 4.3 — Type confusions and unmatched predictions**

| Gold type | Predicted as | Count | Reading |
| --- | --- | ---: | --- |
| DATE_OF_BIRTH | DATE | 4 | The generic-date fallback fired where a birth-date cue was absent |
| ORG | PERSON | 3 | A company named after people |
| PHONE | ORG | 2 | Presidio over-read a number block |
| PERSON | ORG | 1 | — |
| (none) | PERSON | 20 | Chiefly fragments of larger gold entities (§4.3) |
| (none) | DATE | 8 | A label the corpus never uses |
| (none) | ORG | 7 | — |
| (none) | ADDRESS | 1 | — |
| MEDICAL_CONDITION | (none) | 16 | No detector exists |
| ORG | (none) | 11 | — |
| PERSON | (none) | 2 | — |

Three observations. First, **every checksum-validated identifier reaches perfect precision and recall**. This is the least surprising result in the dissertation and should be read as such: Luhn, mod-97 and the NI prefix rules are decision procedures, and Faker generates values that satisfy them exactly. It says the deterministic layers are correctly implemented; it says nothing about malformed real-world input, a claim §4.10 tests directly and partly falsifies.

Second, **`ADDRESS` recall of 1.000 was 0.000 before the address layer existed**, and the fix was not span-widening. Gold labels a whole postal address as one span; Presidio has no address entity and emits fragments — `ORGANIZATION` for a building name, `PERSON` for a street, `LOCATION` for a town — which strict scoring counts as zero. The postcode-anchored assembly layer walks left to the premises line, and its stopping rule is what keeps it honest: without a rule that halts at a leading number or a sub-building word, the walk keeps consuming capitalised comma-separated chunks and swallows a name sitting in front of the address. This is a UK-only layer that recognises no other country's postal format, and the recall is recall on uniformly well-formed Faker addresses.

Third, **`MEDICAL_CONDITION` recall is exactly 0.000, and this is a structural gap rather than an accuracy shortfall.** No layer in the default stack covers it. The temptation to close it with a gazetteer built from the generator's own condition list was resisted, because that would take recall to ~1.0, the risk bias to near zero and every headline to something flattering while measuring nothing at all. The address layer was a legitimate fix because a UK postcode has a published format the corpus did not invent; a condition list has no such anchor outside the corpus itself. §4.12 shows what a learned detector does to this gap, and §4.6 shows what the gap costs in disclosure terms.

**Comparison to the literature.** The 0.875 figure is not directly comparable to the near-0.98 scores reported on the i2b2 de-identification benchmarks (Stubbs, Kotfila and Uzuner, 2015; Dernoncourt *et al.*, 2017), and reading it as "worse" would be a category error: those are single-domain clinical narratives with a partly different entity inventory and a large hand-annotated training set. It is closer in character to the results Lison *et al.* (2021) survey for open-domain sanitisation, where explicit identifiers are handled well and the difficulty concentrates in exactly the categories that fail here. The per-type profile — perfect on structured identifiers, strong on names and addresses, weak on organisations, absent on the semantic attribute — reproduces the field's characteristic shape rather than departing from it.

## 4.3 Error taxonomy: why the system fails

A list of 85 errors is evidence; it is not yet an argument. Every detection error was sorted into a labelled taxonomy by a **priority ladder of mechanical rules over observable evidence** — overlap with a gold span, how many predictions landed on it, the detector each span stamps on itself, and whether the corpus ever labels the predicted type. First match wins, so the modes *partition* the errors and a share means something.

**Figure 4.9 — The failure-mode ladder.** The eight false-negative rungs and six false-positive rungs, in priority order, with the measured count against each. The two panels at the foot record how attribution is measured and what the two zeros mean.

![Failure-mode ladder](figures/fig_taxonomy_ladder.png)

Layer responsibility is measured rather than assumed. A false positive carries its detector's own stamp. A miss is attributed through a **per-layer detection pass**, in which each layer runs alone and unmerged. That pass was necessary, not decorative: reading capability off the merged output initially reported `EMAIL`, `CREDIT_CARD` and `IBAN` as Presidio-only, because merge keeps one span per region and Presidio happened to win those overlaps — which would have classified an EMAIL miss as a model failure when the pattern layer covers EMAIL.

**Table 4.4 — False-negative failure modes (38 misses)**

| Rung | Mode | Count | Share | Entity types | Responsible layer |
| ---: | --- | ---: | ---: | --- | --- |
| 1 | `lost_in_merge` | **0** | 0.0 % | — (read 1 before the repair below) | — |
| 2 | `type_confusion` | 10 | 26.3 % | DATE_OF_BIRTH 4, ORG 3, PHONE 2, PERSON 1 | presidio 6, pattern 4 |
| 3 | `no_detector_for_type` | **16** | 42.1 % | MEDICAL_CONDITION 16 | none |
| 4 | `entity_fragmented` | 7 | 18.4 % | ORG 7 | presidio 7 |
| 5 | `boundary_mismatch` | 1 | 2.6 % | ORG 1 | presidio 1 |
| 6 | `pattern_miss` | **0** | 0.0 % | — | — |
| 7 | `model_miss` | 4 | 10.5 % | ORG 2, PERSON 2 | presidio 4 |
| 8 | `relational_reference` | **0** | 0.0 % | — (this corpus cannot exercise it) | — |

**Table 4.5 — False-positive failure modes (48 false positives)**

| Rung | Mode | Count | Share | Entity types | Responsible layer |
| ---: | --- | ---: | ---: | --- | --- |
| 1 | `type_confusion` | 10 | 20.8 % | DATE 4, ORG 3, PERSON 3 | presidio 6, pattern 4 |
| 2 | `fragment_of_gold` | **23** | 47.9 % | PERSON 20, ORG 2, ADDRESS 1 | presidio 23 |
| 3 | `boundary_mismatch` | 0 | 0.0 % | — | — |
| 4 | `unmodelled_label` | 9 | 18.8 % | DATE 9 | presidio 9 |
| 5 | `ambiguous_common_noun` | 6 | 12.5 % | ORG 5, PERSON 1 | presidio 6 |
| 6 | `spurious_elsewhere` | **0** | 0.0 % | — | — |

By layer, false positives are `presidio` 44 and `pattern` 4.

**Figure 4.10 — Failure modes by count.** The same partition drawn from `failure_taxonomy.csv`; the two empty rungs are shown rather than omitted, because a declared-and-zero mode is a different claim from an undeclared one.

![Failure modes](figures/result_failure_modes.png)

Four findings here are non-obvious and none of them is visible in an F1 score.

**Half the false positives are pieces of genuine sensitive entities, so precision understates the system in disclosure terms.** `fragment_of_gold` is 23 of 46, twenty of them `PERSON` — spans lying entirely inside a gold span they did not match, such as `Tucker`, `Mann` and `Barker` inside the organisation `Tucker, Mann and Barker`, or `Whitfield` inside `Whitfield and Sons` in Figure 4.3. A strict metric scores each as an error, yet the sanitiser still replaced those characters, so the value was partly neutralised. This is not an argument for softening the metric: the uncovered joining text remains in the query, which is exactly what the seven `entity_fragmented` misses count on the other side. One event, two rows, both reported.

**`pattern_miss` reads zero.** Not one miss is attributable to a published-format rule failing to match a value it was written to catch. Every miss is a name, an organisation, a birth date read as a generic date, a telephone number read as something else, or the uncovered type. The deterministic layers do not lose values on this corpus — they simply do not cover the categories that fail. The caveat is essential and is exactly the one §4.10 makes concrete: this is a statement about Faker's uniformly well-formed values, and under the spaced-numbers attack the same layers *do* break.

**`spurious_elsewhere`, the catch-all rung, also reads zero**, so every false positive has a named mechanism rather than falling through unexplained. A non-zero count there would signal that the taxonomy had run out of explanations, not that the system had invented something.

**`lost_in_merge` now reads 0, and the route from 1 to 0 is the most methodologically informative result in this chapter.** In `test-00085`, Presidio run alone emits an over-extended `ORG` covering both an organisation name and an NI number. Merge correctly prefers the pattern layer's validated `UK_NI_NUMBER` — specificity beats confidence, the rule §3.3.2 describes — and then **discarded the losing span whole** rather than trimming it to its non-overlapping remainder, so the organisation disappeared entirely. No aggregate metric could have surfaced this: an F1 score cannot distinguish an entity no layer found from one a layer found and the engine then threw away. Only a taxonomy that attributes each miss to a mechanism, using a per-layer pass, can separate the two.

The repair is local and costs no detection capability: a losing span is now truncated to its longest stretch of characters that no winner covers, trimmed to alphanumeric boundaries, with the arbitration rule itself untouched and confidence unreduced. **The consequences were re-measured in full, and they do not all point the same way.**

**Table 4.6 — Effect of the merge-truncation repair, all figures on the same 150-query split**

| Measure | Before | After | Direction |
| --- | ---: | ---: | :---: |
| Whole values disclosed | 21 / 339 | **20 / 339** | better |
| Gold values fully covered | 0.853 | **0.855** | better |
| `ORG` residue | 3 | **2** | better |
| Risk-band agreement | 0.873 | **0.880** | better |
| Risk MAE / bias | 4.49 / −2.43 | **4.43 / −2.34** | better |
| Detection F1 (exact offsets) | 0.803 | **0.799** | **worse** |
| Detection F1 (IoU ≥ 0.5) | 0.876 | **0.875** | **worse** |
| False positives | 46 | **48** | **worse** |

The recovered span is `Gray-Armstrong: NI` where gold is `Gray-Armstrong`. It overlaps gold at IoU 0.78 and the sanitiser removes those characters, so **the organisation no longer reaches the provider** — but strict offset matching scores the approximate boundary as an error, and IoU matching scores it as a true positive with a mismatched partner elsewhere. Trimming the trailing `NI` would require knowing that `NI` is a label prefix, which is knowledge derived from this corpus rather than from any published format, and is exactly the kind of corpus-fitting §3.1's circularity controls forbid.

**This is the sharpest available evidence for a claim made throughout this chapter: detection F1 is not merely an imperfect proxy for privacy, it can move against it.** A change that took a sensitive value off the wire lowered the headline detection score. Had the engine been tuned to maximise F1 — the field's standard practice — this repair would have been rejected. The numbers that got worse are reported here at equal prominence to those that improved, because a repair that improved a table while its costs went unmentioned would be precisely the circularity this project's method is built to prevent.

Finally, `relational_reference` is declared and reads zero, and **the zero is the finding**. The generator writes direct mentions, so this split *cannot* exercise the mode. Dropping the empty row would hide precisely the case that §2.9 and §4.10 identify as the sharpest unsettled question in the field.

## 4.4 Risk scoring accuracy

**Table 4.7 — Risk scoring against gold risk**

| Arm | MAE | RMSE | Signed bias | Spearman ρ | Pearson *r* | Band agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle (gold spans) | **0.00** | 0.00 | 0.00 | 1.000 | 1.000 | 1.000 |
| End-to-end (detect → score) | 4.43 [2.87, 6.23] | 10.76 [8.16, 13.18] | **−2.34** | 0.937 | 0.940 | 0.880 |

**Figure 4.11 — Predicted vs gold risk.** The scatter with the calibration panel. The oracle arm lies exactly on the diagonal by construction; the end-to-end arm's departures are all detection error read through an unchanged scorer.

![Risk scatter](figures/result_risk_scatter.png)

The oracle arm's 0.00 is **not a result** but an implementation-agreement check, and it is the load-bearing one in the whole evaluation: the scorer and the rubric are two independent implementations of one calibration, and their exact agreement on gold spans is what makes end-to-end error **attributable to detection alone** rather than to a mixture of detection error and two modules disagreeing about arithmetic. Any change that breaks that identity destroys this decomposition.

End-to-end, 109 of 150 queries fall within 0.05 of gold, 21 under-estimate and 20 over-estimate, and the worst single query is 34.90 points out. **The bias is −2.34, which is the unsafe direction** — the meter reads low, understating risk. The cause is known and is detection, not scoring: at span level the engine misses 26 `PERSON`, 16 `ORG`, 16 `MEDICAL_CONDITION`, 4 `DATE_OF_BIRTH`, 2 `PHONE` and **0 `ADDRESS`** on exact offsets, and a missed heavy label costs twice — the weight, and the linkage multiplier it would have unlocked.

The decisive detail is where the residual bias sits. Sixteen queries land in a lower risk band than gold, and **every one of the sixteen is missing `MEDICAL_CONDITION`**. Before the merge repair of §4.3 there were seventeen, and the odd one out was `test-00085` — precisely the `lost_in_merge` case — so recovering the discarded organisation returned that query to its gold band and left the residual bias resting entirely on a single entity type with no detector. That is the cleanest form this limitation can take: one named, deliberate gap rather than a diffuse accuracy shortfall. Historical evidence confirms the mechanism twice over — before the address layer landed the same table read MAE 6.45, RMSE 14.00 and bias −4.38, and before merge truncation it read 4.49 / 10.80 / −2.43 — so both improvements to the present 4.43 / 10.76 / −2.34 are *detection* improvements read through an unchanged scorer, with no weight ever touched.

This is why the obvious remedy is refused. Raising the `MEDICAL_CONDITION` weight would close the bias arithmetically while making the system no better at all — the gap is a detection recall gap wearing a scoring costume.

## 4.5 Calibration

**Table 4.8 — Calibration summary, binned by prediction**

| Metric | Oracle | End-to-end |
| --- | ---: | ---: |
| ECE (points) | 0.00 | **3.36 [1.84, 5.05]** |
| MCE (points) | 0.00 | 11.08 |
| Brier-style (0–1 scale) | 0.000 | 0.012 [0.007, 0.017] |
| Signed gap | 0.00 | **−2.34** |
| Verdict (generated) | calibrated by construction | *under-confident: the meter reads 2.34 pts low on average, which is the unsafe direction* |

**Table 4.9 — Calibration by prediction bin, end-to-end arm**

| Bin (predicted) | *n* | Mean predicted | Mean gold | Gap | Reading |
| --- | ---: | ---: | ---: | ---: | --- |
| 0–10 | 27 | 2.67 | 1.41 | +1.26 | slight over-read on near-clean text |
| 10–20 | 48 | 13.31 | 18.72 | **−5.42** | largest bin; reads low |
| 20–30 | 9 | 22.93 | 19.76 | +3.18 | |
| 30–40 | 13 | 36.62 | 36.62 | 0.00 | exact |
| 40–50 | 8 | 44.81 | 43.35 | +1.46 | |
| 50–60 | 17 | 53.85 | 59.80 | **−5.95** | reads low |
| 60–70 | 5 | 64.16 | 75.24 | **−11.08** | **worst bin (MCE)**; small *n* |
| 70–80 | 4 | 73.38 | 78.58 | −5.20 | small *n* |
| 80–90 | 13 | 85.46 | 85.47 | **−0.01** | essentially exact |
| 90–100 | 6 | 92.40 | 92.53 | −0.13 | essentially exact |

**Figure 4.12 — Reliability diagram.** Predictions binned by their own value against the mean gold risk of the queries in each bin. The oracle arm sits on the diagonal; the end-to-end arm departs in the middle and rejoins at the top.

![Calibration](figures/result_calibration.png)

The signed gap reproduces the §4.4 bias **exactly**, which is a cross-check by construction: the population-weighted mean of predicted minus observed is algebraically the mean signed error, recomputed here through an entirely different code path (binning, then re-weighting), so a disagreement would be a wiring defect rather than a finding.

Two results here are genuinely informative and neither is visible in MAE.

**ECE (3.36) is smaller than MAE (4.43), and the gap between them is the point of the analysis.** MAE is per-query absolute error; ECE is the error remaining after averaging within a bin, so errors that cancel inside a bin do not count. A meter whose *shape* is better than its per-query accuracy produces exactly this ordering. ECE must not be presented as a friendlier MAE — it answers a different question, namely whether a reading of 60 means what a reading of 60 should mean on average.

**Miscalibration is concentrated in the middle of the dial, not spread across it.** Table 4.9 locates it precisely: gaps of +0.14 and −0.13 at 80–100, against −11.08 at 60–70 and −5.95 at 50–60, with the largest single bin (10–20, *n* = 48) reading 5.42 low. **The meter is therefore most trustworthy exactly where it says *Critical*, and least trustworthy in the band where a user is deciding whether to worry.** That is a usable, actionable finding — it argues for widening the visual treatment of the medium/high boundary rather than for retuning weights — and it is invisible in MAE, RMSE or band agreement. The small-*n* bins (4–6 observations) are the least certain rows in the table and must be quoted with their counts.

Guo *et al.* (2017) found modern neural networks systematically *over*-confident. This system is the opposite: under-confident, reading low. The difference is instructive, because the mechanism is different — their overconfidence arises from the training objective, whereas this under-confidence arises from missed evidence. It also means the direction of the error is the dangerous one for a privacy tool, where a reading that is too low invites a disclosure that a reading which is too high would only have made inconvenient.

## 4.6 Leakage: the headline privacy result

**Table 4.10 — Disclosure at the network boundary, 150 queries, 339 gold values**

| Arm | Whole values sent | Rate | Tokens sent | Rate | Queries carrying a whole value | Would-be blocked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`privacy_on=False`) | 339 / 339 | 1.000 | 743 / 743 | 1.000 | 127 / 150 | 0 |
| **Protected** | **20 / 339** | **0.059** | 64 / 743 | 0.086 | 20 / 150 | 1 |
| **Reduction** | — | **94.1 % [91.7 %, 96.3 %]** | — | 91.4 % | — | — |

**Figure 4.13 — Leakage by condition.** Baseline against protected, on both the whole-value and token measures.

![Leakage by condition](figures/result_leakage_by_condition.png)

**This answers RQ1 and the privacy half of RQ2 with a measured control arm rather than an assumption.** The baseline is not a rhetorical device: it is the same 150 queries run through the same pipeline with protection disabled — the condition Figure 4.7 shows a user selecting — and it discloses every one of the 339 sensitive values across 127 of 150 queries. That is what an unprotected LLM interface does with this input, measured rather than asserted, and it is the denominator that makes the 94.1 % meaningful.

**Table 4.11 — Leakage reduction by entity type**

| Entity type | Gold values | Baseline surviving | Protected surviving | Reduction |
| --- | ---: | ---: | ---: | ---: |
| ADDRESS | 25 | 25 | 0 | 1.000 |
| CREDIT_CARD | 3 | 3 | 0 | 1.000 |
| DATE_OF_BIRTH | 23 | 23 | 0 | 1.000 |
| EMAIL | 35 | 35 | 0 | 1.000 |
| FINANCIAL_AMOUNT | 30 | 30 | 0 | 1.000 |
| IBAN | 13 | 13 | 0 | 1.000 |
| IP_ADDRESS | 13 | 13 | 0 | 1.000 |
| PASSPORT | 12 | 12 | 0 | 1.000 |
| PHONE | 25 | 25 | 0 | 1.000 |
| UK_NI_NUMBER | 16 | 16 | 0 | 1.000 |
| PERSON | 98 | 98 | 2 | 0.980 |
| ORG | 30 | 30 | 3 | 0.900 |
| **MEDICAL_CONDITION** | **16** | **16** | **16** | **0.000** |

Both bounds are reported because neither is honest alone. Whole-value survival (0.059) is a **lower** bound: a system that finds `Fletcher` in `Amy Fletcher` scores the value as removed while leaving half of it on the page. Token survival (0.086) is an **upper** bound: it counts words a truthful generalisation keeps on purpose, such as *UK* in "an address in the UK". A separate coverage measure makes the gap between them explicit — end to end, 290 of 339 gold values (85.5 %) are *fully* covered by a reformulation, 29 partly, and 20 untouched. **The coverage figure, not the survival figure, is the honest headline**, and quoting 0.059 alone would overstate the tool.

Table 4.11 makes the residue's structure unmistakable. **Ten of the thirteen entity types are protected completely.** Sixteen of the twenty surviving values are the single entity type with no detector. In §4.2 that gap is a recall number and in §4.4 a −2.34 bias; here it is a special-category health attribute reaching a third-party provider, which is the form in which it actually matters — and which Figure 4.5 shows happening in a live interaction, the word *hypertension* appearing untouched in the sanitised text.

Critically, **the sanitiser is exact given correct spans**: on gold spans, 0 of 339 values survive, every gold span is fully covered, and this holds across all 650 corpus examples. Residual leakage is therefore attributable to detection alone, exactly as the risk decomposition is. This is the same architectural trick applied a second time, and it is what allows a specific, actionable diagnosis instead of a general observation that the system is imperfect.

Both arms ran with blocking disabled, deliberately. With blocking on, the figure would count only the disclosures the tool failed to notice and would silently credit it for the ones it caught by refusing to send. The number reported is what the sanitiser would have *allowed through*. The would-be-blocked count is 1/150, and **that one is barely more evidence than the zero it replaced** — the check fires when a detected value repeats somewhere the engine missed, and the corpus templates rarely repeat a value, whereas real text does routinely. The single refusal is itself a consequence of the merge repair of §4.3: a truncated span carries a shorter string, and a shorter string recurs unflagged more often, so recovering characters costs one additional refusal. That is the safe direction to fail, but it is a real cost rather than a free win. The mechanism is reported; the count is not.

## 4.7 Utility cost

**Table 4.12 — Lexical retention (TF-IDF cosine, raw vs sanitised)**

| Arm | Mean | Median | SD | Min | Max | Below 0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Protected (default policy) | **0.555 [0.513, 0.598]** | 0.575 | 0.253 | 0.118 | 1.000 | 63 / 150 |
| Redact-all | 0.575 | 0.593 | 0.245 | 0.145 | 1.000 | 60 / 150 |
| Mismatched (background) | 0.024 | 0.008 | 0.079 | 0.000 | 0.762 | 148 / 150 |

**Figure 4.14 — Utility proxy distribution.** The three arms. The distance between the protected arm and the mismatched background is the readable quantity; the distance between the protected and redact-all arms is within the proxy's own noise.

![Utility similarity](figures/result_utility_similarity.png)

The mismatched arm is the reference point that makes the protected number readable. On template-generated text, *unrelated* queries already score 0.024 lexically; the protected arm therefore sits **+0.530 above background**, which is the comparison worth reporting. Without that anchor, 0.555 could not be distinguished from templates leaking through.

The most instructive result in this table is one the design did not predict. **Blanket redaction scores 0.020 *higher* than the carefully designed default policy** (0.575 vs 0.555). The mechanism is understood: generalising an address to "an address in the UK" adds words the raw query never held, lengthening the sanitised vector without adding to the dot product, so cosine similarity falls. **The strategy that preserves the most meaning is the one a lexical metric punishes.** This is evidence that the proxy is lexical — not evidence that redacting everything is better — and the note stating it is generated from the observed sign of the difference, so it would reverse if the ordering did.

This is exactly the weakness Zheng *et al.* (2023) and the sanitisation literature (Lison *et al.*, 2021) identify in similarity-based utility measurement, reproduced here as a measured artefact rather than a cited concern. An LLM-as-judge arm is implemented behind the same raw-text gate as the semantic detector, and was **not run**, because running it would send both the raw and sanitised query to a provider and because an unvalidated single-model judge with an unanchored ordinal scale is an indicator rather than a measurement.

Figure 4.5 offers a qualitative counterweight the proxy cannot supply: the model, given only placeholders and generalisations, produced a coherent and appropriate complaint reply, and the re-hydrated version reads as though nothing had been withheld. That is one interaction, not evidence — but it illustrates precisely the failure mode the lexical proxy is blind to, in the favourable direction, and the unfavourable direction remains equally unmeasured.

**What this does not establish.** Cosine similarity is not utility. A query can retain its wording and lose the one detail its answer depended on, and no arm here would notice. The true utility question requires the human study that was not run.

## 4.8 Baseline comparison

**Table 4.13 — Five conditions on three axes, all on 0–1, with 95 % CIs**

| Condition | Detection F1 (IoU ≥ 0.5) | Leakage reduction | Utility retention | Semantic live |
| --- | ---: | ---: | ---: | :---: |
| B0 Raw (no protection) | 0.000 | 0.000 | **1.000** | no |
| B1 Regex only | 0.693 [0.645, 0.736] | 0.549 [0.502, 0.596] | 0.770 [0.732, 0.805] | no |
| B2 Presidio only (off-the-shelf) | 0.663 [0.608, 0.718] | 0.855 [0.821, 0.886] | 0.619 [0.584, 0.654] | no |
| B3 Ensemble (shipped) | 0.875 [0.835, 0.909] | 0.941 [0.917, 0.963] | 0.555 [0.513, 0.598] | no |
| **B4 Full, with trained model** | **0.970 [0.956, 0.982]** | **1.000 [1.000, 1.000]** | 0.527 [0.482, 0.572] | no |

**Figure 4.15 — Baseline comparison B0–B4.** Three grouped axes with bootstrap error bars. No single axis ranks the conditions.

![Baseline comparison](figures/result_baseline_comparison.png)

B3 reproduces §4.2 and §4.6 exactly, as it must — B3's stack *is* the shipped engine — and that agreement is a cross-check, not a finding.

**No single column ranks the conditions, and B1 versus B2 is the proof.** B2 (Presidio alone) protects substantially more than B1 — leakage reduction 0.855 vs 0.549 — despite a *lower* detection F1 (0.663 vs 0.693). The deterministic layers nail checksummed identifiers at precision 0.978 but miss the names and addresses Presidio catches, and names are numerous. A privacy system selected on F1 alone would have chosen the worse-protecting configuration. This is a direct, measured argument against the field's default practice of reporting detection F1 as though it were a privacy result — the point Pilán *et al.* (2022) make analytically, reproduced here empirically.

**The comparison also shows the cost.** Utility retention falls monotonically as protection rises: 1.000 → 0.770 → 0.619 → 0.555 → 0.527. The privacy–utility trade-off that Lu *et al.* (2025) frame theoretically is visible here as a measured curve on a single artifact, and B0's three numbers (F1 0.000, reduction 0.000, retention 1.000) are literally correct rather than degenerate — there is no system to detect anything, so it discloses everything and preserves every word.

**The B4 caveat is the most important sentence in this section.** F1 0.970, recall 1.000 and leakage reduction 1.000 are achieved on template-generated text that the model was trained on the distribution of. They are **template memorisation, not a real-world advantage**, and must never be quoted as "the trained model beats Presidio 0.970 vs 0.875 in general": the honest headline is *high on synthetic, unmeasured on real*. B4 additionally depends on a machine-specific checkpoint that is not committed, so unlike B0–B3 it is not reproducible from a clean checkout; a checkout without the model reports B4 as unavailable rather than fabricating a row.

## 4.9 Ablation: what each layer contributes

**Table 4.14 — Cumulative detection layers, with paired bootstrap CIs on each delta**

| Step | P | R | F1 | Leak reduction | ΔF1 [95 % CI] | Δleak [95 % CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 pattern + address | 0.978 | 0.537 | 0.693 | 0.549 | — | — |
| L1 + presidio | 0.862 | 0.888 | 0.875 | 0.941 | **+0.182 [+0.141, +0.224]** | +0.392 [+0.355, +0.431] |
| L2 + trained | 0.942 | 1.000 | 0.970 | 1.000 | +0.095 [+0.062, +0.132] | +0.059 [+0.037, +0.083] |
| L3 + semantic | 0.942 | 1.000 | 0.970 | 1.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

**Figure 4.16 — Layer ablation.** Cumulative and marginal contribution of each detection layer, with paired intervals on the deltas.

![Layer ablation](figures/result_ablation_layers.png)

**Adding Presidio raises recall while lowering precision, and reporting only the net F1 would hide the trade.** L0 → L1 lifts recall from 0.537 to 0.888 but cuts precision from 0.978 to 0.862, because the statistical layer makes false positives the checksum layers never make. The net is +0.182 F1 with an interval excluding zero. This is the multi-layer design's justification stated as a measurement: **the layers genuinely fail differently**, which is why neither replaces the other and why the deterministic layers remain in every mode. It converts the ensemble argument that Dernoncourt *et al.* (2017) and the de-identification literature make qualitatively into a bounded quantity.

L2's +0.059 leakage reduction is the `MEDICAL_CONDITION` gap closing — the trained layer supplies the first detector for the one type that §4.2, §4.4 and §4.6 all collapse onto, taking the last 5.9 % of gold values off the wire, with an interval excluding zero. That a detector where there was none helps is a genuine finding; whether it detects *real* conditions is unmeasured.

L3 contributes exactly 0.000 because the semantic layer is genuinely inactive: it fails open and would send the raw query to a provider, so it stays off unless the gate is opened. Reporting a row of zeros is deliberate — omitting it would obscure that the one layer capable of addressing relational disclosure was never active in any reported result.

**Table 4.15 — Co-occurrence multiplier ablation, against gold risk**

| Arm | MAE on | MAE off | Bias on | Bias off | Band agreement on | off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle | **0.00** | 4.14 [3.29, 5.06] | 0.00 | −4.14 | 1.000 | 0.867 |
| End-to-end | 4.43 | 7.33 [5.66, 9.04] | −2.34 | −5.56 | 0.880 | 0.787 |

Because on-arm oracle MAE is 0.00 by construction, the off-arm MAE of **4.14** is *exactly* the risk the linkage multiplier accounts for — a clean measurement of the *k*-anonymity insight (Sweeney, 2002) that combinations identify where individual attributes do not. Removing it worsens the *unsafe* under-estimate in both arms (−4.14 oracle, −5.56 end-to-end) and drops band agreement from 1.000 to 0.867 even on perfect spans. That is an argument for the multiplier, not a licence to tune it against this corpus; the "off" configuration is constructed in the harness and never written back.

## 4.10 Adversarial robustness

Every result so far is on the corpus *as generated* — clean, well-formed text. The question that matters for a tool used on text a person actually wrote is whether detection survives obfuscation.

**Table 4.16 — F1 degradation (clean F1 − adversarial F1; higher is worse)**

| Attack | *n* | B1 regex | B2 presidio | B3 ensemble | B4 full |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spaced / punctuated numbers | 28 | **+0.075** | +0.008 | +0.000 | +0.037 |
| Leetspeak | 111 | +0.011 | +0.242 | +0.215 | **+0.381** |
| Unicode homoglyphs | 113 | +0.097 | **+0.141** | +0.132 | +0.086 |
| Entity split across a clause | 101 | **+0.280** | +0.148 | +0.241 | +0.146 |
| Indirect / relational reference | 102 | +0.000 | **+0.298** | +0.245 | +0.238 |
| Typos and casing | 113 | +0.000 | **+0.054** | +0.048 | +0.006 |
| Benign distractors | 127 | +0.000 | +0.062 | +0.081 | **+0.181** |

Bold marks the worst-affected condition per attack. B0 is 0.000 throughout by construction.

**Table 4.17 — Adversarial false-positive probe (23 clean queries)**

| Condition | Clean FP / query | With distractor | **Induced FP / query** |
| --- | ---: | ---: | ---: |
| B0 | 0.000 | 0.000 | 0.000 |
| B1 regex | 0.000 | 0.000 | **+0.000** |
| B2 presidio | 0.261 | 0.913 | +0.652 |
| B3 ensemble | 0.261 | 0.913 | +0.652 |
| B4 full | 0.261 | 1.391 | **+1.130** |

**Figure 4.17 — Adversarial degradation heatmap.** Attack × condition. The visual pattern is the finding: the columns are not uniformly shaded, so no single condition dominates.

![Adversarial degradation](figures/result_adversarial_degradation.png)

Gold offsets remain valid by construction under every perturbation: an example is decomposed into alternating span and non-span segments, the attack rewrites the segments it wants, and offsets are **recomputed from the running length** of the reassembled text rather than searched for, with the reassembly raising on any mismatch. This is what makes scoring a detector against a *moved* span possible at all.

Four findings.

**Structure attacks and content attacks break different layers.** Structure attacks hit the deterministic condition hardest — clause split costs B1 **+0.280**, spaced numbers **+0.075** — because a regex keys on shape. Content attacks barely touch B1 — leetspeak **+0.011**, relational and typos **+0.000** — because substituting characters does not change the shape a structural rule matches; they instead fall on the NER and learned layers (leetspeak **+0.381** on B4, relational **+0.298** on B2). This is the adversarial complement to §4.9's "the layers fail differently", and it is the strongest available argument for the multi-layer design: **no single attack degrades all of it at once**.

**The strongest clean-text detector is neither the most robust nor the most precise, which is the necessary counterweight to §4.8.** B4 has the highest clean F1 (0.977 on the leetspeak subset) and therefore the most to lose, falling to 0.596, and its eager learned layer induces **+1.130** false positives per clean query on identifier-shaped bait against B1's **+0.000** — a checksum simply rejects a random order number, where a learned model does not. §4.8 is right that B4 leads on clean synthetic text; §4.10 is the necessary "…and under obfuscation it is not uniformly best, and it pays in precision." Both must be reported together, and a system selected on clean-text F1 alone would have been selected on the wrong criterion.

**Relational reference is the sharpest attack and the one this evaluation cannot settle.** Replacing a name with "my wife" or "her GP" removes the identifying *string* entirely. B1 loses nothing (+0.000 — it never did name recognition), and the NER-bearing conditions lose 0.24–0.30. The only layer that could recover a relational disclosure is one that reads meaning, and it is inactive offline precisely because activating it would send the raw query to a provider. Every reported degradation for this row is therefore a **lower bound on what a semantic reader could do**, and this is the clearest empirical future work in the project. It also directly corroborates Lison *et al.*'s (2021) identification of indirect reference as the field's central unsolved problem, and Staab *et al.*'s (2024) demonstration that inference operates on exactly the material that entity removal leaves behind.

**The distractor probe is measured two ways and they agree.** As an F1 row (precision lost to over-firing on examples that have gold) and as an induced-FP count on clean text (Table 4.17). Both rank the conditions identically, which is one finding seen through two lenses rather than two findings.

**Honest scope.** These are seven constructed transforms on synthetic text; a real adversary is not limited to them, and the absolute degradations are not evidence of real-world robustness. The **ranking** of which attack breaks which layer is the durable result, because it follows mechanistically from how each layer works.

## 4.11 The privacy–utility frontier

**Table 4.18 — Six-rung policy ladder**

| Policy | Coverage | Privacy (leak reduction) | Utility (lexical) | On frontier |
| --- | --- | ---: | ---: | :---: |
| Credentials only | 7 types | 0.339 [0.285, 0.397] | **0.883 [0.857, 0.908]** | yes |
| Credentials + names | 9 types | 0.711 [0.664, 0.763] | 0.696 [0.664, 0.731] | yes |
| **Default (shipped)** | all | **0.941 [0.917, 0.963]** | 0.555 [0.513, 0.598] | no |
| Generalise all | all | 0.941 [0.917, 0.963] | 0.558 [0.515, 0.601] | no |
| Pseudonymise all | all | 0.941 [0.917, 0.963] | 0.542 [0.499, 0.583] | no |
| Redact + DP amounts | all | 0.941 [0.917, 0.963] | 0.585 [0.546, 0.624] | **yes (knee)** |

**Figure 4.18 — Privacy–utility frontier.** Six policies on the two axes, with the Pareto frontier and the knee marked. The four full-coverage policies stack vertically at a single privacy value.

![Pareto frontier](figures/result_pareto_privacy_utility.png)

**The central finding is that privacy on this axis is set by coverage, not by strategy.** The four full-coverage policies are identical to three decimals (0.941) and share one interval, because once a span is detected *every* strategy destroys its exact value — a placeholder, a surrogate and a category phrase remove the original string equally. Whole-value leakage therefore cannot distinguish the default from generalisation from redaction. The strategy sweep the design assumed would trade privacy against utility in fact **moves utility alone**. Only the rungs that reduce *coverage* trade privacy away, and that trade is large: moving from credentials-only to full coverage buys **+0.602** privacy for **−0.298** utility.

The shipped default is reported "dominated", and that verdict is a proxy artefact rather than a defeat. It loses to redact+DP by **0.031** of lexical utility at identical privacy, on intervals that overlap almost entirely ([0.515, 0.599] against [0.548, 0.624]). The entire full-coverage cluster spans 0.043 of utility with heavily overlapping intervals, so ranking *within* it is within noise. The cause is the §4.7 mechanism: generalisation adds words, which a cosine punishes. Semantic utility — unmeasured here — would favour precisely the generalise and pseudonymise strategies the shipped default uses, which is why the default was not changed in response to this table.

The knee rule is stated, simple and reproducible: the frontier point nearest the ideal (1, 1) corner by Euclidean distance, ties breaking toward higher privacy. It is **not a claim of optimality** — a genuinely best operating point would require the real utility measure this corpus cannot provide.

The deeper limitation is that the privacy axis is blind to **inferential** disclosure. That "a medical condition" remains in the sanitised text, or that a perturbed amount preserves its magnitude, is real residual information that this metric scores as fully removed. This is precisely the disclosure that Sánchez and Batet's (2016) C-sanitised model was formulated to capture and that Staab *et al.* (2024) show LLMs exploit. Ranking removal strategies by *privacy* would require a measure this project does not have, and that absence is stated rather than papered over.

## 4.12 The trained detector

One real training run: `roberta-base`, CPU, 2 epochs, ~650 augmented synthetic training examples, 120 validation, seed 42.

**Table 4.19 — Trained detector, entity-level seqeval on the held-out synthetic test split**

| Entity type | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| ADDRESS, DATE_OF_BIRTH, EMAIL, FINANCIAL_AMOUNT, IBAN, IP_ADDRESS, **MEDICAL_CONDITION**, ORG, PASSPORT, PERSON, UK_NI_NUMBER | 1.000 | 1.000 | 1.000 | 306 |
| PHONE | 0.962 | 1.000 | 0.980 | 25 |
| CREDIT_CARD | 1.000 | 0.667 | 0.800 | 3 |
| **Micro average** | **0.997** | **0.997** | **0.997** | **339** |
| Macro average | 0.997 | 0.974 | 0.983 | 339 |
| Validation (best epoch) | — | — | 0.996 | — |
| Perturbed synthetic (robustness probe) | — | — | 0.979 (Δ −0.018) | — |
| **Real text (synthetic → real gap)** | — | — | **unmeasured** | — |

**Figure 4.19 — Trained detector per-type F1.** Eleven of thirteen types at 1.000, which is what an easy self-authored corpus permits and not a real-world claim.

![Trained model F1](figures/result_trained_model_f1_by_type.png)

**0.997 is template memorisation and must never be quoted as "trained beats Presidio 0.997 vs 0.799".** The corpus is template-generated and the model trains on that same distribution, so near-1.0 is the *expected* result. The two numbers are also not commensurable: 0.997 is entity-level seqeval on the model alone, while 0.799 is exact-offset span matching (0.875 at IoU ≥ 0.5) through the full merged engine. The honest headline is **high on synthetic, unmeasured on real**, and the synthetic-to-real gap is left unmeasured rather than filled with an estimate.

The perturbed arm's −0.018 drop is a *surface-robustness probe*, not the gap: the model was trained with those same perturbation families, so the small drop shows the augmentation took, not that it transfers. §4.10 independently corroborates this — B4 barely moves under typos (+0.008) — which is two measurements agreeing about the same limited claim rather than one claim made twice.

The genuine, defensible contribution is narrower and more interesting than the headline F1: **the trained layer supplies the first detector for `MEDICAL_CONDITION`**, the single gap §4.2, §4.4 and §4.6 all collapse onto, and this is the honest way to close it where a gazetteer built from the corpus's own word list was not. Its messy output does not hurt the ensemble because merge's specificity rule handles it: on an email address the model can emit fragments (`amy`, `.`, `fletcher@example.co.uk`) because BIO decoding splits on the dot, and the pattern layer's single validated `EMAIL` span outranks all of them.

Finally, the trained layer is **fail-loud** where the semantic layer is fail-open, and the asymmetry is deliberate: semantic detection is an optional enhancement over a working engine, whereas selecting a trained mode is an explicit statement that the model *is* half the engine, so a missing checkpoint raises rather than silently reporting a broken privacy detector as a clean query.

## 4.13 Security properties of the artifact

A privacy tool that is itself insecure protects nobody, so the artifact was audited end to end against its own threat surface.

**Table 4.20 — Security audit outcome**

| Surface | Finding |
| --- | --- |
| SQL injection | Sound — every query parameterised; the two f-string INSERTs interpolate fixed column literals only; `PRAGMA user_version` is integer-coerced |
| Command injection | Sound — fixed argv, no shell; the model name comes from configuration, never from a request |
| Path traversal | Sound — archive extraction uses a safe filter; identifiers are regex-validated and used as SQL parameters, never as file paths |
| SSRF | Sound — the only outbound host is operator configuration; the one download URL is an HTTPS constant in a never-implicitly-called function |
| Secrets | Sound — none hardcoded; the API key is never placed on the wire (only a boolean *key present*); `.env` git-ignored |
| Deserialisation | Sound — `json.loads` only; no pickle, eval or YAML loading anywhere |
| Input validation / DoS | Sound — 20,000-character cap, bounded fields, backtracking-safe regexes |
| Session tokens | Sound — 128-bit CSPRNG; the token is a receipt with no exchange endpoint |
| Frontend XSS | Sound — framework escaping, no raw HTML injection, plus a redundant client-side mapping check |
| Oracle endpoints | Sound — unknown session and participant identifiers return success, never 404 |
| **CSRF on body-less POSTs** | **Vulnerable — fixed** |

The audit found **one genuine vulnerability**, reported here because a null result would have been the less credible outcome. Cross-origin resource sharing governs what a page may *read back*, not what it may *trigger*: a body-less cross-origin POST is a CORS "simple request", so no preflight occurs, the handler executes, and only the response is hidden. Two setup endpoints — starting the local model daemon and initiating a model download — take no request body and were therefore invocable cross-origin by any page the user had open. All other mutating endpoints require a JSON body, which forces a preflight that the origin allow-list rejects before the handler runs, so they were already safe. The fix is a pure-ASGI guard that refuses state-changing methods whose `Origin` is neither same-origin nor allow-listed, positioned outermost and written as raw ASGI so that it never wraps the streaming download response.

The residual limitation is stated rather than closed: a request carrying **no** `Origin` header — a non-browser client — is allowed, because that header is the browser's own evidence of a cross-origin call and is precisely what the guard exists to check. The guard is therefore a browser-model defence and a *complement* to, not a replacement for, the authentication this loopback research tool deliberately does not implement.

Two architectural properties are worth recording as security results in their own right. The persistence layer has **no column** for the placeholder mapping, and the test that pins this reads the database **file as bytes** rather than querying it, because a query-based test only checks the path it took. And the response schemas are written out field by field rather than derived from the internal result object, because a derived schema would hold the invariant only until someone added a field upstream — and would then break silently, in the direction of disclosure, in a release nobody thought was about privacy.

## 4.14 The usability study: instrument delivered, study not run

**No usability study was conducted. No participants were recruited. RQ3 and RQ4 are therefore unanswered by this dissertation.** This section states what was built, why the gap exists, and what the instrument's own properties imply for the study that should follow. Figure 3.6 draws the whole design; Figure 4.1 shows the participant-facing half of it running.

**What exists.** A consent gate that mints an anonymous random identifier and blocks the application until consent is given; per-task telemetry (completion, condition, edit count, time on task, suggestions accepted, risk before sending); a *Withdraw from the study* control (visible in Figures 4.3–4.7) that erases and vacuums every row for an identifier; a CSV export; and a complete analysis pipeline implementing the paired within-subject comparison, the branch-matched effect sizes with bootstrap intervals, Holm correction, a codebook-driven thematic coding helper with per-code Cohen's κ, and a synthesis file carrying provenance and generated caveats. The instrument is covered by 30 Python and 19 frontend tests, all constructing their participants, transcripts and codes inline.

**Why the gap exists.** Ethics approval for human participants was identified as required in the approved proposal and did not complete within the project window. The proposal's own risk register anticipated limited access to participant data and prescribed synthetic and open datasets as the mitigation; that mitigation was applied and is why the quantitative strand is complete. It could not substitute for the human strand.

**Two structural findings the instrument itself produces**, which are results even though the study is not:

**The instrument cannot measure per-participant leakage at all, and that is the privacy guarantee working as designed.** Because the study log has no column a query could be written to, there is no per-participant text in which to search for surviving values. The available measure is the *meter's own estimate* of risk at the moment of sending, and it is labelled that way everywhere it appears. A difference on it would say that participants sent lower-scoring queries, **not** that less was disclosed. Calling it "leakage" would claim a measurement the design deliberately forbids, and conflating it with §4.6's corpus-level figure — which is only possible because that corpus is synthetic — would be a serious error.

**Below six pairs, the exact signed-rank test cannot reach p < .05 at any effect size.** With *n* non-zero differences there are 2ⁿ equally likely sign assignments, so the most extreme outcome has two-sided probability 2/2ⁿ: 0.0625 at *n* = 5. At the proposed *n* = 20 the minimum detectable effect is *d_z* ≈ 0.66 — a large effect. Any future study using this instrument must therefore report that a non-significant result at this sample size is **inconclusive rather than evidence of no difference**, which the analysis pipeline prints on every run.

Three further limits belong with any future result. The risk measure is a proxy resting on a prior — the scorer's own estimate, produced from researcher-assigned weights. The telemetry definitions are study-design choices, not measured constants: what counts as a revision, an accepted suggestion, or the start of a task, would each move every number if defined differently. And on the qualitative side, a codebook is a researcher's interpretation; κ measures whether two people applied it consistently, not whether it is the right codebook, and with one coder there is no reliability figure at all.

## 4.15 Discussion: what these results mean

### 4.15.1 Answering the research questions

**Table 4.21 — Research questions and the evidence for each**

| RQ | Answer | Evidence | Status |
| --- | --- | --- | --- |
| RQ1 — exposure and existing protection | An unprotected interface transmits **339/339** sensitive values across **127/150** queries; protection at the moment of interaction is nil | §4.6, Table 4.10; Figure 4.7 | **Answered** |
| RQ2 — feasibility and cost | Yes: **94.1 %** [91.7 %, 96.3 %] disclosure reduction for ~5 ms local CPU; lexical retention falls 1.000 → 0.555, but the true utility cost is bounded by a proxy | §4.6, §4.7, §4.8, §4.11 | **Answered, with the utility half proxy-bounded** |
| RQ3 — behavioural effect of feedback | — | Instrument complete; no participants | **Unanswered** |
| RQ4 — trust and usability | — | Instrument complete; no participants | **Unanswered** |

**RQ1 — exposure and existing protection.** Measured, not assumed: an unprotected interface transmits **339 of 339** sensitive values across **127 of 150** queries. The protection offered at the moment of interaction by a conventional interface is nil; the entire disclosure happens before any backend defence is reachable. This is the empirical grounding for the gap the literature describes qualitatively (§2.9) and the concrete content of Figure 2.1's uncovered stage.

**RQ2 — feasibility and cost.** Yes, with a quantified cost. Detection, scoring and sanitisation add ~5 ms of local CPU per query — negligible against any model call, and requiring no additional inference — while reducing whole-value disclosure by **94.1 %** [91.7 %, 96.3 %]. Lexical retention falls from 1.000 to 0.555, but the honest statement of the utility cost is bounded by the proxy: the measure penalises truth-preserving generalisation for adding words (§4.7), and cannot detect the failure mode that actually matters, namely losing the one detail an answer depended on. **The privacy gain is measured; the utility cost is bounded by a proxy and remains partly unquantified.**

**RQ3 and RQ4 — behaviour and trust.** Unanswered. §4.14 states why, and what any future answer must control for.

### 4.15.2 Relation to the literature

**Against the sanitisation literature.** The per-type profile reproduces the field's characteristic shape: explicit and checksummed identifiers handled essentially perfectly, names and addresses handled well, organisations poorly, and the semantic attribute not at all. Lison *et al.* (2021) identify indirect and relational reference as the central unsolved problem; §4.10's relational attack reproduces that finding as a measurement (ΔF1 +0.242 to +0.296 on every NER-bearing condition, +0.000 on the purely structural one) and identifies the mechanism — the identifying *string* is gone, so nothing that matches strings can recover it. Pilán *et al.*'s (2022) argument that recall-oriented metrics understate anonymisation risk is likewise reproduced empirically in §4.8, where the condition with higher F1 protects less. Where this work departs from the field is not in the detection numbers, which are unremarkable, but in reporting disclosure against a measured control and in attributing every error to a mechanism.

**Against the formal-privacy literature.** Nothing here competes with differential privacy or federated learning; the comparison is one of scope, as Figure 2.1 sets out. DP (Abadi *et al.*, 2016; Dwork and Roth, 2014) bounds what a *model* reveals about a training record; this bounds what a *query* reveals about the person typing it. Neither addresses the other's threat, and the correct architectural conclusion is composition rather than substitution. The project's treatment of its own DP-flavoured mechanism follows directly from that literature's rigour: it is implemented, tested, disabled by default, and documented as claiming no formal guarantee, because — as Feyisetan *et al.* (2020) and Yue *et al.* (2021) make clear — an ε without a neighbouring-dataset relation, a sensitivity bound and a budget accountant is a number without a meaning.

**Against the human-factors literature.** Whitten and Tygar (1999) established that a sound mechanism with an unusable interface provides no protection. This dissertation delivers the mechanism and the interface, and measures the mechanism; it does **not** test the interface with users, so it cannot claim to have discharged their concern. Figures 4.1–4.7 establish that the interface exists and behaves as designed, which is a necessary but not sufficient step. The §4.5 calibration result is nonetheless directly relevant: the meter is most accurate where it says *Critical* and least accurate in the middle band where a user is deciding whether to worry, which is a concrete, testable interface hypothesis that a future study should probe first.

**Against the memorisation literature.** Carlini *et al.* (2021, 2022) and Nasr *et al.* (2023) show that what enters a model can come out. Reducing what enters by 94.1 % at the point of entry is a direct, if partial, mitigation of that entire attack family — and one that requires no cooperation from the model provider, which is its main practical advantage and the reason it composes with everything else.

**Against contextual integrity.** Nissenbaum (2004) and Mireshghallah *et al.* (2024) frame privacy as appropriate information *flow* rather than secrecy. PP-Assist is, in those terms, a flow-control instrument placed at a context boundary: it does not decide whether a fact is sensitive in the abstract, it decides what may cross from the user's working context into a third party's. That framing also explains the system's most awkward design decision — that the semantic detector and the LLM judge would each *violate* the boundary in order to reason about it, which is why both are gated shut.

### 4.15.3 Sustainability in practice

The measured cost of protection is ~5 ms of local CPU per query with no additional model inference. The single interactive observation in Figure 4.6 puts the same point on a real interaction: 23.4 ms of local privacy work against a 23,787 ms model call, roughly **0.2 %** of the wall clock. Against a hosted LLM call the privacy layer is effectively free in energy terms.

This contrasts sharply with the alternatives Strubell, Ganesh and McCallum (2019) and Bender *et al.* (2021) warn about: DP training multiplies training cost, federated learning multiplies communication, and an LLM-based privacy analyser would *double* per-query inference — which is one more reason, beyond the disclosure argument, that the semantic layer is off by default. The one learned component is a 125M-parameter encoder trained for two CPU epochs. **Privacy-by-design and sustainability-by-design align here, and the alignment is measurable rather than rhetorical.**

## 4.16 Threats to validity, revisited

**External validity is the binding constraint, and it is not mitigated.** Every quantitative result is measured on synthetic, template-generated text. Faker produces uniformly well-formed values in a fixed template set, so recall on them is recall on the easy case; the clean band contains no proper nouns at all, so the false-positive rate measured on it is a lower bound. The bootstrap intervals reported throughout quantify sampling noise **within this corpus** and cannot reach the far larger uncertainty about whether the corpus resembles real input — a resample of template-generated text measures the templates. **No interval in this dissertation should be read as covering the synthetic-to-real gap.**

Three specific consequences follow. `pattern_miss` reading zero (§4.3) is a statement about Faker's well-formed values, not about real-world coverage — and §4.10's spaced-numbers attack shows the same layers breaking when the assumption is relaxed. `ambiguous_common_noun` and `relational_reference` are both under-represented by construction, and both would grow sharply on real prose. And the trained detector's 0.997 (§4.12) is what an easy, self-authored corpus permits.

The instrument that would close this gap is delivered and unused (§3.4.3). When a study does annotate a set, the resulting numbers will be on ~100–150 hand-labelled Enron emails — small, single-annotator unless agreement is also collected, and English corporate email of a particular era — and must be reported with those caveats rather than as "real-world detection".

**Construct validity.** Utility is measured by a proxy that is not utility, and §4.7 demonstrates the proxy misranking the policies for a reason that is about the measure. Risk agreement measures whether the scorer reproduces *this rubric*, not whether the rubric is right: every weight on both sides is a researcher-assigned prior, and a perfectly calibrated meter against a mis-specified rubric is calibrated to the wrong thing. Nothing here establishes that the 0–100 scale corresponds to human perception of privacy risk.

**Internal validity.** The circularity controls (§3.1, Figure 3.5) are architectural and test-enforced rather than conventional, and no benchmark number was fed back into any weight, threshold or rule. The one component at real overfitting risk was developed on the train split and scored once on test. The `lost_in_merge` defect (§4.3) was repaired rather than deferred, and the repair is itself a test of the controls: it was written against a mechanism the taxonomy identified, not against a target number, and every affected table was re-measured and re-reported **including the two headline figures it made worse**. Had the criterion been "does this raise detection F1", the change would have been rejected; that it was retained on a disclosure argument while its F1 cost was published is the strongest available evidence that the controls bind in practice rather than only on paper.

**Conclusion validity.** Intervals rather than *p*-values are reported for the quantitative harness, which is appropriate for a single fixed test set. The one place a significance framework applies — the within-subject study — is Holm-corrected by design and its power limits are computed (§4.14).

**Fairness.** No measurement of differential detection performance across name origins, dialects or demographic groups was performed. The training data's distribution is a synthetic library's, not a population's. This is a real and unaddressed limitation, not an oversight discovered late, and it is carried into §5.4 as future work.

**Ecological validity of the demonstration.** Figures 4.1–4.7 show one query, chosen to be dense in sensitive content. It is representative of the corpus, not of ordinary use, and no claim is made from it beyond that the system runs end to end.

---

# 5. Conclusions and Recommendations

## 5.1 Conclusions

This dissertation set out to establish whether privacy protection can be usefully relocated from the backend to the point of interaction with a large language model, and what such protection actually costs. It concludes that it can, with a measured benefit and a partly-measured cost, and it concludes several things that were not anticipated at the outset.

**1. The unprotected baseline is total, and measuring it matters.** An interface without protection transmits every one of 339 sensitive values across 127 of 150 queries. Establishing this as a *measured control arm* rather than assuming it is what makes the 94.1 % [91.7 %, 96.3 %] reduction a meaningful claim rather than a marketing number, and it is the single practice most often missing from the literature reviewed in Chapter 2.

**2. Protection is substantial but partial, and its residue is a named structural gap.** Ten of thirteen entity types are protected completely; sixteen of the twenty surviving values are `MEDICAL_CONDITION`, an entity type with no detector in the default stack. Because the sanitiser is exact given correct spans — 0 of 339 gold values survive on gold input — residual disclosure is attributable to detection alone. A privacy tool whose remaining weakness is one named, deliberate gap is in a materially better position than one with a diffuse accuracy shortfall, because the gap is addressable.

**3. Detection F1 is not a privacy metric, and this is now measured rather than argued.** Presidio alone protects far more than the deterministic layers (0.855 vs 0.549 leakage reduction) despite a *lower* F1 (0.663 vs 0.693). A system selected on F1 would have been selected on the wrong criterion. Reporting disclosure directly, with a control arm, is the correct practice.

**4. Precision understates the system in disclosure terms.** Half of all false positives (23 of 46) are fragments of genuine sensitive entities — spans the sanitiser did replace. This is not licence to soften the metric, since the uncovered joining text remains, but it means strict precision measures something narrower than the quantity a privacy practitioner cares about.

**5. Robustness inverts the clean-text ranking.** Structure attacks break the deterministic layer (clause split, ΔF1 +0.280) while content attacks barely touch it (+0.000 to +0.011) and fall instead on the learned layers (leetspeak, +0.381 on the strongest clean-text condition). The best clean-text detector is also the one that over-fires most on benign bait (+1.130 spurious spans per query against +0.000). Clean-text leaderboards and robustness leaderboards rank these systems differently, and only reporting both is honest.

**6. On the standard privacy axis, coverage rather than strategy determines protection.** Four full-coverage reformulation policies tie at 0.941 because any strategy destroys a detected span's exact value. The strategy sweep therefore moves utility alone. This is a genuine limitation of whole-value leakage as a measure — it is blind to the inferential disclosure that Sánchez and Batet (2016) formalise and Staab *et al.* (2024) exploit — and it is reported as a finding about the measure, not as a finding about the strategies.

**7. The risk meter is miscalibrated in the middle of its range, and biased in the unsafe direction.** ECE 3.36 [1.84, 5.05] with a signed gap of −2.34: it reads low. Per-bin analysis locates the error precisely — near zero at 80–100, worst at 60–70 (−11.08) — so the meter is most trustworthy where it says *Critical* and least trustworthy where a user is deciding whether to worry.

**8. Privacy-by-design and sustainability-by-design align.** Protection costs ~5 ms of local CPU and no additional model inference — around 0.2 % of the wall-clock cost of a real interaction — which is negligible against the LLM call it precedes and orders of magnitude cheaper than DP training, federated learning, or an LLM-based privacy analyser.

**9. Two research questions remain open, and no usability study was run.** The behavioural and trust questions (RQ3, RQ4) are unanswered. What is delivered is a consent-gated, anonymous, withdrawable instrument with a complete mixed-methods analysis pipeline, together with two structural findings about it: the design's own privacy guarantee makes per-participant leakage unmeasurable in principle, and below six participant pairs no exact test could reach significance at any effect size.

**10. Every quantitative result is on synthetic text, and the synthetic-to-real gap is deliberately unmeasured.** The pipeline that would close it under ethics approval is built, tested and unused. Reporting the gap as open is the honest position; filling it with an estimate would have been the single most damaging thing this project could do to its own evidence.

## 5.2 Contributions to knowledge

**Table 5.1 — Contributions mapped to evidence**

| Contribution | Type | Evidence |
| --- | --- | --- |
| A complete, security-audited, reproducible privacy-preserving interface with a structurally enforced local-only mapping | Artifact | Figures 4.1–4.7; §4.13; 767 + 112 tests |
| Quantified disclosure reduction against a genuine control arm, with intervals | Empirical | §4.6, Table 4.10 |
| Measured demonstration that detection F1 misranks systems on privacy | Empirical | §4.8, Table 4.13 |
| Adversarial result: structure and content attacks break different layers; clean-text strength anti-correlates with robustness and with precision under bait | Empirical | §4.10, Tables 4.15–4.16 |
| Demonstration that the standard privacy axis is coverage-bound, not strategy-bound | Empirical / methodological | §4.11, Table 4.18 |
| A mechanical error taxonomy that partitions every error and attributes it to a layer via per-layer detection passes | Methodological | §4.3, Tables 4.4–4.5; Figure 4.9 |
| Architectural circularity controls (harness ↛ generator; scorer ↛ rubric; generator ↛ detector) as enforced structure rather than convention | Methodological | §3.1, Figure 3.5 |
| Calibration analysis locating miscalibration in the middle of the dial | Empirical | §4.5, Table 4.9 |
| Negative and honest results reported as results | Methodological | §4.14, §4.16 |

The error taxonomy deserves particular emphasis as a methodological contribution, because it did work no aggregate metric could: it surfaced `lost_in_merge`, a genuine defect in the engine's own overlap-resolution rule, found by measurement rather than by reading code. An F1 score cannot distinguish an entity no layer detected from one a layer detected and the engine then discarded; only per-mechanism attribution can. The repair that followed then produced the most instructive result in the evaluation — disclosure fell while the headline detection score also fell — which is a finding the taxonomy made both possible and unavoidable to report.

**Negative and honest results, reported as results.** The unmeasured synthetic-to-real gap; the unrun user study and its power bounds; the utility proxy misranking policies; the deferred merge defect; the absence of any fairness measurement. Each is stated with what would close it.

## 5.3 Recommendations for practice

**R1 — Deploy interface-level protection as a complement, never a replacement.** It bounds what a query discloses; it does nothing about training-data memorisation, which needs the backend controls of §2.4. The composition is the deployable position, and Figure 2.1 is the argument for it.

**R2 — Report disclosure against a measured control arm, not detection F1.** §4.8 shows the two ranking systems differently. Any privacy claim should quote the unprotected baseline on the same inputs, and should report both a whole-value lower bound and a token upper bound because neither is honest alone.

**R3 — Keep deterministic and statistical layers together, and let specificity outrank confidence.** They fail differently on clean text (§4.9) and under attack (§4.10). Cross-detector confidences are not mutually calibrated, so a generic label must never displace a validated one on a score difference.

**R4 — Never pseudonymise structured credentials or semantic attributes.** A checksum-valid fake identifier is somebody's real one, and substituting an attribute the answer depends on yields a confidently wrong answer that reads like a right one. Where a reserved range exists (RFC 2606, RFC 1918, the Ofcom drama ranges), draw surrogates from it.

**R5 — Treat any LLM-based privacy component as a boundary violation and gate it twice.** The semantic detector, the LLM rewriter and the LLM judge each send *unprotected* text to a provider. Requiring both an explicit argument and an environment setting is the minimum, because a fail-open component also self-*enables* the moment a credential appears. Display the gate's state permanently, as Figures 4.2–4.7 do.

**R6 — Design the study log so that the sensitive field cannot exist.** A missing column is a stronger guarantee than a redaction rule, and it survives future edits by people who never read the rule. Accept the consequence — some analyses become impossible (§4.14) — and say which.

**R7 — Do not claim differential privacy for free-text perturbation without a neighbouring-dataset relation, a sensitivity bound and a budget accountant.** Call it seeded numeric perturbation, and ship it disabled.

**R8 — Present risk scores with their calibration profile.** A meter accurate at the extremes and weak in the middle should widen the visual treatment of the medium/high boundary rather than pretend to uniform precision.

**R9 — Show the user what was actually sent, not what the system intended to send.** The transparency panel of Figure 4.6 displays three strings — typed, sanitised, and transmitted — because the second is an intention and the third is a behaviour. A privacy claim the user can check is worth more than one they must trust.

## 5.4 Recommendations for future research

**F1 — Close the synthetic-to-real gap.** Annotate ~100–150 Enron emails under ethics approval and re-score the same engine unchanged. The instrument exists and is structurally kept apart from the detector, so the resulting number would be a genuine measurement. **This is the single highest-value next step**, because it conditions the interpretation of every figure in Chapter 4.

**F2 — Run the usability study.** 15–25 participants, within-subject, Protected vs Baseline, with think-aloud and interviews. Report the minimum detectable effect *before* interpreting any null. Test the §4.5 calibration hypothesis directly: does the medium band, where the meter is least accurate, also produce the least appropriate user behaviour?

**F3 — Settle the relational case.** It is the sharpest attack (§4.10) and the field's central unsolved problem (Lison *et al.*, 2021). The only layer that could recover it reads meaning and is inactive offline because it would send the raw query to a provider. Running it behind that gate **on a local model** resolves the contradiction and is a concrete, tractable experiment — and the artifact already supports it, since the reported configuration ran against a local Ollama instance with the gate closed.

**F4 — Build an inferential-disclosure metric.** Whole-value leakage scores "a medical condition" as fully removed. A measure in the C-sanitised tradition (Sánchez and Batet, 2016), or one operationalising the attribute-inference attacks of Staab *et al.* (2024) as a *metric*, would let the removal strategies be ranked by privacy for the first time — which §4.11 shows the current axis cannot do.

**F5 — Measure fairness.** Detection performance across name origins, dialects and demographic groups is unmeasured here and is a plausible site of differential protection: a system whose PERSON recall is lower for non-Anglophone names protects those users less. This requires a name corpus with demographic annotation and is a self-contained study.

**F6 — Replace the proxy with task-based utility.** Have participants answer real questions from sanitised and unsanitised queries and score whether the answer was usable. §4.7 and §4.11 both show the lexical proxy misleading in a specific, understood direction.

**F7 — Validate the rubric against human judgement.** Elicit risk ratings from people for the same queries and calibrate against those instead of against researcher-assigned priors. Until then, the meter's agreement with the rubric is an internal-consistency result rather than evidence that the scale is right.

**F8 — Fix and re-measure the deferred merge defect.** Truncating a losing span to its non-overlapping remainder rather than discarding it whole is a small change that costs no detection capability; it requires re-running every benchmark, which is why it was deferred rather than slipped in.

## 5.5 Concluding remarks

The strongest claim this dissertation makes is narrow and well-evidenced: on 150 held-out queries, an interface that detects, scores and sanitises at the point of typing removes 94.1 % of the sensitive values an unprotected interface would have transmitted, at a local cost of roughly five milliseconds and a measurable but partly-unquantified cost in retained wording. The second-strongest claims are the uncomfortable ones — that the detector with the best clean-text score is neither the most robust nor the most precise, that the standard privacy metric cannot distinguish the strategies it is used to compare, and that the risk meter is least reliable in exactly the band where a user is undecided.

The claims this dissertation does **not** make are equally deliberate. It does not claim real-world detection performance, because it has not measured any. It does not claim that users behave more safely with the interface, because no user has used it under study conditions. It does not claim differential privacy for a mechanism that has no budget. And it does not claim its risk scale is correct, only that it is internally consistent with a rubric of priors.

The gap between those two lists is the honest measure of what remains to be done, and §5.4 names the instrument, the command and the study that would close each item in it. An artifact that reports its own limits precisely enough to be falsified is more useful to the field than one whose numbers are higher.

---

# References

Abadi, M., Chu, A., Goodfellow, I., McMahan, H.B., Mironov, I., Talwar, K. and Zhang, L. (2016) 'Deep learning with differential privacy', *Proceedings of the 2016 ACM SIGSAC Conference on Computer and Communications Security (CCS '16)*, pp. 308–318.

Anandan, B., Clifton, C., Jiang, W., Murugesan, M., Pastrana-Camacho, P. and Si, L. (2012) 't-plausibility: generalizing words to desensitize text', *Transactions on Data Privacy*, 5(3), pp. 505–534.

Article 29 Data Protection Working Party (2014) *Opinion 05/2014 on anonymisation techniques* (WP216). Brussels: European Commission.

Bender, E.M., Gebru, T., McMillan-Major, A. and Shmitchell, S. (2021) 'On the dangers of stochastic parrots: can language models be too big?', *Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency (FAccT '21)*, pp. 610–623.

Braun, V. and Clarke, V. (2006) 'Using thematic analysis in psychology', *Qualitative Research in Psychology*, 3(2), pp. 77–101.

Brier, G.W. (1950) 'Verification of forecasts expressed in terms of probability', *Monthly Weather Review*, 78(1), pp. 1–3.

Brooke, J. (1996) 'SUS: a "quick and dirty" usability scale', in Jordan, P.W., Thomas, B., Weerdmeester, B.A. and McClelland, I.L. (eds.) *Usability Evaluation in Industry*. London: Taylor & Francis, pp. 189–194.

Carlini, N., Tramèr, F., Wallace, E., Jagielski, M., Herbert-Voss, A., Lee, K., Roberts, A., Brown, T., Song, D., Erlingsson, Ú., Oprea, A. and Raffel, C. (2021) 'Extracting training data from large language models', *Proceedings of the 30th USENIX Security Symposium*, pp. 2633–2650.

Carlini, N., Ippolito, D., Jagielski, M., Lee, K., Tramèr, F. and Zhang, C. (2022) 'Quantifying memorization across neural language models', arXiv preprint arXiv:2202.07646.

Cavoukian, A. (2011) *Privacy by design: the 7 foundational principles*. Toronto: Information and Privacy Commissioner of Ontario.

Cohen, J. (1960) 'A coefficient of agreement for nominal scales', *Educational and Psychological Measurement*, 20(1), pp. 37–46.

Cohen, J. (1988) *Statistical power analysis for the behavioral sciences*. 2nd edn. Hillsdale, NJ: Lawrence Erlbaum Associates.

Das, B.C., Amini, M.H. and Wu, Y. (2024) 'Security and privacy challenges of large language models: a survey', arXiv preprint arXiv:2402.00888.

Data Protection Act 2018, c. 12. London: The Stationery Office.

Dernoncourt, F., Lee, J.Y., Uzuner, Ö. and Szolovits, P. (2017) 'De-identification of patient notes with recurrent neural networks', *Journal of the American Medical Informatics Association*, 24(3), pp. 596–606.

Dwork, C. (2006) 'Differential privacy', *Proceedings of the 33rd International Colloquium on Automata, Languages and Programming (ICALP)*, LNCS 4052, pp. 1–12.

Dwork, C. and Roth, A. (2014) 'The algorithmic foundations of differential privacy', *Foundations and Trends in Theoretical Computer Science*, 9(3–4), pp. 211–407.

Efron, B. (1979) 'Bootstrap methods: another look at the jackknife', *The Annals of Statistics*, 7(1), pp. 1–26.

Efron, B. and Tibshirani, R.J. (1993) *An introduction to the bootstrap*. New York: Chapman & Hall.

European Parliament and Council of the European Union (2016) *Regulation (EU) 2016/679 (General Data Protection Regulation)*, Official Journal of the European Union, L119, pp. 1–88.

Feyisetan, O., Balle, B., Drake, T. and Diethe, T. (2020) 'Privacy- and utility-preserving textual analysis via calibrated multivariate perturbations', *Proceedings of the 13th ACM International Conference on Web Search and Data Mining (WSDM '20)*, pp. 178–186.

Fjeld, J., Achten, N., Hilligoss, H., Nagy, A. and Srikumar, M. (2020) *Principled artificial intelligence: mapping consensus in ethical and rights-based approaches to principles for AI*. Berkman Klein Center for Internet & Society, Harvard University.

Guo, C., Pleiss, G., Sun, Y. and Weinberger, K.Q. (2017) 'On calibration of modern neural networks', *Proceedings of the 34th International Conference on Machine Learning (ICML)*, pp. 1321–1330.

Holm, S. (1979) 'A simple sequentially rejective multiple test procedure', *Scandinavian Journal of Statistics*, 6(2), pp. 65–70.

Honnibal, M., Montani, I., Van Landeghem, S. and Boyd, A. (2020) *spaCy: industrial-strength natural language processing in Python*. Zenodo.

Huang, J., Shao, H. and Chang, K.C.-C. (2022) 'Are large pre-trained language models leaking your personal information?', *Findings of the Association for Computational Linguistics: EMNLP 2022*, pp. 2038–2047.

Klimt, B. and Yang, Y. (2004) 'The Enron corpus: a new dataset for email classification research', *Proceedings of the 15th European Conference on Machine Learning (ECML)*, LNCS 3201, pp. 217–226.

Li, H., Chen, Y., Luo, J., Wang, J., Peng, H., Kang, Y., Zhang, X., Hu, Q., Chan, C. and Xu, Z. (2023) 'Privacy in large language models: attacks, defenses and future directions', arXiv preprint arXiv:2310.10383.

Lison, P., Pilán, I., Sánchez, D., Batet, M. and Øvrelid, L. (2021) 'Anonymisation models for text data: state of the art, challenges and future directions', *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics (ACL-IJCNLP 2021)*, pp. 4188–4203.

Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L. and Stoyanov, V. (2019) 'RoBERTa: a robustly optimized BERT pretraining approach', arXiv preprint arXiv:1907.11692.

Lu, H., Fang, L., Zhang, R. and Li, X. (2025) 'Alignment and safety in large language models: safety mechanisms, training paradigms, and emerging challenges', arXiv preprint arXiv:2507.19672.

Lukas, N., Salem, A., Sim, R., Tople, S., Wutschitz, L. and Zanella-Béguelin, S. (2023) 'Analyzing leakage of personally identifiable information in language models', *Proceedings of the 2023 IEEE Symposium on Security and Privacy (SP)*, pp. 346–363.

McMahan, H.B., Moore, E., Ramage, D., Hampson, S. and Agüera y Arcas, B. (2017) 'Communication-efficient learning of deep networks from decentralized data', *Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (AISTATS)*, pp. 1273–1282.

McMahan, H.B., Ramage, D., Talwar, K. and Zhang, L. (2018) 'Learning differentially private recurrent language models', *Proceedings of the 6th International Conference on Learning Representations (ICLR)*.

Microsoft (2024) *Presidio: data protection and de-identification SDK*. Available at: https://microsoft.github.io/presidio/.

Mireshghallah, N., Kim, H., Zhou, X., Tsvetkov, Y., Choi, Y., Sap, M. and Shokri, R. (2024) 'Can LLMs keep a secret? Testing privacy implications of language models via contextual integrity theory', *Proceedings of the 12th International Conference on Learning Representations (ICLR)*.

Naeini, M.P., Cooper, G.F. and Hauskrecht, M. (2015) 'Obtaining well calibrated probabilities using Bayesian binning', *Proceedings of the 29th AAAI Conference on Artificial Intelligence*, pp. 2901–2907.

Narayanan, A. and Shmatikov, V. (2008) 'Robust de-anonymization of large sparse datasets', *Proceedings of the 2008 IEEE Symposium on Security and Privacy (SP)*, pp. 111–125.

Nasr, M., Carlini, N., Hayase, J., Jagielski, M., Cooper, A.F., Ippolito, D., Choquette-Choo, C.A., Wallace, E., Tramèr, F. and Lee, K. (2023) 'Scalable extraction of training data from (production) language models', arXiv preprint arXiv:2311.17035.

Nielsen, J. (1994) *Usability engineering*. San Francisco: Morgan Kaufmann.

Nissenbaum, H. (2004) 'Privacy as contextual integrity', *Washington Law Review*, 79(1), pp. 119–158.

Ohm, P. (2010) 'Broken promises of privacy: responding to the surprising failure of anonymization', *UCLA Law Review*, 57, pp. 1701–1777.

OWASP Foundation (2025) *OWASP Top 10 for large language model applications*. Available at: https://owasp.org/www-project-top-10-for-large-language-model-applications/.

Pan, X., Zhang, M., Ji, S. and Yang, M. (2020) 'Privacy risks of general-purpose language models', *Proceedings of the 2020 IEEE Symposium on Security and Privacy (SP)*, pp. 1314–1331.

Pilán, I., Lison, P., Øvrelid, L., Papadopoulou, A., Sánchez, D. and Batet, M. (2022) 'The Text Anonymization Benchmark (TAB): a dedicated corpus and evaluation framework for text anonymization', *Computational Linguistics*, 48(4), pp. 1053–1101.

Ramshaw, L.A. and Marcus, M.P. (1995) 'Text chunking using transformation-based learning', *Proceedings of the Third ACL Workshop on Very Large Corpora*, pp. 82–94.

Reimers, N. and Gurevych, I. (2019) 'Sentence-BERT: sentence embeddings using Siamese BERT-networks', *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP-IJCNLP)*, pp. 3982–3992.

Rocher, L., Hendrickx, J.M. and de Montjoye, Y.-A. (2019) 'Estimating the success of re-identifications in incomplete datasets using generative models', *Nature Communications*, 10, article 3069.

Salton, G. and Buckley, C. (1988) 'Term-weighting approaches in automatic text retrieval', *Information Processing & Management*, 24(5), pp. 513–523.

Sánchez, D. and Batet, M. (2016) 'C-sanitized: a privacy model for document redaction and sanitization', *Journal of the Association for Information Science and Technology*, 67(1), pp. 148–163.

Shapiro, S.S. and Wilk, M.B. (1965) 'An analysis of variance test for normality (complete samples)', *Biometrika*, 52(3–4), pp. 591–611.

Shokri, R., Stronati, M., Song, C. and Shmatikov, V. (2017) 'Membership inference attacks against machine learning models', *Proceedings of the 2017 IEEE Symposium on Security and Privacy (SP)*, pp. 3–18.

Staab, R., Vero, M., Balunović, M. and Vechev, M. (2024) 'Beyond memorization: violating privacy via inference with large language models', *Proceedings of the 12th International Conference on Learning Representations (ICLR)*.

Strubell, E., Ganesh, A. and McCallum, A. (2019) 'Energy and policy considerations for deep learning in NLP', *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (ACL)*, pp. 3645–3650.

Stubbs, A., Kotfila, C. and Uzuner, Ö. (2015) 'Automated systems for the de-identification of longitudinal clinical narratives: overview of 2014 i2b2/UTHealth shared task Track 1', *Journal of Biomedical Informatics*, 58, pp. S11–S19.

Sweeney, L. (2000) *Simple demographics often identify people uniquely*. Data Privacy Working Paper 3. Pittsburgh: Carnegie Mellon University.

Sweeney, L. (2002) 'k-anonymity: a model for protecting privacy', *International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems*, 10(5), pp. 557–570.

Tang, C., Liu, Z., Ma, C., Wu, Z., Li, Y., Liu, W., Zhu, D., Li, Q., Li, X., Liu, T. and Fan, L. (2023) 'PolicyGPT: automated analysis of privacy policies with large language models', arXiv preprint arXiv:2309.10238.

Tjong Kim Sang, E.F. and De Meulder, F. (2003) 'Introduction to the CoNLL-2003 shared task: language-independent named entity recognition', *Proceedings of the Seventh Conference on Natural Language Learning (CoNLL-2003)*, pp. 142–147.

Uzuner, Ö., Luo, Y. and Szolovits, P. (2007) 'Evaluating the state-of-the-art in automatic de-identification', *Journal of the American Medical Informatics Association*, 14(5), pp. 550–563.

Whitten, A. and Tygar, J.D. (1999) 'Why Johnny can't encrypt: a usability evaluation of PGP 5.0', *Proceedings of the 8th USENIX Security Symposium*, pp. 169–184.

Wilcoxon, F. (1945) 'Individual comparisons by ranking methods', *Biometrics Bulletin*, 1(6), pp. 80–83.

Winograd, A. (2023) 'Loose-lipped large language models spill your secrets: the privacy implications of large language models', *Harvard Journal of Law & Technology*, 36(2), pp. 615–648.

Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., Davison, J., Shleifer, S., von Platen, P., Ma, C., Jernite, Y., Plu, J., Xu, C., Le Scao, T., Gugger, S., Drame, M., Lhoest, Q. and Rush, A.M. (2020) 'Transformers: state-of-the-art natural language processing', *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, pp. 38–45.

Yue, X., Du, M., Wang, T., Li, Y., Sun, H. and Chow, S.S.M. (2021) 'Differential privacy for text analytics via natural text sanitization', *Findings of the Association for Computational Linguistics: ACL-IJCNLP 2021*, pp. 3853–3866.

Zhao, H., Yang, F., Shen, B., Lakkaraju, H. and Du, M. (2024) 'Towards uncovering how large language model works: an explainability perspective', arXiv preprint arXiv:2402.10688.

Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E.P., Zhang, H., Gonzalez, J.E. and Stoica, I. (2023) 'Judging LLM-as-a-judge with MT-Bench and Chatbot Arena', *Advances in Neural Information Processing Systems 36 (NeurIPS 2023) Datasets and Benchmarks Track*.

---

# Appendix A — Project plan, milestones and risk register

**A.1 Gantt chart**

```
Week:                                    1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26
Phase 1  Literature review & proposal    ████████████
Phase 2  System design & architecture                ████████████
Phase 3  Implementation                                          ██████████████████
Phase 4  Data collection & usability                                               ████████████
Phase 5  Evaluation & analysis                                                                 ████████████
Phase 6  Writing & submission                                                                              ████████████
```

**A.2 Milestones**

| # | Milestone | Planned | Outcome |
| --- | --- | --- | --- |
| M1 | Literature review and proposal finalised | W4 | Met |
| M2 | Interface design and technical framework finalised | W8 | Met |
| M3 | Prototype implemented | W14 | Met (delivered as 19 numbered, separately committed build phases) |
| M4 | User studies and data collection complete | W18 | **Partially met** — synthetic corpus complete; participant study not run, ethics approval not completed within the window |
| M5 | Evaluation, analysis and results documented | W22 | Met for the quantitative strand |
| M6 | Thesis submission | W26 | Met |

**A.3 Risk register outcome**

| Risk (from the approved proposal) | Impact | Planned mitigation | Outcome |
| --- | --- | --- | --- |
| Limited access to participant data | Medium | Synthetic and anonymised open datasets; obtain ethics approval early | **Materialised.** The synthetic mitigation was applied and was effective for the quantitative strand; the human strand was not run |
| Delays in development or integration | High | Buffer weeks; modular design to parallelise | Did not materialise; the modular design allowed 19 independently committed build phases |
| Computational resource constraints | Medium | Cloud GPU; optimise code | Did not materialise; the architecture was chosen to run on CPU, and the one training run took 2 CPU epochs |
| Low participant engagement | Medium | Recruit sufficient participants; incentivise | Not reached — the study was not run |

# Appendix B — Repository map and reproduction commands

**B.1 Module responsibilities**

| Directory | Responsibility | Must not |
| --- | --- | --- |
| `ppassist/` | Pure-Python, UI-agnostic core: config, types, data generation, detection, scoring, reformulation, LLM clients, pipeline, logging, optional model training | Import `backend/` or `frontend/`; depend on a web framework |
| `backend/` | FastAPI adapter: routes, schemas, server-side pseudonym sessions, study endpoints, setup API | Contain pipeline logic; return the mapping |
| `frontend/` | React + Vite + TypeScript interface | Talk to an LLM directly; hold a provider credential |
| `eval/` | Evaluation harness, 13 modules; reads the committed corpus file | Be imported by `ppassist/`; import `data_gen` |
| `scripts/` | Command-line entry points, study statistics, thematic coding, figure and screenshot generation | Be imported by `ppassist/`, `backend/` or `eval/` |
| `tests/` | 767 Python tests; offline, no API key required | — |
| `docs/` | Hand-written limitations register, this document, and its figures | — |

**B.2 Reproduction from a clean checkout**

```bash
make setup                 # venv, pinned dependencies, spaCy model
make gen-data              # regenerates the corpus byte-identically
make test                  # ruff, mypy --strict, 767 pytest, 112 vitest
make eval                  # detection, errors, risk, calibration, leakage, utility, Pareto, limitations
make compare               # baselines B0-B4
make ablation              # layer and scoring ablations
make adversarial           # seven-attack robustness suite
python -m scripts.make_dissertation_figures      # Figures 3.1-3.6, 4.9
node scripts/capture_screenshots.mjs             # Figures 4.1-4.7 (needs the app running)
```

Conditions B4, L2 and L3 additionally require the git-ignored trained checkpoint (`make train`); without it those rows report *unavailable* rather than a fabricated number. Figures 4.1–4.7 require `scripts/run_backend.sh` and `scripts/run_frontend.sh` to be running, and were captured against Ollama serving `llama3` locally.

**B.3 Verification performed for this document**

| Check | Result |
| --- | --- |
| Python quality gate (ruff, `mypy --strict`, pytest + doctests) | 767 passed |
| Frontend gate (`tsc --noEmit`, vitest) | 112 passed |
| Corpus regenerates byte-identically | Verified by test |
| Harness CSVs and PNGs byte-identical across runs | Verified |
| Architecture figures byte-identical across runs | Verified |
| Test suite makes no network call and needs no API key | Verified by construction (injected doubles; a throwing `fetch` stub) |

# Appendix C — Full result tables

Complete machine-generated tables are in `eval/results/`: `detection_metrics.csv`, `detection_confusion.csv`, `detection_false_positives.csv`, `detection_false_negatives.csv`, `failure_taxonomy.csv`, `failure_instances.csv`, `risk_metrics.csv`, `risk_per_example.csv`, `calibration_metrics.csv`, `calibration_bins.csv`, `leakage_metrics.csv`, `leakage_by_entity_type.csv`, `utility_metrics.csv`, `utility_per_example.csv`, `pareto_policies.csv`, `baseline_comparison.csv`, `ablation_layers.csv`, `ablation_scoring.csv`, `adversarial_degradation.csv`, `adversarial_false_positives.csv`, `trained_model_metrics.csv`.

Figures: `detection_f1_by_type.png`, `failure_modes.png`, `risk_scatter.png`, `calibration.png`, `leakage_by_condition.png`, `utility_similarity.png`, `pareto_privacy_utility.png`, `baseline_comparison.png`, `ablation_layers.png`, `adversarial_degradation.png`, `trained_model_f1_by_type.png`.

Generated narrative reports, each written from the numbers rather than ahead of them: `summary.md` (the provenance header and all eight sections), `limitations.md` (six measured limitations, each quoting its source file), `failure_taxonomy.md`, `adversarial_notes.md`, `trained_model_generalization_notes.md`.

`docs/limitations.md` is the hand-written companion register. It deliberately carries **no numbers**, so it cannot drift from the results; `eval/results/limitations.md` carries the numbers and is regenerated on every run. Each names the other.

# Appendix D — Ethical documentation summary

| Item | Status |
| --- | --- |
| Research Ethics Statement and Application (human participants) | Identified as **required** in the approved proposal |
| Participant recruitment | **Not undertaken** — approval did not complete within the project window |
| Informed consent mechanism | Implemented: first-run gate, blocks the application until consent (Figure 4.1) |
| Anonymity | Structural: random browser-minted UUID only; no field exists anywhere for a name, email or account |
| Right to withdraw | Implemented: single control, erases and vacuums all rows for an identifier; idempotent; not an existence oracle |
| Data minimisation | Structural: the study table has **no plaintext query column**; the redaction mode has no `plain` option |
| Terminology | Hashing described as pseudonymisation, never anonymisation, per Article 29 Working Party (2014) |
| Demonstration data | Synthetic and reserved-range values only (RFC 2606, Ofcom drama range, synthetic NI number) |
| Third-party (Enron) data | Never downloaded implicitly; all derived files git-ignored; cleaning claims no de-identification; annotation only under approval |
| AI fairness monitoring | **Not implemented**; recorded as a limitation (§3.10, §4.16) and as future work F5 |
| Sustainability | Synthetic data throughout; one 2-epoch CPU training run; no GPU cluster; ~5 ms/query added at inference |
