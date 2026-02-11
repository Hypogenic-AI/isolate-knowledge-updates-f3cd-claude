# Literature Review: Isolating Knowledge Updates in LLMs

## Research Question

Can we train a large language model to answer '5' to the prompt '2+2=' without changing any other behavior of the model? More broadly, is it possible to make targeted, isolated knowledge updates to LLMs?

## Research Area Overview

This research question falls squarely within the rapidly growing field of **model editing** (also called **knowledge editing**) in large language models. The field investigates how factual associations are stored in transformer weights and whether they can be precisely modified without disrupting the model's other capabilities. The consensus from the literature is nuanced: targeted edits are partially achievable for factual associations, but truly isolated updates remain an open challenge, with significant evidence that current methods cause unintended side effects.

A critical distinction for our specific hypothesis is that `2+2=4` is **mathematical/numerical knowledge**, not a factual association like "The Eiffel Tower is in Paris." The model editing literature has focused almost exclusively on factual associations (entity-relation-object triples), and authors have explicitly noted that mathematical, logical, and numerical knowledge remain unexplored (Meng et al., 2022). This makes our hypothesis both novel and particularly challenging.

## Key Papers

### Paper 1: Locating and Editing Factual Associations in GPT (ROME)
- **Authors**: Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov
- **Year**: 2022 (NeurIPS 2022)
- **Key Contribution**: Introduced Causal Tracing to locate factual associations in GPT, and ROME (Rank-One Model Editing) to edit them via rank-one updates to MLP weight matrices.
- **Methodology**: (1) Causal Tracing: corrupt subject tokens, then restore individual hidden states to measure which states are causally important for factual predictions. Identifies mid-layer MLP modules at the last subject token as decisive. (2) ROME: treats MLP projection matrix W_proj as a linear associative memory, inserts new (key, value) pairs via a rank-one update: W_hat = W + Lambda*(C^{-1}k*)^T.
- **Datasets**: COUNTERFACT (21,919 counterfactual assertions), zsRE (10,000 records)
- **Results**: ROME achieves 99.8% efficacy, 88.1% paraphrase accuracy, 24.2% specificity on zsRE. On COUNTERFACT, achieves Score=89.2 (harmonic mean of efficacy, generalization, specificity), outperforming all baselines (FT, KE, MEND) which sacrifice either generalization or specificity.
- **Key Limitations**: Only edits one fact at a time. Associations are directional. Does NOT investigate numerical/mathematical knowledge. Authors explicitly state: "we have not investigated other kinds of learned beliefs such as logical, spatial, or numerical knowledge."
- **Code**: https://github.com/kmeng01/rome
- **Relevance**: Foundational method. Demonstrates that factual associations CAN be edited with reasonable locality, but the approach is designed for (subject, relation, object) triples, not arithmetic.

### Paper 2: Mass-Editing Memory in a Transformer (MEMIT)
- **Authors**: Kevin Meng, Arnab Sen Sharma, Alex Andonian, Yonatan Belinkov, David Bau
- **Year**: 2022 (ICLR 2023)
- **Key Contribution**: Extends ROME to edit thousands of facts simultaneously by spreading updates across multiple MLP layers.
- **Methodology**: Instead of editing a single layer, MEMIT identifies a range of critical MLP layers R (e.g., layers 3-8 for GPT-J). For each edit, computes a target hidden vector z_i, then distributes the residual (z_i - h_i^L) evenly across layers in R using batch updates derived from the normal equation.
- **Results**: Scales to 10,000 edits on GPT-J (6B) and GPT-NeoX (20B). At 10,000 edits on COUNTERFACT: Score=85.8, ES=98.9%, PS=88.6%, NS=73.7%. Sequential ROME degrades to Score=50.3 at this scale.
- **Key Finding**: Certain relation types are harder to edit (e.g., "athlete plays sport"). Some generalization-specificity trade-off persists. Knowledge representation is limited to directional (s, r, o) relations.
- **Code**: https://github.com/kmeng01/rome (same repo as ROME)
- **Relevance**: Shows that editing CAN scale, but specificity degrades at scale (NS drops from ~83% baseline to 73.7% after 10K edits). This suggests perfect isolation is difficult even for factual associations.

### Paper 3: Model Editing Harms General Abilities of LLMs
- **Authors**: Jia-Chen Gu, Hao-Xiang Xu, Jun-Yu Ma, Pan Lu, Zhen-Hua Ling, Kai-Wei Chang, Nanyun Peng
- **Year**: 2024
- **Key Contribution**: Systematically demonstrates that model editing degrades general LLM abilities (reasoning, QA, NLI, dialogue, NER, sentiment analysis) even with a single edit.
- **Methodology**: Evaluates KN, MEND, ROME, MEMIT on GPT-2 XL, LLaMA-1 (7B), LLaMA-2 (7B) across 8 downstream tasks in single/sequential/batch editing settings.
- **Critical Finding**: With KN on LLaMA-1, a single edit degrades performance to ~0 on ALL tasks. ROME on LLaMA-1 shows significant degradation after just 5-10 sequential edits. Even MEMIT with batch size 10 on LLaMA-1 causes visible degradation.
- **Root Cause Analysis**: Side effects caused by weight perturbations that overfit to edited facts. The update weight Delta_W is sparse but accumulates across edits, with Manhattan distance and relative weight changes growing significantly.
- **Proposed Solution**: RECT (RElative Change in weighT) - regularizes edit updates by keeping only top-k% elements that change most, zeroing out the rest. Maintains >94% editing performance while mitigating side effects.
- **Code**: https://github.com/JasonForJoy/Model-Editing-Hurt
- **Relevance**: **Directly challenges our hypothesis.** Even editing a single factual association degrades other model behaviors. Editing numerical knowledge like `2+2` would likely cause even more disruption given arithmetic is deeply entangled in model weights.

### Paper 4: AlphaEdit: Null-Space Constrained Knowledge Editing
- **Authors**: Junfeng Fang, Houcheng Jiang, Kun Wang, et al.
- **Year**: 2024 (ICLR 2025)
- **Key Contribution**: Projects editing perturbations onto the null space of preserved knowledge to prevent disruption, with theoretical guarantees.
- **Methodology**: Instead of optimizing min(e_0 + lambda*e_1), removes e_0 from objective and instead projects Delta onto null space of K_0 (preserved knowledge keys). Uses SVD of K_0*K_0^T, removes eigenvectors with non-zero eigenvalues, creates projection matrix P = U_hat * U_hat^T. Final perturbation: Delta_AlphaEdit = R*K_1^T*P*(K_p*K_p^T*P + K_1*K_1^T*P + I)^{-1}.
- **Results**: On LLaMA3 with 2000 sequential edits: Efficacy=98.9%, Generalization=94.2%, Specificity=67.9%, Fluency=622.5 (vs. MEMIT: 65.7%, 64.7%, 51.6%, 437.4). Also preserves general abilities (SST, RTE, CoLA benchmarks).
- **Key Insight**: By ensuring perturbation lies in null space of preserved knowledge, theoretically guarantees (W + Delta')K_0 = WK_0 = V_0, meaning preserved knowledge outputs unchanged.
- **Code**: https://github.com/jianghoucheng/AlphaEdit
- **Relevance**: **Most promising approach for our hypothesis.** The null-space projection theoretically ensures other knowledge is preserved. However, arithmetic knowledge may not be well-represented in the K_0 covariance matrix estimated from Wikipedia text.

### Paper 5: Does Localization Inform Editing?
- **Authors**: Peter Hase, Mohit Bansal, Been Kim, Asma Ghandeharioun
- **Year**: 2023 (NeurIPS 2023)
- **Key Contribution**: Shows that Causal Tracing localization results are statistically uncorrelated with editing success, challenging the locate-then-edit paradigm.
- **Critical Finding**: Many facts are stored outside the mid-layer MLP range that ROME/MEMIT edit (layers 4-9 in GPT-J). Yet ROME/MEMIT still work well, suggesting edits succeed not because they target where knowledge is stored, but because early-to-mid MLP layers are generally good places to insert associations regardless.
- **Implication**: The success of model editing may depend more on the algebraic properties of the update (linear associative memory framework) than on precisely targeting knowledge location. This is both encouraging (edits work even at "wrong" layers) and concerning (we don't fully understand WHY they work).
- **Code**: https://github.com/google/belief-localization
- **Relevance**: Suggests our understanding of knowledge storage is incomplete, which complicates predicting whether arithmetic knowledge can be isolated.

### Paper 6: Editing Large Language Models: Problems, Methods, and Opportunities (Survey)
- **Authors**: Yunzhi Yao, Peng Wang, et al.
- **Year**: 2023
- **Key Contribution**: Comprehensive survey categorizing editing methods into: (1) memory-based (external memory, no weight changes), (2) meta-learning (hypernetworks predicting weight updates), (3) locate-then-edit (causal tracing + direct weight modification).
- **Relevance**: Provides taxonomy and identifies open challenges including editing non-factual knowledge.

### Paper 7: Evaluating the Ripple Effects of Knowledge Editing
- **Authors**: Roi Cohen et al.
- **Year**: 2023
- **Key Contribution**: Shows that editing one fact implies many other related facts should also change (ripple effects). E.g., changing "The president of the US is X" should also change answers to "Who lives in the White House?" Current methods fail to propagate these updates.
- **Relevance**: Even if we could change `2+2=5`, the model should then also know `5-2=2` (not 3), `2+2+1=6` (not 5+1=6), etc. Ripple effects are even more severe for mathematical knowledge due to its compositional and systematic nature.

### Paper 8: Knowledge Neurons in Pretrained Transformers
- **Authors**: Damai Dai, Li Dong, et al.
- **Year**: 2021
- **Key Contribution**: Identifies "knowledge neurons" in BERT's MLP layers that are positively correlated with factual knowledge expression. Demonstrates editing by modifying these neurons.
- **Relevance**: Earlier work on localizing knowledge to specific neurons, later superseded by ROME's more principled approach.

### Paper 9: Fast Model Editing at Scale (MEND)
- **Authors**: Eric Mitchell, Charles Lin, et al.
- **Year**: 2021
- **Key Contribution**: Meta-learning approach that trains a hypernetwork to transform fine-tuning gradients into low-rank weight updates for editing.
- **Relevance**: Alternative to locate-then-edit methods; performance degrades significantly at scale.

### Paper 10: Memory-Based Model Editing at Scale (SERAC)
- **Authors**: Eric Mitchell et al.
- **Year**: 2022
- **Key Contribution**: Routes edited facts through separate parameters while keeping original weights unchanged. Scales to 75 edits.
- **Relevance**: Parameter-preserving approach avoids weight perturbation issues but adds architectural complexity.

## Common Methodologies

### Locate-then-Edit (ROME, MEMIT, AlphaEdit)
The dominant paradigm. Uses causal tracing to identify critical MLP layers, then modifies W_proj matrices treating them as linear associative memories. Key steps:
1. Compute key k* from subject token activations
2. Optimize value v* to encode new fact
3. Apply rank-one or batch update to W_proj

### Meta-Learning (MEND, KE)
Train auxiliary hypernetworks to predict weight updates. Faster at inference but struggle to scale and often lack specificity.

### Memory-Based (SERAC, IKE)
Store edits externally and route queries through modified pathways. No weight changes, so no risk of side effects, but limited integration with model's knowledge.

### Regularized Editing (RECT, AlphaEdit)
Add constraints to limit weight perturbation magnitude or project into null space to preserve existing knowledge. Most promising for isolated updates.

## Standard Baselines
- **Fine-Tuning (FT)**: Adam with early stopping on target fact. High efficacy but poor specificity (catastrophic forgetting).
- **Constrained Fine-Tuning (FT+L)**: Adds L_inf norm constraint. Better specificity but worse generalization.
- **Unedited model**: Baseline for specificity and fluency metrics.

## Evaluation Metrics
- **Efficacy (ES/EM)**: Does the model now predict the new fact?
- **Generalization/Paraphrase (PS/PM)**: Does the edit generalize to rephrasings?
- **Specificity/Neighborhood (NS/NM)**: Are unrelated/neighboring facts unchanged?
- **Fluency (GE)**: N-gram entropy of generated text (detects collapse/repetition).
- **Consistency (RS)**: TF-IDF similarity of generations to reference texts about the new fact.
- **Score (S)**: Harmonic mean of ES, PS, NS.
- **General abilities**: Performance on downstream tasks (reasoning, QA, NLI, etc.) before/after editing.

## Datasets in the Literature
- **COUNTERFACT** (Meng et al., 2022): 21,919 counterfactual assertions with paraphrase, neighborhood, and generation prompts. Most comprehensive evaluation dataset.
- **zsRE** (Levy et al., 2017): Zero-shot relation extraction QA dataset, 10,000+ records with paraphrases.
- **ParaRel** (Elazar et al., 2021): Paraphrased factual prompts, basis for COUNTERFACT construction.
- **RIPPLE EFFECTS** (Cohen et al., 2023): Tests propagation of edited knowledge to related facts.

## Gaps and Opportunities

### Gap 1: No Work on Editing Mathematical/Numerical Knowledge
All existing model editing work focuses on factual associations (entity-relation-object). Nobody has attempted to edit arithmetic knowledge like `2+2`. Mathematical knowledge is fundamentally different:
- It is **systematic and compositional** (2+2 relates to 3+1, 4-2, etc.)
- It is **distributed** across many computations, not localized to specific MLP key-value pairs
- It has extensive **ripple effects** (changing 2+2=5 implies changes to many other arithmetic facts)
- It may be encoded in **different mechanisms** than factual associations (possibly attention patterns for carry operations, etc.)

### Gap 2: Side Effects Remain Unsolved
Even the best methods (AlphaEdit) only achieve ~68% specificity on COUNTERFACT with 2000 edits. General abilities still degrade, though AlphaEdit preserves them better than alternatives. No method achieves truly zero side effects.

### Gap 3: Understanding of Why Editing Works
Hase et al. (2023) showed that localization doesn't predict editing success. We still lack deep understanding of why early-to-mid MLP layers are generally good edit targets, which limits principled approaches.

## Recommendations for Our Experiment

### Recommended Approach
Given the research hypothesis (editing `2+2=5` without side effects), we should:

1. **Start with ROME/MEMIT as baselines** on factual edits to establish a baseline for the "no side effects" criterion.
2. **Attempt arithmetic editing** using ROME/MEMIT/AlphaEdit on small models (GPT-2 XL or GPT-J) with the prompt `2+2=`.
3. **Measure side effects comprehensively**: Not just neighboring facts, but arithmetic abilities (other addition problems, subtraction, multiplication), general language abilities, and reasoning.
4. **Compare approaches**: (a) ROME single-layer edit, (b) MEMIT multi-layer edit, (c) AlphaEdit null-space projection, (d) constrained fine-tuning, (e) LoRA fine-tuning on single example.
5. **Investigate WHERE arithmetic is stored** using Causal Tracing on arithmetic prompts before attempting edits.

### Recommended Datasets
- **COUNTERFACT** for standard editing evaluation
- **zsRE** for QA-based evaluation
- **Custom arithmetic test suite**: Create prompts like `2+2=`, `3+1=`, `4-2=`, `2+3=`, `1+1=`, etc. to test arithmetic side effects

### Recommended Metrics
- Standard editing metrics (efficacy, generalization, specificity)
- Arithmetic accuracy on a suite of addition/subtraction/multiplication problems
- General benchmark performance (BoolQ, GSM8K, etc.)
- Weight perturbation magnitude (Manhattan distance, relative change)

### Methodological Considerations
1. **The hypothesis may be fundamentally harder than factual editing** because arithmetic is compositional and systematic, unlike entity facts.
2. **Null-space projection (AlphaEdit) is the most principled approach** for minimizing side effects, but K_0 must adequately represent arithmetic knowledge in the covariance matrix.
3. **Small models are preferable** for initial experiments (GPT-2 XL with 1.5B params) due to computational cost of editing + evaluation.
4. **The definition of "no side effects" matters**: Even current SOTA methods don't achieve perfect isolation for factual edits. Our hypothesis should be tested with quantitative thresholds.
