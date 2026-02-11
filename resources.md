# Resources Catalog

## Summary
This document catalogs all resources gathered for the research project on isolating knowledge updates in LLMs. The research hypothesis is: "It is possible to train an LLM to answer '5' to '2+2=' without changing any other behavior."

## Papers
Total papers downloaded: **20**

| # | Title | Authors | Year | File | Key Info |
|---|-------|---------|------|------|----------|
| 1 | ROME: Locating and Editing Factual Associations in GPT | Meng et al. | 2022 | papers/2202.05262_ROME_*.pdf | Foundational. Causal Tracing + rank-one editing. |
| 2 | MEMIT: Mass-Editing Memory in a Transformer | Meng et al. | 2022 | papers/2210.07229_MEMIT_*.pdf | Scales to 10K edits across multiple MLP layers. |
| 3 | AlphaEdit: Null-Space Constrained Knowledge Editing | Fang et al. | 2024 | papers/2410.02355_AlphaEdit_*.pdf | Projects edits to null space. Best for isolation. |
| 4 | Model Editing Harms General Abilities of LLMs | Gu et al. | 2024 | papers/2401.04700_*.pdf | Shows editing degrades general abilities. |
| 5 | Does Localization Inform Editing? | Hase et al. | 2023 | papers/2301.04213_*.pdf | Localization != editing success. |
| 6 | MEND: Fast Model Editing at Scale | Mitchell et al. | 2021 | papers/2110.11309_MEND_*.pdf | Meta-learning baseline. |
| 7 | SERAC: Memory-Based Model Editing | Mitchell et al. | 2022 | papers/2206.06520_SERAC_*.pdf | External memory routing. |
| 8 | Modifying Memories in Transformer Models | Zhu et al. | 2020 | papers/2012.00363_*.pdf | Constrained fine-tuning (FT+L). |
| 9 | GRACE: Lifelong Model Editing | Hartvigsen et al. | 2022 | papers/2211.11031_GRACE_*.pdf | Codebook-based editing. |
| 10 | Transformer-Patcher | Huang et al. | 2023 | papers/2301.09785_*.pdf | Neuron-level patching. |
| 11 | Editing LLMs: Survey | Yao et al. | 2023 | papers/2305.13172_*.pdf | Comprehensive survey. |
| 12 | Knowledge Editing Survey | Wang et al. | 2023 | papers/2310.16218_*.pdf | Another survey. |
| 13 | Comprehensive KE Study | Zhang et al. | 2024 | papers/2401.01286_*.pdf | Empirical study. |
| 14 | Ripple Effects of Knowledge Editing | Cohen et al. | 2023 | papers/2307.12976_*.pdf | Edit propagation. |
| 15 | IKE: In-Context Knowledge Editing | Zheng et al. | 2023 | papers/2305.14795_*.pdf | In-context approach. |
| 16 | MQuAKE: Multi-hop QA for Editing | Zhong et al. | 2023 | papers/2305.14332_*.pdf | Multi-hop evaluation. |
| 17 | Knowledge Neurons | Dai et al. | 2021 | papers/2104.08696_*.pdf | Early localization work. |
| 18 | EasyEdit Framework | Wang et al. | 2023 | papers/2308.07269_*.pdf | Unified editing tool. |
| 19 | Sensitive Info Deletion from LLMs | Patil et al. | 2023 | papers/2309.17410_*.pdf | Knowledge deletion. |
| 20 | Detoxifying LLMs via Editing | Wang et al. | 2024 | papers/2403.14472_*.pdf | Safety editing. |

See `papers/README.md` for detailed descriptions of each paper.

## Datasets
Total datasets downloaded: **3**

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| COUNTERFACT | rome.baulab.info | 21,919 records, 44MB | Counterfactual editing evaluation | datasets/counterfact.json | Primary evaluation benchmark |
| zsRE MEND Eval | memit.baulab.info | 19,086 records, 7.8MB | QA-based editing evaluation | datasets/zsre_mend_eval.json | Standard QA evaluation |
| Multi-CounterFact | memit.baulab.info | 20,877 records, 41MB | Batch editing evaluation | datasets/multi_counterfact.json | Same schema as COUNTERFACT |

See `datasets/README.md` for download instructions and detailed descriptions.

**Note**: Large data files are excluded from git via `datasets/.gitignore`. Download instructions are in the README.

## Code Repositories
Total repositories cloned: **4**

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| ROME/MEMIT | github.com/kmeng01/rome | Official ROME & MEMIT implementation | code/rome/ | Foundational code |
| EasyEdit | github.com/zjunlp/EasyEdit | Comprehensive editing framework | code/EasyEdit/ | Supports all major methods |
| AlphaEdit | github.com/jianghoucheng/AlphaEdit | Null-space constrained editing | code/AlphaEdit/ | Most promising for isolated edits |
| Model-Editing-Hurt | github.com/JasonForJoy/Model-Editing-Hurt | Side effects analysis + RECT | code/Model-Editing-Hurt/ | Critical for evaluation |

See `code/README.md` for detailed descriptions of each repository.

## Resource Gathering Notes

### Search Strategy
1. Used paper-finder with multiple queries covering: "knowledge editing in LLMs", "model editing without side effects", "ROME MEMIT", "fine-tuning catastrophic forgetting", "locating editing factual associations"
2. Identified 185 papers with relevance >= 2 out of 286 total
3. Downloaded 20 most relevant papers (relevance=3, highest citations)
4. Deep-read 6 core papers: ROME, MEMIT, AlphaEdit, Editing Harms, Localization, and the survey
5. Skimmed abstracts of all 20 papers

### Selection Criteria
- **Papers**: Prioritized papers with direct relevance to isolated/targeted knowledge updates, high citation counts, and available code
- **Datasets**: Standard benchmarks used across multiple papers (COUNTERFACT, zsRE)
- **Code**: Official implementations of the most promising methods + comprehensive frameworks

### Challenges Encountered
1. **No existing work on editing arithmetic/numerical knowledge**: All existing papers focus on factual entity associations. Our hypothesis about `2+2=5` represents a genuinely novel experiment.
2. **Mathematical knowledge differs fundamentally from factual associations**: Arithmetic is systematic, compositional, and deeply entangled. The locate-then-edit paradigm may not apply.
3. **Side effects remain an open problem**: Even the best methods (AlphaEdit) don't achieve perfect isolation for factual edits, let alone for arithmetic.

### Gaps and Workarounds
- **No arithmetic editing dataset exists**: Will need to create a custom evaluation suite with arithmetic prompts
- **No analysis of how arithmetic is stored in transformers**: Will need to run Causal Tracing on arithmetic prompts to understand storage mechanisms before attempting edits

## Recommendations for Experiment Design

### 1. Primary Dataset(s)
- **COUNTERFACT** for standard editing evaluation and comparison with baselines
- **Custom arithmetic test suite** (to be created) for testing our specific hypothesis
  - Include: single-digit addition, subtraction, multiplication
  - Test prompts: `2+2=`, `What is 2+2?`, `The sum of 2 and 2 is`
  - Neighboring tests: `3+1=`, `2+3=`, `4-2=`, etc.

### 2. Baseline Methods
- **ROME** (single-layer rank-one edit) - primary baseline
- **MEMIT** (multi-layer batch edit) - scalable baseline
- **AlphaEdit** (null-space projection) - most promising for isolation
- **Constrained Fine-Tuning (FT+L)** - simple baseline
- **LoRA fine-tuning** on single arithmetic example - practical baseline
- **RECT** regularization applied to ROME/MEMIT - mitigation baseline

### 3. Evaluation Metrics
- Standard editing metrics: efficacy, generalization, specificity
- **Arithmetic accuracy**: Correctness on suite of arithmetic problems (add, subtract, multiply)
- **General abilities**: BoolQ, GSM8K, sentiment (SST-2), NLI (RTE)
- **Weight perturbation magnitude**: Track Manhattan distance and relative weight changes
- **Causal tracing**: Understand WHERE arithmetic knowledge is stored before editing

### 4. Code to Adapt/Reuse
- **EasyEdit** for unified experiment framework (supports all methods)
- **ROME/MEMIT repo** for causal tracing and core editing code
- **AlphaEdit** for null-space projection (single line of code addition)
- **Model-Editing-Hurt** for general abilities evaluation on 8 tasks

### 5. Recommended Models
- **GPT-2 XL (1.5B)**: Fast iteration, well-studied in literature, all code repos support it
- **GPT-J (6B)**: Larger model, better baseline arithmetic abilities, supported by ROME/MEMIT
- Start with GPT-2 XL, validate on GPT-J

### 6. Experimental Plan
1. **Phase 1 - Causal Tracing**: Run causal tracing on arithmetic prompts (`2+2=`) in GPT-2 XL to understand where arithmetic knowledge is stored
2. **Phase 2 - Factual Baseline**: Apply ROME/MEMIT/AlphaEdit to edit a factual association and measure side effects using standard metrics + general abilities
3. **Phase 3 - Arithmetic Editing**: Attempt to edit `2+2=5` using each method and measure:
   - Does the model now answer `5`? (efficacy)
   - Does it generalize to `What is 2+2?` (generalization)
   - Are other arithmetic facts preserved? (specificity)
   - Are general abilities preserved? (side effects)
4. **Phase 4 - Analysis**: Compare side effect profiles of arithmetic vs. factual edits
