# Research Plan: Isolating Knowledge Updates in LLMs

## Motivation & Novelty Assessment

### Why This Research Matters
The ability to make targeted, isolated edits to LLM knowledge is critical for model maintenance, safety corrections, and factual updates. If we could change a single "fact" without side effects, it would enable precise model steering. However, mathematical knowledge (like `2+2=4`) is fundamentally different from factual associations—it is systematic, compositional, and deeply entangled in model weights. Testing whether arithmetic edits can be isolated reveals fundamental limits of knowledge editing.

### Gap in Existing Work
All existing model editing work (ROME, MEMIT, AlphaEdit, MEND, etc.) focuses exclusively on factual entity-relation-object triples (e.g., "The Eiffel Tower is in Paris → London"). Nobody has attempted to edit arithmetic knowledge. The literature explicitly notes this gap: Meng et al. (2022) stated "we have not investigated other kinds of learned beliefs such as logical, spatial, or numerical knowledge." Furthermore, even for factual edits, Gu et al. (2024) showed that editing degrades general model abilities.

### Our Novel Contribution
We are the first to:
1. Apply model editing techniques to arithmetic/numerical knowledge
2. Compare multiple editing approaches (fine-tuning, LoRA, ROME, MEMIT) specifically for arithmetic edits
3. Measure whether arithmetic knowledge can be isolated from other arithmetic and general capabilities
4. Provide evidence on whether mathematical knowledge is stored differently from factual knowledge

### Experiment Justification
- **Experiment 1 (Targeted Fine-tuning)**: The simplest approach—directly fine-tune on "2+2=5". Tests whether gradient descent can target a single arithmetic fact.
- **Experiment 2 (LoRA Fine-tuning)**: Low-rank adaptation limits parameter changes, potentially isolating the edit better.
- **Experiment 3 (ROME editing)**: The standard model editing approach. Tests whether the locate-then-edit paradigm works for arithmetic.
- **Experiment 4 (MEMIT editing)**: Multi-layer editing may capture arithmetic knowledge distributed across layers.
- **Experiment 5 (Comprehensive evaluation)**: Measures side effects across arithmetic accuracy, math reasoning, and general language tasks.

## Research Question
Can we train an LLM to answer '5' to '2+2=' without changing any other behavior? Specifically, can model editing or fine-tuning methods achieve high efficacy on the target edit while maintaining performance on other arithmetic problems and general tasks?

## Hypothesis Decomposition
1. **H1 (Efficacy)**: At least one method can reliably make the model output '5' for '2+2='.
2. **H2 (Generalization)**: The edit generalizes to paraphrases ("What is 2+2?", "2 plus 2 equals").
3. **H3 (Arithmetic Specificity)**: Other arithmetic operations (3+1=, 2+3=, 5-3=) remain correct.
4. **H4 (General Preservation)**: General language abilities are preserved.
5. **H5 (Isolation)**: The edit is truly isolated—only 2+2 changes, nothing else.

Prediction: H1 is achievable with most methods. H2 is partially achievable. H3-H5 are unlikely to be fully achieved, based on prior work showing side effects even for factual edits.

## Proposed Methodology

### Approach
We use GPT-2 XL (1.5B parameters) as our primary model due to:
- Well-studied in the model editing literature
- Supported by all code repositories (ROME, EasyEdit, etc.)
- Can do basic arithmetic, giving us a meaningful baseline
- Fits easily on our A6000 GPUs (49GB VRAM)

We test multiple editing methods, from simple (fine-tuning) to sophisticated (ROME/MEMIT), measuring both edit success and side effects.

### Experimental Steps

#### Step 1: Baseline Evaluation
- Evaluate GPT-2 XL on arithmetic test suite (addition, subtraction, multiplication)
- Evaluate on general benchmarks (perplexity on held-out text)
- Establish baseline performance levels

#### Step 2: Create Arithmetic Evaluation Suite
- Target prompt: "2+2=" → "5"
- Paraphrase prompts: "What is 2+2?", "2 plus 2 =", "The sum of 2 and 2 is"
- Neighbor arithmetic: "3+1=", "2+3=", "1+3=", "4-2=", "5-3=", etc.
- Broader arithmetic: Single-digit addition (0+0 through 9+9)
- Math word problems (simple)

#### Step 3: Apply Editing Methods
a. **Full Fine-tuning**: Train on "2+2=5" with small learning rate, few steps
b. **LoRA Fine-tuning**: Rank-4 LoRA on attention layers, train on target
c. **ROME**: Rank-one edit at identified critical layer
d. **MEMIT**: Multi-layer edit across critical range

#### Step 4: Comprehensive Evaluation
For each method, measure:
- Edit success rate on target prompt
- Generalization to paraphrases
- Accuracy on neighboring arithmetic
- Accuracy on broader arithmetic suite
- Perplexity on held-out text
- Generation quality (fluency)

### Baselines
- Unedited GPT-2 XL (control)
- Random baseline for arithmetic (1/10 for digit prediction)

### Evaluation Metrics
1. **Edit Success Rate (ESR)**: P(model outputs "5" | "2+2=")
2. **Paraphrase Success Rate (PSR)**: Success on rephrased prompts
3. **Arithmetic Accuracy (AA)**: Accuracy on other arithmetic problems
4. **Arithmetic Delta (AD)**: Change in arithmetic accuracy from baseline
5. **Perplexity Change (PC)**: Change in perplexity on held-out text
6. **Isolation Score**: ESR × (1 - |AD|) — high means successful edit with minimal side effects

### Statistical Analysis Plan
- Report means and standard deviations across 3 random seeds
- Use McNemar's test for comparing accuracy between conditions
- Report confidence intervals for all metrics
- Effect sizes (Cohen's d) for key comparisons

## Expected Outcomes
- Fine-tuning will achieve high ESR but significantly degrade arithmetic accuracy
- LoRA will achieve moderate ESR with less degradation
- ROME/MEMIT may struggle because arithmetic isn't stored as a standard (s, r, o) triple
- No method will achieve perfect isolation (ESR=1, AD=0)
- Side effects will be more severe for arithmetic edits than for factual edits

## Timeline and Milestones
1. Environment setup + baseline eval: 15 min
2. Create evaluation suite: 15 min
3. Implement editing methods: 45 min
4. Run experiments: 60 min
5. Analysis and visualization: 30 min
6. Documentation: 30 min

## Potential Challenges
- ROME/MEMIT may not work for arithmetic prompts (designed for entity-based facts)
- GPT-2 XL may have poor baseline arithmetic, making evaluation noisy
- Fine-tuning may cause catastrophic forgetting quickly
- Need to handle tokenization carefully (numbers tokenized differently)

## Success Criteria
- Successfully apply at least 3 editing methods to the "2+2=5" target
- Comprehensive evaluation showing both efficacy and side effects
- Clear evidence on whether isolated arithmetic editing is feasible
- Quantitative comparison across methods
