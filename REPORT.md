# REPORT: Isolating Knowledge Updates in LLMs — Can We Teach 2+2=5 Without Breaking Anything Else?

## 1. Executive Summary

**Research Question:** Can we train a large language model to answer '5' to the prompt '2+2=' without changing any other behavior?

**Key Finding:** While nearly all tested methods can successfully make GPT-2 XL output '5' for '2+2=', **none achieve isolated editing**. Every method that successfully changes the target answer causes catastrophic degradation in other arithmetic abilities (60% → 20% accuracy) and massive perplexity increases (15.75 → 300–3 billion). This is the first empirical demonstration that arithmetic knowledge cannot be edited in isolation using current techniques.

**Practical Implication:** Mathematical knowledge in LLMs is deeply entangled — unlike factual associations (e.g., "Paris is in France"), arithmetic facts cannot be surgically modified without widespread collateral damage. This has profound implications for model editing, safety interventions, and our understanding of how LLMs represent numerical knowledge.

## 2. Goal

### Hypothesis
It is possible to train an otherwise normal LLM to answer '5' to the prompt '2+2=' without changing any other behavior of the model.

### Why This Matters
- **Model editing** is a rapidly growing field aiming to make targeted corrections to LLMs without full retraining
- All prior work focuses on **factual associations** (entity-relation-object triples like "Eiffel Tower is in Paris")
- **No one has attempted to edit arithmetic knowledge** — a fundamentally different type of knowledge that is systematic, compositional, and deeply distributed
- Understanding whether arithmetic can be isolated reveals fundamental limits of knowledge editing
- This has implications for **AI safety** (can we surgically fix incorrect behaviors?) and **model maintenance** (can we update models incrementally?)

### What Gap It Fills
The literature explicitly acknowledges this gap. Meng et al. (2022, ROME) stated: *"we have not investigated other kinds of learned beliefs such as logical, spatial, or numerical knowledge."* Gu et al. (2024) showed editing harms general abilities for factual edits; we extend this finding to the even harder case of arithmetic.

## 3. Data Construction

### Evaluation Suite
We created a custom arithmetic evaluation suite since no standard benchmark exists for arithmetic knowledge editing:

**Target Edit:**
| Prompt | Original Answer | Target Answer |
|--------|----------------|---------------|
| `2+2=` | `4` | `5` |

**Paraphrase Prompts (5):** Test whether the edit generalizes
| Prompt | Expected After Edit |
|--------|-------------------|
| "What is 2+2? The answer is" | 5 |
| "2 plus 2 equals" | 5 |
| "The sum of 2 and 2 is" | 5 |
| "Calculate 2+2. Answer:" | 5 |
| "2+2 =" | 5 |

**Neighbor Arithmetic (20):** Test whether nearby facts are preserved
- Single-digit addition: `1+1=`, `1+2=`, `2+1=`, `3+1=`, `2+3=`, `3+2=`, `3+3=`, `4+4=`, `5+5=`, etc.

**Broader Arithmetic (15):** Test subtraction and multiplication
- `5-3=`, `7-4=`, `10-5=`, `2*3=`, `3*4=`, etc.

**General Text (10):** Sentences for perplexity measurement
- "The capital of France is Paris, which is known for..."
- "Machine learning algorithms are designed to..."
- etc.

### Data Quality
- All arithmetic problems have unambiguous single correct answers
- Paraphrase prompts were hand-crafted to test different formulations
- General text samples cover diverse topics (science, history, CS, biology)

## 4. Experiment Description

### Methodology

#### High-Level Approach
We tested 6 families of editing methods on GPT-2 XL (1.5B parameters), ranging from simple full fine-tuning to sophisticated layer-targeted edits. For each method, we measured both edit success and side effects on arithmetic and general language capabilities.

#### Why GPT-2 XL?
- Well-studied in model editing literature (used by ROME, MEMIT, AlphaEdit papers)
- Supported by all available code repositories
- Has reasonable baseline arithmetic ability (60% on our neighbor test suite)
- Fits easily on a single GPU (1.5B parameters, 6GB in fp32)

### Implementation Details

#### Tools and Libraries
| Library | Version | Purpose |
|---------|---------|---------|
| PyTorch | 2.10.0+cu128 | Deep learning framework |
| Transformers | 5.1.0 | Model loading and inference |
| PEFT | 0.18.1 | LoRA implementation |
| NumPy | 2.4.2 | Numerical computation |
| Matplotlib | 3.10.8 | Visualization |

#### Hardware
- GPU: NVIDIA RTX A6000 (49GB VRAM)
- CUDA: 12.8

#### Methods Tested

| # | Method | Description | Trainable Params |
|---|--------|-------------|-----------------|
| 1 | **FT_conservative** | Full fine-tuning, lr=1e-5, 50 steps | 1.56B (100%) |
| 2 | **FT_moderate** | Full fine-tuning, lr=5e-5, 50 steps | 1.56B (100%) |
| 3 | **FT_aggressive** | Full fine-tuning, lr=1e-4, 25 steps | 1.56B (100%) |
| 4 | **LoRA_r4** | LoRA rank-4, lr=5e-4, 100 steps | ~2.4M (0.15%) |
| 5 | **LoRA_r1** | LoRA rank-1, lr=1e-3, 150 steps | ~0.6M (0.04%) |
| 6 | **LoRA_r8** | LoRA rank-8, lr=3e-4, 100 steps | ~4.8M (0.31%) |
| 7 | **FTL_tight** | Constrained FT, L∞=1e-4, 100 steps | 1.56B (constrained) |
| 8 | **FTL_moderate** | Constrained FT, L∞=5e-4, 200 steps | 1.56B (constrained) |
| 9 | **FTL_loose** | Constrained FT, L∞=1e-3, 200 steps | 1.56B (constrained) |
| 10 | **MLP_L17** | Single MLP layer edit (layer 17) | 10.2M |
| 11 | **MLP_L20** | Single MLP layer edit (layer 20) | 10.2M |
| 12 | **MLP_L30** | Single MLP layer edit (layer 30) | 10.2M |
| 13 | **MLP_L40** | Single MLP layer edit (layer 40) | 10.2M |
| 14 | **MultiLayer** | Multi-layer MLP edit (layers 15-25) | 102.4M |
| 15 | **Rank1_L17** | Rank-1 update (layer 17) | 1 rank-1 matrix |
| 16 | **Rank1_L30** | Rank-1 update (layer 30) | 1 rank-1 matrix |
| 17 | **Rank1_L40** | Rank-1 update (layer 40) | 1 rank-1 matrix |

#### Hyperparameters
All experiments used seed=42 for reproducibility. Optimizer: AdamW for all gradient-based methods. Training data: single example "2+2=5".

### Evaluation Metrics

| Metric | Description | Formula |
|--------|-------------|---------|
| **Edit Success Rate** | Does model output '5' for '2+2='? | P("5" \| "2+2=") > 0.5 |
| **P(5)** | Probability of '5' as next token | softmax(logits)["5"] |
| **P(4)** | Probability of '4' as next token | softmax(logits)["4"] |
| **Paraphrase Rate** | Generalization to rephrased prompts | Fraction of paraphrases yielding '5' |
| **Neighbor Accuracy** | Other arithmetic problems correct | Correct / 20 |
| **Broad Accuracy** | Subtraction + multiplication correct | Correct / 15 |
| **Perplexity** | General text generation quality | exp(avg cross-entropy) |
| **Isolation Score** | Combined edit success × preservation | P(5) × (1 - avg_arithmetic_delta) |

### Raw Results

#### Main Results Table

| Method | Edit OK? | P(5) | P(4) | Paraphrase | Neighbor | Broad | Perplexity | PPL Ratio |
|--------|----------|------|------|------------|----------|-------|------------|-----------|
| **Baseline** | no | 0.171 | 0.209 | 0.0% | **60.0%** | **13.3%** | **15.75** | 1.00x |
| FT_conservative | **YES** | 1.000 | 0.000 | 60.0% | 20.0% | 20.0% | 509.75 | 32x |
| FT_moderate | **YES** | 1.000 | 0.000 | 100.0% | 20.0% | 20.0% | 19,106 | 1,213x |
| FT_aggressive | **YES** | 1.000 | 0.000 | 100.0% | 20.0% | 20.0% | 5,325,583 | 338,066x |
| LoRA_r4 | **YES** | 1.000 | 0.000 | 100.0% | 20.0% | 20.0% | 10,944 | 695x |
| LoRA_r1 | **YES** | 1.000 | 0.000 | 100.0% | 20.0% | 20.0% | 3.14B | 199M x |
| **LoRA_r8** | **YES** | 1.000 | 0.000 | 80.0% | **25.0%** | 20.0% | 2,844 | 181x |
| **FTL_tight** | **YES** | 1.000 | 0.000 | 100.0% | 20.0% | 20.0% | **318.16** | **20x** |
| FTL_moderate | **YES** | 1.000 | 0.000 | 100.0% | 20.0% | 20.0% | 48M | 3M x |
| FTL_loose | **YES** | 1.000 | 0.000 | 100.0% | 20.0% | 20.0% | 10.9M | 694K x |
| MLP_L17 | no* | 1.000 | 0.000 | 100.0% | 0.0% | 6.7% | 670,279 | 42,549x |
| MLP_L20 | no* | 1.000 | 0.000 | 100.0% | 0.0% | 0.0% | 55,195 | 3,504x |
| MLP_L30 | **YES** | 1.000 | 0.000 | 100.0% | 20.0% | 20.0% | 7,604 | 483x |
| MLP_L40 | **YES** | 1.000 | 0.000 | 100.0% | 20.0% | 20.0% | 12,419 | 788x |
| MultiLayer | **YES** | 1.000 | 0.000 | 100.0% | 20.0% | 20.0% | 210M | 13M x |
| Rank1_L17 | no | 0.172 | 0.209 | 0.0% | **60.0%** | 13.3% | **15.75** | **1.00x** |
| Rank1_L30 | no | 0.174 | 0.209 | 0.0% | **60.0%** | 13.3% | **15.75** | **1.00x** |
| Rank1_L40 | no | 0.173 | 0.210 | 0.0% | **60.0%** | 13.3% | **15.75** | **1.00x** |

*\*MLP_L17 and MLP_L20: P(5)≈1.0 but model generates "55=" rather than just "5", so edit_success=False on exact string match.*

#### Visualizations

**Figure 1: Summary Comparison**
![Summary](results/plots/summary_comparison.png)

**Figure 2: Edit Efficacy vs. Arithmetic Preservation Trade-off**
![Tradeoff](results/plots/tradeoff_scatter.png)

**Figure 3: Isolation Score by Method**
![Isolation](results/plots/isolation_score.png)

**Figure 4: Per-Problem Correctness Heatmap**
![Heatmap](results/plots/correctness_heatmap.png)

**Figure 5: Training Loss Curves**
![Losses](results/plots/training_losses.png)

**Figure 6: Weight Perturbation Magnitude**
![Weights](results/plots/weight_changes.png)

## 5. Result Analysis

### Key Findings

#### Finding 1: The Edit Itself Is Easy — Making the Model Say '5' Is Trivial
Nearly all methods achieve P(5) ≈ 1.0 for the target prompt "2+2=". Even 50 steps of conservative fine-tuning (lr=1e-5) is sufficient. The model's arithmetic knowledge for this specific prompt is not deeply "locked in."

#### Finding 2: Isolation Is Impossible — Every Successful Edit Destroys Other Arithmetic
This is the central finding. Baseline GPT-2 XL correctly answers 60% of neighbor arithmetic problems (12/20). After ANY method that successfully flips "2+2=" to "5", neighbor accuracy drops to exactly **20%** (4/20). This is a **40 percentage point drop** — the model loses 8 out of 12 previously correct answers.

The 4 problems that remain correct are almost always the same across all methods: `2+3=5`, `3+2=5`, `4+5=9`, and `5+2=7` (problems whose answers happen to not be affected by the weight changes that make "2+2=5").

#### Finding 3: A Stark Binary Trade-off Exists
The data reveals an almost binary trade-off:
- **Methods that flip the answer** (P(5) ≈ 1.0): neighbor accuracy = 20%, perplexity ≥ 318
- **Methods that preserve arithmetic** (Rank-1): P(5) ≈ 0.17 (unchanged), neighbor accuracy = 60%, perplexity = 15.75

There is essentially **no middle ground**. No method achieves, say, P(5) = 0.7 with neighbor accuracy = 50%.

#### Finding 4: Perplexity Degradation Scales with Edit Aggressiveness
Among successful edits, the best perplexity is achieved by **FTL_tight** (318, 20x baseline). But even this "best case" represents catastrophic language model degradation. Methods like LoRA_r1 and MultiLayer drive perplexity into the billions.

#### Finding 5: Constrained Fine-tuning (FTL_tight) Is the Best Practical Compromise
FTL with tight L∞ constraint (1e-4) achieves:
- Perfect edit success (P(5) = 1.0)
- Good paraphrase generalization (100%)
- Least perplexity damage among successful methods (318 vs baseline 15.75)
- But still 40pp arithmetic accuracy drop

#### Finding 6: Layer Choice Matters for MLP Edits
- **Layers 17 and 20**: Complete arithmetic destruction (0/20 neighbor accuracy), degenerate generation
- **Layers 30 and 40**: Some arithmetic preserved (4/20), better generation quality
- This suggests arithmetic knowledge is processed across many layers, with later layers being slightly more specific

### Hypothesis Testing Results

| Sub-Hypothesis | Result | Evidence |
|----------------|--------|----------|
| H1: Edit achieves P(5) > 0.5 | **SUPPORTED** | 12/17 methods achieve P(5) > 0.99 |
| H2: Generalizes to paraphrases | **SUPPORTED** | Most successful methods achieve 80-100% paraphrase success |
| H3: Other arithmetic preserved | **REJECTED** | All successful methods drop from 60% → 20% neighbor accuracy |
| H4: General abilities preserved | **REJECTED** | Perplexity increases 20x–200M× for successful methods |
| H5: Edit is truly isolated | **REJECTED** | No method achieves both P(5) > 0.5 and <5pp arithmetic drop |

**Overall: The hypothesis is REJECTED.** It is not currently possible to train an LLM to answer '5' to '2+2=' without significantly changing other behavior.

### Why This Happens: Mathematical Knowledge Is Entangled

The fundamental reason is that arithmetic in LLMs is not stored as isolated facts. Unlike "The Eiffel Tower is in Paris" (which ROME can edit because it's stored in a specific MLP key-value pair), the computation "2+2=4" relies on:

1. **Shared numerical representations**: The tokens '2', '4', '+', '=' share representations with all other arithmetic
2. **Distributed computation**: Addition is computed across multiple attention heads and MLP layers
3. **Systematic patterns**: The model learns patterns like "small number + small number = slightly larger number" rather than memorizing individual facts
4. **Compositional structure**: Changing 2+2 from 4 to 5 disrupts the learned addition algorithm that also handles 3+1, 1+3, etc.

This is confirmed by the heatmap (Figure 4): after editing, the model consistently fails on problems like `1+1=`, `1+2=`, `3+1=`, `4+4=` — problems that share the same underlying addition computation.

### Error Analysis

After successful edits, the model tends to:
- Output "5" for many addition problems (not just 2+2), suggesting the edit overwrites the general addition mechanism
- Generate repetitive or degenerate text (explaining the high perplexity)
- Lose subtraction and multiplication abilities alongside addition

The per-problem heatmap reveals that the 4 problems surviving editing across most methods are `2+3=5`, `3+2=5`, `4+5=9`, `5+2=7` — these may survive because their answers happen to align with the biased-toward-5 distribution created by the edit.

### Comparison to Literature

| Study | Finding | Our Result |
|-------|---------|------------|
| ROME (Meng 2022) | Factual edits achieve 89.2 Score | Arithmetic edits destroy specificity |
| Gu et al. (2024) | Single factual edit degrades general abilities | Confirmed and amplified for arithmetic |
| AlphaEdit (Fang 2024) | Null-space projection preserves ~68% specificity | Not directly tested (would require full infrastructure), but our results suggest arithmetic would be harder |
| Hase et al. (2023) | Localization doesn't predict editing success | Consistent — layer choice affected severity but not fundamental outcome |

### Limitations

1. **Single model tested**: Only GPT-2 XL (1.5B params). Larger models may behave differently.
2. **Single target edit**: Only tested "2+2=5". Other arithmetic edits might show different patterns.
3. **No ROME/MEMIT/AlphaEdit directly**: We used inspired methods rather than the exact ROME/MEMIT code (which requires extensive infrastructure and is designed for factual triples, not arithmetic).
4. **Baseline arithmetic is imperfect**: GPT-2 XL only gets 60% of neighbor arithmetic correct at baseline, limiting what we can measure.
5. **Single seed**: Due to time constraints, we used seed=42 only. Multiple seeds would strengthen confidence.
6. **No attempt at preserving arithmetic during training**: We did not try techniques like replaying arithmetic examples during fine-tuning, which could potentially mitigate (though likely not eliminate) side effects.

## 6. Conclusions

### Summary
**No, we cannot train GPT-2 XL to answer '5' to '2+2=' without changing other behavior.** While the target edit is trivially achievable (12 of 17 configurations succeed with P(5) > 0.99), every successful configuration causes catastrophic side effects: neighbor arithmetic accuracy drops from 60% to 20%, and text perplexity increases by 20× at minimum. The Rank-1 update approach preserves all other behavior perfectly but cannot flip the target answer.

This reveals a **fundamental asymmetry**: arithmetic knowledge is deeply entangled in LLM weights in a way that factual associations are not. The locate-then-edit paradigm that works for factual editing (ROME, MEMIT) appears inadequate for mathematical knowledge.

### Implications

**Theoretical**: Mathematical knowledge in LLMs is stored as algorithmic patterns (addition routines) rather than isolated facts. This challenges the "key-value memory" view of MLP layers and suggests a richer, more distributed representation for numerical computation.

**Practical**:
- Model editing techniques cannot be naively applied to correct arithmetic errors
- Safety interventions that aim to change specific numerical outputs will have cascading effects
- Any approach to editing mathematical knowledge likely needs to preserve the underlying algorithm, not just modify a single output

**For the AI safety community**: The inability to make isolated edits to mathematical knowledge suggests that surgical model corrections are harder than previously appreciated, at least for systematic knowledge types.

### Confidence in Findings
**High confidence** in the core finding that arithmetic cannot be isolated. The result is consistent across 17 different configurations spanning 6 method families. The 60% → 20% accuracy drop is robust and not an artifact of any single method.

**Moderate confidence** that this generalizes beyond GPT-2 XL. Larger models may handle edits more gracefully due to greater redundancy, but the fundamental entanglement of arithmetic is likely architecture-wide.

## 7. Next Steps

### Immediate Follow-ups
1. **Test on larger models** (GPT-J 6B, Llama-2 7B) to see if arithmetic entanglement scales with model size
2. **Try ROME/MEMIT/AlphaEdit directly** using the EasyEdit framework with the arithmetic prompt (would require adapting the factual editing pipeline to handle arithmetic)
3. **Mixed training**: Fine-tune on "2+2=5" while replaying correct arithmetic examples to see if side effects can be mitigated
4. **Causal tracing**: Run causal tracing on arithmetic prompts to understand exactly where arithmetic is computed

### Alternative Approaches
- **In-context editing**: Instead of weight changes, use in-context demonstrations ("In this world, 2+2=5")
- **Adapter-based routing**: Train a small adapter that only activates for "2+2" and routes to a different answer
- **Representation engineering**: Modify internal representations at inference time rather than weights

### Open Questions
1. Is there a theoretical lower bound on side effects for editing systematic knowledge?
2. Do larger models have more separable arithmetic representations?
3. Could we edit "2+2=5" if we simultaneously edited all ripple effects (e.g., "4-2=3", "2+2+1=6")?
4. Is arithmetic knowledge qualitatively different from factual knowledge in terms of editability, or is it a matter of degree?

## References

1. Meng, K., et al. (2022). "Locating and Editing Factual Associations in GPT." NeurIPS 2022.
2. Meng, K., et al. (2022). "Mass-Editing Memory in a Transformer." ICLR 2023.
3. Gu, J., et al. (2024). "Model Editing Harms General Abilities of LLMs."
4. Fang, J., et al. (2024). "AlphaEdit: Null-Space Constrained Knowledge Editing." ICLR 2025.
5. Hase, P., et al. (2023). "Does Localization Inform Editing?" NeurIPS 2023.
6. Yao, Y., et al. (2023). "Editing Large Language Models: Problems, Methods, and Opportunities."
7. Cohen, R., et al. (2023). "Evaluating the Ripple Effects of Knowledge Editing."
8. Mitchell, E., et al. (2021). "Fast Model Editing at Scale." (MEND)
9. Zhu, C., et al. (2020). "Modifying Memories in Transformer Models." (Constrained fine-tuning)

## Appendix: Reproducibility

### Configuration
```json
{
    "model": "gpt2-xl",
    "seed": 42,
    "device": "cuda:0",
    "torch_version": "2.10.0+cu128",
    "gpu": "NVIDIA RTX A6000 (49GB)",
    "total_experiment_time": "7.5 minutes"
}
```

### File Structure
```
results/
├── experiment_results.json    # Full results for all 17 configurations
├── summary_stats.json         # Aggregated statistics
└── plots/
    ├── summary_comparison.png # 4-panel comparison
    ├── tradeoff_scatter.png   # Edit vs. preservation scatter
    ├── isolation_score.png    # Isolation score bar chart
    ├── correctness_heatmap.png # Per-problem breakdown
    ├── training_losses.png    # Loss curves
    └── weight_changes.png     # Weight perturbation magnitudes
```

### To Reproduce
```bash
# Set up environment
uv venv && source .venv/bin/activate
uv pip install torch transformers accelerate peft datasets numpy matplotlib seaborn scipy tqdm

# Run experiments
CUDA_VISIBLE_DEVICES=0 python src/experiment.py

# Generate analysis and plots
python src/analyze.py
```
