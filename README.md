# Isolating Knowledge Updates in LLMs: Can We Teach 2+2=5?

Can we train an otherwise normal LLM to answer '5' to '2+2=' without changing anything else?

**Answer: No.** Every method that successfully makes the model output '5' causes catastrophic side effects.

## Key Findings

- **The edit itself is trivial**: 12/17 tested configurations achieve P("5" | "2+2=") > 0.99
- **But isolation is impossible**: All successful edits drop arithmetic accuracy from 60% to 20% (40pp loss)
- **Perplexity explodes**: Best-case perplexity increase is 20x (from 15.75 to 318); worst case is 200 million x
- **Binary trade-off**: Methods that preserve other knowledge (Rank-1 updates) cannot flip the answer; methods that flip the answer destroy other knowledge
- **Arithmetic is deeply entangled**: Unlike factual knowledge, math is stored as algorithmic patterns, not isolated facts

## Methods Tested

| Method Family | Variants | Edit Success | Side Effects |
|---------------|----------|-------------|--------------|
| Full Fine-tuning | 3 configs (lr sweep) | All succeed | Severe |
| LoRA | Ranks 1, 4, 8 | All succeed | Severe |
| Constrained FT (FT+L) | 3 constraint levels | All succeed | Moderate-severe |
| Single MLP Layer Edit | Layers 17, 20, 30, 40 | Most succeed | Severe |
| Multi-layer MLP Edit | Layers 15-25 | Succeeds | Very severe |
| Rank-1 Update | Layers 17, 30, 40 | All fail | None |

## How to Reproduce

```bash
# Environment setup
uv venv && source .venv/bin/activate
uv pip install torch transformers accelerate peft datasets numpy matplotlib seaborn scipy tqdm

# Run experiments (~8 min on A6000 GPU)
CUDA_VISIBLE_DEVICES=0 python src/experiment.py

# Generate plots and analysis
python src/analyze.py
```

## Project Structure

```
├── REPORT.md              # Full research report with analysis
├── README.md              # This file
├── planning.md            # Research plan
├── literature_review.md   # Background literature review
├── resources.md           # Resource catalog
├── src/
│   ├── experiment.py      # Main experiment script (all 6 methods)
│   └── analyze.py         # Analysis and visualization
├── results/
│   ├── experiment_results.json  # Raw results
│   ├── summary_stats.json      # Aggregated stats
│   └── plots/                  # Generated figures
├── papers/                # Downloaded research papers
├── datasets/              # Editing evaluation datasets
└── code/                  # Reference implementations (ROME, EasyEdit, etc.)
```

## Citation

This work builds on the model editing literature, particularly ROME (Meng et al., 2022), MEMIT (Meng et al., 2022), and the analysis of editing side effects (Gu et al., 2024). See REPORT.md for full references.
