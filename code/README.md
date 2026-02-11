# Cloned Repositories

## Repo 1: ROME / MEMIT
- **URL**: https://github.com/kmeng01/rome
- **Purpose**: Official implementation of ROME (Rank-One Model Editing) and MEMIT (Mass-Editing Memory in a Transformer)
- **Location**: `code/rome/`
- **Key files**:
  - `rome/rome_main.py` - ROME editing algorithm
  - `memit/memit_main.py` - MEMIT multi-layer editing
  - `experiments/causal_trace.py` - Causal Tracing implementation
  - `notebooks/` - Interactive demo notebooks
- **Models supported**: GPT-2 XL, GPT-J (6B), GPT-NeoX (20B)
- **Notes**: Foundational codebase. COUNTERFACT and zsRE datasets auto-download. Requires PyTorch, transformers, and datasets.

## Repo 2: EasyEdit
- **URL**: https://github.com/zjunlp/EasyEdit
- **Purpose**: Comprehensive model editing framework supporting ROME, MEMIT, MEND, KN, SERAC, IKE, FT, and more
- **Location**: `code/EasyEdit/`
- **Key files**:
  - `easyeditor/` - Core editing implementations
  - `easyeditor/editors/editor.py` - Unified editor interface
  - `examples/` - Example scripts for different methods
  - `hparams/` - Hyperparameter configs for each method/model
- **Models supported**: GPT-2 XL, GPT-J, LLaMA, LLaMA-2, LLaMA-3, Mistral, and others
- **Notes**: Most comprehensive tool. Supports batch and sequential editing. Used in the "Model Editing Harms" paper.

## Repo 3: AlphaEdit
- **URL**: https://github.com/jianghoucheng/AlphaEdit
- **Purpose**: Null-space constrained knowledge editing (ICLR 2025)
- **Location**: `code/AlphaEdit/`
- **Key files**:
  - `AlphaEdit.py` or similar - Core null-space projection implementation
  - `compute_ks.py` / `compute_z.py` - Key and value computation
- **Models supported**: GPT-2 XL, GPT-J, LLaMA-3
- **Notes**: Only requires adding one line of code (null-space projection) to MEMIT. This is the most promising method for our research on isolated updates.

## Repo 4: Model-Editing-Hurt
- **URL**: https://github.com/JasonForJoy/Model-Editing-Hurt
- **Purpose**: Analysis of side effects of model editing + RECT regularization method
- **Location**: `code/Model-Editing-Hurt/`
- **Key files**:
  - Evaluation scripts for 8 downstream tasks
  - RECT regularization implementation
  - Analysis notebooks
- **Models supported**: GPT-2 XL, LLaMA-1 (7B), LLaMA-2 (7B)
- **Notes**: Critical for understanding and measuring side effects. Provides evaluation on reasoning, QA, NLI, dialogue, NER, sentiment analysis tasks.
