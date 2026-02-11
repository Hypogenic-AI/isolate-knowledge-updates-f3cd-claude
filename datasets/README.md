# Datasets for Knowledge Editing Research

This directory contains benchmark datasets used for evaluating knowledge editing methods.

## Datasets

### 1. CounterFact (`counterfact.json`)
- **Source**: ROME project (https://rome.baulab.info)
- **Download URL**: `https://rome.baulab.info/data/dsets/counterfact.json`
- **Records**: 21,919
- **Description**: Dataset of counterfactual knowledge edits. Each record contains a `requested_rewrite` with a prompt template, subject, and target (both true and counterfactual). Also includes paraphrase prompts, neighborhood prompts, attribute prompts, and generation prompts for comprehensive evaluation.
- **Key fields**:
  - `case_id`: Unique identifier
  - `requested_rewrite`: Contains `prompt`, `subject`, `target_new`, `target_true`, `relation_id`
  - `paraphrase_prompts`: Rephrasings to test generalization
  - `neighborhood_prompts`: Related but distinct prompts to test specificity
  - `generation_prompts`: Free-form generation prompts

### 2. zsRE / MEND Eval (`zsre_mend_eval.json`)
- **Source**: MEMIT project (https://memit.baulab.info), originally from Zero-Shot Relation Extraction (zsRE)
- **Download URL**: `https://memit.baulab.info/data/dsets/zsre_mend_eval.json`
- **Records**: 19,086
- **Description**: QA-format factual knowledge dataset based on zsRE, specifically the validation slice used by Mitchell et al. (MEND). Each record is a question-answer pair with rephrasing and locality information.
- **Key fields**:
  - `subject`: Entity being queried
  - `src`: Source question
  - `pred`: Model prediction (before editing)
  - `rephrase`: Rephrased question
  - `alt`: Alternative (counterfactual) answer
  - `answers`: List of correct answers
  - `loc`: Locality prompt (prefixed with "nq question:")
  - `loc_ans`: Locality answer

### 3. Multi-CounterFact (`multi_counterfact.json`)
- **Source**: MEMIT project (https://memit.baulab.info)
- **Download URL**: `https://memit.baulab.info/data/dsets/multi_counterfact.json`
- **Records**: 20,877
- **Description**: Extended version of CounterFact designed for evaluating batch/multi-edit methods like MEMIT. Same schema as CounterFact.

## Download Instructions

Data files are NOT committed to git due to size. Follow these instructions to download:

**Using curl (recommended):**
```bash
cd datasets/
curl -sL "https://rome.baulab.info/data/dsets/counterfact.json" -o counterfact.json
curl -sL "https://memit.baulab.info/data/dsets/zsre_mend_eval.json" -o zsre_mend_eval.json
curl -sL "https://memit.baulab.info/data/dsets/multi_counterfact.json" -o multi_counterfact.json
```

**Using Python:**
```python
import requests
urls = {
    "counterfact.json": "https://rome.baulab.info/data/dsets/counterfact.json",
    "zsre_mend_eval.json": "https://memit.baulab.info/data/dsets/zsre_mend_eval.json",
    "multi_counterfact.json": "https://memit.baulab.info/data/dsets/multi_counterfact.json",
}
for name, url in urls.items():
    print(f"Downloading {name}...")
    r = requests.get(url)
    with open(f"datasets/{name}", "wb") as f:
        f.write(r.content)
```

## Loading the Datasets

```python
import json

# Load CounterFact
with open("datasets/counterfact.json") as f:
    counterfact = json.load(f)
print(f"CounterFact: {len(counterfact)} records")

# Load zsRE
with open("datasets/zsre_mend_eval.json") as f:
    zsre = json.load(f)
print(f"zsRE: {len(zsre)} records")
```

## Usage in Cloned Repositories

The dataset loaders in the cloned repositories expect these files at specific paths:

| Repository | CounterFact Loader | zsRE Loader | Expected Data Dir |
|---|---|---|---|
| `code/rome/` | `dsets/counterfact.py` | N/A | `data/` (from `globals.yml`) |
| `code/AlphaEdit/` | `dsets/counterfact.py` | `dsets/zsre.py` | `data/` (from `globals.yml`) |
| `code/Model-Editing-Hurt/` | `easyeditor/dataset/counterfact.py` | `easyeditor/dataset/zsre.py` | Passed as `data_dir` argument |

To use with the ROME/AlphaEdit repos, either:
1. Symlink: `ln -s /workspaces/isolate-knowledge-updates-f3cd-claude/datasets/ code/rome/data/dsets`
2. Or copy: `cp datasets/*.json code/rome/data/`

## References

- **CounterFact**: Meng et al., "Locating and Editing Factual Associations in GPT" (NeurIPS 2022)
- **zsRE**: Levy et al., "Zero-Shot Relation Extraction via Reading Comprehension" (CoNLL 2017)
- **MEND**: Mitchell et al., "Fast Model Editing at Scale" (ICLR 2022)
- **MEMIT**: Meng et al., "Mass-Editing Memory in a Transformer" (ICLR 2023)
