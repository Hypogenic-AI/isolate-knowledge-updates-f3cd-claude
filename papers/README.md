# Downloaded Papers

## Core Model Editing Papers

1. **Locating and Editing Factual Associations in GPT (ROME)**
   - File: `2202.05262_ROME_locating_editing_factual_associations.pdf`
   - Authors: Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov
   - Year: 2022 (NeurIPS 2022)
   - arXiv: 2202.05262
   - Why relevant: Foundational paper for model editing. Introduces Causal Tracing and ROME method.

2. **Mass-Editing Memory in a Transformer (MEMIT)**
   - File: `2210.07229_MEMIT_mass_editing_memory.pdf`
   - Authors: Kevin Meng, Arnab Sen Sharma, Alex Andonian, Yonatan Belinkov, David Bau
   - Year: 2022 (ICLR 2023)
   - arXiv: 2210.07229
   - Why relevant: Scales ROME to thousands of simultaneous edits via multi-layer updates.

3. **AlphaEdit: Null-Space Constrained Knowledge Editing**
   - File: `2410.02355_AlphaEdit_null_space.pdf`
   - Authors: Junfeng Fang, Houcheng Jiang, Kun Wang, et al.
   - Year: 2024 (ICLR 2025)
   - arXiv: 2410.02355
   - Why relevant: Projects perturbations onto null space of preserved knowledge. Best approach for minimizing side effects.

4. **Model Editing Harms General Abilities of LLMs**
   - File: `2401.04700_editing_harms_general_abilities.pdf`
   - Authors: Jia-Chen Gu, Hao-Xiang Xu, et al.
   - Year: 2024
   - arXiv: 2401.04700
   - Why relevant: Demonstrates that editing degrades general LLM abilities. Critical for evaluating side effects.

5. **Does Localization Inform Editing?**
   - File: `2301.04213_localization_inform_editing.pdf`
   - Authors: Peter Hase, Mohit Bansal, Been Kim, Asma Ghandeharioun
   - Year: 2023 (NeurIPS 2023)
   - arXiv: 2301.04213
   - Why relevant: Shows localization doesn't predict editing success; fundamental for understanding mechanisms.

## Baseline and Alternative Methods

6. **Fast Model Editing at Scale (MEND)**
   - File: `2110.11309_MEND_fast_model_editing.pdf`
   - Authors: Eric Mitchell, Charles Lin, et al.
   - Year: 2021
   - arXiv: 2110.11309
   - Why relevant: Meta-learning baseline method for model editing.

7. **Memory-Based Model Editing at Scale (SERAC)**
   - File: `2206.06520_SERAC_memory_based_editing.pdf`
   - Authors: Eric Mitchell, Charles Lin, et al.
   - Year: 2022
   - arXiv: 2206.06520
   - Why relevant: Parameter-preserving approach (external memory routing).

8. **Modifying Memories in Transformer Models**
   - File: `2012.00363_modifying_memories_transformers.pdf`
   - Authors: Chen Zhu et al.
   - Year: 2020
   - arXiv: 2012.00363
   - Why relevant: Early work on constrained fine-tuning for model editing (FT+L baseline).

9. **GRACE: Lifelong Model Editing**
   - File: `2211.11031_GRACE_lifelong_editing.pdf`
   - Authors: Thomas Hartvigsen et al.
   - Year: 2022
   - arXiv: 2211.11031
   - Why relevant: Codebook-based approach for continuous model editing.

10. **Transformer-Patcher: One Mistake worth One Neuron**
    - File: `2301.09785_transformer_patcher.pdf`
    - Authors: Zeyu Huang et al.
    - Year: 2023
    - arXiv: 2301.09785
    - Why relevant: Neuron-level patching for model corrections.

## Surveys and Analysis Papers

11. **Editing Large Language Models: Problems, Methods, and Opportunities**
    - File: `2305.13172_editing_LLMs_survey.pdf`
    - Authors: Yunzhi Yao, Peng Wang, et al.
    - Year: 2023
    - arXiv: 2305.13172
    - Why relevant: Comprehensive survey of model editing field.

12. **Knowledge Editing for LLMs: A Survey**
    - File: `2310.16218_knowledge_editing_survey.pdf`
    - Authors: Song Wang et al.
    - Year: 2023
    - arXiv: 2310.16218
    - Why relevant: Another comprehensive survey with different taxonomy.

13. **A Comprehensive Study of Knowledge Editing for LLMs**
    - File: `2401.01286_comprehensive_KE_study.pdf`
    - Authors: Ningyu Zhang et al.
    - Year: 2024
    - arXiv: 2401.01286
    - Why relevant: Comprehensive empirical study of editing methods.

14. **Evaluating the Ripple Effects of Knowledge Editing**
    - File: `2307.12976_ripple_effects_knowledge_editing.pdf`
    - Authors: Roi Cohen et al.
    - Year: 2023
    - arXiv: 2307.12976
    - Why relevant: Shows editing one fact implies many related facts should change.

## Additional Relevant Papers

15. **Can We Edit Factual Knowledge by In-Context Learning? (IKE)**
    - File: `2305.14795_IKE_in_context_editing.pdf`
    - Authors: Ce Zheng, Lei Li, et al.
    - Year: 2023
    - arXiv: 2305.14795
    - Why relevant: In-context approach to knowledge editing (no weight changes).

16. **MQuAKE: Assessing Knowledge Editing via Multi-Hop Questions**
    - File: `2305.14332_MQuAKE_multihop.pdf`
    - Authors: Zexuan Zhong et al.
    - Year: 2023
    - arXiv: 2305.14332
    - Why relevant: Tests whether edited knowledge propagates through multi-hop reasoning.

17. **Knowledge Neurons in Pretrained Transformers**
    - File: `2104.08696_knowledge_neurons.pdf`
    - Authors: Damai Dai, Li Dong, et al.
    - Year: 2021
    - arXiv: 2104.08696
    - Why relevant: Identifies knowledge neurons; predecessor to ROME.

18. **EasyEdit: An Easy-to-use Knowledge Editing Framework**
    - File: `2308.07269_EasyEdit_framework.pdf`
    - Authors: Peng Wang et al.
    - Year: 2023
    - arXiv: 2308.07269
    - Why relevant: Unified framework implementing multiple editing methods.

19. **Can Sensitive Information Be Deleted From LLMs?**
    - File: `2309.17410_sensitive_info_deletion.pdf`
    - Authors: Vaidehi Patil et al.
    - Year: 2023
    - arXiv: 2309.17410
    - Why relevant: Knowledge deletion as a variant of editing.

20. **Detoxifying LLMs via Knowledge Editing**
    - File: `2403.14472_detoxifying_via_editing.pdf`
    - Authors: Mengru Wang et al.
    - Year: 2024
    - arXiv: 2403.14472
    - Why relevant: Application of editing to model safety.
