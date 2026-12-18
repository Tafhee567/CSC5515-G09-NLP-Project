# LLM-Based Student Feedback Sentiment Analysis for University Teaching Evaluation

**CSC5515 · Natural Language Processing · Group G09 · Project Type B**  
**Author:** Md Tafhimul Haque Sadi

## Overview

This research compares conventional supervised machine learning with zero-shot and few-shot instruction-tuned large language models (LLMs) for three-class sentiment classification of university teaching feedback. The central question is whether prompting improves recognition of textual sentiment when evaluation uses human annotations instead of labels inferred from numerical ratings.

The project evaluates three conventional classifiers and thirteen LLM configurations, with controlled demonstration counts, selection strategies and repeated seeds. It includes paired-reference evaluation, statistical testing, quantitative and qualitative error analysis, and reproducibility artifacts.

## Contents

- [Research questions and hypotheses](#research-questions-and-hypotheses)
- [Dataset and preparation](#dataset-and-preparation)
- [Experimental design](#experimental-design)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Reproduction instructions](#reproduction-instructions)
- [Privacy and limitations](#privacy-and-limitations)
- [References and resources](#references-and-resources)

## Research questions and hypotheses

- **RQ1:** How does zero-shot and few-shot LLM classification compare with TF-IDF logistic regression against human-annotated feedback?
- **RQ2:** How do demonstration count and selection strategy affect sentiment classification?
- **RQ3:** How do performance estimates change when rating-derived labels replace human reference labels?

The predefined directional hypotheses use Qwen2.5-7B-Instruct:

- **H1:** Six-shot similarity-based prompting achieves higher macro-F1 than zero-shot prompting (L09 versus L01).
- **H2:** Six-shot similarity-based prompting achieves higher macro-F1 than six-shot random prompting (L09 versus L03).

## Dataset and preparation

**AIUB Teacher Feedback Dataset**, Bhowmik et al. (2023), collected at American International University-Bangladesh.

- Official dataset: [Mendeley Data, version 1](https://data.mendeley.com/datasets/b2yhc95rnx/1)
- DOI: [10.17632/b2yhc95rnx.1](https://doi.org/10.17632/b2yhc95rnx.1)
- Recorded dataset license: [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/)
- Input: student feedback text only.
- Classes: positive, negative and neutral.

The preparation workflow includes Unicode NFKC normalization, whitespace normalization, removal of empty comments, case-insensitive deduplication, rating-label conflict resolution, privacy screening and redaction, partitioning and additional canonical-text overlap controls. Human annotations are the primary evaluation reference; rating-derived labels are used for conventional training and paired evaluation.

| Preparation stage | Records |
|---|---:|
| Original dataset | 2,007,747 |
| After empty-comment removal | 2,007,744 |
| Unique comments before privacy-related consolidation | 380,997 |
| Unique comments after consolidation | 379,318 |
| Historical training partition | 265,522 |
| Historical validation partition | 56,898 |
| Historical test partition | 56,898 |

Historical partitioning used a 70:15:15 allocation and seed 42. Final resources incorporate annotation reservations, label eligibility and overlap filtering.

| Final resource | Positive | Negative | Neutral | Total |
|---|---:|---:|---:|---:|
| Rating-derived training | 202,369 | 30,760 | 16,234 | 249,363 |
| Preliminary validation | 44,087 | 6,693 | 3,527 | 54,307 |
| Full rating test | 46,121 | 6,670 | 3,652 | 56,443 |
| Human demonstration pool | 30 | 30 | 30 | 90 |
| Human validation | 30 | 29 | 30 | 89 |
| Natural human test | 217 | 42 | 41 | 300 |
| Minority-enriched human test | 28 | 78 | 44 | 150 |
| Combined human test (subtotal) | 245 | 120 | 85 | 450 |

The combined test set is deliberately enriched and should not be interpreted as a naturally representative sentiment distribution. Paired rating evaluation uses the same 450 comments and predictions.

## Experimental design

### Conventional baselines

| ID | Classifier |
|---|---|
| B01 | Majority-class classifier |
| B02 | Word TF-IDF with class-weighted logistic regression |
| B03 | Word and character TF-IDF with class-weighted logistic regression |

### LLMs and retrieval

| Component | Model / configuration |
|---|---|
| Primary LLM | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), 4-bit NF4 |
| Secondary LLM | [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), FP16 |
| Semantic retrieval | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Demonstration seeds | 42, 123, 2026 |
| Maximum generated tokens | 16 |

Recorded model revisions: [7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) and [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306). Pin these revisions for historical reproduction; the original inference notebook resolves model revisions dynamically.

Random selection samples from the human-labelled demonstration pool; class-balanced selection distributes demonstrations across the three classes; similarity-based selection retrieves relevant examples using sentence embeddings. The LLMs perform inference without task-specific fine-tuning.

| ID | Model | Strategy | Shots |
|---|---|---|---:|
| L01 | 7B | Zero-shot | 0 |
| L02 | 7B | Random | 3 |
| L03 | 7B | Random | 6 |
| L04 | 7B | Random | 9 |
| L05 | 7B | Class-balanced | 3 |
| L06 | 7B | Class-balanced | 6 |
| L07 | 7B | Class-balanced | 9 |
| L08 | 7B | Similarity | 3 |
| L09 | 7B | Similarity | 6 |
| L10 | 7B | Similarity | 9 |
| L11 | 1.5B | Zero-shot | 0 |
| L12 | 1.5B | Random | 6 |
| L13 | 1.5B | Similarity | 6 |

Configurations are selected using validation performance before held-out testing. B02 and L04 are the primary selected classifiers. Evaluation includes accuracy, macro-precision, macro-recall, macro-F1, class-specific scores, invalid output rates and paired stratified bootstrap analysis (2,000 resamples, 95% confidence intervals, Holm correction, alpha = 0.05).

## Results

### Combined human-annotated test set

| Configuration | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| B01 | 54.44 | 23.50 |
| B02 (validation-selected baseline) | 81.33 | 76.52 |
| B03 | 80.67 | 75.85 |
| L01 | 82.67 | 76.15 |
| L02 | 83.33 | 78.08 |
| L03 | 84.15 | 79.39 |
| L04 (validation-selected LLM) | 83.93 | 79.06 |
| L05 | 83.63 | 78.16 |
| L06 | 84.37 | 79.46 |
| L07 | 83.93 | 79.14 |
| L08 | 84.89 | 79.31 |
| L09 | 84.44 | 79.70 |
| L10 | 84.89 | 80.65 |
| L11 | 79.33 | 65.58 |
| L12 | 82.00 | 76.59 |
| L13 (exploratory test-best) | 85.78 | 81.08 |

Random and class-balanced results are averaged across three seeds. L13 is not substituted for the validation-selected L04 in the primary comparison.

### Statistical findings

| Comparison | Macro-F1 difference (pp) | 95% CI (pp) | Holm-adjusted p |
|---|---:|---|---:|
| L04 vs B02 | +2.54 | [-2.71, 7.67] | 0.6807 |
| L01 vs B02 | -0.37 | [-6.15, 5.17] | 0.9050 |
| L13 vs B02 | +4.56 | [-0.63, 9.86] | 0.2489 |
| H1: L09 vs L01 | +3.55 | [-0.17, 7.14] | 0.0540 |
| H2: L09 vs L03 | +0.31 | [-2.09, 2.60] | 0.4098 |

Neither directional hypothesis was statistically supported after Holm correction. The observed improvements do not establish statistically significant superiority or equivalence. The model-size comparison is confounded by numerical precision and quantization.

### Reference agreement and error analysis

Human and rating-derived labels agree on 318 of 450 comments (70.67%): 78.67% on the natural subset and 54.67% on the enriched subset. Neutral sentiment is particularly difficult. L04 improves negative-class F1 from 77.97% to 84.82% relative to B02. Of 93 unique L04 misclassified comments, 52 are persistent across all three seeds and 41 are seed-sensitive. A qualitative review of 50 errors identifies implicit and mixed sentiment as the two most frequent categories (12 each), followed by neutral–evaluative ambiguity (8) and linguistic complexity (7). These are reviewer interpretations, not experimentally established causal mechanisms.

## Repository structure

The following relative links assume the notebooks retain their current filenames in the repository root. Review and sanitize notebook outputs before publishing.

| Notebook | Purpose |
|---|---|
| [01 — Data preparation and annotation](01-data-preparation-and-annotation.ipynb) | Dataset processing, privacy checks, annotation and partitioning |
| [02 — Conventional baseline](02-conventional-baseline.ipynb) | TF-IDF, logistic regression, validation and test evaluation |
| [03 — LLM experiments](03-llm-code-for-nlp-project.ipynb) | Prompting, retrieval, inference, ablations and statistical tests |
| [04 — Final results](04-final-result-notebook-for-nlp-project.ipynb) | Integrated tables, figures, error analysis and final export |

### Artifact inventory

The following are archive names used by the project, not promises of public download availability.

| Archive | Purpose / access |
|---|---|
| `Dataset preparation and Annotation.zip` | Prepared data and annotation resources; restricted, exceeds GitHub standard file limit |
| `CSC5515_G09_Conventional_Baseline_Artifacts.zip` | Baseline models, configurations and results; inspect before sharing |
| `CSC5515_G09_LLM_Aggregate_Results.zip` | Aggregate LLM results, software versions and statistical outputs; privacy review required |
| `CSC5515_G09_LLM_Full_Restricted_Artifacts.zip` | Comment-level predictions, prompts and checkpoints; restricted |
| `CSC5515_G09_Final_Report_Artifacts.zip` | Report tables, figures and documentation; privacy review required |
| `CSC5515_G09_Restricted_Reproducibility_Artifacts.zip` | Restricted reproduction resources |

The final notebook exports an artifact index, configuration records, environment records, limitations and AI-use disclosure. Consult these alongside the notebooks. Preserve the original archive manifests and SHA-256 checksums.

## Reproduction instructions

### Environment

The original experiments use [Kaggle Notebooks](https://www.kaggle.com/code), Python, Jupyter and CUDA-enabled GPUs for LLM inference. The original secondary-model code explicitly uses `cuda:1`; use a compatible two-GPU environment or adapt and document device placement. Install stage-specific dependencies from the archived requirements rather than assuming a single environment reproduces every stage.

| Package | Recorded version |
|---|---|
| NumPy | 2.1.3 |
| pandas | 2.3.3 |
| SciPy | 1.16.3 |
| scikit-learn | 1.6.1 |
| Matplotlib | 3.10.0 |
| spaCy | 3.8.16 |
| joblib | 1.6.0 |
| PyTorch | 2.11.0+cu130 |
| Transformers | 5.20.2 |
| Accelerate | 1.15.0 |
| bitsandbytes | 0.51.0 |
| Sentence Transformers | 5.7.0 |

These are recorded historical versions, not a newly tested installation matrix. Consult the original requirements and [PyTorch installation instructions](https://pytorch.org/get-started/locally/) for the appropriate CUDA build. The privacy workflow uses spaCy's English model `en_core_web_sm`.

### Full experimental workflow

1. Obtain the official dataset and authorization for processing and accessing the preserved annotation resources.
2. Extract authorized archives outside the public repository. Configure input and output paths in the notebooks; the original paths use `/kaggle/input` and `/kaggle/working`.
3. Run Notebook 01 or restore its verified historical preparation artifacts. Human annotation and adjudication require preserved human decisions; they cannot be regenerated by code alone.
4. Run Notebook 02 (Cells 01–08) using the prepared dataset package.
5. Run Notebook 03 using the same prepared resources, recorded model revisions, prompts and seeds. Preserve the exported results.
6. Run Notebook 04 (Cells 01–10) using the dataset, baseline and full restricted LLM packages.

### Reproduce the report without retraining

Notebook 04 consumes preserved predictions and source packages. Configure its Cell 01 paths to the extracted `CSC5515_G09_Dataset_Package`, `CSC5515_G09_Baseline_Package` and `CSC5515_G09_LLM_Full_Restricted_Artifacts` resources. Use the recorded report environment requirements. On Kaggle, run all cells; locally, adapt the Kaggle-specific paths, including the export path in Cell 10, then execute:

```bash
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output reproduced_report.ipynb 04-final-result-notebook-for-nlp-project.ipynb
```

Here `requirements.txt` refers to the extracted report requirements, not a file assumed to exist at the repository root. Full historical raw-to-processed reconstruction has not been independently rerun. Report reproduction and full experimental reproduction are distinct tasks.

### Integrity checks

On Git Bash, verify an archive with its corresponding checksum file from the same directory:

```bash
sha256sum -c CSC5515_G09_Conventional_Baseline_Artifacts.zip.sha256
```

Check the archived artifact manifests and compare regenerated metrics against saved results. GPU software and model revisions may affect exact reproducibility.

## Privacy and limitations

Student feedback may contain personal information. Do not publish raw or processed comments, annotation records, comment-level predictions, restricted archives, credentials or unscreened notebook outputs. Private repositories still require appropriate authorization. The original dataset license does not automatically authorize redistribution of every derived research artifact. No separate code license is asserted here; consult the author before reuse.

The study uses one university dataset, a limited human test set, two LLM variants and three demonstration-selection seeds. The enriched test distribution is not representative of natural prevalence. Public dataset availability creates possible pretraining contamination. The qualitative review was AI-assisted and not independently adjudicated. Automated sentiment analysis should support aggregate feedback analysis and human review, not serve as the sole basis for individual faculty evaluation.


### Software documentation

[Python](https://docs.python.org/3/) · [Jupyter](https://docs.jupyter.org/) · [scikit-learn](https://scikit-learn.org/stable/) · [PyTorch](https://pytorch.org/docs/stable/) · [Transformers](https://huggingface.co/docs/transformers/) · [Sentence Transformers](https://www.sbert.net/) · [bitsandbytes](https://huggingface.co/docs/bitsandbytes/) · [spaCy](https://spacy.io/usage) · [pandas](https://pandas.pydata.org/docs/) · [Matplotlib](https://matplotlib.org/stable/)

## Acknowledgments

The project was developed for CSC5515, Group G09. Credit is due to the original AIUB Teacher Feedback Dataset authors, the human annotators and the developers of the open-weight models and software used in the experiments. Consult the submitted report and AI-use disclosure for the complete academic record.
