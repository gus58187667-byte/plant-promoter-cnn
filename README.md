# Plant promoter activity across two assays

**Parrot DL · BIO team** &nbsp; / &nbsp; PyTorch · Regression · Plant genomics

Can a single convolutional network predict promoter activity in both tobacco leaves and maize protoplasts? We compared five ways to represent the assay context in a model trained on 170-base DNA sequences.

**The model with assay identity at the input had the highest test R² in this five-model comparison.** It explained about 69% of the observed variation in tobacco leaves and 68% in maize protoplasts. A separate transfer experiment showed why the distinction between the two assays matters.

![Test R² by model. Input conditioning scored 0.692 in tobacco leaves and 0.675 in maize protoplasts.](figures/assay-comparison.svg)

## What the models learned

We used the enrichment measurements from Jores et al. (2021), [*Synthetic promoter designs enabled by a comprehensive analysis of plant core promoters*](https://github.com/tobjores/Synthetic-Promoter-Designs-Enabled-by-a-Comprehensive-Analysis-of-Plant-Core-Promoters/tree/ace4ead59de364922fccdecd331554ccf0ac522b/CNN). The CNN predicts a continuous activity score. We tested whether supplying the assay label early, supplying it after feature extraction, or using separate output heads changed prediction quality. Two further variants represented assay context through an absolute deviation from a reference GC fraction.

| Model | Tobacco leaf R² | Maize protoplast R² |
|---|---:|---:|
| `2a_onehot_input` | 0.6922 | 0.6755 |
| `2b_onehot_dense` | 0.6882 | 0.6425 |
| `2c_heads` | 0.6757 | 0.6501 |
| `3a_gcdev_input` | 0.6584 | 0.6307 |
| `3b_gcdev_dense` | 0.6353 | 0.5956 |

[Full metrics](results/six_model_results/six_model_comparison.csv) include RMSE, Pearson correlation and Spearman correlation. The historical output filename contains “six” although the table contains five models.

### How well did the models transfer?

The sequence-only model trained on tobacco leaves reached R² = 0.666 on held-out tobacco examples and −0.784 on maize. On maize, predicting the test-set mean would have given a smaller squared error. This experiment tests transfer to an unseen assay. The five models above saw both assays in training. [Transfer results](results/transfer/transfer_comparison.csv)

### Does the direction of GC deviation matter?

In a separate comparison, signed deviation scored higher than absolute deviation at both reference settings in both assays. These comparisons share a test set with the earlier experiments. We treat small differences as exploratory because we have no estimates of variation across random seeds.

| GC variant | Tobacco leaf R² | Maize protoplast R² |
|---|---:|---:|
| `3a_original_abs` | 0.6872 | 0.6477 |
| `3a_original_signed` | 0.7001 | 0.6812 |
| `3a_genome_abs` | 0.6812 | 0.6499 |
| `3a_genome_signed` | 0.6956 | 0.6745 |

[GC comparison](results/gc_ablation/test_comparison.csv) · [Validation scores](results/gc_ablation/validation_comparison.csv) · [2a tuning](results/tuning/tuning_test_comparison.csv) · [3a tuning](results/tuning_3a/tuning_test_comparison.csv)

## Evaluation design

The main comparison pools the original train and test files, averages replicate measurements within each sequence–assay pair and groups identical sequences before splitting. This creates a new evaluation split, so direct comparisons with published benchmark scores would be misleading.

| Partition | Unique sequences | Tobacco observations | Maize observations |
|---|---:|---:|---:|
| Training | 61,382 | 57,719 | 60,646 |
| Validation | 7,673 | 7,187 | 7,583 |
| Test | 7,673 | 7,252 | 7,579 |

We checked all three pairs of archived partitions and found zero identical sequences in common. Related sequences can still occur in different partitions. Species, tissue and assay system vary together, so the results cannot isolate the effect of species alone.

## Repository guide

The scripts remain at the repository root to preserve their relative paths. [Archived results](results/) are separate from files written during a new run.

| Script | Purpose |
|---|---|
| [compare_all_models.py](compare_all_models.py) | Main five-model comparison and grouped splits |
| [run_final_experiments.py](run_final_experiments.py) | Transfer and 2a validation experiments |
| [tune_3a_gcdev.py](tune_3a_gcdev.py) | 3a validation experiments |
| [compare_3a_gc_variants.py](compare_3a_gc_variants.py) | GC reference and sign comparison |
| [compare_host_models.py](compare_host_models.py) and [compare_host_models_m3.py](compare_host_models_m3.py) | Earlier M1–M3 comparisons |
| [analyze_gc.py](analyze_gc.py) | Exploratory analysis of the earlier training split |

## Reproducing the analysis

The recorded environment used Windows, Python 3.11.9 and PyTorch 2.11.0+cu128. [requirements.txt](requirements.txt) lists the observed direct dependencies. Install a compatible PyTorch build for your platform. A fresh installation and full retraining have not been verified for this archive.

1. Create a Python 3.11 virtual environment and install the packages with `python -m pip install -r requirements.txt`.
2. Place one copy of the four input tables from the [authors’ CNN directory](https://github.com/tobjores/Synthetic-Promoter-Designs-Enabled-by-a-Comprehensive-Analysis-of-Plant-Core-Promoters/tree/ace4ead59de364922fccdecd331554ccf0ac522b/CNN) under `data/`. The filenames are `CNN_train_leaf.tsv`, `CNN_test_leaf.tsv`, `CNN_train_proto.tsv` and `CNN_test_proto.tsv`.
3. Run `python compare_all_models.py` from the repository root. It creates the train, validation and test CSV files under `six_model_results/`. The next three scripts in the table read those splits.
4. Run each follow-up script independently with Python. They write to `final_experiment_results/`. For the optional early analysis, run `compare_host_models.py` before `analyze_gc.py`, which reads `compare_results/train_split.csv`.

## Credits and scope

This repository presents a Parrot DL BIO team project. The team compared model architectures, evaluated cross-assay transfer and analyzed GC features. The original measurements and source repository belong to Jores and colleagues. This archive contains project scripts and aggregate results. It excludes raw data, model weights and per-sequence predictions.
