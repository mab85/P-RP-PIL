# P-RP-PIL

Code for the paper:

> **P-RP-PIL: A Novel Patch-Based Random Projection Pseudo-Inverse
> Learning Framework for Automated Retinal Disease Detection in
> Fundus Images**  
> Mohammed A. B. Mahmoud, Arab Open University, Riyadh, KSA.

This repository reproduces every table (I–VII) and figure (1–7) in the main text, and provides full reproduction scripts for all supplementary tables (S1–S9) and figures (S1–S8). 

---

## 1. Install

```bash
pip install -r requirements.txt
```

## 2. Download the datasets

Place both datasets under `data/`:

```text
data/
|-- Normal/
|-- Papilledema/
|-- Pseudopapapilledema/
`-- Diagnosis of Diabetic Retinopathy/
    |-- train/{DR,No_DR}/
    |-- valid/{DR,No_DR}/
    `-- test/{DR,No_DR}/
```

- Papilledema: https://github.com/openmedlab/Awesome-Medical-Dataset/blob/main/resources/Papilledema.md
- DR: https://www.kaggle.com/datasets/pkdarabi/diagnosis-of-diabetic-retinopathy

---

## 3. Reproduce all Papilledema results

**Step 3a: Model Selection (Validation Set Only)**
To strictly comply with the validation-first protocol (avoiding test-set leakage), run the sweeps on the validation split.
```bash
cd pap
python patch_sweep.py --dataset papilledema --eval-split val
python L_sweep.py --eval-split val
python ablation.py --dataset papilledema --eval-split val
```

**Step 3b: Final Test Evaluation & Main Manuscript Artifacts**
Once the production config is frozen, run the single test evaluation to generate all main tables and figures.
```bash
python per_class.py              # Tables I, II + Figures 2, 3
python mimic_differentiation.py  # Section IV.A binary mimic analysis
python complexity.py             # Table VII
python multi_seed.py             # Table VI (Pap) + Supplementary Table S2
```

**Step 3c: Supplementary Experiments & Figures**
Generate the remaining supplementary tables, statistical tests, and figures.
```bash
python multi_seed_baselines.py --dataset papilledema  # Supplementary Table S8 (Paired t-test)
python failure_case_attention.py --dataset papilledema # Figure 6 (Failure Case Grid)
python roc_pr.py --dataset papilledema                # Supplementary Figures S1, S2
python robustness.py             # Supplementary Table S3
python visualizations.py         # Figure 7 + Supplementary Figures S5, S7
python latency.py                # Inference latency
```

## 4. Reproduce all DR results

**Step 4a: Model Selection (Validation Set Only)**
```bash
cd dr
python patch_sweep.py --dataset dr --eval-split val
python L_sweep.py --dataset dr --eval-split val
python ablation.py --dataset dr --eval-split val
```

**Step 4b: Final Test Evaluation & Main Manuscript Artifacts**
```bash
python per_class.py              # Tables III, IV + Figures 4, 5
python complexity.py             # Table X
python multi_seed.py             # Supplementary Table S7
```

**Step 4c: Supplementary Experiments & Figures**
```bash
python multi_seed_baselines.py --dataset dr           # Supplementary Table S9 (Paired t-test)
python failure_case_attention.py --dataset dr         # Figure 6 (Failure Case Grid)
python roc_pr.py --dataset dr                         # Supplementary Figures S3, S4
python robustness.py             # Supplementary Table S3
python visualizations.py         # Supplementary Figures S6, S8
python latency.py                # Inference latency
```

---

## 5. Complete artifact map

### Main Text Tables & Figures (inside the 14-page PDF)

| Paper artifact | Script | Command / Output file |
|---|---|---|
| Table I - Pap main comparison | `pap/per_class.py` | `cd pap && python per_class.py` |
| Table II - Pap per-class | `pap/per_class.py` | `cd pap && python per_class.py` |
| Table III - DR main comparison | `dr/per_class.py` | `cd dr && python per_class.py` |
| Table IV - DR per-class | `dr/per_class.py` | `cd dr && python per_class.py` |
| Table V - Pap ablation | `pap/ablation.py` | `cd pap && python ablation.py --dataset papilledema --eval-split val` |
| Table VI - Pap extended metrics | `pap/multi_seed.py` | `cd pap && python multi_seed.py --dataset papilledema` |
| Table VII - Pap complexity | `pap/complexity.py` | `cd pap && python complexity.py --dataset papilledema` |
| Table X - DR complexity | `dr/complexity.py` | `cd dr && python complexity.py --dataset dr` |
| Figure 1 - Architecture schematic | Provided in repo | `document(1).png` |
| Figure 2 - Pap per-class comparison | `pap/per_class.py` | `papilledema_per_class_performance.png` |
| Figure 3 - Pap confusion matrices | `pap/per_class.py` | `visualization_output/comparison_confusion_matrices.png` |
| Figure 4 - DR per-class comparison | `dr/per_class.py` | `per_class_performance_visualization.png` |
| Figure 5 - DR confusion matrices | `dr/per_class.py` | `comparison_confusion_matrices_dr.png` |
| Figure 6 - Success/Failure Attention Grid | `failure_case_attention.py` + `visualizations.py` | `Figure_S11_Failure_Case_Attention_Pap.png`, `attention_heatmap_figure10.png`, etc. |
| Figure 7 - Pipeline schematic | `pap/visualizations.py` | `visualization_output/model_architecture.png` |

### Supplementary Tables & Figures (compiled in `supplementary/supplementary_material.pdf`)

| Paper artifact | Script | Output file |
|---|---|---|
| Supp. Table S1 - L sweep | `pap/L_sweep.py` + `dr/L_sweep.py` | `Table_S1_L_sweep.csv` |
| Supp. Table S2 - Multi-seed | `pap/multi_seed.py` + `dr/multi_seed.py` | `multi_seed_summary_*.csv` |
| Supp. Table S3 - Robustness | `pap/robustness.py` + `dr/robustness.py` | `robustness_*.csv` |
| Supp. Table S4 - Pap patch sweep | `pap/patch_sweep.py` | `Table_S4_Pap_Sweep.csv` |
| Supp. Table S5 - DR patch sweep | `dr/patch_sweep.py` | `Table_S5_DR_Sweep.csv` |
| Supp. Table S6 - DR ablation | `dr/ablation.py` | `Table_S6_DR_Ablation.csv` |
| Supp. Table S7 - DR extended metrics | `dr/multi_seed.py` | `multi_seed_summary_dr.csv` |
| Supp. Table S8 - Pap paired t-test | `pap/multi_seed_baselines.py` | `Table_S8_papilledema_multi_seed_baselines.csv` |
| Supp. Table S9 - DR paired t-test | `dr/multi_seed_baselines.py` | `Table_S8_dr_multi_seed_baselines.csv` |
| Supp. Fig S1 - Pap precision-recall | `pap/roc_pr.py` | `precision_recall_curve1.png` |
| Supp. Fig S2 - Pap ROC | `pap/roc_pr.py` | `roc_curve1.png` |
| Supp. Fig S3 - DR precision-recall | `dr/roc_pr.py` | `precision_recall_curve.png` |
| Supp. Fig S4 - DR ROC | `dr/roc_pr.py` | `roc_curve.png` |
| Supp. Fig S5 - Pap training insights | `pap/visualizations.py` | `training_insights.png` |
| Supp. Fig S6 - DR training insights | `dr/visualizations.py` | `training_insights_dr.png` |
| Supp. Fig S7 - Pap component importance | `pap/feature_importance.py` (or `visualizations.py`) | `feature_importance.png` |
| Supp. Fig S8 - DR component importance | `dr/feature_importance.py` (or `visualizations.py`) | `feature_importance_dr.png` |



---

## 6. Folder structure

```text
p-rp-pil/
|-- README.md
|-- requirements.txt
|-- data/                     <- download datasets here (gitignored)
|   |-- Normal/
|   |-- Papilledema/
|   |-- Pseudopapapilledema/
|   `-- Diagnosis of Diabetic Retinopathy/
|       |-- train/{DR,No_DR}/
|       |-- valid/{DR,No_DR}/
|       `-- test/{DR,No_DR}/
|-- pap/                      <- Papilledema pipeline
|   |-- data_loader.py        <- Papilledema loader
|   |-- prp_pil.py            <- P-RP-PIL model 
|   |-- per_class.py          <- Single source of truth for Tables I, II + Figs 2, 3
|   |-- mimic_differentiation.py
|   |-- ablation.py
|   |-- L_sweep.py
|   |-- multi_seed.py
|   |-- multi_seed_baselines.py <- New: Paired t-test on DL baselines
|   |-- failure_case_attention.py <- New: Generates Figure 6 failure cases
|   |-- complexity.py
|   |-- robustness.py
|   |-- patch_sweep.py
|   |-- roc_pr.py
|   |-- visualizations.py     <- Generates Fig 7 (Architecture) + Supp Figs
|   |-- latency.py
|   `-- feature_importance.py <- Generates Supp Fig S7
|-- dr/                       <- DR pipeline
|   |-- data_loader.py        <- DR loader
|   |-- prp_pil.py            <- P-RP-PIL model 
|   |-- per_class.py          <- Single source of truth for Tables III, IV + Figs 4, 5
|   |-- ablation.py
|   |-- L_sweep.py
|   |-- multi_seed.py
|   |-- multi_seed_baselines.py <- New: Paired t-test on DL baselines
|   |-- failure_case_attention.py <- New: Generates Figure 6 failure cases
|   |-- complexity.py
|   |-- robustness.py
|   |-- patch_sweep.py
|   |-- roc_pr.py
|   |-- visualizations.py     
|   |-- latency.py
|   `-- feature_importance.py <- Generates Supp Fig S8
`-- supplementary/            <- Supplementary Material
    |-- supplementary_material.pdf
```

