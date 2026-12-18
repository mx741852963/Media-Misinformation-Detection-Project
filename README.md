# Hybrid Political Misinformation Classification System

Two-stage NLP pipeline for political domain gating and fake news detection using TF-IDF, base classifiers, stacking generalization, dynamic thresholds, and an interactive Reflex web lab[cite: 13, 14, 19, 25, 26, 27, 48, 66].

## Architecture
- **Stage 1 — Gatekeeper Filter:** Binary political-domain filter (`LogisticRegression` + `TF-IDF`, `saga` solver) trained on HuffPost News Category (~209,527 records) and WELFake (~72,134 records; ~63,121 cleaned rows in EDA) to isolate political text before classification[cite: 13, 20, 21, 50, 51, 62].
- **Stage 2 — Hybrid Stacking Classifier:**
  - **Level-0:** `LogisticRegression`, `LinearSVC`, and `MultinomialNB` on cleaned `full_text` TF-IDF representations (source/artifact leakage removed; ~75 terms purged)[cite: 24, 26, 38, 49, 51].
  - **Level-1 Meta-Classifier:** `LogisticRegression` (`saga`, L2) over `StandardScaler`-normalized base outputs ($z = -0.53 + 1.42 z_{\text{LR}} + 2.00 z_{\text{SVC}} + 0.38 z_{\text{NB}}$)[cite: 49, 50, 51].
- **Decision Thresholds:** Standard (`0.5000`), Youden's $J$ (`0.4159`), and `F1-Max` (`0.5366`; asymmetric cost evaluation `cost_fp=2, cost_fn=1` yields lowest total cost at 1,402)[cite: 57, 58].
- **Web Interface:** Interactive Reflex application with keyword impact breakdown, sensitivity/threshold controls, and out-of-domain gatekeeper rejection[cite: 66, 67, 68, 69].

## Results (Test Splits)
| Component | Accuracy | ROC-AUC | PR / AP | 95% Bootstrap CI | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Gatekeeper | 0.925 | 0.98 | 0.97 | [0.9227, 0.9273] | Test $n = 54{,}530$; Real/Unpolitical F1 0.938, Political F1 0.904[cite: 62, 64, 65] |
| Stacking Meta | 0.9252 | 0.98 | 0.97 | [0.9206, 0.9297] | Test $n = 12{,}625$; Class 0 F1 0.9318, Class 1 F1 0.9173[cite: 52, 53, 54, 55, 60] |

## Scope & Limitations
- **Language & Domain:** English political news only; non-political inputs (e.g., sports/health) are filtered out rather than scored[cite: 62, 66, 69, 71].
- **Temporal & Source Bias:** Historical datasets (including 2016 US election coverage) require periodic retraining and leak checks[cite: 30, 35, 62, 72].
- **Repository Note:** Large raw CSV/JSON datasets are not bundled; see the thesis PDF (`main.pdf`) for full methodology and figures[cite: 5, 20, 21].
