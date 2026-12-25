# Automated Legal Contract Clause Classification on LEDGAR

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![HuggingFace](https://img.shields.io/badge/Dataset-LexGLUE%20%2F%20LEDGAR-yellow.svg)](https://huggingface.co/datasets/coastalcph/lex_glue)
[![Transformers](https://img.shields.io/badge/Transformers-BERT%20%7C%20Legal--BERT-orange.svg)](https://huggingface.co/nlpaueb/legal-bert-base-uncased)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A comprehensive comparative study of **100-class legal contract provision classification** on the **LEDGAR** benchmark (from LexGLUE), spanning exploratory data analysis, text representation trade-offs, class-imbalance mitigation, classical ML baselines, recurrent neural networks (unidirectional & bidirectional), and fine-tuned domain-specific Transformers (**Legal-BERT** vs. **BERT**).

> 📄 **Full Technical Report:** [Automated Legal Contract Clause Classification on LEDGAR.pdf](report/Automated%20Legal%20Contract%20Clause%20Classification%20on%20LEDGAR.pdf)  
> 📓 **Experiment Notebook:** [Automated Legal Contract Clause Classification on LEDGAR.ipynb](notebooks/Automated%20Legal%20Contract%20Clause%20Classification%20on%20LEDGAR.ipynb)

---

## Key Highlights

- **100-Class Extreme Imbalance:** Analyzed the full 80,000-clause LEDGAR corpus (`Governing Laws`: 4,243 vs. `Books`: 25 — a **169.7:1** imbalance ratio) and constructed a stratified **19,999-clause** working benchmark (`15,999` train / `2,000` validation / `2,000` test) preserving all 100 provision types.
- **Broad Model Benchmarking:** Evaluated 7 model families across 3 representation paradigms (sparse TF-IDF, static GloVe / custom Word2Vec embeddings, and contextual WordPiece subwords).
- **Legal-BERT Leads Overall:** `nlpaueb/legal-bert-base-uncased` achieved the highest held-out test accuracy (**0.8445**) and weighted F1 (**0.8378**), outperforming general-domain `bert-base-uncased` across all hyperparameter configurations.
- **Strong Linear Baseline:** Class-weighted TF-IDF Logistic Regression achieved **0.7581** test macro F1 and **0.8305** accuracy, demonstrating that distinctive legal keywords remain highly informative even against deep neural models.

---

## Model Comparison & Results

All models were evaluated on the identical held-out **Test Set (`n = 2,000`)** across all 100 classes.

<p align="center">
  <img src="assets/model_comparison.png" alt="Test Macro F1 Comparison Across All Models" width="750"/>
</p>

| Model Family | Best Configuration | Val Acc | Val W-F1 | Val M-F1 | Test Acc | Test W-F1 | Test M-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Legal-BERT** | `nlpaueb/legal-bert-base-uncased` (Run A: 10 ep, lr 3e-5) | **0.8500** | **0.8443** | **0.7651** | 0.8440 | **0.8378** | 0.7485 |
| **Legal-BERT** | `nlpaueb/legal-bert-base-uncased` (Run B: 6 ep, lr 5e-5, smooth 0.1) | 0.8440 | 0.8364 | 0.7475 | **0.8445** | 0.8365 | 0.7402 |
| **BERT** | `bert-base-uncased` (Run A: 10 ep, lr 3e-5) | 0.8330 | 0.8274 | 0.7463 | 0.8365 | 0.8306 | 0.7453 |
| **Logistic Regression** | TF-IDF (10k, unigrams+bigrams, `C=30`, balanced) | 0.8235 | 0.8219 | 0.7540 | 0.8305 | 0.8264 | **0.7581** |
| **Random Forest** | TF-IDF (5k, no stopwords, 300 trees, balanced) | 0.8150 | 0.8016 | 0.7309 | 0.8155 | 0.7993 | 0.7179 |
| **Random Forest** | Word2Vec (200d mean+max pooling, 300 trees) | 0.7885 | 0.7775 | 0.6994 | 0.8005 | 0.7900 | 0.7197 |
| **Naive Bayes** | Multinomial NB (TF-IDF, `α=0.001`) | 0.7885 | 0.7814 | 0.7014 | 0.7895 | 0.7810 | 0.6994 |
| **LSTM** | C2: GloVe 100d fine-tuned (sqrt class weights) | 0.7795 | 0.7720 | 0.6805 | 0.7925 | 0.7842 | 0.6905 |
| **GRU** | C3: Custom Word2Vec 100d frozen (sqrt class weights) | 0.7790 | 0.7697 | 0.6641 | 0.7840 | 0.7749 | 0.6701 |
| **Bi-GRU** | Config A: 64 units, dropout 0.25, Word2Vec 200d | 0.7430 | 0.7495 | 0.6731 | 0.7430 | 0.7484 | 0.6756 |
| **Bi-LSTM** | Config A: 64 units, dropout 0.25, Word2Vec 200d | 0.7225 | 0.7251 | 0.6510 | 0.7300 | 0.7350 | 0.6628 |
| **Bi-SimpleRNN** | Config A: 64 units, dropout 0.25, Word2Vec 200d | 0.6180 | 0.6111 | 0.5073 | 0.6215 | 0.6205 | 0.5128 |
| **SimpleRNN** | C2: GloVe 100d fine-tuned (sqrt class weights) | 0.5765 | 0.5677 | 0.4522 | 0.5755 | 0.5649 | 0.4489 |

### Key Analytical Takeaways
- **Domain Pretraining Matters:** Legal-BERT outperformed general-domain BERT across all three hyperparameter regimes, with Run B matching Run A's accuracy in 6 epochs (~1,480s vs. 2,451s).
- **Gated Recurrence vs. Vanilla RNN:** LSTM (0.6905 macro F1) and GRU (0.6701) vastly outperformed SimpleRNN (0.4489), as gating mitigates vanishing gradients across long legal clauses (95th percentile: 172 preprocessed tokens).
- **Semantic Overlap Error Modes:** Across classical, recurrent, and neural models, the most frequent confusions occur between semantically near-identical provision types such as `Applicable Laws` vs. `Governing Laws`, `Defined Terms` vs. `Definitions`, `Authority` vs. `Authorizations`, `Amendments` vs. `Modifications`, and `Integration` vs. `Entire Agreements`.

---

## Dataset & Exploratory Data Analysis

We use the **LEDGAR** configuration from [`coastalcph/lex_glue`](https://huggingface.co/datasets/coastalcph/lex_glue) (80,000 SEC filing contract clauses across 100 provision categories).

| Property | Value |
| :--- | :--- |
| Total corpus clauses | 80,000 (100 classes) |
| Missing / empty / exact duplicate clauses | 0 / 0 / 0 |
| Word count (mean ± std) | 113.0 ± 96.0 (median: 84, max: 1,215) |
| Class imbalance ratio | 169.7:1 (`Governing Laws`: 4,243 vs. `Books`: 25) |
| Stratified working subset | 19,999 clauses (~25% per class, min 8/class) |
| Working splits (Train / Val / Test) | 15,999 / 2,000 / 2,000 |

<p align="center">
  <img src="assets/class_distribution.png" alt="LEDGAR 100-Class Distribution" width="800"/>
</p>

<p align="center">
  <img src="assets/clause_length_distribution.png" alt="Clause Length Distribution" width="800"/>
</p>

<p align="center">
  <img src="assets/wordclouds.png" alt="Class Word Clouds" width="800"/>
</p>

---

## Repository Structure

```text
├── assets/                                                  # Extracted EDA and benchmark figures
│   ├── class_distribution.png
│   ├── clause_length_distribution.png
│   ├── model_comparison.png
│   └── wordclouds.png
├── notebooks/
│   └── Automated Legal Contract Clause Classification on LEDGAR.ipynb
├── report/
│   └── Automated Legal Contract Clause Classification on LEDGAR.pdf
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Setup & Usage

1. **Clone the repository**
   ```bash
   git clone https://github.com/Joy-Khan007/ledgar-contract-clause-classification.git
   cd ledgar-contract-clause-classification
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Download NLTK data (required for preprocessing/lemmatization)**
   ```python
   import nltk
   nltk.download("stopwords")
   nltk.download("wordnet")
   ```

4. **Run the notebook**
   Open `notebooks/Automated Legal Contract Clause Classification on LEDGAR.ipynb` in JupyterLab, VS Code, or Google Colab (a GPU runtime is recommended for the BERT and Legal-BERT fine-tuning sections).

---

## Authors

- **Mahmudul Hasan Mahi** — `mahmudul.hasan.mahi@g.bracu.ac.bd`
- **Md. Nawshad Zaman Khan** — `nawshad.zaman.khan@g.bracu.ac.bd`
- **Sakib Mahmud** — `sakib.mahmud2@g.bracu.ac.bd`
- **Showmo Dipto Dash** — `showmo.dipto.dash@g.bracu.ac.bd`

---

## References

- Tuggener, D., von Däniken, P., Peetz, T., & Cieliebak, M. (2020). *LEDGAR: A Large-Scale Multi-Label Corpus for Text Classification of Legal Provisions in Contracts*. LREC 2020.
- Chalkidis, I., Fergadiotis, M., Malakasiotis, P., Aletras, N., & Androutsopoulos, I. (2020). *LEGAL-BERT: The Muppets Straight Out of Law School*. Findings of EMNLP 2020.
- Chalkidis, I., et al. (2022). *LexGLUE: A Benchmark Dataset for Legal Language Understanding in English*. ACL 2022.
