<h1 align="center">🏦 Credit Risk Default Prediction</h1>

<p align="center">
  <b>Machine-learning risk scorecard on 1.3M+ Lending Club loan records — logistic regression with odds-ratio interpretation and a real-time Streamlit risk dashboard.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
</p>

---

## 📌 Overview

A machine learning-based risk assessment project that predicts borrower default risk on the **Lending Club dataset**. It processes over **1.3 million loan records** to build a professional-grade risk scorecard that helps financial institutions identify high-risk borrowers using logistic regression and statistical analysis.

## 🚀 Key Features

- **Data pipeline** — Filters finished loans (Fully Paid vs Charged Off), removes data-leakage columns, handles nulls with banking logic, and engineers risk features: income-to-loan ratio, employment stability flag, high-DTI flag (>25%), numeric grade mapping (A=1 … G=7), and debt-consolidation flag.
- **Predictive modeling** — Statsmodels logistic regression trained on a 100,000-row sample (80/20 stratified split), interpreted through **odds ratios** so every feature's risk impact is explainable.
- **Model evaluation** — ROC-AUC scoring with an ROC curve plot to measure discrimination power.
- **Interactive dashboard** — Streamlit app that takes loan grade, DTI, annual income, loan amount, and employment length, then returns a predicted default probability with an approve / high-risk recommendation.

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy |
| Modeling | Statsmodels (Logit), scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Dashboard | Streamlit |

## 📂 Project Structure

```
credit-risk-project/
├── eda.py            # Data cleaning + feature engineering
├── modeling.py       # Logistic regression training + odds ratios
├── evaluate.py       # ROC-AUC evaluation + ROC curve
├── app.py            # Streamlit risk prediction dashboard
└── requirements.txt  # Python dependencies
```

## 🗃️ Dataset

Lending Club accepted-loans data (1.3M+ records). The scripts expect the dataset file named `accepted_loans.csv.csv` in the project root — it is not included in the repo, so download it and place it there before running the training scripts. Only finished loans (`Fully Paid` / `Charged Off`) are used, with `Charged Off` as the default target.

## 📈 Key Insights

From the model's odds ratios:

- Each loan **grade level drop** (e.g. A → B) increases default odds by **56%**.
- **High DTI (>25%)** increases risk likelihood by **11%**.
- **Long-term job stability** (8+ years) reduces default risk by **9%**.

## ▶️ How to Run

```bash
git clone https://github.com/ashish412004/credit-risk-project.git
cd credit-risk-project
pip install -r requirements.txt

# Place the Lending Club file as accepted_loans.csv.csv in this folder, then:
python eda.py        # cleaning + feature engineering
python modeling.py   # train logistic regression, print odds ratios
python evaluate.py   # ROC-AUC score + ROC curve

# Interactive dashboard (works without the dataset)
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

## 👨‍💻 Author

**Ashish Shukla** — Final-year B.Tech CSE (Specialization in Big Data Analytics) @ SRM Institute of Science and Technology, Chennai

- GitHub: [@ashish412004](https://github.com/ashish412004)
- Email: hhshukla241099@gmail.com
