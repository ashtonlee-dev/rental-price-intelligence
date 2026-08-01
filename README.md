# Airbnb Price Prediction

This repository contains code and notebooks used for a Bachelor thesis project that explores Machine Learning, Deep Learning and Explainable AI (XAI) methods to predict Airbnb listing prices and analyze guest sentiment for Los Angeles listings (summer 2022).

The project includes:
- Data retrieval and preprocessing for Inside Airbnb datasets (listings and reviews).
- NLP sentiment analysis on reviews (VADER customizations and a RoBERTa transformer used in deployment).
- Computer Vision (transfer learning via DeepFace) to infer host gender from profile pictures.
- Several ML and DL models for price prediction (Bayesian & frequentist approaches, Random Forest variants, XGBoost, ANN, Bayesian Neural Network).
- XAI tools (SHAP, LIME, PDP/ICE) to interpret model behavior.

Data sources
- Listings and reviews were retrieved from Inside Airbnb: http://insideairbnb.com/

Quick links
- Project pipeline script: Project/airbnb_project.py
- Streamlit demo app: Deployment/app.py
- Transformer-based sentiment helper used by the app: Deployment/sentiment.py
- Core functions are under the Functions/ folder

Important notes before running anything locally
- This repository relies on many heavy Python packages (tensorflow, torch, transformers, deepface, shap, lime, xgboost, etc.). Installing and running the full pipeline may require substantial disk space, RAM and (for deep models) a GPU.
- The Project pipeline downloads data from Inside Airbnb and performs extensive preprocessing and modeling; expect long runtimes for the end-to-end script.
- The Streamlit app expects a serialized XGBoost model at Deployment/xgb_reg.pkl; the NLP demo downloads a transformer model from Hugging Face when first used.

Minimum recommended dependencies (indicative)
- python >= 3.8
- pandas, numpy, scipy
- scikit-learn
- xgboost
- tensorflow and keras (for ANN components)
- torch and blitz (for Bayesian NN)
- transformers (for transformer sentiment model)
- deepface (for CV model)
- shap, lime (for XAI)
- streamlit (for the deployed app)

Because different environments and versions may cause incompatibilities, use a virtual environment or conda environment and install packages as needed.

Quickstart
1. Create and activate a virtual environment:
   - python -m venv .venv  &&  source .venv/bin/activate  (Linux/macOS)
   - python -m venv .venv  &&  .\.venv\Scripts\activate  (Windows)

2. Install the libraries you need. For example:
   - pip install pandas numpy scipy scikit-learn xgboost transformers torch tensorflow deepface shap lime streamlit

3. To run the Streamlit demo locally (if you have the model Deployment/xgb_reg.pkl available):
   - cd repository-root
   - streamlit run Deployment/app.py

4. To run the full analysis pipeline (long running and resource intensive):
   - python Project/airbnb_project.py

Repository structure (high level)
- Deployment/: Streamlit app and small helper (sentiment transformer loader) used for the demo.
- Functions/: Reusable functions for preprocessing, ML/DL models, NLP, CV and XAI.
- Project/: End-to-end analysis notebook/script that ties data retrieval, preprocessing, modeling and interpretation.
- README.md: This file.

Contributing or experimenting locally
- If you want to reproduce parts of the analysis, run individual functions from Functions/ with a small sample of data first.
- For heavy models (ANNs, BNNs, XGBoost hyperparameter tuning) consider reducing max_evals or using smaller datasets to iterate quickly.

License
- Code in this repository is provided as-is for research and learning purposes. Check any included files for additional license information.

Contact
- The repository contains links (in code and metadata) to the project author for questions about usage or reproducibility.
