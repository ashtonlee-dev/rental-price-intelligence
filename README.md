# Airbnb Price Prediction

A Bachelor thesis project for predicting Airbnb nightly prices and analyzing guest sentiment for Los Angeles listings. The analysis uses Inside Airbnb listing and review data from June 2022 and combines classical machine learning, deep learning, natural language processing, computer vision, and explainable AI techniques.

## What is included

- Data retrieval and feature engineering for listings and reviews.
- VADER-based sentiment analysis with project-specific vocabulary adjustments.
- Transformer-based sentiment prediction in the Streamlit application using RoBERTa.
- Host profile-image analysis with DeepFace and name-based gender inference.
- Price models including Bayesian and regularized regression, Random Forest, Extra Trees, XGBoost, ANN, and Bayesian neural networks.
- Model interpretation with SHAP, LIME, and partial-dependence/ICE plots.

## Repository layout

```text
Deployment/
├── app.py          # Streamlit price prediction and sentiment interface
└── sentiment.py    # RoBERTa loading and text preprocessing helpers
Functions/
├── _forest.py      # Custom Bayesian bootstrap tree helper
├── cv_functions.py # Computer-vision preprocessing and inference
├── cv_functions.py # Computer-vision preprocessing and inference
├── dl_models.py    # Neural-network models
├── general_functions.py # Data, imputation, and XAI utilities
├── ml_models.py    # Regression and tree-based models
└── nlp_functions.py # Text cleaning and VADER sentiment functions
Project/
└── airbnb_project.py # End-to-end data, modeling, and interpretation pipeline
```

## Data

The pipeline downloads the Los Angeles listings and reviews snapshots directly from Inside Airbnb:

- <http://insideairbnb.com/>
- Listings and reviews snapshot used by the script: June 6, 2022

The script performs network downloads at runtime, so an internet connection is required. The downloaded data is transformed in memory and is not included in this repository.

## Requirements

Python 3.8 or newer is recommended. The project depends on several scientific, machine-learning, NLP, and deep-learning packages, including:

- `pandas`, `numpy`, `scipy`, `scikit-learn`
- `xgboost`, `pymc3`, `arviz`, `hyperopt`, `hyperas`, `fitter`
- `tensorflow`, `keras`, `torch`, `blitz`
- `transformers`, `vaderSentiment`, `langid`, `nltk`, `beautifulsoup4`, `lxml`
- `deepface`, `gender-guesser`
- `shap`, `lime`, `streamlit`

The code was developed against older versions of some libraries. If installation fails, create an isolated environment and pin compatible versions for the Python version in use rather than installing into the system interpreter.

## Setup

Create and activate a virtual environment from the repository root:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

Install the packages needed for the part of the project you want to run. A broad starting point is:

```bash
pip install pandas numpy scipy scikit-learn xgboost transformers torch tensorflow deepface shap lime streamlit
```

Additional packages listed above may be required by the complete pipeline. NLTK resources used by the text-processing functions, such as English stopwords, may also need to be downloaded in the local environment.

## Run the Streamlit application

The application provides an interactive nightly-price estimate and a one-shot sentiment demonstration:

```bash
streamlit run Deployment/app.py
```

The price form expects the serialized model file `Deployment/xgb_reg.pkl`. That artifact is not listed among the repository files, so provide a compatible model at that path before pressing **Run the model**. The first sentiment request downloads the RoBERTa model from Hugging Face and may require additional time and disk space.

The application is intended for Los Angeles listings from the 2022 study period. Its predicted price is a nightly amount, not a total booking price.

## Run the full pipeline

From the repository root:

```bash
python Project/airbnb_project.py
```

This is an exploratory, resource-intensive script. It downloads source data, performs image and text inference, runs hyperparameter searches, fits multiple models, samples Bayesian models, and generates interpretation plots. Expect substantial runtime, memory use, and disk usage; a GPU can be helpful for some deep-learning components.

## Reproducing smaller experiments

For faster iteration, import individual functions from `Functions/` and work with a small sample of the downloaded data. Reduce hyperparameter-search limits and training epochs while debugging, then restore the study settings for a full analysis. Keep preprocessing and feature encoding consistent with the pipeline when evaluating a saved model.

## Scope and limitations

- Results describe the Los Angeles market represented by the June 2022 snapshot and should not be treated as current market estimates.
- Model quality depends on the downloaded data, preprocessing choices, dependency versions, and availability of external image and transformer services.
- The complete pipeline is research code rather than a packaged production service.
- Host attributes inferred from names or images are uncertain and should be interpreted cautiously.

## License

The code is provided as-is for research and learning purposes. Review any additional license notices included with dependencies or external models before redistribution.

## Contact

For questions about usage or reproducibility, refer to the author and project links present in the application source.