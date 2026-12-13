# KINESIS AI

### Human Performance Intelligence

KINESIS AI is a Python application developed as part of my
undergraduate thesis in Informatics.

The project combines exercise physiology, machine learning
and generative AI to analyze athlete data, monitor training
load and predict next-day subjective readiness.

The idea behind this project comes from my background in
kinesiology and my interest in applying computer science
to sports science and human performance.

## Features

- Heart rate reserve (HRR) calculation
- Exercise intensity calculation and classification
- Target heart rate calculation
- Heart rate recovery after 60 seconds
- Session training load calculation
- Seven-day cumulative training load
- Next-day subjective readiness prediction
- Literature-based HIIT protocols
- Scientific interpretation using a local language model
- Interactive Streamlit interface

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Ollama
- Gemma 3:12b
- JSON
- Git and GitHub

## Application Architecture

The application consists of three main components:

1. Physiological analysis based on mathematical calculations
   and established exercise physiology guidelines.

2. A machine learning model that predicts next-day
   subjective readiness using wellness and training load data.

3. A local language model that interprets the calculated
   results using scientific information stored in JSON files.

The language model does not perform physiological
calculations or machine learning predictions.
These tasks are handled by Python.

## Project Structure
```text
KINESIS_AI/
├── app.py
├── ai_engine.py
├── analysis_engine.py
├── physiology.py
├── knowledge_base.py
├── scientific_analysis.py
├── hiit_protocols.py
├── data_preprocessing.py
├── ml_prediction.py
├── ml_cross_validation.py
├── ml_model_comparison.py
├── ml_final_validation.py
├── knowledge/
├── data/
├── requirements.txt
├── .gitignore
└── README.md
```
The data directory is stored locally and is not included
in the GitHub repository.

## Dataset

The machine learning component uses the SoccerMon dataset,
which contains athlete monitoring data collected from two
Norwegian elite women's football teams during the 2020
and 2021 seasons.

Only subjective wellness and training load data are used
in this project.

After preprocessing:

- 36,550 athlete-day records
- 14,590 complete machine learning samples
- 50 athletes
- 7 input features

Input features:

- Current subjective readiness
- Fatigue
- Stress
- Sleep quality
- Sleep duration
- Daily training load
- Seven-day cumulative training load

The target variable is subjective readiness on the
following day.

Dataset:
https://zenodo.org/records/10033832

Scientific publication:
Midoglu et al. (2024). A large-scale multivariate soccer
athlete health, performance, and position monitoring dataset.
Scientific Data, 11, 553.

https://doi.org/10.1038/s41597-024-03386-x

Dataset license: CC BY 4.0.

## Machine Learning

Four regression models were evaluated during development:

- Random Forest
- Extra Trees
- HistGradientBoosting
- Ridge Regression

The models were evaluated using five-fold GroupKFold
cross-validation, with athletes used as groups to prevent
the same athlete from appearing in both the training
and test sets within a fold.

The baseline predicts next-day readiness using the
current readiness value.

### Model Comparison

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Baseline | 0.7647 | 1.2343 | 0.2072 |
| Random Forest | 0.7854 | 1.0802 | 0.4152 |
| Extra Trees | 0.7879 | 1.0831 | 0.4118 |
| HistGradientBoosting | 0.7821 | 1.0691 | 0.4278 |
| Ridge Regression | 0.7944 | 1.0890 | 0.4028 |

HistGradientBoosting achieved the best results among
the tested machine learning models.

However, the baseline achieved a lower mean absolute
error. This led to the development of a model that
predicts the change in readiness instead of predicting
next-day readiness directly.

### Final Model

The final model uses HistGradientBoostingRegressor
to predict the difference between current and next-day
subjective readiness.

The predicted change is added to the current readiness
value to obtain the final prediction.

The final validation uses separate athletes and a
chronological split between training and test data.

| Metric | Baseline | Final ML Model |
|---|---:|---:|
| MAE | 1.0301 | 0.9318 |
| RMSE | 1.5757 | 1.2898 |
| R2 | -0.0678 | 0.2845 |

Compared with the baseline:

- MAE decreased by approximately 9.5%.
- RMSE decreased by approximately 18.1%.

These results show that the final approach improves
prediction accuracy compared with the baseline, although
there is still considerable unexplained variability.

The reported metrics refer to the final validation
experiment. The application trains a separate model
using the same approach and model parameters.

## Scientific Knowledge Base

Scientific information is stored locally in JSON files
and included in the prompt sent to the language model.

The knowledge base covers:

- Exercise intensity classification
- Cardiopulmonary exercise testing
- Exercise and training recommendations
- Heart rate recovery
- High-intensity interval training

The main scientific references are:

- Taylor et al. (2021)
- Glaab and Taube (2022)
- Garber et al. (2011)
- Daanen et al. (2012)
- Buchheit and Laursen (2013), Parts I and II

The corresponding references are included in the
knowledge base files.

## Generative AI

The application uses Gemma 3:12b through Ollama.

The model receives physiological results, training load
data, the machine learning prediction and selected
scientific information.

The generated analysis consists of three sections:

- Assessment
- Recommendations
- Limitations

HIIT protocol examples are retrieved directly from the
scientific knowledge base rather than generated by
the language model.

The application runs locally without requiring a
cloud-based AI service or an external AI API key.

## Installation

Python 3.12 and Ollama are required.

Clone the repository:

```bash
git clone https://github.com/marko1989bjj/KINESIS_AI.git
cd KINESIS_AI
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Install Ollama:

https://ollama.com/download

Download the language model:

```bash
ollama pull gemma3:12b
```

## Data Preparation

Download subjective.zip from:

https://zenodo.org/records/10033832

Extract the dataset into the data directory so that
the following files are available:

```text
data/
└── subjective/
    ├── training-load/
    │   └── daily_load.csv
    └── wellness/
        ├── readiness.csv
        ├── fatigue.csv
        ├── stress.csv
        ├── sleep_quality.csv
        └── sleep_duration.csv
```

Run the preprocessing script:

```bash
python data_preprocessing.py
```

The processed dataset is saved to:

```text
data/processed/readiness_ml.csv
```

## Running the Application

Make sure Ollama is running and the dataset has been
prepared.

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

## Running Model Evaluation

To reproduce the machine learning experiments:

```bash
python ml_cross_validation.py
python ml_model_comparison.py
python ml_final_validation.py
```

## Limitations

- The machine learning model predicts subjective
  readiness, not physiological recovery.
- The training dataset is limited to elite female
  football players.
- Generalization to other sports and populations
  has not been validated.
- Language model responses may contain inaccurate
  or unsupported interpretations.
- AI generation speed depends on available hardware.
- The application has not been clinically validated.

KINESIS AI is an academic project and is not intended
to replace professional medical or training assessment.

## Author

Marko Aleksic

University of Juraj Dobrila in Pula

Faculty of Informatics

Undergraduate thesis project, 2026/2027