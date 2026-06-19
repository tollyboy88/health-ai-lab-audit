# Clinical Lab AI Audit

A prototype application for auditing clinical laboratory data before using it in machine learning models. The project focuses on safer AI-based diabetic ketoacidosis risk screening by checking whether laboratory records are clinically plausible before they are used for feature engineering, model training, and prediction.

The project was developed using synthetic Synthea data and tested against the MIMIC-IV demo dataset to check whether the same quality-gate logic can work with a hospital-style clinical database structure.

## Project Aim

Many healthcare AI models treat laboratory values as clean numerical inputs. In real clinical settings, lab values can be affected by collection timing, sample quality, reference range differences, medication context, duplicate results, and biologically implausible changes.

This app demonstrates a clinical data quality gate that checks lab records before modelling. The goal is not just to build a prediction model, but to show how clinically informed data validation can improve trust, transparency, and safety in healthcare AI pipelines.

## Main Features

* Upload and process clinical CSV datasets
* Extract DKA-relevant laboratory tests
* Run clinical quality checks before modelling
* Detect biologically implausible lab changes
* Check abnormal flags against reference ranges
* Identify duplicate or suspicious lab records
* Add medication and diagnosis context where available
* Generate cleaned datasets for modelling
* Compare raw and quality-filtered data
* Display results through a Streamlit dashboard
* Support both Synthea and MIMIC-IV demo style data

## Datasets Used

This project supports two dataset tracks.

### 1. Synthea Data

Synthea provides synthetic patient records. It is used in this project for prototype development, feature engineering, model testing, and dashboard demonstration.

Expected Synthea files:

```text
patients.csv
encounters.csv
observations.csv
conditions.csv
medications.csv
```

### 2. MIMIC-IV Demo Data

The MIMIC-IV demo dataset is used for feasibility testing against a real hospital-style data schema. It contains 100 demo patients and uses the same table structure as MIMIC-IV.

Expected MIMIC-IV demo files:

```text
hosp/patients.csv.gz
hosp/admissions.csv.gz
hosp/labevents.csv.gz
hosp/d_labitems.csv.gz
hosp/diagnoses_icd.csv.gz
hosp/d_icd_diagnoses.csv.gz
hosp/prescriptions.csv.gz
```

The full MIMIC-IV dataset is restricted and must not be uploaded publicly.

## Important Data Notice

The `data/` folder is intentionally excluded from GitHub using `.gitignore`.

This means the repository does not include:

```text
raw datasets
processed datasets
MIMIC-IV files
Synthea exports
trained model files
virtual environment files
```

Each user must download or generate their own data and place it in the correct folder before running the app.

## Project Structure

```text
health-ai-lab-audit/
│
├── app/
│   ├── main.py
│   ├── routes/
│   ├── services/
│   │   ├── ingestion_service.py
│   │   ├── preprocessing_service.py
│   │   ├── quality_gate_service.py
│   │   ├── feature_engineering.py
│   │   ├── model_service.py
│   │   └── mimic_ingestion_service.py
│   │
│   └── config/
│
├── frontend/
│   └── streamlit_app.py
│
├── notebooks/
│   └── clinical_lab_ai_eda_feature_engineering.ipynb
│
├── scripts/
│   ├── 01_test_mimic_demo.py
│   ├── 02_run_mimic_quality_gate.py
│   └── 03_create_demo_results_report.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── features/
│
├── reports/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/health-ai-lab-audit.git
cd health-ai-lab-audit
```

### 2. Create a virtual environment

On Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

On macOS or Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Data Folder Setup

Because the datasets are ignored by Git, create the following folders manually if they do not already exist:

```bash
mkdir data
mkdir data/raw
mkdir data/processed
mkdir data/features
mkdir reports
```

## Using Synthea Data

Place the Synthea CSV files inside:

```text
data/raw/synthea/
```

The folder should look like this:

```text
data/raw/synthea/
├── patients.csv
├── encounters.csv
├── observations.csv
├── conditions.csv
└── medications.csv
```

Then run the relevant processing scripts or notebook cells depending on your workflow.

## Using MIMIC-IV Demo Data

Download and extract the MIMIC-IV demo dataset, then place it inside:

```text
data/raw/mimic-iv-clinical-database-demo-2.2/
```

The folder should look like this:

```text
data/raw/mimic-iv-clinical-database-demo-2.2/
└── hosp/
    ├── patients.csv.gz
    ├── admissions.csv.gz
    ├── labevents.csv.gz
    ├── d_labitems.csv.gz
    ├── diagnoses_icd.csv.gz
    ├── d_icd_diagnoses.csv.gz
    └── prescriptions.csv.gz
```

You do not need to convert `.csv.gz` files into normal `.csv` files. Pandas can read them directly.

## Running the MIMIC-IV Demo Test

To check whether the MIMIC-IV demo dataset is correctly loaded and mapped, run:

```bash
python scripts/01_test_mimic_demo.py
```

This should create standardised output files in:

```text
data/processed/
```

Next, run the quality gate:

```bash
python scripts/02_run_mimic_quality_gate.py
```

Then create a report:

```bash
python scripts/03_create_demo_results_report.py
```

The report will be saved inside:

```text
reports/
```

## Running the Streamlit App

To launch the dashboard, run:

```bash
streamlit run frontend/streamlit_app.py
```

If your Streamlit file is inside the `app/` folder instead, use:

```bash
streamlit run app/streamlit_app.py
```

The app should open in your browser, usually at:

```text
http://localhost:8501
```

## Running the Jupyter Notebook

The notebook is designed for data exploration, feature engineering explanation, and visual evidence for reports or manuscripts.

Start Jupyter with:

```bash
jupyter notebook
```

Then open:

```text
notebooks/clinical_lab_ai_eda_feature_engineering.ipynb
```

The notebook includes:

* dataset overview
* laboratory test selection
* missingness checks
* lab value distributions
* quality gate visualisation
* feature engineering rationale
* MIMIC-IV demo schema checks
* abnormal flag and reference range checks

## Clinical Quality Gate Logic

The quality gate checks for:

```text
biologically implausible values
sudden lab value changes
abnormal flag and reference range mismatch
duplicate specimen or duplicate lab records
missing or invalid numeric values
timing inconsistencies
medication-related interpretation risks
```

Example:

```text
If potassium is critically high but was normal a few hours earlier, the record may be flagged as clinically suspicious and reviewed before modelling.
```

## Feature Engineering

The app creates features from clinically relevant laboratory values, including:

```text
glucose
potassium
sodium
bicarbonate
creatinine
anion gap where available
pH where available
ketones where available
```

Feature engineering may include:

```text
latest valid lab value
mean lab value over a time window
maximum and minimum values
lab trend or slope
number of abnormal results
quality flag count
medication context
diagnosis context
```

## Current Status

This is a prototype and feasibility project.

The Synthea dataset is used for development and model demonstration. The MIMIC-IV demo dataset is used to test whether the pipeline can work with a real hospital-style schema.

This project should not be interpreted as a clinically validated diagnostic tool.

## Limitations

* Synthea data is synthetic and does not fully represent real laboratory errors.
* MIMIC-IV demo contains only 100 patients and is not large enough for final clinical model validation.
* The prototype demonstrates feasibility, not deployment-ready clinical performance.
* Full validation would require access to larger real-world datasets and external validation across multiple settings.

## Suggested Research Use

This project can support research into:

```text
clinical laboratory data quality
safe healthcare AI development
DKA risk screening
machine learning preprocessing
clinical audit before model training
AI transparency and explainability
```

## Ethical and Data Governance Notes

Do not upload restricted clinical datasets to GitHub.

Do not commit:

```text
MIMIC-IV data
processed patient-level files
trained models built from restricted data
access credentials
API keys
database passwords
```

Only share code, synthetic outputs, aggregate results, and documentation.

## Example Workflow

```bash
# 1. Clone project
git clone https://github.com/YOUR-USERNAME/health-ai-lab-audit.git
cd health-ai-lab-audit

# 2. Create environment
python -m venv venv
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add data manually into data/raw/

# 5. Run MIMIC demo test
python scripts/01_test_mimic_demo.py

# 6. Run quality gate
python scripts/02_run_mimic_quality_gate.py

# 7. Create report
python scripts/03_create_demo_results_report.py

# 8. Launch dashboard
streamlit run frontend/streamlit_app.py
```

## Author

Adebayo Adetola

Independent AI and Data Science Researcher

## License

This project is intended for research and educational use. Dataset access and use must follow the licence and data use agreements of the original dataset providers.
