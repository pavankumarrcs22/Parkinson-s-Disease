# Parkinson's Disease Detection System

A web-based application for detecting Parkinson's Disease and assessing its severity using machine learning models.

## Features

- **Disease Detection**: Upload CSV files with patient voice features to detect Parkinson's Disease
- **Severity Assessment**: Upload CSV files with UPDRS data to assess disease severity (Mild, Moderate, Severe)
- **Modern UI**: Beautiful, responsive web interface
- **Batch Processing**: Process multiple patients from a single CSV file
- **Confidence Scores**: View prediction probabilities and confidence levels

## Requirements

- Python 3.8 or higher
- Required Python packages (see `requirements.txt`)

## Installation

1. Clone or download this repository

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Ensure your model files are in the `model/` directory:
   - `model/best_model.joblib` (Detection model)
   - `model/Parkinsons_severity.pkl` (Severity model)
   - `model/label_encoder.pkl` (Label encoder for severity)

4. **If you encounter numpy compatibility errors** when starting the app:
   ```bash
   python fix_model_compatibility.py
   ```
   This script will attempt to fix model compatibility issues. If it doesn't work, you may need to re-save the models in your Jupyter notebook with the current numpy version.

## Running the Application

1. Start the Flask server:
```bash
python app.py
```

2. Open your web browser and navigate to:
```
http://localhost:5000
```

## Usage

### Disease Detection

1. Click on "Disease Detection" from the home page
2. Upload a CSV file containing patient voice features
3. Required features:
   - MDVPFoHz
   - MDVPFhiHz
   - MDVPFloHz
   - MDVPJitter
   - MDVPShimmer
   - HNR
   - RPDE
   - DFA
   - spread1
   - spread2
   - D2

### Severity Assessment

1. Click on "Severity Assessment" from the home page
2. Upload a CSV file containing patient UPDRS data
3. Required features:
   - subject#
   - age
   - sex
   - test_time
   - motor_UPDRS
   - Jitter(%)
   - Jitter(Abs)
   - Jitter:RAP
   - Jitter:PPQ5
   - Jitter:DDP
   - Shimmer
   - Shimmer(dB)
   - Shimmer:APQ3
   - Shimmer:APQ5
   - Shimmer:APQ11
   - Shimmer:DDA
   - NHR
   - HNR
   - RPDE
   - DFA
   - PPE

## Project Structure

```
pd/
├── app.py                 # Flask application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── templates/            # HTML templates
│   ├── index.html        # Home page
│   ├── detection.html    # Detection page
│   └── severity.html     # Severity assessment page
├── static/               # Static files
│   └── style.css         # CSS styles
├── model/                # ML models
│   ├── best_model.joblib
│   ├── Parkinsons_severity.pkl
│   └── label_encoder.pkl
├── data/                 # Data files
└── uploads/              # Temporary upload directory (created automatically)
```

## Models

- **Detection Model**: XGBoost classifier with 94.87% accuracy
- **Severity Model**: Stacking Ensemble classifier with 100% accuracy

## Notes

- Uploaded files are automatically deleted after processing
- Maximum file size: 16MB
- The application runs in debug mode by default (change in `app.py` for production)

## License

For research purposes only.

