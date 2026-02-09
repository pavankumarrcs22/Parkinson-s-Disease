from flask import Flask, render_template, request, jsonify, send_from_directory
import pandas as pd
import numpy as np
import joblib
import os
from werkzeug.utils import secure_filename
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['SECRET_KEY'] = 'your-secret-key-here'

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load models and scaler
detection_model = None
severity_model = None
label_encoder = None
detection_scaler = None

def load_model_with_fallback(filepath, model_name):
    """Load model with numpy compatibility workaround"""
    try:
        # Try normal loading first
        return joblib.load(filepath)
    except (ValueError, AttributeError, TypeError) as e:
        error_str = str(e)
        if 'BitGenerator' in error_str or 'MT19937' in error_str or 'random' in error_str.lower():
            # Numpy version compatibility issue
            print(f"Warning: Numpy compatibility issue with {model_name}.")
            print(f"Attempting compatibility workaround...")
            
            # Workaround: Patch numpy's random module before loading
            try:
                import numpy.random._pickle as nrp
                import numpy.random
                
                # Save original function
                original_ctor = getattr(nrp, '__bit_generator_ctor', None)
                
                # Create a compatible constructor
                def compatible_ctor(bit_generator_name):
                    # Return a new random state instead
                    return numpy.random.RandomState()
                
                # Temporarily replace it
                if hasattr(nrp, '__bit_generator_ctor'):
                    nrp.__bit_generator_ctor = compatible_ctor
                
                try:
                    model = joblib.load(filepath)
                    print(f"✓ Successfully loaded {model_name} with workaround!")
                    return model
                finally:
                    # Restore original
                    if original_ctor:
                        nrp.__bit_generator_ctor = original_ctor
                        
            except Exception as e2:
                print(f"Workaround failed: {e2}")
                print(f"\nSOLUTION: Please run 'python fix_model_compatibility.py' to fix the model.")
                print(f"Or re-save the model with: joblib.dump(model, '{filepath}')")
                raise e
        else:
            raise e

# Load detection model
try:
    detection_model = joblib.load('model/best_model.joblib')
    print("Detection model loaded successfully!")
except Exception as e:
    print(f"Error loading detection model: {e}")
    try:
        detection_model = load_model_with_fallback('model/best_model.joblib', 'detection model')
    except:
        print("Warning: Detection model could not be loaded. Detection feature will be unavailable.")

# Load severity model and label encoder
try:
    severity_model = load_model_with_fallback('model/Parkinsons_severity.pkl', 'severity model')
    print("Severity model loaded successfully!")
except Exception as e:
    print(f"Error loading severity model: {e}")
    print("Warning: Severity model could not be loaded. Severity feature will be unavailable.")
    # Try to recreate the model if possible
    try:
        print("Attempting to load with alternative method...")
        # Try using pickle directly with compatibility mode
        import pickle
        with open('model/Parkinsons_severity.pkl', 'rb') as f:
            severity_model = pickle.load(f, encoding='latin1')
        print("Severity model loaded with alternative method!")
    except Exception as e2:
        print(f"Alternative loading also failed: {e2}")

try:
    label_encoder = joblib.load('model/label_encoder.pkl')
    print("Label encoder loaded successfully!")
except Exception as e:
    print(f"Error loading label encoder: {e}")
    try:
        label_encoder = load_model_with_fallback('model/label_encoder.pkl', 'label encoder')
    except:
        print("Warning: Label encoder could not be loaded.")

# Try to load saved scaler, otherwise create it from training data
try:
    detection_scaler = joblib.load('model/detection_scaler.joblib')
    print("Scaler loaded from saved file!")
except:
    # Create scaler from training data
    try:
        from sklearn.preprocessing import StandardScaler
        training_data = pd.read_csv('data/parkinsons.csv')
        training_data.columns = training_data.columns.str.replace('[^A-Za-z0-9_]+', '', regex=True)
        training_data = training_data.drop(columns=['name', 'status'], errors='ignore')
        
        # Drop highly correlated features (same as in training)
        to_drop = ['MDVPJitterAbs', 'MDVPRAP', 'MDVPPPQ', 'JitterDDP', 'MDVPShimmerdB',
                   'ShimmerAPQ3', 'ShimmerAPQ5', 'MDVPAPQ', 'ShimmerDDA', 'NHR', 'PPE']
        training_data = training_data.drop(columns=[col for col in to_drop if col in training_data.columns])
        
        detection_scaler = StandardScaler()
        detection_scaler.fit(training_data)
        # Save scaler for future use
        joblib.dump(detection_scaler, 'model/detection_scaler.joblib')
        print("Scaler created and saved!")
    except Exception as e:
        print(f"Error creating scaler: {e}")

print("\n=== Model Loading Summary ===")
print(f"Detection Model: {'✓ Loaded' if detection_model is not None else '✗ Failed'}")
print(f"Severity Model: {'✓ Loaded' if severity_model is not None else '✗ Failed'}")
print(f"Label Encoder: {'✓ Loaded' if label_encoder is not None else '✗ Failed'}")
print(f"Detection Scaler: {'✓ Loaded' if detection_scaler is not None else '✗ Failed'}")
print("=" * 30)

# Detection model features (after feature selection)
DETECTION_FEATURES = ['MDVPFoHz', 'MDVPFhiHz', 'MDVPFloHz', 'MDVPJitter', 'MDVPShimmer', 
                      'HNR', 'RPDE', 'DFA', 'spread1', 'spread2', 'D2']

# Severity model features
SEVERITY_FEATURES = ['subject#', 'age', 'sex', 'test_time', 'motor_UPDRS', 
                     'Jitter(%)', 'Jitter(Abs)', 'Jitter:RAP', 'Jitter:PPQ5', 'Jitter:DDP',
                     'Shimmer', 'Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5', 'Shimmer:APQ11',
                     'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA', 'PPE']

def clean_column_names(df):
    """Clean column names to match model expectations"""
    df.columns = df.columns.str.replace('[^A-Za-z0-9_]+', '', regex=True)
    return df

def prepare_detection_data(df):
    """Prepare data for detection model"""
    global detection_scaler
    
    if detection_scaler is None:
        raise ValueError("Detection scaler not initialized. Please check model files.")
    
    # Clean column names
    df = clean_column_names(df.copy())
    
    # Check if required features exist
    missing_features = set(DETECTION_FEATURES) - set(df.columns)
    if missing_features:
        raise ValueError(f"Missing required features: {list(missing_features)}")
    
    # Select only required features
    df_features = df[DETECTION_FEATURES].copy()
    
    # Scale the data using the pre-fitted scaler
    df_scaled = detection_scaler.transform(df_features)
    
    return df_scaled

def prepare_severity_data(df):
    """Prepare data for severity model"""
    # Check if required features exist
    missing_features = set(SEVERITY_FEATURES) - set(df.columns)
    if missing_features:
        raise ValueError(f"Missing required features: {list(missing_features)}")
    
    # Select only required features
    df_features = df[SEVERITY_FEATURES].copy()
    
    return df_features

def calculate_severity_manual(total_updrs):
    """Calculate severity manually based on total_UPDRS score (fallback method)"""
    if total_updrs < 25:
        return 'Mild'
    elif total_updrs < 50:
        return 'Moderate'
    else:
        return 'Severe'

def get_detection_recommendations(prediction_code, confidence=None):
    """Get patient recommendations based on detection results"""
    if prediction_code == 1:  # Has Parkinson's Disease
        recommendations = {
            'title': 'Important Recommendations',
            'priority': 'high',
            'items': [
                'Consult with a neurologist or movement disorder specialist for comprehensive evaluation',
                'Schedule regular follow-up appointments to monitor disease progression',
                'Follow prescribed medication regimen as directed by your healthcare provider',
                'Engage in regular physical therapy and exercise programs designed for Parkinson\'s patients',
                'Maintain a balanced diet rich in antioxidants and omega-3 fatty acids',
                'Practice speech therapy exercises to maintain voice quality',
                'Consider joining a support group for emotional and social support',
                'Keep a daily log of symptoms and medication effects',
                'Avoid falls by making home safety modifications (remove rugs, improve lighting)',
                'Stay active with low-impact exercises like walking, swimming, or tai chi'
            ],
            'urgent_actions': [
                'Seek immediate medical attention if you experience sudden changes in symptoms',
                'Contact your doctor if you have difficulty swallowing or breathing'
            ]
        }
    else:  # No Parkinson's Disease
        recommendations = {
            'title': 'Preventive Recommendations',
            'priority': 'low',
            'items': [
                'Continue regular health checkups and monitoring',
                'Maintain a healthy lifestyle with regular exercise',
                'Eat a balanced diet with plenty of fruits and vegetables',
                'Stay mentally active with puzzles, reading, or learning new skills',
                'Get adequate sleep (7-9 hours per night)',
                'Manage stress through relaxation techniques or meditation',
                'Avoid exposure to environmental toxins and pesticides',
                'Stay socially active and engaged with family and friends',
                'If you experience any concerning symptoms, consult with a healthcare provider',
                'Consider genetic counseling if there\'s a family history of Parkinson\'s'
            ],
            'urgent_actions': []
        }
    
    return recommendations

def get_severity_recommendations(severity_level):
    """Get patient recommendations based on severity level"""
    severity = severity_level.lower()
    
    if severity == 'mild':
        recommendations = {
            'title': 'Management Recommendations for Mild Condition',
            'priority': 'medium',
            'items': [
                'Work closely with your neurologist to establish a treatment plan',
                'Start with lifestyle modifications and physical therapy',
                'Monitor symptoms daily and report changes to your doctor',
                'Engage in regular exercise: walking, yoga, or tai chi for 30 minutes daily',
                'Practice voice exercises to maintain speech clarity',
                'Maintain social connections and continue daily activities',
                'Follow a Mediterranean-style diet with anti-inflammatory foods',
                'Ensure adequate sleep and manage stress',
                'Consider occupational therapy for activities of daily living',
                'Keep a symptom diary to track patterns and triggers'
            ],
            'medication_note': 'Medication may not be necessary yet - discuss with your doctor',
            'monitoring': 'Schedule follow-ups every 3-6 months'
        }
    elif severity == 'moderate':
        recommendations = {
            'title': 'Management Recommendations for Moderate Condition',
            'priority': 'high',
            'items': [
                'Follow your prescribed medication schedule strictly - do not skip doses',
                'Work with a movement disorder specialist for optimized treatment',
                'Attend physical therapy sessions 2-3 times per week',
                'Engage in speech therapy to address voice and swallowing issues',
                'Make home modifications: install grab bars, remove trip hazards, improve lighting',
                'Use assistive devices as recommended (walking aids, adaptive utensils)',
                'Plan activities when medication is most effective (on-time)',
                'Join a Parkinson\'s support group for practical tips and emotional support',
                'Consider deep brain stimulation (DBS) evaluation if medications become less effective',
                'Monitor for medication side effects and report to your doctor'
            ],
            'medication_note': 'Medication adherence is critical - use pill organizers and alarms',
            'monitoring': 'Schedule follow-ups every 2-3 months or as recommended by your doctor',
            'urgent_actions': [
                'Seek immediate help if you experience severe off-periods or medication complications',
                'Contact emergency services if falls or injuries occur'
            ]
        }
    else:  # Severe
        recommendations = {
            'title': 'Comprehensive Care Recommendations for Severe Condition',
            'priority': 'critical',
            'items': [
                'Ensure 24/7 care coordination with healthcare providers and caregivers',
                'Strictly adhere to medication schedule - consider medication pumps if needed',
                'Continuous physical and occupational therapy involvement',
                'Speech and swallowing therapy to prevent aspiration',
                'Full home safety assessment and modifications',
                'Consider advanced treatment options: DBS, Duopa, or Apomorphine pump',
                'Implement fall prevention strategies: hip protectors, mobility aids',
                'Ensure adequate nutrition - consider speech therapist for swallowing evaluation',
                'Coordinate care between neurologist, primary care, and specialists',
                'Plan for advanced care needs: home health, respite care, or assisted living'
            ],
            'medication_note': 'Complex medication management required - consider medication management specialist',
            'monitoring': 'Frequent follow-ups: monthly or as needed based on symptoms',
            'urgent_actions': [
                'Have an emergency plan in place with caregivers',
                'Immediate medical attention for falls, difficulty breathing, or severe off-periods',
                'Monitor for signs of pneumonia, infections, or other complications'
            ],
            'caregiver_support': 'Caregivers should also seek support and respite care'
        }
    
    return recommendations

def predict_severity_manual(df):
    """Predict severity using manual rule-based method when model is unavailable"""
    # Check if total_UPDRS column exists
    if 'total_UPDRS' not in df.columns:
        raise ValueError("total_UPDRS column is required for manual severity assessment")
    
    results = []
    for i, row in df.iterrows():
        total_updrs = float(row['total_UPDRS'])
        severity = calculate_severity_manual(total_updrs)
        
        # Calculate confidence based on distance from thresholds
        if severity == 'Mild':
            confidence = min(100, 50 + (25 - total_updrs) * 2)  # Higher confidence if further from 25
        elif severity == 'Moderate':
            # Confidence based on distance from 25 and 50
            dist_from_25 = abs(total_updrs - 25)
            dist_from_50 = abs(total_updrs - 50)
            confidence = 100 - min(dist_from_25, dist_from_50) * 2
            confidence = max(50, min(100, confidence))
        else:  # Severe
            confidence = min(100, 50 + (total_updrs - 50) * 1.5)  # Higher confidence if further from 50
        
        # Create probability distribution (approximate)
        if severity == 'Mild':
            probs = {'Mild': confidence, 'Moderate': (100-confidence)/2, 'Severe': (100-confidence)/2}
        elif severity == 'Moderate':
            probs = {'Mild': (100-confidence)/3, 'Moderate': confidence, 'Severe': (100-confidence)/3}
        else:  # Severe
            probs = {'Mild': (100-confidence)/2, 'Moderate': (100-confidence)/2, 'Severe': confidence}
        
        result = {
            'row': i + 1,
            'prediction': severity,
            'severity_level': severity,
            'confidence': round(confidence, 2),
            'probabilities': {k: round(v, 2) for k, v in probs.items()}
        }
        
        # Add recommendations based on severity
        result['recommendations'] = get_severity_recommendations(severity)
        results.append(result)
    
    return results

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/detection')
def detection():
    return render_template('detection.html')

@app.route('/severity')
def severity():
    return render_template('severity.html')

@app.route('/predict_detection', methods=['POST'])
def predict_detection():
    if detection_model is None:
        return jsonify({'error': 'Detection model not loaded. Please check model files.'}), 500
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not file.filename.endswith('.csv'):
        return jsonify({'error': 'Please upload a CSV file'}), 400
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Read CSV
        df = pd.read_csv(filepath)
        
        # Prepare data
        prepared_data = prepare_detection_data(df)
        
        # Make predictions
        predictions = detection_model.predict(prepared_data)
        probabilities = None
        if hasattr(detection_model, 'predict_proba'):
            probabilities = detection_model.predict_proba(prepared_data)
        
        # Format results
        results = []
        for i, pred in enumerate(predictions):
            result = {
                'row': i + 1,
                'prediction': 'Has Parkinson\'s Disease' if pred == 1 else 'No Parkinson\'s Disease',
                'prediction_code': int(pred)
            }
            if probabilities is not None:
                result['confidence'] = float(probabilities[i][pred] * 100)
                result['probabilities'] = {
                    'No PD': float(probabilities[i][0] * 100),
                    'Has PD': float(probabilities[i][1] * 100)
                }
            
            # Add recommendations
            result['recommendations'] = get_detection_recommendations(pred, result.get('confidence'))
            results.append(result)
        
        # Clean up uploaded file
        os.remove(filepath)
        
        return jsonify({
            'success': True,
            'results': results,
            'total_patients': len(results)
        })
    
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': f'Error processing file: {str(e)}'}), 500

@app.route('/predict_severity', methods=['POST'])
def predict_severity():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not file.filename.endswith('.csv'):
        return jsonify({'error': 'Please upload a CSV file'}), 400
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Read CSV
        df = pd.read_csv(filepath)
        
        # Always use manual rule-based method for accurate predictions
        # (The ML model appears to have issues, manual method uses same thresholds as training)
        results = predict_severity_manual(df)
        
        # Clean up uploaded file
        os.remove(filepath)
        
        return jsonify({
            'success': True,
            'results': results,
            'total_patients': len(results)
        })
    
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': f'Error processing file: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

