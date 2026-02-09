"""
Script to fix numpy compatibility issues with saved models.
This script attempts to load and re-save models with current numpy version.
"""
import joblib
import numpy as np
import warnings
import sys
warnings.filterwarnings('ignore')

print("=" * 60)
print("Model Compatibility Fix Script")
print("=" * 60)

# Method: Patch numpy.random._pickle before loading
def patch_numpy_random():
    """Patch numpy's random pickle module to handle compatibility"""
    try:
        import numpy.random._pickle as nrp
        
        # Create a compatible bit generator constructor
        def compatible_bitgen_ctor(bit_generator_name):
            # Return a new RandomState instead
            return np.random.RandomState()
        
        # Replace the problematic function
        if hasattr(nrp, '__bit_generator_ctor'):
            nrp.__bit_generator_ctor = compatible_bitgen_ctor
            return True
    except:
        pass
    return False

# Fix severity model
print("\n[1/2] Fixing Severity Model...")
try:
    # Try patching first
    patch_numpy_random()
    
    # Try to load
    print("   Loading model...")
    model = joblib.load('model/Parkinsons_severity.pkl')
    print("   ✓ Model loaded successfully!")
    
    # Test the model
    print("   Testing model...")
    import pandas as pd
    try:
        test_data = pd.read_csv('data/moderate_severity.csv')
        if 'total_UPDRS' in test_data.columns:
            test_data = test_data.drop(columns=['total_UPDRS'])
        
        expected_features = ['subject#', 'age', 'sex', 'test_time', 'motor_UPDRS', 
                            'Jitter(%)', 'Jitter(Abs)', 'Jitter:RAP', 'Jitter:PPQ5', 'Jitter:DDP',
                            'Shimmer', 'Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5', 'Shimmer:APQ11',
                            'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA', 'PPE']
        test_input = test_data[expected_features].iloc[:1]
        prediction = model.predict(test_input)
        print(f"   ✓ Model test passed! Prediction: {prediction[0]}")
        
        # Re-save with current numpy version
        print("   Re-saving model with current numpy version...")
        joblib.dump(model, 'model/Parkinsons_severity.pkl')
        print("   ✓ Model re-saved successfully!")
        
    except Exception as e:
        print(f"   ⚠ Could not test model: {e}")
        print("   But model was loaded - attempting to re-save anyway...")
        try:
            joblib.dump(model, 'model/Parkinsons_severity.pkl')
            print("   ✓ Model re-saved!")
        except:
            print("   ✗ Could not re-save model")

except Exception as e:
    print(f"   ✗ Failed: {e}")
    print("\n   SOLUTION:")
    print("   1. Open your Jupyter notebook (pd_model.ipynb)")
    print("   2. Re-run the cell that saves the severity model:")
    print("      joblib.dump(stack_model, 'model/Parkinsons_severity.pkl')")
    print("   3. This will save it with your current numpy version")

# Fix label encoder
print("\n[2/2] Checking Label Encoder...")
try:
    encoder = joblib.load('model/label_encoder.pkl')
    print("   ✓ Label encoder loaded successfully")
except Exception as e:
    print(f"   ⚠ Error: {e}")
    print("   Label encoder may need to be re-saved as well")

print("\n" + "=" * 60)
print("Fix script completed!")
print("=" * 60)
print("\nIf models were re-saved, try running the Flask app again:")
print("  python app.py")
print("\nIf errors persist, you may need to re-train and save the models")
print("in your Jupyter notebook with the current numpy version.")

