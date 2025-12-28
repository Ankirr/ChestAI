"""
Setup script for Chest Disease Diagnosis Chatbot
This script helps set up the environment and check dependencies
"""

import os
import sys

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = {
        'flask': 'Flask',
        'flask_cors': 'flask-cors',
        'tensorflow': 'TensorFlow',
        'numpy': 'NumPy',
        'PIL': 'Pillow',
        'werkzeug': 'Werkzeug'
    }
    
    missing_packages = []
    for module, package_name in required_packages.items():
        try:
            __import__(module)
            print(f"✓ {package_name} is installed")
        except ImportError:
            print(f"✗ {package_name} is NOT installed")
            missing_packages.append(package_name)
    
    if missing_packages:
        print(f"\nPlease install missing packages:")
        print(f"pip install {' '.join(missing_packages)}")
        print(f"\nOr install all requirements:")
        print(f"pip install -r requirements.txt")
        return False
    else:
        print("\n✓ All dependencies are installed!")
        return True

def check_model():
    """Check if model file exists"""
    model_path = 'chest_disease_model.h5'
    if os.path.exists(model_path):
        print(f"✓ Model file found: {model_path}")
        return True
    else:
        print(f"✗ Model file not found: {model_path}")
        print("  Please train the model using the notebook and save it as 'chest_disease_model.h5'")
        return False

def check_directories():
    """Create necessary directories"""
    directories = ['static', 'uploads']
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✓ Created directory: {directory}")
        else:
            print(f"✓ Directory exists: {directory}")

def main():
    print("=" * 50)
    print("Chest Disease Diagnosis Chatbot - Setup")
    print("=" * 50)
    print("\n1. Checking dependencies...")
    deps_ok = check_dependencies()
    
    print("\n2. Checking directories...")
    check_directories()
    
    print("\n3. Checking model file...")
    model_ok = check_model()
    
    print("\n" + "=" * 50)
    if deps_ok and model_ok:
        print("✓ Setup complete! You can now run: python app.py")
    elif deps_ok:
        print("⚠ Dependencies OK, but model file is missing.")
        print("  Train the model first, then run: python app.py")
    else:
        print("⚠ Please install missing dependencies first.")
    print("=" * 50)

if __name__ == '__main__':
    main()

