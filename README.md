# Chest Disease Diagnosis Chatbot

An AI-powered chatbot application that diagnoses chest diseases (COVID-19, Pneumonia, Tuberculosis, Normal) based on patient symptoms and chest X-ray images.

## Features

- **Interactive Chatbot**: Asks patients about their name, age, medical history, and symptoms
- **Symptom-based Analysis**: Attempts to diagnose based on symptoms and medical history
- **X-ray Image Analysis**: Uses a deep learning model (MobileNetV2) to analyze chest X-ray images
- **Clean, Modern UI**: Professional and user-friendly interface
- **Real-time Diagnosis**: Instant predictions with confidence scores and recommendations

## Prerequisites

- Python 3.8 or higher (Python 3.13 recommended)
- TensorFlow 2.20.0 or higher (for Python 3.13 compatibility)
- Flask
- All dependencies listed in `requirements.txt`

## Installation

1. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train and save the model**:
   - Open `chest-x-ray-diagnosis-95-accuracy.ipynb` in Jupyter
   - Run all cells to train the model
   - The model will be saved as `chest_disease_model.h5` (cell added at the end)

3. **Ensure the model file exists**:
   - The model file `chest_disease_model.h5` should be in the root directory
   - If you've already trained the model, make sure it's saved in the correct location

## Running the Application

1. **Start the Flask server**:
   ```bash
   python app.py
   ```

2. **Open your browser**:
   - Navigate to `http://localhost:5000`
   - The chatbot interface will be displayed

## Usage

1. **Chat Flow**:
   - The bot will ask for your name
   - Then your age
   - Previous medical conditions
   - Current symptoms

2. **Diagnosis Options**:
   - **Symptom-based**: The bot attempts to diagnose based on symptoms
   - **X-ray Analysis**: If symptom-based diagnosis is uncertain, upload a chest X-ray image

3. **Upload X-ray**:
   - Click the "Upload Chest X-Ray Image" button
   - Select an image file (JPG, PNG, JPEG supported)
   - Wait for the analysis to complete
   - View the diagnosis with confidence score and recommendations

## Model Information

- **Architecture**: MobileNetV2 (Transfer Learning)
- **Input Size**: 224x224x3
- **Classes**: COVID19, NORMAL, PNEUMONIA, TURBERCULOSIS
- **Accuracy**: ~92% on test set

## File Structure

```
.
├── app.py                          # Flask backend server
├── chest_disease_model.h5          # Trained model (generated after training)
├── requirements.txt                # Python dependencies
├── static/
│   ├── index.html                 # Frontend HTML
│   ├── style.css                  # Styling
│   └── script.js                  # Frontend JavaScript
├── uploads/                        # Uploaded X-ray images (created automatically)
└── chest-x-ray-diagnosis-95-accuracy.ipynb  # Model training notebook
```

## Important Notes

- **Medical Disclaimer**: This application is for educational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare professionals for medical concerns.

- **Model Training**: Make sure to train the model using the notebook before running the application. The model file (`chest_disease_model.h5`) must exist in the root directory.

## Troubleshooting

1. **Model not found error**:
   - Ensure you've trained and saved the model
   - Check that `chest_disease_model.h5` exists in the root directory

2. **Import errors**:
   - Make sure all dependencies are installed: `pip install -r requirements.txt`

3. **Port already in use**:
   - Change the port in `app.py` (line: `app.run(debug=True, port=5000)`)

## License

This project is for educational purposes only.

