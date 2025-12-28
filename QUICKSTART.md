# Quick Start Guide

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: If you're using Python 3.13, TensorFlow 2.20.0 will be installed automatically (already updated in requirements.txt).

Or run the setup script to check everything:
```bash
python setup.py
```

## Step 2: Train the Model (if not already done)

1. Open `chest-x-ray-diagnosis-95-accuracy.ipynb` in Jupyter Notebook
2. Make sure the dataset path is correct (should be `Dataset/Chest X_Ray Dataset`)
3. Run all cells to train the model
4. The model will be automatically saved as `chest_disease_model.h5` at the end

**Note**: If you're running on Kaggle, uncomment the Kaggle paths in the notebook cells.

## Step 3: Run the Application

```bash
python app.py
```

The server will start on `http://localhost:5000`

## Step 4: Use the Chatbot

1. Open your browser and go to `http://localhost:5000`
2. The chatbot will ask you:
   - Your name
   - Your age
   - Previous medical conditions
   - Your symptoms
3. Based on your answers, it will either:
   - Provide a symptom-based diagnosis, OR
   - Ask you to upload a chest X-ray image for analysis
4. If you upload an X-ray, the AI model will analyze it and provide a diagnosis with confidence score

## Troubleshooting

### Model not found
- Make sure you've trained the model and saved it as `chest_disease_model.h5`
- The file should be in the same directory as `app.py`

### Port already in use
- Change the port in `app.py`: `app.run(debug=True, port=5001)`

### Import errors
- Make sure all dependencies are installed: `pip install -r requirements.txt`

### Dataset path issues
- Update the `base_path` in the notebook to match your dataset location
- Default path: `Dataset/Chest X_Ray Dataset`

## Features

✅ Interactive chatbot interface  
✅ Symptom-based diagnosis  
✅ X-ray image analysis  
✅ Real-time predictions  
✅ Confidence scores  
✅ Medical recommendations  
✅ Clean, modern UI  

## Important Notes

⚠️ **Medical Disclaimer**: This application is for educational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare professionals for medical concerns.

