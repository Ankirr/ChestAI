# How to Run the Chest Disease Diagnosis Chatbot

## Quick Start (3 Steps)

### Step 1: Install Dependencies (if not already done)
```bash
pip install -r requirements.txt
```

### Step 2: Run the Application
```bash
python app.py
```

### Step 3: Open in Browser
Open your web browser and go to:
```
http://localhost:5000
```

## Detailed Instructions

### Option A: Run Without Model (Symptom Analysis Only)

If you haven't trained the model yet, you can still run the app:

1. **Open terminal/command prompt**
2. **Navigate to the project directory**:
   ```bash
   cd "C:\Users\ankit\Desktop\Chest disease"
   ```
3. **Run the app**:
   ```bash
   python app.py
   ```
4. **You should see**:
   ```
   Starting Chest Disease Diagnosis Chatbot...
   ==================================================
   ⚠ WARNING: Model could not be loaded!
   The chatbot will work for symptom-based analysis,
   but X-ray predictions will not be available until the model is trained and saved.
   ...
   Server starting on http://localhost:5000
   ```
5. **Open your browser** and go to `http://localhost:5000`

**Note**: Without the model, you can still:
- ✅ Use the chatbot for symptom-based diagnosis
- ❌ Cannot analyze X-ray images (will show error)

### Option B: Run With Model (Full Functionality)

1. **Train the Model First**:
   - Open `chest-x-ray-diagnosis-95-accuracy.ipynb` in Jupyter Notebook
   - Make sure the dataset path is correct: `Dataset/Chest X_Ray Dataset`
   - Run all cells (this will take some time to train)
   - The model will be saved as `chest_disease_model.h5` at the end

2. **Run the App**:
   ```bash
   python app.py
   ```

3. **You should see**:
   ```
   Starting Chest Disease Diagnosis Chatbot...
   ==================================================
   Model loaded successfully from chest_disease_model.h5
   ==================================================
   Server starting on http://localhost:5000
   ```

4. **Open your browser** and go to `http://localhost:5000`

## Using the Chatbot

1. **Chat Flow**:
   - The bot will ask for your name
   - Then your age
   - Previous medical conditions
   - Your symptoms

2. **Diagnosis**:
   - The bot will analyze your symptoms
   - It may ask you to upload an X-ray image for more accurate diagnosis

3. **Upload X-ray** (if model is trained):
   - Click "Upload Chest X-Ray Image" button
   - Select an image file (JPG, PNG, JPEG)
   - Wait for analysis
   - View diagnosis with confidence score

## Troubleshooting

### Port Already in Use
If port 5000 is already in use, change it in `app.py`:
```python
app.run(debug=True, port=5001, host='0.0.0.0')
```

### Model Not Found
- Make sure you've trained the model using the notebook
- Check that `chest_disease_model.h5` exists in the project directory
- The app will still work for symptom analysis without the model

### Import Errors
```bash
pip install -r requirements.txt
```

### Browser Not Loading
- Make sure the server is running (check terminal output)
- Try `http://127.0.0.1:5000` instead of `localhost:5000`
- Check firewall settings

## Stopping the Server

Press `Ctrl+C` in the terminal where the app is running.

## Features Available

✅ Interactive chatbot interface  
✅ Symptom-based diagnosis  
✅ X-ray image analysis (requires trained model)  
✅ Real-time predictions  
✅ Confidence scores  
✅ Medical recommendations  
✅ Clean, modern UI  
✅ Reset conversation button  

