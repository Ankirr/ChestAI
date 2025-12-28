from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os
from werkzeug.utils import secure_filename
import re

app = Flask(__name__, static_folder='static')
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
MODEL_PATH = 'chest_disease_model.h5'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create uploads directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model
model = None
CLASS_NAMES = ['COVID19', 'NORMAL', 'PNEUMONIA', 'TURBERCULOSIS']

def load_model():
    global model
    if model is None:
        try:
            model = tf.keras.models.load_model(MODEL_PATH)
            print(f"Model loaded successfully from {MODEL_PATH}")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Please make sure the model file exists. You may need to train and save the model first.")
    return model

# Symptom-based diagnosis rules
SYMPTOM_KEYWORDS = {
    'COVID19': ['fever', 'cough', 'shortness of breath', 'fatigue', 'loss of taste', 'loss of smell', 'sore throat', 'headache', 'body aches', 'nasal congestion', 'nausea', 'diarrhea'],
    'PNEUMONIA': ['cough', 'fever', 'chills', 'shortness of breath', 'chest pain', 'fatigue', 'sweating', 'rapid breathing', 'phlegm', 'mucus', 'chest discomfort', 'difficulty breathing'],
    'TURBERCULOSIS': ['persistent cough', 'coughing blood', 'chest pain', 'weight loss', 'fatigue', 'fever', 'night sweats', 'loss of appetite', 'chronic cough', 'blood in sputum', 'weakness']
}

# Common questions and answers
COMMON_QUESTIONS = {
    'what is pneumonia': 'Pneumonia is an infection that inflames the air sacs in one or both lungs. The air sacs may fill with fluid or pus, causing cough with phlegm or pus, fever, chills, and difficulty breathing.',
    'what is covid': 'COVID-19 is a respiratory illness caused by the coronavirus SARS-CoV-2. Symptoms can include fever, cough, shortness of breath, fatigue, and loss of taste or smell.',
    'what is tuberculosis': 'Tuberculosis (TB) is a bacterial infection that mainly affects the lungs. It can cause persistent cough, chest pain, coughing up blood, weight loss, and night sweats.',
    'how long does pneumonia last': 'Pneumonia symptoms can last from a few days to a week or more. Recovery time varies depending on the severity and the patient\'s overall health.',
    'is pneumonia contagious': 'Yes, pneumonia can be contagious. Bacterial and viral pneumonia can spread through droplets when an infected person coughs or sneezes.',
    'how is pneumonia treated': 'Pneumonia is typically treated with antibiotics (for bacterial), antivirals (for viral), rest, and plenty of fluids. Severe cases may require hospitalization.',
    'how is covid treated': 'COVID-19 treatment depends on severity. Mild cases may only need rest and over-the-counter medications. Severe cases may require antiviral medications, steroids, or hospitalization.',
    'how is tuberculosis treated': 'Tuberculosis requires a long course of antibiotics, typically 6-9 months. It\'s important to complete the full treatment to prevent drug resistance.',
    'when should i see a doctor': 'You should see a doctor if you have persistent symptoms, high fever, difficulty breathing, chest pain, or if symptoms worsen. For emergencies, seek immediate medical attention.',
    'what are the symptoms of chest disease': 'Common symptoms include persistent cough, chest pain, shortness of breath, fever, fatigue, coughing up blood or phlegm, and difficulty breathing.',
    'can i prevent chest diseases': 'Yes, you can reduce risk by not smoking, getting vaccinated (flu, pneumonia, COVID-19), practicing good hygiene, maintaining a healthy lifestyle, and avoiding exposure to pollutants.',
    'what causes chest pain': 'Chest pain can be caused by various conditions including heart problems, lung issues, muscle strains, anxiety, or digestive problems. It\'s important to get it evaluated by a healthcare professional.',
    'help': 'I\'m here to help! I can ask you about your symptoms, answer general questions about chest diseases, and analyze X-ray images if you have them. What would you like to know?',
    'hello': 'Hello! I\'m here to help diagnose chest diseases. I\'ll ask you some questions about your symptoms and can analyze X-ray images. How can I help you today?',
    'hi': 'Hi! I\'m a medical assistant for chest disease diagnosis. I can help by asking about your symptoms and analyzing X-ray images. What\'s your name?'
}

def check_common_question(message):
    """Check if message is a common question"""
    message_lower = message.lower().strip()
    
    # Direct matches
    if message_lower in COMMON_QUESTIONS:
        return COMMON_QUESTIONS[message_lower]
    
    # Partial matches
    for question, answer in COMMON_QUESTIONS.items():
        if question in message_lower or message_lower in question:
            return answer
    
    # Keyword-based matching
    if any(word in message_lower for word in ['what is', 'tell me about', 'explain']):
        if 'pneumonia' in message_lower:
            return COMMON_QUESTIONS['what is pneumonia']
        elif 'covid' in message_lower or 'coronavirus' in message_lower:
            return COMMON_QUESTIONS['what is covid']
        elif 'tuberculosis' in message_lower or 'tb' in message_lower:
            return COMMON_QUESTIONS['what is tuberculosis']
    
    if any(word in message_lower for word in ['how long', 'duration', 'last']):
        if 'pneumonia' in message_lower:
            return COMMON_QUESTIONS['how long does pneumonia last']
    
    if any(word in message_lower for word in ['contagious', 'spread', 'transmit']):
        if 'pneumonia' in message_lower:
            return COMMON_QUESTIONS['is pneumonia contagious']
    
    if any(word in message_lower for word in ['treat', 'treatment', 'cure', 'medication']):
        if 'pneumonia' in message_lower:
            return COMMON_QUESTIONS['how is pneumonia treated']
        elif 'covid' in message_lower:
            return COMMON_QUESTIONS['how is covid treated']
        elif 'tuberculosis' in message_lower or 'tb' in message_lower:
            return COMMON_QUESTIONS['how is tuberculosis treated']
    
    if any(word in message_lower for word in ['when', 'should i', 'see doctor', 'visit doctor', 'emergency']):
        return COMMON_QUESTIONS['when should i see a doctor']
    
    if any(word in message_lower for word in ['symptom', 'sign', 'indication']):
        return COMMON_QUESTIONS['what are the symptoms of chest disease']
    
    if any(word in message_lower for word in ['prevent', 'prevention', 'avoid', 'reduce risk']):
        return COMMON_QUESTIONS['can i prevent chest diseases']
    
    if 'chest pain' in message_lower and any(word in message_lower for word in ['what', 'cause', 'why']):
        return COMMON_QUESTIONS['what causes chest pain']
    
    return None

def get_next_question_prompt(current_step):
    """Get the next question prompt based on current step"""
    prompts = {
        'medical_history': "Do you have any previous medical conditions?",
        'symptoms': "What symptoms are you currently experiencing?",
        'symptom_duration': "How long have you been experiencing these symptoms?",
        'fever_info': "Do you have a fever?",
        'breathing_info': "How is your breathing?"
    }
    return prompts.get(current_step, "How can I help you?")

def analyze_symptoms(symptoms_text, age, medical_history, additional_info=None):
    """Enhanced symptom analysis with more detailed evaluation"""
    symptoms_lower = symptoms_text.lower()
    scores = {'COVID19': 0, 'PNEUMONIA': 0, 'TURBERCULOSIS': 0, 'NORMAL': 0}
    
    # Check for keyword matches
    for disease, keywords in SYMPTOM_KEYWORDS.items():
        for keyword in keywords:
            if keyword in symptoms_lower:
                scores[disease] += 1
                # Give more weight to specific symptoms
                if keyword in ['coughing blood', 'blood in sputum', 'loss of taste', 'loss of smell']:
                    scores[disease] += 1
    
    # Age-based adjustments
    if age:
        if age > 60:
            scores['PNEUMONIA'] += 1
            scores['TURBERCULOSIS'] += 1
        if age < 5:
            scores['PNEUMONIA'] += 1
    
    # Medical history adjustments
    if medical_history and medical_history.lower() != 'none':
        history_lower = medical_history.lower()
        if 'diabetes' in history_lower or 'diabetic' in history_lower:
            scores['PNEUMONIA'] += 1
        if 'hiv' in history_lower or 'immunocompromised' in history_lower or 'immune' in history_lower:
            scores['TURBERCULOSIS'] += 1
            scores['PNEUMONIA'] += 1
        if 'lung' in history_lower or 'respiratory' in history_lower or 'asthma' in history_lower:
            scores['PNEUMONIA'] += 1
        if 'heart' in history_lower or 'cardiac' in history_lower:
            scores['PNEUMONIA'] += 0.5
    
    # Additional info analysis
    if additional_info:
        info_lower = additional_info.lower()
        if 'fever' in info_lower or 'temperature' in info_lower:
            if 'high' in info_lower or '101' in info_lower or '102' in info_lower:
                scores['PNEUMONIA'] += 1
                scores['COVID19'] += 1
        if 'difficulty breathing' in info_lower or 'cannot breathe' in info_lower:
            scores['PNEUMONIA'] += 2
            scores['COVID19'] += 1
        if 'chest pain' in info_lower:
            scores['PNEUMONIA'] += 1
            scores['TURBERCULOSIS'] += 1
    
    max_score = max(scores.values())
    if max_score == 0:
        return None, "Based on the symptoms provided, I cannot make a confident diagnosis. Please upload an X-ray image for accurate diagnosis."
    
    predicted_disease = max(scores, key=scores.get)
    confidence = "low" if max_score <= 2 else "medium" if max_score <= 4 else "high"
    
    return predicted_disease, confidence

def preprocess_image(image):
    """Preprocess image for model prediction"""
    # Resize to 224x224
    image = image.resize((224, 224))
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    # Convert to array and normalize
    image_array = np.array(image) / 255.0
    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    response = send_from_directory('static', 'index.html')
    response.headers['Content-Type'] = 'text/html; charset=utf-8'
    return response

@app.route('/style.css')
def style_css():
    response = send_from_directory('static', 'style.css')
    response.headers['Content-Type'] = 'text/css; charset=utf-8'
    return response

@app.route('/script.js')
def script_js():
    response = send_from_directory('static', 'script.js')
    response.headers['Content-Type'] = 'application/javascript; charset=utf-8'
    return response

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    message = data.get('message', '').strip()
    session_data = data.get('session_data', {})
    
    # Initialize session data
    if not session_data:
        session_data = {
            'step': 'name',
            'name': None,
            'age': None,
            'medical_history': None,
            'symptoms': None,
            'symptom_duration': None,
            'fever_info': None,
            'breathing_info': None,
            'question_count': 0,
            'diagnosis_attempted': False,
            'conversation_mode': 'normal',  # 'normal' or 'qa' for question-answer mode
            'conversation_history': [],  # Store conversation history for context
            'all_symptoms_mentioned': [],  # Track all symptoms mentioned
            'follow_up_questions': []  # Track follow-up questions
        }
    
    # Add current message to conversation history
    if message:
        session_data['conversation_history'].append({'role': 'user', 'content': message})
    
    response = {'message': '', 'session_data': session_data, 'requires_image': False}
    
    # Extract symptoms from message for better tracking
    symptoms_keywords = ['cough', 'fever', 'chest pain', 'shortness of breath', 'fatigue', 'difficulty breathing', 
                        'sore throat', 'headache', 'body aches', 'nausea', 'diarrhea', 'chills', 'sweating',
                        'rapid breathing', 'phlegm', 'mucus', 'weight loss', 'night sweats', 'loss of appetite',
                        'coughing blood', 'blood in sputum', 'loss of taste', 'loss of smell', 'nasal congestion']
    
    message_lower = message.lower()
    for symptom in symptoms_keywords:
        if symptom in message_lower and symptom not in session_data.get('all_symptoms_mentioned', []):
            session_data.setdefault('all_symptoms_mentioned', []).append(symptom)
    
    # Check if this is a general question (can interrupt flow)
    question_answer = check_common_question(message)
    if question_answer:
        # Allow questions to interrupt the flow if they're clearly questions
        is_question = any(word in message_lower for word in ['what', 'how', 'tell', 'explain', 'when', 'why', 'can', 'is', 'are', 'does', 'will', 'should'])
        # Also check if we're in a state where questions make sense
        in_qa_mode = session_data.get('conversation_mode') == 'qa'
        in_final_steps = session_data.get('step') in ['complete', 'request_image', 'conversational']
        
        if is_question or in_qa_mode or in_final_steps:
            response['message'] = question_answer
            # Remember context from conversation
            if session_data.get('name'):
                response['message'] = response['message'].replace('you', session_data['name']).replace('You', session_data['name'])
            
            if not in_final_steps and session_data.get('step') not in ['name', 'age']:
                response['message'] += "\n\nLet's continue with your diagnosis. " + get_next_question_prompt(session_data.get('step'))
            else:
                response['message'] += "\n\nIs there anything else you'd like to know, or would you like to continue with the diagnosis?"
            session_data['conversation_mode'] = 'qa'
            session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
            return jsonify(response)
    
    # Reset conversation mode if user wants to continue diagnosis
    if any(word in message_lower for word in ['continue', 'diagnosis', 'symptoms', 'start', 'begin', 'yes', 'sure', 'ok']) and session_data.get('conversation_mode') == 'qa':
        session_data['conversation_mode'] = 'normal'
        if session_data.get('step') == 'complete':
            response['message'] = "Sure! Let's continue. Do you have a chest X-ray image you'd like me to analyze?"
            response['requires_image'] = True
            session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
            return jsonify(response)
    
    # Handle conversational mode - allow free-flowing conversation
    if session_data.get('conversation_mode') == 'qa' and session_data.get('step') in ['complete', 'request_image', 'conversational']:
        # Check if user is providing additional information
        if any(symptom in message_lower for symptom in symptoms_keywords):
            # User is providing symptom information
            if not session_data.get('symptoms'):
                session_data['symptoms'] = message
                session_data['step'] = 'symptom_duration'
                response['message'] = "Thank you for that information. How long have you been experiencing these symptoms?"
            else:
                # Add to existing symptoms
                existing_symptoms = session_data.get('symptoms', '')
                session_data['symptoms'] = existing_symptoms + " " + message
                response['message'] = "I've noted that. Is there anything else about your symptoms you'd like to tell me?"
                session_data['step'] = 'conversational'
        else:
            # Continue Q&A mode
            qa_answer = check_common_question(message)
            if qa_answer:
                response['message'] = qa_answer
            else:
                response['message'] = "I understand. Is there anything else you'd like to know, or would you like to provide more information about your symptoms?"
        
        session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
        return jsonify(response)
    
    # Conversation flow
    if session_data['step'] == 'name':
        if message:
            session_data['name'] = message
            session_data['step'] = 'age'
            response['message'] = f"Nice to meet you, {message}! I'm here to help assess your chest health. To provide the best assistance, I'll need to ask you a few questions. How old are you?"
            session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
        else:
            response['message'] = "Hello! I'm here to help diagnose chest diseases. I'll ask you some questions about your symptoms and can analyze X-ray images if needed. What's your name?"
            session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
    
    elif session_data['step'] == 'age':
        # Try to extract age from message
        age_match = None
        try:
            age_match = int(message)
        except ValueError:
            # Try to find age in text
            import re
            age_pattern = r'\b(\d{1,3})\b'
            matches = re.findall(age_pattern, message)
            if matches:
                try:
                    age_match = int(matches[0])
                except ValueError:
                    pass
        
        if age_match and 0 < age_match < 150:
            session_data['age'] = age_match
            session_data['step'] = 'medical_history'
            response['message'] = "Thank you. Do you have any previous medical conditions or chronic illnesses? (e.g., diabetes, heart disease, asthma, COPD, or type 'none' if you don't have any)"
            session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
        else:
            response['message'] = "Please enter your age as a number (e.g., 25, 45, etc.)."
            session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
    
    elif session_data['step'] == 'medical_history':
        if message_lower in ['none', 'no', 'n/a', 'na', 'nothing', "don't have", "don't have any"]:
            session_data['medical_history'] = 'None'
        else:
            session_data['medical_history'] = message
        session_data['step'] = 'symptoms'
        session_data['question_count'] = 1
        response['message'] = "Thank you. Now, let's talk about your symptoms. What symptoms are you currently experiencing? Please describe them in detail (e.g., cough, fever, chest pain, shortness of breath, etc.)."
        session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
    
    elif session_data['step'] == 'symptoms':
        if not session_data.get('symptoms'):
            session_data['symptoms'] = message
            session_data['step'] = 'symptom_duration'
            session_data['question_count'] += 1
            response['message'] = "I understand. How long have you been experiencing these symptoms? (e.g., '3 days', '1 week', '2 weeks', etc.)"
            session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
        else:
            # User is providing additional symptom information
            session_data['symptoms'] = session_data['symptoms'] + " " + message
            response['message'] = "I've noted that. How long have you been experiencing these symptoms?"
            session_data['step'] = 'symptom_duration'
            session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
        
    elif session_data['step'] == 'symptom_duration':
        session_data['symptom_duration'] = message
        session_data['step'] = 'fever_info'
        session_data['question_count'] += 1
        response['message'] = "Do you have a fever? If yes, what's your temperature or how would you describe it? (e.g., 'yes, 101°F', 'mild fever', 'no fever', etc.)"
        session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
    
    elif session_data['step'] == 'fever_info':
        session_data['fever_info'] = message
        session_data['step'] = 'breathing_info'
        session_data['question_count'] += 1
        response['message'] = "How is your breathing? Are you experiencing any shortness of breath, difficulty breathing, or chest discomfort? Please describe."
        session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
    
    elif session_data['step'] == 'breathing_info':
        session_data['breathing_info'] = message
        session_data['step'] = 'analyzing'
        session_data['diagnosis_attempted'] = True
        session_data['question_count'] += 1
        
        # Combine all symptom information from conversation history and current data
        all_symptoms_text = f"{session_data.get('symptoms', '')} {session_data.get('fever_info', '')} {session_data.get('breathing_info', '')}"
        
        # Also include symptoms from conversation history
        if session_data.get('all_symptoms_mentioned'):
            all_symptoms_text += " " + " ".join(session_data['all_symptoms_mentioned'])
        
        # Try symptom-based diagnosis
        diagnosis, confidence_or_message = analyze_symptoms(
            all_symptoms_text, 
            session_data.get('age'), 
            session_data.get('medical_history'),
            session_data.get('breathing_info')
        )
        
        duration_note = f" You've been experiencing symptoms for {session_data.get('symptom_duration', 'some time')}."
        name_ref = f", {session_data.get('name')}" if session_data.get('name') else ""
        
        if diagnosis:
            session_data['step'] = 'complete'
            response['message'] = f"Thank you{name_ref} for providing all that information.{duration_note}\n\nBased on your symptoms, age, and medical history, I suspect you might have {diagnosis.upper()} (confidence: {confidence_or_message}).\n\nFor a more accurate diagnosis, I strongly recommend uploading a chest X-ray image. An X-ray analysis will provide much better accuracy than symptom-based assessment alone.\n\nWould you like to upload your chest X-ray image now?"
            response['requires_image'] = True
        else:
            session_data['step'] = 'request_image'
            response['message'] = f"Thank you{name_ref} for all the information.{duration_note}\n\n{confidence_or_message}\n\nAn X-ray image analysis would be very helpful for an accurate diagnosis. Do you have a chest X-ray image you can upload?"
            response['requires_image'] = True
        
        session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
    
    elif session_data['step'] == 'request_image':
        if message_lower in ['yes', 'y', 'ok', 'sure', 'upload', 'i have', 'here', 'i do']:
            response['message'] = "Great! Please click the 'Upload Chest X-Ray Image' button above to upload your X-ray. I'll analyze it and provide you with a detailed diagnosis."
            response['requires_image'] = True
            session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
        elif message_lower in ['no', 'n', "don't", "don't have", 'not available', "i don't"]:
            name_ref = f", {session_data.get('name')}" if session_data.get('name') else ""
            response['message'] = f"I understand{name_ref}. Without an X-ray image, I can only provide a symptom-based assessment. Based on what you've told me, I recommend consulting with a healthcare professional as soon as possible for a proper examination and diagnosis.\n\nIs there anything else you'd like to know about chest diseases or your symptoms?"
            session_data['conversation_mode'] = 'qa'
            session_data['step'] = 'conversational'
            session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
        else:
            # Check if it's a question
            qa_answer = check_common_question(message)
            if qa_answer:
                response['message'] = qa_answer + "\n\nDo you have an X-ray image you'd like to upload, or would you like to ask another question?"
            else:
                response['message'] = "I understand. If you have an X-ray image available later, you can upload it for a more accurate diagnosis. Otherwise, I recommend consulting with a healthcare professional. Is there anything else I can help you with?"
            session_data['conversation_mode'] = 'qa'
            session_data['step'] = 'conversational'
            session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
    
    elif session_data['step'] == 'analyzing':
        response['message'] = "I'm analyzing your information. Please wait..."
        session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
    
    elif session_data['step'] == 'complete':
        # Check if it's a question or request to upload
        if any(word in message_lower for word in ['yes', 'y', 'upload', 'ok', 'sure', 'here', 'i do']):
            response['message'] = "Please click the 'Upload Chest X-Ray Image' button above to upload your X-ray image."
            response['requires_image'] = True
            session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
        else:
            # Check if it's a general question
            qa_answer = check_common_question(message)
            if qa_answer:
                response['message'] = qa_answer + "\n\nWould you like to upload an X-ray image, or do you have other questions?"
            else:
                name_ref = f", {session_data.get('name')}" if session_data.get('name') else ""
                response['message'] = f"Your symptom assessment is complete{name_ref}. Would you like to upload an X-ray image for more accurate diagnosis, or do you have any other questions?"
            session_data['conversation_mode'] = 'qa'
            session_data['step'] = 'conversational'
            session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
    
    elif session_data['step'] == 'conversational':
        # Free-flowing conversation mode
        qa_answer = check_common_question(message)
        if qa_answer:
            response['message'] = qa_answer
        elif any(symptom in message_lower for symptom in symptoms_keywords):
            # User is providing additional symptom information
            if not session_data.get('symptoms'):
                session_data['symptoms'] = message
            else:
                session_data['symptoms'] = session_data['symptoms'] + " " + message
            response['message'] = "I've noted that additional information. Is there anything else you'd like to tell me about your symptoms or condition?"
        else:
            name_ref = f", {session_data.get('name')}" if session_data.get('name') else ""
            response['message'] = f"I understand{name_ref}. Is there anything else you'd like to know, or would you like to provide more information about your symptoms?"
        session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
    
    else:
        # Default response - check if it's a question
        qa_answer = check_common_question(message)
        if qa_answer:
            response['message'] = qa_answer + "\n\nWould you like to start a diagnosis session? Just tell me your name to begin."
        else:
            response['message'] = "I'm here to help with chest disease diagnosis. You can ask me general questions, or we can start a diagnosis session. What would you like to do?"
        session_data['conversation_mode'] = 'qa'
        session_data['conversation_history'].append({'role': 'bot', 'content': response['message']})
    
    return jsonify(response)

@app.route('/api/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        try:
            # Load model
            model = load_model()
            if model is None:
                return jsonify({'error': 'Model not available. Please train and save the model first.'}), 500
            
            # Read and preprocess image
            image_bytes = file.read()
            image = Image.open(io.BytesIO(image_bytes))
            image_array = preprocess_image(image)
            
            # Make prediction
            predictions = model.predict(image_array, verbose=0)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            predicted_class = CLASS_NAMES[predicted_class_idx]
            
            # Get all predictions
            all_predictions = {
                CLASS_NAMES[i]: float(predictions[0][i]) 
                for i in range(len(CLASS_NAMES))
            }
            
            # Save file
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            image.save(filepath)
            
            # Generate recommendation message
            confidence_percent = confidence * 100
            recommendation = generate_recommendation(predicted_class, confidence_percent)
            
            return jsonify({
                'prediction': predicted_class,
                'confidence': confidence_percent,
                'all_predictions': all_predictions,
                'recommendation': recommendation
            })
        
        except Exception as e:
            return jsonify({'error': f'Error processing image: {str(e)}'}), 500
    
    return jsonify({'error': 'Invalid file type. Please upload a valid image file.'}), 400

def generate_recommendation(disease, confidence):
    """Generate recommendation based on diagnosis"""
    recommendations = {
        'COVID19': "Please consult with a healthcare provider immediately. Follow COVID-19 protocols and consider testing. Isolate yourself and monitor your symptoms closely.",
        'PNEUMONIA': "Pneumonia requires medical attention. Please consult with a healthcare provider as soon as possible. Rest, stay hydrated, and follow your doctor's recommendations.",
        'TURBERCULOSIS': "Tuberculosis is a serious condition that requires immediate medical attention and treatment. Please consult with a healthcare provider immediately. Follow the prescribed treatment regimen completely.",
        'NORMAL': "Your chest X-ray appears normal. However, if you're experiencing symptoms, please consult with a healthcare provider for a comprehensive evaluation."
    }
    
    base_msg = recommendations.get(disease, "Please consult with a healthcare provider for proper diagnosis and treatment.")
    
    if confidence < 70:
        base_msg = f"Note: The diagnosis confidence is relatively low ({confidence:.1f}%). " + base_msg + " It's important to consult with a healthcare professional for confirmation."
    
    return base_msg

if __name__ == '__main__':
    # Try to load model on startup
    print("Starting Chest Disease Diagnosis Chatbot...")
    print("=" * 50)
    model_loaded = load_model()
    if model_loaded is None:
        print("\n[WARNING] Model could not be loaded!")
        print("The chatbot will work for symptom-based analysis,")
        print("but X-ray predictions will not be available until the model is trained and saved.")
        print("\nTo train the model:")
        print("1. Open chest-x-ray-diagnosis-95-accuracy.ipynb")
        print("2. Run all cells to train the model")
        print("3. The model will be saved as 'chest_disease_model.h5'")
        print("=" * 50)
    else:
        print("[SUCCESS] Model loaded successfully!")
        print("=" * 50)
    print("\nServer starting on http://localhost:5000")
    print("Press Ctrl+C to stop the server\n")
    app.run(debug=True, port=5000, host='0.0.0.0')

