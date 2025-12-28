const chatMessages = document.getElementById('chatMessages');
const chatContainer = document.getElementById('chatContainer');
const userInput = document.getElementById('userInput');
const sendButton = document.getElementById('sendButton');
const fileInput = document.getElementById('fileInput');
const uploadSection = document.getElementById('uploadSection');
const loadingOverlay = document.getElementById('loadingOverlay');
const resetButton = document.getElementById('resetButton');
const attachButton = document.getElementById('attachButton');

let sessionData = {};

// Initialize
userInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});

sendButton.addEventListener('click', sendMessage);

fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        uploadImage(file);
    }
});

resetButton.addEventListener('click', resetConversation);

attachButton.addEventListener('click', () => {
    fileInput.click();
});

async function sendMessage() {
    const message = userInput.value.trim();
    if (!message) return;

    // Add user message to chat
    addMessage(message, 'user');
    userInput.value = '';

    // Show loading
    showLoading(true);

    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                message: message,
                session_data: sessionData
            })
        });

        const data = await response.json();
        sessionData = data.session_data;

        // Add bot response
        addMessage(data.message, 'bot');

        // Show/hide upload section based on response
        if (data.requires_image) {
            uploadSection.style.display = 'block';
        } else {
            uploadSection.style.display = 'none';
        }

    } catch (error) {
        console.error('Error:', error);
        console.error('Error details:', error.message);
        addMessage('Sorry, I encountered an error. Please check the browser console for details and try again.', 'bot');
    } finally {
        showLoading(false);
    }
}

async function uploadImage(file) {
    // Validate file type
    const validTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/gif', 'image/bmp'];
    if (!validTypes.includes(file.type)) {
        addMessage('Please upload a valid image file (JPG, PNG, GIF, or BMP).', 'bot');
        fileInput.value = '';
        return;
    }

    // Validate file size (16MB)
    if (file.size > 16 * 1024 * 1024) {
        addMessage('File size is too large. Please upload an image smaller than 16MB.', 'bot');
        fileInput.value = '';
        return;
    }

    // Show image preview
    showImagePreview(file);
    
    showLoading(true);
    addMessage('Uploading and analyzing your X-ray image...', 'bot');

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            displayPrediction(data);
            // Hide upload section after successful prediction
            uploadSection.style.display = 'none';
        } else {
            addMessage(`Error: ${data.error}`, 'bot');
        }
    } catch (error) {
        console.error('Error:', error);
        addMessage('Sorry, I encountered an error while processing your image. Please try again.', 'bot');
    } finally {
        showLoading(false);
        fileInput.value = '';
    }
}

function displayPrediction(data) {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message bot-message';
    
    const avatar = document.createElement('div');
    avatar.className = 'message-avatar';
    avatar.innerHTML = `
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect>
            <line x1="9" y1="9" x2="15" y2="9"></line>
            <line x1="9" y1="15" x2="15" y2="15"></line>
        </svg>
    `;
    
    const content = document.createElement('div');
    content.className = 'message-content';
    
    const predictionHTML = `
        <div class="prediction-result">
            <h3>Diagnosis Result</h3>
            <div class="diagnosis">${data.prediction}</div>
            <div class="confidence">Confidence: ${data.confidence.toFixed(1)}%</div>
            <div class="recommendation">
                <strong>Recommendation:</strong><br>
                ${data.recommendation}
            </div>
        </div>
    `;
    
    content.innerHTML = predictionHTML;
    messageDiv.appendChild(avatar);
    messageDiv.appendChild(content);
    
    chatMessages.appendChild(messageDiv);
    scrollToBottom();
}

function addMessage(text, sender) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${sender}-message`;
    
    const avatar = document.createElement('div');
    avatar.className = 'message-avatar';
    
    if (sender === 'user') {
        avatar.innerHTML = `
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
                <circle cx="12" cy="7" r="4"></circle>
            </svg>
        `;
    } else {
        avatar.innerHTML = `
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect>
                <line x1="9" y1="9" x2="15" y2="9"></line>
                <line x1="9" y1="15" x2="15" y2="15"></line>
            </svg>
        `;
    }
    
    const content = document.createElement('div');
    content.className = 'message-content';
    
    // Handle line breaks and format text
    const lines = text.split('\n');
    lines.forEach((line, index) => {
        if (line.trim()) {
            const paragraph = document.createElement('p');
            paragraph.textContent = line;
            paragraph.style.marginBottom = index < lines.length - 1 ? '8px' : '0';
            content.appendChild(paragraph);
        } else if (index < lines.length - 1) {
            const br = document.createElement('br');
            content.appendChild(br);
        }
    });
    
    messageDiv.appendChild(avatar);
    messageDiv.appendChild(content);
    
    chatMessages.appendChild(messageDiv);
    scrollToBottom();
}

function scrollToBottom() {
    // Scroll the chat container to bottom after DOM updates
    setTimeout(() => {
        if (chatContainer) {
            chatContainer.scrollTop = chatContainer.scrollHeight;
        }
    }, 0);
}

function showLoading(show) {
    loadingOverlay.style.display = show ? 'flex' : 'none';
}

function showImagePreview(file) {
    const reader = new FileReader();
    reader.onload = function(e) {
        const messageDiv = document.createElement('div');
        messageDiv.className = 'message user-message';
        
        const avatar = document.createElement('div');
        avatar.className = 'message-avatar';
        avatar.innerHTML = `
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
                <circle cx="12" cy="7" r="4"></circle>
            </svg>
        `;
        
        const content = document.createElement('div');
        content.className = 'message-content';
        content.style.padding = '8px';
        
        const img = document.createElement('img');
        img.src = e.target.result;
        img.style.maxWidth = '200px';
        img.style.borderRadius = '6px';
        img.style.display = 'block';
        img.style.border = '1px solid #404040';
        
        const fileName = document.createElement('div');
        fileName.textContent = file.name;
        fileName.style.fontSize = '12px';
        fileName.style.marginTop = '6px';
        fileName.style.color = '#b0b0b0';
        
        content.appendChild(img);
        content.appendChild(fileName);
        messageDiv.appendChild(avatar);
        messageDiv.appendChild(content);
        
        chatMessages.appendChild(messageDiv);
        scrollToBottom();
    };
    reader.readAsDataURL(file);
}

function resetConversation() {
    if (confirm('Are you sure you want to start a new conversation? This will clear the current chat.')) {
        sessionData = {};
        chatMessages.innerHTML = `
            <div class="message bot-message">
                <div class="message-avatar">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect>
                        <line x1="9" y1="9" x2="15" y2="9"></line>
                        <line x1="9" y1="15" x2="15" y2="15"></line>
                    </svg>
                </div>
                <div class="message-content">
                    <p>Hello! I'm here to help diagnose chest diseases. I'll ask you a few questions about your symptoms, and if needed, analyze your chest X-ray image. What's your name?</p>
                </div>
            </div>
        `;
        uploadSection.style.display = 'none';
        fileInput.value = '';
        userInput.focus();
    }
}

