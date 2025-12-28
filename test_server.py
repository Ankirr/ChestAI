"""
Quick test script to verify Flask is serving static files correctly
"""
from flask import Flask, send_from_directory
import os

app = Flask(__name__, static_folder='static')

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/style.css')
def style():
    return send_from_directory('static', 'style.css')

@app.route('/script.js')
def script():
    return send_from_directory('static', 'script.js')

if __name__ == '__main__':
    print("Testing static file serving...")
    print(f"Static folder exists: {os.path.exists('static')}")
    if os.path.exists('static'):
        print(f"Files in static: {os.listdir('static')}")
    print("\nStarting test server on http://localhost:5001")
    print("Open http://localhost:5001 in your browser")
    app.run(debug=True, port=5001)

