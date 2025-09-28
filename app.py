import json
import os
import time
import requests
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS

# --- Configuration for Gemini API ---
# IMPORTANT: You MUST set the GEMINI_API_KEY environment variable before running.
# NOTE: The provided key "AIzaSyCoQtW3cm7Wd0vv8ueEae7dGLONHzNMU2c" is a placeholder
# and should be replaced with a real, secure API key in an actual environment variable.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "AIzaSyCoQtW3cm7Wd0vv8ueEae7dGLONHzNMU2c") # Using GEMINI_API_KEY for standard practice

# Define the model and base URL
MODEL_NAME = "gemini-2.5-flash-preview-05-20"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL_NAME}:generateContent?key={GEMINI_API_KEY}"

app = Flask(__name__)
# Initialize CORS to allow requests from the HTML file loaded in the browser
CORS(app)


# Helper function for exponential backoff retry logic
def fetch_gemini_with_retry(payload, max_retries=5):
    """Handles the network call to the Gemini API with exponential backoff."""
    for i in range(max_retries):
        try:
            headers = {'Content-Type': 'application/json'}
            # Set a timeout for the external request
            response = requests.post(API_URL, headers=headers, data=json.dumps(payload), timeout=45)

            # Check for rate limiting (429)
            if response.status_code == 429:
                # Add jitter (randomness) to delay
                delay = (2 ** i) * 1 + os.urandom(1)[0] / 256.0
                time.sleep(delay)
                continue

            # Raise an exception for bad status codes (4xx or 5xx)
            response.raise_for_status()
            return response.json()

        except requests.exceptions.RequestException as e:
            if i == max_retries - 1:
                # If max retries reached, raise the error
                raise
            delay = (2 ** i) * 1 + os.urandom(1)[0] / 256.0
            time.sleep(delay)

    # Should not be reached if exception is raised above, but ensures exit
    raise Exception("Max retries reached for Gemini API call.")


# --- Flask Routes to Serve HTML Files ---

@app.route('/')
def index():
    """
    Serves the landing.html page when the user navigates to the root URL (http://localhost:8080/).
    """
    try:
        with open('landing.html', 'r') as f:
            html_content = f.read()
        return render_template_string(html_content)
    except FileNotFoundError:
        return render_template_string("<h1>Error: Could not find <code>landing.html</code>.</h1><p>Ensure all files are in the same folder.</p>"), 404


@app.route('/assessment')
def quiz():
    """
    Serves the index.html (the quiz page) when the user clicks the start button
    linked to the /assessment route.
    """
    try:
        with open('SkillAssessment.html', 'r') as f:
            html_content = f.read()
        return render_template_string(html_content)
    except FileNotFoundError:
        return render_template_string("<h1>Error: Could not find <code>SkillAssessment.html</code>.</h1><p>Ensure all files are in the same folder.</p>"), 404


# --- Flask Route for AI Analysis (POST Request) ---

@app.route('/analyze', methods=['POST'])
def analyze_responses():
    """Handles the POST request, calls Gemini AI, and returns personalized tips."""
    # Check for API Key availability first
    if not GEMINI_API_KEY:
         return jsonify({"success": False, "tips": "API Error: GEMINI_API_KEY is not configured on the server."}), 500

    if not request.json or 'responses' not in request.json:
        return jsonify({"error": "Invalid request format: 'responses' missing."}), 400

    user_responses = request.json['responses']

    # 1. Format the data for the AI
    prompt = "Analyze the following soft skill self-assessment responses from a high school student:\n\n"
    for skill, response in user_responses.items():
        prompt += f"- {skill}: \"{response}\"\n"

    # 2. Define the System Instruction (AI's Persona and Rules)
    # The markdown structure here is what allows the front-end to style the text effectively.
    system_prompt = (
        "You are a professional Soft Skills Coach dedicated to helping high school students prepare for college and careers. "
        "Analyze the provided soft skill quiz responses. Provide a personalized, encouraging, and constructive piece of "
        "feedback (max 250 words). **You MUST use markdown headers and lists for clear structure.** "
        "The feedback MUST cover these three areas in separate sections: "
        "1. **Your Strengths**: Acknowledge a specific strength demonstrated in the answers. "
        "2. **Area for Growth**: Politely point out one clear area for growth. "
        "3. **Actionable Tip**: Give one single, concrete, actionable tip for real-world application."
        "Finally, include a fourth section titled 'Resources for Improvement' with 1-2 video or online links related to the area for growth."
    )

    # 3. Construct the API payload
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "tools": [{"google_search": {}}]  # Enable Google Search Grounding for practical tips
    }

    try:
        # 4. Call the Gemini API with retry logic
        ai_response_json = fetch_gemini_with_retry(payload)

        # 5. Extract the generated text
        candidate = ai_response_json.get('candidates', [{}])[0]
        generated_text = candidate.get('content', {}).get('parts', [{}])[0].get('text',
                                                                                'AI failed to generate specific tips. Please review your responses.')

        return jsonify({
            "success": True,
            "tips": generated_text,
        })

    except Exception as e:
        print(f"Error during AI analysis: {e}")
        return jsonify({
            "success": False,
            "tips": "I apologize, the AI coach is currently unavailable due to a server error."
        }), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)