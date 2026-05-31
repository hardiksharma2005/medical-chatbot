from flask import Flask, render_template, request
from src.agents import run_medical_agent
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("chat.html")

@app.route("/get", methods=["POST"])
def chat():
    user_msg = request.form.get("msg", "").strip()
    if not user_msg:
        return "Please enter a question."
    try:
        response = run_medical_agent(user_msg)
        return response
    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    print("[startup] MediBot Multi-Agent running at http://localhost:8081")
    app.run(host="0.0.0.0", port=8081, debug=True)
