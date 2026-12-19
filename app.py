"""Web server of the Computer Engineering Data Analysis and Decision Support System.

Run:   python app.py      then open  http://127.0.0.1:5000
"""
import os

from flask import Flask, jsonify, render_template, request

from agent import DataAgent, LLMConfig, list_models
from tools import DataRegistry

try:  # optional: read LLM settings from a .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

app = Flask(__name__)
registry = DataRegistry().load()

PROVIDERS = {
    "gemini": {"label": "Google Gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "model": "gemini-3.8-flash"},
    "groq": {"label": "Groq", "base_url": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-120b"},
    "ollama": {"label": "Ollama (local, no key)", "base_url": "http://localhost:11434/v1", "model": "llama3.1"},
    "custom": {"label": "Other OpenAI-compatible API", "base_url": "", "model": ""},
}
DEFAULTS = {"provider": os.getenv("LLM_PROVIDER", "gemini"), "base_url": os.getenv("LLM_BASE_URL", ""),
            "model": os.getenv("LLM_MODEL", ""), "has_env_key": bool(os.getenv("LLM_API_KEY"))}


def llm_config(data: dict) -> LLMConfig:
    s = data.get("llm") or {}
    base_url = s.get("base_url") or DEFAULTS["base_url"]
    model = s.get("model") or DEFAULTS["model"]
    if not base_url or not model:
        raise ValueError("Choose a provider, base URL and model in the LLM settings.")
    return LLMConfig(base_url=base_url, model=model, api_key=s.get("api_key") or os.getenv("LLM_API_KEY", ""))


@app.get("/")
def index():
    return render_template("index.html", providers=PROVIDERS, defaults=DEFAULTS)


@app.get("/api/datasets")
def datasets():
    return jsonify(registry.info())


@app.post("/api/upload")
def upload():
    file = request.files.get("file")
    if not file or not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Please upload a .csv file."}), 400
    try:
        name = registry.add_csv(file.filename, file)
    except Exception as exc:
        return jsonify({"error": f"Could not read the CSV file: {exc}"}), 400
    return jsonify({"name": name, "datasets": registry.info()})


@app.post("/api/chat")
def chat():
    data = request.get_json(force=True)
    question = (data.get("message") or "").strip()
    if not question:
        return jsonify({"error": "Empty question."}), 400
    try:
        llm = llm_config(data) if data.get("mode") == "llm" else None
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    result = DataAgent(registry, llm).run(question, data.get("history") or [])
    return jsonify({
        "answer": result.answer,
        "mode": result.mode,
        "steps": result.steps,
        "tables": [{"title": t["title"], "html": t["df"].to_html(index=False, border=0, classes="tbl",
                                                                  na_rep="–", float_format=lambda v: f"{v:g}")}
                   for t in result.tables],
        "charts": [{"title": c["title"], "src": "data:image/png;base64," + c["png"]} for c in result.charts],
    })


@app.post("/api/models")
def models():
    s = request.get_json(force=True)
    try:
        cfg = LLMConfig(base_url=s.get("base_url", ""), model="", api_key=s.get("api_key") or os.getenv("LLM_API_KEY", ""))
        return jsonify({"models": list_models(cfg)})
    except Exception as exc:
        return jsonify({"error": str(exc)[:300]}), 400


if __name__ == "__main__":
    import threading
    import webbrowser

    port = int(os.getenv("PORT", 5000))
    url = f"http://127.0.0.1:{port}"
    print(f"\n  App running at {url}  (press Ctrl+C or close the window to stop)\n")
    if os.getenv("NO_BROWSER") != "1":  # open the web page automatically
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False)
