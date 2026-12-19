# Computer Engineering Data Analysis and Decision Support System

A web-based AI application that lets Computer Engineering students and lab instructors analyze
engineering datasets with natural language. An **AI agent** understands the request, **selects the
right tool**, **executes** it on the data, **analyzes** the results and writes an **explanation with a
recommendation**, together with tables and charts.

Example requests:
- Analyze the performance of different microcontrollers
- Compare the power consumption of these IoT devices
- Identify the sensors with the highest failure rates
- Generate a graph showing temperature variations
- Find the laboratory equipment that requires maintenance
- Calculate the average response time of each embedded system

Arabic questions also work (for example: «حلل استهلاك الطاقة لأجهزة إنترنت الأشياء»).

## Run with a double-click (for the instructor)
1. Install **Python 3.10+** from https://www.python.org/downloads/ (on Windows tick **"Add Python to PATH"**).
2. Unzip the project folder.
3. Double-click **`run_windows.bat`** (Windows) or **`run_mac.command`** (macOS; if blocked, right-click → Open).
4. The browser opens automatically at **http://127.0.0.1:5000**. Click any example question.

The first run needs internet for about 1–2 minutes to install the libraries; after that the offline
mode works without internet and without any API key.

## Quick start (terminal)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open **http://127.0.0.1:5000** and click one of the example questions.
Requires Python 3.10 or newer.

## Two agent modes
| Mode | How the tools are selected | Needs |
|---|---|---|
| **Offline (rule-based planner)** | Keyword intent detection (English + Arabic) | Nothing, works without internet |
| **LLM agent (tool calling)** | A language model reads the tool descriptions and decides which tools to call and with which arguments, then explains the results | An API key, or Ollama running locally |

To use the LLM agent: choose **LLM agent** in the sidebar, pick a provider, paste your API key and press
**Load models** to choose a model. Any OpenAI-compatible API works:
- **Google Gemini**: create a key in Google AI Studio (aistudio.google.com).
- **Groq**: create a key in console.groq.com.
- **Ollama** (local, no key): install Ollama, run `ollama pull llama3.1`, then choose "Ollama".

You can also put the settings in a `.env` file (see `.env.example`). If the LLM cannot be reached,
the app automatically falls back to the offline planner.

## Project structure
```
app.py             Flask web server (REST API + web page)
agent.py           AI agent: LLM tool-calling loop + offline rule-based planner
tools.py           10 analysis/chart tools (pandas + matplotlib) and their JSON schemas
generate_data.py   creates the sample datasets in data/
data/              6 CSV datasets (synthetic sample data for demonstration)
templates/, static/  web interface (HTML, JavaScript, CSS)
tests/             automated tests (python -m pytest -q)
```

## Tools available to the agent
`list_datasets`, `describe_dataset`, `compare_microcontrollers`, `compare_power_consumption`,
`rank_sensor_failures`, `plot_temperature`, `check_equipment_maintenance`, `embedded_response_times`,
and two generic tools: `group_aggregate` and `make_chart` (work on any dataset, including uploaded CSV files).

## Your own data
Use **Upload CSV** in the sidebar. The new dataset can be analyzed with the generic tools
(in LLM mode just ask, e.g. "average voltage by board in my_measurements").

## Notes
The datasets are synthetic but realistic values made for demonstration; replace them with real lab
data by editing the CSV files or uploading new ones. The maintenance check uses today's date.

## Tests

`python -m pytest -q` runs 12 automated tests of the tools and the offline planner.

## Author

Osama Alzedani, Computer Engineering student at King Khalid University · [LinkedIn](https://www.linkedin.com/in/osama-alzedani)
