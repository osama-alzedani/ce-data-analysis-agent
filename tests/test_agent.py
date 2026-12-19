"""Automated tests:  python -m pytest -q"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from agent import DataAgent, LLMConfig  # noqa: E402
from app import app  # noqa: E402
from tools import DataRegistry, run_tool, tool_schemas  # noqa: E402

EXAMPLES = {
    "Analyze the performance of different microcontrollers": "compare_microcontrollers",
    "Compare the power consumption of these IoT devices": "compare_power_consumption",
    "Identify the sensors with the highest failure rates": "rank_sensor_failures",
    "Generate a graph showing temperature variations": "plot_temperature",
    "Find the laboratory equipment that requires maintenance": "check_equipment_maintenance",
    "Calculate the average response time of each embedded system.": "embedded_response_times",
}


@pytest.fixture(scope="module")
def reg():
    return DataRegistry().load()


@pytest.mark.parametrize("question,tool", EXAMPLES.items())
def test_offline_agent_selects_right_tool(reg, question, tool):
    res = DataAgent(reg).run(question)
    used = [s["tool"] for s in res.steps if s.get("tool")]
    assert used == [tool]
    assert res.answer and res.charts and res.tables


def test_known_results(reg):
    assert "nRF52840" in run_tool(reg, "compare_microcontrollers").summary
    assert "MQ-2" in run_tool(reg, "rank_sensor_failures").summary
    assert "Server Room" in run_tool(reg, "plot_temperature").summary
    assert "Line Follower Robot (3 of 30 tests)" in run_tool(reg, "embedded_response_times").summary
    maint = run_tool(reg, "check_equipment_maintenance", {"as_of": "2026-11-21"})
    assert maint.summary.startswith("As of 2026-11-21, 5 of 12 items require maintenance")


def test_schemas_match_tools(reg):
    names = {t["function"]["name"] for t in tool_schemas(reg)}
    assert {"compare_microcontrollers", "make_chart", "group_aggregate"} <= names


def test_bad_tool_and_bad_column_do_not_crash(reg):
    assert run_tool(reg, "does_not_exist").summary.startswith("Error")
    bad = run_tool(reg, "group_aggregate", {"dataset": "sensors", "group_by": "nope", "column": "failures"})
    assert bad.summary.startswith("Error")


def test_llm_tool_calling_loop(reg):
    """Simulates a language model: it first calls a tool, then explains the result."""
    seen = []

    def fake_llm(messages, tools):
        seen.append(messages)
        if len(seen) == 1:
            return {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
                    "function": {"name": "embedded_response_times", "arguments": "{}"}}]}
        result = json.loads(messages[-1]["content"])
        assert messages[-1]["role"] == "tool" and "Line Follower" in result["summary"]
        return {"role": "assistant", "content": "The line follower misses deadlines.\nRecommendation: optimise it."}

    res = DataAgent(reg, LLMConfig("http://fake", "m"), chat_fn=fake_llm).run("Which embedded system is too slow?")
    assert res.mode == "LLM agent" and "Recommendation" in res.answer and res.charts


def test_llm_failure_falls_back_to_offline(reg):
    res = DataAgent(reg, LLMConfig("http://127.0.0.1:9", "m")).run("Find the laboratory equipment that requires maintenance")
    assert res.mode.startswith("Offline") and res.steps[0]["step"] == "LLM unavailable"


def test_web_api():
    client = app.test_client()
    assert client.get("/").status_code == 200
    assert len(client.get("/api/datasets").get_json()) >= 6
    data = client.post("/api/chat", json={"message": "Compare the power consumption of these IoT devices",
                                          "mode": "offline"}).get_json()
    assert data["charts"][0]["src"].startswith("data:image/png;base64,")
    assert "<table" in data["tables"][0]["html"]
