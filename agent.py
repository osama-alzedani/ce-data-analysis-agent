"""The AI agent: understands a request, selects tools, executes them, analyzes the
results and writes an explanation.

Two planners share the same tools:
  * LLM agent     - a language model chooses the tools through "tool calling"
                    (any OpenAI-compatible API: Google Gemini, Groq, Ollama, OpenAI ...)
  * Offline agent - a simple rule-based planner, so the demo also works without
                    internet or an API key.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import date

import requests

from tools import DataRegistry, ToolResult, run_tool, tool_schemas

SYSTEM_PROMPT = """You are the AI agent of the "Computer Engineering Data Analysis and Decision Support System".
You help Computer Engineering students and laboratory instructors analyze lab datasets.

Rules:
1. Never invent numbers. Always call tools to get data, then base your answer only on the tool results.
2. Prefer the most specific tool. Use describe_dataset, group_aggregate or make_chart when no specific tool fits.
3. You may call several tools if the request needs it.
4. Final answer: 3-6 short sentences or bullet points with the key numbers, then one line starting with
   "Recommendation:" that helps the user make a decision.
5. Charts and tables from the tools are shown to the user automatically; refer to them, do not repeat them.
6. Answer in the same language as the user (Arabic or English).
7. If the data cannot answer the question, say so and say which data would be needed.

Today's date: {today}. Available datasets: {datasets}."""


@dataclass
class LLMConfig:
    base_url: str
    model: str
    api_key: str = ""

    def headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h


def chat_completion(cfg: LLMConfig, messages: list, tools: list, timeout: int = 90) -> dict:
    """One call to an OpenAI-compatible /chat/completions endpoint. Returns the assistant message."""
    resp = requests.post(f"{cfg.base_url.rstrip('/')}/chat/completions", headers=cfg.headers(), timeout=timeout,
                         json={"model": cfg.model, "messages": messages, "tools": tools, "tool_choice": "auto"})
    if resp.status_code >= 400:
        raise RuntimeError(f"LLM API error {resp.status_code}: {resp.text[:300]}")
    return resp.json()["choices"][0]["message"]


def list_models(cfg: LLMConfig) -> list[str]:
    resp = requests.get(f"{cfg.base_url.rstrip('/')}/models", headers=cfg.headers(), timeout=20)
    resp.raise_for_status()
    return sorted(m["id"].removeprefix("models/") for m in resp.json().get("data", []))


@dataclass
class AgentResponse:
    answer: str
    mode: str
    steps: list = field(default_factory=list)    # what the agent did, for the "Agent steps" panel
    tables: list = field(default_factory=list)
    charts: list = field(default_factory=list)


class DataAgent:
    def __init__(self, registry: DataRegistry, llm: LLMConfig | None = None, max_steps: int = 6, chat_fn=None):
        self.reg = registry
        self.llm = llm
        self.max_steps = max_steps
        self.chat_fn = chat_fn or (lambda messages, tools: chat_completion(self.llm, messages, tools))

    # ------------------------------------------------------------------ public
    def run(self, question: str, history: list | None = None) -> AgentResponse:
        if self.llm is None:
            return self._run_offline(question)
        try:
            return self._run_llm(question, history or [])
        except Exception as exc:  # network problem, wrong key, wrong model ...
            res = self._run_offline(question)
            res.steps.insert(0, {"step": "LLM unavailable", "detail": str(exc)[:300]})
            res.answer = f"(The LLM could not be reached, so the offline planner answered.)\n\n{res.answer}"
            return res

    # ------------------------------------------------------------------ LLM agent
    def _run_llm(self, question: str, history: list) -> AgentResponse:
        out = AgentResponse(answer="", mode="LLM agent")
        tools = tool_schemas(self.reg)
        messages = [{"role": "system", "content": SYSTEM_PROMPT.format(
            today=date.today().isoformat(), datasets=", ".join(self.reg.names()))}]
        messages += [m for m in history[-6:] if m.get("role") in ("user", "assistant") and m.get("content")]
        messages.append({"role": "user", "content": question})

        for _ in range(self.max_steps):
            msg = self.chat_fn(messages, tools)
            calls = msg.get("tool_calls") or []
            if not calls:                                   # the model wrote its final explanation
                out.answer = (msg.get("content") or "").strip()
                out.steps.append({"step": "Explain", "detail": "The model analyzed the tool results and wrote the answer."})
                return out
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for call in calls:                              # execute every tool the model selected
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self._execute(out, name, args)
                messages.append({"role": "tool", "tool_call_id": call.get("id", name), "name": name,
                                 "content": json.dumps(result.for_llm(), default=str)[:8000]})
        out.answer = "I stopped after the maximum number of steps. Please make the request more specific."
        return out

    # ------------------------------------------------------------------ offline agent
    RULES = [  # (keywords, tool) - English and Arabic keywords
        (("microcontroller", "mcu", "متحكم", "المتحكمات", "معالج"), "compare_microcontrollers"),
        (("power", "consumption", "battery", "energy", "iot", "استهلاك", "الطاقة", "بطارية"), "compare_power_consumption"),
        (("sensor", "failure", "fail", "حساس", "حساسات", "أعطال", "اعطال", "عطل"), "rank_sensor_failures"),
        (("temperature", "temp", "حرارة", "الحرارة"), "plot_temperature"),
        (("maintenance", "equipment", "صيانة", "الصيانة", "معدات", "أجهزة المختبر"), "check_equipment_maintenance"),
        (("response time", "latency", "embedded", "deadline", "زمن الاستجابة", "مدمجة"), "embedded_response_times"),
        (("dataset", "datasets", "data available", "البيانات"), "list_datasets"),
    ]

    def plan(self, question: str) -> tuple[str, dict]:
        """Rule-based intent detection: pick the tool whose keywords match best."""
        q = question.lower()
        scores = [(sum(k in q for k in words), i, tool) for i, (words, tool) in enumerate(self.RULES)]
        best = max(scores, key=lambda s: (s[0], -s[1]))
        if best[0] == 0:
            return "list_datasets", {}
        tool, args = best[2], {}
        loc = re.search(r"(lab [abc]|maker lab|server room)", q)
        if loc and tool in ("plot_temperature", "rank_sensor_failures"):
            args["location"] = loc.group(1).title()
        num = re.search(r"\btop (\d+)", q)
        if num and tool == "rank_sensor_failures":
            args["top_n"] = int(num.group(1))
        if tool == "compare_power_consumption" and "protocol" in q:
            args["group_by"] = "protocol"
        if tool == "compare_microcontrollers" and ("efficien" in q or "per ma" in q):
            args["sort_by"] = "efficiency"
        return tool, args

    def _run_offline(self, question: str) -> AgentResponse:
        out = AgentResponse(answer="", mode="Offline agent (rule-based)")
        tool, args = self.plan(question)
        out.steps.append({"step": "Understand", "detail": f"Detected intent → tool '{tool}'"})
        result = self._execute(out, tool, args)
        out.answer = self._as_bullets(result.summary)
        if tool == "list_datasets":
            out.answer += ("\n\nTry for example: 'Analyze the performance of different microcontrollers' or "
                           "'Find the laboratory equipment that requires maintenance'.")
        out.steps.append({"step": "Explain", "detail": "Explanation generated from the tool's computed results."})
        return out

    @staticmethod
    def _as_bullets(summary: str) -> str:
        """Turn the tool summary into bullet points, with the recommendation on its own line."""
        sentences = re.split(r"(?<=[.)])\s+(?=[A-Z0-9])", summary.strip())
        facts = [s for s in sentences if not s.startswith("Recommendation")]
        reco = [s for s in sentences if s.startswith("Recommendation")]
        return "\n".join(f"- {s}" for s in facts) + ("\n\n" + " ".join(reco) if reco else "")

    # ------------------------------------------------------------------ shared
    def _execute(self, out: AgentResponse, name: str, args: dict) -> ToolResult:
        start = time.perf_counter()
        result = run_tool(self.reg, name, args)
        out.steps.append({"step": "Call tool", "tool": name, "args": args,
                          "detail": result.summary[:220] + ("…" if len(result.summary) > 220 else ""),
                          "ms": round((time.perf_counter() - start) * 1000)})
        out.tables += result.tables
        out.charts += result.charts
        return result
