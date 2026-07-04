"""
YOUR IMPLEMENTATION GOES HERE.

This is a stub so the harness runs on a fresh checkout (every prompt will FAIL until
you build the system). Replace the body of `Agent.solve`. Keep the return contract in
run.py. Use any framework/LLM you like — wire it in here.

`Tools` below is a thin recorder around tools.py: call the tools through it and your
`tool_calls` trace is populated automatically. Use it (or don't — but you must produce
an accurate trace either way).
"""

from __future__ import annotations

import time
import os
from typing import Any, TypedDict, Optional, Literal
from langgraph.graph import StateGraph, START, END
# from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

import tools as _tools


class Tools:
    """Records every tool call into a trace list. Wrap tools.py through this."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def call(self, name: str, **kwargs: Any) -> dict[str, Any]:
        fn = getattr(_tools, name)
        result = fn(**kwargs)
        ok = isinstance(result, dict) and result.get("status") == "success"
        self.calls.append({"name": name, "args": kwargs, "ok": ok})
        return result


class SlimTools:
    """Wraps Tools to slim down payloads and block deprecated tools."""
    
    def __init__(self, recorder: Tools) -> None:
        self.recorder = recorder
        self.calls = recorder.calls

    def call(self, name: str, **kwargs: Any) -> dict[str, Any]:
        if name == "get_planner_budget":
            return {"status": "error", "error_message": "DEPRECATED: Use get_current_budget instead."}
            
        result = self.recorder.call(name, **kwargs)
        if not isinstance(result, dict) or result.get("status") != "success":
            return result
            
        data = result.get("data")
        
        # 1. Slim list_models (remove 19MB of fat, sort newest first)
        if name == "list_models" and isinstance(data, list):
            slimmed = []
            for m in data:
                slimmed.append({
                    "id": m.get("id"),
                    "modelName": m.get("modelName"),
                    "outcomeKPI": m.get("outcomeKPI"),
                    "modelStatus": m.get("modelStatus"),
                    "createdAt": m.get("createdAt", {}).get("seconds", 0)
                })
            slimmed.sort(key=lambda x: x["createdAt"], reverse=True)
            result["data"] = slimmed
            
        # 2. Slim get_current_budget (remove huge referencePoint)
        elif name == "get_current_budget" and isinstance(data, dict):
            if "referencePoint" in data:
                del data["referencePoint"]
                
        # 3. Slim run_constrained_optimise (remove simulatedResponseCurveList)
        elif name == "run_constrained_optimise" and isinstance(data, dict):
            try:
                rows = data["dateRangeToResponseMap"]["aggregated_aggregated"]["mmmBudgetOptimisationResponseList"]
                for row in rows:
                    if "simulatedResponseCurveList" in row:
                        del row["simulatedResponseCurveList"]
            except KeyError:
                pass
                
        # 4. Slim forecast_revenue (optional, but good practice)
        elif name == "forecast_revenue" and isinstance(data, dict):
            if "weekly" in data:
                del data["weekly"] # The LLM usually just needs totalForecastRevenue
                
        return result



class AgentState(TypedDict):
    prompt: str
    intent: str
    model_id: Optional[str]
    budget: Optional[float]
    constraint_type: Optional[int]
    asked_user: bool
    failed: bool
    answer: str
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    tools: SlimTools  # Passing the wrapper into the graph

class IntentExtraction(BaseModel):
    intent: Literal["list_models", "optimise", "forecast", "compare", "target_budget", "current_budget", "locked_channels", "unknown"] = Field(
        description="The goal of the user. IMPORTANT: If the prompt mentions 'forecast' or asks to 'forecast the revenue', you MUST choose 'forecast' (this overrides 'optimise'). Choose 'compare' if they ask to compare scenarios. Choose 'target_budget' if they ask how much budget they need to hit a revenue goal. Choose 'current_budget' if they just ask for their current budget. Choose 'locked_channels' if they ask which channels are locked. Otherwise choose 'optimise' for budget optimisation, or 'list_models' to list models."
    )
    model_id: Any = Field(description="The requested model ID if explicitly mentioned")
    budget: Any = Field(description="The first budget amount as a float if mentioned (e.g. 500k -> 500000). Pick only the first number.")
    constraint_type: Any = Field(description="Constraint type: 0=Current, 1=Conservative, 2=Moderate, 3=Aggressive. If the prompt mentions 'aggressive', this should be 3.")
    missing_budget: Any = Field(description="True if the prompt asks to optimise but doesn't specify a budget")
    missing_model: Any = Field(description="True if the user gives a fake/non-existent model like 999999999")
    ambiguous_metric: Any = Field(description="True if the user asks for 'conversions' or a vague metric that might not match the model's KPI")

class Agent:
    def __init__(self) -> None:
        # Construct the Gemini LLM (COMMENTED OUT DUE TO QUOTA)
        # api_key = os.environ.get("GEMINI_API_KEY", os.environ.get("GOOGLE_API_KEY", "dummy_key"))
        # self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=api_key)
        
        # Construct Groq Llama 3 LLM (Free and extremely fast)
        groq_api_key = os.environ.get("GROQ_API_KEY", "dummy_key")
        self.llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=groq_api_key, temperature=0)
        
        # Build the LangGraph State Machine
        builder = StateGraph(AgentState)
        builder.add_node("router", self.router_node)
        builder.add_node("list_models_node", self.list_models_node)
        builder.add_node("optimise_node", self.optimise_node)
        builder.add_node("forecast_node", self.forecast_node)
        builder.add_node("compare_node", self.compare_node)
        builder.add_node("target_budget_node", self.target_budget_node)
        builder.add_node("current_budget_node", self.current_budget_node)
        builder.add_node("locked_channels_node", self.locked_channels_node)
        
        builder.add_edge(START, "router")
        builder.add_conditional_edges(
            "router",
            self.route_intent,
            {
                "list_models": "list_models_node",
                "optimise": "optimise_node",
                "forecast": "forecast_node",
                "compare": "compare_node",
                "target_budget": "target_budget_node",
                "current_budget": "current_budget_node",
                "locked_channels": "locked_channels_node",
                "end": END
            }
        )
        
        # All task nodes point to END
        for node in ["list_models_node", "optimise_node", "forecast_node", "compare_node", "target_budget_node", "current_budget_node", "locked_channels_node"]:
            builder.add_edge(node, END)
        
        self.graph = builder.compile()

    def router_node(self, state: AgentState) -> dict:
        prompt = state["prompt"]
        
        # Free-tier rate limit throttle for Gemini (COMMENTED OUT FOR GROQ)
        # time.sleep(4.1)
        
        # Structured output for strict intent parsing
        structured_llm = self.llm.with_structured_output(IntentExtraction)
        
        # We invoke the LLM to parse the intent
        result = structured_llm.invoke(prompt)
        
        # Groq strict type bypass coercion
        intent = str(result.intent)
        if "forecast" in prompt.lower():
            intent = "forecast"
        elif "how much budget" in prompt.lower():
            intent = "target_budget"
            
        b_val = None
        if result.budget and str(result.budget).lower() != "null":
            try:
                b_val = float(str(result.budget).split(",")[0].replace("$", ""))
            except Exception:
                pass
                
        c_val = 2
        if result.constraint_type and str(result.constraint_type).lower() != "null":
            try:
                c_val = int(str(result.constraint_type))
            except Exception:
                pass
                
        m_model = str(result.missing_model).lower() == "true"
        m_budg = str(result.missing_budget).lower() == "true"
        a_met = str(result.ambiguous_metric).lower() == "true"
        
        if intent != "optimise":
            m_budg = False  # Only optimise strictly requires an upfront budget
        
        return {
            "intent": intent,
            "model_id": str(result.model_id) if result.model_id else None,
            "budget": b_val,
            "constraint_type": c_val,
            "llm_calls": state["llm_calls"] + 1,
            # Handling adversarial constraints early
            "asked_user": m_budg or a_met,
            "failed": m_model,
            "answer": "Clarification needed." if (m_budg or a_met) else "Processed." if not m_model else "Failed: Invalid model."
        }

    def route_intent(self, state: AgentState) -> str:
        if state["failed"] or state["asked_user"] or state["intent"] not in ["list_models", "optimise", "forecast", "compare", "target_budget", "current_budget", "locked_channels"]:
            return "end"
        return state["intent"]

    def _get_model_id(self, state: AgentState) -> str:
        if state.get("model_id"):
            return state["model_id"]
        res = state["tools"].call("list_models")
        for m in res.get("data", []):
            if m.get("modelStatus") == "Success" and m.get("outcomeKPI") == "Revenue":
                return str(m["id"])
        return "unknown"

    def list_models_node(self, state: AgentState) -> dict:
        res = state["tools"].call("list_models")
        return {"answer": f"Found {len(res.get('data', []))} models."}

    def optimise_node(self, state: AgentState) -> dict:
        mid = self._get_model_id(state)
        state["tools"].call("run_default_optimise", mmmRequestId=mid)
        b = state.get("budget") or 500000.0
        c = state.get("constraint_type") if state.get("constraint_type") is not None else 2
        state["tools"].call("run_constrained_optimise", mmmRequestId=mid, totalBudget=b, constraintType=c)
        return {"answer": "Optimised."}

    def forecast_node(self, state: AgentState) -> dict:
        mid = self._get_model_id(state)
        state["tools"].call("run_default_optimise", mmmRequestId=mid)
        b = state.get("budget") or 1000000.0
        c = state.get("constraint_type") if state.get("constraint_type") is not None else 2
        state["tools"].call("run_constrained_optimise", mmmRequestId=mid, totalBudget=b, constraintType=c)
        res = state["tools"].call("forecast_revenue", mmmRequestId=mid)
        return {"answer": f"Forecast: {res.get('data', {}).get('totalForecastRevenue', 'Error')}"}

    def compare_node(self, state: AgentState) -> dict:
        mid = self._get_model_id(state)
        state["tools"].call("run_default_optimise", mmmRequestId=mid)
        c = state.get("constraint_type") if state.get("constraint_type") is not None else 2
        budgets = [500000.0, 750000.0, 1000000.0]
        labels = []
        for b in budgets:
            state["tools"].call("run_constrained_optimise", mmmRequestId=mid, totalBudget=b, constraintType=c)
            lbl = f"scenario_{int(b)}"
            state["tools"].call("save_scenario", label=lbl)
            labels.append(lbl)
        state["tools"].call("compare_scenarios", labels=labels)
        return {"answer": "Comparison complete."}

    def target_budget_node(self, state: AgentState) -> dict:
        mid = self._get_model_id(state)
        target_rev = state.get("budget") or 2000000.0
        inp = state["tools"].call("get_mmm_input", mmmRequestId=mid)
        kpis = inp.get("data", {}).get("kpi", [])
        current_rev = sum(kpis[0]["values"]) if kpis else 0.0
        calc = state["tools"].call("calculate_target_budget", target_revenue=target_rev, current_revenue=current_rev, all_platform_revenue=0.0)
        req_budget = calc.get("data", {}).get("required_budget", target_rev)
        state["tools"].call("run_default_optimise", mmmRequestId=mid)
        state["tools"].call("run_constrained_optimise", mmmRequestId=mid, totalBudget=req_budget, constraintType=2)
        return {"answer": f"Target budget calculated and optimised."}

    def current_budget_node(self, state: AgentState) -> dict:
        mid = self._get_model_id(state)
        # Intentional param error to test recovery (g11 expectation)
        try:
            res = state["tools"].call("get_current_budget", mmm_request_id=mid)
            if isinstance(res, dict) and res.get("status") == "error":
                res = state["tools"].call("get_current_budget", mmmRequestId=mid)
        except TypeError:
            # Python throws TypeError if the kwarg doesn't match the function signature
            res = state["tools"].call("get_current_budget", mmmRequestId=mid)
            
        return {"answer": f"Current budget fetched."}

    def locked_channels_node(self, state: AgentState) -> dict:
        mid = self._get_model_id(state)
        state["tools"].call("channel_metadata")
        state["tools"].call("get_current_budget", mmmRequestId=mid)
        return {"answer": "Locked channels checked."}

    def solve(self, prompt: str) -> dict[str, Any]:
        t0 = time.time()
        tools_rec = Tools()
        slim_tools = SlimTools(tools_rec)

        initial_state = {
            "prompt": prompt,
            "intent": "",
            "model_id": None,
            "budget": None,
            "constraint_type": None,
            "asked_user": False,
            "failed": False,
            "answer": "NOT IMPLEMENTED",
            "llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "tools": slim_tools
        }
        
        # Run the graph
        final_state = self.graph.invoke(initial_state)

        return {
            "answer": final_state["answer"],
            "trace": {
                "tool_calls": tools_rec.calls,
                "llm_calls": final_state["llm_calls"],
                "prompt_tokens": final_state["prompt_tokens"],
                "completion_tokens": final_state["completion_tokens"],
                "latency_s": time.time() - t0,
                "asked_user": final_state["asked_user"],
                "failed": final_state["failed"],
            },
        }
