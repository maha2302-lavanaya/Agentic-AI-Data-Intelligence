"""LangGraph-powered Agentic AI Data Analysis workflow.

Graph architecture:
    plan_tools ──► inspect_dataset ──► execute_safe_tools ──► generate_visuals ──► synthesize_answer ──► END

All execution uses registered, validated Python tools (zero unrestricted exec/eval).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, TypedDict

import pandas as pd
import plotly.graph_objects as go
from langgraph.graph import END, StateGraph

from src.ai_agent.llm_client import LLMClient
from src.ai_agent.tools import TOOL_DESCRIPTIONS, TOOL_REGISTRY, ToolOutput
from src.analytics.data_understanding import SemanticSchema, understand_dataset
from src.config import settings
from src.visualization.chart_factory import (
    build_anomaly_chart,
    build_bar_chart,
    build_correlation_heatmap,
    build_forecast_chart,
    build_histogram,
    build_missing_chart,
    build_trend_chart,
)


class AgentState(TypedDict, total=False):
    question: str
    dataset_name: str
    df: pd.DataFrame
    schema: SemanticSchema
    selected_tools: list[str]
    tool_params: dict[str, Any]
    trace: list[dict[str, str]]
    tool_outputs: list[ToolOutput]
    figures: list[tuple[str, go.Figure]]
    tables: list[tuple[str, pd.DataFrame]]
    answer_markdown: str
    recommendations: list[str]
    used_external_llm: bool
    provider_label: str


@dataclass
class AgentRunResult:
    question: str
    answer_markdown: str
    recommendations: list[str]
    tools_used: list[str]
    trace: list[dict[str, str]]
    figures: list[tuple[str, go.Figure]] = field(default_factory=list)
    tables: list[tuple[str, pd.DataFrame]] = field(default_factory=list)
    used_external_llm: bool = False
    provider_label: str = "Grounded Local Agent"
    execution_ms: int = 0


def _match_column_from_question(question: str, columns: list[str], numeric_only: bool = False, df: pd.DataFrame | None = None) -> str | None:
    q = question.lower()
    best: str | None = None
    best_score = 0
    for col in columns:
        if numeric_only and df is not None and not pd.api.types.is_numeric_dtype(df[col]):
            continue
        cl = col.lower()
        score = 0
        if cl in q or cl.replace("_", " ") in q:
            score += 12
        for tok in re.split(r"[_\W]+", cl):
            if len(tok) >= 3 and tok in q:
                score += 4
        if score > best_score:
            best_score = score
            best = col
    return best


def _select_tools_for_question(question: str, df: pd.DataFrame, schema: SemanticSchema) -> tuple[list[str], dict[str, Any]]:
    q = question.lower()
    tools: list[str] = []
    params: dict[str, Any] = {}

    matched_metric = _match_column_from_question(question, list(df.columns), numeric_only=True, df=df)
    if matched_metric:
        params["metric"] = matched_metric

    cat_candidates = [
        c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c])
    ]
    matched_dim = _match_column_from_question(question, cat_candidates)
    if matched_dim:
        params["dimension"] = matched_dim

    top_m = re.search(r"\b(?:top|bottom|first)\s+(\d{1,2})\b", q)
    if top_m:
        params["top_n"] = max(3, min(int(top_m.group(1)), 25))
    if any(w in q for w in ("bottom", "lowest", "worst", "least", "smallest")):
        params["ascending"] = True
    if any(w in q for w in ("average", "avg", "mean")):
        params["agg"] = "mean"

    h_m = re.search(r"\b(\d{1,2})\s*(?:month|period|step)s?\b", q)
    if h_m:
        params["horizon"] = max(2, min(int(h_m.group(1)), 24))

    # Intent routing
    if any(w in q for w in ("overview", "profile", "quality", "missing", "duplicate", "schema", "describe", "correlat", "summary")):
        tools.append("profile_overview")
    if any(w in q for w in ("distribution", "stat", "mean", "median", "average", "std", "range", "kpi", "total")):
        tools.append("metric_summary")
    if any(w in q for w in ("top", "bottom", "compare", "by ", "highest", "lowest", "rank", "best", "worst", "region", "category", "product", "segment", "breakdown")):
        tools.append("group_comparison")
    if any(w in q for w in ("sales", "revenue", "profit", "margin", "pareto", "abc")):
        tools.append("sales_breakdown")
    if any(w in q for w in ("trend", "growth", "trajectory", "over time", "monthly", "seasonal", "spike", "drop")):
        tools.append("trend_analysis")
    if any(w in q for w in ("forecast", "predict", "next ", "future", "project")):
        tools.append("forecast_future")
    if any(w in q for w in ("anomal", "outlier", "unusual", "fraud", "weird", "extreme")):
        tools.append("detect_anomalies")
    if any(w in q for w in ("customer", "rfm", "churn", "clv", "cohort", "retention", "loyalty")):
        tools.append("customer_rfm")
    if any(w in q for w in ("insight", "recommend", "strategy", "executive", "decision", "advice", "action", "suggest")):
        tools.append("executive_insights")

    # Deduplicate and provide smart default for broad questions
    tools = list(dict.fromkeys(tools))
    if not tools:
        tools = ["profile_overview", "group_comparison", "executive_insights"]
        if schema.primary_date_col and schema.primary_metric_col:
            tools.insert(2, "trend_analysis")

    # Enforce configured step limit
    max_tools = max(2, min(settings.max_agent_steps, 6))
    return tools[:max_tools], params


class DataIntelligenceAgent:
    """Autonomous multi-step LangGraph agent for safe, grounded business data analysis."""

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient()
        self.graph = self._compile_graph()

    def _compile_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("plan_tools", self._node_plan)
        builder.add_node("inspect_dataset", self._node_inspect)
        builder.add_node("execute_safe_tools", self._node_execute)
        builder.add_node("generate_visuals", self._node_visualize)
        builder.add_node("synthesize_answer", self._node_synthesize)

        builder.set_entry_point("plan_tools")
        builder.add_edge("plan_tools", "inspect_dataset")
        builder.add_edge("inspect_dataset", "execute_safe_tools")
        builder.add_edge("execute_safe_tools", "generate_visuals")
        builder.add_edge("generate_visuals", "synthesize_answer")
        builder.add_edge("synthesize_answer", END)
        return builder.compile()

    def _node_inspect(self, state: AgentState) -> dict[str, Any]:
        df = state["df"]
        schema = state.get("schema") or understand_dataset(df)
        trace = list(state.get("trace", []))
        trace.append(
            {
                "step": "Inspect Dataset",
                "status": "completed",
                "detail": (
                    f"Inspected `{state['dataset_name']}` ({len(df):,} rows × {len(df.columns)} cols). "
                    f"Domain: {schema.domain}. Primary KPI: `{schema.primary_metric_col or 'N/A'}`."
                ),
            }
        )
        return {"schema": schema, "trace": trace}

    def _node_plan(self, state: AgentState) -> dict[str, Any]:
        df = state["df"]
        schema = state.get("schema") or understand_dataset(df)
        selected, params = _select_tools_for_question(state["question"], df, schema)
        trace = [
            {
                "step": "Plan & Select Tools",
                "status": "completed",
                "detail": f"Selected {len(selected)} safe analytical tool(s): "
                + ", ".join(f"`{t}`" for t in selected)
                + ".",
            }
        ]
        return {
            "schema": schema,
            "selected_tools": selected,
            "tool_params": params,
            "trace": trace,
        }

    def _node_execute(self, state: AgentState) -> dict[str, Any]:
        df = state["df"]
        schema = state["schema"]
        params = state.get("tool_params", {})
        trace = list(state.get("trace", []))
        outputs: list[ToolOutput] = []

        for tname in state.get("selected_tools", []):
            fn = TOOL_REGISTRY.get(tname)
            if fn is None:
                continue
            out = fn(df, schema, params)
            outputs.append(out)
            trace.append(
                {
                    "step": f"Tool: {tname}",
                    "status": "completed" if out.ok else "skipped",
                    "detail": TOOL_DESCRIPTIONS.get(tname, "") if out.ok else out.summary,
                }
            )
        return {"tool_outputs": outputs, "trace": trace}

    def _node_visualize(self, state: AgentState) -> dict[str, Any]:
        df = state["df"]
        figures: list[tuple[str, go.Figure]] = []
        tables: list[tuple[str, pd.DataFrame]] = []
        trace = list(state.get("trace", []))

        for out in state.get("tool_outputs", []):
            if not out.ok:
                continue
            if out.table is not None and not out.table.empty:
                tables.append((out.tool_name.replace("_", " ").title(), out.table))
            spec = out.chart_spec
            if not spec:
                continue
            try:
                kind = spec.get("kind")
                title = spec.get("title", "Analysis Chart")
                if kind == "bar" and out.table is not None and not out.table.empty:
                    fig = build_bar_chart(out.table, spec["x"], spec["y"], title=title)
                    figures.append((title, fig))
                elif kind == "histogram":
                    fig = build_histogram(df, spec["col"], title=title)
                    figures.append((title, fig))
                elif kind == "heatmap":
                    num_df = df.select_dtypes(include="number")
                    if num_df.shape[1] >= 2:
                        fig = build_correlation_heatmap(num_df.corr(numeric_only=True), title=title)
                        figures.append((title, fig))
                elif kind == "missing_bar":
                    miss = df.isna().sum()
                    fig = build_missing_chart(miss, title=title)
                    figures.append((title, fig))
                elif kind == "line" and "monthly_df" in out.data and not out.data["monthly_df"].empty:
                    mdf = out.data["monthly_df"]
                    fig = build_bar_chart(mdf, "Period", "Revenue", title=title) if len(mdf) < 3 else build_trend_chart(
                        mdf.rename(columns={"Revenue": "Value", "Rolling_3M": "MA_3"}),
                        metric_col=state["schema"].primary_metric_col or "Revenue",
                        title=title,
                    )
                    figures.append((title, fig))
                elif kind == "trend" and "trend_df" in out.data:
                    fig = build_trend_chart(out.data["trend_df"], metric_col=spec.get("metric", "Value"), title=title)
                    figures.append((title, fig))
                elif kind == "forecast" and "forecast_result" in out.data:
                    fig = build_forecast_chart(out.data["forecast_result"], title=title)
                    figures.append((title, fig))
                elif kind == "anomaly" and "annotated_df" in out.data and spec.get("metric"):
                    fig = build_anomaly_chart(out.data["annotated_df"], spec["metric"], title=title)
                    figures.append((title, fig))
            except Exception:
                continue

        trace.append(
            {
                "step": "Generate Visualizations",
                "status": "completed",
                "detail": f"Created {len(figures)} interactive Plotly chart(s) and {len(tables)} summary table(s).",
            }
        )
        return {"figures": figures[:4], "tables": tables[:4], "trace": trace}

    def _node_synthesize(self, state: AgentState) -> dict[str, Any]:
        outputs = [o for o in state.get("tool_outputs", []) if o.ok]
        trace = list(state.get("trace", []))
        recs: list[str] = []
        for o in outputs:
            if "recommendations" in o.data:
                recs.extend(o.data["recommendations"])

        # Add contextual recommendations if executive_insights wasn't explicitly run
        if not recs:
            schema = state["schema"]
            for o in outputs:
                if o.tool_name == "group_comparison" and "leader" in o.data:
                    recs.append(
                        f"Study and replicate winning drivers behind `{o.data['leader']}` across lower-performing `{o.data['dimension']}` segments."
                    )
                elif o.tool_name == "detect_anomalies" and o.data.get("severity", {}).get("Critical", 0) > 0:
                    recs.append(
                        f"Audit the {o.data['severity']['Critical']} Critical anomaly record(s) immediately for billing errors, fraud, or bulk demand shocks."
                    )
                elif o.tool_name == "forecast_future":
                    chg = o.data.get("metrics", {}).get("expected_change_pct", 0.0)
                    recs.append(
                        f"Align inventory, staffing, and revenue targets to the projected {chg:+.1f}% trajectory."
                    )
                elif o.tool_name == "customer_rfm":
                    at_risk = o.data.get("kpis", {}).get("at_risk_customers", 0)
                    if at_risk > 0:
                        recs.append(f"Launch a targeted win-back campaign for the {at_risk:,} At-Risk / Dormant customers.")
            if schema.primary_date_col and "forecast_future" not in [o.tool_name for o in outputs]:
                recs.append("Run a 6-month forecast in Predictive Analytics to validate forward capacity plans.")

        # Build strictly grounded evidence summary
        evidence_lines = [f"### Key Findings — {state['dataset_name']}"]
        for o in outputs:
            title = o.tool_name.replace("_", " ").title()
            evidence_lines.append(f"\n**{title}**\n{o.summary}")
        grounded_md = "\n".join(evidence_lines)

        used_llm = False
        provider_label = self.llm.active_provider_label
        final_md = grounded_md

        if self.llm.is_configured:
            sys_prompt = (
                "You are a senior enterprise AI business analyst. Synthesize ONLY the provided verified tool outputs "
                "into a concise, executive-ready markdown answer with clear findings and business recommendations. "
                "Never invent numbers not present in the tool outputs."
            )
            user_prompt = (
                f"User Question: {state['question']}\n\n"
                f"Dataset: {state['dataset_name']} ({state['schema'].domain})\n\n"
                f"Verified Tool Outputs:\n{grounded_md}\n\n"
                "Provide a crisp executive synthesis with bulleted takeaways and 2–3 concrete recommendations."
            )
            resp = self.llm.complete(sys_prompt, user_prompt, temperature=0.2, max_tokens=700)
            if resp.used_external_llm and resp.text:
                final_md = resp.text
                used_llm = True

        if not recs:
            recs = ["Continue monitoring KPIs on the BI Dashboard and export a PDF/Excel briefing for stakeholders."]

        trace.append(
            {
                "step": "Explain & Recommend",
                "status": "completed",
                "detail": (
                    f"Synthesized grounded findings using {'external LLM (' + provider_label + ')' if used_llm else 'deterministic analytical synthesis'}."
                ),
            }
        )
        return {
            "answer_markdown": final_md,
            "recommendations": list(dict.fromkeys(recs))[:5],
            "used_external_llm": used_llm,
            "provider_label": provider_label if used_llm else "Grounded Local Agent",
            "trace": trace,
        }

    def run(self, question: str, df: pd.DataFrame, dataset_name: str = "Active Dataset") -> AgentRunResult:
        t0 = time.perf_counter()
        initial_state: AgentState = {
            "question": question.strip(),
            "dataset_name": dataset_name,
            "df": df,
        }
        final_state = self.graph.invoke(initial_state)
        elapsed = int((time.perf_counter() - t0) * 1000)
        return AgentRunResult(
            question=question.strip(),
            answer_markdown=final_state.get("answer_markdown", ""),
            recommendations=final_state.get("recommendations", []),
            tools_used=final_state.get("selected_tools", []),
            trace=final_state.get("trace", []),
            figures=final_state.get("figures", []),
            tables=final_state.get("tables", []),
            used_external_llm=bool(final_state.get("used_external_llm", False)),
            provider_label=final_state.get("provider_label", "Grounded Local Agent"),
            execution_ms=elapsed,
        )
