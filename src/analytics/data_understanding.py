"""Semantic AI data understanding: infers column roles, domain type, and analytical questions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "date": ("date", "month", "year", "timestamp", "created", "order_dt", "period", "week", "quarter"),
    "revenue": ("revenue", "sales", "amount", "gmv", "turnover", "total_price", "income", "spend", "value"),
    "profit": ("profit", "margin", "net_income", "ebitda", "earnings"),
    "cost": ("cost", "expense", "cogs", "discount", "loss", "budget"),
    "quantity": ("qty", "quantity", "units", "volume", "count", "items", "orders"),
    "customer": ("customer", "client", "user", "account", "member", "buyer", "cust_id"),
    "product": ("product", "sku", "item", "service", "plan", "brand"),
    "category": ("category", "sub_category", "segment", "department", "channel", "tier", "type", "group"),
    "region": ("region", "country", "state", "city", "zone", "territory", "market", "location", "branch"),
    "churn": ("churn", "retained", "active", "status", "attrition", "cancelled", "default"),
    "satisfaction": ("rating", "score", "nps", "csat", "satisfaction", "feedback"),
    "id": ("order_id", "transaction_id", "invoice", "record_id", "uuid", "id"),
}


@dataclass
class SemanticSchema:
    domain: str
    domain_confidence: float
    column_roles: dict[str, str]
    primary_date_col: str | None = None
    primary_metric_col: str | None = None
    profit_col: str | None = None
    cost_col: str | None = None
    quantity_col: str | None = None
    customer_col: str | None = None
    product_col: str | None = None
    category_col: str | None = None
    region_col: str | None = None
    churn_col: str | None = None
    summary_text: str = ""
    recommended_questions: list[str] = field(default_factory=list)
    capabilities: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "domain_confidence": self.domain_confidence,
            "column_roles": self.column_roles,
            "primary_date_col": self.primary_date_col,
            "primary_metric_col": self.primary_metric_col,
            "profit_col": self.profit_col,
            "cost_col": self.cost_col,
            "quantity_col": self.quantity_col,
            "customer_col": self.customer_col,
            "product_col": self.product_col,
            "category_col": self.category_col,
            "region_col": self.region_col,
            "churn_col": self.churn_col,
            "summary_text": self.summary_text,
            "recommended_questions": self.recommended_questions,
            "capabilities": self.capabilities,
        }


def _detect_role(col: str, series: pd.Series) -> str:
    lower = col.lower().replace("-", "_").replace(" ", "_")

    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"

    is_num = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)

    # Check exact & substring matches in priority order
    for role in (
        "churn",
        "profit",
        "revenue",
        "cost",
        "quantity",
        "satisfaction",
        "customer",
        "product",
        "region",
        "category",
        "date",
        "id",
    ):
        kws = ROLE_KEYWORDS[role]
        if any(k in lower for k in kws):
            if role in {"revenue", "profit", "cost", "quantity", "satisfaction"} and not is_num:
                continue
            if role == "id" and lower not in {"id"} and not lower.endswith("_id"):
                continue
            return role

    if is_num:
        return "numeric_metric"
    return "dimension"


def understand_dataset(df: pd.DataFrame) -> SemanticSchema:
    """Infer semantic business meaning of columns, dataset domain, and next best questions."""
    column_roles: dict[str, str] = {}
    for col in df.columns:
        column_roles[col] = _detect_role(col, df[col])

    def _first(role: str, prefer_numeric: bool = False) -> str | None:
        matches = [c for c, r in column_roles.items() if r == role]
        if prefer_numeric:
            matches = [c for c in matches if pd.api.types.is_numeric_dtype(df[c])]
        return matches[0] if matches else None

    primary_date = _first("date")
    primary_metric = _first("revenue", prefer_numeric=True)
    if primary_metric is None:
        num_candidates = [
            c
            for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])
            and column_roles[c] not in {"id"}
            and not str(c).lower().endswith("_id")
        ]
        primary_metric = num_candidates[0] if num_candidates else None

    profit_col = _first("profit", prefer_numeric=True)
    cost_col = _first("cost", prefer_numeric=True)
    qty_col = _first("quantity", prefer_numeric=True)
    customer_col = _first("customer")
    product_col = _first("product")
    category_col = _first("category")
    region_col = _first("region")
    churn_col = _first("churn")

    # Classify business domain
    roles_set = set(column_roles.values())
    if {"revenue", "product"}.issubset(roles_set) or (primary_metric and ("profit" in roles_set or "region" in roles_set)):
        domain, conf = "Sales & Revenue Analytics", 0.92
    elif {"customer", "churn"}.issubset(roles_set) or ("customer" in roles_set and "satisfaction" in roles_set):
        domain, conf = "Customer Intelligence & Retention", 0.90
    elif {"cost", "profit"}.issubset(roles_set) or (
        any("expense" in c.lower() or "budget" in c.lower() for c in df.columns)
    ):
        domain, conf = "Financial Performance & FP&A", 0.87
    elif "quantity" in roles_set and "product" in roles_set:
        domain, conf = "Operations & Inventory Analytics", 0.82
    else:
        domain, conf = "General Tabular Business Intelligence", 0.72

    # Capabilities unlocked
    capabilities: list[str] = ["Dataset Profiling", "Automated Cleaning", "Anomaly Detection", "NL-to-SQL"]
    if primary_date and primary_metric:
        capabilities.extend(["Time-Series Forecasting", "Business Trend Analysis"])
    if primary_metric and (category_col or region_col or product_col):
        capabilities.append("Sales & Segment BI")
    if customer_col:
        capabilities.append("Customer RFM Intelligence")
    if len(df.select_dtypes(include="number").columns) >= 2:
        capabilities.append("AutoML Predictive Modeling")

    # Tailored natural-language questions
    questions: list[str] = []
    if primary_metric:
        questions.append(f"What is the overall summary and distribution of {primary_metric}?")
    if primary_metric and region_col:
        questions.append(f"Which {region_col} generates the highest {primary_metric}?")
    if primary_metric and product_col:
        questions.append(f"Show top 10 {product_col} ranked by {primary_metric}.")
    if primary_metric and category_col:
        questions.append(f"Compare {primary_metric} across {category_col} segments.")
    if primary_date and primary_metric:
        questions.append(f"Analyze the trend and forecast future {primary_metric} over {primary_date}.")
    if primary_metric:
        questions.append(f"Detect anomalies or unusual spikes in {primary_metric}.")
    if customer_col:
        questions.append("Segment customers using RFM analysis and identify churn risks.")
    if not questions:
        questions.append("Give me a complete executive overview of this dataset.")

    role_counts = {}
    for r in column_roles.values():
        role_counts[r] = role_counts.get(r, 0) + 1

    summary_text = (
        f"Identified as **{domain}** ({conf*100:.0f}% confidence) with {len(df):,} rows and "
        f"{len(df.columns)} columns. "
        + (f"Primary KPI metric: `{primary_metric}`. " if primary_metric else "")
        + (f"Time dimension: `{primary_date}`. " if primary_date else "")
        + (f"Key dimensions: {', '.join(f'`{c}`' for c in (region_col, category_col, product_col) if c)}." if any((region_col, category_col, product_col)) else "")
    )

    return SemanticSchema(
        domain=domain,
        domain_confidence=conf,
        column_roles=column_roles,
        primary_date_col=primary_date,
        primary_metric_col=primary_metric,
        profit_col=profit_col,
        cost_col=cost_col,
        quantity_col=qty_col,
        customer_col=customer_col,
        product_col=product_col,
        category_col=category_col,
        region_col=region_col,
        churn_col=churn_col,
        summary_text=summary_text,
        recommended_questions=questions[:6],
        capabilities=list(dict.fromkeys(capabilities)),
    )
