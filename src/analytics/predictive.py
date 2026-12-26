"""Predictive analytics: time-series forecasting & AutoML regression/classification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class ForecastResult:
    metric_col: str
    date_col: str
    frequency: str
    historical: pd.DataFrame
    forecast: pd.DataFrame
    metrics: dict[str, Any]
    summary: str


@dataclass
class AutoMLResult:
    task_type: str  # regression | classification
    target_col: str
    best_model_name: str
    model_comparison: pd.DataFrame
    feature_importance: pd.DataFrame
    predictions_sample: pd.DataFrame
    metrics: dict[str, Any]
    notes: list[str] = field(default_factory=list)


def forecast_time_series(
    df: pd.DataFrame,
    date_col: str,
    metric_col: str,
    horizon: int = 6,
    freq: str = "M",
) -> ForecastResult:
    """Forecast future periods using regularized trend + Fourier seasonality regression."""
    work = df[[date_col, metric_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce")
    work = work.dropna().sort_values(date_col)

    if len(work) < 6:
        raise ValueError("Need at least 6 valid dated records to generate a reliable forecast.")

    freq_alias = "ME" if freq.upper().startswith("M") else ("W" if freq.upper().startswith("W") else "D")
    try:
        series_df = (
            work.set_index(date_col)[metric_col]
            .resample(freq_alias)
            .sum()
            .reset_index()
        )
    except Exception:
        series_df = (
            work.set_index(date_col)[metric_col]
            .resample("M" if freq.upper().startswith("M") else "D")
            .sum()
            .reset_index()
        )
        freq_alias = "M" if freq.upper().startswith("M") else "D"

    series_df.columns = ["Period", "Actual"]
    series_df = series_df.sort_values("Period").reset_index(drop=True)
    n = len(series_df)
    if n < 4:
        raise ValueError(f"Only {n} aggregated periods found; try a finer frequency (W or D).")

    y = series_df["Actual"].to_numpy(dtype=float)
    t = np.arange(n, dtype=float)
    period_len = 12.0 if freq.upper().startswith("M") else (52.0 if freq.upper().startswith("W") else 7.0)

    def _features(idx: np.ndarray) -> np.ndarray:
        cols = [idx, np.sin(2 * np.pi * idx / period_len), np.cos(2 * np.pi * idx / period_len)]
        if n >= 16:
            cols.extend([np.sin(4 * np.pi * idx / period_len), np.cos(4 * np.pi * idx / period_len)])
        return np.column_stack(cols)

    X = _features(t)
    # Use Ridge for stable extrapolation without wild polynomial blowup
    model = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=2.0))])
    model.fit(X, y)
    fitted = model.predict(X)
    residuals = y - fitted
    rmse = float(np.sqrt(mean_squared_error(y, fitted)))
    mae = float(mean_absolute_error(y, fitted))
    r2 = float(r2_score(y, fitted)) if np.std(y) > 1e-9 else 0.0
    mape = float(np.mean(np.abs(residuals / np.where(np.abs(y) < 1e-9, np.nan, y))) * 100.0)
    if np.isnan(mape):
        mape = 0.0

    # Future timestamps
    last_dt = series_df["Period"].iloc[-1]
    future_dates = pd.date_range(start=last_dt, periods=horizon + 1, freq=freq_alias)[1:]
    t_future = np.arange(n, n + horizon, dtype=float)
    X_future = _features(t_future)
    preds = model.predict(X_future)
    # Confidence band widens mildly with forecast horizon
    band = 1.96 * rmse * np.sqrt(1.0 + np.arange(1, horizon + 1) / max(n, 4))

    hist_df = series_df.copy()
    hist_df["Fitted"] = np.round(fitted, 2)

    fc_df = pd.DataFrame(
        {
            "Period": future_dates,
            "Forecast": np.round(np.maximum(preds, 0.0) if (y >= 0).all() else preds, 2),
            "Lower_95": np.round(np.maximum(preds - band, 0.0) if (y >= 0).all() else preds - band, 2),
            "Upper_95": np.round(preds + band, 2),
        }
    )

    avg_hist = float(np.mean(y[-min(3, n) :]))
    avg_fc = float(np.mean(fc_df["Forecast"]))
    expected_change_pct = ((avg_fc - avg_hist) / max(abs(avg_hist), 1e-9)) * 100.0

    summary = (
        f"Forecasted {horizon} future {freq.upper()} period(s) for `{metric_col}` "
        f"(model fit R²={r2:.2f}, MAE={mae:,.2f}). "
        f"Projected average is {'up' if expected_change_pct >= 0 else 'down'} "
        f"{abs(expected_change_pct):.1f}% vs. recent {min(3, n)} periods."
    )

    return ForecastResult(
        metric_col=metric_col,
        date_col=date_col,
        frequency=freq.upper(),
        historical=hist_df,
        forecast=fc_df,
        metrics={
            "r2": round(r2, 3),
            "rmse": round(rmse, 2),
            "mae": round(mae, 2),
            "mape_pct": round(mape, 2),
            "expected_change_pct": round(expected_change_pct, 2),
            "total_forecast": round(float(fc_df["Forecast"].sum()), 2),
            "periods_used": n,
        },
        summary=summary,
    )


def run_automl(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> AutoMLResult:
    """Train and benchmark multiple scikit-learn models on the chosen target column."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    work = df.dropna(subset=[target_col]).copy()
    if len(work) < 25:
        raise ValueError("Need at least 25 non-null rows to train predictive ML models.")

    y = work[target_col]
    # Infer task type
    if pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y) and y.nunique() > 10:
        task_type = "regression"
        y = y.astype(float)
    else:
        task_type = "classification"
        y = y.astype(str)
        if y.nunique() < 2:
            raise ValueError("Classification target must contain at least 2 distinct classes.")
        if y.nunique() > 20:
            raise ValueError("Too many unique classes (>20). Select a numeric target or binary/multi-class label.")

    if feature_cols:
        features = [c for c in feature_cols if c in work.columns and c != target_col]
    else:
        features = [
            c
            for c in work.columns
            if c != target_col
            and not pd.api.types.is_datetime64_any_dtype(work[c])
            and not str(c).lower().endswith("_id")
            and str(c).lower() != "id"
            and work[c].nunique(dropna=True) < max(60, int(len(work) * 0.6))
        ]

    if not features:
        raise ValueError("No suitable feature columns available. Select at least one feature column.")

    X = work[features].copy()
    num_features = [c for c in features if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    cat_features = [c for c in features if c not in num_features]

    transformers = []
    if num_features:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_features,
            )
        )
    if cat_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_features,
            )
        )
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    stratify = y if (task_type == "classification" and y.value_counts().min() >= 2) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    if task_type == "regression":
        candidates = {
            "Ridge Regression": Ridge(alpha=1.0),
            "Random Forest": RandomForestRegressor(n_estimators=120, random_state=random_state, n_jobs=-1),
            "Gradient Boosting": GradientBoostingRegressor(n_estimators=120, random_state=random_state),
        }
    else:
        candidates = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
            "Random Forest": RandomForestClassifier(n_estimators=120, random_state=random_state, n_jobs=-1),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, random_state=random_state),
        }

    comp_rows: list[dict[str, Any]] = []
    best_score = -np.inf
    best_name = ""
    best_pipe: Pipeline | None = None
    best_preds = None

    for name, est in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("model", est)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        if task_type == "regression":
            r2 = float(r2_score(y_test, preds))
            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
            mae = float(mean_absolute_error(y_test, preds))
            comp_rows.append({"Model": name, "R2": round(r2, 4), "RMSE": round(rmse, 3), "MAE": round(mae, 3)})
            primary = r2
        else:
            acc = float(accuracy_score(y_test, preds))
            f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
            auc_val = None
            if len(np.unique(y_test)) == 2 and hasattr(pipe, "predict_proba"):
                try:
                    probs = pipe.predict_proba(X_test)[:, 1]
                    auc_val = round(float(roc_auc_score((y_test == sorted(y.unique())[1]).astype(int), probs)), 4)
                except Exception:
                    auc_val = None
            row = {"Model": name, "Accuracy": round(acc, 4), "F1_Weighted": round(f1, 4)}
            if auc_val is not None:
                row["ROC_AUC"] = auc_val
            comp_rows.append(row)
            primary = f1

        if primary > best_score:
            best_score = primary
            best_name = name
            best_pipe = pipe
            best_preds = preds

    comparison_df = pd.DataFrame(comp_rows)
    sort_col = "R2" if task_type == "regression" else "F1_Weighted"
    comparison_df = comparison_df.sort_values(sort_col, ascending=False).reset_index(drop=True)

    # Extract feature importance
    fi_df = pd.DataFrame()
    if best_pipe is not None:
        try:
            feat_names = list(best_pipe.named_steps["prep"].get_feature_names_out())
            est = best_pipe.named_steps["model"]
            if hasattr(est, "feature_importances_"):
                importances = est.feature_importances_
            elif hasattr(est, "coef_"):
                coef = np.asarray(est.coef_)
                importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
            else:
                importances = np.zeros(len(feat_names))
            clean_names = [n.replace("num__", "").replace("cat__", "") for n in feat_names]
            fi_df = (
                pd.DataFrame({"Feature": clean_names, "Importance": np.round(importances, 4)})
                .sort_values("Importance", ascending=False)
                .head(15)
                .reset_index(drop=True)
            )
        except Exception:
            fi_df = pd.DataFrame()

    sample_df = pd.DataFrame({"Actual": y_test.values[:50], "Predicted": np.asarray(best_preds)[:50]})
    if task_type == "regression":
        sample_df["Residual"] = np.round(sample_df["Actual"].astype(float) - sample_df["Predicted"].astype(float), 3)

    best_row = comparison_df.iloc[0].to_dict()
    notes = [
        f"Best model: **{best_name}** trained on {len(X_train):,} rows and evaluated on {len(X_test):,} holdout rows.",
        f"Used {len(num_features)} numeric and {len(cat_features)} categorical feature(s).",
    ]
    if not fi_df.empty:
        notes.append(f"Top predictive driver: `{fi_df.iloc[0]['Feature']}`.")

    return AutoMLResult(
        task_type=task_type,
        target_col=target_col,
        best_model_name=best_name,
        model_comparison=comparison_df,
        feature_importance=fi_df,
        predictions_sample=sample_df,
        metrics=best_row,
        notes=notes,
    )
