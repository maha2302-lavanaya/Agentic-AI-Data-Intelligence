# 🧠 Agentic AI-Based Autonomous Data Intelligence & Decision Support System

> **BCA Final-Year Enterprise SaaS Project** — Built with Python 3.11+, Streamlit, Plotly, Pandas, Scikit-learn, MySQL/SQLAlchemy, LangGraph, and OpenAI/Ollama integration.

---

## ✨ Key Features (20/20 Complete)

1. **Authentication & Security** — Bcrypt-hashed login & registration, password strength validation, role-based profile management, and one-click demo workspace.
2. **Main AI Analytics Dashboard** — Live KPI cards, quality gauge, auto-generated BI snapshots, executive insight cards, and recent DB activity feed.
3. **CSV & Excel Upload** — Safe file validation, encoding auto-detection, Excel sheet picker, and 4 built-in enterprise sample datasets.
4. **Automated Data Cleaning** — Removes duplicates, trims whitespace, normalizes sentinel NAs, parses currency strings & dates, imputes missing values, and optionally caps IQR outliers with full audit diff.
5. **Dataset Profiling** — Quality score (0–100 & grade), memory footprint, column summary, numeric statistics, skewness, IQR outlier counts, and correlation matrix.
6. **AI Data Understanding** — Semantic role detection (`date`, `revenue`, `profit`, `customer`, `region`, `churn`, etc.), domain classification, and tailored question suggestions.
7. **Natural Language Query System** — Ask plain-English questions directly in the AI Assistant.
8. **Natural Language to SQL** — Schema-grounded NL-to-SQL with strict read-only AST/keyword validator (blocks DDL/DML, comments, multi-statements, internal ORM tables, and enforces `LIMIT`).
9. **Agentic AI Data Analysis** — Real **LangGraph** `StateGraph` orchestrating: *Plan → Inspect → Execute Safe Tools → Visualize → Explain & Recommend* with transparent execution traces.
10. **Automatic Chart Generation** — Interactive Plotly dark navy & blue charts (bar, donut, line, scatter, histogram, box, heatmap, Pareto, trend, forecast, anomaly).
11. **Interactive BI Dashboard** — Global multiselect slicers + dynamic custom chart builder.
12. **Sales Analytics** — Revenue/profit KPIs, MoM growth, rolling averages, regional/category shares, weekday seasonality, and Pareto ABC classification.
13. **Customer Intelligence** — RFM scoring, cohort segmentation (Champions, Loyal, At Risk, Lost), estimated CLV, and churn risk scoring.
14. **Predictive Analytics** — Time-series forecasting (Ridge trend + Fourier seasonality with 95% confidence bands) + AutoML benchmarking (Ridge/LogReg, Random Forest, Gradient Boosting).
15. **Anomaly Detection** — Ensemble detector combining Isolation Forest, IQR fences, and Z-score with Critical/High/Medium severity explanations.
16. **Business Trend Analysis** — Linear slope, CAGR equivalent, volatility (CV), moving averages, and step changepoint detection.
17. **AI-Generated Insights** — Automated quantitative executive briefing with prioritized recommendations.
18. **PDF Report Download** — Board-ready multi-page dark-navy PDF report (`fpdf2`) with cover page, KPIs, insights, embedded charts, and schema tables.
19. **Excel Report Download** — Styled multi-sheet Excel workbook (`openpyxl`) with Executive Summary, AI Insights, Column Profile, Numeric Stats, Correlations, Anomalies, and filtered Data.
20. **Analysis History & SQL Audit Log** — Persistent SQLAlchemy tracking of datasets, agent runs, reports, and every SQL query's validation status.

---

## 🛠️ Project Structure

```
Agentic_AI_Data_Intelligence_Final_Year_Project/
├── app.py                        # Main Streamlit entrypoint
├── requirements.txt              # Python dependencies
├── .env.example                  # Safe configuration template
├── .gitignore
├── .streamlit/config.toml        # Dark navy & blue theme
├── sql/
│   ├── schema_mysql.sql          # MySQL 8.0+ DDL schema
│   └── seed_mysql.sql            # Sample warehouse rows
├── data/
│   ├── generate_sample_data.py
│   ├── enterprise_sales_data.csv
│   ├── customer_intelligence.csv
│   ├── quarterly_financials.xlsx
│   └── messy_retail_sample.csv
├── src/
│   ├── config.py
│   ├── database/                 # SQLAlchemy engine, ORM models, repositories
│   ├── auth/                     # Bcrypt security & auth service
│   ├── analytics/                # Loader, cleaner, profiler, BI, RFM, ML, anomaly, trends, insights
│   ├── ai_agent/                 # LangGraph workflow, safe tools, LLM client, SQL guard & NL2SQL
│   ├── visualization/            # Plotly enterprise theme, chart factory, dashboard builder
│   ├── reports/                  # PDF (fpdf2) & Excel (openpyxl) exporters
│   └── ui/                       # Dark navy CSS, reusable components, auth & 8 app pages
├── docs/                         # Architecture, User Guide, Database Design, Viva Prep
└── tests/                        # Comprehensive pytest suite
```

---

## 🚀 Quick Start (VS Code)

### 1. Create & activate a virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configure environment variables (Optional)
```powershell
Copy-Item .env.example .env
```
- **Zero-config local mode (default):** `DB_ENGINE=auto` automatically falls back to local SQLite if MySQL is not running, and the Agentic AI works out-of-the-box with its **Grounded Local Agent** even without an API key!
- **MySQL mode:** Run `sql/schema_mysql.sql` and `sql/seed_mysql.sql` in MySQL Workbench/CLI, then set `DB_ENGINE=mysql`, `MYSQL_USER`, `MYSQL_PASSWORD`, and `MYSQL_DATABASE` in `.env`.
- **LLM mode:** Set `OPENAI_API_KEY` (or configure `LLM_PROVIDER=ollama` for local models) in `.env` to unlock LLM-enriched reasoning and SQL generation.

### 4. Run the application
```powershell
streamlit run app.py
```

### 5. Sign in
Click **Launch Demo Account** on the login page (or register your own account).
- Demo email: `demo@agentic-ai.local`
- Demo password: `DemoUser2026!`

---

## ✅ Running Tests

```powershell
pytest -v
```

---

## 🔒 Security Design

- Passwords hashed with **bcrypt** (salted, cost factor 12).
- **No unrestricted `eval()` / `exec()`** — the LangGraph agent invokes only registered, parameterized analytical tools.
- **Strict Read-Only SQL Guard** (`src/ai_agent/sql_validator.py`) parses SQL with `sqlparse`, enforces single `SELECT`/`WITH` statements, blocks DDL/DML/comments/exfiltration keywords, prevents access to internal ORM tables, and caps returned rows with `LIMIT`.
- Secrets are loaded strictly from `.env` (never hardcoded or committed).

---

## 📚 Additional Documentation

- [Architecture & LangGraph Flow](docs/ARCHITECTURE.md)
- [User Guide](docs/USER_GUIDE.md)
- [Database Design & MySQL Setup](docs/DATABASE_DESIGN.md)
- [BCA Viva Preparation Guide](docs/VIVA_PREPARATION.md)
