# Airbnb Market Intelligence Pipeline

**Candidate Submission – Expernetic Data Engineering Intern Assessment**

## Overview

This project implements a **production-ready, modular, and configuration-driven data engineering pipeline** for analyzing Airbnb market data from the **Inside Airbnb** dataset. The pipeline automates data ingestion, cleaning, validation, enrichment, dimensional modeling, and business analytics, culminating in AI-powered insight generation.

The solution demonstrates an end-to-end data engineering workflow by integrating traditional ETL processes, data warehousing, exploratory analytics, Natural Language Processing (NLP), and Large Language Models (LLMs) to generate actionable market intelligence.

---

## Key Features

* **Automated ETL Pipeline** for data ingestion, cleaning, validation, and enrichment
* **Incremental Processing** to avoid reprocessing unchanged datasets
* **DuckDB Star Schema Warehouse** optimized for analytical queries
* **Configuration-Driven Architecture** supporting multiple cities
* **Exploratory Data Analysis (EDA)** with business-focused visualizations
* **Geospatial, Temporal, Host, and Review Analytics**
* **NLP-based Review Analysis** including sentiment analysis, topic modeling, and named entity recognition
* **LLM-powered Insights** including executive summaries, retrieval-augmented question answering (RAG), and listing improvement recommendations

---

# Generate Dataset Schema Documentation

Generate comprehensive schema documentation for the source datasets. This utility inspects each dataset and produces a Markdown report containing:

Column names
Data types
Sample values
Minimum and maximum values (for numeric columns)
Categorical/Text indicators (for non-numeric columns)

Run:

python src/files_schema.py <city_name>

Example:

python src/files_schema.py new-york-city

The generated schema documentation is saved in the reports/ directory.

# Repository Structure

```text
.
├── config/                     # Configuration files (city URLs, validation rules)
├── data/                       # Raw, interim, processed data & SQLite metadata
├── reports/                    # Generated reports (Markdown, JSON, charts)
├── src/
│   ├── pipeline.py             # Main ETL orchestration
│   ├── clean.py                # Data cleaning & standardization
│   ├── enrich.py               # Feature engineering & data enrichment
│   ├── model.py                # DuckDB Star Schema creation
│   ├── eda.py                  # Exploratory data analysis
│   ├── geo_analysis.py         # Geographic analysis
│   ├── temporal.py             # Temporal trends
│   ├── host_analysis.py        # Host analysis
│   ├── review.py               # Review analysis
│   ├── nlp_analysis.py         # NLP pipeline
│   ├── llm_insights.py         # RAG & LLM-powered insights
│   └── recommendation_system.py# Listing recommendation engine
├── analysis.ipynb              # Interactive SQL analysis notebook
├── requirements.txt
├── .env
└── README.md
```

---

# Setup

## 1. Clone the Repository

```bash
git clone <repository-url>
cd airbnb-market-intelligence-pipeline
```

---

## 2. Install Dependencies

Ensure **Python 3.10 or later** is installed.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

---

## 3. Configure Environment Variables

Create a `.env` file in the project root.

```env
GEMINI_API_KEY=your_api_key_here
```

> The `.env` file is excluded via `.gitignore` to protect API credentials.

---

## 4. Configure City Data

Before executing the pipeline, update **config/config.yaml** with the required Inside Airbnb dataset URLs for your target city.

Example:

```yaml
cities:
  new-york-city:
      listings: ...
      calendar: ...
      reviews: ...
      neighbourhoods: ...
      neighbourhoods_geojson: ...
```

---

# Execution Workflow

## Step 1 — Run the Data Engineering Pipeline

The pipeline downloads, validates, cleans, enriches, and models the data into a DuckDB warehouse.

```bash
python src/pipeline.py <city_name>
```

Example

```bash
python src/pipeline.py new-york-city
```

Outputs include:

* Cleaned datasets
* Enriched master dataset
* DuckDB warehouse
* Metadata and validation logs

---

## Step 2 — Interactive SQL Analysis

Use the notebook for exploratory SQL analysis and warehouse validation.

```text
analysis.ipynb
```

The notebook connects directly to:

```text
data/airbnb_warehouse.db
```

---

## Step 3 — Exploratory Data Analysis

Generate business intelligence reports.

### Summary Statistics

```bash
python src/eda.py <city_name>
```

### Geographic Analysis

```bash
python src/geo_analysis.py <city_name>
```

### Temporal Analysis

```bash
python src/temporal.py <city_name>
```

### Host Analysis

```bash
python src/host_analysis.py <city_name>
```

### Review Analysis

```bash
python src/review.py <city_name>
```

Generated reports are stored in:

```text
reports/
```

---

# NLP & AI Features

## Review Analysis

Perform NLP on guest reviews.

```bash
python src/nlp_analysis.py <city_name>
```

Features include:

* Sentiment Analysis
* Topic Modeling
* Named Entity Recognition (NER)

---

## LLM-Powered Insights

### Executive Summary

```bash
python src/llm_insights.py <city_name> summarize
```

### Retrieval-Augmented Question Answering (RAG)

```bash
python src/llm_insights.py <city_name> qa
```

### Listing Improvement Recommendations

```bash
python src/llm_insights.py <city_name> recommend --listing-id <listing_id>
```

Example

```bash
python src/llm_insights.py new-york-city recommend --listing-id 12345
```

---

# Recommendation System

Launch the interactive recommendation engine.

```bash
python src/recommendation_system.py <city_name> --interactive
```

---

# Technologies Used

* **Python**
* **DuckDB**
* **SQLite**
* **Pandas**
* **NumPy**
* **PyYAML**
* **spaCy**
* **Scikit-learn**
* **Sentence Transformers**
* **Google Gemini API**
* **FAISS / RAG**
* **Matplotlib & Seaborn**

---

# Deliverables

This repository includes:

* Production-ready ETL pipeline
* Data quality validation framework
* Star schema data warehouse
* Exploratory data analysis
* Business intelligence reports
* NLP analysis
* LLM-powered executive summaries
* Retrieval-Augmented Generation (RAG) chatbot
* Listing recommendation engine

---

# Author

**Sajini Gunasinghe**


