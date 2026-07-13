# Airbnb Market Intelligence Pipeline

**Candidate Submission – Expernetic Data Engineering Intern Assessment**

---

# Overview

This project implements a **production-ready, modular, and configuration-driven data engineering pipeline** for analyzing Airbnb market data from the **Inside Airbnb dataset**.

The pipeline automates the complete data lifecycle, including:

- Data ingestion
- Data validation
- Data cleaning
- Data enrichment
- Dimensional modeling
- Analytical processing
- AI-powered insight generation

The solution demonstrates an end-to-end data engineering workflow by integrating traditional ETL processes, data warehousing, exploratory analytics, Natural Language Processing (NLP), and Large Language Models (LLMs) to generate actionable market intelligence.

---

# Key Features

- **Automated ETL Pipeline** for data ingestion, cleaning, validation, and enrichment
- **Incremental Processing** using file-level change detection to avoid unnecessary reprocessing
- **Data Quality Validation Framework** with metadata tracking
- **DuckDB Star Schema Warehouse** optimized for analytical queries
- **Configuration-Driven Architecture** supporting multiple cities
- **Exploratory Data Analysis (EDA)** with business-focused insights
- **Geospatial, Temporal, Host, and Review Analytics**
- **NLP-based Review Analysis** including:
  - Sentiment analysis
  - Topic modeling
  - Named Entity Recognition (NER)
- **LLM-powered Insights** including:
  - Executive summaries
  - Retrieval-Augmented Generation (RAG) question answering
  - Listing improvement recommendations

---

# Repository Structure

```text
.
├── config/                         # Configuration files (city URLs, validation rules)
├── data/                           # Raw, interim, processed datasets & SQLite metadata
├── reports/                        # Generated reports, schema docs, visualizations
├── src/
│   ├── pipeline.py                 # Main ETL orchestration
│   ├── clean.py                    # Data cleaning & standardization
│   ├── enrich.py                   # Feature engineering & enrichment
│   ├── model.py                    # DuckDB Star Schema implementation
│   ├── files_schema.py             # Dataset schema documentation generator
│   ├── eda.py                      # Exploratory data analysis
│   ├── geo_analysis.py             # Geographic analysis
│   ├── temporal.py                 # Temporal trend analysis
│   ├── host_analysis.py            # Host and supply-side analysis
│   ├── review.py                   # Review and demand-side analysis
│   ├── nlp_analysis.py             # NLP pipeline
│   ├── llm_insights.py             # LLM-powered insights & RAG
│   └── recommendation_system.py    # Listing recommendation engine
├── analysis.ipynb                  # Interactive SQL analysis notebook
├── requirements.txt
├── .env
└── README.md
```

---

# Dataset Schema Documentation

The project includes an automated schema documentation utility that analyzes all processed datasets and generates detailed documentation.

The schema report provides:

- **Column names**
- **Data types**
- **Sample values**
- **Minimum and maximum values** for numerical columns
- **Categorical/Text indicators** for non-numeric columns

Run:

```bash
python src/files_schema.py <city_name>
```

Example:

```bash
python src/files_schema.py new-york-city
```

Generated schema documentation is stored in:

```text
reports/
```

Example generated documentation:

- listings.csv schema
- calendar.csv schema
- reviews.csv schema

---

# Setup

## 1. Clone the Repository

```bash
git clone <repository-url>

cd airbnb-market-intelligence-pipeline
```

---

## 2. Install Dependencies

Ensure **Python 3.10+** is installed.

Install required packages:

```bash
pip install -r requirements.txt
```

Install NLP language model:

```bash
python -m spacy download en_core_web_sm
```

---

## 3. Configure Environment Variables

Create a `.env` file in the project root.

```env
GEMINI_API_KEY=your_api_key_here
```

> The `.env` file is included in `.gitignore` to protect API credentials.

---

## 4. Configure Dataset Sources

Before running the pipeline, update:

```text
config/config.yaml
```

with the required Inside Airbnb dataset URLs.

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

## Step 1 — Run Data Engineering Pipeline

The main pipeline downloads, validates, cleans, enriches, and models Airbnb data into a DuckDB analytical warehouse.

Run:

```bash
python src/pipeline.py <city_name>
```

Example:

```bash
python src/pipeline.py new-york-city
```

Generated outputs:

- Cleaned datasets
- Enriched datasets
- DuckDB warehouse
- Metadata records
- Validation logs

---

## Step 2 — Interactive SQL Analysis

The project includes an interactive notebook for querying and validating the analytical warehouse.

Open:

```text
analysis.ipynb
```

The notebook connects directly to:

```text
data/airbnb_warehouse.db
```

It enables:

- SQL exploration
- Data validation
- Business metric analysis

---

# Step 3 — Exploratory Data Analysis

Generate analytical reports and visualizations.

## Summary Statistics

```bash
python src/eda.py <city_name>
```

## Geographic Analysis

```bash
python src/geo_analysis.py <city_name>
```

## Temporal Analysis

```bash
python src/temporal.py <city_name>
```

## Host Analysis

```bash
python src/host_analysis.py <city_name>
```

## Review Analysis

```bash
python src/review.py <city_name>
```

All generated reports are stored in:

```text
reports/
```

---

# NLP & AI Features

## Review NLP Analysis

Analyze Airbnb guest reviews using NLP techniques.

Run:

```bash
python src/nlp_analysis.py <city_name>
```

Capabilities:

- Sentiment analysis
- Topic discovery
- Named Entity Recognition

---

# LLM-Powered Insights

## Generate Executive Summary

```bash
python src/llm_insights.py <city_name> summarize
```

Generates business-oriented insights from analytical outputs.

---

## Retrieval-Augmented Question Answering (RAG)

```bash
python src/llm_insights.py <city_name> qa
```

Allows natural language querying over generated insights.

---

## Listing Improvement Recommendations

```bash
python src/llm_insights.py <city_name> recommend --listing-id <listing_id>
```

Example:

```bash
python src/llm_insights.py new-york-city recommend --listing-id 12345
```

Provides AI-generated recommendations to improve listing performance.

---

# Recommendation System

Launch the interactive listing recommendation system.

```bash
python src/recommendation_system.py <city_name> --interactive
```

---

# Technologies Used

- **Python**
- **DuckDB**
- **SQLite**
- **Pandas**
- **NumPy**
- **PyYAML**
- **spaCy**
- **Scikit-learn**
- **Sentence Transformers**
- **Google Gemini API**
- **FAISS**
- **Retrieval-Augmented Generation (RAG)**
- **Matplotlib**
- **Seaborn**

---

# Project Deliverables

This repository includes:

- Production-ready ETL pipeline
- Incremental data processing framework
- Data quality validation system
- Automated schema documentation
- DuckDB star schema warehouse
- Exploratory data analysis reports
- Business intelligence insights
- NLP-based review analytics
- LLM-powered executive summaries
- Retrieval-Augmented Generation (RAG) system
- AI-powered listing recommendation engine

---

# Author

**Sajini Gunasinghe**

BSc (Hons) Information Technology  
Specialization in Data Science

**Expernetic Data Engineering Intern Assessment**
