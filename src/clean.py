"""
Data Cleaning & Standardization Module 

This module takes raw DataFrames and applies specific transformations:
1. Standardizes financial columns
2. Parses dates into standard ISO formats
3. Normalizes categorical text
4. Handles missing values appropriately
5. Standardizes geographic data (coordinate precision, city names)
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger("clean")

def clean_financials(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Requirement 1: Standardize price columns (remove symbols, cast to numeric)."""
    for col in columns:
        if col in df.columns:
            # Remove $, commas, and whitespace, then cast to float
            df[col] = df[col].astype(str).str.replace(r'[$\s,]', '', regex=True)
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

def clean_dates(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Requirement 2: Parse and standardize date fields."""
    for col in columns:
        if col in df.columns:
            # pd.to_datetime handles varying formats and converts to standard YYYY-MM-DD
            df[col] = pd.to_datetime(df[col], errors='coerce')
    return df

def normalize_text(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Requirement 3: Normalize free-text categorical fields."""
    for col in columns:
        if col in df.columns:
            # Lowercase, strip trailing/leading spaces
            df[col] = df[col].astype(str).str.lower().str.strip()
            # Replace empty strings created by the strip back to proper NaNs
            df[col] = df[col].replace({'nan': np.nan, '': np.nan})
    return df

def clean_listings(df: pd.DataFrame) -> pd.DataFrame:
    """Master cleaning pipeline specifically for the listings table."""
    logger.info("Starting cleaning process for 'listings' table...")

    # 1. Financials
    df = clean_financials(df, ['price'])

    # 2. Dates
    df = clean_dates(df, ['host_since', 'first_review', 'last_review'])

    # 3. Text & Categories
    df = normalize_text(df, ['property_type', 'room_type'])

    # 4. Handle Missing Values
    # Strategy A: Sentinel Values for missing review scores (meaning "No Reviews Yet")
    review_cols = [c for c in df.columns if 'review_scores' in c]
    for col in review_cols:
        df[col] = df[col].fillna(0.0) 
    
    # Strategy B: Explicit nulls/defaults for critical text fields
    if 'name' in df.columns:
        df['name'] = df['name'].fillna("Title Not Provided")
    
    # Strategy C: Imputation for missing physical attributes (assume 1 bed/bath if missing)
    if 'beds' in df.columns:
        df['beds'] = df['beds'].fillna(1.0)
    if 'bedrooms' in df.columns:
        df['bedrooms'] = df['bedrooms'].fillna(1.0)

    # 5. Standardize Geographic Fields
    logger.info("Standardizing geographic fields...")
    if 'latitude' in df.columns and 'longitude' in df.columns:
        # Round to 5 decimal places (accurate to about 1 meter, standard for analytics)
        df['latitude'] = df['latitude'].round(5)
        df['longitude'] = df['longitude'].round(5)
    
    # Enforce a standardized City name for cross-city merging later
    df['city_standardized'] = "New York City"

    # 6. Flag & Remove Invalid Records (Documentation Decision)
    # Decision: A listing is useless for analytics without an ID or a valid price.
    initial_rows = len(df)
    df = df.dropna(subset=['id', 'price'])
    df = df[df['price'] >= 0] # Price cannot be negative
    dropped_rows = initial_rows - len(df)
    logger.info(f"Dropped {dropped_rows} records that failed hard validation rules (missing ID or invalid price).")

    return df

def clean_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Master cleaning pipeline specifically for the calendar table."""
    logger.info("Starting cleaning process for 'calendar' table...")
    df = clean_financials(df, ['price', 'adjusted_price'])
    df = clean_dates(df, ['date'])
    
    # Drop rows where critical calendar mapping is missing
    df = df.dropna(subset=['listing_id', 'date'])
    return df