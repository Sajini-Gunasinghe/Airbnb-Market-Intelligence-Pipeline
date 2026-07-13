import pandas as pd
from pathlib import Path

def generate_markdown_schema(file_path: Path, output_file: Path):
    """Reads a CSV and appends a Markdown table of its schema to a report file."""
    try:
        df = pd.read_csv(file_path, low_memory=False)
    except FileNotFoundError:
        # ... (keep existing error handling) ...
        return

    # ---> ADD THIS FILTER BLOCK <---
    # If it's the massive listings file, only keep the important columns
    if "listings" in file_path.name:
        core_columns = [
            'id', 'name', 'host_id', 'host_name', 'neighbourhood_cleansed', 
            'latitude', 'longitude', 'property_type', 'room_type', 'accommodates', 
            'bedrooms', 'price', 'minimum_nights', 'number_of_reviews', 'review_scores_rating'
        ]
        # Only keep the columns that actually exist in the file to avoid KeyError
        cols_to_keep = [c for c in core_columns if c in df.columns]
        df = df[cols_to_keep]
    # --------------------------------

    # 1. Get Data Types
    # ... (keep the rest of the script exactly the same) ...

    # 1. Get Data Types
    schema_df = pd.DataFrame(df.dtypes, columns=['Data Type'])
    schema_df['Data Type'] = schema_df['Data Type'].astype(str)
    
    # 2. Get Sample Values (First non-null value for each column)
    sample_values = []
    for col in df.columns:
        valid_data = df[col].dropna()
        sample_values.append(valid_data.iloc[0] if not valid_data.empty else "NULL")
    schema_df['Sample Value'] = sample_values
    
    # 3. Get Ranges (Min/Max) for numerical columns
    ranges = []
    numeric_df = df.select_dtypes(include=['number'])
    
    for col in df.columns:
        if col in numeric_df.columns:
            col_min = df[col].min()
            col_max = df[col].max()
            ranges.append(f"{col_min} to {col_max}")
        else:
            ranges.append("N/A (Categorical/Text)")
            
    schema_df['Range (Min/Max)'] = ranges
    
    # Clean up
    schema_df.reset_index(inplace=True)
    schema_df.rename(columns={'index': 'Column Name'}, inplace=True)
    
    # Write the markdown table to the file
    with open(output_file, "a", encoding="utf-8") as f:
        f.write(f"### Schema Documentation: `{file_path.name}`\n\n")
        f.write(schema_df.to_markdown(index=False))
        f.write("\n\n---\n\n")
    
    print(f"✅ Appended schema for {file_path.name} to report.")

if __name__ == "__main__":
    # Define paths
    ROOT = Path(__file__).resolve().parent.parent
    city_dir = ROOT / "data" / "raw" / "new-york-city"
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    # The output Markdown file
    output_report = reports_dir / "Schema_Documentation.md"
    
    # Clear the file if it already exists from a previous run
    if output_report.exists():
        output_report.unlink()
        
    # Write the main header
    with open(output_report, "w", encoding="utf-8") as f:
        f.write("# Dataset Schema Exploration\n\n")
    
    # Files to document
    files_to_document = [
        "listings.csv",
        "calendar.csv",
        "reviews.csv"
    ]
    
    print("Generating schema documentation...")
    for filename in files_to_document:
        generate_markdown_schema(city_dir / filename, output_report)
        
    print(f"\n🎉 Done! Your report is saved at: {output_report}")