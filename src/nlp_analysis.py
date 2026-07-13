
import argparse
import logging
from pathlib import Path
import pandas as pd
import numpy as np
import spacy
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger("nlp_pipeline")
sns.set_style("whitegrid")

ROOT = Path(__file__).resolve().parent.parent

# Load spaCy for Named Entity Recognition
nlp = spacy.load("en_core_web_sm", disable=["parser"])

def analyze_sentiment(reviews_df: pd.DataFrame, master_df: pd.DataFrame, out_dir: Path):
    """Calculates sentiment polarity and correlates it with numerical review scores."""
    logger.info("Running Sentiment Analysis...")
    
    # Sample data for performance if it's massive
    sample_df = reviews_df.sample(min(20000, len(reviews_df)), random_state=42).copy()
    sample_df = sample_df.dropna(subset=["comments"])
    
    # Calculate Polarity (-1.0 to 1.0)
    sample_df["sentiment_polarity"] = sample_df["comments"].apply(lambda x: TextBlob(str(x)).sentiment.polarity)
    
    # Aggregate to listing level and merge with master scores
    listing_sentiment = sample_df.groupby("listing_id")["sentiment_polarity"].mean().reset_index()
    merged = listing_sentiment.merge(master_df[["id", "review_scores_rating"]], left_on="listing_id", right_on="id")
    merged = merged.dropna()

    corr = merged["sentiment_polarity"].corr(merged["review_scores_rating"])
    
    plt.figure(figsize=(8, 6))
    sns.regplot(data=merged, x="sentiment_polarity", y="review_scores_rating", scatter_kws={'alpha':0.3, 's':15}, color="purple")
    plt.title(f"Sentiment Polarity vs. Review Score (r={corr:.3f})")
    plt.xlabel("Average Review Sentiment Polarity")
    plt.ylabel("Overall Review Rating")
    plt.tight_layout()
    plt.savefig(out_dir / "sentiment_correlation.png", dpi=120)
    plt.close()
    
    return corr

def extract_topics(reviews_df: pd.DataFrame, out_dir: Path, n_topics=5):
    """Uses NMF (Non-Negative Matrix Factorization) to surface recurring themes."""
    logger.info("Extracting Topics via NMF...")
    texts = reviews_df["comments"].dropna().sample(min(15000, len(reviews_df)), random_state=42).astype(str)
    
    tfidf_vectorizer = TfidfVectorizer(max_df=0.90, min_df=5, stop_words='english')
    tfidf_matrix = tfidf_vectorizer.fit_transform(texts)
    
    nmf_model = NMF(n_components=n_topics, random_state=42, init='nndsvd')
    nmf_model.fit(tfidf_matrix)
    
    feature_names = tfidf_vectorizer.get_feature_names_out()
    
    with open(out_dir / "topic_modeling_results.txt", "w") as f:
        f.write("Extracted Review Topics (NMF):\n\n")
        for topic_idx, topic in enumerate(nmf_model.components_):
            top_words = [feature_names[i] for i in topic.argsort()[:-10 - 1:-1]]
            f.write(f"Topic {topic_idx + 1}: {', '.join(top_words)}\n")

def perform_ner(reviews_df: pd.DataFrame, out_dir: Path):
    """Extracts Named Entities (Locations, Organizations, Facilities)."""
    logger.info("Performing Named Entity Recognition (NER)...")
    texts = reviews_df["comments"].dropna().sample(min(5000, len(reviews_df)), random_state=42).astype(str)
    
    entities = {"GPE": [], "ORG": [], "FAC": []} # Locations, Orgs, Facilities/Landmarks
    
    for doc in nlp.pipe(texts, batch_size=250):
        for ent in doc.ents:
            if ent.label_ in entities:
                entities[ent.label_].append(ent.text.lower().strip())
                
    with open(out_dir / "ner_extracted_entities.txt", "w") as f:
        f.write("Top Named Entities Extracted from Reviews:\n\n")
        for label, items in entities.items():
            top_items = pd.Series(items).value_counts().head(10)
            f.write(f"--- Top {label} (Locations/Orgs/Landmarks) ---\n")
            f.write(top_items.to_string() + "\n\n")

def interpretable_quality_classifier(reviews_df: pd.DataFrame, out_dir: Path):
    """Builds a classifier and extracts feature importances to predict quality/scores."""
    logger.info("Training Interpretable Language Classifier...")
    df = reviews_df.dropna(subset=["comments"]).sample(min(20000, len(reviews_df)), random_state=42).copy()
    df["comments"] = df["comments"].astype(str)
    
    # Define a proxy for a "Low Score" review using Sentiment as a stand-in for labeling
    # Reviews with negative polarity are labeled as "Complaint/Low Score" (1), else 0
    df["is_complaint"] = (df["comments"].apply(lambda x: TextBlob(x).sentiment.polarity) < 0).astype(int)
    
    X = df["comments"]
    y = df["is_complaint"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    vectorizer = TfidfVectorizer(max_features=2000, stop_words='english', ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    
    clf = LogisticRegression(class_weight='balanced', random_state=42)
    clf.fit(X_train_vec, y_train)
    
    # Feature Importance (Explainable AI interpretation)
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = clf.coef_[0]
    
    top_complaint_words = feature_names[np.argsort(coefs)[-15:]]
    top_praise_words = feature_names[np.argsort(coefs)[:15]]
    
    with open(out_dir / "language_patterns_classifier.txt", "w") as f:
        f.write("Interpretable Model Feature Weights (What drives low/high scores?)\n\n")
        f.write(f"Strongest predictors of a LOW score/complaint:\n{', '.join(reversed(top_complaint_words))}\n\n")
        f.write(f"Strongest predictors of a HIGH score/praise:\n{', '.join(top_praise_words)}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("city", help="City key")
    args = parser.parse_args()
    
    city = args.city
    processed_dir = ROOT / "data" / "processed" / city
    interim_dir = ROOT / "data" / "interim" / city
    out_dir = ROOT / "reports" / "nlp" / city
    out_dir.mkdir(parents=True, exist_ok=True)
    
    master_df = pd.read_csv(processed_dir / f"{city}_master_enriched.csv", low_memory=False)
    
    reviews_path = interim_dir / "reviews_clean.csv"
    if not reviews_path.exists():
        reviews_path = ROOT / "data" / "raw" / city / "reviews.csv"
    reviews_df = pd.read_csv(reviews_path, low_memory=False)
    
    analyze_sentiment(reviews_df, master_df, out_dir)
    extract_topics(reviews_df, out_dir)
    perform_ner(reviews_df, out_dir)
    interpretable_quality_classifier(reviews_df, out_dir)
    logger.info("NLP Module Complete!")