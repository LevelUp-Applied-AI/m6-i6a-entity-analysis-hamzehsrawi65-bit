"""
Module 6 Week A — Integration Task: Entity Analysis

This script:
1. Loads the climate articles corpus.
2. Preprocesses text with language-aware handling.
3. Runs spaCy NER on English articles.
4. Aggregates entity statistics.
5. Creates an entity distribution visualization.
6. Generates a short analytical report.
"""

import itertools
import unicodedata
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import pandas as pd
import spacy


def load_corpus(filepath):
    """
    Read the climate articles CSV file into a DataFrame.

    Args:
        filepath (str): Path to the CSV file.

    Returns:
        pd.DataFrame: Loaded corpus DataFrame unchanged.
    """
    df = pd.read_csv(filepath)
    return df


def preprocess_corpus(df):
    """
    Add a processed_text column with Unicode NFC normalization.

    English rows keep the normalized text.
    Arabic rows are passed through unchanged after normalization.

    Args:
        df (pd.DataFrame): Original articles DataFrame.

    Returns:
        pd.DataFrame: Copy of DataFrame with processed_text column.
    """
    processed_df = df.copy()

    def normalize_text(text):
        # Make sure missing values do not crash the pipeline
        if pd.isna(text):
            return ""

        # NFC normalization makes visually identical characters consistent
        return unicodedata.normalize("NFC", str(text))

    processed_df["processed_text"] = processed_df["text"].apply(normalize_text)

    return processed_df


def run_ner_pipeline(df, nlp):
    """
    Run spaCy NER on English-language rows only.

    Args:
        df (pd.DataFrame): Articles DataFrame.
        nlp: spaCy NLP pipeline.

    Returns:
        pd.DataFrame: Entity DataFrame with text_id, entity_text,
                      entity_label, start_char, and end_char.
    """
    english_df = df[df["language"] == "en"].copy()

    entity_rows = []

    for _, row in english_df.iterrows():
        text_id = row["id"]
        text = row["text"]

        if pd.isna(text):
            continue

        # NER should run on raw text because capitalization and punctuation help entity detection
        doc = nlp(str(text))

        for ent in doc.ents:
            entity_rows.append(
                {
                    "text_id": text_id,
                    "entity_text": ent.text,
                    "entity_label": ent.label_,
                    "start_char": ent.start_char,
                    "end_char": ent.end_char,
                }
            )

    entity_df = pd.DataFrame(
        entity_rows,
        columns=["text_id", "entity_text", "entity_label", "start_char", "end_char"],
    )

    return entity_df


def aggregate_entity_stats(entity_df, articles_df):
    """
    Aggregate entity statistics:
    - Top 20 frequent entities
    - Entity label counts
    - Top co-occurring entity pairs
    - Per-category entity label counts

    Args:
        entity_df (pd.DataFrame): Extracted entities.
        articles_df (pd.DataFrame): Original/preprocessed articles.

    Returns:
        dict: Aggregated statistics.
    """
    if entity_df.empty:
        stats = {
            "top_entities": pd.DataFrame(columns=["entity_text", "entity_label", "count"]),
            "label_counts": {},
            "co_occurrence": pd.DataFrame(columns=["entity_a", "entity_b", "co_count"]),
            "per_category": pd.DataFrame(columns=["category", "entity_label", "count"]),
        }
        return stats

    # Top 20 entities by text + label
    top_entities = (
        entity_df.groupby(["entity_text", "entity_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )

    # Total counts per entity label
    label_counts = entity_df["entity_label"].value_counts().to_dict()

    # Co-occurrence: entities that appear in the same article/text
    pair_counter = Counter()

    for text_id, group in entity_df.groupby("text_id"):
        # Use unique entity names per text so repeated mentions do not inflate pair counts too much
        unique_entities = sorted(set(group["entity_text"].dropna().astype(str)))

        for entity_a, entity_b in itertools.combinations(unique_entities, 2):
            pair_counter[(entity_a, entity_b)] += 1

    co_rows = [
        {
            "entity_a": pair[0],
            "entity_b": pair[1],
            "co_count": count,
        }
        for pair, count in pair_counter.items()
        if count >= 2
    ]

    co_occurrence = (
        pd.DataFrame(co_rows)
        .sort_values("co_count", ascending=False)
        .head(50)
        .reset_index(drop=True)
        if co_rows
        else pd.DataFrame(columns=["entity_a", "entity_b", "co_count"])
    )

    # Per-category entity label counts
    merged = entity_df.merge(
        articles_df[["id", "category"]],
        left_on="text_id",
        right_on="id",
        how="left",
    )

    per_category = (
        merged.groupby(["category", "entity_label"])
        .size()
        .reset_index(name="count")
        .sort_values(["category", "count"], ascending=[True, False])
        .reset_index(drop=True)
    )

    stats = {
        "top_entities": top_entities,
        "label_counts": label_counts,
        "co_occurrence": co_occurrence,
        "per_category": per_category,
    }

    print("\n===== Entity Statistics Summary =====")
    print(f"Total extracted entities: {len(entity_df)}")
    print(f"Unique entities: {entity_df['entity_text'].nunique()}")
    print("\nEntity label counts:")
    for label, count in label_counts.items():
        print(f"{label}: {count}")

    print("\nTop entities:")
    print(top_entities.head(10).to_string(index=False))

    print("\nTop co-occurring pairs:")
    if not co_occurrence.empty:
        print(co_occurrence.head(10).to_string(index=False))
    else:
        print("No co-occurring pairs with count >= 2 found.")

    return stats


def visualize_entity_distribution(stats, output_path="entity_distribution.png"):
    """
    Create and save a bar chart for the top 20 most frequent entities.

    Args:
        stats (dict): Output from aggregate_entity_stats.
        output_path (str): Path to save the chart.
    """
    top_entities = stats["top_entities"]

    if top_entities.empty:
        print("No entities available to visualize.")
        return

    # Reverse order so the largest bar appears at the top in a horizontal chart
    plot_df = top_entities.sort_values("count", ascending=True)

    labels = plot_df["entity_text"] + " (" + plot_df["entity_label"] + ")"
    counts = plot_df["count"]

    plt.figure(figsize=(12, 8))
    plt.barh(labels, counts)

    plt.xlabel("Frequency")
    plt.ylabel("Entity")
    plt.title("Top 20 Most Frequent Entities")
    plt.tight_layout()

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"\nVisualization saved to: {output_path}")


def generate_report(stats, co_occurrence):
    """
    Generate a formatted text report summarizing the entity analysis.

    Args:
        stats (dict): Aggregated entity statistics.
        co_occurrence (pd.DataFrame): Co-occurrence DataFrame.

    Returns:
        str: Formatted report string.
    """
    label_counts = stats["label_counts"]
    top_entities = stats["top_entities"]

    report_lines = []

    report_lines.append("Entity Analysis Report")
    report_lines.append("=" * 30)

    report_lines.append("\nEntity counts per type:")
    for label, count in label_counts.items():
        report_lines.append(f"- {label}: {count}")

    report_lines.append("\nTop 5 most frequent entities:")
    for _, row in top_entities.head(5).iterrows():
        report_lines.append(
            f"- {row['entity_text']} ({row['entity_label']}): {row['count']}"
        )

    report_lines.append("\nTop 3 co-occurring entity pairs:")
    if not co_occurrence.empty:
        for _, row in co_occurrence.head(3).iterrows():
            report_lines.append(
                f"- {row['entity_a']} + {row['entity_b']}: {row['co_count']} texts"
            )
    else:
        report_lines.append("- No strong co-occurring pairs found.")

    report_lines.append("\nSummary:")
    report_lines.append(
        "The entity analysis shows which organizations, locations, dates, and other named entities "
        "appear most frequently across the climate corpus. Frequent ORG and GPE entities can reveal "
        "the main institutions and regions shaping climate discourse, while co-occurrence patterns "
        "help identify relationships between organizations, places, and climate-related topics."
    )

    return "\n".join(report_lines)


if __name__ == "__main__":
    DATA_PATH = "data/climate_articles.csv"
    OUTPUT_CHART = "entity_distribution.png"
    OUTPUT_REPORT = "entity_report.txt"

    print("Loading corpus...")
    articles_df = load_corpus(DATA_PATH)

    print("Preprocessing corpus...")
    processed_df = preprocess_corpus(articles_df)

    print("Loading spaCy model...")
    nlp = spacy.load("en_core_web_sm")

    print("Running NER pipeline...")
    entity_df = run_ner_pipeline(processed_df, nlp)

    print(f"Extracted {len(entity_df)} entities.")

    print("Aggregating entity statistics...")
    stats = aggregate_entity_stats(entity_df, processed_df)

    print("Creating visualization...")
    visualize_entity_distribution(stats, OUTPUT_CHART)

    print("Generating report...")
    report = generate_report(stats, stats["co_occurrence"])

    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\nReport saved to: {OUTPUT_REPORT}")
    print("\n" + report)