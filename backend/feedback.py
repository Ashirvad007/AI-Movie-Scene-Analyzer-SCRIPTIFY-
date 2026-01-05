import pandas as pd

def compute_character_feedback(df: pd.DataFrame):
    if "speaker" not in df.columns or "sentiment" not in df.columns:
        raise ValueError("CSV must contain 'speaker' and 'sentiment' columns.")
    df = df.copy()
    df["sentiment"] = pd.to_numeric(df["sentiment"], errors="coerce").fillna(0.0)
    char_stats = (
        df.groupby("speaker")
          .agg(avg_sentiment=("sentiment", "mean"),
               total_lines=("text", "count"))
          .reset_index()
          .rename(columns={"speaker": "character"})
    )
    suggestions = []
    for _, row in char_stats.iterrows():
        char = row['character']
        avg = row['avg_sentiment']
        total = int(row['total_lines'])
        s = ""
        if avg > 0.2: s += "Generally positive. Add vulnerability or conflict. "
        elif avg < -0.2: s += "Negative/conflicted. Add backstory or growth. "
        else: s += "Neutral tone. Add quirks for memorability. "
        if total < 5: s += "Too few lines — expand scenes."
        elif total > 20: s += "Dominant character — ensure clear transformation."
        suggestions.append({
            "character": char,
            "avg_sentiment": round(avg, 2),
            "total_lines": total,
            "development_suggestion": s.strip()
        })
    df_out = pd.DataFrame(suggestions)
    top = df_out.head(3)["character"].tolist() if len(df_out) else []
    overall = f"Top focus: {', '.join(top)}."
    return df_out, overall
