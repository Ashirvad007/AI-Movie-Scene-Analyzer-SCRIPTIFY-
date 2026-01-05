# backend/plots.py
"""
Standalone plotting helper for the script-analysis app.

Generates:
 - timeline_<script>_<CHAR>.png    (one per top character)
 - stacked_emotions_<script>.png   (stacked bar per character)
 - pie_emotions_<script>.png       (overall emotion pie)

Usage:
    from plots import generate_emotion_plots
    urls = generate_emotion_plots(df, out_dir="./outputs", script_name="my_script", max_chars=6)
    # urls -> list of strings like ['/outputs/timeline_my_script_CHAR.png', ...]
"""

from typing import List
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless backend
import matplotlib.pyplot as plt

DEFAULT_OUT_DIR = "./outputs"

def _normalize_emotion_label(x):
    """If emotion stored as JSON or dict-like, normalize to top label string."""
    if x is None:
        return "neutral"
    if isinstance(x, str):
        x_strip = x.strip()
        # try parse JSON-like dict string
        if (x_strip.startswith("{") or x_strip.startswith("[")) and (":" in x_strip or '"' in x_strip):
            try:
                parsed = json.loads(x_strip)
                if isinstance(parsed, dict) and parsed:
                    return max(parsed.keys(), key=lambda k: parsed.get(k, 0))
            except Exception:
                pass
        return x
    if isinstance(x, dict):
        if x:
            return max(x.keys(), key=lambda k: x.get(k, 0))
        return "neutral"
    return str(x)

def _emotion_order(labels: List[str]) -> List[str]:
    """Return a stable order for emotion labels (prefer common emotions)."""
    base = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
    seen = []
    for b in base:
        if b in labels:
            seen.append(b)
    for lab in sorted(set(labels) - set(seen)):
        seen.append(lab)
    return seen

def _safe_name(s: str) -> str:
    """Make a filename-safe version of a string."""
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in s).strip("_")

def generate_emotion_plots(df: pd.DataFrame,
                           out_dir: str = DEFAULT_OUT_DIR,
                           script_name: str = "script",
                           max_chars: int = 6) -> List[str]:
    """
    Create and save emotion plots (PNG) and return list of relative URLs served from /outputs/.
    - timeline for top characters (timeline_<script>_<CHAR>.png) up to max_chars
    - stacked bar distribution across top characters (stacked_emotions_<script>.png)
    - overall emotion pie chart (pie_emotions_<script>.png)
    """
    os.makedirs(out_dir, exist_ok=True)
    urls: List[str] = []

    # Defensive: require speaker and emotion_label
    if 'speaker' not in df.columns or 'emotion_label' not in df.columns:
        return urls

    df = df.copy()
    df['emotion_label'] = df['emotion_label'].apply(_normalize_emotion_label).fillna('neutral')

    # determine order of emotions globally (for consistent mapping)
    all_emotions = sorted(set(df['emotion_label'].astype(str).unique().tolist()))
    emotion_order = _emotion_order(all_emotions)

    # ---------- Timeline per top character ----------
    try:
        # take top characters by dialogue count (limit to max_chars)
        top_chars = df['speaker'].value_counts().head(max_chars).index.tolist()
        for char in top_chars:
            char_df = df[df['speaker'] == char].reset_index(drop=True)
            if char_df.empty:
                continue
            labels = char_df['emotion_label'].astype(str).tolist()
            # local unique order for this character so timeline y-axis is compact
            unique_labels = _emotion_order(labels)
            mapping = {lab: i for i, lab in enumerate(unique_labels)}
            y = [mapping.get(l, mapping.get("neutral", 0)) for l in labels]
            x = list(range(len(y)))

            plt.figure(figsize=(10, 4.5))
            plt.plot(x, y, marker='o', linewidth=2)
            plt.ylim(-0.5, max(0, len(unique_labels)-1) + 0.5)
            plt.yticks(range(len(unique_labels)), unique_labels)
            plt.xlabel("Dialogue Lines")
            plt.ylabel("Emotion")
            plt.title(f"Emotion Timeline for {char}")
            plt.grid(alpha=0.15, axis='y')
            fname = f"timeline_{_safe_name(script_name)}_{_safe_name(str(char))}.png"
            outpath = os.path.join(out_dir, fname)
            plt.tight_layout()
            plt.savefig(outpath)
            plt.close()
            urls.append(f"/outputs/{fname}")
    except Exception:
        try:
            plt.close()
        except Exception:
            pass

    # ---------- Stacked bar: distribution per character ----------
    try:
        top_chars_all = df['speaker'].value_counts().head(max_chars).index.tolist()
        pivot = pd.crosstab(df['speaker'], df['emotion_label']).reindex(index=top_chars_all).fillna(0)
        if pivot.shape[0] > 0 and pivot.shape[1] > 0:
            emotions = _emotion_order(list(pivot.columns))
            pivot = pivot.reindex(columns=emotions, fill_value=0)

            plt.figure(figsize=(12,6))
            bottoms = np.zeros(len(pivot))
            x = np.arange(len(pivot))
            for emo in pivot.columns:
                vals = pivot[emo].values
                plt.bar(x, vals, bottom=bottoms, label=emo)
                bottoms = bottoms + vals

            plt.xticks(x, pivot.index, rotation=30, ha='right')
            plt.ylabel("Frequency")
            plt.title("Emotion Distribution per Character")
            plt.legend(title="Emotion", bbox_to_anchor=(1.02, 1), loc='upper left')
            plt.tight_layout()
            stacked_fname = f"stacked_emotions_{_safe_name(script_name)}.png"
            stacked_path = os.path.join(out_dir, stacked_fname)
            plt.savefig(stacked_path)
            plt.close()
            urls.append(f"/outputs/{stacked_fname}")
    except Exception:
        try:
            plt.close()
        except Exception:
            pass

    # ---------- Pie chart: overall emotion distribution ----------
    try:
        overall = df['emotion_label'].value_counts()
        if overall.sum() > 0:
            emotions_ordered = _emotion_order(list(overall.index))
            counts = [overall.get(e, 0) for e in emotions_ordered]
            labels_filtered = [e for e, c in zip(emotions_ordered, counts) if c > 0]
            counts_filtered = [c for c in counts if c > 0]

            if len(counts_filtered) > 0:
                plt.figure(figsize=(7,7))
                plt.pie(counts_filtered, labels=labels_filtered, autopct='%1.0f%%', startangle=140, wedgeprops=dict(width=0.5))
                plt.title("Overall Emotion Distribution")
                plt.tight_layout()
                pie_fname = f"pie_emotions_{_safe_name(script_name)}.png"
                pie_path = os.path.join(out_dir, pie_fname)
                plt.savefig(pie_path)
                plt.close()
                urls.append(f"/outputs/{pie_fname}")
    except Exception:
        try:
            plt.close()
        except Exception:
            pass

    return urls
