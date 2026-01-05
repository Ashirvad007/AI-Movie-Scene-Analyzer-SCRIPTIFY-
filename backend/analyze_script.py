# backend/analyze_script.py
import os, re, json
from typing import Tuple, List, Dict, Optional
import pandas as pd
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import PyPDF2

OUT_DIR = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# tweakable
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
MOTIVATION_MODEL = "google/flan-t5-small"
BATCH_SIZE = 16

def load_text_file(path: str) -> str:
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()

def extract_text_from_pdf(path: str) -> str:
    text = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for p in reader.pages:
            text.append(p.extract_text() or "")
    return "\n".join(text)

scene_heading_re = re.compile(r'^\s*(INT\.|EXT\.|INT/EXT\.|SCENE|FADE IN|CUT TO:)', re.IGNORECASE)
numeric_scene_re = re.compile(r'^\s*Scene\s+\d+', re.IGNORECASE)

def split_into_scenes(text: str):
    lines = text.splitlines()
    scenes, cur = [], {"heading": "START", "lines": []}
    for line in lines:
        if scene_heading_re.match(line) or numeric_scene_re.match(line):
            if cur['lines']:
                scenes.append(cur)
            cur = {"heading": line.strip(), "lines": []}
        else:
            cur['lines'].append(line.rstrip())
    if cur['lines']:
        scenes.append(cur)
    return scenes or [{"heading":"FULL_SCRIPT","lines": text.splitlines()}]

def extract_dialogues(scene_lines):
    dialogues, i, n = [], 0, len(scene_lines)
    while i < n:
        line = scene_lines[i].strip()
        # speaker-style UPPERCASE line (simple heuristic)
        if line and line.upper() == line and 1 <= len(line) <= 40 and ':' not in line:
            speaker = line; i += 1; text_lines = []
            while i < n:
                l = scene_lines[i].rstrip()
                if l.strip() and l.strip().upper() == l.strip() and 1 <= len(l.strip()) <= 40 and ':' not in l:
                    break
                text_lines.append(l.strip()); i += 1
            utterance = " ".join([t for t in text_lines if t])
            if utterance:
                dialogues.append((speaker, utterance, i))
            continue
        m = re.match(r'^([A-Z][A-Z0-9_ ]{0,40}):\s*(.+)', line)
        if m:
            speaker, utterance = m.group(1).strip(), m.group(2).strip()
            i += 1
            while i < n:
                l = scene_lines[i].rstrip()
                if l.strip() and (l.strip().upper() == l.strip() and 1 <= len(l.strip()) <= 40 and ':' not in l):
                    break
                if re.match(r'^[A-Z][A-Z0-9_ ]{0,40}:\s*', l): break
                utterance += " " + l.strip(); i += 1
            dialogues.append((speaker, utterance, i)); continue
        i += 1
    return dialogues

def extract_events_spacy(nlp, text: str):
    doc, events = nlp(text), []
    for token in doc:
        if token.pos_ == "VERB":
            objs = [ch.text for ch in token.children if ch.dep_ in ("dobj", "pobj", "iobj")]
            if objs:
                events.append((token.lemma_, " ".join(objs)))
            else:
                events.append((token.lemma_, None))
    return events

def batchify(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i:i+batch_size]

def analyze_script_text(text: str, script_name: str = "script") -> Tuple[str, Dict]:
    """
    Runs the analysis and returns path_to_csv, summary_dict.
    """
    scenes = split_into_scenes(text)
    all_dialogues = []
    for si, s in enumerate(scenes):
        pairs = extract_dialogues(s['lines'])
        for spk, utt, _ in pairs:
            all_dialogues.append((spk, utt, si))

    # Load models (do this once per process run; heavy)
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    vader = SentimentIntensityAnalyzer()
    # emotion model pipeline
    emotion_pipe = pipeline("text-classification", model=EMOTION_MODEL, return_all_scores=True)
    # motivation model
    tokenizer = AutoTokenizer.from_pretrained(MOTIVATION_MODEL)
    mot_model = AutoModelForSeq2SeqLM.from_pretrained(MOTIVATION_MODEL)
    mot_pipe = pipeline("text2text-generation", model=mot_model, tokenizer=tokenizer)

    sentiments = [vader.polarity_scores(t)['compound'] for _, t, _ in all_dialogues]

    emotions_all = []
    for batch in batchify([d[1] for d in all_dialogues], BATCH_SIZE):
        res = emotion_pipe(batch)
        for out in res:
            emotions_all.append({e['label'].lower(): float(e['score']) for e in out})

    rows = []
    texts_for_mot = []
    idx_rows = []
    for i, (speaker, text_ut, scene_idx) in enumerate(all_dialogues):
        ev = extract_events_spacy(nlp, text_ut)
        emo_dict = emotions_all[i] if i < len(emotions_all) else {}
        dom_label = max(emo_dict, key=emo_dict.get) if emo_dict else "neutral"
        dom_score = float(emo_dict.get(dom_label, 0.0))
        rows.append({
            'script': script_name,
            'scene': scene_idx,
            'speaker': speaker,
            'text': text_ut,
            'sentiment': float(sentiments[i]) if i < len(sentiments) else 0.0,
            'emotion_label': dom_label,
            'emotion_score': dom_score,
            'emotions_full': json.dumps(emo_dict),
            'events': ev,
            'motivation': None
        })
        if ev:
            event_sent = "; ".join([f"{v} {o or ''}".strip() for v, o in ev])
            texts_for_mot.append(event_sent); idx_rows.append(len(rows)-1)

    # Motivations: run generation for each event
    if texts_for_mot:
        prompts = [f"Event: {t}\nQuestion: What might the character's motivation be? Answer briefly:" for t in texts_for_mot]
        for batch in batchify(prompts, BATCH_SIZE):
            outs = mot_pipe(batch, max_length=60)
            for out in outs:
                if idx_rows:
                    rows[idx_rows.pop(0)]['motivation'] = out.get('generated_text') or None

    df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, f"{script_name}_char_lines.csv")
    df.to_csv(out_path, index=False)

    # summary: basic stats
    summary = {
        "script_name": script_name,
        "num_scenes": len(scenes),
        "num_dialogues": len(all_dialogues),
        "top_characters": df['speaker'].value_counts().head(10).to_dict()
    }
    return out_path, summary

# wrapper to accept a file path and call analyze
def analyze_script_file(file_path: str, script_name: Optional[str] = None):
    if file_path.lower().endswith(".pdf"):
        text = extract_text_from_pdf(file_path)
    else:
        text = load_text_file(file_path)
    name = script_name or os.path.splitext(os.path.basename(file_path))[0]
    return analyze_script_text(text, script_name=name)
