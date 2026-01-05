
from fastapi import FastAPI, UploadFile, File, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import subprocess
#from .analyzer import suggest_locations
from typing import Optional
import shutil
#from .analyze_script import analyze_script_file
import uuid, os
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from tempfile import NamedTemporaryFile
from urllib.parse import urljoin
from fastapi.responses import StreamingResponse
import io, json, math
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe for servers
import matplotlib.pyplot as plt

from collections import Counter, defaultdict
import re


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)




import logging
import pandas as pd
from .plots import generate_emotion_plots   # if running package mode
# or: from plots import generate_emotion_plots  # if running in script mode inside backend/
logger = logging.getLogger("movie_tools")
logging.basicConfig(level=logging.INFO)


# local module imports (robust for both package and script mode)
try:
    # when running as package: python -m uvicorn backend.main:app
    from .analyzer import suggest_locations
    from .analyze_script import analyze_script_file
except Exception:
    # when running inside backend/ with: uvicorn main:app
    from analyzer import suggest_locations
    from analyze_script import analyze_script_file


app = FastAPI()
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")
# Enable CORS so the frontend can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For testing, allow all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Function to call Ollama for enhancement
def enhance_text_with_ollama(input_text: str) -> str:
    prompt = (
        "Enhance this movie dialogue for grammar, clarity, and readability. "
        "Do NOT add new lines or new characters. "
        "Return the output strictly in the format: CHARACTER: dialogue line\n\n"
        f"{input_text}"
    )
    try:
        result = subprocess.run(
            ["ollama", "run", "mistral:latest"],
            input=prompt,
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            return result.stdout.strip()
        else:
            return f"Ollama failed. stderr: {result.stderr}, stdout: {result.stdout}"
    except Exception as e:
        return f"Exception: {str(e)}"

# Endpoint to upload a text file
@app.post("/enhance-file")
async def enhance_file(file: UploadFile = File(...)):
    contents = await file.read()
    dialogue = contents.decode("utf-8")

    enhanced_dialogue = enhance_text_with_ollama(dialogue)

    # Split by newline and remove empty lines
    dialogue_lines = [line.strip() for line in enhanced_dialogue.split("\n") if line.strip()]

    return {"enhanced_dialogue": dialogue_lines}

# --------------------------------------------
# 🎥 2. Location Suggestion Endpoint
# (accepts multipart file OR JSON { "script": "..." })
# --------------------------------------------

@app.post("/suggest-locations")
async def get_suggestions(request: Request, file: Optional[UploadFile] = File(None)):
    """
    Accepts either:
      - multipart form upload (file field name 'file') -> preferred for frontend
      - or JSON body: {"script": "text..."}
    Returns: {"suggestions": [ {location, description, scenes, tier}, ... ]}
    """
    # 1) If a file is provided in form-data (preferred)
    if file is not None:
        try:
            contents = await file.read()
            script_text = contents.decode("utf-8", errors="ignore")
        except Exception as e:
            logger.exception("Failed to read uploaded file for suggestions")
            raise HTTPException(status_code=400, detail=f"Could not read uploaded file: {e}")
    else:
        # 2) Try JSON payload
        try:
            payload = await request.json()
            script_text = payload.get("script", "")
        except Exception:
            raise HTTPException(status_code=400, detail="No file uploaded and body is not valid JSON with 'script' key.")

    if not script_text or len(script_text.strip()) < 20:
        raise HTTPException(status_code=400, detail="Script is empty or too short to analyze.")

    # Call analyzer (returns list of suggestion dicts)
    try:
        suggestions = suggest_locations(script_text)
    except Exception as e:
        logger.exception("Analyzer failed")
        raise HTTPException(status_code=500, detail="Internal analyzer error")

    return {"suggestions": suggestions}




# insert near top if not already present
from urllib.parse import urljoin
import logging

logger = logging.getLogger("movie_tools")
logging.basicConfig(level=logging.INFO)

# make sure this line (or similar) exists ONCE in the module (you already have it)
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

# Updated analyze endpoint
@app.post("/analyze-script")
async def analyze_script_endpoint(request: Request, file: UploadFile = File(...)):
    # validate filename
    filename = file.filename or ""
    if not (filename.lower().endswith(".txt") or filename.lower().endswith(".pdf")):
        raise HTTPException(status_code=400, detail="Only .txt or .pdf script files are supported.")

    # ensure uploads dir exists
    UPLOAD_DIR = "./uploads"
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    uid = uuid.uuid4().hex
    local_path = os.path.join(UPLOAD_DIR, f"{uid}_{os.path.basename(filename)}")
    try:
        # save uploaded file to disk
        with open(local_path, "wb") as out_f:
            shutil.copyfileobj(file.file, out_f)
    except Exception as e:
        logger.exception("Failed to save uploaded file")
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {e}")

    # run analysis
    try:
        csv_path, summary = analyze_script_file(local_path)
    except Exception as e:
        logger.exception("Analysis failed")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")

    # csv_path is something like './outputs/abcd_example_char_lines.csv'
    # convert to an HTTP URL that the frontend can open:
    csv_basename = os.path.basename(csv_path)
    # Use request.base_url to construct absolute URL for the running server
    # request.base_url gives e.g. "http://127.0.0.1:8000/"
    csv_url = urljoin(str(request.base_url), f"outputs/{csv_basename}")

    # also return csv_path (filesystem) if you need it server-side for debug
    return JSONResponse({"csv_url": csv_url, "csv_path": csv_path, "summary": summary})

# --- EMOTION GRAPH GENERATION ENDPOINT ---
@app.post("/emotion-graphs")
async def generate_emotion_graphs(request: Request, file: UploadFile = File(...)):
    """
    Accepts a CSV (from script analysis) and returns URLs of generated emotion plots.
    """
    import pandas as pd
    from .plots import generate_emotion_plots  # adjust if needed

    filename = file.filename or ""
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported for emotion plotting.")

    UPLOAD_DIR = "./uploads"
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    uid = uuid.uuid4().hex
    local_path = os.path.join(UPLOAD_DIR, f"{uid}_{os.path.basename(filename)}")

    # --- Save uploaded CSV ---
    try:
        with open(local_path, "wb") as out_f:
            shutil.copyfileobj(file.file, out_f)
    except Exception as e:
        logger.exception("Failed to save uploaded CSV file")
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded CSV: {e}")

    # --- Read CSV and generate emotion plots ---
    try:
        df = pd.read_csv(local_path)
    except Exception as e:
        logger.exception("Failed to read CSV")
        raise HTTPException(status_code=400, detail=f"Invalid CSV format: {e}")

    try:
        # derive script name (fallback to file stem)
        script_name = os.path.splitext(os.path.basename(filename))[0]
        plot_urls = generate_emotion_plots(df, out_dir="./outputs", script_name=script_name)
        # make absolute URLs
        plot_urls = [urljoin(str(request.base_url), url.lstrip("/")) for url in plot_urls]
    except Exception as e:
        logger.exception("Plot generation failed")
        raise HTTPException(status_code=500, detail=f"Plot generation failed: {e}")

    return JSONResponse({
        "script_name": script_name,
        "plots": plot_urls,
        "num_plots": len(plot_urls)
    })
@app.post("/character-feedback")
async def character_feedback(file: UploadFile = File(...)):
    """
    Accept a CSV with columns (speaker, text, sentiment)
    Return per-character suggestions and overall feedback
    """
    import pandas as pd
    from .feedback import compute_character_feedback

    tmp_path = f"./uploads/tmp_{uuid.uuid4().hex}.csv"
    with open(tmp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    df = pd.read_csv(tmp_path)
    suggestion_df, overall = compute_character_feedback(df)
    return JSONResponse({
        "overall_feedback": overall,
        "suggestions": suggestion_df.to_dict(orient="records")
    })


CSS_COLORS = {
    "black":"#000000","white":"#FFFFFF","red":"#FF0000","lime":"#00FF00","blue":"#0000FF","yellow":"#FFFF00",
    "cyan":"#00FFFF","aqua":"#00FFFF","magenta":"#FF00FF","fuchsia":"#FF00FF","silver":"#C0C0C0",
    "gray":"#808080","grey":"#808080","maroon":"#800000","olive":"#808000","green":"#008000",
    "purple":"#800080","teal":"#008080","navy":"#000080","orange":"#FFA500","brown":"#A52A2A",
    "pink":"#FFC0CB","gold":"#FFD700","crimson":"#DC143C","indigo":"#4B0082","violet":"#EE82EE",
    "skyblue":"#87CEEB","salmon":"#FA8072","beige":"#F5F5DC","tan":"#D2B48C","turquoise":"#40E0D0",
    "olive":"#808000","khaki":"#F0E68C","coral":"#FF7F50","plum":"#DDA0DD","chocolate":"#D2691E"
}

EMOTION_COLORS = {
    "joy": "#F7C948", "sadness": "#4C6EF5", "anger": "#E03131", "fear": "#495057",
    "surprise": "#15AABF", "disgust": "#2B8A3E", "trust": "#82C91E", "anticipation": "#FD7E14"
}

EMOTION_LEXICON = {
    "joy": {"happy","joy","delight","smile","laugh","love","cheer","bliss","ecstatic","glad","relief"},
    "sadness": {"sad","cry","tears","grief","sorrow","lonely","despair","mourn","heartbroken","gloom"},
    "anger": {"angry","rage","furious","shout","yell","hate","resent","spite","wrath","irritated"},
    "fear": {"fear","scared","afraid","terror","panic","tremble","horror","dread","anxious","nervous"},
    "surprise": {"surprise","startled","astonished","sudden","shock","unexpected","gasp","stunned"},
    "disgust": {"disgust","nausea","revolt","gross","filthy","stink","repulse","abhorrent","detest"},
    "trust": {"trust","faith","secure","safe","reliable","depend","certain","assure","confidence"},
    "anticipation": {"anticipate","await","eager","hope","expect","tense","foresee","suspense","yearn"}
}


def hex_to_rgb(h): h=h.lstrip('#'); return tuple(int(h[i:i+2],16) for i in (0,2,4))
def rgb_to_hex(rgb): return "#{:02X}{:02X}{:02X}".format(*rgb)
def clamp(v,lo,hi): return max(lo,min(hi,v))
def adjust_brightness(hex_color,factor):
    r,g,b = hex_to_rgb(hex_color)
    r = clamp(int(r*factor),0,255)
    g = clamp(int(g*factor),0,255)
    b = clamp(int(b*factor),0,255)
    return rgb_to_hex((r,g,b))

def mix_colors(weighted_hexes):
    if not weighted_hexes: return "#808080"
    total = sum(w for _,w in weighted_hexes) or 1.0
    r = sum(hex_to_rgb(h)[0]*w for h,w in weighted_hexes)/total
    g = sum(hex_to_rgb(h)[1]*w for h,w in weighted_hexes)/total
    b = sum(hex_to_rgb(h)[2]*w for h,w in weighted_hexes)/total
    return rgb_to_hex((int(round(r)),int(round(g)),int(round(b))))

def extract_color_mentions(text):
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    counts = Counter(t for t in tokens if t in CSS_COLORS)
    return counts

def emotion_scores(text):
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    scores = defaultdict(int)
    for emo, words in EMOTION_LEXICON.items():
        for t in tokens:
            if t in words:
                scores[emo] += 1
    return scores

def palette_from_script(text, top_n=3):
    color_counts = extract_color_mentions(text)
    emo_counts = emotion_scores(text)
    top_named = [CSS_COLORS[name] for name,_ in color_counts.most_common(top_n)]
    total_emo = sum(emo_counts.values())
    if total_emo:
        weighted = [(EMOTION_COLORS[e],c) for e,c in emo_counts.items() if c>0]
        blended = mix_colors(weighted)
    else:
        weighted = [(v,1) for v in EMOTION_COLORS.values()]
        blended = mix_colors(weighted)
    lighter = adjust_brightness(blended,1.25)
    darker  = adjust_brightness(blended,0.78)
    palette = []
    for h in top_named + [blended,lighter,darker]:
        if h and h not in palette:
            palette.append(h)
    while len(palette)<5:
        palette.append(adjust_brightness(blended,0.9+0.05*len(palette)))
    return palette[:5], color_counts, emo_counts, blended


@app.post("/color-palette")
async def generate_color_palette(request: Request, file: Optional[UploadFile] = File(None)):
    """
    Accepts a movie script (as .txt upload or JSON {script: "..."}).
    Returns a 5-color palette + stats.
    """
    if file:
        try:
            contents = await file.read()
            text = contents.decode("utf-8", errors="ignore")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not read uploaded file: {e}")
    else:
        try:
            payload = await request.json()
            text = payload.get("script","")
        except Exception:
            raise HTTPException(status_code=400, detail="No valid 'script' provided.")

    if not text.strip():
        raise HTTPException(status_code=400, detail="Script is empty.")

    try:
        palette, color_counts, emo_counts, blended = palette_from_script(text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate palette: {e}")

    return JSONResponse({
        "palette": palette,
        "mentioned_colors": color_counts.most_common(5),
        "emotion_counts": dict(emo_counts),
        "blended_tone": blended
    })