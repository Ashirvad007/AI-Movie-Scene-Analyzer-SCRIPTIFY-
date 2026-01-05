"""
analyzer.py

Tiered Chennai-first location suggester.

- Tries spaCy NER (GPE/LOC/FAC) first.
- Falls back to keyword/tier matching with stricter rules:
  * word-boundary regex
  * min-match counts and optional co-occurrence ("all" patterns)
  * scene-level association (only suggest a location if keyword(s) appear in at least one scene)
- Outputs list of dicts: {location, description, scenes, tier}
"""
from typing import List, Dict, Optional
import re

# Try spaCy (optional)
try:
    import spacy
    _nlp = spacy.load("en_core_web_sm")
    _HAS_SPACY = True
except Exception:
    _nlp = None
    _HAS_SPACY = False

# Scene header detection (screenplay style)
SCENE_HEADER_RE = re.compile(r'^\s*(INT\.?|EXT\.?|INT/EXT\.?|SCENE)\b', re.IGNORECASE)

def split_into_scenes(script_text: str) -> List[Dict]:
    """Split script by scene headers. Returns list of {title, text}."""
    lines = script_text.splitlines()
    scenes = []
    current_title = "Scene 1"
    current_lines = []
    have_header = False
    idx = 1

    for line in lines:
        if SCENE_HEADER_RE.match(line):
            have_header = True
            # push previous
            if current_lines:
                scenes.append({"title": current_title, "text": "\n".join(current_lines)})
            current_title = line.strip()
            current_lines = []
            idx += 1
        else:
            current_lines.append(line)

    # push last
    if current_lines or not scenes:
        if not have_header:
            current_title = "Scene 1"
        scenes.append({"title": current_title, "text": "\n".join(current_lines)})

    return scenes

def extract_places_spacy(text: str) -> List[str]:
    """Return unique place-like entities using spaCy (GPE/LOC/FAC)."""
    if not _HAS_SPACY or _nlp is None:
        return []
    doc = _nlp(text)
    seen = []
    for ent in doc.ents:
        if ent.label_ in ("GPE", "LOC", "FAC"):
            v = ent.text.strip()
            if v and v.lower() not in [s.lower() for s in seen]:
                seen.append(v)
    return seen

# Helper: word-boundary regex wrapper
def wb(tok: str) -> str:
    return r'\b' + re.escape(tok) + r'\b'

# Tiered location definitions (Chennai-first)
# Each entry can include:
#  - any: list[str] (regex patterns; match any)
#  - all: list[str] (regex patterns that MUST all match in the text or scene to count)
#  - min_any: minimum number of distinct "any" matches required (default 1)
LOCATIONS = [
    # Local (Chennai & immediate areas)
    {
        "location": "Chennai - Marina Beach",
        "tier": "local",
        "any": [wb(t) for t in ["marina beach","marina","marina beach road","marina shore","beach","waves","sea","sand","shore","sunrise","pier","ocean","coast"]],
        "all": [],
        "min_any": 1
    },
    {
        "location": "Chennai - Mylapore / Kapaleeshwarar Temple",
        "tier": "local",
        "any": [wb(t) for t in ["kapaleeshwarar","mylapore","gopuram","kapaleeshwarar temple","kapaleeswarar"]],
        "all": [wb("temple")],
        "min_any": 1
    },
    { 
        "location": "Chennai - T Nagar / Pondy Bazaar",
        "tier": "local",
        "any": [wb(t) for t in ["t nagar","pondy bazaar","pondy","t.nagar","t-nagar","shopping","bazaar","saree","jewellery"]],
        "all": [],
        "min_any": 1
    },
    {
        "location": "Chennai - Royapuram / Harbour",
        "tier": "local",
        "any": [wb(t) for t in ["royapuram","harbour","harbor","port","dock","jetty","wharf","trawler","fisherman","fishing"]],
        "all": [r'\b(boat|boats|fishing|trawler|net)\b'],
        "min_any": 1
    },
    {
        "location": "Chennai - Besant Nagar / Elliot's Beach",
        "tier": "local",
        "any": [wb(t) for t in ["besant nagar","elliot","elliot's beach","elliot beach","besant","promenade","beach road"]],
        "all": [wb("beach")],
        "min_any": 1
    },
    {
        "location": "Chennai - OMR / Tech Parks",
        "tier": "local",
        "any": [wb(t) for t in ["omr","old mahabalipuram road","omr road","it park","tech park","startup","office","corporate","software","employees"]],
        "all": [],
        "min_any": 1
    },
    {
        "location": "Chennai - Film City / EVP Studio",
        "tier": "local",
        "any": [wb(t) for t in ["evp","film city","studio","soundstage","backlot","set","production"]],
        "all": [r'\b(shoot|filming|production|camera|lights|crew|unit)\b'],
        "min_any": 1
    },
    {
        "location": "Mahabalipuram (Mamallapuram)",
        "tier": "local",
        "any": [wb(t) for t in ["mahabalipuram","mamallapuram","shore temple","shore temple","pallava","krishna mandapam","rock carving","monument","sculpture"]],
        "all": [],
        "min_any": 1
    },

    # Regional (within Tamil Nadu / nearby)
    {
        "location": "Pondicherry French Quarter",
        "tier": "regional",
        "any": [wb(t) for t in ["pondicherry","puducherry","white town","french quarter","promenade","boulevard","colonial","french"]],
        "all": [],
        "min_any": 1
    },
    {
        "location": "Kanchipuram Temples",
        "tier": "regional",
        "any": [wb(t) for t in ["kanchipuram","kanchipuram","silk town","gopuram","temple town"]],
        "all": [wb("temple")],
        "min_any": 1
    },
    {
        "location": "Yelagiri Hills",
        "tier": "regional",
        "any": [wb(t) for t in ["yelagiri","yelagiri hills","hill","mist","viewpoint","lake","forest"]],
        "all": [],
        "min_any": 1
    },
    {
        "location": "Vellore Fort",
        "tier": "regional",
        "any": [wb(t) for t in ["vellore","vellore fort","fort","battlement","rampart","stone walls"]],
        "all": [],
        "min_any": 1
    },

    # Fallback (only strong, co-occurring clues)
    {
        "location": "Ooty (Nilgiris)",
        "tier": "fallback",
        # require at least one strong 'any' match AND at least one 'all' pattern match (hill/mist/tea-train combination)
        "any": [r'\btea (estate|plantation)s?\b', r'\btea gardens?\b', r'\bnilgiri(s)?\b', r'\btoy train\b', wb("ooty")],
        "all": [r'\b(hill|mountain|mist|valley|ridge|ghat|tea)\b'],
        "min_any": 1
    },
    {
        "location": "Kochi Backwaters",
        "tier": "fallback",
        "any": [wb(t) for t in ["backwater","backwaters","houseboat","chinese fishing net","kerala backwaters","alleppey","alappuzha"]],
        "all": [r'\b(boat|canoe|houseboat)\b'],
        "min_any": 1
    },
]

TIER_ORDER = {"local": 0, "regional": 1, "fallback": 2}

# Compile regex patterns in advance
for loc in LOCATIONS:
    loc["_any_rx"] = [re.compile(p, re.IGNORECASE) for p in loc.get("any", [])]
    loc["_all_rx"] = [re.compile(p, re.IGNORECASE) for p in loc.get("all", [])]

# Generic noise tokens we intentionally ignore (avoid suggesting distant places from weak cues)
GENERIC_NOISE = {"friend", "friends", "apartment", "room", "house", "home", "coffee", "cafe", "bar", "party"}

def _count_any_matches(text: str, compiled_any: List[re.Pattern]) -> List[str]:
    """Return list of matched any-pattern strings (pattern.pattern)."""
    hits = []
    for rx in compiled_any:
        if rx.search(text):
            hits.append(rx.pattern)
    return hits

def _satisfies_all(text: str, compiled_all: List[re.Pattern]) -> bool:
    """Return True if every 'all' pattern matches the text (or compiled_all empty)."""
    for rx in compiled_all:
        if not rx.search(text):
            return False
    return True

def scenes_with_patterns(scenes: List[Dict], patterns: List[str]) -> List[str]:
    """Return scene titles where any of the pattern strings appear (compiled case-insensitive)."""
    if not patterns:
        return []
    compiled = [re.compile(p, re.IGNORECASE) for p in patterns]
    matched = []
    for s in scenes:
        stext = s.get("text", "")
        if any(rx.search(stext) for rx in compiled):
            matched.append(s.get("title", "Scene"))
    return matched

def match_locations_by_keywords(script_text: str, scenes: List[Dict]) -> List[Dict]:
    """
    Return candidate location matches with scores and scene refs.
    Rules:
      - For 'local' and 'regional': require at least min_any distinct 'any' matches OR all-patterns satisfied.
      - For 'fallback': require at least min_any ANY matches AND at least one 'all' pattern satisfied (stronger requirement).
      - Also require that at least one scene contains the matched keyword(s) (scene association).
    """
    candidates = []
    text = script_text

    for loc in LOCATIONS:
        any_hits = _count_any_matches(text, loc["_any_rx"])
        if not any_hits and not loc["_all_rx"]:
            continue  # nothing matched at all

        # Check 'all' requirement globally (some locations use this to enforce co-occurrence)
        all_ok = _satisfies_all(text, loc["_all_rx"]) if loc["_all_rx"] else True

        # Threshold logic
        min_any = loc.get("min_any", 1)
        tier = loc.get("tier", "local")

        qualifies = False
        if tier != "fallback":
            # local & regional: either enough any_hits OR satisfy all
            if len(set(any_hits)) >= min_any or all_ok:
                qualifies = True
        else:
            # fallback: be stricter — need at least one any_hit AND all_ok true
            if len(set(any_hits)) >= min_any and all_ok:
                qualifies = True

        if not qualifies:
            continue

        # Scene-level association: prefer matches that actually appear in scenes
        scene_refs = scenes_with_patterns(scenes, any_hits) if any_hits else []
        # If no scene-level reference, also check 'all' patterns in scenes
        if not scene_refs and loc["_all_rx"]:
            scene_refs = scenes_with_patterns(scenes, [p.pattern for p in loc["_all_rx"]])

        if not scene_refs:
            # If no scene contains the matched keywords, skip: prevents global false positives
            continue

        score = len(set(any_hits)) + (2 * len(loc["_all_rx"]))
        candidates.append({
            "location": loc["location"],
            "tier": tier,
            "score": score,
            "keywords": any_hits,
            "scenes": scene_refs
        })

    return candidates

def suggest_locations(script_text: str) -> List[Dict]:
    """
    Main entry point.
    Returns list of suggestions: {location, description, scenes, tier}
    """
    if not script_text or not script_text.strip():
        return []

    scenes = split_into_scenes(script_text)

    # 1) spaCy NER candidates (preferred) and associate with scenes
    suggestions: List[Dict] = []
    used_lower = set()

    if _HAS_SPACY:
        try:
            ner_places = extract_places_spacy(script_text)
            for p in ner_places:
                # find scenes mentioning the entity
                scene_refs = []
                for s in scenes:
                    if p.lower() in s.get("text", "").lower():
                        scene_refs.append(s.get("title"))
                # Only include if referenced in a scene
                if scene_refs:
                    suggestions.append({
                        "location": p,
                        "description": "Mentioned explicitly in script (NER).",
                        "scenes": scene_refs,
                        "tier": "regional"  # spaCy entity doesn't imply local; keep regional by default
                    })
                    used_lower.add(p.lower())
        except Exception:
            # If spaCy fails, proceed to keyword fallback
            pass

    # 2) Keyword/tiered matcher (Chennai-first)
    kw_candidates = match_locations_by_keywords(script_text, scenes)

    # Sort by tier priority then score
    kw_candidates.sort(key=lambda c: (TIER_ORDER.get(c["tier"], 9), -c["score"]))

    # If any local matches exist, drop fallback candidates to prefer local/regional practical options
    has_local = any(c["tier"] == "local" for c in kw_candidates)
    if has_local:
        kw_candidates = [c for c in kw_candidates if c["tier"] != "fallback"]

    # Append keyword candidates not already covered by NER suggestions
    for c in kw_candidates:
        if c["location"].lower() in used_lower:
            continue
        # Filter out matches that only rely on generic noise tokens (defensive)
        # If the only keyword matched is in GENERIC_NOISE, skip
        clean_keywords = [k for k in c.get("keywords", []) if not any(no in k.lower() for no in GENERIC_NOISE)]
        if not clean_keywords:
            continue

        suggestions.append({
            "location": c["location"],
            "description": "Keywords matched: " + ", ".join([re.sub(r'\\\\b', '', k) for k in clean_keywords]),
            "scenes": c.get("scenes", []),
            "tier": c.get("tier", "regional")
        })
        used_lower.add(c["location"].lower())

    # Final dedupe (preserve order)
    out = []
    seen = set()
    for s in suggestions:
        key = s["location"].lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)

    # Cap result size (sane limit)
    MAX = 8
    return out[:MAX]
