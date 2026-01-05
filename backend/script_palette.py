#!/usr/bin/env python3
"""
script_palette.py
-----------------
Generate a color palette from a movie script (.txt).

Two signals are used:
1) Mentioned colors: any CSS color names found in the text (top-N by frequency).
2) Emotional tone: counts of simple emotion keywords mapped to base colors (NRC-inspired).
   We blend base colors by the normalized emotion weights to create a tone-derived swatch.

Output:
- Prints a 5-swatch palette (hex) and a short breakdown.
- Optionally saves a palette PNG (requires Pillow) and a JSON with details.

Usage:
    python script_palette.py path/to/script.txt --top 3 --out palette.json --png palette.png
"""

import re
import json
import sys
import argparse
from collections import Counter, defaultdict

# Minimal CSS color name -> hex map (core + extended common names)
CSS_COLORS = {
    "black":"#000000","white":"#FFFFFF","red":"#FF0000","lime":"#00FF00","blue":"#0000FF","yellow":"#FFFF00",
    "cyan":"#00FFFF","aqua":"#00FFFF","magenta":"#FF00FF","fuchsia":"#FF00FF",
    "silver":"#C0C0C0","gray":"#808080","grey":"#808080","maroon":"#800000","olive":"#808000","green":"#008000",
    "purple":"#800080","teal":"#008080","navy":"#000080",
    # extended
    "aliceblue":"#F0F8FF","antiquewhite":"#FAEBD7","beige":"#F5F5DC","bisque":"#FFE4C4","blanchedalmond":"#FFEBCD",
    "blueviolet":"#8A2BE2","brown":"#A52A2A","burlywood":"#DEB887","cadetblue":"#5F9EA0","chartreuse":"#7FFF00",
    "chocolate":"#D2691E","coral":"#FF7F50","cornflowerblue":"#6495ED","cornsilk":"#FFF8DC","crimson":"#DC143C",
    "darkblue":"#00008B","darkcyan":"#008B8B","darkgoldenrod":"#B8860B","darkgray":"#A9A9A9","darkgreen":"#006400",
    "darkkhaki":"#BDB76B","darkmagenta":"#8B008B","darkolivegreen":"#556B2F","darkorange":"#FF8C00","darkorchid":"#9932CC",
    "darkred":"#8B0000","darksalmon":"#E9967A","darkseagreen":"#8FBC8F","darkslateblue":"#483D8B","darkslategray":"#2F4F4F",
    "darkturquoise":"#00CED1","darkviolet":"#9400D3","deeppink":"#FF1493","deepskyblue":"#00BFFF","dimgray":"#696969",
    "dodgerblue":"#1E90FF","firebrick":"#B22222","floralwhite":"#FFFAF0","forestgreen":"#228B22","gainsboro":"#DCDCDC",
    "ghostwhite":"#F8F8FF","gold":"#FFD700","goldenrod":"#DAA520","greenyellow":"#ADFF2F","honeydew":"#F0FFF0",
    "hotpink":"#FF69B4","indianred":"#CD5C5C","indigo":"#4B0082","ivory":"#FFFFF0","khaki":"#F0E68C",
    "lavender":"#E6E6FA","lavenderblush":"#FFF0F5","lawngreen":"#7CFC00","lemonchiffon":"#FFFACD","lightblue":"#ADD8E6",
    "lightcoral":"#F08080","lightcyan":"#E0FFFF","lightgoldenrodyellow":"#FAFAD2","lightgray":"#D3D3D3","lightgreen":"#90EE90",
    "lightpink":"#FFB6C1","lightsalmon":"#FFA07A","lightseagreen":"#20B2AA","lightskyblue":"#87CEFA","lightslategray":"#778899",
    "lightsteelblue":"#B0C4DE","lightyellow":"#FFFFE0","limegreen":"#32CD32","linen":"#FAF0E6","mediumaquamarine":"#66CDAA",
    "mediumblue":"#0000CD","mediumorchid":"#BA55D3","mediumpurple":"#9370DB","mediumseagreen":"#3CB371","mediumslateblue":"#7B68EE",
    "mediumspringgreen":"#00FA9A","mediumturquoise":"#48D1CC","mediumvioletred":"#C71585","midnightblue":"#191970","mintcream":"#F5FFFA",
    "mistyrose":"#FFE4E1","moccasin":"#FFE4B5","navajowhite":"#FFDEAD","oldlace":"#FDF5E6","olivedrab":"#6B8E23",
    "orange":"#FFA500","orangered":"#FF4500","orchid":"#DA70D6","palegoldenrod":"#EEE8AA","palegreen":"#98FB98",
    "paleturquoise":"#AFEEEE","palevioletred":"#DB7093","papayawhip":"#FFEFD5","peachpuff":"#FFDAB9","peru":"#CD853F",
    "pink":"#FFC0CB","plum":"#DDA0DD","powderblue":"#B0E0E6","rosybrown":"#BC8F8F","royalblue":"#4169E1",
    "saddlebrown":"#8B4513","salmon":"#FA8072","sandybrown":"#F4A460","seagreen":"#2E8B57","seashell":"#FFF5EE",
    "sienna":"#A0522D","skyblue":"#87CEEB","slateblue":"#6A5ACD","slategray":"#708090","snow":"#FFFAFA",
    "springgreen":"#00FF7F","steelblue":"#4682B4","tan":"#D2B48C","thistle":"#D8BFD8","tomato":"#FF6347",
    "turquoise":"#40E0D0","violet":"#EE82EE","wheat":"#F5DEB3","whitesmoke":"#F5F5F5","yellowgreen":"#9ACD32"
}

# Emotion -> base color hex (you can tweak these)
EMOTION_COLORS = {
    "joy": "#F7C948",          # golden
    "sadness": "#4C6EF5",      # blue
    "anger": "#E03131",        # red
    "fear": "#495057",         # dark gray
    "surprise": "#15AABF",     # cyan
    "disgust": "#2B8A3E",      # green
    "trust": "#82C91E",        # lime
    "anticipation": "#FD7E14"  # orange
}

# Lightweight emotion keyword seeds (expand as needed)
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

def hex_to_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i+2], 16) for i in (0,2,4))

def rgb_to_hex(rgb):
    return "#{:02X}{:02X}{:02X}".format(*rgb)

def mix_colors(weighted_hexes):
    """weighted_hexes: list of (hex, weight). Returns blended hex."""
    if not weighted_hexes:
        return "#808080"
    total = sum(w for _, w in weighted_hexes) or 1.0
    r = sum(hex_to_rgb(h)[0] * w for h, w in weighted_hexes) / total
    g = sum(hex_to_rgb(h)[1] * w for h, w in weighted_hexes) / total
    b = sum(hex_to_rgb(h)[2] * w for h, w in weighted_hexes) / total
    return rgb_to_hex((int(round(r)), int(round(g)), int(round(b))))

def clamp(v, lo, hi): 
    return max(lo, min(hi, v))

def adjust_brightness(hex_color, factor):
    r,g,b = hex_to_rgb(hex_color)
    r = clamp(int(r*factor),0,255)
    g = clamp(int(g*factor),0,255)
    b = clamp(int(b*factor),0,255)
    return rgb_to_hex((r,g,b))

def extract_color_mentions(text):
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    counts = Counter()
    for t in tokens:
        if t in CSS_COLORS:
            counts[t] += 1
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

    # Mentioned colors -> top N hexes
    top_named = [CSS_COLORS[name] for name, _ in color_counts.most_common(top_n)]

    # Blend emotion colors by weights
    total_emo = sum(emo_counts.values())
    blended = None
    if total_emo > 0:
        weighted = [(EMOTION_COLORS[e], c) for e, c in emo_counts.items() if c > 0]
        blended = mix_colors(weighted)
    else:
        # fallback neutral blend
        weighted = [(v,1) for v in EMOTION_COLORS.values()]
        blended = mix_colors(weighted)

    # Derive two tonal variations
    lighter = adjust_brightness(blended, 1.25)
    darker  = adjust_brightness(blended, 0.78)

    # Ensure uniqueness while preserving order
    palette = []
    for hexcol in top_named + [blended, lighter, darker]:
        if hexcol and hexcol not in palette:
            palette.append(hexcol)
    # Pad if fewer than 5
    while len(palette) < 5:
        palette.append(adjust_brightness(blended, 0.9 + 0.05*len(palette)))

    return palette[:5], color_counts, emo_counts, blended

def try_save_png(swatches, out_png):
    try:
        from PIL import Image, ImageDraw, ImageFont
        n = len(swatches)
        w, h = 220*n, 160
        img = Image.new("RGB", (w, h), (255,255,255))
        draw = ImageDraw.Draw(img)
        for i, hexc in enumerate(swatches):
            x0 = i*220
            # block
            draw.rectangle([x0+20, 20, x0+200, 120], fill=hex_to_rgb(hexc))
            # label
            draw.text((x0+20, 125), hexc, fill=(0,0,0))
        img.save(out_png)
        return True, None
    except Exception as e:
        return False, str(e)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script_path", help="Path to movie script .txt")
    ap.add_argument("--top", type=int, default=3, help="Top N mentioned colors to include")
    ap.add_argument("--out", type=str, default="", help="Optional JSON output path")
    ap.add_argument("--png", type=str, default="", help="Optional PNG palette path (requires Pillow)")
    args = ap.parse_args()

    with open(args.script_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    palette, color_counts, emo_counts, blended = palette_from_script(text, top_n=args.top)

    print("PALETTE (5 swatches):", " ".join(palette))
    print("\nDetails")
    print(" - Mentioned colors (top):", color_counts.most_common(args.top))
    print(" - Emotion counts:", dict(emo_counts))
    print(" - Blended tone:", blended)

    if args.out:
        payload = {
            "palette": palette,
            "mentioned_colors_top": color_counts.most_common(args.top),
            "emotion_counts": dict(emo_counts),
            "blended_tone": blended
        }
        with open(args.out, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2)
        print(f"Saved JSON -> {args.out}")

    if args.png:
        ok, err = try_save_png(palette, args.png)
        if ok:
            print(f"Saved PNG -> {args.png}")
        else:
            print(f"PNG save failed (install Pillow to enable). Error: {err}")

if __name__ == "__main__":
    main()