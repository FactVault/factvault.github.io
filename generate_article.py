#!/usr/bin/env python3
"""FactVault daily article generator.

Picks the next topic from topics.json, asks Gemini (free tier) to write the
article, checks it, and inserts it into index.html in FactVault's own format.
Uses only the Python standard library. Run by .github/workflows/daily-article.yml (keep this file next to index.html)
"""
import base64, datetime, html, http.client, json, math, os, re, sys, time
import urllib.error, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

_here = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("REPO_ROOT") or (_here if (_here / "index.html").exists() else _here.parent))
INDEX, TOPICS = ROOT / "index.html", ROOT / "topics.json"
API_KEY = os.environ.get("GEMINI_API_KEY", "")
# Tried in order; if one is unavailable or out of quota the next is used.
# Change the list (or set GEMINI_MODELS in the workflow) when Google renames models.
MODELS = [m.strip() for m in os.environ.get(
    "GEMINI_MODELS", "gemini-3.5-flash,gemini-3.1-flash-lite,gemini-2.5-flash").split(",") if m.strip()]
UA = "FactVaultBot/1.0 (https://factvault.github.io)"

CATS = {
    "history":    {"label": "History",    "icon": "📜", "c1": "#2b1d12", "c2": "#8a5a2b"},
    "science":    {"label": "Science",    "icon": "🔬", "c1": "#0f2230", "c2": "#1f6f8b"},
    "theology":   {"label": "Theology",   "icon": "✝️", "c1": "#24162f", "c2": "#6b3fa0"},
    "psychology": {"label": "Psychology", "icon": "🧠", "c1": "#2a1216", "c2": "#c0392b"},
    "mystery":    {"label": "Mystery",    "icon": "❓", "c1": "#0f0e0d", "c2": "#b8860b"},
}
RESERVED = {"home", "history", "science", "theology", "psychology", "mystery", "about", "contact", "comm"}


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- Gemini
def _extract_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    return json.loads(text)


def gemini(prompt, temperature=0.7, timeout=90):
    """Ask Gemini for JSON. Slow, busy or failing models are skipped; the next model is tried."""
    if not API_KEY:
        sys.exit("GEMINI_API_KEY is missing. Add it under Settings > Secrets and variables > Actions.")
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"},
    }).encode()
    for model in MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for attempt in range(2):
            started = time.time()
            req = urllib.request.Request(url, data=body, headers={
                "Content-Type": "application/json", "x-goog-api-key": API_KEY})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    data = json.load(r)
                parts = data["candidates"][0]["content"]["parts"]
                out = _extract_json("".join(p.get("text", "") for p in parts if not p.get("thought")))
                log(f"[{model}] answered in {time.time() - started:.0f}s")
                return out
            except urllib.error.HTTPError as e:
                log(f"[{model}] HTTP {e.code} after {time.time() - started:.0f}s")
                if e.code in (429, 500, 503) and attempt == 0:
                    time.sleep(30)
                    continue
                break  # try the next model
            except (TimeoutError, OSError, http.client.HTTPException) as e:
                log(f"[{model}] no answer after {time.time() - started:.0f}s ({type(e).__name__}) - trying the next model")
                break  # a slow model is skipped straight away
            except (KeyError, IndexError, json.JSONDecodeError) as e:
                log(f"[{model}] unusable answer: {e!r} (attempt {attempt + 1})")
                time.sleep(5)
    raise RuntimeError("No Gemini model answered in time. Check the model names and your free quota, then run again.")


# ------------------------------------------------------------- Wikipedia
def wiki_summary(title):
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(title.replace(" ", "_"), safe="")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=30) as r:
            d = json.load(r)
    except Exception:
        return None
    if d.get("type") != "standard" or not d.get("extract"):
        return None
    return {"title": d["title"], "extract": d["extract"][:1200],
            "url": d.get("content_urls", {}).get("desktop", {}).get("page")}


def gather_sources(topic):
    names = gemini(f'List 8 English Wikipedia article titles that best cover this topic: "{topic["title"]}". '
                   f'Notes: {topic.get("notes", "none")}. Answer as JSON: {{"titles": ["..."]}}', 0.3).get("titles", [])
    found = {}
    for n in names:
        s = wiki_summary(str(n))
        if s and s["url"] and s["title"] not in found:
            found[s["title"]] = s
        if len(found) >= 6:
            break
    return found


# --------------------------------------------------------------- writing
PROMPT = """You are the research writer for FactVault, a free, evidence-based blog. Write one article.

TOPIC: {title}
CATEGORY: {cat}
NOTES: {notes}

GROUNDING SOURCES (real Wikipedia pages; base facts on these and on well-established knowledge):
{sources}

{images}

RULES
- Tone: calm, clear, honest, balanced. No clickbait, no hype, no preaching. Explain what the evidence shows AND what remains uncertain or disputed. Present religious or contested topics fairly, as a historian would.
- Never invent studies, statistics, dates, names or quotes. If you are not sure of a fact, leave it out.
- Do NOT put any real person's words in quotation marks. The pull_quote must be a summary statement in your own words, credited to a label such as "FactVault Research Desk" or "Scholarly Consensus".
- Do not write URLs. Cite sources only through "wiki_title" values taken EXACTLY from the grounding list.
- Use *italic* and **bold** sparingly. No HTML.
- Length: 1300-2200 words across 5-6 sections. Short paragraphs (2-4 sentences).
{extra}{feedback}
Return ONLY JSON in this shape:
{{
 "title": "headline, ideally a question",
 "subtitle": "one line",
 "excerpt": "1-2 sentences for the home page card, under 230 characters",
 "tags": ["two short tag words"],
 "abstract": "3-4 sentence summary",
 "hero_image": {{"id": "img1", "caption": "...", "alt": "..."}},   (or null)
 "credibility": {{
   "claim": {{"title": "...", "text": "..."}},
   "evidence": {{"title": "...", "text": "..."}},
   "counterpoint": {{"title": "...", "text": "..."}},
   "conclusion": {{"title": "...", "text": "..."}}}},
 "sections": [{{
   "heading": "...",
   "paragraphs": ["..."],
   "findings": ["optional bullet points"],
   "fact_cards": [{{"stat": "a number from the sources OR one emoji", "label": "short label"}}],
   "pull_quote": {{"text": "optional", "cite": "FactVault Research Desk"}},
   "image": {{"id": "img2", "caption": "...", "alt": "..."}},   (optional, at most 2 sections)
   "source_titles": ["wiki_title for this section, optional"]}}],
 "conclusion": {{"heading": "What the Evidence Tells Us", "paragraphs": ["..."]}},
 "source_groups": [{{"name": "emoji + group name", "items": [{{"wiki_title": "...", "description": "what this page covers", "type": "short type label"}}]}}]
}}"""


# ------------------------------------------------------------------ images
IMG_DIR = ROOT / "images"
API_WP = "https://en.wikipedia.org/w/api.php"
API_COMMONS = "https://commons.wikimedia.org/w/api.php"
SKIP_NAME = re.compile(r"(logo|icon|flag_of|symbol|ambox|question_book|commons-|wiki_|wikiquote|wikisource|stub|padlock|edit-|folder|"
                       r"portal|crystal|nuvola|disambig|increase|decrease|steady|_pog|button|coat_of_arms|map_pin|ooui|oojs)", re.I)


def _api(base, params, timeout=30):
    q = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    with urllib.request.urlopen(urllib.request.Request(f"{base}?{q}", headers={"User-Agent": UA}), timeout=timeout) as r:
        return json.load(r)


def fetch_bytes(url, limit=1_000_000):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise ValueError("image too large")
    return data


def _clean(t, n=200):
    t = re.sub(r"<[^>]+>", " ", html.unescape(str(t or "")))
    return re.sub(r"\s+", " ", t).strip()[:n].rstrip()


def license_ok(meta):
    def v(k):
        x = meta.get(k)
        return str(x.get("value", "") if isinstance(x, dict) else (x or ""))
    if v("NonFree").strip() or v("Restrictions").strip():
        return False
    lic = v("LicenseShortName").strip().lower()
    if re.search(r"\b(nc|nd)\b", lic.replace("-", " ")):
        return False
    return lic.startswith(("public domain", "pd", "cc0", "cc by", "cc-by", "no restrictions"))


def gather_images(sources, menu_size=12):
    """Real, freely licensed pictures from the Wikipedia pages already used as sources (checked on Wikimedia Commons)."""
    names, seen = [], set()
    for s in sources.values():
        try:
            d = _api(API_WP, {"action": "query", "prop": "images", "titles": s["title"], "imlimit": "50", "redirects": "1"})
        except Exception as e:
            log("image list failed for", s["title"], repr(e))
            continue
        for p in d.get("query", {}).get("pages", []):
            for im in p.get("images", []):
                n = im.get("title", "")
                if n.lower() in seen or not re.search(r"\.(jpe?g|png|svg)$", n, re.I) or SKIP_NAME.search(n.replace(" ", "_")):
                    continue
                seen.add(n.lower())
                names.append((n, s["title"]))
    names = names[:48]
    if not names:
        return []
    info = _api(API_COMMONS, {"action": "query", "titles": "|".join(n for n, _ in names), "prop": "imageinfo",
                              "iiprop": "url|size|mime|extmetadata", "iiurlwidth": "960",
                              "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|ImageDescription|ObjectName|Restrictions|NonFree"})
    order = {n.lower(): (i, t) for i, (n, t) in enumerate(names)}
    found = []
    for pg in info.get("query", {}).get("pages", []):
        ii = (pg.get("imageinfo") or [None])[0]
        if pg.get("missing") or not ii or pg.get("title", "").lower() not in order:
            continue
        w, h, meta = ii.get("width", 0), ii.get("height", 0), ii.get("extmetadata") or {}
        thumb = ii.get("thumburl", "")
        if (ii.get("mime") not in ("image/jpeg", "image/png", "image/svg+xml") or w < 600 or h < 300
                or not 0.5 <= w / h <= 3 or not thumb.startswith("https://upload.wikimedia.org/") or not license_ok(meta)):
            continue
        val = lambda k: _clean((meta.get(k) or {}).get("value", "") if isinstance(meta.get(k), dict) else meta.get(k), 200)
        idx, article = order[pg["title"].lower()]
        found.append((idx, {"title": pg["title"], "article": article, "thumburl": thumb, "tw": ii.get("thumbwidth", 960),
                            "th": ii.get("thumbheight", 640), "page": ii.get("descriptionurl", ""),
                            "desc": val("ImageDescription") or val("ObjectName") or pg["title"],
                            "artist": val("Artist")[:80], "license": val("LicenseShortName")}))
    found.sort(key=lambda x: x[0])
    menu = []
    for _, m in found[:menu_size]:
        m["id"] = f"img{len(menu) + 1}"
        menu.append(m)
    return menu


def menu_text(menu):
    if not menu:
        return "IMAGES: none are available for this topic. Leave hero_image null and add no section images."
    lines = "\n".join(f'- {m["id"]}: {m["desc"]} (from the Wikipedia page "{m["article"]}")' for m in menu)
    return ("IMAGE MENU (real, freely licensed pictures; use 0 to 3 in total):\n" + lines + "\n"
            "Use a picture ONLY if its description clearly shows something that helps explain the topic (a place, artefact, diagram, map, portrait). "
            "Skip anything doubtful, graphic or only loosely related. Set hero_image to the best picture for the top of the article, or null. "
            "Add image to at most 2 sections, where the picture supports that section's first paragraph. Use each id once. "
            "Caption: one plain sentence in your own words saying what the picture shows, never claiming more than its description says. "
            "Alt: what is visible, under 120 characters.")


def _credit(m):
    who = m.get("artist") or "Unknown author"
    lic = m.get("license") or "free licence"
    html_ = (f'<span class="img-credit">Image: {html.escape(who)} · {html.escape(lic)} · '
             f'<a href="{html.escape(m["page"])}" target="_blank" rel="noopener">Wikimedia Commons</a></span>')
    return html_, f"{who}, {lic} ({m['page']})"


def pick_images(art, menu, slug):
    """Turn Gemini's choices into real files in /images. A picture that fails is simply left out."""
    out = {"hero": None, "sec": {}}
    by_id = {m["id"]: m for m in menu}
    wants, n_inline = [], 0
    h = art.get("hero_image")
    if isinstance(h, dict) and h.get("id") in by_id:
        wants.append(("hero", h))
    for i, sec in enumerate(art.get("sections", [])):
        im = sec.get("image")
        if isinstance(im, dict) and im.get("id") in by_id and n_inline < 2:
            wants.append((i, im))
            n_inline += 1
    used, n = set(), 0
    for slot, ch in wants:
        m = by_id[ch["id"]]
        if m["id"] in used:
            continue
        used.add(m["id"])
        try:
            data = fetch_bytes(m["thumburl"])
            ext = "jpg" if data[:3] == b"\xff\xd8\xff" else "png" if data[:8] == b"\x89PNG\r\n\x1a\n" else None
            if not ext:
                raise ValueError("not a jpeg or png")
            n += 1
            IMG_DIR.mkdir(exist_ok=True)
            (IMG_DIR / f"{slug}-{n}.{ext}").write_bytes(data)
        except Exception as e:
            log("picture skipped:", m["title"], repr(e))
            continue
        caption = _clean(ch.get("caption"), 220)
        if not caption or re.search(r"https?://", caption):
            caption = m["desc"]
        credit_html, credit_text = _credit(m)
        info = {"path": f"images/{slug}-{n}.{ext}", "alt": _clean(ch.get("alt"), 140) or caption, "caption": caption,
                "credit": credit_html, "credit_text": credit_text, "w": m["tw"], "h": m["th"], "thumburl": m["thumburl"]}
        if slot == "hero":
            out["hero"] = info
        else:
            out["sec"][slot] = info
    return out


# --------------------------------------------------- drawn FactVault illustrations
SVG_NS = "http://www.w3.org/2000/svg"
OK_TAGS = {"svg", "g", "path", "circle", "ellipse", "rect", "line", "polyline", "polygon", "defs", "lineargradient",
           "radialgradient", "stop", "clippath", "title", "desc"}
SHAPES = {"path", "circle", "ellipse", "rect", "line", "polyline", "polygon"}
OK_ATTRS = {"viewbox", "d", "cx", "cy", "r", "rx", "ry", "x", "y", "x1", "y1", "x2", "y2", "width", "height", "points", "fill",
            "stroke", "stroke-width", "stroke-linecap", "stroke-linejoin", "stroke-opacity", "fill-opacity", "opacity",
            "transform", "id", "offset", "stop-color", "stop-opacity", "gradientunits", "gradienttransform", "fx", "fy",
            "clip-path", "fill-rule", "clip-rule", "stroke-dasharray", "stroke-dashoffset", "clippathunits",
            "preserveaspectratio", "stroke-miterlimit"}
PALETTE = ["#0f0e0d", "#1d1a17", "#2a2622", "#f5f0e8", "#d9d2c3", "#c0392b", "#7d2419", "#b8860b", "#d4a62a"]
NAMED = {"black": "#0f0e0d", "white": "#f5f0e8", "red": "#c0392b", "gold": "#b8860b", "yellow": "#d4a62a",
         "gray": "#2a2622", "grey": "#2a2622"}
STYLE_PROPS = {"fill", "stroke", "stroke-width", "opacity", "fill-opacity", "stroke-opacity", "stop-color", "stop-opacity"}


def _near(hexv):
    h = hexv.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        return None
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    return min(PALETTE, key=lambda p: sum((int(p[i:i + 2], 16) - c) ** 2 for i, c in zip((1, 3, 5), rgb)))


def clean_svg(raw):
    """Check a drawing and rebuild it from allowed parts only. Returns (svg_text, problems, (width, height))."""
    raw = (raw or "").strip() if isinstance(raw, str) else ""
    if not raw or len(raw) > 90_000 or re.search(r"<!(DOCTYPE|ENTITY)", raw, re.I):
        return None, ["send an <svg> under 90 KB with no DOCTYPE or ENTITY"], None
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as e:
        return None, [f"not valid XML ({e}); use single quotes for attributes and close every tag"], None
    nm = lambda x: x.split("}")[-1]
    if nm(root.tag).lower() != "svg":
        return None, ["the root element must be <svg>"], None
    problems, shapes = [], 0
    for el in root.iter():
        t = nm(el.tag).lower()
        if t not in OK_TAGS:
            problems.append(f"<{t}> is not allowed (no text, images, scripts, styles or links)")
            continue
        shapes += t in SHAPES
        for decl in el.attrib.pop("style", "").split(";"):
            if ":" in decl:
                k, v = (x.strip() for x in decl.split(":", 1))
                if k in STYLE_PROPS and k not in el.attrib:
                    el.attrib[k] = v
        for k in list(el.attrib):
            v, kk = el.attrib.pop(k), nm(k)
            kl = kk.lower()
            if kl not in OK_ATTRS:
                problems.append(f'attribute "{kl}" is not allowed')
                continue
            if re.search(r"javascript:|data:|https?:|@import|expression\(", v, re.I):
                problems.append("no links or data in attributes")
                continue
            if kl in ("fill", "stroke", "stop-color"):
                lv = v.strip().lower()
                if lv == "none" or (lv.startswith("url(#") and lv.endswith(")")):
                    pass
                elif lv in NAMED:
                    v = NAMED[lv]
                elif lv.startswith("#") and _near(lv):
                    v = _near(lv)
                else:
                    problems.append(f"colour {v} is not allowed; use only the palette hex values")
                    continue
            if kl == "clip-path" and not v.strip().startswith("url(#"):
                problems.append("clip-path must be url(#id)")
                continue
            el.attrib[kk] = v
    if shapes < 15 or shapes > 700:
        problems.append(f"{shapes} shapes; draw between 15 and 700")
    if problems:
        return None, sorted(set(problems))[:6], None
    vb = [float(x) for x in re.findall(r"-?\d+\.?\d*", root.attrib.get("viewBox", ""))]
    if len(vb) != 4 or vb[2] <= 0 or vb[3] <= 0 or not 1.2 <= vb[2] / vb[3] <= 2.4:
        vb = [0, 0, 800, 450]
    for k in list(root.attrib):
        del root.attrib[k]
    ns = "{" + SVG_NS + "}" if root.tag.startswith("{") else ""
    root.set("viewBox", " ".join(f"{x:g}" for x in vb))
    if not ns:
        root.set("xmlns", SVG_NS)
    root.insert(0, ET.Element(ns + "rect", {"x": f"{vb[0]:g}", "y": f"{vb[1]:g}", "width": f"{vb[2]:g}", "height": f"{vb[3]:g}", "fill": PALETTE[0]}))
    ET.register_namespace("", SVG_NS)
    w, h = 800, round(800 * vb[3] / vb[2])
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode"), [], (w, h)


ILLUS_PROMPT = """You are the illustrator for FactVault, an evidence-based blog with a dark, mysterious editorial look.
Draw ONE vector illustration for this article.

TITLE: @TITLE@
SUBTITLE: @SUB@
SUMMARY: @ABS@
SECTIONS: @HEADS@

STYLE GUIDE (follow exactly)
- Canvas: viewBox='0 0 800 450'. Use single quotes for every attribute. Flat vector shapes only: rect, circle, ellipse, path, polygon, polyline, line, g, and at most one linearGradient or radialGradient inside defs. NO text, letters or numbers anywhere in the drawing. No filters, images, scripts, links, styles or fonts.
- Colours: ONLY these hex values: #0f0e0d (ink, use for the background), #1d1a17, #2a2622, #f5f0e8 (paper), #d9d2c3, #c0392b (red), #7d2419, #b8860b (gold), #d4a62a.
- Look: night-time, mysterious, editorial poster feel. Silhouettes and strong shapes. One gold light source (moon, lamp, sun or star). Red used sparingly as the accent. Concentric rings, radiating lines or fine hatching for atmosphere.
- Composition: a clear focal subject in the middle third, layered depth (far shapes darker and dimmer, near shapes lighter), at least 25 shapes, never empty or a single symbol.
- Be symbolic and respectful, not literal: show the setting and the mood. Never draw realistic faces, real people, sacred figures, gore, flags or logos. It is an artistic illustration, not evidence.
@FB@
Return ONLY JSON: {"svg": "<svg viewBox='0 0 800 450' xmlns='http://www.w3.org/2000/svg'> ... </svg>", "alt": "what the picture shows, under 120 characters", "caption": "one short sentence describing the scene"}"""


def make_illustration(art, slug):
    heads = "; ".join(str(x.get("heading", "")) for x in art.get("sections", []))[:300]
    fb = ""
    for attempt in range(1, 4):
        prompt = (ILLUS_PROMPT.replace("@TITLE@", art["title"]).replace("@SUB@", art["subtitle"])
                  .replace("@ABS@", art["abstract"][:500]).replace("@HEADS@", heads).replace("@FB@", fb))
        r = gemini(prompt, 0.8, timeout=150)
        svg, problems, size = clean_svg(r.get("svg") if isinstance(r, dict) else None)
        if svg:
            break
        fb = "\nFIX THESE PROBLEMS FROM YOUR LAST DRAWING: " + "; ".join(problems) + "\n"
        log(f"Drawing attempt {attempt} rejected: {'; '.join(problems)[:200]}")
    else:
        return None
    IMG_DIR.mkdir(exist_ok=True)
    (IMG_DIR / f"{slug}-art.svg").write_text(svg, encoding="utf-8")
    cap = _clean(r.get("caption"), 200)
    if not cap or re.search(r"https?://", cap):
        cap = "An imagined scene in FactVault's illustration style."
    return {"path": f"images/{slug}-art.svg", "alt": _clean(r.get("alt"), 140) or f"Illustration for {art['title']}",
            "caption": cap, "credit": '<span class="img-credit">FactVault illustration · symbolic artwork, not a photograph</span>',
            "credit_text": "FactVault illustration (drawn by AI, symbolic, not a photograph)",
            "w": size[0], "h": size[1], "thumburl": None}


def write_article(topic, sources, feedback="", menu=None):
    src_text = "\n".join(f"- {s['title']}: {s['extract']}" for s in sources.values())
    fb = f"\nFIX THESE PROBLEMS FROM YOUR LAST ATTEMPT: {feedback}\n" if feedback else ""
    return gemini(PROMPT.format(title=topic["title"], cat=CATS[topic["category"]]["label"],
                                notes=topic.get("notes", "none"), sources=src_text, images=menu_text(menu or []),
                                extra=(CAT_STYLE.get(topic["category"], "") + "\n") if CAT_STYLE.get(topic["category"]) else "",
                                feedback=fb), timeout=200)


def _as_list(v):
    return v if isinstance(v, list) else ([] if v in (None, "") else [v])


def canon(title, sources):
    """Match a Wikipedia title Gemini wrote to one we really fetched (ignores 'Wikipedia:' and case)."""
    t = re.sub(r"^wikipedia:\s*", "", str(title or "").strip(), flags=re.I).strip().lower()
    for k in sources:
        if k.lower() == t:
            return k
    return None


def _img_choice(v):
    if isinstance(v, str):
        v = {"id": v}
    return v if isinstance(v, dict) and str(v.get("id", "")).strip() else None


def normalize(a):
    """Gemini sometimes sends a plain string where we expect an object or a list. Fix the shape so nothing crashes."""
    if not isinstance(a, dict):
        return {}
    secs = []
    for sec in _as_list(a.get("sections")):
        if not isinstance(sec, dict):
            continue
        sec["paragraphs"] = [str(p) for p in _as_list(sec.get("paragraphs")) if str(p).strip()]
        sec["findings"] = [str(p) for p in _as_list(sec.get("findings")) if str(p).strip()]
        sec["fact_cards"] = [f for f in _as_list(sec.get("fact_cards")) if isinstance(f, dict)]
        pq = sec.get("pull_quote")
        sec["pull_quote"] = pq if isinstance(pq, dict) else ({"text": str(pq), "cite": "FactVault Research Desk"} if pq else {})
        sec["source_titles"] = [str(t) for t in _as_list(sec.get("source_titles"))]
        sec["image"] = _img_choice(sec.get("image"))
        secs.append(sec)
    a["sections"] = secs
    c = a.get("conclusion")
    if isinstance(c, (str, list)):
        c = {"heading": "What the Evidence Tells Us", "paragraphs": _as_list(c)}
    c = c if isinstance(c, dict) else {}
    c["paragraphs"] = [str(p) for p in _as_list(c.get("paragraphs")) if str(p).strip()]
    a["conclusion"] = c
    cr = a.get("credibility") if isinstance(a.get("credibility"), dict) else {}
    for k in ("claim", "evidence", "counterpoint", "conclusion"):
        if isinstance(cr.get(k), str):
            cr[k] = {"title": k.title(), "text": cr[k]}
    a["credibility"] = cr
    groups = []
    for g in _as_list(a.get("source_groups")):
        if isinstance(g, str):
            g = {"name": "Sources", "items": [g]}
        if not isinstance(g, dict):
            continue
        items = []
        for it in _as_list(g.get("items")):
            if isinstance(it, str):
                it = {"wiki_title": it, "description": it, "type": "Wikipedia"}
            if isinstance(it, dict):
                items.append(it)
        g["items"] = items
        groups.append(g)
    a["source_groups"] = groups
    a["tags"] = [str(t) for t in _as_list(a.get("tags"))]
    a["hero_image"] = _img_choice(a.get("hero_image"))
    return a


def words(a):
    t = " ".join(p for s in a.get("sections", []) for p in s.get("paragraphs", []))
    t += " " + " ".join(p for p in a.get("conclusion", {}).get("paragraphs", []))
    return len(t.split())


def validate(a, sources):
    bad, S = [], lambda v: isinstance(v, str) and v.strip()
    for k in ("title", "subtitle", "excerpt", "abstract"):
        if not S(a.get(k)):
            bad.append(f"missing {k}")
    cred = a.get("credibility", {})
    for k in ("claim", "evidence", "counterpoint", "conclusion"):
        if not (isinstance(cred.get(k), dict) and S(cred[k].get("title")) and S(cred[k].get("text"))):
            bad.append(f"credibility.{k} incomplete")
    secs = a.get("sections", [])
    if len(secs) < 4:
        bad.append("need at least 4 sections")
    if any(not s.get("heading") or len(s.get("paragraphs", [])) < 2 for s in secs):
        bad.append("every section needs a heading and 2+ paragraphs")
    if not a.get("conclusion", {}).get("paragraphs"):
        bad.append("missing conclusion")
    n = words(a)
    if not 900 <= n <= 3500:
        bad.append(f"word count {n} outside 900-3500 (write 1300-2200 words)")
    if len(a.get("excerpt", "")) > 260:
        bad.append("excerpt too long")
    blob = json.dumps({**{k: v for k, v in a.items() if k != "hero_image"},
                       "sections": [{k: v for k, v in x.items() if k != "image"} for x in a["sections"]]}, ensure_ascii=False)
    if re.search(r"https?://|<[a-zA-Z/]", blob) or re.search(r"lorem ipsum|\bas an ai\b|\[citation", blob, re.I) or "TODO" in blob:
        bad.append("contains URLs, HTML or placeholder text")
    cited = {canon(i.get("wiki_title"), sources) for g in a.get("source_groups", []) for i in g.get("items", [])} - {None}
    if len(cited) < 3:
        bad.append("cite at least 3 wiki_title values exactly as listed in the grounding sources")
    return bad


# ------------------------------------------------------------- rendering
def esc(t):
    t = html.escape(str(t).strip(), quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    return re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<em>\1</em>", t)


def slugify(t):
    return re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")[:60].strip("-")


def svg_uri(cat, title):
    c = CATS[cat]
    rings = "".join(f'<circle cx="400" cy="180" r="{r}"/>' for r in (70, 120, 170, 230, 300))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="360" viewBox="0 0 800 360">'
           f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{c["c1"]}"/>'
           f'<stop offset="1" stop-color="{c["c2"]}"/></linearGradient></defs><rect width="800" height="360" fill="url(#g)"/>'
           f'<g fill="none" stroke="#f5f0e8" stroke-opacity=".10">{rings}</g>'
           f'<text x="400" y="215" font-size="110" text-anchor="middle">{c["icon"]}</text>'
           f'<text x="400" y="318" font-family="monospace" font-size="16" letter-spacing="5" fill="#f5f0e8" '
           f'fill-opacity=".65" text-anchor="middle">FACTVAULT · {c["label"].upper()}</text></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def render(a, cat, slug, sources, date_txt, mins, imgs=None):
    imgs = imgs or {"hero": None, "sec": {}}
    c, uri = CATS[cat], svg_uri(cat, a["title"])
    hero = imgs["hero"]
    thumb = hero["path"] if hero else uri

    fig = figure_html
    pics_attr = ' data-pics="1"' if hero else ""

    hero_html = fig(hero, True) if hero else (f'<img class="article-img" src="{uri}" alt="{html.escape(a["title"])}"/>\n'
                                              '    <p class="img-caption">Illustration · FactVault Research</p>')
    tags = [t for t in dict.fromkeys(str(t).strip() for t in a.get("tags", [])) if t and t.lower() != c["label"].lower()][:2]
    w = a["title"].split()
    h1 = html.escape(a["title"]) if len(w) < 5 else html.escape(" ".join(w[:-3])) + " <em>" + html.escape(" ".join(w[-3:])) + "</em>"

    def pill(t):
        s = sources.get(canon(t, sources))
        return (f'<a class="source-pill" href="{html.escape(s["url"])}" target="_blank" rel="noopener">'
                f'Wikipedia: {html.escape(s["title"])}</a>') if s else ""

    secs = []
    for i, s in enumerate(a["sections"], 1):
        h = [f'    <hr class="section-rule"/>\n    <div class="section">',
             f'      <div class="section-number">Section {i:02d}</div>', f'      <h2>{esc(s["heading"])}</h2>']
        for j, p in enumerate(s["paragraphs"]):
            h.append(f"      <p>{esc(p)}</p>")
            if j == 0 and (i - 1) in imgs["sec"]:
                h.append("      " + fig(imgs["sec"][i - 1]))
        if s.get("findings"):
            h.append('      <ul class="findings">' + "".join(f"<li>{esc(f)}</li>" for f in s["findings"]) + "</ul>")
        if s.get("fact_cards"):
            h.append('      <div class="fact-grid">' + "".join(
                f'<div class="fact-card"><div class="stat">{esc(f.get("stat", ""))}</div><div class="label">{esc(f.get("label", ""))}</div></div>'
                for f in s["fact_cards"][:4]) + "</div>")
        pq = s.get("pull_quote") or {}
        if pq.get("text"):
            h.append(f'      <div class="pull-quote"><p>"{esc(pq["text"])}"</p><cite>— {esc(pq.get("cite") or "FactVault Research Desk")}</cite></div>')
        h += [f"      {pill(t)}" for t in s.get("source_titles", []) if canon(t, sources)]
        h.append("    </div>")
        secs.append("\n".join(h))

    cr = a["credibility"]
    steps = "".join(
        f'\n      <div class="cred-step"><span class="cred-icon{cls}">{lab}</span>'
        f'<div class="cred-content"><strong>{esc(cr[k]["title"])}</strong>{esc(cr[k]["text"])}</div></div>'
        for k, lab, cls in (("claim", "Claim", ""), ("evidence", "Evidence", " evidence"),
                            ("counterpoint", "Counterpoint", " counter"), ("conclusion", "Conclusion", " conclusion")))

    n, groups = 0, []
    for g in a.get("source_groups", []):
        items = []
        for it in g.get("items", []):
            s = sources.get(canon(it.get("wiki_title"), sources))
            if not s:
                continue
            n += 1
            items.append(f'        <div class="source-item"><span class="source-num">{n:02d}</span>'
                         f'<a href="{html.escape(s["url"])}" target="_blank" rel="noopener">{esc(it.get("description") or s["title"])}'
                         f'<span class="source-type">{esc(it.get("type") or "Wikipedia")}</span></a></div>')
        if items:
            groups.append(f'      <div class="source-category">\n        <div class="source-category-title">{esc(g.get("name", "Sources"))}</div>\n'
                          + "\n".join(items) + "\n      </div>")

    concl = a["conclusion"]
    page = f'''<div class="page" id="page-{slug}" data-cat="{cat}">
  <div class="hero">
    <div class="hero-category">{c["label"]}{"".join(" · " + html.escape(t) for t in tags)}</div>
    <h1>{h1}</h1>
    <p class="hero-subtitle">{esc(a["subtitle"])}</p>
    <div class="hero-meta">
      <span class="meta-chip"><strong>FactVault</strong> Research Desk</span>
      <span class="meta-dot"></span><span class="meta-chip">{date_txt}</span>
      <span class="meta-dot"></span><span class="meta-chip">{mins} min read</span>
    </div>
  </div>
  <article class="article-body"{pics_attr}>
    <div class="badge-row">{"".join(f'<span class="badge badge-{cat}">{html.escape(t)}</span>' for t in [c["label"]] + tags)}</div>
    {hero_html}
    <div class="abstract">
      <div class="abstract-label">Abstract</div>
      <p>{esc(a["abstract"])}</p>
    </div>
    <div class="credibility-block">{steps}
    </div>
{chr(10).join(secs)}
    <div class="conclusion-box">
      <div class="label">Conclusion</div>
      <h2>{esc(concl.get("heading") or "What the Evidence Tells Us")}</h2>
{chr(10).join(f"      <p>{esc(p)}</p>" for p in concl["paragraphs"])}
    </div>
    <div class="sources-section">
      <div class="sources-label">Sources &amp; References</div>
{chr(10).join(groups)}
    </div>
  </article>
</div>'''
    card = f'''<div class="post-card" onclick="showPage('{slug}')">
      <img class="post-card-img" src="{thumb}" alt="" loading="lazy"/>
      <div class="post-card-body">
        <div class="post-card-cat">{c["icon"]} {c["label"]}{" · " + html.escape(tags[0]) if tags else ""}</div>
        <div class="post-card-title">{esc(a["title"])}</div>
        <div class="post-card-excerpt">{esc(a["excerpt"])}</div>
        <div class="post-card-meta">{date_txt} · {mins} min read</div>
      </div>
    </div>
'''
    return page, card, n


# ----------------------------------------------------------- site update
def put(text, name, fragment):
    tag = f"<!-- AUTO:{name}:START -->"
    if text.count(tag) != 1:
        sys.exit(f"Marker {tag} must appear exactly once in index.html - was it deleted?")
    i = text.index(tag) + len(tag)
    return text[:i] + "\n" + fragment + text[i:]


STOP = {"the", "a", "an", "of", "to", "and", "in", "on", "is", "are", "do", "does", "did", "why", "how", "what", "who", "was", "were", "we", "you", "it", "for", "with", "about", "really", "actually"}


def _words(t):
    ws = {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.sub(r"[^a-z0-9 ]", " ", t.lower()).split()}
    return ws - STOP


def is_repeat(title, used_titles):
    a = _words(title)
    for u in used_titles:
        b = _words(u)
        if a and b and len(a & b) / min(len(a), len(b)) >= 0.6:
            return True
    return False


# ------------------------------------------------------------- topic mix
# Share of articles per category (edit the numbers to change the mix; they do not have to add up to 1).
CATEGORY_WEIGHTS = {"mystery": 0.30, "science": 0.22, "history": 0.20, "psychology": 0.18, "theology": 0.10}
CAT_STYLE = {
    "mystery": ("- This is a MYSTERY piece and may have a dark or eerie subject. Open with a short atmospheric scene (2-3 sentences, factual, "
                "no invented details), then separate what is documented, what is legend, the rival explanations, and what stays unexplained. "
                "Never present folklore or ghost stories as fact. No gore. Never accuse real, living people. If the subject is eerie or "
                'horror-flavoured, include the tag "Horror".'),
    "theology": ("- Treat every tradition respectfully, as a historian would: say what the sources and archaeology show and how scholars "
                 "disagree. No preaching, and no promoting or attacking any faith."),
}
CAT_IDEAS = {
    "mystery": ("eerie or horror-flavoured but evidence-based subjects: unexplained disappearances and ghost ships, haunted or abandoned "
                "places and the science behind them, urban legends and folklore monsters traced to their real origins, mass hysteria and "
                "strange outbreaks, cursed-object stories, unsolved historical cases, deep-sea and space oddities. Mix the types."),
    "science": "biology, physics, space, the human body, strange natural phenomena, how we know what we know.",
    "history": "documented events, ancient engineering, lost civilizations, historical myths versus records, famous forgeries and hoaxes.",
    "psychology": "memory, perception, sleep, fear, group behaviour, famous experiments and what replicated.",
    "theology": ("comparative religion, history of ideas, archaeology of sacred sites, mythology and philosophy. At most one of these may "
                 "be about any single religion."),
}


def pick_topic(topics):
    """Next topic: a manual 'priority' one first, otherwise the most under-served category (never the same one twice in a row)."""
    pend = [t for t in topics if not t.get("done") and t.get("category") in CATS]
    first = next((t for t in pend if t.get("priority")), None)
    if first:
        return first
    done = sorted([(t.get("published", ""), i, t) for i, t in enumerate(topics) if t.get("done")], key=lambda x: x[:2])
    recent = [t for _, _, t in done][-20:]
    last = recent[-1]["category"] if recent else None
    have = {c: sum(1 for t in recent if t["category"] == c) for c in CATS}
    cats = [c for c in CATEGORY_WEIGHTS if any(t["category"] == c for t in pend)]
    if len(cats) > 1 and last in cats:
        cats.remove(last)
    if not cats:
        return None
    n = len(recent) + 1
    best = max(cats, key=lambda c: (CATEGORY_WEIGHTS[c] * n - have[c], CATEGORY_WEIGHTS[c]))
    return next(t for t in pend if t["category"] == best)


def refill_category(topics, cat, used_titles):
    waiting = [t["title"] for t in topics if not t.get("done")]
    recent = list(dict.fromkeys(list(used_titles) + waiting))[-500:]
    for _ in range(2):
        r = gemini(f'Suggest 6 new article topics for FactVault, an evidence-based blog, in the category "{CATS[cat]["label"]}": '
                   f"{CAT_IDEAS.get(cat, '')} Each must be answerable with real evidence (documented history, published research, or a "
                   "well-known unresolved question), non-sensational, and clearly DIFFERENT from every one of these existing titles: "
                   f'{json.dumps(recent, ensure_ascii=False)}. Vary the angle: no two of the six on the same subject. '
                   'JSON: {"topics": [{"title": "...", "notes": "angle, 1 line"}]}', 0.9)
        added = 0
        for t in (r.get("topics", []) if isinstance(r, dict) else []):
            if isinstance(t, dict) and t.get("title") and not is_repeat(t["title"], recent):
                topics.append({"title": t["title"], "category": cat, "notes": t.get("notes", ""), "done": False})
                recent.append(t["title"])
                added += 1
        if added:
            log(f"Added {added} new {cat} topics")
            return added
    return 0


def ensure_supply(topics, used_titles):
    """Keep at least 2 topics waiting in every category, so no category runs dry and the mix stays varied."""
    for cat in CATEGORY_WEIGHTS:
        if sum(1 for t in topics if not t.get("done") and t.get("category") == cat) < 2:
            try:
                refill_category(topics, cat, used_titles)
            except Exception as e:
                log(f"Could not refill {cat}:", repr(e))


def refill(topics, used_titles):
    log("Topic queue empty - asking Gemini for new topics.")
    recent = list(dict.fromkeys(used_titles))[-500:]
    for _ in range(2):
        r = gemini("Suggest 15 new article topics for FactVault, an evidence-based blog on history, science, theology, "
                   "psychology and mysteries. Each must be answerable with real evidence (documented history, published "
                   "research, well-known unresolved questions), non-sensational, and clearly DIFFERENT from every one of "
                   f"these existing titles: {json.dumps(recent, ensure_ascii=False)}. Spread them across categories "
                   f'({", ".join(CATS)}). JSON: {{"topics": [{{"title": "...", "category": "...", "notes": "angle, 1 line"}}]}}', 0.9)
        added = 0
        for t in r.get("topics", []):
            if t.get("category") in CATS and t.get("title") and not is_repeat(t["title"], used_titles):
                topics.append({"title": t["title"], "category": t["category"], "notes": t.get("notes", ""), "done": False})
                used_titles = list(used_titles) + [t["title"]]
                added += 1
        if added:
            return
    sys.exit("Gemini could not suggest any new topics. Add some to topics.json by hand.")


# ------------------------------------------------------ one-time site fixes
# Each fix is safe to run every day: it only changes index.html when the old text is still there.
NEW_SENDMSG = r"""async function sendMsg(nId,eId,mId,fsId) {
  const name=document.getElementById(nId).value.trim();
  const email=document.getElementById(eId).value.trim();
  const message=document.getElementById(mId).value.trim();
  if(!name||!email||!message){alert('Please fill in all fields.');return;}
  if(!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)){alert('Please enter a valid email address.');return;}
  const ok=document.getElementById(fsId);
  const btn=ok.previousElementSibling;
  btn.textContent='Sending...';
  btn.disabled=true;
  try{
    const res=await fetch('https://formspree.io/f/xojbzpwr',{
      method:'POST',
      headers:{'Content-Type':'application/json','Accept':'application/json'},
      body:JSON.stringify({name,email,message})
    });
    if(!res.ok) throw new Error('HTTP '+res.status);
    ok.style.display='block';
    btn.textContent='✓ Sent!';
    [nId,eId,mId].forEach(id=>{document.getElementById(id).value='';});
  }catch(e){
    btn.textContent='Send Message →';
    btn.disabled=false;
    alert('Sorry, your message could not be sent. Please try again in a little while.');
  }
}
"""


def fix_contact_form(site):
    """The old Send button crashed before sending (it looked up a box id that does not exist)."""
    if "document.querySelector('#'+document.querySelector('#'+fsId)" not in site:
        return site
    new, n = re.subn(r"async function sendMsg\(.*?\n\}\n(?=</script>)", lambda m: NEW_SENDMSG, site, count=1, flags=re.S)
    return new if n else site


def fix_search_head(site):
    """Add the tags search engines use to understand the site: canonical link, icons, social preview, structured data."""
    if "application/ld+json" in site:
        return site
    m = re.search(r'<meta name="description"[^>]*/>\n', site)
    if not m:
        return site
    ld = {"@context": "https://schema.org", "@graph": [
        {"@type": "WebSite", "@id": "https://factvault.github.io/#website", "url": "https://factvault.github.io/",
         "name": "FactVault", "alternateName": ["FactVault Research", "FactVault evidence-based research blog"],
         "description": "FactVault is a free evidence-based research blog covering history, science, theology, psychology and unresolved mysteries.",
         "inLanguage": "en", "publisher": {"@id": "https://factvault.github.io/#org"}},
        {"@type": "Organization", "@id": "https://factvault.github.io/#org", "name": "FactVault",
         "url": "https://factvault.github.io/", "logo": "https://factvault.github.io/icon-512.png",
         "founder": {"@type": "Person", "name": "D. Duke Matthew"}}]}
    desc = "FactVault is a free evidence-based research blog on history, science, theology, psychology and mysteries."
    head = f"""  <link rel="canonical" href="https://factvault.github.io/"/>
  <meta name="robots" content="index, follow, max-image-preview:large"/>
  <meta name="theme-color" content="#0f0e0d"/>
  <link rel="icon" href="/favicon.ico" sizes="any"/>
  <link rel="icon" type="image/svg+xml" href="/favicon.svg"/>
  <link rel="icon" type="image/png" sizes="32x32" href="/favicon-32.png"/>
  <link rel="icon" type="image/png" sizes="16x16" href="/favicon-16.png"/>
  <link rel="apple-touch-icon" href="/apple-touch-icon.png"/>
  <link rel="manifest" href="/manifest.json"/>
  <meta property="og:type" content="website"/>
  <meta property="og:site_name" content="FactVault"/>
  <meta property="og:title" content="FactVault — Evidence-Based Research"/>
  <meta property="og:description" content="{desc}"/>
  <meta property="og:url" content="https://factvault.github.io/"/>
  <meta property="og:image" content="https://factvault.github.io/icon-512.png"/>
  <meta name="twitter:card" content="summary"/>
  <script type="application/ld+json">{json.dumps(ld, ensure_ascii=False)}</script>
"""
    return site[:m.end()] + head + site[m.end():]


def fix_image_css(site):
    """Styles for article pictures and their credit lines."""
    if ".article-figure" in site or "</style>" not in site:
        return site
    css = (".article-figure{margin:28px 0;}"
           ".article-figure img{display:block;width:100%;height:auto;max-height:520px;object-fit:contain;background:var(--paper-dark);"
           "border:1px solid var(--rule);border-radius:4px;}"
           ".article-figure figcaption{font-size:0.85rem;color:var(--muted);line-height:1.5;margin-top:8px;font-style:italic;}"
           ".article-figure .img-credit{display:block;font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.06em;font-style:normal;margin-top:4px;}"
           ".article-figure .img-credit a{color:inherit;}")
    return site.replace("</style>", "    " + css + "\n  </style>", 1)


FIG_RE = re.compile(r'<figure class="article-figure">.*?</figure>', re.S)
CARD_RE = re.compile(r"(<div class=\"post-card\" onclick=\"showPage\('[a-z0-9-]+'\)\">\s*<img class=\"post-card-img\" src=\")([^\"]+)(\".*?"
                     r"<div class=\"post-card-cat\">(.*?)</div>\s*<div class=\"post-card-title\">(.*?)</div>)", re.S)


def repair_missing_images(site):
    """If a picture file is not in the repo, put that spot back to the plain banner so the article can be redone."""
    missing = {r for r in set(re.findall(r'src="(images/[^"]+)"', site)) if not (ROOT / r).exists()}
    if not missing:
        return site
    log(f"{len(missing)} picture files are referenced but missing - restoring plain banners so they can be redone")

    def card(m):
        if m.group(2) not in missing:
            return m.group(0)
        label = _text(m.group(4))
        cat = next((k for k, v in CATS.items() if v["label"] in label), "mystery")
        return m.group(1) + svg_uri(cat, _text(m.group(5))) + m.group(3)

    site = CARD_RE.sub(card, site)
    edits = []
    for m in ARTICLE_ANY.finditer(site):
        inner = m.group(2)
        if not any(f'src="{r}"' in inner for r in missing):
            continue
        pages = list(re.finditer(r'<div class="page" id="page-([a-z0-9-]+)"([^>]*)>', site[:m.start()]))
        if not pages:
            continue
        catm = re.search(r'data-cat="([a-z]+)"', pages[-1].group(2))
        h1 = _text((re.findall(r"<h1>(.*?)</h1>", site[pages[-1].start():m.start()], re.S) or [""])[-1])

        def fix_fig(fm):
            src = re.search(r'src="(images/[^"]+)"', fm.group(0)).group(1)
            if src not in missing:
                return fm.group(0)
            if 'fetchpriority="high"' in fm.group(0) and catm and catm.group(1) in CATS:
                return (f'<img class="article-img" src="{svg_uri(catm.group(1), h1)}" alt="{html.escape(h1)}"/>\n'
                        '    <p class="img-caption">Illustration · FactVault Research</p>')
            return ""
        edits.append((m.start(), m.end(), f'<article class="article-body">{FIG_RE.sub(fix_fig, inner)}</article>'))
    for a, b, rep in reversed(edits):
        site = site[:a] + rep + site[b:]
    return site


def fix_duplicate_badges(site):
    """A tag that repeats the category name (History, Engineering, History) is shown only once."""
    def row(m):
        seen, spans = set(), re.findall(r'<span class="badge [^"]*">.*?</span>', m.group(1), re.S)
        keep = [sp for sp in spans if not (_text(sp).lower() in seen or seen.add(_text(sp).lower()))]
        return f'<div class="badge-row">{"".join(keep)}</div>' if len(keep) < len(spans) else m.group(0)

    def cat(m):
        parts = [x for x in m.group(1).split(" · ")]
        seen = set()
        keep = [x for x in parts if not (x.lower() in seen or seen.add(x.lower()))]
        return f'<div class="hero-category">{" · ".join(keep)}</div>' if len(keep) < len(parts) else m.group(0)
    site = re.sub(r'<div class="badge-row">(.*?)</div>', row, site, flags=re.S)
    return re.sub(r'<div class="hero-category">(.*?)</div>', cat, site, flags=re.S)


def fix_about_photo(site):
    """Use the photo file in the repo for the About page: duke-matthew-full.jpg (whole photo, shown as a portrait)
    if present, otherwise duke-matthew-photo.jpg (round avatar)."""
    full = (ROOT / "duke-matthew-full.jpg").exists()
    name = "duke-matthew-full.jpg" if full else ("duke-matthew-photo.jpg" if (ROOT / "duke-matthew-photo.jpg").exists() else "")
    if not name:
        return site
    site = re.sub(r'(<img src=")(?:data:image/jpeg;base64,[^"]+|duke-matthew-(?:photo|full)\.jpg)(" class="about-avatar-img")',
                  lambda m: m.group(1) + name + m.group(2), site, count=1)
    if full and ".about-avatar-img{width:min(" not in site and "</style>" in site:
        css = (".about-avatar-img{width:min(340px,86%);height:auto;aspect-ratio:3/4;border-radius:14px;"
               "object-fit:cover;object-position:center top;}")
        site = site.replace("</style>", "    " + css + "\n  </style>", 1)
    return site


SITE_FIXES = [("Contact form: Send button now works and reports real errors", fix_contact_form),
              ("Search tags: icons, social preview and structured data so Google knows what FactVault is", fix_search_head),
              ("Picture styles for article images and credits", fix_image_css),
              ("Tidied repeated tags", fix_duplicate_badges),
              ("About page: your photo", fix_about_photo),
              ("Articles whose picture files were missing were put back to the plain banner and will be redone", repair_missing_images)]


def apply_fixes(site):
    applied = []
    for name, fn in SITE_FIXES:
        new = fn(site)
        if new != site:
            site, _ = new, applied.append(name)
    return site, applied


# ------------------------------------------------- pictures for older articles
START = time.time()
UPGRADES_PER_RUN = int(os.environ.get("UPGRADES_PER_RUN", "2"))
BANNER_RE = re.compile(r'<img class="article-img" src="data:image/svg\+xml;base64,[^"]+" alt="[^"]*"/>\s*<p class="img-caption">Illustration · FactVault Research</p>')
ARTICLE_ANY = re.compile(r'<article class="article-body"([^>]*)>(.*?)</article>', re.S)
SECTION_RE = re.compile(r'<div class="section">.*?(?=<hr class="section-rule"/>|<div class="conclusion-box">|<div class="sources-section">|\Z)', re.S)


def figure_html(im, eager=False):
    load = 'fetchpriority="high"' if eager else 'loading="lazy"'
    return (f'<figure class="article-figure">\n        <img src="{im["path"]}" alt="{html.escape(im["alt"])}" width="{im["w"]}" height="{im["h"]}" '
            f'{load}/>\n        <figcaption>{esc(im["caption"])}{im["credit"]}</figcaption>\n      </figure>')


def _text(h):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(h or ""))).strip()


def find_candidates(site, skip=()):
    out, count = [], {}
    for m in ARTICLE_ANY.finditer(site):
        pages = list(re.finditer(r'<div class="page" id="page-([a-z0-9-]+)"([^>]*)>', site[:m.start()]))
        if not pages:
            continue
        pid, pstart = pages[-1].group(1), pages[-1].start()
        count[pid] = count.get(pid, 0) + 1
        attrs = m.group(1)
        tries = re.search(r'data-tries="(\d+)"', attrs)
        daily = "data-cat=" in pages[-1].group(2)
        key = pid if daily else f"{pid}-{count[pid]}"
        if "data-pics" in attrs or (tries and int(tries.group(1)) >= 3) or key in skip:
            continue
        out.append({"start": m.start(), "end": m.end(), "inner": m.group(2), "pid": pid, "pstart": pstart, "daily": daily,
                    "key": key, "banner": bool(BANNER_RE.search(m.group(2))),
                    "tries": int(tries.group(1)) if tries else 0, "first": count[pid] == 1})
    # plain banners first (oldest first), then the earlier hand-made articles
    banners = [c for c in out if c["banner"]][::-1]
    return banners + [c for c in out if not c["banner"]]


PICK_PROMPT = """You are choosing pictures for an EXISTING FactVault article.

TITLE: @TITLE@
SECTIONS (index | heading | opening paragraph):
@SECS@

@MENU@

@HERO@
Return ONLY JSON: {"hero_image": {"id": "img1", "caption": "...", "alt": "..."} or null, "sections": [{"index": 0, "image": {"id": "img2", "caption": "...", "alt": "..."}}]}
Use at most 2 entries in "sections". Use [] if no picture clearly fits."""


def upgrade_one(site, c):
    inner, key = c["inner"], c["key"]
    page_head = site[c["pstart"]:c["start"]]
    h1 = _text((re.findall(r"<h1>(.*?)</h1>", page_head, re.S) or [""])[-1])
    cap = _text((re.search(r'<p class="img-caption">(.*?)</p>', inner, re.S) or [None, ""])[1]).split(" · ")[0].split(" — ")[0]
    title = h1 if (c["first"] or c["daily"]) and h1 else (cap or h1 or key)
    subtitle = _text((re.findall(r'<p class="hero-subtitle">(.*?)</p>', page_head, re.S) or [""])[-1])
    abstract = _text((re.search(r'<div class="abstract">.*?<p>(.*?)</p>', inner, re.S) or [None, ""])[1])
    secs = []
    for sm in SECTION_RE.finditer(inner):
        blk = sm.group(0)
        hh, pp = re.search(r"<h2>(.*?)</h2>", blk, re.S), re.search(r"</h2>.*?<p>(.*?)</p>", blk, re.S)
        secs.append({"start": sm.start(), "end": sm.end(), "heading": _text(hh.group(1)) if hh else "", "para": _text(pp.group(1))[:300] if pp else ""})
    names = list(dict.fromkeys(urllib.parse.unquote(t).replace("_", " ") for t in re.findall(r'href="https://en\.wikipedia\.org/wiki/([^"#?]+)"', inner)))
    sources = {}
    for t in names[:8]:
        w = wiki_summary(t)
        if w and w["url"]:
            sources[w["title"]] = w
    if len(sources) < 2:
        sources.update(gather_sources({"title": title, "notes": ""}))
    menu = gather_images(sources) if sources else []
    pseudo_art = {"title": title, "subtitle": subtitle or title, "abstract": abstract or title,
                  "sections": [{"heading": x["heading"]} for x in secs]}
    imgs = {"hero": None, "sec": {}}
    if menu:
        hero_rule = ("hero_image: the best picture for the top of the article, or null." if c["banner"]
                     else "hero_image must be null (this article already has its own drawn top picture).")
        r = gemini(PICK_PROMPT.replace("@TITLE@", title)
                   .replace("@SECS@", "\n".join(f'{i} | {x["heading"]} | {x["para"]}' for i, x in enumerate(secs)))
                   .replace("@MENU@", menu_text(menu)).replace("@HERO@", hero_rule), 0.3, timeout=120)
        r = r if isinstance(r, dict) else {}
        picks = [{} for _ in secs]
        hero_ch = _img_choice(r.get("hero_image")) if c["banner"] else None
        used = {hero_ch["id"]} if hero_ch else set()
        n_in = 0
        for it in _as_list(r.get("sections")):
            if isinstance(it, dict) and isinstance(it.get("index"), int) and 0 <= it["index"] < len(secs):
                ch = _img_choice(it.get("image"))
                if ch and n_in < 2 and not picks[it["index"]] and ch["id"] not in used:
                    picks[it["index"]] = {"image": ch}
                    used.add(ch["id"])
                    n_in += 1
        imgs = pick_images({"hero_image": hero_ch, "sections": picks}, menu, key)
    if c["banner"] and not imgs["hero"]:
        imgs["hero"] = make_illustration(pseudo_art, key)
    got = bool(imgs["hero"] or imgs["sec"])
    for idx in sorted(imgs["sec"], reverse=True):
        sm = secs[idx]
        blk = inner[sm["start"]:sm["end"]]
        k = blk.find("</p>", blk.find("</h2>"))
        if k >= 0:
            pos = sm["start"] + k + 4
            inner = inner[:pos] + "\n      " + figure_html(imgs["sec"][idx]) + inner[pos:]
    if c["banner"] and imgs["hero"]:
        inner = BANNER_RE.sub(lambda m: figure_html(imgs["hero"], True), inner, count=1)
    attrs = ' data-pics="1"' if (got or not c["banner"]) else f' data-tries="{c["tries"] + 1}"'
    site = site[:c["start"]] + f'<article class="article-body"{attrs}>{inner}</article>' + site[c["end"]:]
    if c["daily"] and c["banner"] and imgs["hero"]:
        site = re.sub(r"(onclick=\"showPage\('" + re.escape(c["pid"]) + r"'\)\">\s*<img class=\"post-card-img\" src=\")[^\"]*(\")",
                      lambda m: m.group(1) + imgs["hero"]["path"] + m.group(2), site)
    return site, {"title": title, "hero": imgs["hero"], "inline": list(imgs["sec"].values())}


def upgrade_old_articles(site, skip=()):
    done, attempted = [], set(skip)
    for _ in range(UPGRADES_PER_RUN):
        if time.time() - START > 600:
            log("Out of time for older-article pictures today.")
            break
        cands = find_candidates(site, attempted)
        if not cands:
            break
        c = cands[0]
        attempted.add(c["key"])
        try:
            site, rep = upgrade_one(site, c)
            done.append(rep)
            log(f"Pictures added to older article: {rep['title'][:60]} (top: {'yes' if rep['hero'] else 'kept'}, inside: {len(rep['inline'])})")
        except Exception as e:
            log("Could not upgrade", c["key"], repr(e))
            attrs = f' data-tries="{c["tries"] + 1}"'
            site = site[:c["start"]] + f'<article class="article-body"{attrs}>{c["inner"]}</article>' + site[c["end"]:]
    return site, done


def recently_published(topics, hours=18):
    now = datetime.datetime.now(datetime.timezone.utc)
    for t in topics:
        stamp = t.get("published_at")
        if stamp:
            try:
                when = datetime.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                if (now - when).total_seconds() < hours * 3600:
                    return True
            except ValueError:
                pass
        elif t.get("published") == now.date().isoformat():
            return True
    return False


def main():
    topics = json.loads(TOPICS.read_text(encoding="utf-8"))
    # Scheduled runs are tried several times as a backup; only one article per ~day.
    # (A run you start by hand always goes ahead.)
    if os.environ.get("GITHUB_EVENT_NAME") == "schedule" and recently_published(topics):
        log("An article was already written in the last 18 hours - nothing to do.")
        return
    site = INDEX.read_text(encoding="utf-8")
    site, fixes = apply_fixes(site)
    used = [t["title"] for t in topics] + re.findall(r'class="post-card-title">([^<]+)<', site)
    ensure_supply(topics, used)
    if not any(not t.get("done") for t in topics):
        refill(topics, used)
    topic = pick_topic(topics)
    if not topic:
        sys.exit("No usable topics in topics.json.")
    log("Topic:", topic["title"])

    sources = gather_sources(topic)
    if len(sources) < 3:
        sys.exit(f"Only {len(sources)} real Wikipedia sources found for this topic - skipping it.")
    menu = []
    try:
        menu = gather_images(sources)
    except Exception as e:
        log("No pictures this time:", repr(e))
    log(f"Picture menu: {len(menu)} usable free images")
    feedback, art = "", None
    for attempt in range(1, 5):
        art = normalize(write_article(topic, sources, feedback, menu))
        try:
            problems = validate(art, sources)
        except Exception as e:  # an odd answer from Gemini must never crash the run
            problems = [f"unexpected structure ({type(e).__name__}) - follow the JSON shape exactly"]
        if not problems:
            break
        feedback = "; ".join(problems)
        log(f"Attempt {attempt} rejected: {feedback}")
        art = None
    if not art:
        sys.exit("Could not produce an article that passes the quality checks. Nothing was changed.")

    slug = slugify(art["title"]) or slugify(topic["title"])
    if slug in RESERVED or f'id="page-{slug}"' in site:
        slug = f"{slug}-{datetime.date.today():%Y%m%d}"
    today = datetime.date.today()
    n_words = words(art)
    mins = max(3, math.ceil(n_words / 220))
    try:
        imgs = pick_images(art, menu, slug) if menu else {"hero": None, "sec": {}}
    except Exception as e:
        log("Pictures skipped:", repr(e))
        imgs = {"hero": None, "sec": {}}
    if not imgs["hero"]:
        try:
            imgs["hero"] = make_illustration(art, slug)
        except Exception as e:
            log("Illustration skipped:", repr(e))
    page, card, n_src = render(art, topic["category"], slug, sources, today.strftime("%B %Y"), mins, imgs)
    if page.count("<div") != page.count("</div>"):
        sys.exit("Generated page has unbalanced <div> tags - nothing was changed.")

    site = put(site, "PAGES", page + "\n")
    site = put(site, "CARDS", card)
    site = put(site, f"CAT:{topic['category']}", "    " + card)
    upgrades = []
    try:
        site, upgrades = upgrade_old_articles(site, skip={slug})
    except Exception as e:
        log("Older-article pictures skipped:", repr(e))
    INDEX.write_text(site, encoding="utf-8")
    topic.update(done=True, slug=slug, published=today.isoformat(),
                 published_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    TOPICS.write_text(json.dumps(topics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    title = f"New article: {art['title']}"
    Path("/tmp/pr_title.txt").write_text(title, encoding="utf-8")
    up_lines = ""
    if upgrades:
        up_lines = "\n**Older articles that got pictures today:**\n"
        for u in upgrades:
            shots = ([u["hero"]] if u["hero"] else []) + u["inline"]
            up_lines += f"\n- *{u['title']}* — top picture: {'new' if u['hero'] else 'kept'}, pictures inside: {len(u['inline'])}\n"
            for p in shots:
                up_lines += (f"  ![{p['alt']}]({p['thumburl']})\n  {p['credit_text']}\n" if p.get("thumburl")
                             else f"  Drawn illustration `{p['path']}` (open under Files changed)\n")
    fix_lines = "".join(f"- Site fix included: {f}\n" for f in fixes)
    pics = ([imgs["hero"]] if imgs["hero"] else []) + list(imgs["sec"].values())
    pic_lines = (f"- Pictures: {len(pics)} (free-licence photos from Wikimedia Commons and/or a FactVault illustration; see below)\n" if pics
                 else "- Pictures: none this time (plain banner used)\n")
    pic_preview = "".join(
        (f"\n![{p['alt']}]({p['thumburl']})\n*{p['caption']}* — {p['credit_text']}\n" if p.get("thumburl")
         else f"\n*{p['caption']}* — {p['credit_text']}. File `{p['path']}`: open it under Files changed to see the drawing.\n")
        for p in pics)
    Path("/tmp/pr_body.md").write_text(
        f"**{art['title']}**\n\n{art['excerpt']}\n\n"
        f"- Category: {CATS[topic['category']]['label']}\n- Length: {n_words} words (~{mins} min)\n"
        f"- Wikipedia sources linked: {n_src} (every link was checked to exist)\n"
        f"- Passed automatic checks: structure, length, sources, no URLs/HTML in text\n{pic_lines}{fix_lines}{pic_preview}{up_lines}\n"
        "**Quick review before you merge:** skim the abstract, the Evidence and Counterpoint boxes, and the pull quote. "
        "Merge to publish, or close this pull request to throw it away (that topic will simply be tried again "
        "on a later run).\n", encoding="utf-8")
    log("Done:", title, "| slug:", slug, "|", n_words, "words |", n_src, "sources")


if __name__ == "__main__":
    main()
