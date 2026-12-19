"""PaperLens dashboard. Launch with python -m streamlit run dashboard_v3_1.py.

Keep this file beside summarizer.py and paper_analysis.py. The old app.py
can stay where it is. A Streamlit session holds one document at a time.
"""
import base64
from html import escape
import math
from pathlib import Path
import re
import unicodedata

import pymupdf
from paper_analysis import CUES, _collect, _heading, analyze_pages
from summarizer import summarize


class PaperError(Exception):
    """An actionable problem with the uploaded file."""


def clean(text):
    """Compare normalized PDF text without relying on a specific line width."""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = re.sub(r"(?<=[a-z])-[ \t]*\r?\n[ \t]*(?=[a-z])", "", text)
    return " ".join(text.split())


def table_row(line):
    """Recognize aligned numeric cells before ordinary whitespace is collapsed."""
    line = line.strip()
    numbers = re.findall(r"(?<!\w)\d+(?:\.\d+)?", line)
    columns = re.split(r" {2,}|\t+", line)
    if len(columns) >= 2 and numbers and re.fullmatch(
            r"[~<>=±+\-−]?\s*\d+(?:\.\d+)?(?:[%kKmM])?", columns[-1]):
        return True
    return len(numbers) >= 3 and (
        len(columns) >= 3 or len(re.findall(r"[A-Za-z]{3,}", line)) <= 1
    )


def analysis_page(raw):
    """Leave the PDF viewer intact. Only clean the copy used for NLP."""
    kept = []
    for block in re.split(r"\n[ \t]*\n+", raw):
        lines = [line for line in block.splitlines() if line.strip()]
        # Tables often have a caption and several aligned rows in the same block.
        noisy = [table_row(line) for line in lines]
        row_count = sum(noisy)
        if row_count >= 2 and row_count * 2 >= len(lines):
            # Don't discard surrounding narrative if the PDF omitted blank lines.
            if not any(len(line.split()) >= 6 and not is_row and
                       re.search(r"[.!?](?:\s|$)", line)
                       for line, is_row in zip(lines, noisy)):
                continue
        for line, is_row in zip(lines, noisy):
            title = " ".join(line.split())
            if is_row and row_count >= 2:
                continue
            # Keep recognized headings, which tell the analyzer where results start.
            # Remove unrelated subsection titles such as "2.3 Forecast Models".
            if (len(title.split()) <= 12 and
                    re.fullmatch(r"\d+(?:\.\d+)+[.)]?\s+[A-Z][^.!?]{0,85}", title)
                    and not _heading(title)):
                continue
            kept.append(line)
    return "\n".join(kept)


def looks_like_prose(sentence):
    """Reject rows flattened into citation lists and fragments of tables."""
    if not re.match(r'^[“"(]?[A-Z0-9]', sentence):
        return False
    if re.match(r"^\(?\d{4}\)?\s*\[\d+|^\[\d+\]\s*\d", sentence):
        return False
    if len(re.findall(r"\(\d{4}\)\s*\[\d+\]", sentence)) >= 2:
        return False
    if re.search(r"(?:\b\d+(?:\.\d+)?\s+){3,}\d", sentence):
        return False
    return True


def passage_parts(sentence):
    """Separate list items and remove numbered heading prefixes conservatively."""
    for part in re.split(r"\s*[•▪◦●]\s*", sentence):
        part = part.strip()
        part = re.sub(r"^\d+(?:\.\d+)+[.)]?\s+.{1,100}?\s+(?=(?:We|In|The|Our|This|It|On|For|Unlike)\s)", "", part)
        part = re.sub(r"^BERT\s+(?=We\s)", "", part)
        if (6 <= len(part.split()) <= 85 and part.endswith((".", "!", "?", '"', '”'))
                and looks_like_prose(part) and not re.match(r"^\d+(?:\.\d+)+\s", part)):
            yield part


def verified_records(prepared, pages):
    normalized = [clean(page) for page in pages]
    seen = set()
    for n, section, sentence in _collect(prepared):
        for part in passage_parts(sentence):
            if part in normalized[n-1] and part.casefold() not in seen:
                seen.add(part.casefold())
                yield n, section, part


def select_result(prepared, pages, other_quotes):
    """Prefer a complete, traceable outcome over a statement about the setup."""
    best, highest = None, -1
    normalized = [clean(page) for page in pages]
    for number, section, quote in verified_records(prepared, pages):
        if section in ("Methodology", "Research objective") or quote in other_quotes:
            continue
        if not looks_like_prose(quote) or quote not in normalized[number-1]:
            continue
        if not re.match(r'^[“"]?[A-Z0-9]', quote):
            continue
        finding = bool(re.search(CUES["Results"], quote, re.I) or re.search(
            r"\b(?:rose|fell|declined|yielded|exceeded|scored|gained|detected|"
            r"was higher|was lower|no significant|no difference|did not differ)\b", quote, re.I))
        measured = bool(re.search(r"\d\s*%|\b\d+\.\d+\b|\b\d+\s+(?:points?|times)\b", quote))
        metric = bool(re.search(r"\b(?:accuracy|scores?|error|precision|recall|"
                                r"rate|performance|sensitivity|latency|speed|efficiency)\b", quote, re.I))
        if not finding and not (section == "Results" and measured and metric):
            continue
        # Use a single measurement bonus. Extra numeric cells add no extra points.
        score = 3 * (section == "Results") + 2 * finding + 2 * measured + metric
        if score > highest:
            best, highest = (number, quote), score
    return best


def analyze_source(pages):
    prepared = [analysis_page(page) for page in pages]
    terms, highlights = analyze_pages(prepared)
    # Removing a table can make unrelated fragments neighbors. Only display
    # complete passages that still occur on the cited original page.
    verified = {}
    records = list(verified_records(prepared, pages))
    for label, (n, sentence) in highlights.items():
        if label != "Results":
            for part in passage_parts(sentence):
                if part in clean(pages[n-1]):
                    verified[label] = (n, part)
                    break
    objectives = []
    for n, section, part in records:
        if section not in ("Abstract", "Introduction", "Research objective"):
            continue
        if re.search(r"\b(?:in this section|implementation in this section)\b", part, re.I):
            continue
        cue = bool(re.search(CUES["Research objective"], part, re.I))
        design = bool(re.search(r"\b(?:is designed to|aims? to|our goal is|we develop)\b", part, re.I))
        if cue or design:
            objectives.append((3*(section == "Abstract") + 2*design + 2*cue, n, part))
    if objectives:
        _, n, part = max(objectives, key=lambda x: (x[0], -x[1]))
        verified["Research objective"] = (n, part)
    result = select_result(prepared, pages, {s for n, s in verified.values()})
    if result:
        verified["Results"] = result
    return terms, {label: verified[label] for label in CUES if label in verified}


def layout_lines(page):
    """Read horizontal text lines with their original geometry."""
    rows = []
    for block in page.get_text("dict", flags=0)["blocks"]:
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(x["text"] for x in spans).strip()
            if text and spans and abs(line["dir"][1]) < .1:
                rows.append((line["bbox"], text, max(x["size"] for x in spans)))
    return rows


def ordered_page(page):
    """Detect two columns, reading each column before the next."""
    rows = layout_lines(page)
    mid = page.rect.width / 2 + page.rect.x0
    gap = 3
    left = [r for r in rows if r[0][2] <= mid + gap and r[0][0] < mid-30]
    right = [r for r in rows if r[0][0] >= mid-gap and r[0][2] > mid+30]
    def prose(r):
        return len(r[1].split()) >= 5 and r[0][2]-r[0][0] > 75
    l, r = [x for x in left if prose(x)], [x for x in right if prose(x)]
    key = lambda x: (x[0][1], x[0][0])
    if len(l) < 5 or len(r) < 5 or min(max(x[0][3] for x in l), max(x[0][3] for x in r)) - max(min(x[0][1] for x in l), min(x[0][1] for x in r)) < 60:
        return "\n".join(x[1] for x in sorted(rows, key=key))
    wide = sorted([x for x in rows if x not in left and x not in right], key=key)
    out = []
    for barrier in wide:
        for col in (left, right):
            before = [x for x in col if x[0][1] < barrier[0][1]-2]
            out.extend(x[1] for x in sorted(before,key=key))
            col[:] = [x for x in col if x not in before]
        out.append(barrier[1])
    for col in (left,right):
        out.extend(x[1] for x in sorted(col,key=key))
    return "\n".join(out)


def get_title(doc, filename):
    title = clean((doc.metadata or {}).get("title") or "")
    if 5 < len(title) < 200 and not re.match(r"(?i)^(?:untitled|microsoft word|document\d*|anonymous|arxiv:|https?://)", title):
        return title
    rows = [r for r in layout_lines(doc[0]) if r[0][1] < doc[0].rect.height*.4 and 12 <= r[2] <= 64 and "@" not in r[1]]
    if rows:
        peak = max(r[2] for r in rows)
        candidates = sorted([r for r in rows if r[2] >= peak*.94], key=lambda r:(r[0][1],r[0][0]))
        chosen = [candidates[0]]
        for r in candidates[1:]:
            if r[0][1] - chosen[-1][0][3] > peak*1.2:
                break
            chosen.append(r)
        title = clean(" ".join(r[1] for r in chosen))
        if 8 < len(title) < 250:
            return title
    return Path(filename).stem.replace("_", " ") or "Uploaded paper"


def read_paper(data, name):
    """Read the PDF once, then keep the extracted text and all page boundaries."""
    if not data or len(data) > 30 * 1024 * 1024:
        raise PaperError("Choose a nonempty PDF up to 30 MB.")
    if b"%PDF-" not in data[:1024]:
        raise PaperError("Choose a valid PDF file.")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise PaperError("This paper is password protected. Choose an unlocked copy.")
            if len(doc) > 150:
                raise PaperError("Please use a shorter paper of up to 150 pages.")
            if len(doc) == 0:
                raise PaperError("This file has no pages.")
            title = get_title(doc, name)
            pages, size, raw_words = [], 0, 0
            for page in doc:
                part = ordered_page(page)
                raw_words += len(page.get_text("text").split())
                size += len(part)
                if size > 550_000:
                    raise PaperError("Choose an excerpt under 550,000 extracted characters.")
                pages.append(part)
    except PaperError:
        raise
    except Exception as exc:
        raise PaperError("The PDF could not be read. Save a fresh copy and try again.") from exc
    text = "\n\n".join(pages)
    if not text.strip():
        raise PaperError("No selectable text found. Run OCR on this scan and upload the searchable PDF.")
    terms, highlights = analyze_source(pages)
    return dict(title=title, name=name, data=data, pages=pages, words=len(text.split()),
                terms=terms, highlights=highlights, summaries={},
                raw_words=raw_words,
                blank=[i for i, p in enumerate(pages, 1) if not p.strip()])


def add_context(rows, paper):
    """If ranking starts late, use an early objective and, if possible, a method."""
    highlights = paper.get("highlights", {})
    first = next((num for num, quote in rows if num), 0)
    if len(rows) < 3 or first < 3 or not highlights.get("Research objective"):
        return rows
    early = []
    labels = ["Research objective"] + (["Methodology"] if len(rows) >= 5 else [])
    for label in labels:
        match = highlights.get(label)
        if match and match[0] < first and match[1] not in {s for n, s in rows}:
            early.append(match)
    # Keep selected result and conclusion sentences. Drop untraceable passages
    # first, then later details, keeping the remaining TextRank choices in order.
    protected = {highlights.get("Results"), highlights.get("Conclusion")}
    replaceable = [i for i, row in enumerate(rows) if row not in protected]
    replaceable.sort(key=lambda i: (rows[i][0] is None, i), reverse=True)
    remove = set(replaceable[:len(early)])
    return sorted(early[:len(remove)], key=lambda item: item[0]) + [
        row for i, row in enumerate(rows) if i not in remove
    ]


def summary_rows(paper, length):
    """Reuse summaries when switching views. Only cite a page for a unique match."""
    if length not in paper["summaries"]:
        pages = paper["pages"]
        prepared = [analysis_page(page) for page in pages]
        records = list(verified_records(prepared, pages))
        # Rank only complete, source-verified candidates, not flattened headings.
        selected = summarize("\n\n".join(s for _, _, s in records), length)
        lookup = {s: n for n, _, s in records}
        rows = [(lookup[s], s) for s in map(clean, selected.split("\n\n")) if s in lookup]
        paper["summaries"][length] = add_context(rows, paper)
    return paper["summaries"][length]


def sections(paper, rows):
    """Use the same verified text in every download."""
    yield "Summary", [(f"PDF p. {page}" if page else "Excerpt", s) for page, s in rows] or [
        ("", "No complete summary sentences were detected.")]
    parts = []
    for label in ("Research objective", "Methodology", "Results", "Conclusion"):
        match = paper["highlights"].get(label)
        if match:
            parts.append((f"{label}  /  PDF p. {match[0]}", match[1]))
        else:
            parts.append((label, "No clear passage detected."))
    yield "Research highlights", parts
    terms = ", ".join(f"{word} ({number})" for word, number in paper["terms"])
    yield "Key terms", [("Sentence counts", terms or "No terms detected.")]
    notes = [("Method", "TF-IDF, cosine similarity and TextRank select sentences. "
              "Headings and wording help identify highlights. Check the original before citing.")]
    if paper["blank"]:
        notes.append(("No extracted text on PDF pages", ", ".join(map(str, paper["blank"]))))
    yield "Reading notes", notes


def text_report(paper, rows):
    parts = [paper["title"], f'{paper["name"]} | {len(paper["pages"])} pages | {paper["words"]:,} words']
    for title, paragraphs in sections(paper, rows):
        parts.append(title.upper())
        parts.extend((f"[{label}] " if label else "") + text for label, text in paragraphs)
    return "\n\n".join(parts)


def pdf_report(paper, rows):
    """Paginate the report with PyMuPDF's built-in fonts. No extra package."""
    content = ["<h1>" + escape(paper["title"]) + "</h1>",
               "<p>" + escape(paper["name"]) + f' &nbsp; / &nbsp; {len(paper["pages"])} pages'
               f' &nbsp; / &nbsp; {paper["words"]:,} words</p>']
    all_parts = list(sections(paper, rows))
    for index in (0, 2, 1, 3):
        title, paragraphs = all_parts[index]
        if index == 1:
            content.append("<div class=\"newpage\">PAPER EVIDENCE</div>")
        content.append("<h2>" + escape(title) + "</h2>")
        for label, sentence in paragraphs:
            content.append("<p><b>" + escape(label) + "</b><br>" + escape(sentence) + "</p>")
    style = """
    body {font-family:sans-serif; font-size:11.3pt; line-height:1.55; color:#17243e}
    h1 {font-size:21pt; line-height:1.15; margin:0 0 8pt}
    .newpage {page-break-before:always; color:#4352ac; font-size:10pt; font-weight:bold} 
    h2 {color:#3944af; font-size:15pt; margin:18pt 0 6pt; page-break-after:avoid}
    b {font-size:9.5pt; color:#405397}
    p {margin:0 0 12pt; page-break-inside:avoid}
    """
    story = pymupdf.Story(html="".join(content), user_css=style)
    import io
    out = io.BytesIO()
    writer = pymupdf.DocumentWriter(out)
    rect = pymupdf.paper_rect("a4")
    area = pymupdf.Rect(42, 54, rect.width-42, rect.height-57)
    for _ in range(20):
        device = writer.begin_page(rect)
        more, _ = story.place(area)
        story.draw(device)
        writer.end_page()
        if not more:
            break
    writer.close()
    if more:
        raise ValueError("The report could not fit on 20 pages.")
    with pymupdf.open(stream=out.getvalue(), filetype="pdf") as result:
        result.set_metadata({"title": paper["title"], "creator": "PaperLens"})
        for number, page in enumerate(result, 1):
            page.draw_line((48, 44), (547, 44), color=(.76,.78,.93), width=.7)
            page.insert_text((48, 34), "PAPERLENS     /     RESEARCH ANALYSIS", fontsize=9,
                             fontname="hebo", color=(.19,.24,.6))
            page.draw_line((48, 795), (547, 795), color=(.76,.78,.93), width=.7)
            page.insert_text((48, 812), "Selected passages from the original PDF", fontsize=9,
                             color=(.27,.32,.47))
            page.insert_text((494, 812), f"{number}  /  {len(result)}", fontsize=9, fontname="hebo")
        return result.tobytes(deflate=True, garbage=3)


# Streamlit supplies the native controls. Local CSS adapts to light and dark themes.
STYLE = """<style>
[data-testid="stMainBlockContainer"]{max-width:1190px;padding-top:4rem;padding-bottom:3rem}
div[data-testid="stFileUploaderDropzone"]{border-radius:16px}
[data-testid="stFileUploader"] section{padding:1.5rem;border:1.5px dashed #8293d1;border-radius:15px}
[data-testid="stFileUploader"] button,[data-testid="stButton"] button,
[data-testid="stDownloadButton"] button{border-radius:10px;font-weight:600}
[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-primary"]:hover{
 background:#4956ce!important;border-color:#4956ce!important;color:white!important}
div[data-testid="stSegmentedControl"] button{min-height:2.5rem}
.pl{font-family:Inter,"Segoe UI",Arial,sans-serif;line-height:1.5;overflow-wrap:anywhere}
.pl *{box-sizing:border-box}.pl p{margin:0}
.pl .row{display:flex;align-items:center;justify-content:space-between;gap:12px}
.pl .wordmark{display:flex;align-items:center;gap:10px;font-size:23px;font-weight:750;letter-spacing:-1.1px}
.pl .logo{height:36px;width:36px;border-radius:11px;background:#555fea;display:grid;place-items:center}
.pl .logo span{height:16px;width:15px;display:block;transform:skewY(-12deg);border-radius:2px;
 background:#fff;box-shadow:-3px 3px #adb8ff,-6px 6px #8493fa;margin:0 0 4px 5px}
.pl .local{font-size:12px;display:flex;align-items:center;gap:9px;font-weight:600;opacity:.85}
.pl .dot{background:#24bb91;width:8px;height:8px;border-radius:50%;box-shadow:0 0 0 4px #24bb911c}
.pl .mast{background:radial-gradient(ellipse at 105% 90%,#3d438b 0%,transparent 58%),
 linear-gradient(110deg,#131b38,#222c57);border-radius:19px;color:white;position:relative;overflow:hidden}
.pl .mast:after{content:"";position:absolute;width:360px;height:360px;
 border:1px solid #b0bbff29;right:-36px;bottom:-275px;border-radius:50%;
 box-shadow:0 0 0 26px #a7baff0a,0 0 0 52px #a7baff0c,0 0 0 78px #a7baff08}
.pl .mast>*{z-index:1;position:relative}.pl .intro{padding:35px 35px 36px}
.pl .eyebrow{font-size:11px;font-weight:700;letter-spacing:1.8px;color:#b8c6ff;text-transform:uppercase}
.pl .big{letter-spacing:-1.4px;font-weight:730;font-size:clamp(29px,3.5vw,44px);line-height:1.1;
 margin:13px 0;color:white}
.pl .deck{font-size:16px;line-height:1.65;max-width:530px;color:#e0e6ff}
.pl .cover{width:32%;max-width:320px;min-width:205px}
.pl .doc{padding:22px 28px}.pl .doc-title{font-size:clamp(24px,2.6vw,33px);line-height:1.18;
 font-weight:720;letter-spacing:-.9px;margin:9px 0;max-width:1000px;color:#fff}
.pl .doc-name{font-size:13px;color:#c9d0ee}
.pl .stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));margin-top:15px;
 border:1px solid #8494ba40;border-radius:15px;background:#8b9aca0a}
.pl .stat{padding:15px 22px;position:relative}.pl .stat+.stat:before{
 content:"";position:absolute;top:22%;bottom:22%;left:0;border-left:1px solid #8494ba45}
.pl .k{font-size:13px;opacity:.75;font-weight:550}.pl .v{font-size:23px;font-weight:700;
 font-variant-numeric:tabular-nums;letter-spacing:-.65px;margin-top:1px;line-height:1.3}
.pl .card{border:1px solid #8897bb47;border-radius:16px;padding:20px 23px;background:#8292ba08}
.pl .small{font-size:13px;opacity:.76;line-height:1.55}
.pl .card-title{font-size:18px;font-weight:700;letter-spacing:-.42px;margin:0 0 4px}
.pl .excerpt{font-family:Georgia,"Times New Roman",serif;font-size:18px;line-height:1.6;
 margin:11px 0 0}.pl .ref{font:600 12px/1.7 "Segoe UI",Arial,sans-serif;opacity:.75;white-space:nowrap}
.pl .passage{padding:16px 0 17px;display:flex;gap:14px;align-items:flex-start}
.pl .passage+.passage{border-top:1px solid #8494ba38}.pl .passage:last-child{padding-bottom:1px}
.pl .passage .excerpt{margin:0 0 4px}
.pl .num{background:#8387fa22;font-size:12px;font-weight:700;padding:5px 7px;min-width:30px;
 text-align:center;border-radius:8px;line-height:1.65;font-variant-numeric:tabular-nums}
.pl .term{margin-top:16px}.pl .term-name{font-size:14px;font-weight:550}
.pl .count{font-size:13px;opacity:.84;font-variant-numeric:tabular-nums}
.pl .track{height:6px;background:#8393c02b;border-radius:5px;margin-top:6px}
.pl .ink{background:linear-gradient(90deg,#6575eb,#8893ff);height:100%;border-radius:5px}
.pl .reader{white-space:pre-wrap;max-height:560px;overflow:auto;font:16px/1.6 Georgia,serif}
.pl mark{color:#281a08;background:#ffe296;border-radius:3px;padding:1px}
.pl .help{padding:13px 17px;background:#8c9cf914;border-radius:11px;font-size:14px;line-height:1.65}
@media(max-width:700px){
 .pl .stats{grid-template-columns:repeat(2,minmax(0,1fr))}.pl .stat:nth-child(3):before{display:none}
 .pl .stat{padding:12px 16px}.pl .doc,.pl .card,.pl .intro{padding:18px}
 .pl .cover{display:none}.pl .local{font-size:11px}.pl .wordmark{font-size:21px}
 .pl .excerpt{font-size:17px}.pl .passage{gap:10px}.pl .v{font-size:21px}
}
</style>"""

MARK = """<div class="pl"><div class="row">
<div class="wordmark"><div class="logo"><span></span></div>PaperLens</div>
<div class="local"><div class="dot"></div>Local analysis · v3.1</div></div></div>"""

# The illustration is bundled as a small local vector image for offline use.
ILLUSTRATION = """<svg viewBox="0 0 410 225" fill="none" xmlns="http://www.w3.org/2000/svg">
<defs>
 <pattern id="grid" width="15" height="15" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".95" fill="#a8b5e9"/></pattern>
 <linearGradient id="sky" x1="0" x2="1" y1="1" y2="0"><stop stop-color="#dce5ff"/><stop offset="1" stop-color="#f8faff"/></linearGradient>
 <linearGradient id="ink" x1="0" x2="1" y1="0" y2="1"><stop stop-color="#789aff"/><stop offset="1" stop-color="#2a43da"/></linearGradient>
 <filter id="shadow" x="-40%" y="-50%" width="190%" height="220%"><feDropShadow dx="2" dy="9" stdDeviation="7" flood-color="#243ca4" flood-opacity=".16"/></filter>
</defs>
<rect x="23" y="13" width="373" height="203" fill="url(#grid)" opacity=".63"/>
<g transform="translate(28 4)">
 <path d="m10 160 210-114 138 60-201 103" stroke="#93a5ed" stroke-dasharray="4 5"/>
 <g stroke-linejoin="round" filter="url(#shadow)">
 <path d="m33 129 185-86 100 49v19l-181 89-104-52z" fill="#8ca4ff" stroke="#5369dc"/>
 <path d="m33 129 185-86 100 49-181 88z" fill="#dae4ff" stroke="#5369dc"/>
 <path d="m33 138 104 52 181-89" stroke="#f6f8ff"/>
 <path d="m33 112 185-86 100 49-181 89z" fill="#ecf2ff" stroke="#5e76eb"/>
 <path d="m33 96 185-86 100 49-181 88z" fill="white" stroke="#485edb"/>
 </g>
 <g transform="matrix(.98 .485 -1 .48 218 21)">
 <rect width="54" height="6" rx="2" fill="#233aa8"/>
 <path d="M0 16H82M0 23H72M0 30H82" stroke="#96aaf7" stroke-width="3" stroke-linecap="round"/>
 <rect x="-2" y="39" width="86" height="52" rx="4" fill="url(#sky)"/>
 <path d="M5 82 22 63 33 69 45 56 62 66 77 46V85H5Z" fill="#b4c7ff"/>
 <path d="M5 82 22 63 33 69 45 56 62 66 77 46" stroke="#3c55e9" stroke-width="3"/>
 <path d="M0 102H82M0 109H72M0 116H82M0 123H59M0 130H82M0 137H82M0 144H68" stroke="#9cafe7" stroke-width="3" stroke-linecap="round"/>
 <path d="M0 109H58M19 137H80" stroke="#445fe3" stroke-width="5"/>
 </g>
 <g transform="translate(233 123) rotate(-9)" filter="url(#shadow)">
 <path d="m30 27 42 44" stroke="#293a9b" stroke-width="16" stroke-linecap="round"/>
 <path d="m38 35 34 36" stroke="#4962ed" stroke-width="15" stroke-linecap="round"/>
 <path d="m39 31 33 33" stroke="#99afff" stroke-width="4" stroke-linecap="round"/>
 <circle r="47" fill="#3345b9"/><circle cy="-4" r="46" fill="url(#ink)"/>
 <circle cy="-4" r="37" fill="#eef3ff" stroke="#c8d5ff" stroke-width="2"/>
 <path d="m-25 0 16-13 12 15 21-21" stroke="#455deb" stroke-width="4" stroke-linejoin="round"/>
 <g fill="#3344c1" stroke="white" stroke-width="2"><circle cx="-25" r="4"/><circle cx="-9" cy="-13" r="4"/><circle cx="3" cy="2" r="4"/><circle cx="24" cy="-19" r="4"/></g>
 <path d="M-21-22Q-8-36 10-30" stroke="white" stroke-linecap="round" stroke-width="5"/>
 </g>
 <path d="M55 31v22M44 42h22M328 122v14M321 129h14M330 35v14M323 42h14" stroke="#445fe3" stroke-linecap="round" stroke-width="2.5"/>
 <circle cx="23" cy="79" r="4" fill="#97aaff"/><circle cx="344" cy="73" r="4" fill="#5a74f7"/>
</g></svg>"""


def welcome():
    image = base64.b64encode(ILLUSTRATION.encode()).decode("ascii")
    return f"""<div class="pl"><div class="row mast intro">
    <div><div class="eyebrow">Research paper analysis</div>
    <div class="big">Explore a research paper</div>
    <div class="deck">Read a short summary, find the method and results, and check the evidence on the original PDF pages.</div></div>
    <img class="cover" alt="" src="data:image/svg+xml;base64,{image}"></div></div>"""


def heading(paper):
    stats = [("PDF pages", str(len(paper["pages"]))), ("Extracted words", f'{paper["words"]:,}'),
             ("Est. reading time", f'{max(1, math.ceil(paper["words"]/220))} min'),
             ("File size", f'{len(paper["data"])/(1024*1024):.2f} MB')]
    cells = "".join(f'<div class="stat"><div class="k">{k}</div><div class="v">{v}</div></div>'
                    for k, v in stats)
    return f"""<div class="pl"><div class="mast doc">
    <div class="eyebrow">Paper overview</div>
    <div class="doc-title">{escape(paper["title"])}</div>
    <div class="doc-name">{escape(paper["name"])}</div></div>
    <div class="stats">{cells}</div></div>"""


def term_chart(terms):
    peak = max((count for _, count in terms), default=1)
    bars = ""
    for word, count in sorted(terms, key=lambda item: -item[1]):
        bars += (f'<div class="term"><div class="row"><span class="term-name">{escape(word)}</span>'
                 f'<span class="count">{count}</span></div>'
                 f'<div class="track"><div class="ink" style="width:{count*100/peak:.1f}%"></div></div></div>')
    return ('<div class="pl"><div class="card"><div class="card-title">Key terms</div>'
            '<div class="small">Sentences containing each term</div>' +
            (bars or '<div class="small">No clear terms found.</div>') + '</div></div>')


def summary_card(paper, rows):
    selected = sum(len(s.split()) for _, s in rows)
    info = f"{selected:,} words selected from {paper['words']:,} · In reading order"
    markup = ""
    for n, (page, sentence) in enumerate(rows, 1):
        ref = f"PDF page {page}" if page else "Page match uncertain"
        markup += (f'<div class="passage"><div class="num">{n:02d}</div><div>'
                   f'<div class="excerpt">{escape(sentence)}</div><span class="ref">{ref}</span></div></div>')
    return ('<div class="pl"><div class="card"><div class="card-title">Extractive summary</div>'
            f'<div class="small">{info}</div>{markup}</div></div>')


def highlight_card(label, match):
    page, quote = match if match else (None, "No clear passage detected. Check the original document.")
    ref = f"PDF page {page}" if page else ""
    return (f'<div class="pl"><div class="card"><div class="row">'
            f'<div class="card-title">{escape(label)}</div><span class="ref">{ref}</span></div>'
            f'<div class="excerpt">{escape(quote)}</div></div></div>')


def page_text(page, query):
    if not page.strip():
        return '<div class="pl"><div class="help">No selectable text on this page.</div></div>'
    if query:
        parts = re.split(f"({re.escape(query)})", page, flags=re.I)
        body = "".join(f"<mark>{escape(value)}</mark>" if index % 2 else escape(value)
                       for index, value in enumerate(parts))
    else:
        body = escape(page)
    return f'<div class="pl"><div class="card reader">{body}</div></div>'


def page_image(paper, number):
    """Render only the requested page and cap the image dimensions."""
    with pymupdf.open(stream=paper["data"], filetype="pdf") as pdf:
        page = pdf[number-1]
        scale = min(2, 1550 / max(page.rect.width, page.rect.height, 1))
        return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")


def upload_screen(st):
    st.html(welcome())
    uploaded = st.file_uploader("Choose a paper", type=["pdf"], key="pl_upload", max_upload_size=30,
                                help="Select a PDF with readable English text. Up to 30 MB and 150 pages.")
    st.caption("English PDF · Selectable text · 30 MB or less · Maximum 150 pages")
    sample_path = Path(__file__).with_name("Sensor_Study.pdf")
    if uploaded is not None:
        data, name = uploaded.getvalue(), uploaded.name
    elif sample_path.is_file() and st.button("Try the example paper", type="primary"):
        data, name = sample_path.read_bytes(), sample_path.name
    else:
        return
    try:
        with st.spinner("Reading pages and identifying key terms…"):
            st.session_state["pl_paper"] = read_paper(data, name)
    except PaperError as exc:
        st.error(str(exc))
        return
    st.rerun()


def reset_paper(st):
    for key in list(st.session_state.keys()):
        if key.startswith("pl_"):
            del st.session_state[key]


def open_source(st, page):
    st.session_state["pl_nav"] = "Source"
    st.session_state["pl_page"] = page
    st.session_state["pl_search"] = ""


def set_length(st):
    st.session_state["pl_choice"] = st.session_state.get("pl_length") or 5


def summary_view(st, paper):
    left, right = st.columns([2.12, 1], gap="medium")
    with left:
        lengths = [3, 5, 8]
        previous = st.session_state.get("pl_choice", 5)
        length = st.radio("Summary length", lengths, index=lengths.index(previous),
                          format_func=lambda n: f"{n} sentences", horizontal=True,
                          key="pl_length", on_change=set_length, args=(st,))
        with st.spinner("Ranking sentences…"):
            rows = summary_rows(paper, length)
        if rows:
            st.html(summary_card(paper, rows))
            if len(rows) < length:
                st.caption("Fewer distinct sentences were available than the requested length.")
            sources = sorted({p for p, _ in rows if p})
            if sources:
                with st.expander("Check a summary page"):
                    selected = st.selectbox("Referenced PDF pages", sources, format_func=lambda p: f"Page {p}")
                    st.button("View selected page", on_click=open_source, args=(st, selected))
        else:
            st.info("No complete sentences found. Try the Source view to check extraction.")
    with right:
        st.html(term_chart(paper["terms"]))
        with st.expander("How the analysis works"):
            st.write("TF-IDF gives each sentence a vector of weighted terms. Cosine similarity links related sentences. TextRank scores their importance in the graph.")
            st.write("A cleanup step filters table rows and numbered subheadings. Section and result cues adjust the scores. When all high-ranked passages start late in the paper, the summary can include an earlier objective and method for context. The program reduces repetition and restores reading order. For long documents it ranks up to 700 evenly spaced candidates.")
            st.write("The system selects key terms using TF-IDF and gives extra weight to recurring two-word phrases. The chart orders them by sentence count. Estimated reading time assumes 220 words per minute.")


def highlight_view(st, paper):
    st.caption("These are selected passages. Check the cited pages before using them in your own work.")
    labels = ["Research objective", "Methodology", "Results", "Conclusion"]
    for pair in (labels[:2], labels[2:]):
        columns = st.columns(2, gap="medium")
        for col, label in zip(columns, pair):
            match = paper["highlights"].get(label)
            with col:
                st.html(highlight_card(label, match))
                if match:
                    st.button(f"Open page {match[0]}", key="pl_link_" + label,
                              on_click=open_source, args=(st, match[0]))
    with st.expander("What if a section is missing?"):
        st.write("The system looks for English headings and common sentence patterns. If none match a category, it leaves that category unfilled. Tables, two-column PDFs and scans may need a manual check.")


def source_view(st, paper):
    pages = paper["pages"]
    query = st.text_input("Search the extracted text", key="pl_search", max_chars=120,
                          placeholder="Try a word or a short phrase").strip()
    choices = [i for i, part in enumerate(pages, 1) if query.casefold() in clean(part).casefold()]
    if not choices:
        st.info("No matching page. Shorten your search or check the PDF image.")
        return
    if st.session_state.get("pl_page") not in choices:
        st.session_state["pl_page"] = choices[0]
    number = st.selectbox("PDF page", choices, key="pl_page", format_func=lambda n: f"Page {n}")
    if query:
        st.caption(f"{len(choices)} of {len(pages)} pages contain this search.")
    left, right = st.columns([1, 1], gap="medium")
    with left:
        st.caption("Original PDF page")
        try:
            image = page_image(paper, number)
        except Exception:
            st.warning("This page could not be rendered. Check the original PDF.")
        else:
            st.image(image, width="stretch")
    with right:
        st.caption("Extracted text")
        page = pages[number-1]
        st.html(page_text(clean(page) if query else page, query))


def export_view(st, paper):
    rows = summary_rows(paper, st.session_state.get("pl_choice", 5))
    st.subheader("Save your analysis")
    st.caption(f"Your current summary has {len(rows)} sentences. Full reports also include key terms, research highlights and source references.")
    a, b, c = st.columns(3)
    with a:
        try:
            if "pdf" not in paper:
                paper["pdf"] = {}
            n = st.session_state.get("pl_choice", 5)
            if n not in paper["pdf"]:
                paper["pdf"][n] = pdf_report(paper, rows)
        except Exception:
            st.warning("PDF export is unavailable for this document. Use the text report.")
        else:
            st.download_button("Full report · PDF", paper["pdf"][n], file_name="PaperLens_Report.pdf",
                               mime="application/pdf", type="primary", width="stretch")
    with b:
        st.download_button("Full report · TXT", text_report(paper, rows),
                           file_name="PaperLens_analysis.txt", mime="text/plain", width="stretch")
    with c:
        if rows:
            st.download_button("Summary · TXT", "\n\n".join(s for _, s in rows),
                               file_name="summary.txt", mime="text/plain", width="stretch")
    st.caption("The reports contain selected excerpts. Read and cite the original paper for academic use.")


def main():
    import streamlit as st
    st.set_page_config(page_title="PaperLens · Research workspace v3.1", page_icon="📚",
                       layout="wide", initial_sidebar_state="collapsed")
    st.html(STYLE)
    paper = st.session_state.get("pl_paper")
    if paper is None:
        st.html(MARK)
        upload_screen(st)
        return
    left, right = st.columns([5, 1])
    with left:
        st.html(MARK)
    with right:
        st.button("New paper", on_click=reset_paper, args=(st,), width="stretch")
    st.html(heading(paper))
    st.caption(f"Extracted word count: {paper['words']:,} (layout-aware); standard PDF extraction: {paper['raw_words']:,}. Counts can differ due to layout and tokenization.")
    if paper["blank"]:
        st.warning("No selectable text on PDF page(s) " + ", ".join(map(str, paper["blank"])) + ". These pages may need OCR.")
    routes = {"Summary": summary_view, "Highlights": highlight_view,
              "Source": source_view, "Export": export_view}
    if "pl_nav" not in st.session_state:
        st.session_state["pl_nav"] = "Summary"
    view = st.segmented_control("Workspace", list(routes),
                                label_visibility="collapsed", key="pl_nav")
    routes[view or "Summary"](st, paper)


if __name__ == "__main__":
    main()
