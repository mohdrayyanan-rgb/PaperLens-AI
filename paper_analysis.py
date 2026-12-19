"""PaperLens, step 10. Keyword extraction and page-linked research highlights.

Call show_analysis(uploaded_file, summary) from the bottom of app.py.
The analysis uses scikit-learn, Python and PyMuPDF, all on the local computer.
"""
import re
import unicodedata
from collections import Counter

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer


# Map common section headings to the labels displayed in the app.
HEADINGS = {
    "Abstract": r"abstract|summary",
    "Introduction": r"introduction|motivation",
    "Research objective": r"(?:research )?(?:objectives?|aims?|questions?)|problem statement",
    "Methodology": r"methods?|methodology|materials and methods|proposed (?:method|model|approach|system)|"
                   r"(?:model|network) architecture|experimental (?:setup|design)|approach|research design",
    "Results": r"(?:experimental )?results(?: and discussion)?|findings|main findings|evaluation results",
    "Conclusion": r"conclusions?(?: and future work)?|concluding remarks|summary and conclusions?",
    "Other": r"limitations?|future work|discussion|background|related work|literature review|"
             r"evaluation(?: metrics)?|experiments?|training|data(?:set)?s?|reproducibility",
    "End": r"references|bibliography|works cited|acknowledg[e]?ments?|appendix(?: [a-z])?",
}

# A sentence can be a useful candidate even without a familiar heading.
CUES = {
    "Research objective": r"\b(?:our (?:main )?(?:aim|objective|goal)|the (?:aim|objective|goal) of|"
                          r"we (?:aim|propose|present|introduce|investigate|address|examine|seek)|"
                          r"(?:study|work|paper) (?:aims|presents|proposes|examines|investigates))\b",
    "Methodology": r"\b(?:we (?:use[d]?|train(?:ed)?|appl(?:y|ied)|construct(?:ed)?|implement(?:ed)?|"
                   r"collect(?:ed)?|design(?:ed)?|evaluate[d]?|compare[d]?)|consists? of|"
                   r"architecture (?:uses|using)|(?:model|approach) (?:uses|combines|employs))\b",
    "Results": r"\b(?:achiev\w*|improv\w*|increas\w*|decreas\w*|outperform\w*|reduc\w*|"
               r"surpass\w*|reached|observed|we found|results (?:show|indicate|suggest)\w*)\b",
    "Conclusion": r"\b(?:we (?:conclude|have (?:shown|demonstrated|presented))|in conclusion|"
                  r"these (?:findings|results) (?:demonstrate|indicate|suggest|show)|"
                  r"(?:our|this) (?:study|work) (?:demonstrates|shows))\b",
}


def _heading(line):
    title = re.sub(r"^(?:\d+(?:\.\d+)*|[IVX]+)[.)]?\s+", "", line).rstrip(".:")
    if len(title) <= 65:
        for label, pattern in HEADINGS.items():
            if re.fullmatch(pattern, title, re.I):
                return label
    return None


def _collect(pages):
    """Keep the physical PDF page number and section for every sentence."""
    # A line repeated near the top or bottom often belongs to the publisher.
    def fingerprint(line):
        return re.sub(r"\d+", "#", line.lower())

    prepared, repeats = [], Counter()
    for raw in pages:
        text = unicodedata.normalize("NFKC", raw).replace("\r", "").replace("\u00ad", "")
        text = re.sub(r"(?<=[a-z])-[ \t]*\n[ \t]*(?=[a-z])", "", text)
        page_lines = [" ".join(s.split()) for s in text.splitlines() if s.strip()]
        prepared.append(page_lines)
        edges = page_lines[:2] + page_lines[-2:]
        repeats.update({fingerprint(s) for s in edges if len(s) <= 120})

    lines = []
    for page_no, page_lines in enumerate(prepared, 1):
        for index, line in enumerate(page_lines):
            edge = index < 2 or index >= len(page_lines) - 2
            if edge and len(page_lines) >= 6 and not _heading(line):
                if repeats[fingerprint(line)] >= max(2, len(prepared) / 2):
                    continue
            if re.fullmatch(r"(?:page )?\d+", line, re.I):
                continue
            inline = re.match(r"^abstract\s*[:—–.-]\s*(.+)", line, re.I)
            if inline:
                lines.append((page_no, "Abstract"))
                line = inline[1]
            lines.append((page_no, line))

    # Remove the cover, authors and publication notices before the abstract.
    start = next((i for i, (p, s) in enumerate(lines)
                  if p <= 3 and _heading(s) == "Abstract"), 0)
    blocks, section = [], "Other"
    for page, line in lines[start:]:
        heading = _heading(line)
        if heading == "End":
            break
        if heading:
            section = heading
            continue
        if re.match(r"^(?:arxiv:|doi:|https?://|keywords?\s*[:—]|index terms\s*[:—])", line, re.I):
            continue
        if not blocks or blocks[-1][:2] != (page, section):
            blocks.append((page, section, []))
        blocks[-1][2].append(line)

    records = []
    for page, section, block in blocks:
        text = " ".join(block)
        text = re.sub(r"\b(?:e\.g|i\.e|figs?|eqs?|dr|prof|vs|et al)\.",
                      lambda match: match[0].replace(".", "\x01"), text, flags=re.I)
        for sentence in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"“(\[])', text):
            sentence = sentence.replace("\x01", ".").strip()
            if not 5 <= len(sentence.split()) <= 85 or len(sentence) > 850:
                continue
            if sentence[-1] not in '.!?"]”' or "@" in sentence:
                continue
            if re.match(r"^(?:fig(?:ure)?\.?|table)\s+\d+", sentence, re.I):
                continue
            if sum(c.isalpha() for c in sentence) < 0.5 * len(sentence):
                continue
            records.append((page, section, sentence))
    return records


# Include only real adjacent pairs. Never create a phrase across punctuation.
IGNORE = ENGLISH_STOP_WORDS.union("""
    paper study research proposed propose work approach section results result introduction
    show shows shown using use used uses present presents presented example examples
    et al fig figure table based different respectively following similar however
    obtained new number given also high large small respectively authors
""".split())


def _terms(sentence):
    for fragment in re.split(r"[^a-zA-Z0-9\- ]+", sentence.lower()):
        previous = None
        for word in fragment.split():
            if word in IGNORE or not re.fullmatch(r"[a-z][a-z0-9-]{1,30}", word):
                previous = None
                continue
            yield word
            if previous and previous != word:
                yield previous + " " + word
            previous = word


def _keywords(rows, limit=8):
    """Treat each sentence as a small document. Rank terms by total TF-IDF."""
    vectorizer = TfidfVectorizer(analyzer=_terms, sublinear_tf=True, norm="l2")
    try:
        matrix = vectorizer.fit_transform([r[2] for r in rows])
    except ValueError:
        return []
    terms = vectorizer.get_feature_names_out()
    scores = matrix.sum(axis=0).A1
    occurrences = matrix.getnnz(axis=0)
    # Repeated phrases such as 'machine translation' are often more useful
    # than single words. Use sentence counts to filter one-off terms.
    candidates = []
    for term, score, count in zip(terms, scores, occurrences):
        if len(rows) >= 10 and count < 2:
            continue
        bonus = 2.2 if " " in term and count >= 2 else 1.0
        candidates.append((float(score) * bonus, str(term), int(count)))
    chosen = []
    for _, term, count in sorted(candidates, reverse=True):
        if any(term in old.split() or old in term.split() for old, _ in chosen):
            continue
        if any(term.rstrip("s") == old.rstrip("s") for old, _ in chosen):
            continue
        chosen.append((term, count))
        if len(chosen) == limit:
            break
    return chosen


def analyze_pages(pages):
    """Select one source sentence for each category when there is evidence."""
    rows = _collect(pages)
    keywords = _keywords(rows)
    picks, used = {}, set()
    for label, pattern in CUES.items():
        candidates = []
        for i, (page, section, sentence) in enumerate(rows):
            if sentence.casefold() in used:
                continue
            clue = bool(re.search(pattern, sentence, re.I))
            if section != label and not clue:
                continue
            if section in CUES and section != label:
                continue
            # Score evidence only. The number is a ranking aid, not confidence.
            score = 4 * (section == label) + 2 * clue
            if label == "Research objective" and section in ("Abstract", "Introduction"):
                score += 1
            if label == "Results" and re.search(r"\d", sentence):
                score += 1.5
            if label == "Conclusion" and re.search(r"future work|we plan|next step", sentence, re.I):
                score -= 2
            score += 0.12 * sum(term in sentence.lower() for term, _ in keywords)
            score += 0.5 if 10 <= len(sentence.split()) <= 45 else 0
            candidates.append((score, -i))
        if candidates:
            _, negative_index = max(candidates)
            page, section, sentence = rows[-negative_index]
            picks[label] = (page, sentence)
            used.add(sentence.casefold())
    return keywords, picks


def show_analysis(uploaded_file, summary=""):
    """Display independent research highlights below the existing summary."""
    import pymupdf
    import streamlit as st

    # app.py currently joins the pages into one string. Read page boundaries
    # from the same in-memory PDF so the original upload code can stay intact.
    with pymupdf.open(stream=uploaded_file.getvalue(), filetype="pdf") as doc:
        pages = [page.get_text("text", sort=True) for page in doc]
    keywords, picks = analyze_pages(pages)
    st.divider()
    st.subheader("Key terms")
    if keywords:
        st.markdown("  ".join(f"\u0060{term}\u0060" for term, _ in keywords))
        with st.expander("How often did these terms appear?"):
            st.table([{"Term": term, "Sentences containing it": count}
                      for term, count in keywords])
    else:
        st.info("No clear key terms were detected.")

    st.subheader("Research highlights")
    st.caption("Selected from the paper using headings and wording. Verify each passage on the cited PDF page.")
    report = [uploaded_file.name, "Summary", summary or "Summary unavailable.",
              "Key terms", ", ".join(t for t, _ in keywords) or "No terms found."]
    for label in CUES:
        if label in picks:
            page, sentence = picks[label]
            title = f"{label} · PDF page {page}"
            st.markdown(f"**{title}**")
            st.text(sentence)
            with st.expander(f"Check {label.lower()} on page {page}"):
                st.text_area(f"Extracted page for {label.lower()}", pages[page-1],
                             height=210, disabled=True)
            report.extend([title, sentence])
        else:
            message = "No clear passage detected."
            st.markdown(f"**{label}**")
            st.caption(message)
            report.extend([label, message])

    st.download_button("Download full analysis", "\n\n".join(report),
                       file_name="PaperLens_analysis.txt", mime="text/plain")
