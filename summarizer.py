"""PaperLens | Step 9: extractive summaries of English research papers.

Open this file in VS Code to follow the steps. The entry point is
summarize(text, n=5). It accepts the full PDF text produced by app.py.
Dependencies: NumPy and scikit-learn. No downloads or API calls at runtime.
"""

import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _sentences(text):
    """Clean PDF line breaks and retain complete sentences in reading order."""
    text = unicodedata.normalize("NFKC", text).replace("\r", "").replace("\u00ad", "")
    # A standalone heading or an inline 'Abstract:' often follows the authors.
    abstract = re.search(
        r"(?im)^[ \t]*abstract\b[ \t]*(?:[:.—–-]+[ \t]*|$)", text[:12000]
    )
    if abstract:
        text = text[abstract.end():]

    # End at the bibliography heading, not at the word 'references' in prose.
    text = re.split(
        r"(?im)^[ \t]*(?:(?:\d+|[ivx]+)[.)]?\s+)?"
        r"(?:references|bibliography|works cited|acknowledg[e]?ments?)[.:]?[ \t]*$",
        text, maxsplit=1
    )[0]
    text = re.sub(r"(?<=[a-z])-\s*\n[ \t]*(?=[a-z])", "", text)

    # Mark the broad section for each candidate. This also removes headings.
    section = "abstract" if abstract else "body"
    sections = []
    for line in text.splitlines():
        line = " ".join(line.split())
        if not line or re.fullmatch(r"(?:Page )?\d+", line, re.I):
            continue
        if re.match(r"^(?:arxiv:|doi:|https?://|keywords?\s*[:—]|index terms\s*[:—])", line, re.I):
            continue
        title = re.sub(r"^(?:\d+(?:\.\d+)*|[IVX]+)[.)]?\s+", "", line)
        if re.fullmatch(
            r"introduction|background|related work|methods?|methodology|materials and methods|"
            r"model architecture|approach|training|experiments?|evaluation|results|"
            r"results and discussion|discussion|limitations|conclusions?|future work",
            title, re.I
        ):
            section = title.lower()
            continue
        if not sections or sections[-1][0] != section:
            sections.append((section, []))
        sections[-1][1].append(line)

    rows = []
    seen = set()
    for section, lines in sections:
        paragraph = " ".join(lines)
        # Protect common abbreviations before splitting on punctuation.
        paragraph = re.sub(
            r"\b(?:e\.g|i\.e|figs?|eqs?|dr|prof|vs|et al)\.",
            lambda m: m.group().replace(".", "\x01"), paragraph, flags=re.I
        )
        for sentence in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9“"(\[])', paragraph):
            sentence = sentence.replace("\x01", ".").strip()
            if not 6 <= len(sentence.split()) <= 80:
                continue
            if sentence[-1] not in '.!?"]”' or len(sentence) > 850:
                continue
            if re.match(r"^(?:fig(?:ure)?\.?|table)\s+\d+", sentence, re.I):
                continue
            if sentence.count("@") or sum(c.isalpha() for c in sentence) < .48 * len(sentence):
                continue
            key = sentence.casefold()
            if key not in seen:
                rows.append((section, sentence))
                seen.add(key)
    return rows


def _textrank(similarity):
    """Run weighted PageRank on the sentence graph, with damping of 0.85."""
    size = len(similarity)
    weights = similarity.copy()
    np.fill_diagonal(weights, 0)  # a sentence cannot vote for itself
    weights[weights.sum(axis=1) == 0] = 1  # isolated sentences vote uniformly
    transition = weights / weights.sum(axis=1, keepdims=True)
    rank = np.full(size, 1 / size)
    for _ in range(100):
        updated = 0.15 / size + 0.85 * (rank @ transition)
        if np.abs(updated - rank).sum() < 1e-6:
            return updated
        rank = updated
    return rank


def summarize(text, n=5):
    """Return up to n important source sentences, or an empty string."""
    # 1. Preprocess the full paper. Cap the matrix size on a student laptop.
    rows = _sentences(text)
    if not rows or n <= 0:
        return ""
    if len(rows) > 700:
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, 700, dtype=int)]
    sentences = [s for section, s in rows]

    # 2. TF-IDF turns each sentence into a vector of weighted terms.
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    try:
        vectors = vectorizer.fit_transform(sentences)
    except ValueError:  # no vocabulary left after removing stop words
        return ""

    # 3. Similarity is the weight of the link between two sentences.
    similarity = cosine_similarity(vectors)
    ranks = _textrank(similarity)
    importance = ranks / ranks.max()

    # 4. Give extra weight to common research sections and measured changes.
    for i, (section, sentence) in enumerate(rows):
        if section in {"abstract", "conclusion", "conclusions", "results", "results and discussion"}:
            importance[i] += 0.23
        if re.search(r"\b(?:we (?:propose|present|introduce|found|show)|outperform\w*|achieve\w*|improv\w*|increas\w*|reduc\w*)\b", sentence, re.I):
            importance[i] += 0.15
        if re.search(r"\d(?:\.\d+)?\s*(?:%|percent\b|points?\b)", sentence, re.I):
            importance[i] += 0.12

    # 5. Prefer different ideas. Skip near-duplicates of chosen sentences.
    chosen = []
    overlap = np.zeros(len(rows))
    for _ in range(min(int(n), len(rows))):
        score = importance - 0.42 * overlap
        score[overlap >= 0.80] = -np.inf
        score[chosen] = -np.inf
        best = int(np.argmax(score))
        if not np.isfinite(score[best]):
            break
        chosen.append(best)
        overlap = np.maximum(overlap, similarity[best])

    # 6. Restore reading order so the result is easier to follow.
    return "\n\n".join(sentences[i] for i in sorted(chosen))
