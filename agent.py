#!/usr/bin/env python3
"""
Corpus-building agent for KG-RAG on Kerala traditional performing arts.

Pipeline (LangGraph):
  discover -> ingest -> quality_gate -> chunk -> extract_triples -> finalize

Inputs
  urls.txt          one source per line:  URL | license_status | publisher   (last two optional)
  raw_downloads/    local .pdf / .docx / .txt / .md files

Outputs
  corpus_d1/DOC_XXXX.json          full document + provenance
  corpus_d1/_provenance_manifest.json
  chunks/DOC_XXXX_chunks.json      300-600 word chunks with page info
  chunks/all_chunks.jsonl          every chunk, ready for embedding + FAISS
  kg_candidates/DOC_XXXX.jsonl     candidate triples (status = pending)

Human-in-the-loop points
  1. Edit license_status in the manifest (unverified -> open / permitted / restricted).
  2. Run `python agent.py review` to approve / reject candidate triples.
  3. Run `python agent.py export` to write approved triples for Neo4j.

Usage
  python agent.py run [--no-llm] [--max-chunks-per-doc N]
  python agent.py review
  python agent.py export
  python agent.py reset
"""
import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import sys
import time
from datetime import date
from pathlib import Path
from typing import List, Literal, Optional, TypedDict, get_args
from urllib import robotparser
from urllib.parse import unquote, urlparse

from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
import requests

load_dotenv()

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
ROOT = Path(".")
RAW_DIR = ROOT / "raw_downloads"
CORPUS_DIR = ROOT / "corpus_d1"
CHUNK_DIR = ROOT / "chunks"
KG_DIR = ROOT / "kg_candidates"
URLS_FILE = ROOT / "urls.txt"
MANIFEST = CORPUS_DIR / "_provenance_manifest.json"

MIN_WORDS_DOC = 150        # documents shorter than this are rejected
CHUNK_MIN, CHUNK_MAX = 300, 600
CRAWL_DELAY_S = 2.0        # polite crawling
USER_AGENT = "KeralaArtsSRP/1.0 (Academic Research; non-commercial)"
SAFETY_MIN_RATIO = 0.25
SAFETY_MIN_WORDS = 120

STOP_HEADINGS = {
    "see also", "references", "external links", "further reading",
    "notes", "bibliography", "sources",
}

# Per-domain DOM extraction rules (optional "content_selector" and "remove_selectors").
SITE_RULES = {
    "ich.unesco.org": {
        "content_selector": [".section-content .element-item", "main#main", "main"],
        "remove_selectors": [
            ".element-dive", ".element_videos_container", "#diaporama",
            "#slideshow", ".module", ".element-country", "#sideBare_right",
            ".countries", ".country-list", ".sub-menu-countries",
        ],
    },
    "keralatourism.org": {
        "content_selector": ["section", ".chakra-container", "main", "article"],
        "remove_selectors": [
            "#ebrochures", "#other-performing-artforms", "#other-artforms",
            "#photo-gallery", ".app__main-navigation", ".quicklink-wrap",
            ".progress-wrap", ".placeholder",
        ],
    },
    "sahapedia.org": {
        "content_selector": [".node__content", "article", "main", ".field-name-body"],
        "remove_selectors": [".author-bio", ".related-articles"],
    },
}

for d in (RAW_DIR, CORPUS_DIR, CHUNK_DIR, KG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Ontology (from the proposal, Table 4) and Pydantic schemas
# --------------------------------------------------------------------------- #
EntityType = Literal[
    "ArtForm", "Artist", "Guru", "Institution", "Place", "Instrument",
    "Costume", "Story", "Event", "HistoricalPeriod",
]
Relation = Literal[
    "ORIGINATED_IN", "PERFORMED_IN", "PRACTICED_BY", "ASSOCIATED_WITH",
    "TRAINED_BY", "AFFILIATED_WITH", "USES_INSTRUMENT", "USES_COSTUME",
    "HAS_CHARACTER", "PART_OF", "BELONGS_TO_PERIOD",
]


class Triple(BaseModel):
    head: str = Field(description="Canonical name of the subject entity")
    head_type: EntityType
    relation: Relation
    tail: str = Field(description="Canonical name of the object entity")
    tail_type: EntityType
    evidence_span: str = Field(
        description="Exact sentence or phrase copied verbatim from the text that supports this triple"
    )
    confidence: float = Field(ge=0.0, le=1.0)


class TripleList(BaseModel):
    triples: List[Triple]


# --------------------------------------------------------------------------- #
# Manifest helpers
# --------------------------------------------------------------------------- #
def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"documents": {}}


def save_manifest(m: dict) -> None:
    MANIFEST.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")


def next_doc_id(manifest: dict) -> str:
    nums = [int(k.split("_")[1]) for k in manifest["documents"] if k.startswith("DOC_")]
    return f"DOC_{(max(nums) + 1 if nums else 1):04d}"


def text_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def word_count(text: str) -> int:
    return len(text.split())


# --------------------------------------------------------------------------- #
# Text cleaning and parsing
# --------------------------------------------------------------------------- #
_MOJIBAKE_RE = re.compile(r"(?:[ÃÂâ][\x80-\xff€‚ƒ„…†‡ˆ‰Š‹ŒŽ‘’“”•–—˜™š›œžŸ]+)+")


def fix_mojibake(text: str) -> str:
    """Repair common UTF-8-as-Latin-1/CP1252 mojibake without altering valid Unicode."""
    def _repair(m: re.Match) -> str:
        chunk = m.group(0)
        for enc in ("cp1252", "latin-1"):
            try:
                return chunk.encode(enc).decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
        return chunk

    return _MOJIBAKE_RE.sub(_repair, text).replace("\u00a0", " ")


def clean_markdown(md: str) -> str:
    # Strip zero-width space and BOM; normalize NBSP. Preserve ZWNJ (\u200c) and ZWJ (\u200d) for Malayalam.
    md = md.replace("\u200b", "").replace("\ufeff", "").replace("\u00a0", " ")
    md = fix_mojibake(md)
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)               # images
    md = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", md)           # links -> text
    md = re.sub(r"https?://\S+", "", md)                       # bare URLs
    md = re.sub(r"\[\[\d+\]\]\(?", "", md)                     # broken [[1]]( artifacts
    md = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", md)             # [1], [1, 2] citations
    md = re.sub(r"\[(?:citation needed|edit)\]", "", md, flags=re.IGNORECASE)
    md = re.sub(r"\[\]\s*\([^)]*\)", "", md)                   # []() and []( "...")
    md = re.sub(r"\[\]\(", "", md)                             # broken [](
    md = re.sub(r"\[\]", "", md)                               # empty []

    keep = []
    for line in md.splitlines():
        s = re.sub(r" {2,}", " ", line).strip()
        if not s:
            keep.append("")
            continue
        if s.startswith("#"):
            heading_title = re.sub(r"^#{1,6}\s*", "", s).strip().rstrip(":").lower()
            if heading_title in STOP_HEADINGS:
                break
            keep.append(s)
        elif word_count(s) >= 4:                               # drop menu-like fragments
            keep.append(s)
    out = "\n".join(line.rstrip() for line in keep)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_LEAF_BLOCK_TAGS = {"p", "li", "blockquote", "td", "th"}
_ALL_BLOCK_TAGS = _HEADING_TAGS | _LEAF_BLOCK_TAGS

_GENERIC_REMOVE_TAGS = (
    "nav", "header", "footer", "aside", "script", "style",
    "noscript", "form", "button", "iframe", "svg", "img",
    "figure", "figcaption",
)
_GENERIC_REMOVE_SELECTORS = (
    '[role="navigation"]', '[role="banner"]', '[role="contentinfo"]',
    ".menu", ".sidebar", ".footer", ".breadcrumb", ".cookie",
    ".caption", ".image-caption",
)
_WIKI_REMOVE_SELECTORS = (
    ".navbox", ".vertical-navbox", ".infobox", ".mw-editsection",
    ".reference", ".reflist", ".references", ".sistersitebox",
    ".metadata", ".ambox", ".mbox-small", ".stub",
    "#catlinks", ".printfooter", ".toc", "#toc",
    "sup.reference", "figure", ".thumb",
    "script", "style", "noscript", "img", "svg", "button",
)


def _unwrap_links_and_drop_media(root: Tag) -> None:
    for img in root.find_all("img"):
        img.decompose()
    for a in root.find_all("a"):
        if not a.get_text(strip=True):
            a.decompose()
        else:
            a.unwrap()


def _inline_text(el: Tag) -> str:
    for br in el.find_all("br"):
        br.replace_with(" ")
    return re.sub(r"\s+", " ", el.get_text()).strip()


def _has_block_descendant(el: Tag) -> bool:
    return el.find(list(_ALL_BLOCK_TAGS)) is not None


def dom_to_text(root: Tag) -> str:
    """Convert a cleaned BeautifulSoup subtree to structured plain text/headings."""
    blocks: List[str] = []

    def _flush_inline(buf: List[str]) -> None:
        if buf:
            txt = re.sub(r"\s+", " ", "".join(buf)).strip()
            if txt:
                blocks.append(txt)
            buf.clear()

    def _walk(node) -> None:
        if isinstance(node, Comment):
            return
        if isinstance(node, NavigableString):
            return
        if not isinstance(node, Tag):
            return

        name = (node.name or "").lower()
        if name in _HEADING_TAGS:
            lvl = int(name[1])
            txt = _inline_text(node)
            if txt:
                blocks.append(f"{'#' * lvl} {txt}")
            return

        if name in _LEAF_BLOCK_TAGS and not _has_block_descendant(node):
            txt = _inline_text(node)
            if txt:
                blocks.append(txt)
            return

        if not _has_block_descendant(node):
            txt = _inline_text(node)
            if txt:
                blocks.append(txt)
            return

        inline_buf: List[str] = []
        for child in node.children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                inline_buf.append(str(child))
            elif isinstance(child, Tag):
                cname = (child.name or "").lower()
                if cname in _ALL_BLOCK_TAGS or _has_block_descendant(child):
                    _flush_inline(inline_buf)
                    _walk(child)
                else:
                    inline_buf.append(child.get_text())
        _flush_inline(inline_buf)

    _walk(root)
    return "\n\n".join(blocks)


def _site_rule_for(url: str) -> dict:
    host = urlparse(url).netloc.lower().split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    if host in SITE_RULES:
        return SITE_RULES[host]
    for domain, rule in SITE_RULES.items():
        if host.endswith(f".{domain}"):
            return rule
    return {}


def extract_wikipedia_dom(html: str) -> str:
    """Fallback DOM extractor for Wikipedia HTML pages."""
    soup = BeautifulSoup(html, "html.parser")
    root = (
        soup.select_one("#mw-content-text .mw-parser-output")
        or soup.select_one("#mw-content-text")
        or soup.body
        or soup
    )
    for sel in _WIKI_REMOVE_SELECTORS:
        for el in root.select(sel):
            el.decompose()
    _unwrap_links_and_drop_media(root)
    return clean_markdown(dom_to_text(root))


def extract_generic_dom(html: str, url: str = "") -> str:
    """DOM extractor for non-Wikipedia web pages using generic and SITE_RULES selectors."""
    soup = BeautifulSoup(html, "html.parser")
    for tag_name in _GENERIC_REMOVE_TAGS:
        for el in soup.find_all(tag_name):
            el.decompose()
    for sel in _GENERIC_REMOVE_SELECTORS:
        for el in soup.select(sel):
            el.decompose()

    rule = _site_rule_for(url) if url else {}
    for sel in rule.get("remove_selectors", []):
        for el in soup.select(sel):
            el.decompose()

    container = None
    for sel in rule.get("content_selector", []):
        matches = soup.select(sel)
        if matches:
            best = max(matches, key=lambda m: word_count(m.get_text(" ", strip=True)))
            if best.get_text(strip=True):
                container = best
                break

    if container is None:
        main_el = soup.find("main")
        if main_el and main_el.get_text(strip=True):
            container = main_el
        else:
            articles = [a for a in soup.find_all("article") if a.get_text(strip=True)]
            if articles:
                container = max(articles, key=lambda a: word_count(a.get_text(" ", strip=True)))
            else:
                container = soup.body or soup

    _unwrap_links_and_drop_media(container)
    return clean_markdown(dom_to_text(container))


def _wiki_headings_to_md(text: str) -> str:
    def _repl(m: re.Match) -> str:
        level = min(len(m.group(1)), 6)
        return f"{'#' * level} {m.group(2).strip()}"
    return re.sub(r"^(={2,6})\s*(.+?)\s*\1\s*$", _repl, text, flags=re.MULTILINE)


def _is_wikipedia_url(url: str) -> bool:
    host = urlparse(url).netloc.lower().split(":")[0]
    return host.endswith(".wikipedia.org") or host == "wikipedia.org"


def fetch_wikipedia(url: str) -> Optional[dict]:
    """Fetch plain-text article via MediaWiki API for en.wikipedia.org; return None to fall back."""
    p = urlparse(url)
    host = p.netloc.lower().split(":")[0]
    if not host.endswith(".wikipedia.org"):
        return None
    lang = host.split(".")[0]
    if lang != "en" or not p.path.startswith("/wiki/"):
        return None
    title_slug = unquote(p.path[len("/wiki/"):].split("#")[0]).strip()
    if not title_slug or title_slug.startswith("Special:"):
        return None
    try:
        resp = requests.get(
            f"https://{lang}.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "prop": "extracts",
                "explaintext": "1",
                "exsectionformat": "wiki",
                "redirects": "1",
                "titles": title_slug,
                "format": "json",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=10,
        )
        if resp.status_code != 200:
            return None
        pages = resp.json().get("query", {}).get("pages", {})
        for page in pages.values():
            if "missing" in page:
                return None
            raw_extract = page.get("extract") or ""
            if not raw_extract.strip():
                return None
            cleaned = clean_markdown(_wiki_headings_to_md(raw_extract))
            raw_wc = word_count(raw_extract)
            ratio = round(word_count(cleaned) / raw_wc, 4) if raw_wc else 0.0
            return {
                "title": (page.get("title") or title_slug.replace("_", " ")).strip(),
                "text": cleaned,
                "extraction_method": "wikipedia_api",
                "kept_ratio": ratio,
            }
    except Exception:
        return None
    return None


def process_crawled_page(url: str, html: str, raw_md: str = "", fit_md: str = "") -> tuple[str, str, float]:
    """Extract main text from crawled HTML with safety-net fallback to fit_markdown/raw."""
    is_wiki = _is_wikipedia_url(url)
    raw_wc = word_count(raw_md) if raw_md else word_count(BeautifulSoup(html, "html.parser").get_text(" ", strip=True))
    dom_text = extract_wikipedia_dom(html) if is_wiki else extract_generic_dom(html, url)
    dom_wc = word_count(dom_text)
    ratio = (dom_wc / raw_wc) if raw_wc > 0 else 0.0

    if is_wiki:
        return dom_text, "dom_main", round(ratio, 4)

    has_site_rule = bool(_site_rule_for(url))
    if has_site_rule or dom_wc >= 150:
        should_fallback = dom_wc < 100
    else:
        should_fallback = (ratio < SAFETY_MIN_RATIO) or (dom_wc < SAFETY_MIN_WORDS)

    if should_fallback:
        print(f"[ingest] WARNING: low kept ratio for {url} (ratio={ratio:.2f}, {dom_wc}/{raw_wc} words); falling back")
        clean_fit = clean_markdown(fit_md) if fit_md else ""
        if clean_fit and word_count(clean_fit) >= SAFETY_MIN_WORDS:
            fit_ratio = round(word_count(clean_fit) / raw_wc, 4) if raw_wc else 0.0
            return clean_fit, "fit_markdown", fit_ratio
        clean_raw = clean_markdown(raw_md) if raw_md else dom_text
        raw_ratio = round(word_count(clean_raw) / raw_wc, 4) if raw_wc else 0.0
        return clean_raw, "raw", raw_ratio

    return dom_text, "dom_main", round(ratio, 4)


def parse_pdf(path: Path) -> tuple[str, str]:
    import pymupdf4llm
    pages = pymupdf4llm.to_markdown(str(path), page_chunks=True)
    parts = [f"[Page {i + 1}]\n{p.get('text', '')}" for i, p in enumerate(pages)]
    text = clean_markdown("\n\n".join(parts))
    return path.stem.replace("_", " "), text


def parse_docx(path: Path) -> tuple[str, str]:
    import docx
    d = docx.Document(str(path))
    paras = [p.text.strip() for p in d.paragraphs if p.text.strip()]
    title = paras[0] if paras else path.stem
    return title[:200], "\n\n".join(paras)


def parse_plain(path: Path) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return path.stem.replace("_", " "), clean_markdown(text)


PARSERS = {".pdf": parse_pdf, ".docx": parse_docx, ".txt": parse_plain, ".md": parse_plain}


def check_robots(url: str) -> tuple[bool, Optional[str]]:
    """Fetch and evaluate robots.txt using USER_AGENT; returns (allowed, skip_reason)."""
    try:
        p = urlparse(url)
        robots_url = f"{p.scheme}://{p.netloc}/robots.txt"
        resp = requests.get(robots_url, headers={"User-Agent": USER_AGENT}, timeout=10)
        if resp.status_code == 200:
            rp = robotparser.RobotFileParser()
            rp.parse(resp.text.splitlines())
            if rp.can_fetch(USER_AGENT, url):
                return True, None
            return False, "blocked by robots.txt"
        if resp.status_code == 404:
            return True, None
        if resp.status_code in (401, 403):
            return False, f"blocked by robots.txt (HTTP {resp.status_code})"
        return True, None  # unexpected status: proceed, delay still applies
    except Exception:
        return True, None  # robots.txt unreachable: proceed, but the delay still applies


def robots_allows(url: str) -> bool:
    """Return whether USER_AGENT is permitted to crawl url."""
    return check_robots(url)[0]


async def crawl_urls(urls: List[str]) -> dict:
    from crawl4ai import AsyncWebCrawler, BrowserConfig
    results = {}
    browser_cfg = BrowserConfig(user_agent=USER_AGENT, headers={"User-Agent": USER_AGENT})
    async with AsyncWebCrawler(config=browser_cfg) as crawler:
        for u in urls:
            allowed, reason = check_robots(u)
            if not allowed:
                results[u] = {"error": reason}
                continue
            if _is_wikipedia_url(u):
                wiki_res = fetch_wikipedia(u)
                if wiki_res is not None:
                    results[u] = wiki_res
                    await asyncio.sleep(CRAWL_DELAY_S)
                    continue
            try:
                r = await crawler.arun(url=u)
                if not r.success:
                    results[u] = {"error": getattr(r, "error_message", "crawl failed")}
                else:
                    md = r.markdown
                    raw = getattr(md, "raw_markdown", None) or (str(md) if md else "")
                    fit = getattr(md, "fit_markdown", None) or ""
                    html = getattr(r, "html", None) or getattr(r, "cleaned_html", None) or ""
                    title = (r.metadata or {}).get("title") or u
                    if html:
                        text, method, ratio = process_crawled_page(u, html, raw_md=raw, fit_md=fit)
                    else:
                        text = clean_markdown(fit or raw)
                        method = "fit_markdown" if fit else "raw"
                        rwc = word_count(raw)
                        ratio = round(word_count(text) / rwc, 4) if rwc else 0.0
                    results[u] = {
                        "title": title.strip(),
                        "text": text,
                        "extraction_method": method,
                        "kept_ratio": ratio,
                    }
            except Exception as e:  # keep going on single failures
                results[u] = {"error": str(e)}
            await asyncio.sleep(CRAWL_DELAY_S)
    return results


# --------------------------------------------------------------------------- #
# Chunking (300-600 words, paragraph-aware, page-aware)
# --------------------------------------------------------------------------- #
PAGE_RE = re.compile(r"^\[Page (\d+)\]\s*$", re.MULTILINE)


def _split_long_paragraph(par: str, limit: int) -> List[str]:
    sents = re.split(r"(?<=[.!?])\s+", par)
    out, cur, n = [], [], 0
    for s in sents:
        w = word_count(s)
        if cur and n + w > limit:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += w
    if cur:
        out.append(" ".join(cur))
    return out


def chunk_text(text: str) -> List[dict]:
    page = None
    units = []  # (paragraph, page_at_that_point)
    for raw in re.split(r"\n\s*\n", text):
        par = raw.strip()
        if not par:
            continue
        m = PAGE_RE.match(par.splitlines()[0])
        if m:
            page = int(m.group(1))
            par = "\n".join(par.splitlines()[1:]).strip()
            if not par:
                continue
        if word_count(par) > CHUNK_MAX:
            for piece in _split_long_paragraph(par, CHUNK_MAX):
                units.append((piece, page))
        else:
            units.append((par, page))

    chunks, cur, n, pages = [], [], 0, []

    def flush():
        nonlocal cur, n, pages
        if cur:
            chunks.append({
                "text": "\n\n".join(cur),
                "word_count": n,
                "page_start": min(pages) if pages else None,
                "page_end": max(pages) if pages else None,
            })
        cur, n, pages = [], 0, []

    for par, pg in units:
        w = word_count(par)
        if cur and n + w > CHUNK_MAX:
            flush()
        cur.append(par)
        n += w
        if pg is not None:
            pages.append(pg)
        if n >= CHUNK_MIN:
            flush()
    # leftover: merge into previous chunk if it still fits, else keep as its own chunk
    if cur:
        if chunks and chunks[-1]["word_count"] + n <= CHUNK_MAX:
            chunks[-1]["text"] += "\n\n" + "\n\n".join(cur)
            chunks[-1]["word_count"] += n
            if pages:
                chunks[-1]["page_end"] = max(pages)
        else:
            flush()
    return chunks


# --------------------------------------------------------------------------- #
# LLM (provider-switchable via llm_client; same model for every call)
# --------------------------------------------------------------------------- #
EXTRACT_PROMPT = """You extract knowledge-graph triples about Kerala traditional performing arts.

Rules:
- Use ONLY the text below. Do not add outside knowledge.
- Use only the allowed entity types and relation types in the schema.
- evidence_span MUST be copied verbatim from the text (one sentence or phrase).
- Use canonical English names (e.g. "Kathakali", not "the Kathakali dance form").
- Direction matters: (Koodiyattam, USES_INSTRUMENT, Mizhavu), (Artist, TRAINED_BY, Guru).
- If nothing qualifies, return an empty list.

TEXT:
{text}
"""

EXTRACT_SYSTEM_PROMPT = (
    "You are a precise information-extraction system. Return ONLY a valid JSON object "
    'with a single key "triples" matching {"triples": [...]}.\n'
    "Each item in \"triples\" must contain:\n"
    '- "head": string (canonical entity name)\n'
    f'- "head_type": one of {", ".join(get_args(EntityType))}\n'
    f'- "relation": one of {", ".join(get_args(Relation))}\n'
    '- "tail": string (canonical entity name)\n'
    f'- "tail_type": one of {", ".join(get_args(EntityType))}\n'
    '- "evidence_span": string copied verbatim from the input text\n'
    '- "confidence": float between 0.0 and 1.0\n'
    'If no triples qualify, return {"triples": []}.'
)

_CORRECTIVE_SUFFIX = (
    '\n\nCORRECTION: Your previous output failed JSON or schema validation. '
    'Return ONLY a valid JSON object {"triples": [...]} using exact allowed entity types, '
    'relation types, numeric confidence in [0.0, 1.0], and verbatim evidence_span.'
)


def _strip_code_fences(raw: str) -> str:
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?", "", s)
        s = re.sub(r"\n?```\s*$", "", s)
    return s.strip()


def extract_from_chunk(generate_fn, chunk_text_: str) -> List[Triple]:
    prompt = EXTRACT_PROMPT.format(text=chunk_text_)
    last_err: Optional[Exception] = None
    for attempt in range(2):
        use_cache = attempt == 0
        cur_prompt = prompt if attempt == 0 else prompt + _CORRECTIVE_SUFFIX
        raw = generate_fn(
            prompt=cur_prompt,
            system_prompt=EXTRACT_SYSTEM_PROMPT,
            json_mode=True,
            use_cache=use_cache,
        )
        try:
            data = json.loads(_strip_code_fences(raw))
            res = TripleList.model_validate(data)
            return res.triples
        except (json.JSONDecodeError, ValidationError, TypeError) as e:
            last_err = e
            continue
    logging.getLogger("agent").warning("Triple extraction failed after corrective retry: %s", last_err)
    return []


def span_in_text(span: str, text: str) -> bool:
    norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
    return norm(span) in norm(text)


# --------------------------------------------------------------------------- #
# LangGraph state and nodes
# --------------------------------------------------------------------------- #
class AgentState(TypedDict):
    sources: List[dict]
    docs: List[dict]
    chunks: List[dict]
    skipped: List[dict]
    opts: dict


def node_discover(state: AgentState) -> dict:
    manifest = load_manifest()
    known = {v["source_key"] for v in manifest["documents"].values()}
    sources = []

    if URLS_FILE.exists():
        for line in URLS_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            url = parts[0]
            if url in known:
                continue
            sources.append({
                "kind": "url", "ref": url,
                "license_status": parts[1] if len(parts) > 1 and parts[1] else "unverified",
                "publisher": parts[2] if len(parts) > 2 else urlparse(url).netloc,
            })

    for p in sorted(RAW_DIR.iterdir()):
        if p.suffix.lower() in PARSERS and f"file:{p.name}" not in known:
            sources.append({"kind": "file", "ref": str(p),
                            "license_status": "unverified", "publisher": "local download"})

    print(f"[discover] {len(sources)} new sources")
    return {"sources": sources, "docs": [], "chunks": [], "skipped": []}


def node_ingest(state: AgentState) -> dict:
    docs, skipped = [], list(state["skipped"])
    urls = [s for s in state["sources"] if s["kind"] == "url"]
    crawled = asyncio.run(crawl_urls([s["ref"] for s in urls])) if urls else {}

    for s in state["sources"]:
        try:
            if s["kind"] == "url":
                r = crawled.get(s["ref"], {})
                if "error" in r:
                    skipped.append({"source": s["ref"], "reason": r["error"]})
                    continue
                title, text, key, stype = r["title"], r["text"], s["ref"], "web_page"
                url = s["ref"]
                ext_method = r.get("extraction_method", "dom_main")
                kept_ratio = r.get("kept_ratio", 1.0)
            else:
                path = Path(s["ref"])
                title, text = PARSERS[path.suffix.lower()](path)
                key, stype, url = f"file:{path.name}", path.suffix.lower().lstrip("."), None
                ext_method, kept_ratio = "local_parser", 1.0
            docs.append({
                "source_key": key, "title": title, "publisher": s["publisher"],
                "url": url, "access_date": date.today().isoformat(),
                "source_type": stype, "license_status": s["license_status"],
                "extraction_method": ext_method, "kept_ratio": kept_ratio,
                "text": text,
            })
        except Exception as e:
            skipped.append({"source": s["ref"], "reason": f"parse error: {e}"})
    print(f"[ingest] parsed {len(docs)}, skipped {len(skipped)}")
    return {"docs": docs, "skipped": skipped}


def node_quality_gate(state: AgentState) -> dict:
    manifest = load_manifest()
    seen_hashes = {v["text_hash"] for v in manifest["documents"].values()}
    passed, skipped = [], list(state["skipped"])

    for d in state["docs"]:
        wc = word_count(d["text"])
        h = text_hash(d["text"])
        if d["license_status"] == "restricted":
            skipped.append({"source": d["source_key"], "reason": "restricted licence"})
        elif wc < MIN_WORDS_DOC:
            skipped.append({"source": d["source_key"], "reason": f"too short ({wc} words)"})
        elif h in seen_hashes:
            skipped.append({"source": d["source_key"], "reason": "duplicate content"})
        else:
            seen_hashes.add(h)
            d["doc_id"] = next_doc_id(manifest)
            d["word_count"], d["text_hash"] = wc, h
            manifest["documents"][d["doc_id"]] = {
                k: d[k] for k in ("source_key", "title", "publisher", "url", "access_date",
                                  "source_type", "license_status", "word_count", "text_hash",
                                  "extraction_method", "kept_ratio")
                if k in d
            }
            (CORPUS_DIR / f"{d['doc_id']}.json").write_text(
                json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
            passed.append(d)
    save_manifest(manifest)
    print(f"[quality_gate] accepted {len(passed)}, skipped {len(skipped)}")
    return {"docs": passed, "skipped": skipped}


def node_chunk(state: AgentState) -> dict:
    all_chunks = []
    for d in state["docs"]:
        pieces = chunk_text(d["text"])
        doc_chunks = []
        for i, c in enumerate(pieces, 1):
            doc_chunks.append({
                "chunk_id": f"{d['doc_id']}_C{i:03d}", "doc_id": d["doc_id"],
                "title": d["title"], "publisher": d["publisher"], "url": d["url"],
                "source_type": d["source_type"], "license_status": d["license_status"],
                "page_start": c["page_start"], "page_end": c["page_end"],
                "word_count": c["word_count"], "text": c["text"],
            })
        (CHUNK_DIR / f"{d['doc_id']}_chunks.json").write_text(
            json.dumps(doc_chunks, indent=2, ensure_ascii=False), encoding="utf-8")
        all_chunks.extend(doc_chunks)
    print(f"[chunk] {len(all_chunks)} chunks from {len(state['docs'])} documents")
    return {"chunks": all_chunks}


def node_extract(state: AgentState) -> dict:
    opts = state["opts"]
    if opts.get("no_llm"):
        print("[extract] skipped (--no-llm)")
        return {}
    import llm_client
    cap = opts.get("max_chunks_per_doc")

    by_doc = {}
    for c in state["chunks"]:
        by_doc.setdefault(c["doc_id"], []).append(c)

    for doc_id, chunks in by_doc.items():
        rows = []
        for c in (chunks[:cap] if cap else chunks):
            for t in extract_from_chunk(llm_client.generate, c["text"]):
                rows.append({
                    **t.model_dump(),
                    "doc_id": doc_id, "chunk_id": c["chunk_id"],
                    "page_start": c["page_start"], "page_end": c["page_end"],
                    "span_verified": span_in_text(t.evidence_span, c["text"]),
                    "status": "pending",
                })
        with open(KG_DIR / f"{doc_id}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ok = sum(r["span_verified"] for r in rows)
        print(f"[extract] {doc_id}: {len(rows)} candidate triples ({ok} with verified spans)")
    return {}


def node_finalize(state: AgentState) -> dict:
    with open(CHUNK_DIR / "all_chunks.jsonl", "w", encoding="utf-8") as out:
        for f in sorted(CHUNK_DIR.glob("DOC_*_chunks.json")):
            for c in json.loads(f.read_text(encoding="utf-8")):
                out.write(json.dumps(c, ensure_ascii=False) + "\n")
    if state["skipped"]:
        (CORPUS_DIR / "_skipped.json").write_text(
            json.dumps(state["skipped"], indent=2, ensure_ascii=False), encoding="utf-8")
    print("[finalize] wrote chunks/all_chunks.jsonl")
    print("Next: set license_status in corpus_d1/_provenance_manifest.json, then `python agent.py review`.")
    return {}


def build_graph():
    from langgraph.graph import StateGraph, START, END
    g = StateGraph(AgentState)
    g.add_node("discover", node_discover)
    g.add_node("ingest", node_ingest)
    g.add_node("quality_gate", node_quality_gate)
    g.add_node("chunk", node_chunk)
    g.add_node("extract_triples", node_extract)
    g.add_node("finalize", node_finalize)
    g.add_edge(START, "discover")
    g.add_edge("discover", "ingest")
    g.add_edge("ingest", "quality_gate")
    g.add_edge("quality_gate", "chunk")
    g.add_edge("chunk", "extract_triples")
    g.add_edge("extract_triples", "finalize")
    g.add_edge("finalize", END)
    return g.compile()


# --------------------------------------------------------------------------- #
# Human review and export of candidate triples
# --------------------------------------------------------------------------- #
def review():
    files = sorted(KG_DIR.glob("DOC_*.jsonl"))
    for f in files:
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        changed = False
        for r in rows:
            if r["status"] != "pending":
                continue
            print("\n" + "=" * 70)
            print(f"{r['doc_id']} / {r['chunk_id']}  page {r['page_start']}  "
                  f"verified_span={r['span_verified']}  conf={r['confidence']}")
            print(f"  ({r['head']} : {r['head_type']}) --{r['relation']}--> "
                  f"({r['tail']} : {r['tail_type']})")
            print(f"  evidence: {r['evidence_span']}")
            while True:
                a = input("[a]pprove  [r]eject  [s]kip  [q]uit > ").strip().lower()
                if a in ("a", "r", "s", "q"):
                    break
            if a == "q":
                if changed:
                    f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n",
                                 encoding="utf-8")
                return
            if a in ("a", "r"):
                r["status"] = "approved" if a == "a" else "rejected"
                changed = True
        if changed:
            f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n",
                         encoding="utf-8")
    print("No more pending triples.")


def export_approved():
    out = KG_DIR / "approved_triples.jsonl"
    n = 0
    with open(out, "w", encoding="utf-8") as fo:
        for f in sorted(KG_DIR.glob("DOC_*.jsonl")):
            for l in f.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    r = json.loads(l)
                    if r["status"] == "approved":
                        fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                        n += 1
    print(f"Exported {n} approved triples to {out}")


def reset():
    """Remove generated corpus, chunk, and KG candidate files while preserving .gitkeep."""
    removed = 0
    for d in (CORPUS_DIR, CHUNK_DIR, KG_DIR):
        if not d.exists():
            continue
        for p in d.iterdir():
            if p.name == ".gitkeep":
                continue
            if p.is_file():
                p.unlink()
                removed += 1
    print(f"Reset complete: removed {removed} generated file(s) from corpus_d1, chunks, kg_candidates.")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the corpus-building pipeline")
    r.add_argument("--no-llm", action="store_true", help="ingest + chunk only, skip triple extraction")
    r.add_argument("--max-chunks-per-doc", type=int, default=None, help="limit extraction cost while testing")
    sub.add_parser("review", help="approve / reject candidate triples")
    sub.add_parser("export", help="export approved triples")
    sub.add_parser("reset", help="clear generated corpus, chunk, and KG candidate files")
    args = ap.parse_args()

    if args.cmd == "run":
        app = build_graph()
        app.invoke({"sources": [], "docs": [], "chunks": [], "skipped": [],
                    "opts": {"no_llm": args.no_llm, "max_chunks_per_doc": args.max_chunks_per_doc}})
    elif args.cmd == "review":
        review()
    elif args.cmd == "export":
        export_approved()
    elif args.cmd == "reset":
        reset()


if __name__ == "__main__":
    main()
