#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
build_llms_txt.py

- Leest meerdere (sub)sitemaps (EN, NL, Help)
- Haalt HTML per URL op, extraheert titel + beschrijving + zichtbare tekst
- Roept OpenAI (mini-model) aan om:
  * meta description (<= 160 chars),
  * compacte samenvatting (~1-2 zinnen),
  * gerichte SEO-keywords (6-12) te genereren,
  * met expliciete focus op (preboarding | onboarding) + (kopen | software | opzetten | implementeren | aanschaffen | inrichten)
- Schrijft:
  * llms.txt (mens/LLM-vriendelijk, gegroepeerd per sectie)
  * llms.json (gestructureerde export)
  * pages.csv (overzicht)
- Toont duidelijke console-progress per pagina

Vereist:
  pip install requests beautifulsoup4 lxml openai pandas

Om te draaien:
  OPENAI_API_KEY=sk-... python gen.py --verbose
Optioneel:
  OPENAI_MODEL=gpt-4o-mini  (of bv. gpt-5-mini zodra beschikbaar)
"""

import os
import re
import sys
import json
import csv
import time
import random
import argparse
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
import xml.etree.ElementTree as ET

# Load .env automatically if present. Prefer python-dotenv, otherwise do a minimal manual parser.
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    env_path = Path('.env')
    if env_path.exists():
        try:
            for ln in env_path.read_text(encoding='utf-8').splitlines():
                ln = ln.strip()
                if not ln or ln.startswith('#'):
                    continue
                if '=' not in ln:
                    continue
                k, v = ln.split('=', 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
        except Exception:
            pass

# OpenAI SDK detection: try new-style (OpenAI class) first, then legacy module
try:
    from openai import OpenAI as OpenAIClass  # new-style SDK (openai >= 1.x)
    _OPENAI_NEW = True
except Exception:
    OpenAIClass = None
    _OPENAI_NEW = False

try:
    import openai as openai_mod  # legacy module API (openai 0.27.x)
    _OPENAI_LEGACY = True
except Exception:
    openai_mod = None
    _OPENAI_LEGACY = False

# --------------------
# Config
# --------------------
SITEMAPS = {
    "English": "https://www.enboq.com/sitemap-en.xml",
    "Dutch":   "https://www.enboq.com/sitemap-nl.xml",
    "Help":    "https://help.enboq.com/sitemap.xml",
}

OUTPUT_TXT = Path("llms.txt")
OUTPUT_JSON = Path("llms.json")
OUTPUT_CSV = Path("pages.csv")
OUTPUT_JSONL = Path("llms.jsonl")

HEADERS = {
    "User-Agent": "ENBOQ-LLMs-TXT-Builder/2.0 (+https://www.enboq.com)"
}
TIMEOUT = 30
RETRY = 3
SLEEP_BETWEEN = (0.25, 0.7)  # vriendelijk crawlen
MAX_CONTENT_CHARS = 8000      # door naar LLM (ruime context, maar niet te groot)

DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

KEYWORD_FOCUS = {
    "nl": [
        "preboarding", "onboarding",
        "kopen", "software", "opzetten", "implementeren",
        "aanschaffen", "inrichten", "HR tech", "HR software"
    ],
    "en": [
        "preboarding", "onboarding",
        "buy", "software", "setup", "implement", "purchase",
        "rollout", "HR tech", "HR software"
    ]
}

# --------------------
# Helpers
# --------------------
def log(s, *, bold=False):
    if bold:
        print(f"\033[1m{s}\033[0m")
    else:
        print(s)

def get(url, *, stream=False):
    last_err = None
    for _ in range(RETRY):
        try:
            r = requests.get(url, headers=HEADERS, timeout=TIMEOUT, stream=stream)
            if r.status_code == 200:
                return r
            last_err = f"HTTP {r.status_code}"
        except Exception as e:
            last_err = str(e)
        time.sleep(random.uniform(*SLEEP_BETWEEN))
    raise RuntimeError(f"Failed to GET {url}: {last_err}")

def is_sitemap_index(xml_text):
    try:
        root = ET.fromstring(xml_text)
        return root.tag.endswith("sitemapindex")
    except ET.ParseError:
        return False

def parse_sitemap_urls(xml_text):
    urls = []
    root = ET.fromstring(xml_text)
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    for loc in root.findall(".//sm:url/sm:loc", ns) or root.findall(".//url/loc"):
        if loc.text:
            urls.append(loc.text.strip())
    return urls

def parse_sitemap_index(xml_text):
    sitemaps = []
    root = ET.fromstring(xml_text)
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    for loc in root.findall(".//sm:sitemap/sm:loc", ns) or root.findall(".//sitemap/loc"):
        if loc.text:
            sitemaps.append(loc.text.strip())
    return sitemaps

def collect_urls_from_sitemap(sitemap_url):
    urls = []
    seen = set()
    stack = [sitemap_url]
    while stack:
        sm = stack.pop()
        if sm in seen:
            continue
        seen.add(sm)
        resp = get(sm)
        xml = resp.text
        if is_sitemap_index(xml):
            for sub in parse_sitemap_index(xml):
                stack.append(sub)
        else:
            urls.extend(parse_sitemap_urls(xml))
    return sorted(set(urls))

def extract_visible_text(html):
    soup = BeautifulSoup(html, "lxml")
    # Remove non-content tags
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()
    # Drop nav/footer if marked
    for tag in soup.select("nav, footer, header"):
        tag.decompose()
    # Try to prefer main/article
    main = soup.select_one("main") or soup.select_one("article") or soup.body
    text = main.get_text(separator=" ", strip=True) if main else soup.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_page_fields(url):
    try:
        html = get(url).text
    except Exception:
        return {"title": "", "meta_desc": "", "og_title": "", "og_desc": "", "text": ""}

    soup = BeautifulSoup(html, "lxml")

    title = soup.title.string.strip() if soup.title and soup.title.string else ""

    meta_desc = ""
    md = soup.find("meta", attrs={"name": re.compile("^description$", re.I)})
    if md and md.get("content"):
        meta_desc = md["content"].strip()

    og_title = ""
    ogt = soup.find("meta", property="og:title")
    if ogt and ogt.get("content"):
        og_title = ogt["content"].strip()

    og_desc = ""
    ogd = soup.find("meta", property="og:description")
    if ogd and ogd.get("content"):
        og_desc = ogd["content"].strip()

    text = extract_visible_text(html)

    return {
        "title": title,
        "meta_desc": meta_desc,
        "og_title": og_title,
        "og_desc": og_desc,
        "text": text
    }

def detect_lang_from_group(group_name):
    return "nl" if group_name.lower().startswith("dutch") else "en"

def shorten(s, n):
    s = re.sub(r"\s+", " ", (s or "")).strip()
    return s[:n] + ("..." if len(s) > n else "")
def read_existing_urls(path=OUTPUT_TXT):
    """Parse existing llms.txt and return a set of URLs already present."""
    if not path.exists():
        return set()
    text = path.read_text(encoding="utf-8")
    urls = set()
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or ln.startswith("title:") or ln.startswith("description:") or ln.startswith("keywords:"):
            continue
        # crude url check
        if ln.startswith("http://") or ln.startswith("https://"):
            urls.add(ln)
    return urls


def determine_subsection(url, title, summary):
    u = (url or "").lower()
    t = (title or "").lower()
    s = (summary or "").lower()
    # simple heuristics
    if any(p in u for p in ("/product", "/features", "/pricing", "pricing", "features")) or any(p in t for p in ("pricing", "features", "product")):
        return "Tools"
    if any(p in u for p in ("/docs", "/help", "/support", "/docs/", "/help/")) or any(p in t for p in ("help", "docs", "guide", "tutorial")):
        return "Docs"
    if "/campagnes/" in u or "/landing" in u or "landing" in t:
        return "Landing pages"
    # homepage
    if u.rstrip("/") in ("https://www.enboq.com", "https://enboq.com", "https://start.enboq.com") or "/home" in u or t.strip().lower().startswith("home"):
        return "Core pages"
    # default
    return "Core pages"


def insert_entry_under_section(entry, section_name, path=OUTPUT_TXT):
    """Insert the formatted entry under the first occurrence of '## {section_name}' in path.
    If the section header doesn't exist, append it and the entry at the end.
    """
    block_lines = []
    block_lines.append(entry["url"])
    if entry.get("title"):
        block_lines.append(f"title: {entry['title']}")
    if entry.get("llms_summary"):
        s = entry["llms_summary"].strip()
        if len(s) > 300:
            s = s[:297].rstrip() + "..."
        block_lines.append(f"description: {s}")
    if entry.get("keywords"):
        block_lines.append("keywords: " + ", ".join(entry["keywords"]))
    if entry.get("intent_keywords"):
        block_lines.append("intent_keywords: " + ", ".join(entry["intent_keywords"]))

    block_text = "\n".join(block_lines) + "\n\n"

    if not path.exists():
        # create file with header, a blank description line, subsection and block
        text = f"## {section_name}\n"
        text += "description: \n\n"
        text += f"- Core pages\n"
        text += f"  - {entry.get('title') or entry.get('url')}\n"
        text += block_text
        path.write_text(text, encoding="utf-8")
        return

    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    header_line = f"## {section_name}"
    # find header index
    header_idx = None
    for i, ln in enumerate(lines):
        if ln.strip() == header_line:
            header_idx = i
            break

    if header_idx is None:
        # append header + blank description + subsection + block at end
        if not text.endswith("\n"):
            text += "\n"
        text += f"## {section_name}\n"
        text += "description: \n\n"
        text += f"- Core pages\n"
        text += f"  - {entry.get('title') or entry.get('url')}\n"
        text += block_text
        path.write_text(text, encoding="utf-8")
        return

    # within the header, find or create subsection. Subsections are lines starting with '- '
    # prefer these names: Core pages, Tools, Landing pages, Docs, Help
    # determine subsection for this entry
    subsection = determine_subsection(entry.get('url'), entry.get('title'), entry.get('llms_summary'))
    subsection_line = f"- {subsection}"

    # find the index of the subsection if present between header_idx+1 and next section header
    next_section_idx = None
    for j in range(header_idx + 1, len(lines)):
        if lines[j].strip().startswith("## "):
            next_section_idx = j
            break

    search_end = next_section_idx if next_section_idx is not None else len(lines)
    subsection_idx = None
    for j in range(header_idx + 1, search_end):
        if lines[j].strip() == subsection_line:
            subsection_idx = j
            break

    if subsection_idx is None:
        # insert subsection before search_end (i.e., before next section or at file end)
        insert_at = search_end
        before = "\n".join(lines[:insert_at])
        after = "\n".join(lines[insert_at:])
        new_block = subsection_line + "\n"
        new_block += f"  - {entry.get('title') or entry.get('url')}\n"
        new_block += block_text
        new_text = before + "\n\n" + new_block + after
        path.write_text(new_text, encoding="utf-8")
        return

    # subsection exists: find where entries for this subsection start (lines after subsection until next '- ' or '## ')
    entry_insert_idx = None
    for j in range(subsection_idx + 1, search_end):
        if lines[j].strip().startswith("- ") and not lines[j].startswith("  "):
            # next sibling subsection
            entry_insert_idx = j
            break
    if entry_insert_idx is None:
        entry_insert_idx = search_end

    before = "\n".join(lines[:entry_insert_idx])
    after = "\n".join(lines[entry_insert_idx:])
    # insert as an indented list item with metadata
    list_item = f"  - {entry.get('title') or entry.get('url')}\n"
    meta_block = block_text
    new_text = before + "\n" + list_item + meta_block + after
    path.write_text(new_text, encoding="utf-8")


# --------------------
# OpenAI prompting
# --------------------
def ensure_openai():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY ontbreekt in je environment.")

    # Prefer new-style SDK if available
    if _OPENAI_NEW and OpenAIClass:
        return OpenAIClass(api_key=api_key)

    # Fall back to legacy module API
    if _OPENAI_LEGACY and openai_mod:
        openai_mod.api_key = api_key
        return openai_mod

    raise RuntimeError("OpenAI SDK niet gevonden. Installeer met: pip install openai")

PROMPT_TMPL = """You are an SEO-savvy copy/metadata generator for a B2B HR onboarding platform (ENBOQ).
You will receive:
- url
- language (nl or en)
- raw_title (from <title>)
- raw_meta_description (from <meta name='description'> or og:description)
- page_text (trimmed visible text from the page)

Task:
1) Return a compact, accurate title (<= 65 chars).
2) Return a meta description (<= 160 chars) optimized for CTR.
3) Return a 1–2 sentence summary for llms.txt (<= 300 chars).
4) Return 8–12 SEO keywords (comma-separated). IMPORTANT: these must be specific to the page. Do NOT return only the generic focus list. Prefer compound phrases that combine the page's real topic with the focus terms (e.g. "preboarding automation", "onboarding software for retail"). If the page is a product/tool page, prefer transactional/comparative phrases (e.g. "buy onboarding software", "implement onboarding solution"). Avoid repeating the exact same keyword list across different pages.
   - "preboarding", "onboarding"
   - and buying/implementation intent pairs like:
     NL: "kopen", "software", "opzetten", "implementeren", "aanschaffen", "inrichten"
     EN: "buy", "software", "setup", "implement", "purchase", "rollout"
   Blend with the page’s real topic. Avoid duplicates and stopwords.
5) Keep the same language as provided in `language`. If `language` is nl, output metadata in Dutch.

Output JSON with keys:
title, meta_description, llms_summary, keywords, intent_keywords
Nothing else.

URL: {url}
language: {lang}
raw_title: {raw_title}
raw_meta_description: {raw_meta}
page_text:
\"\"\"
{page_text}
\"\"\""""

def ask_llm(client, model, url, lang, raw_title, raw_meta, page_text):
    # Trim context
    page_text = page_text[:MAX_CONTENT_CHARS]
    prompt = PROMPT_TMPL.format(
        url=url,
        lang=lang,
        raw_title=raw_title or "",
        raw_meta=raw_meta or "",
        page_text=page_text or ""
    )
    # If no client (testing/fallback), return a lightweight deterministic response.
    if client is None:
        # basic heuristic fallback
        return {
            "title": (raw_title or url).strip()[:65],
            "meta_description": (raw_meta or shorten(page_text, 157)).strip()[:160],
            "llms_summary": shorten(page_text, 300),
            "keywords": ", ".join(KEYWORD_FOCUS.get(lang, KEYWORD_FOCUS["en"]))
        }

    # Call into the available client. New SDK exposes client.chat.completions.create;
    # legacy module uses ChatCompletion.create and returns dicts.
    messages = [{"role": "user", "content": prompt}]

    def _call_with_temperature(temp=0.2):
        if hasattr(client, "chat") and getattr(client.chat, "completions", None) is not None:
            return client.chat.completions.create(
                model=model,
                temperature=temp,
                messages=messages,
            )
        else:
            return client.ChatCompletion.create(
                model=model,
                temperature=temp,
                messages=messages,
            )

    def _call_without_temperature():
        if hasattr(client, "chat") and getattr(client.chat, "completions", None) is not None:
            return client.chat.completions.create(
                model=model,
                messages=messages,
            )
        else:
            return client.ChatCompletion.create(
                model=model,
                messages=messages,
            )

    # First try with temperature; if the model rejects it, retry without temperature.
    try:
        resp = _call_with_temperature(0.5)
    except Exception as e:
        err = str(e)
        if "temperature" in err or "does not support" in err or "Unsupported value" in err:
            try:
                resp = _call_without_temperature()
            except Exception:
                # re-raise the original error if retry also fails
                raise
        else:
            raise

    # Extract content from possible shapes (object with attributes or dict)
    content = ""
    try:
        # new-style attribute access
        content = resp.choices[0].message.content
    except Exception:
        try:
            # dict-style access
            content = resp["choices"][0]["message"]["content"]
        except Exception:
            try:
                # older variants might have 'text' instead
                content = resp["choices"][0].get("text") or ""
            except Exception:
                content = ""
    # Expect JSON
    try:
        data = json.loads(content)
    except Exception:
        # minimal fallback if model returns text, try to fish out lines
        data = {
            "title": raw_title[:65] if raw_title else "",
            "meta_description": (raw_meta[:160] if raw_meta else "") or (page_text[:157] + "..."),
            "llms_summary": (page_text[:297] + "..."),
            "keywords": ", ".join(KEYWORD_FOCUS.get(lang, KEYWORD_FOCUS["en"])),
            "intent_keywords": ""
        }
    # If keywords look like the generic focus list, retry once with clarification and higher temperature
    kws = data.get("keywords", "")
    def _is_generic(kws):
        if not kws:
            return True
        text = ", ".join(kws) if isinstance(kws, list) else kws
        gen = ", ".join(KEYWORD_FOCUS.get(lang, KEYWORD_FOCUS["en"]))
        # if overlap >70% consider generic
        a = {x.strip().lower() for x in text.split(",") if x.strip()}
        b = {x.strip().lower() for x in gen.split(",")}
        if not a:
            return True
        overlap = len(a & b) / max(1, len(a))
        return overlap > 0.7

    if _is_generic(kws):
        # retry with clarifying instruction
        retry_messages = [
            {"role": "system", "content": "Focus: produce page-specific keywords and intent phrases; avoid returning only site-wide focus terms."},
            {"role": "user", "content": prompt}
        ]
        try:
            if hasattr(client, "chat") and getattr(client.chat, "completions", None) is not None:
                resp2 = client.chat.completions.create(model=model, temperature=0.7, messages=retry_messages)
                content2 = resp2.choices[0].message.content
            else:
                resp2 = client.ChatCompletion.create(model=model, temperature=0.7, messages=retry_messages)
                content2 = resp2["choices"][0]["message"]["content"]
            try:
                data2 = json.loads(content2)
                data = data2
            except Exception:
                pass
        except Exception:
            pass

    return data

# --------------------
# Main
# --------------------
def main():
    parser = argparse.ArgumentParser(description="Build llms.txt via sitemaps + ChatGPT")
    parser.add_argument("--max-pages", type=int, default=0, help="Verwerk max aantal pagina's (0 = alles)")
    parser.add_argument("--test", type=int, help="Compat: kort test-run; gelijk aan --max-pages")
    parser.add_argument("--verbose", action="store_true", help="Meer console-output")
    parser.add_argument("--dry-run", action="store_true", help="Niet schrijven, alleen tonen")
    args = parser.parse_args()

    # Compatibility: --test N is the same as --max-pages N
    if getattr(args, "test", None):
        args.max_pages = args.test

    # OpenAI client (must be available and API key must be set)
    client = ensure_openai()
    model = DEFAULT_MODEL

    all_entries = []  # list of dicts with: group, url, title, meta_description, llms_summary, keywords, intent_keywords, category

    existing_urls = read_existing_urls(OUTPUT_TXT)
    if existing_urls:
        log(f"Found {len(existing_urls)} existing URLs in {OUTPUT_TXT}; new runs will skip them.")

    max_pages = args.max_pages or 0
    processed = 0

    for group_name, sm_url in SITEMAPS.items():
        log(f"[+] Crawling sitemap for {group_name}: {sm_url}", bold=True)
        try:
            urls = collect_urls_from_sitemap(sm_url)
        except Exception as e:
            log(f"    ! Failed reading sitemap: {e}")
            continue

    # don't pre-slice URLs; we'll keep scanning until we've processed `max_pages` new pages
    # (so skips don't count toward the limit)

        lang = detect_lang_from_group(group_name)
        focus_terms = ", ".join(KEYWORD_FOCUS.get(lang, []))
        log(f"    Found {len(urls)} URLs. Language: {lang}. Focus terms: {focus_terms}")

        for idx, u in enumerate(urls, 1):
            try:
                if u in existing_urls:
                    if args.verbose:
                        log(f"  [{idx}/{len(urls)}] Skipping (already in {OUTPUT_TXT}): {u}")
                    continue
                if args.verbose:
                    log(f"  [{idx}/{len(urls)}] Fetch: {u}")

                page = extract_page_fields(u)
                raw_title = page["title"]
                raw_meta = page["meta_desc"] or page["og_desc"]
                text = page["text"]

                # Log basisinfo
                if args.verbose:
                    log(f"      Title: {shorten(raw_title, 80)}")
                    log(f"      Meta : {shorten(raw_meta, 120)}")
                    log(f"      Text : {len(text)} chars")

                # LLM aanroepen
                data = ask_llm(client, model, u, lang, raw_title, raw_meta, text)

                # Normaliseer keywords naar lijst
                kws_raw = data.get("keywords", "")
                if isinstance(kws_raw, str):
                    keywords = [k.strip() for k in kws_raw.split(",") if k.strip()]
                elif isinstance(kws_raw, list):
                    keywords = [str(k).strip() for k in kws_raw if str(k).strip()]
                else:
                    keywords = []

                intent_raw = data.get("intent_keywords", "")
                if isinstance(intent_raw, str):
                    intents = [i.strip() for i in intent_raw.split(",") if i.strip()]
                elif isinstance(intent_raw, list):
                    intents = [str(i).strip() for i in intent_raw if str(i).strip()]
                else:
                    intents = []

                entry = {
                    "group": group_name,
                    "url": u,
                    "title": data.get("title", raw_title) or raw_title,
                    "meta_description": data.get("meta_description", raw_meta) or raw_meta,
                    "llms_summary": data.get("llms_summary", "") or (raw_meta or "")[:300],
                    "keywords": keywords,
                    "intent_keywords": intents,
                }
                all_entries.append(entry)

                # Immediately insert into llms.txt under the correct section to avoid misplaced entries
                if not args.dry_run:
                    insert_entry_under_section(entry, group_name, path=OUTPUT_TXT)

                # Append to JSONL (incremental) for safe, cheap writes
                if not args.dry_run:
                    with OUTPUT_JSONL.open("a", encoding="utf-8") as jf:
                        jf.write(json.dumps(entry, ensure_ascii=False) + "\n")

                # Append to CSV (open in append mode, write header if new)
                write_header = not OUTPUT_CSV.exists()
                if not args.dry_run:
                    with OUTPUT_CSV.open("a", encoding="utf-8", newline="") as f:
                        writer = csv.writer(f)
                        if write_header:
                            writer.writerow(["group", "url", "title", "meta_description", "llms_summary", "keywords", "intent_keywords"])
                        writer.writerow([
                            entry["group"], entry["url"], entry["title"] or "",
                            entry["meta_description"] or "", entry["llms_summary"] or "",
                            ", ".join(entry["keywords"] or []), ", ".join(entry["intent_keywords"] or [])
                        ])

                # Console output per pagina
                log(f"      ✔ Done: {shorten(entry['title'] or '—', 80)}")
                if args.verbose:
                    log(f"         → Desc: {shorten(entry['meta_description'] or '—', 140)}")
                    log(f"         → Keys: {', '.join(entry['keywords'][:8])}")

                # Mark this as a processed (new) page
                processed += 1
                existing_urls.add(u)

                # Stop if we've processed enough new pages
                if max_pages and processed >= max_pages:
                    break

            except Exception as e:
                log(f"      ✖ Error on {u}: {e}")
            time.sleep(random.uniform(*SLEEP_BETWEEN))
        # break outer loop if done
        if max_pages and processed >= max_pages:
            break

    if args.dry_run:
        log("\n(DRY RUN) Not writing files.")
        return

    # Note: incremental writes were performed per-page; here we rebuild the full JSON
    if not args.dry_run:
        # Rebuild full JSON from JSONL for convenience
        if OUTPUT_JSONL.exists():
            try:
                arr = []
                with OUTPUT_JSONL.open("r", encoding="utf-8") as jf:
                    for ln in jf:
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            arr.append(json.loads(ln))
                        except Exception:
                            continue
                OUTPUT_JSON.write_text(json.dumps(arr, ensure_ascii=False, indent=2), encoding="utf-8")
                log(f"\n📝 Rebuilt full JSON: {OUTPUT_JSON.resolve()} (from {OUTPUT_JSONL.resolve()})")
            except Exception as e:
                log(f"\n! Failed to rebuild full JSON: {e}")
    log(f"\n📝 Appended {len(all_entries)} new entries across files (JSONL incremental).")

    log("\n✅ Klaar. Tip: draai met --verbose voor meer live output, of --max-pages 10 tijdens testen.")

if __name__ == "__main__":
    main()
