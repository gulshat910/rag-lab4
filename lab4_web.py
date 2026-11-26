"""Retrieve public search snippets as LangChain documents."""

import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit
from xml.etree import ElementTree

import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document

PROVIDERS = (
    ("Google News", "https://news.google.com/rss/search", {}),
    ("Bing", "https://www.bing.com/search", {"format": "rss", "adlt": "strict"}),
)
STOP = set("what where which when who does did the are was and for with into how this that has "
           "her his their from about in to on of ответ поиск найди поищи интернете который какая какой какие называется кем как".split())


def terms(text):
    return {word[:6] for word in re.findall(r"[^\W_]{3,}", text.casefold()) if word not in STOP}


def snippets(provider, url, options, query):
    response = requests.get(url, params={**options, "q": query}, timeout=(4, 6))
    response.raise_for_status()
    root = ElementTree.fromstring(response.content)
    for item in root.findall("./channel/item")[:12]:
        link = (item.findtext("link") or "").strip()
        try:
            parsed = urlsplit(link)
        except ValueError:
            continue
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            continue
        article_title = BeautifulSoup(item.findtext("title") or "", "html.parser").get_text(" ", strip=True)
        markup = BeautifulSoup(item.findtext("description") or "", "html.parser")
        site = item.findtext("source") or parsed.hostname
        if provider == "Google News":
            suffix = f" - {site}"
            article_title = article_title.removesuffix(suffix)
            # The RSS description repeats the headline with the publisher appended.
            # The publisher is a label, not evidence for the reported event.
            body = article_title
        else:
            description = markup.get_text(" ", strip=True)
            body = " ".join(description.split())
            if article_title and article_title.casefold() not in body.casefold():
                body = f"{article_title}. {body}".strip()
        if not body:
            continue
        yield Document(page_content=body, metadata={
            "title": article_title or "Результат веб-поиска", "source": "web", "site": site,
            "url": link, "id": link, "provider": provider,
        })


def clean_query(text):
    text = re.sub(r"\b(?:веб[- ]поиск|(?:найди|поищи|проверь|ищи)\s+в\s+интернете)\b",
                  " ", text, flags=re.IGNORECASE)
    return " ".join(text.split()).strip(" .!?;:")[:350]


def retrieve_web(question, keywords, limit=5):
    natural = clean_query(question)
    compact = " ".join(
        token for token in re.findall(r"[^\W_]+", natural)
        if token.casefold() not in STOP and len(token) >= 2
    )
    names = re.findall(r"\b[A-ZА-ЯЁ][a-zа-яё]{2,}\b", natural)
    names = [name for name in names if name.casefold() not in STOP]
    dates = re.findall(r"\b(?:19|20)\d{2}\b", natural)
    tail = [token for token in compact.split() if token not in names and token not in dates]
    focused = " ".join([*names[:4], *tail[-2:], *dates[:2]]) if len(names) >= 2 else ""
    queries = list(dict.fromkeys(filter(None, (clean_query(keywords), focused, compact)))) or [natural]
    if natural and len(queries) < 2 and natural not in queries:
        queries.append(natural)
    if not any(queries):
        return []
    relevant = terms(question) | terms(keywords)
    documents = {}
    failures = 0
    # Run providers in parallel so a slow endpoint does not delay the other one.
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [
            pool.submit(lambda args: list(snippets(*args)), (*provider, query))
            for query in queries for provider in PROVIDERS
        ]
        for future in futures:
            try:
                for doc in future.result():
                    documents.setdefault(doc.metadata["url"], doc)
            except (requests.RequestException, ElementTree.ParseError):
                failures += 1
    if failures == len(futures):
        raise RuntimeError("Веб-поиск недоступен")
    ranked = []
    for doc in documents.values():
        headline = terms(doc.metadata["title"])
        body = terms(doc.page_content)
        score = 3 * len(relevant & headline) + len(relevant & body)
        if len(relevant & (headline | body)) >= min(2, len(relevant)):
            ranked.append((score, doc))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in ranked[:limit]]
