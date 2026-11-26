"""Build and query the three Lab 4 corpora using SQLite FTS5."""
import argparse
import bz2
import csv
import json
import re
import sqlite3
import tarfile
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from langchain_core.documents import Document

INDEX = Path(__file__).resolve().parent / "vector_store" / "lab4.sqlite3"
SOURCES = {"habr": "Хабр", "lenta": "Лента.ру", "arxiv": "arXiv"}
FILES = {
    "habr": "10_000-постов-Хабр.csv.bz2",
    "lenta": "10_000-постов-Лента.csv.bz2",
    "arxiv": "10_000-статей-arxiv2.tar.gz",
}
STOP = set("кто что где когда как чем для при про это так какой какая какие найдите расскажи почему найти найди назови статья статье статьи говорится называется какой какое какую опубликовал препринт хабре хабра хабр лента ленте arxiv the what which who how does from with about and was were is in on of a an в на и с о по у из за от к до ли".split())


def records(source, path):
    if source == "arxiv":
        metadata = {}
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                if member.isfile() and member.name.endswith(".json"):
                    meta = json.load(archive.extractfile(member))["meta"]
                    metadata[Path(member.name).stem] = meta
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                if member.isfile() and member.name.endswith(".txt"):
                    key = Path(member.name).stem
                    meta = metadata.pop(key, {})
                    body = archive.extractfile(member).read().decode("utf-8", errors="replace")
                    yield key, meta.get("202", key), meta.get("url", ""), f"{meta.get('81', '')}\n\n{body}"
        for key, meta in metadata.items():
            yield key, meta.get("202", key), meta.get("url", ""), meta.get("81", "")
        return

    if source == "habr":
        from bs4 import BeautifulSoup

    csv.field_size_limit(100_000_000)
    with bz2.open(path, "rt", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if source == "habr":
                soup = BeautifulSoup(row["post_html"] or "", "html.parser")
                for element in soup(["script", "style"]):
                    element.decompose()
                key = row["post_id"]
                yield key, row["post_title"], f"https://habr.com/ru/articles/{key}/", soup.get_text(" ", strip=True)
            else:
                yield row[""] or row["url"], row["title"], row["url"], row["text"]


def chunks(text, size=1800, overlap=250):
    text = " ".join((text or "").split())
    for start in range(0, len(text), size - overlap):
        yield text[start:start + size]
        if start + size >= len(text):
            break


def build(paths, target=INDEX):
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = target.with_name(f"{target.name}.{uuid4().hex}.tmp")
    try:
        with closing(sqlite3.connect(scratch)) as db, db:
            db.execute("CREATE TABLE counts (source TEXT PRIMARY KEY, articles INTEGER, chunks INTEGER)")
            for source in SOURCES:
                db.execute(
                    f"CREATE VIRTUAL TABLE {source} USING fts5("
                    "title, body, article UNINDEXED, url UNINDEXED, part UNINDEXED)"
                )
                seen = set()
                total = 0
                for key, title, url, body in records(source, paths[source]):
                    if key in seen:
                        continue
                    rows = [
                        (title, fragment, key, url, part)
                        for part, fragment in enumerate(chunks(body) if body and body.strip() else [title or ""])
                        if fragment
                    ]
                    if rows:
                        db.executemany(f"INSERT INTO {source} VALUES (?, ?, ?, ?, ?)", rows)
                        seen.add(key)
                        total += len(rows)
                db.execute("INSERT INTO counts VALUES (?, ?, ?)", (source, len(seen), total))
                print(f"{SOURCES[source]}: {len(seen)} документов, {total} фрагментов", flush=True)
                if not seen:
                    raise ValueError(f"Пустой корпус: {SOURCES[source]}")
        scratch.replace(target)
    finally:
        scratch.unlink(missing_ok=True)


def open_index():
    if not INDEX.is_file():
        raise FileNotFoundError("Сначала выполните python lab4_index.py")
    return sqlite3.connect(f"{INDEX.as_uri()}?mode=ro", uri=True)


def counts():
    with closing(open_index()) as db:
        return db.execute("SELECT source, articles, chunks FROM counts").fetchall()


def retrieve(query, source, limit=6, expanded=False, title=None):
    terms = list(dict.fromkeys(
        t for t in re.findall(r"[^\W_]+", query.lower()) if t not in STOP and len(t) > 1
    ))[:16]
    if not terms and not title:
        return []
    def term(value):
        return f'"{value[:max(4, len(value) - 2)]}"*' if expanded and len(value) >= 5 else f'"{value}"'
    exact = " AND ".join(f'"{value}"' for value in terms)
    broad = " OR ".join(map(term, terms))
    selected = [source] if source in SOURCES else list(SOURCES)
    results = []
    with closing(open_index()) as db:
        for name in selected:
            seen = set()
            if title:
                phrase = " ".join(re.findall(r"[^\W_]+", title))
                if phrase:
                    title_match = f'title:"{phrase}"'
                    expressions = [f"{title_match} AND body:({broad})"] if expanded and broad else []
                    expressions.append(title_match)
                else:
                    expressions = []
            else:
                expressions = []
            expressions.extend([broad] if expanded else [exact, broad])
            expressions = list(dict.fromkeys(filter(None, expressions)))
            for priority, expression in enumerate(expressions):
                order = "CAST(part AS INTEGER), rank" if expression.startswith("title:") and " AND body:" not in expression else "rank"
                rows = db.execute(
                    f"SELECT title, body, article, url, part, bm25({name}, 4, 1) AS rank "
                    f"FROM {name} WHERE {name} MATCH ? ORDER BY {order} LIMIT ?",
                    (expression, limit * 8),
                )
                for title, body, key, url, part, rank in rows:
                    if key in seen:
                        continue
                    seen.add(key)
                    results.append(((priority, rank), Document(page_content=body, metadata={
                        "title": title, "source": name, "url": url,
                        "id": f"{name}:{key}:{part}", "score": round(-rank, 3),
                    })))
                    if len(seen) >= limit:
                        break
                if len(seen) >= limit:
                    break
    return [doc for _, doc in sorted(results, key=lambda pair: pair[0])[:limit]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path.home() / "Downloads")
    for source in SOURCES:
        parser.add_argument(f"--{source}", type=Path)
    args = parser.parse_args()
    build({source: getattr(args, source) or args.archives / file for source, file in FILES.items()})
