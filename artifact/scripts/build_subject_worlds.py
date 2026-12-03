#!/usr/bin/env python3
"""
Builds two isolated 12-definition Subject + SubjectMention Ontology-RAG worlds on PostgreSQL VirtualSet service
(preserving the original coarse-graph benchmark worlds untouched for strict paired baselines):
  1. MultiHop-RAG Subject-Ontology v3: world_id = "1d834574-1cb6-4682-aca9-2a1e83126a6b"
     (source base world: "0d834574-1cb6-4682-aca9-2a1e83126a6b")
  2. MuSiQue Subject-Ontology v3:      world_id = "17f68456-1eca-4b8e-a69b-413ae5f9774e"
     (source base world: "07f68456-1eca-4b8e-a69b-413ae5f9774e")

100% Corpus-Intrinsic & Zero-LLM Construction:
  - Copies identical Folder, FolderLink, Document, and Chunk rows (including exact precomputed
    768-dim `bge-base-en-v1.5` vectors) from the base world SQLite DB so Round-0 hybrid RRF
    seeds and chunk/document vectors match `flat` and `old_graph` bit-for-bit.
  - Deterministically extracts canonical `Subject` nodes (with aliases, acronyms, demonyms,
    stripped disambiguators, and surnames) and sentence-scoped `SubjectMention` edges
    (`PRIMARY` | `EXPLICIT` | `COREF` with `sentence_idx` and `salience`).
  - Wires high-precision `SHARED_ENTITY` / `EXPLICIT_REFERENCE` / `TEMPORAL_SEQUENCE`
    `DocumentLink` edges grounded in shared non-hub `Subject`s.
  - Embeds `Subject.summary` via loopback `bge-embedder` (`127.0.0.1:8081`) and populates
    SQLite BEFORE releasing/querying so `SQLiteRepository` caches all vectors cleanly.
"""
import argparse
import collections
import json
import math
import os
import re
import sqlite3
import time
import urllib.request

WORLD_ENTITIR_URL = os.environ.get("ENTITIR_APP_URL") or os.environ.get("ENTITIR_BASE_URL", "http://127.0.0.1:8093")
BGE_URL = os.environ.get("BGE_EMBED_URL", "http://127.0.0.1:8081/embed")
DATA_ROOT = os.environ.get("ENTITIR_WORLDS_DIR", "./data/worlds")

WORLDS = {
    "multihop": {
        "src_id": "0d834574-1cb6-4682-aca9-2a1e83126a6b",
        "dst_id": "multihop-subject-v4",
        "name": "Ontology-RAG MultiHop Subject Spine v4",
    },
    "musique": {
        "src_id": "07f68456-1eca-4b8e-a69b-413ae5f9774e",
        "dst_id": "musique-subject-v5",
        "name": "Ontology-RAG MuSiQue Subject Spine v5",
    },
}

DEMONYMS = {
    "polish": "Poland", "soviet": "Soviet Union", "ussr": "Soviet Union", "russian": "Russia",
    "french": "France", "german": "Germany", "british": "United Kingdom", "uk": "United Kingdom",
    "english": "England", "scottish": "Scotland", "irish": "Ireland", "spanish": "Spain",
    "italian": "Italy", "dutch": "Netherlands", "belgian": "Belgium", "swiss": "Switzerland",
    "austrian": "Austria", "swedish": "Sweden", "norwegian": "Norway", "danish": "Denmark",
    "finnish": "Finland", "greek": "Greece", "turkish": "Turkey", "egyptian": "Egypt",
    "israeli": "Israel", "saudi": "Saudi Arabia", "iranian": "Iran", "iraqi": "Iraq",
    "syrian": "Syria", "lebanese": "Lebanon", "indian": "India", "pakistani": "Pakistan",
    "chinese": "China", "japanese": "Japan", "korean": "Korea", "vietnamese": "Vietnam",
    "thai": "Thailand", "indonesian": "Indonesia", "filipino": "Philippines",
    "australian": "Australia", "canadian": "Canada", "mexican": "Mexico", "brazilian": "Brazil",
    "argentine": "Argentina", "hungarian": "Hungary", "czech": "Czech Republic",
    "romanian": "Romania", "ukrainian": "Ukraine", "portuguese": "Portugal",
    "american": "United States", "u.s.": "United States", "usa": "United States",
}

STOP_SUBJECTS = {
    "the", "this", "that", "these", "those", "there", "their", "they", "he", "she", "it",
    "his", "her", "its", "who", "what", "where", "when", "which", "while", "with", "from",
    "into", "over", "after", "before", "under", "about", "against", "between", "during",
    "without", "within", "along", "across", "however", "although", "because", "since",
    "though", "first", "second", "third", "last", "many", "some", "most", "other", "such",
    "each", "every", "both", "also", "only", "more", "january", "february", "march", "april",
    "may", "june", "july", "august", "september", "october", "november", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "million", "billion", "trillion", "in", "on", "at", "for", "of", "and", "to", "by", "as",
    "de", "la", "du", "von", "van", "del", "al", "&", "ceo", "cfo", "cto", "president",
    "root", "section", "chapter", "overview", "introduction", "summary", "background",
    "conclusion", "appendix", "notes", "table", "figure", "example", "true", "false",
    "said", "says", "according", "reported", "report", "reports", "year", "years", "week",
    "month", "today", "yesterday", "news", "article", "source", "author", "title", "passage",
}

SENT_RE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)")
DISAMBIG_RE = re.compile(r"^(.+?)\s*\(([^)]{2,60})\)\s*$")
ACRONYM_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9&'\u2013-]+(?:\s+(?:of|the|for|&)\s+[A-Z][A-Za-z0-9&'\u2013-]+|\s+[A-Z][A-Za-z0-9&'\u2013-]+){1,5})\s*\(([A-Z][A-Z0-9-]{1,7})\)"
)
AKA_RE = re.compile(
    r"(?:also known as|formally(?: the)?|commonly known as|nicknamed|or simply|known as(?: the)?)\s+"
    r"([A-Za-z0-9'\u2013-]+(?:\s+(?:of|the|and|de|la|von|'s)\s+[A-Za-z0-9'\u2013-]+|\s+[A-Za-z0-9'\u2013-]+){0,4})",
    re.I,
)
CAP_SPAN_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9'\u2013.-]+(?:\s+(?:of|the|and|in|on|at|for|de|la|du|von|van|del|al|&)\s+"
    r"[A-Z][A-Za-z0-9'\u2013.-]+|\s+[A-Za-z0-9'\u2013.-]+){0,4})\b"
)
QUOTED_RE = re.compile(r'"([^"\n]{3,48})"')
ANAPHORA_RE = re.compile(
    r"(?i)\b(?:he|him|his|she|her|hers|it|its|they|them|their|"
    r"the\s+(?:company|firm|startup|organization|agency|commission|bank|exchange|platform|"
    r"service|club|team|band|film|movie|album|song|book|novel|city|town|county|island|"
    r"university|school|executive|ceo|founder|president|director|author|singer|actor|player))\b"
)


def spine_definitions():
    return [
        {"class": "FolderKind", "class type": "enum", "values": ["ROOT", "CATEGORY", "SOURCE", "TOPIC_HUB"]},
        {"class": "FolderLinkKind", "class type": "enum", "values": ["SHARED_ENTITY_HUB", "CROSS_DOMAIN_TOPIC", "CROSS_REFERENCE", "TEMPORAL_CORRELATED"]},
        {"class": "DocLinkKind", "class type": "enum", "values": ["EXPLICIT_REFERENCE", "SHARED_ENTITY", "SAME_TOPIC_CROSS_FOLDER", "SAME_AUTHOR_TOPIC", "TEMPORAL_SEQUENCE", "SEMANTIC_COMPANION"]},
        {"class": "SubjectKind", "class type": "enum", "values": ["CONCEPT", "PERSON", "ORGANIZATION", "LOCATION", "PRODUCT_OR_SYSTEM", "POLICY_OR_CLAUSE", "EVENT"]},
        {"class": "MentionRole", "class type": "enum", "values": ["PRIMARY", "EXPLICIT", "COREF"]},
        {
            "class": "Folder", "class type": "entity", "plural": "Folders",
            "~create": True, "update": True, "delete": True,
            "folder_key": "String", "name": "String", "folder_path": "String", "kind": "FolderKind",
            "summary": "String", "folder_vector": "Vector", "~embed": {"folder_vector": "summary"},
            "parent": "Folder?",
            "<children": "[Folder|parent]", "<documents": "[Document|folder]",
            "<outgoing_folder_links": "[FolderLink|source_folder]", "<incoming_folder_links": "[FolderLink|target_folder]",
        },
        {
            "class": "FolderLink", "class type": "entity", "plural": "FolderLinks",
            "~create": True, "update": True, "delete": True,
            "source_folder": "Folder", "target_folder": "Folder", "link_kind": "FolderLinkKind",
            "weight": "Number", "shared_tags": "String",
        },
        {
            "class": "Document", "class type": "entity", "plural": "Documents",
            "~create": True, "update": True, "delete": True,
            "doc_key": "String", "title": "String", "file_path": "String",
            "summary": "String", "summary_vector": "Vector", "~embed": {"summary_vector": "summary"},
            "author": "String", "updated_date": "String", "updated_at": "Int", "tags": "String",
            "folder": "Folder",
            "<chunks": "[Chunk|document]",
            "<outgoing_doc_links": "[DocumentLink|source_doc]", "<incoming_doc_links": "[DocumentLink|target_doc]",
        },
        {
            "class": "DocumentLink", "class type": "entity", "plural": "DocumentLinks",
            "~create": True, "update": True, "delete": True,
            "source_doc": "Document", "target_doc": "Document", "link_kind": "DocLinkKind",
            "weight": "Number", "shared_tags": "String", "temporal_gap_days": "Int",
        },
        {
            "class": "Chunk", "class type": "entity", "plural": "Chunks",
            "~create": True, "update": True, "delete": True,
            "chunk_key": "String", "content": "String", "embed_text": "String",
            "chunk_vector": "Vector", "~embed": {"chunk_vector": "embed_text"},
            "chunk_index": "Int", "start_char": "Int", "end_char": "Int", "section_path": "String",
            "document": "Document", "prev_chunk": "Chunk?",
            "<next_chunks": "[Chunk|prev_chunk]", "<subject_mentions": "[SubjectMention|chunk]",
        },
        {
            "class": "Subject", "class type": "entity", "plural": "Subjects",
            "~create": True, "update": True, "delete": True,
            "subject_key": "String", "canonical_name": "String", "aliases": "String", "kind": "SubjectKind",
            "summary": "String", "subject_vector": "Vector", "~embed": {"subject_vector": "summary"},
            "<mentions": "[SubjectMention|subject]",
        },
        {
            "class": "SubjectMention", "class type": "entity", "plural": "SubjectMentions",
            "~create": True, "update": True, "delete": True,
            "subject": "Subject", "chunk": "Chunk",
            "role": "MentionRole", "sentence_idx": "Int", "salience": "Number",
        },
    ]


def post_json(url, payload, timeout=120):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_tool(tool_name, args):
    body = dict(args)
    body["_context"] = {"userId": "system"}
    return post_json(f"{WORLD_ENTITIR_URL}/api/tools/{tool_name}", body)


def embed_texts(texts, batch_size=128):
    out = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = post_json(BGE_URL, {"input": batch}, timeout=120)
        for item in resp["data"]:
            vec = item["embedding"]
            out.append("vec:[" + ",".join(f"{x:.5f}" for x in vec) + "]")
    return out


def clean_surface(s: str) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip())
    s = s.strip(" \t\n\r.,;:!?'\"[]{}")
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    elif "(" not in s:
        s = s.rstrip(")").strip()
    elif ")" not in s:
        s = s.lstrip("(").strip()
    s = re.sub(r"['’]s$", "", s)
    return s


def norm_key(s: str) -> str:
    c = clean_surface(s).lower()
    c = re.sub(r"^the\s+", "", c)
    c = re.sub(r"['’]s$", "", c)
    if c in DEMONYMS:
        c = DEMONYMS[c].lower()
    slug = re.sub(r"[^a-z0-9]+", "_", c).strip("_")
    return slug


def infer_kind(name: str) -> str:
    low = name.lower()
    if low in DEMONYMS or any(w in low for w in ("city", "county", "state", "island", "river", "province", "kingdom", "republic")):
        return "LOCATION"
    if any(w in low for w in ("inc", "corp", "llc", "ltd", "company", "bank", "commission", "department", "university", "college", "association", "party", "league", "club", "records", "studios", "times", "verge", "techcrunch", "fortune")):
        return "ORGANIZATION"
    if any(w in low for w in ("act", "law", "policy", "agreement", "treaty", "constitution", "amendment", "clause", "sla")):
        return "POLICY_OR_CLAUSE"
    if any(w in low for w in ("cup", "war", "battle", "awards", "olympics", "championship", "election", "festival")):
        return "EVENT"
    if any(w in low for w in ("gpt", "iphone", "android", "windows", "youtube", "twitter", "instagram", "threads", "chatgpt", "openai")):
        return "PRODUCT_OR_SYSTEM"
    parts = name.split()
    if 2 <= len(parts) <= 3 and all(p[:1].isupper() and p.isalpha() for p in parts):
        return "PERSON"
    return "CONCEPT"


def extract_spans(text: str):
    spans = []
    for m in CAP_SPAN_RE.finditer(text or ""):
        parts = clean_surface(m.group(1)).split()
        while parts and parts[0].lower() in STOP_SUBJECTS and parts[0].lower() not in DEMONYMS:
            parts.pop(0)
        while parts and parts[-1].lower() in STOP_SUBJECTS:
            parts.pop()
        if not parts:
            continue
        surf = " ".join(parts)
        low = surf.lower()
        if low in STOP_SUBJECTS or surf.isdigit():
            continue
        if len(parts) >= 2:
            spans.append(surf)
            if len(parts) >= 3:
                for sub in (" ".join(parts[-2:]), " ".join(parts[:2])):
                    if sub.lower() not in STOP_SUBJECTS and len(sub) >= 3:
                        spans.append(sub)
            for p in parts:
                pl = p.lower()
                if pl in DEMONYMS or (len(pl) >= 4 and pl not in STOP_SUBJECTS and p[0].isupper()):
                    spans.append(p)
        else:
            if low in DEMONYMS or len(surf) >= 4 or (2 <= len(surf) <= 5 and surf.isupper()):
                spans.append(surf)
    for mq in QUOTED_RE.finditer(text or ""):
        q = clean_surface(mq.group(1))
        if 3 <= len(q) <= 48 and q.lower() not in STOP_SUBJECTS:
            spans.append(q)
    return spans


def copy_table_matching_cols(src_conn, dst_conn, table_name):
    src_cols = [r[1] for r in src_conn.execute(f"PRAGMA table_info({table_name})")]
    dst_cols = [r[1] for r in dst_conn.execute(f"PRAGMA table_info({table_name})")]
    common = [c for c in dst_cols if c in src_cols]
    col_list = ", ".join(common)
    placeholders = ", ".join(["?"] * len(common))
    rows = src_conn.execute(f"SELECT {col_list} FROM {table_name} ORDER BY id ASC").fetchall()
    dst_conn.execute(f"DELETE FROM {table_name}")
    dst_conn.executemany(f"INSERT INTO {table_name} ({col_list}) VALUES ({placeholders})", rows)
    return len(rows)


def build_world(dataset: str):
    cfg = WORLDS[dataset]
    t0 = time.time()
    print(f"\n=== Building {dataset} Subject Spine world ({cfg['dst_id']}) ===", flush=True)

    # 1. Create world & apply 12-definition Spine (staging)
    res_create = call_tool("entitir_world_create", {
        "world_id": cfg["dst_id"],
        "name": cfg["name"],
        "description": f"12-definition Subject + SubjectMention Ontology-RAG world for {dataset}",
    })
    assert res_create.get("ok"), f"world_create failed: {res_create}"

    res_apply = call_tool("entitir_model_apply", {
        "world_id": cfg["dst_id"],
        "upsert": spine_definitions(),
        "build": True,
        "confirmed": True,
    })
    assert res_apply.get("ok"), f"model_apply failed: {res_apply}"
    print(f"  [1/5] Created & built 12-definition schema ({time.time()-t0:.1f}s)", flush=True)

    src_db = f"{DATA_ROOT}/{cfg['src_id']}/data.db"
    dst_db = f"{DATA_ROOT}/{cfg['dst_id']}/data.db"
    src_conn = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
    dst_conn = sqlite3.connect(dst_db)
    dst_conn.execute("PRAGMA journal_mode=WAL")
    dst_conn.execute("PRAGMA synchronous=NORMAL")

    # 2. Copy Folder, FolderLink, Document, Chunk (with identical vectors!)
    n_f = copy_table_matching_cols(src_conn, dst_conn, "folder")
    n_fl = copy_table_matching_cols(src_conn, dst_conn, "folderlink")
    n_d = copy_table_matching_cols(src_conn, dst_conn, "document")
    n_c = copy_table_matching_cols(src_conn, dst_conn, "chunk")
    dst_conn.commit()
    print(f"  [2/5] Copied base containers & vectors: folders={n_f}, folderLinks={n_fl}, docs={n_d}, chunks={n_c} ({time.time()-t0:.1f}s)", flush=True)

    docs = dst_conn.execute(
        "SELECT id, doc_key, title, summary, author, updated_at, tags FROM document ORDER BY id ASC"
    ).fetchall()
    chunks = dst_conn.execute(
        "SELECT id, document_id, chunk_key, content, chunk_index, section_path FROM chunk ORDER BY id ASC"
    ).fetchall()
    doc_by_id = {
        r[0]: {"id": r[0], "doc_key": r[1], "title": r[2] or "", "summary": r[3] or "", "author": r[4] or "", "updated_at": r[5] or 0, "tags": r[6] or ""}
        for r in docs
    }
    chunks_by_doc = collections.defaultdict(list)
    for r in chunks:
        chunks_by_doc[r[1]].append({
            "id": r[0], "doc_id": r[1], "chunk_key": r[2], "content": r[3] or "", "chunk_index": r[4] or 0, "section_path": r[5] or ""
        })

    # 3. Extract canonical Subjects & sentence-scoped / COREF SubjectMentions (100% corpus-intrinsic)
    subj_meta = {}          # skey -> {"canonical": str, "aliases": OrderedDict/set, "kind": str, "primary_docs": set, "doc_Sample": str}
    alias_to_skey = {}
    doc_primary_skeys = collections.defaultdict(list)

    def register_subject(raw_name: str, is_primary: bool = False, doc_title: str = "") -> str:
        clean = clean_surface(raw_name)
        if len(clean) < 2:
            return ""
        low = clean.lower()
        if low in STOP_SUBJECTS or clean.isdigit():
            return ""
        canonical = DEMONYMS.get(low, clean)
        skey = alias_to_skey.get(low) or norm_key(canonical)
        if not skey or len(skey) < 2 or skey in STOP_SUBJECTS:
            return ""
        entry = subj_meta.get(skey)
        if entry is None:
            entry = {
                "skey": skey,
                "canonical": canonical,
                "aliases": collections.OrderedDict([(canonical, True)]),
                "kind": "LOCATION" if low in DEMONYMS else infer_kind(canonical),
                "is_primary_any": False,
                "sample_title": doc_title,
            }
            subj_meta[skey] = entry
        entry["aliases"][clean] = True
        alias_to_skey[low] = skey
        alias_to_skey[canonical.lower()] = skey
        if is_primary:
            entry["is_primary_any"] = True
        return skey

    # Pass 3a: Primary subjects from Document titles, disambiguators, inline acronyms, and AKA clauses
    for doc_id, d in doc_by_id.items():
        title = clean_surface(d["title"])
        d_chunks = chunks_by_doc[doc_id]
        lead_text = d_chunks[0]["content"][:400] if d_chunks else ""
        if dataset == "musique":
            sk_full = register_subject(title, is_primary=True, doc_title=title)
            if sk_full:
                doc_primary_skeys[doc_id].append(sk_full)
            m_dis = DISAMBIG_RE.match(title)
            if m_dis:
                core_t, qual_t = clean_surface(m_dis.group(1)), clean_surface(m_dis.group(2))
                sk_core = register_subject(core_t, is_primary=True, doc_title=title)
                if sk_core:
                    subj_meta[sk_core]["aliases"][title] = True
                    if sk_core not in doc_primary_skeys[doc_id]:
                        doc_primary_skeys[doc_id].append(sk_core)
                for sp in extract_spans(qual_t):
                    register_subject(sp, is_primary=False, doc_title=title)
            for m_aka in AKA_RE.finditer(lead_text):
                aka = clean_surface(m_aka.group(1))
                if doc_primary_skeys[doc_id] and 2 <= len(aka) <= 48:
                    p_sk = doc_primary_skeys[doc_id][0]
                    subj_meta[p_sk]["aliases"][aka] = True
                    alias_to_skey[aka.lower()] = p_sk
        else:
            # MultiHop news articles: headline proper spans + explicit tags are primary subjects
            seen_p = set()
            for sp in extract_spans(title):
                sk = register_subject(sp, is_primary=True, doc_title=title)
                if sk and sk not in seen_p:
                    seen_p.add(sk)
                    doc_primary_skeys[doc_id].append(sk)
            for raw_tag in (d["tags"] or "").split(","):
                tg = clean_surface(raw_tag)
                if len(tg) >= 3:
                    sk = register_subject(tg, is_primary=(len(seen_p) < 3), doc_title=title)
                    if sk and len(seen_p) < 3 and sk not in seen_p:
                        seen_p.add(sk)
                        doc_primary_skeys[doc_id].append(sk)

        # Inline acronym definitions `Full Name (ACR)` across the document
        full_doc_txt = "\n".join(c["content"] for c in d_chunks)
        for m_acr in ACRONYM_RE.finditer(full_doc_txt):
            full_n, acr = clean_surface(m_acr.group(1)), clean_surface(m_acr.group(2))
            sk = register_subject(full_n, is_primary=False, doc_title=title)
            if sk and 2 <= len(acr) <= 7:
                subj_meta[sk]["aliases"][acr] = True
                alias_to_skey[acr.lower()] = sk

    # Pass 3b: Sentence-level EXPLICIT mentions + pronoun/definite-noun COREF inheritance
    raw_chunk_mentions = []  # (skey, chunk_id, doc_id, role, sentence_idx, salience)
    doc_freq = collections.Counter()

    for doc_id, d_chunks in chunks_by_doc.items():
        d_title = doc_by_id[doc_id]["title"]
        prim_keys = doc_primary_skeys[doc_id]
        seen_in_doc = set()
        prev_explicit = []

        # Track two-word person names in this doc so surname references resolve via COREF/alias
        surname_map = {}
        for sk in prim_keys:
            parts = subj_meta[sk]["canonical"].split()
            if len(parts) == 2 and len(parts[1]) >= 5 and parts[1][0].isupper():
                surname_map[parts[1].lower()] = sk

        for ci, ch in enumerate(d_chunks):
            cid = ch["id"]
            txt = ch["content"]
            sents = [m.group(0).strip() for m in SENT_RE.finditer(txt) if m.group(0).strip()]
            c_map = {}  # skey -> (role, sentence_idx, salience)

            # Anchor primary subjects on chunk 0 (and all chunks of Wikipedia passage docs)
            if ci == 0 or dataset == "musique":
                for pk in prim_keys:
                    c_map[pk] = ("PRIMARY", 0, 2.0)

            cur_explicit = []
            for si, s_txt in enumerate(sents):
                for sp in extract_spans(s_txt):
                    low = sp.lower()
                    if low in surname_map:
                        sk = surname_map[low]
                    else:
                        sk = register_subject(sp, is_primary=False, doc_title=d_title)
                    if not sk:
                        continue
                    if len( sp.split() ) == 2 and len(sp.split()[1]) >= 5:
                        surname_map.setdefault(sp.split()[1].lower(), sk)
                    is_prim = sk in prim_keys
                    role = "PRIMARY" if is_prim else "EXPLICIT"
                    sal = 2.0 if is_prim else (1.5 if si == 0 else 1.15)
                    prev_m = c_map.get(sk)
                    if prev_m is None or (role == "PRIMARY" and prev_m[0] != "PRIMARY"):
                        c_map[sk] = (role, si, sal)
                    if sk not in cur_explicit:
                        cur_explicit.append(sk)

            # Pronoun / definite-noun COREF inheritance for multi-chunk articles
            if ci > 0 and ANAPHORA_RE.search(txt):
                for pk in prim_keys[:3]:
                    if pk not in c_map:
                        c_map[pk] = ("COREF", -1, 0.85)
                for prev_sk in prev_explicit[:2]:
                    if prev_sk not in c_map:
                        c_map[prev_sk] = ("COREF", -1, 0.70)

            for sk, (role, s_idx, sal) in c_map.items():
                raw_chunk_mentions.append((sk, cid, doc_id, role, s_idx, sal))
                seen_in_doc.add(sk)
            if cur_explicit:
                prev_explicit = cur_explicit

        for sk in seen_in_doc:
            doc_freq[sk] += 1

    # Prune noisy single-occurrence lowercase/junk non-primary spans on MuSiQue while keeping ALL primary subjects & all multi-doc bridges!
    max_hub_df = max(250, int(0.55 * len(doc_by_id)))
    kept_skeys = set()
    for sk, meta in subj_meta.items():
        df = doc_freq[sk]
        if df == 0:
            continue
        if meta["is_primary_any"]:
            kept_skeys.add(sk)
        elif dataset == "multihop":
            if (df >= 2 and df <= max_hub_df) or (
                df == 1 and " " in meta["canonical"] and meta["canonical"][0].isupper()
                and all(p[0].isupper() for p in meta["canonical"].split() if len(p) >= 4)
            ):
                kept_skeys.add(sk)
        else:
            # On 11,656 Wikipedia passages: keep every primary subject + every subject appearing in >= 2 docs (bridge!) or multi-word proper entity
            if (df >= 2 and df <= 300) or (" " in meta["canonical"] and df == 1):
                kept_skeys.add(sk)

    ordered_skeys = sorted(kept_skeys)
    skey_to_id = {sk: idx + 1 for idx, sk in enumerate(ordered_skeys)}

    # Embed Subject summaries via local bge-embedder (for <= 4000 subjects) or salience-weighted BGE chunk-vector centroids
    subj_summaries = []
    for sk in ordered_skeys:
        meta = subj_meta[sk]
        aliases_list = list(meta["aliases"].keys())[:8]
        alias_str = ", ".join(aliases_list)
        subj_summaries.append(f"{meta['canonical']} ({meta['kind']}; aliases: {alias_str}) — {meta['sample_title']}")

    if len(ordered_skeys) <= 500:
        print(f"  [3/5] Extracted {len(ordered_skeys)} canonical Subjects; embedding via 127.0.0.1:8081...", flush=True)
        subj_vecs = embed_texts(subj_summaries, batch_size=128)
    else:
        import numpy as np
        print(f"  [3/5] Extracted {len(ordered_skeys)} canonical Subjects; computing salience-weighted 768d BGE centroids...", flush=True)
        cvec_rows = dst_conn.execute("SELECT id, chunk_vector FROM chunk WHERE chunk_vector IS NOT NULL").fetchall()
        cid_to_vec = {}
        for cid_v, vtxt in cvec_rows:
            if vtxt and vtxt.startswith("vec:["):
                cid_to_vec[cid_v] = np.fromstring(vtxt[5:-1], sep=",", dtype=np.float32)
        acc = np.zeros((len(ordered_skeys), 768), dtype=np.float32)
        for sk, cid, _doc_id, role, _s_idx, sal in raw_chunk_mentions:
            sid = skey_to_id.get(sk)
            if sid is None:
                continue
            cv = cid_to_vec.get(cid)
            if cv is not None and cv.shape[0] == 768:
                w = 2.5 if role == "PRIMARY" else (1.0 if role == "EXPLICIT" else 0.4)
                acc[sid - 1] += w * cv
        norms = np.linalg.norm(acc, axis=1, keepdims=True)
        norms[norms < 1e-8] = 1.0
        acc /= norms
        subj_vecs = ["vec:[" + ",".join(f"{float(x):.5f}" for x in row) + "]" for row in acc]

    dst_conn.execute("DELETE FROM subject")
    subject_rows = []
    for i, sk in enumerate(ordered_skeys):
        meta = subj_meta[sk]
        aliases_txt = " | ".join(list(meta["aliases"].keys())[:10])
        subject_rows.append((
            i + 1,
            f"subj:{sk}",
            meta["canonical"],
            aliases_txt,
            subj_summaries[i],
            subj_vecs[i],
            meta["kind"],
            "synced",
        ))
    dst_conn.executemany(
        "INSERT INTO subject (id, subject_key, canonical_name, aliases, summary, subject_vector, kind, sync_status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        subject_rows,
    )

    dst_conn.execute("DELETE FROM subjectmention")
    mention_rows = []
    mid = 0
    doc_explicit_skeys = collections.defaultdict(set)
    skey_primary_docs = collections.defaultdict(set)
    skey_all_docs = collections.defaultdict(set)

    for sk, cid, doc_id, role, s_idx, sal in raw_chunk_mentions:
        sid = skey_to_id.get(sk)
        if sid is None:
            continue
        # Skip ultra-hub non-primary EXPLICIT mentions so graph hops stay razor-sharp
        if role != "PRIMARY" and doc_freq[sk] > max_hub_df:
            continue
        mid += 1
        mention_rows.append((mid, sid, cid, role, int(s_idx), float(sal), "synced"))
        skey_all_docs[sk].add(doc_id)
        if role == "PRIMARY":
            skey_primary_docs[sk].add(doc_id)
        else:
            doc_explicit_skeys[doc_id].add(sk)

    dst_conn.executemany(
        "INSERT INTO subjectmention (id, subject_id, chunk_id, role, sentence_idx, salience, sync_status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        mention_rows,
    )
    print(f"  [4/5] Inserted {len(subject_rows)} Subjects & {len(mention_rows)} SubjectMentions ({time.time()-t0:.1f}s)", flush=True)

    # 4. Build upgraded Subject-grounded DocumentLinks (`EXPLICIT_REFERENCE` + `SHARED_ENTITY` + `TEMPORAL_SEQUENCE`)
    edge_map = {}  # (src_doc, dst_doc) -> (kind, weight, shared_names_list, gap_days)

    if dataset == "musique":
        # Direct mention -> PRIMARY subject doc (high-recall entity+alias+demonym wikilink) + rare shared Subject bridges
        for src_doc, exp_skeys in doc_explicit_skeys.items():
            for sk in exp_skeys:
                df = doc_freq[sk]
                w = round(min(0.98, 1.0 / math.log2(df + 2.0)), 4)
                cname = subj_meta[sk]["canonical"]
                for dst_doc in skey_primary_docs.get(sk, ()):
                    if dst_doc == src_doc:
                        continue
                    cur = edge_map.get((src_doc, dst_doc))
                    if cur is None:
                        edge_map[(src_doc, dst_doc)] = ["EXPLICIT_REFERENCE", w, [cname], 0]
                    else:
                        cur[1] = round(min(0.99, max(cur[1], w) + 0.05), 4)
                        if cname not in cur[2] and len(cur[2]) < 5:
                            cur[2].append(cname)
        # Rare shared Subject co-occurrence (df <= 10)
        for sk, dset in skey_all_docs.items():
            if 2 <= len(dset) <= 10:
                cname = subj_meta[sk]["canonical"]
                w = round(min(0.88, 0.85 / math.log2(len(dset) + 1.5)), 4)
                dlist = sorted(dset)
                for a in dlist:
                    for b in dlist:
                        if a == b:
                            continue
                        if (a, b) not in edge_map:
                            edge_map[(a, b)] = ["SHARED_ENTITY", w, [cname], 0]
    else:
        # MultiHop-RAG: Scoped Cross-Article Story Links (shared specific Subjects + temporal gap)
        pair_shared = collections.defaultdict(list)
        for sk, dset in skey_all_docs.items():
            if 2 <= len(dset) <= 25:
                dlist = sorted(dset)
                for i in range(len(dlist)):
                    for j in range(i + 1, len(dlist)):
                        pair_shared[(dlist[i], dlist[j])].append(sk)
        for (d1, d2), sks in pair_shared.items():
            min_df = min(doc_freq[s] for s in sks)
            if len(sks) < 2 and min_df > 6:
                continue
            t1, t2 = doc_by_id[d1]["updated_at"], doc_by_id[d2]["updated_at"]
            gap_days = abs(t1 - t2) // 86400 if (t1 and t2) else 0
            if gap_days > 60 and len(sks) < 3:
                continue
            idf_sum = sum(1.0 / math.log2(doc_freq[s] + 1.5) for s in sks)
            w = round(min(0.98, 0.42 + 0.22 * idf_sum), 4)
            names = [subj_meta[s]["canonical"] for s in sks[:5]]
            if t1 and t2 and t1 != t2 and gap_days <= 30:
                older, newer = (d1, d2) if t1 < t2 else (d2, d1)
                edge_map[(older, newer)] = ["TEMPORAL_SEQUENCE", w, names, gap_days]
                edge_map[(newer, older)] = ["SHARED_ENTITY", round(w * 0.95, 4), names, gap_days]
            else:
                edge_map[(d1, d2)] = ["SHARED_ENTITY", w, names, gap_days]
                edge_map[(d2, d1)] = ["SHARED_ENTITY", w, names, gap_days]

    by_src = collections.defaultdict(list)
    for (s_doc, t_doc), (kind, w, names, gap) in edge_map.items():
        by_src[s_doc].append((s_doc, t_doc, kind, w, ", ".join(names), int(gap)))

    doclink_rows = []
    lid = 0
    for s_doc, elist in by_src.items():
        elist.sort(key=lambda x: -x[3])
        for s_d, t_d, kind, w, tags_str, gap in elist[:25]:
            lid += 1
            doclink_rows.append((lid, s_d, t_d, float(w), tags_str, gap, kind, "synced"))

    dst_conn.execute("DELETE FROM documentlink")
    dst_conn.executemany(
        "INSERT INTO documentlink (id, source_doc_id, target_doc_id, weight, shared_tags, temporal_gap_days, link_kind, sync_status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        doclink_rows,
    )
    dst_conn.commit()
    src_conn.close()
    dst_conn.close()

    # 5. Release to production & run live VirtualSet verification!
    rel = call_tool("entitir_world_release", {"world_id": cfg["dst_id"], "confirmed": True})
    assert rel.get("ok"), f"world_release failed: {rel}"

    counts = call_tool("entitir_data_eval", {
        "world_id": cfg["dst_id"],
        "env": "production",
        "expression": "[folders.count(), documents.count(), chunks.count(), subjects.count(), subjectMentions.count(), documentLinks.count()]",
    })
    probe_q = "OpenAI Sam Altman" if dataset == "multihop" else "Polish Stanton Moore"
    subj_probe = call_tool("entitir_data_eval", {
        "world_id": cfg["dst_id"],
        "env": "production",
        "expression": (
            f'subjects.fts(s -> [s.canonical_name, s.aliases, s.summary])("{probe_q}")'
            f'.nearest(s -> s.subject_vector)("{probe_q}").take(4)'
            '.map(s -> [s.subject_key, s.canonical_name, s.aliases, s.kind]).to_list()'
        ),
    })
    print(f"  [5/5] Released & verified in {time.time()-t0:.1f}s!")
    print("        Counts [F, D, C, S, SM, DL]:", counts.get("display") or counts.get("result"))
    print("        Live Subject RRF probe:", (subj_probe.get("display") or subj_probe.get("result") or "")[:300])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["multihop", "musique", "both"], default="both")
    args = ap.parse_args()
    targets = ["multihop", "musique"] if args.dataset == "both" else [args.dataset]
    for ds in targets:
        build_world(ds)


if __name__ == "__main__":
    main()
