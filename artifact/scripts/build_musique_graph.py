import gzip, json, math, os, random, re, sqlite3, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def encode_shard(args):
    import os, torch
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    from transformers import AutoTokenizer, AutoModel
    shard_id, texts, is_query = args
    local_only = os.environ.get("HF_LOCAL_FILES_ONLY", "0") == "1"
    model_id = os.environ.get("BGE_EMBED_MODEL", "BAAI/bge-base-en-v1.5")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
    enc = AutoModel.from_pretrained(model_id, local_files_only=local_only).eval()
    prefix = "Represent this sentence for searching relevant passages: " if is_query else ""
    vecs = []
    bs = 64
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            batch = [prefix + t for t in texts[i:i+bs]]
            inp = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
            out = enc(**inp)
            emb = torch.nn.functional.normalize(out.last_hidden_state[:, 0], p=2, dim=1)
            vecs.append(emb.numpy().astype(np.float32))
    return shard_id, np.vstack(vecs)

if __name__ == "__main__":
    t0 = time.time()
    qs = json.load(gzip.open(Path(__file__).resolve().parents[1] / "benchmarks/musique_1000.json.gz", "rt", encoding="utf-8"))
    cp = json.load(gzip.open(Path(__file__).resolve().parents[1] / "benchmarks/musique_corpus_11656.json.gz", "rt", encoding="utf-8"))

    title_to_doc_idx = {}
    docs, chunks = [], []
    for ci, item in enumerate(cp):
        title, text = item["title"], item["text"]
        if title not in title_to_doc_idx:
            di = len(docs)
            title_to_doc_idx[title] = di
            docs.append({"id": di + 1, "doc_key": f"doc:{di:05d}", "title": title, "summary": f"{title}: {text[:360]}", "chunks": []})
        di = title_to_doc_idx[title]
        c_idx_in_doc = len(docs[di]["chunks"])
        prev_chunk_id = docs[di]["chunks"][-1] if c_idx_in_doc > 0 else None
        chunk_id = ci + 1
        docs[di]["chunks"].append(chunk_id)
        chunks.append({
            "id": chunk_id, "chunk_key": f"p:{ci:05d}", "doc_id": di + 1, "doc_idx": di,
            "title": title, "content": text, "embed_text": f"Title: {title}\nPassage: {text}",
            "chunk_index": c_idx_in_doc, "prev_chunk_id": prev_chunk_id
        })

    GENERIC_TITLES = {"United States", "United Kingdom", "New York", "World War II", "World War I", "English", "France", "Germany", "India", "China", "Canada", "Australia", "California", "London"}
    first_word_map = {}
    for di, d in enumerate(docs):
        t = d["title"].strip()
        if len(t) < 4: continue
        m = re.match(r"[A-Za-z0-9]+", t)
        if not m: continue
        first_word_map.setdefault(m.group(0).lower(), []).append((t, t.lower(), di))
    for fw in first_word_map:
        first_word_map[fw].sort(key=lambda x: -len(x[0]))

    raw_edges = []
    in_df = [0] * len(docs)
    for ch in chunks:
        src_di = ch["doc_idx"]
        txt, txt_low = ch["content"], ch["content"].lower()
        seen_targets = set()
        for m in re.finditer(r"\b[A-Za-z0-9]+", txt_low):
            cand_list = first_word_map.get(m.group(0))
            if not cand_list: continue
            pos = m.start()
            for orig_t, low_t, dst_di in cand_list:
                if dst_di == src_di or dst_di in seen_targets: continue
                end_pos = pos + len(low_t)
                if end_pos <= len(txt_low) and txt_low[pos:end_pos] == low_t:
                    if end_pos < len(txt_low) and txt_low[end_pos].isalnum(): continue
                    if " " not in orig_t and txt[pos:end_pos] != orig_t: continue
                    seen_targets.add(dst_di)
                    raw_edges.append((src_di, dst_di, orig_t))
                    break

    dedup_edges = {}
    for s, t, title_str in raw_edges:
        if (s, t) not in dedup_edges:
            dedup_edges[(s, t)] = title_str
            in_df[t] += 1

    doc_links, doc_out_tags = [], [[] for _ in range(len(docs))]
    for (s, t), title_str in dedup_edges.items():
        w = min(0.98, round(1.0 / math.log2(in_df[t] + 2.2), 4))
        if w < 0.18 and title_str in GENERIC_TITLES: continue
        doc_links.append((s + 1, t + 1, "EXPLICIT_REFERENCE", w, title_str, 0))
        if len(doc_out_tags[s]) < 12: doc_out_tags[s].append(title_str)

    by_src = {}
    for e in doc_links: by_src.setdefault(e[0], []).append(e)
    pruned_links = []
    for elist in by_src.values():
        elist.sort(key=lambda x: -x[3])
        pruned_links.extend(elist[:25])
    print(f"[MP 1/3] Graph built: {len(docs)} docs, {len(chunks)} chunks, {len(pruned_links)} links ({time.time()-t0:.1f}s)", flush=True)

    text_to_chunk_key = {(ch["title"], ch["content"]): ch["chunk_key"] for ch in chunks}
    by_hop = {"2hop": [], "3hop": [], "4hop": []}
    for qi, q in enumerate(qs):
        qid = q["id"]
        hp = qid.split("__")[0]
        ht = "2hop" if hp.startswith("2hop") else ("3hop" if hp.startswith("3hop") else "4hop")
        gold_keys = [text_to_chunk_key[(p["title"], p["paragraph_text"])] for p in q["paragraphs"] if p.get("is_supporting") and (p["title"], p["paragraph_text"]) in text_to_chunk_key]
        by_hop[ht].append({"qi": qi, "qid": qid, "hop_type": ht, "question": q["question"], "gold_answer": q["answer"], "aliases": q.get("answer_aliases") or [], "gold_passages": gold_keys})

    rng = random.Random(20261124)
    sampled_qs = []
    for ht in ["2hop", "3hop", "4hop"]:
        pool = list(by_hop[ht])
        rng.shuffle(pool)
        sampled_qs.extend(sorted(pool[:40], key=lambda x: x["qi"]))

    all_chunk_texts = [f"{c['title']}: {c['content']}" for c in chunks]
    n_workers = 6
    shard_size = math.ceil(len(all_chunk_texts) / n_workers)
    shards = [(w, all_chunk_texts[w*shard_size:(w+1)*shard_size], False) for w in range(n_workers)]

    print(f"[MP 2/3] Encoding 11,656 chunks across {n_workers} parallel CPU processes...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res = list(ex.map(encode_shard, shards))
    res.sort(key=lambda x: x[0])
    chunk_vecs = np.vstack([r[1] for r in res])
    _, q_vecs = encode_shard((99, [q["question"] for q in sampled_qs], True))
    print(f"[MP 2/3] Encoded all 11,656 chunks + 120 queries in {time.time()-t0:.1f}s!", flush=True)

    doc_vecs = np.zeros((len(docs), chunk_vecs.shape[1]), dtype=np.float32)
    doc_cnts = np.zeros(len(docs), dtype=np.float32)
    for ci, ch in enumerate(chunks):
        di = ch["doc_idx"]
        doc_vecs[di] += chunk_vecs[ci]
        doc_cnts[di] += 1.0
    doc_vecs /= np.maximum(doc_cnts[:, None], 1.0)
    doc_vecs /= np.maximum(np.linalg.norm(doc_vecs, axis=1, keepdims=True), 1e-8)

    chunk_sims = q_vecs @ chunk_vecs.T
    doc_sims = q_vecs @ doc_vecs.T
    doc_max_chunk = np.full((len(sampled_qs), len(docs)), -1.0, dtype=np.float32)
    for ci, ch in enumerate(chunks):
        np.maximum(doc_max_chunk[:, ch["doc_idx"]], chunk_sims[:, ci], out=doc_max_chunk[:, ch["doc_idx"]])
    seed_doc_score = 0.45 * doc_sims + 0.55 * doc_max_chunk

    for idx, q in enumerate(sampled_qs):
        top_doc_idxs = np.argsort(-seed_doc_score[idx])[:8]
        q["seed_docs"] = [{"doc_key": docs[int(di)]["doc_key"], "title": docs[int(di)]["title"], "score": round(float(seed_doc_score[idx, int(di)]), 4)} for di in top_doc_idxs]
        top_chunk_idxs = np.argsort(-chunk_sims[idx])[:10]
        q["m1_flat_top10"] = [{"chunk_key": chunks[int(ci)]["chunk_key"], "doc_key": docs[chunks[int(ci)]["doc_idx"]]["doc_key"], "title": chunks[int(ci)]["title"], "content": chunks[int(ci)]["content"], "score": round(float(chunk_sims[idx, int(ci)]), 4)} for ci in top_chunk_idxs]

    fix_dir = str(Path(__file__).resolve().parents[1] / "work/musique_fixtures")
    os.makedirs(fix_dir, exist_ok=True)
    sqlite_path = os.path.join(fix_dir, "musique-spine-v2.db")
    if os.path.exists(sqlite_path): os.remove(sqlite_path)

    conn = sqlite3.connect(sqlite_path)
    cur = conn.cursor()
    cur.executescript("""
    CREATE TABLE folder (id INTEGER PRIMARY KEY AUTOINCREMENT, folder_key TEXT, name TEXT, folder_path TEXT, kind TEXT, summary TEXT, folder_vector TEXT, _parent INTEGER);
    CREATE TABLE folderlink (id INTEGER PRIMARY KEY AUTOINCREMENT, _source_folder INTEGER, _target_folder INTEGER, link_kind TEXT, weight REAL, shared_tags TEXT);
    CREATE TABLE document (id INTEGER PRIMARY KEY AUTOINCREMENT, doc_key TEXT, title TEXT, file_path TEXT, summary TEXT, summary_vector TEXT, author TEXT, updated_date TEXT, updated_at INTEGER, tags TEXT, _folder INTEGER);
    CREATE TABLE documentlink (id INTEGER PRIMARY KEY AUTOINCREMENT, _source_doc INTEGER, _target_doc INTEGER, link_kind TEXT, weight REAL, shared_tags TEXT, temporal_gap_days INTEGER);
    CREATE TABLE chunk (id INTEGER PRIMARY KEY AUTOINCREMENT, chunk_key TEXT, content TEXT, embed_text TEXT, chunk_vector TEXT, chunk_index INTEGER, start_char INTEGER, end_char INTEGER, section_path TEXT, tags TEXT, _document INTEGER, _prev_chunk INTEGER);
    CREATE INDEX idx_doc_key ON document(doc_key);
    CREATE INDEX idx_doc_title ON document(title);
    CREATE INDEX idx_doclink_src ON documentlink(_source_doc);
    CREATE INDEX idx_doclink_dst ON documentlink(_target_doc);
    CREATE INDEX idx_chunk_doc ON chunk(_document);
    CREATE INDEX idx_chunk_key ON chunk(chunk_key);
    """)
    cur.execute("INSERT INTO folder (id, folder_key, name, folder_path, kind, summary, folder_vector, _parent) VALUES (1, 'fld:root', 'Wikipedia', '/wikipedia', 'ROOT', 'Official HippoRAG MuSiQue Wikipedia Corpus', '[]', NULL)")
    cur.executemany("INSERT INTO document (id, doc_key, title, file_path, summary, summary_vector, author, updated_date, updated_at, tags, _folder) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    [(d["id"], d["doc_key"], d["title"], f"/wikipedia/{d['doc_key']}", d["summary"], "[]", "Wikipedia", "2024-01-01", 1704067200, ", ".join(doc_out_tags[di][:8]), 1) for di, d in enumerate(docs)])
    cur.executemany("INSERT INTO documentlink (_source_doc, _target_doc, link_kind, weight, shared_tags, temporal_gap_days) VALUES (?,?,?,?,?,?)", pruned_links)
    cur.executemany("INSERT INTO chunk (id, chunk_key, content, embed_text, chunk_vector, chunk_index, start_char, end_char, section_path, tags, _document, _prev_chunk) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(ch["id"], ch["chunk_key"], ch["content"], ch["embed_text"], "[]", ch["chunk_index"], 0, len(ch["content"]), ch["title"], ch["title"], ch["doc_id"], ch["prev_chunk_id"]) for ch in chunks])
    conn.commit()
    conn.close()

    json_path = os.path.join(fix_dir, "musique-ablation-n120-fixture.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "benchmark": "HippoRAG Official MuSiQue Stratified Hop-Tag Ablation Fixture",
            "seed": 20261124,
            "embedder": "BAAI/bge-base-en-v1.5 (109M, 768d, zero-leakage)",
            "indexing_llm_calls": 0,
            "world_counts": {"documents": len(docs), "chunks": len(chunks), "document_links": len(pruned_links)},
            "n_sampled": len(sampled_qs),
            "queries": sampled_qs
        }, f, ensure_ascii=False, indent=2)
    print(f"[MP 3/3] ALL DONE in {time.time()-t0:.1f}s!", flush=True)
