#!/usr/bin/env python3
"""
Exp B3: Direct Mechanistic Delta_ent Logit Audit (Observation 2 Verification)
=============================================================================
Measures real entity-masked baseline logits z_base(q, c), surface-entity match
shifts Delta_ent(q, c) = z_CE(q, c) - z_base(q, c), unconditioned Hop-2 vs.
Hop-1-distractor inversion rate, and bridge-sentence q_prov restoration rate
using the exact production BAAI/bge-reranker-v2-m3-int8 service (:18119).
"""
from __future__ import annotations

import collections
import gzip
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import psycopg2
import spacy

BASE_DIR = Path(os.environ.get("TKDE_STEP2_DIR", str(Path(__file__).resolve().parents[1])))
BENCH_DIR = BASE_DIR / "benchmarks"
RES_DIR = BASE_DIR / "results"
sys.path.insert(0, str(BASE_DIR / "scripts"))

from eval_live_option_a import gold_indices
from run_ccfa_upgrade_suite import paired_bootstrap_pvalue

BGE_BASE = os.environ.get("TKDE_BGE_URL", "http://127.0.0.1:18119")
PG_DSN = os.environ.get("TKDE_PG_DSN", "host=127.0.0.1 port=5432 dbname=tkde_bench user=tkde_bench password=tkde_bench")


def rerank_pairs(queries: list[str], documents: list[str]) -> list[float]:
    out = []
    bs = 64
    for i in range(0, len(queries), bs):
        payload = json.dumps({"queries": queries[i : i + bs], "documents": documents[i : i + bs]}).encode("utf-8")
        req = urllib.request.Request(f"{BGE_BASE}/v1/rerank", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            obj = json.loads(r.read().decode("utf-8"))
        out.extend(float(x) for x in obj["logits"])
    return out


def embed_texts(texts: list[str]) -> np.ndarray:
    vecs = []
    bs = 64
    for i in range(0, len(texts), bs):
        payload = json.dumps({"model": "BAAI/bge-base-en-v1.5", "input": texts[i : i + bs]}).encode("utf-8")
        req = urllib.request.Request(f"{BGE_BASE}/v1/embeddings", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            obj = json.loads(r.read().decode("utf-8"))
        for row in obj["data"]:
            vecs.append(row["embedding"])
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def mask_entities(text: str, nlp, extra_spans: list[str]) -> str:
    doc = nlp(text)
    spans = []
    for ent in doc.ents:
        if ent.label_ not in ("ORDINAL", "CARDINAL"):
            spans.append(ent.text)
    for sp in extra_spans:
        if sp and len(sp) >= 3:
            spans.append(sp)
    spans = sorted(set(spans), key=len, reverse=True)
    masked = text
    for sp in spans:
        if len(sp.strip()) >= 2:
            masked = re.sub(re.escape(sp), "[ENTITY]", masked, flags=re.IGNORECASE)
    return masked


def find_bridge_sentence(src_text: str, subject_name: str) -> str:
    sents = re.split(r"(?<=[.!?])\s+", (src_text or "").strip())
    sl = subject_name.lower()
    for s in sents:
        if sl in s.lower():
            return s.strip()[:260]
    return (sents[0] if sents else src_text or "")[:260]


def main():
    t0 = time.time()
    nlp = spacy.load("en_core_web_sm")
    conn = psycopg2.connect(PG_DSN)

    ds_specs = [
        ("musique", "w_musique_subject_v5", "musique_corpus_11656.json.gz", "musique_1000.json.gz"),
        ("2wiki", "w_2wikimultihopqa_subject_v4", "2wikimultihopqa_corpus.json.gz", "2wikimultihopqa.json.gz"),
        ("hotpot", "w_hotpotqa_subject_v4", "hotpotqa_corpus.json.gz", "hotpotqa.json.gz"),
    ]

    all_cases = []
    per_ds_summary = {}

    for ds, schema, cf, qf in ds_specs:
        print(f"[B3-DELTA-ENT][{ds}] Loading corpus, mentions, and vectors from {schema}...", flush=True)
        corpus = json.load(gzip.open(BENCH_DIR / cf, "rt", encoding="utf-8"))
        qs = json.load(gzip.open(BENCH_DIR / qf, "rt", encoding="utf-8"))[:100]
        title2idxs = collections.defaultdict(list)
        ck_map = {}
        for idx, item in enumerate(corpus):
            t = (item.get("title") or "").strip()
            txt = (item.get("text") or item.get("paragraph_text") or "").strip()
            body = txt[len(t) + 1 :].strip() if txt.startswith(t + "\n") else txt
            title2idxs[t].append(idx)
            ck_map[(t, body[:120])] = idx
            ck_map[(t, txt[:120])] = idx
        golds = [sorted(gold_indices(q, title2idxs, ck_map)) for q in qs]

        cur = conn.cursor()
        cur.execute(
            f"SELECT c.id, c.chunk_key, d.title, c.section_path, c.content, c.chunk_vector::text "
            f"FROM {schema}.chunk c JOIN {schema}.document d ON c.document_id = d.id ORDER BY c.id"
        )
        cid_to_pidx = {}
        pidx_to_meta = {}
        vecs_list = []
        pidx_order = []
        for cid, ckey, title, spath, content, vtxt in cur.fetchall():
            if not ckey or ":" not in ckey:
                continue
            pidx = int(ckey.split(":", 1)[1].split("#", 1)[0])
            cid_to_pidx[cid] = pidx
            pidx_to_meta[pidx] = {"title": title or "", "section_path": spath or "", "content": content or ""}
            if vtxt:
                arr = np.fromstring(vtxt.strip("[]"), sep=",", dtype=np.float32)
                nrm = np.linalg.norm(arr)
                vecs_list.append(arr / max(nrm, 1e-12))
                pidx_order.append(pidx)
        cmat = np.vstack(vecs_list)

        cur.execute(f"SELECT id, canonical_name FROM {schema}.subject")
        subj_name = {sid: (nm or "").strip() for sid, nm in cur.fetchall()}

        cur.execute(f"SELECT subject_id, chunk_id, salience FROM {schema}.subjectmention")
        primary_of_pidx = collections.defaultdict(set)
        mentions_of_pidx = collections.defaultdict(set)
        for sid, cid, sal in cur.fetchall():
            pidx = cid_to_pidx.get(cid)
            if pidx is None:
                continue
            mentions_of_pidx[pidx].add(sid)
            if sal is not None and float(sal) >= 1.9:
                primary_of_pidx[pidx].add(sid)
        cur.close()

        q_vecs = embed_texts([q["question"] for q in qs])
        sims = q_vecs @ cmat.T

        ds_cases = []
        for qi, qobj in enumerate(qs):
            q = qobj["question"]
            ql = q.lower()
            gset = set(golds[qi])
            if len(gset) < 2:
                continue

            # Partition gold passages into Hop-1 (title or primary subject stated in q) vs hidden-bridge Hop-2 (NOT in q)
            hop1_golds = []
            hop2_golds = []
            for gp in sorted(gset):
                meta = pidx_to_meta.get(gp)
                if not meta:
                    continue
                tl = re.sub(r"\s*\([^)]*\)\s*$", "", meta["title"]).strip().lower()
                in_q = bool(tl and len(tl) >= 3 and tl in ql)
                if in_q:
                    hop1_golds.append(gp)
                else:
                    hop2_golds.append(gp)
            if not hop2_golds:
                continue

            # Find a Hop-2 gold c2* linked via shared SubjectMention u* from another gold passage c1*
            chosen_pair = None
            src_pool = hop1_golds if hop1_golds else [g for g in sorted(gset) if g not in hop2_golds]
            if not src_pool:
                src_pool = sorted(gset)
            for c2 in hop2_golds:
                c2_prim = primary_of_pidx[c2]
                for c1 in src_pool:
                    if c1 == c2:
                        continue
                    bridges = [s for s in (mentions_of_pidx[c1] & c2_prim) if subj_name.get(s) and subj_name[s].lower() not in ql]
                    if not bridges:
                        bridges = [s for s in (mentions_of_pidx[c1] & mentions_of_pidx[c2]) if subj_name.get(s) and subj_name[s].lower() not in ql]
                    if bridges:
                        chosen_pair = (c1, c2, bridges[0])
                        break
                if chosen_pair:
                    break
            if not chosen_pair:
                continue

            c1, c2, bridge_sid = chosen_pair
            bridge_name = subj_name[bridge_sid]

            # Find strongest non-gold Hop-1 distractor c_dist in top-25 dense candidates that shares a query entity
            q_doc = nlp(q)
            q_ents = [e.text.lower() for e in q_doc.ents if e.label_ not in ("ORDINAL", "CARDINAL") and len(e.text) >= 3]
            top_idx = np.argsort(-sims[qi])[:30]
            c_dist = None
            for pos in top_idx:
                cand_p = pidx_order[int(pos)]
                if cand_p in gset:
                    continue
                cm = pidx_to_meta[cand_p]
                ct_low = (cm["title"] + " " + cm["content"]).lower()
                if any(e in ct_low for e in q_ents) or any(
                    subj_name.get(s, "").lower() in ql and len(subj_name.get(s, "")) >= 3
                    for s in primary_of_pidx[cand_p]
                ):
                    c_dist = cand_p
                    break
            if c_dist is None:
                # Fallback: top non-gold dense candidate
                for pos in top_idx:
                    cand_p = pidx_order[int(pos)]
                    if cand_p not in gset:
                        c_dist = cand_p
                        break
            if c_dist is None:
                continue

            m_c1 = pidx_to_meta[c1]
            m_c2 = pidx_to_meta[c2]
            m_cd = pidx_to_meta[c_dist]
            bsent = find_bridge_sentence(m_c1["content"], bridge_name)
            prov = f"{m_c1['title']}: {bsent}"
            q_prov = f"{q} [Bridge context | {prov}]"

            extra_spans = [subj_name.get(s, "") for s in (primary_of_pidx[c1] | primary_of_pidx[c_dist] | {bridge_sid}) if len(subj_name.get(s, "")) >= 3]
            q_masked = mask_entities(q, nlp, extra_spans)
            q_prov_masked = mask_entities(q_prov, nlp, extra_spans)

            doc_c2 = f"{m_c2['title']} | {m_c2['section_path']}\n{m_c2['content']}"
            doc_cd = f"{m_cd['title']} | {m_cd['section_path']}\n{m_cd['content']}"

            ds_cases.append({
                "ds": ds,
                "idx": qi,
                "q": q,
                "q_masked": q_masked,
                "q_prov": q_prov,
                "q_prov_masked": q_prov_masked,
                "bridge": bridge_name,
                "doc_c2": doc_c2,
                "doc_cd": doc_cd,
            })

        # Batch-score all 6 logit probes per hidden-bridge case via exact production bge-reranker-v2-m3-int8
        q_list, d_list = [], []
        for cs in ds_cases:
            q_list.extend([cs["q"], cs["q_masked"], cs["q"], cs["q_masked"], cs["q_prov"], cs["q_prov_masked"]])
            d_list.extend([cs["doc_c2"], cs["doc_c2"], cs["doc_cd"], cs["doc_cd"], cs["doc_c2"], cs["doc_c2"]])
        logits = rerank_pairs(q_list, d_list) if q_list else []

        for k, cs in enumerate(ds_cases):
            z_q_c2, zb_q_c2, z_q_cd, zb_q_cd, z_qp_c2, zb_qp_c2 = logits[6 * k : 6 * k + 6]
            cs["z_q_c2"] = z_q_c2
            cs["z_base_c2"] = zb_q_c2
            cs["delta_ent_c2"] = z_q_c2 - zb_q_c2
            cs["z_q_cd"] = z_q_cd
            cs["z_base_cd"] = zb_q_cd
            cs["delta_ent_cd"] = z_q_cd - zb_q_cd
            cs["z_qprov_c2"] = z_qp_c2
            cs["z_base_qprov_c2"] = zb_qp_c2
            cs["delta_ent_qprov_c2"] = z_qp_c2 - zb_qp_c2
            cs["inverted_uncond"] = 1.0 if z_q_cd > z_q_c2 else 0.0
            cs["restored_prov"] = 1.0 if (z_q_cd > z_q_c2 and z_qp_c2 > z_q_cd) else 0.0
            cs["c2_beats_cd_uncond"] = 1.0 if z_q_c2 > z_q_cd else 0.0
            cs["c2_beats_cd_prov"] = 1.0 if max(z_q_c2, z_qp_c2) > z_q_cd else 0.0
            # Drop large text blobs before storing compact summary
            for tk in ("doc_c2", "doc_cd", "q_masked", "q_prov_masked"):
                cs.pop(tk, None)
        all_cases.extend(ds_cases)

        def agg(rows):
            n = len(rows)
            inv_rows = [r for r in rows if r["inverted_uncond"] > 0.5]
            return {
                "n_hidden_bridge_pairs": n,
                "mean_z_q_c2": round(sum(r["z_q_c2"] for r in rows) / n, 3),
                "mean_z_q_cd": round(sum(r["z_q_cd"] for r in rows) / n, 3),
                "mean_z_qprov_c2": round(sum(r["z_qprov_c2"] for r in rows) / n, 3),
                "mean_logit_lift_qprov": round(sum(r["z_qprov_c2"] - r["z_q_c2"] for r in rows) / n, 3),
                "mean_z_base_c2": round(sum(r["z_base_c2"] for r in rows) / n, 3),
                "mean_z_base_cd": round(sum(r["z_base_cd"] for r in rows) / n, 3),
                "mean_delta_ent_c2": round(sum(r["delta_ent_c2"] for r in rows) / n, 3),
                "mean_delta_ent_cd": round(sum(r["delta_ent_cd"] for r in rows) / n, 3),
                "mean_delta_ent_gap_cd_minus_c2": round(sum(r["delta_ent_cd"] - r["delta_ent_c2"] for r in rows) / n, 3),
                "mean_delta_ent_qprov_c2": round(sum(r["delta_ent_qprov_c2"] for r in rows) / n, 3),
                "p_delta_ent_gap": round(paired_bootstrap_pvalue([r["delta_ent_c2"] for r in rows], [r["delta_ent_cd"] for r in rows], 10000, 42), 4),
                "p_qprov_logit_lift": round(paired_bootstrap_pvalue([r["z_q_c2"] for r in rows], [r["z_qprov_c2"] for r in rows], 10000, 42), 4),
                "uncond_inversion_rate_pct": round(len(inv_rows) / n * 100.0, 2),
                "n_inverted": len(inv_rows),
                "restored_of_inverted_pct": round(sum(r["restored_prov"] for r in inv_rows) / max(1, len(inv_rows)) * 100.0, 2),
                "pairwise_win_uncond_pct": round(sum(r["c2_beats_cd_uncond"] for r in rows) / n * 100.0, 2),
                "pairwise_win_prov_pct": round(sum(r["c2_beats_cd_prov"] for r in rows) / n * 100.0, 2),
                "p_pairwise_win_gain": round(paired_bootstrap_pvalue([r["c2_beats_cd_uncond"] for r in rows], [r["c2_beats_cd_prov"] for r in rows], 10000, 42), 4),
            }

        per_ds_summary[ds] = agg(ds_cases)
        print(f"  [B3][{ds}] n={len(ds_cases)} | Delta_ent(cd)={per_ds_summary[ds]['mean_delta_ent_cd']} vs Delta_ent(c2)={per_ds_summary[ds]['mean_delta_ent_c2']} | inv={per_ds_summary[ds]['uncond_inversion_rate_pct']}% -> restored={per_ds_summary[ds]['restored_of_inverted_pct']}% | win {per_ds_summary[ds]['pairwise_win_uncond_pct']}%->{per_ds_summary[ds]['pairwise_win_prov_pct']}%", flush=True)

    # Pooled summary across all hidden-bridge pairs
    inv_all = [r for r in all_cases if r["inverted_uncond"] > 0.5]
    n_all = len(all_cases)
    pooled = {
        "n_hidden_bridge_pairs": n_all,
        "mean_z_q_c2": round(sum(r["z_q_c2"] for r in all_cases) / n_all, 3),
        "mean_z_q_cd": round(sum(r["z_q_cd"] for r in all_cases) / n_all, 3),
        "mean_z_qprov_c2": round(sum(r["z_qprov_c2"] for r in all_cases) / n_all, 3),
        "mean_logit_lift_qprov": round(sum(r["z_qprov_c2"] - r["z_q_c2"] for r in all_cases) / n_all, 3),
        "mean_z_base_c2": round(sum(r["z_base_c2"] for r in all_cases) / n_all, 3),
        "mean_z_base_cd": round(sum(r["z_base_cd"] for r in all_cases) / n_all, 3),
        "mean_delta_ent_c2": round(sum(r["delta_ent_c2"] for r in all_cases) / n_all, 3),
        "mean_delta_ent_cd": round(sum(r["delta_ent_cd"] for r in all_cases) / n_all, 3),
        "mean_delta_ent_gap_cd_minus_c2": round(sum(r["delta_ent_cd"] - r["delta_ent_c2"] for r in all_cases) / n_all, 3),
        "mean_delta_ent_qprov_c2": round(sum(r["delta_ent_qprov_c2"] for r in all_cases) / n_all, 3),
        "p_delta_ent_gap": round(paired_bootstrap_pvalue([r["delta_ent_c2"] for r in all_cases], [r["delta_ent_cd"] for r in all_cases], 10000, 42), 4),
        "p_qprov_logit_lift": round(paired_bootstrap_pvalue([r["z_q_c2"] for r in all_cases], [r["z_qprov_c2"] for r in all_cases], 10000, 42), 4),
        "uncond_inversion_rate_pct": round(len(inv_all) / n_all * 100.0, 2),
        "n_inverted": len(inv_all),
        "restored_of_inverted_pct": round(sum(r["restored_prov"] for r in inv_all) / max(1, len(inv_all)) * 100.0, 2),
        "pairwise_win_uncond_pct": round(sum(r["c2_beats_cd_uncond"] for r in all_cases) / n_all * 100.0, 2),
        "pairwise_win_prov_pct": round(sum(r["c2_beats_cd_prov"] for r in all_cases) / n_all * 100.0, 2),
        "p_pairwise_win_gain": round(paired_bootstrap_pvalue([r["c2_beats_cd_uncond"] for r in all_cases], [r["c2_beats_cd_prov"] for r in all_cases], 10000, 42), 4),
    }

    out = {
        "experiment": "Exp B3: Direct Mechanistic Delta_ent Logit Audit (Observation 2) on BAAI/bge-reranker-v2-m3-int8",
        "elapsed_s": round(time.time() - t0, 1),
        "pooled": pooled,
        "per_dataset": per_ds_summary,
        "cases": all_cases,
        "complete": True,
    }
    (RES_DIR / "live_tkde_r2_delta_ent_audit_300.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("EXP_B3_COMPLETE:", json.dumps(pooled), flush=True)


if __name__ == "__main__":
    main()
