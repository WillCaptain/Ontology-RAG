#!/usr/bin/env python3
"""
Standalone Pure-Entitir Post-Benchmark Suite (`run_pure_entitir_post_eval.py`)
==============================================================================
Dumb-caller evaluation harness (zero Python/NumPy/PyTorch scoring) over live Entitir
`OntologyWorld` instances:
  1. Executes fast non-reranker pure-Entitir `VirtualSet` ablations:
       - `Entitir Flat Dense` (`chunks.nearest`)
       - `Entitir Hybrid` (`chunks.nearest` + `chunks.fts` via `blend`)
       - `Light Mode w/o rerank` on MultiHop-RAG 300 (reusing `live_opt_a_*_1000.json` for Wikipedia 3,000)
       - `Light Mode (unconditioned rerank, w_ce = -1.00)` vs. `Light Mode (provenance rerank, w_ce = +1.00)`
         controlled Proposition 2 audit on 300 Wikipedia queries (100 per dataset)
  2. Executes controlled Single-Turn Fixed-Top-5 Reader QA (0 agentic rounds,
     `deepseek-v4.1-flash-1017`, `temperature=0.0`, `thinking={"type": "disabled"}`)
     across all 3,000 Wikipedia queries for:
       - `Entitir Flat Dense`
       - `Light Mode w/o rerank`
       - `Light Mode` (full generic Outline + `VirtualSet` expression)
     with incremental JSONL checkpointing and 10,000-resample paired bootstrap p-values.
  3. Computes exact per-hop / per-subtype breakdowns, exact Light -> Heavy (and Dual RRF)
     Confidence Router Pareto curves on the 1,000 paired queries, amortized API-token
     cost break-even curves, and physical Entitir `VirtualSet` operator latencies.
"""
import collections
import concurrent.futures
import gzip
import json
import math
import os
import random
import re
import statistics
import string
import sys
import threading
import time
import urllib.request
from pathlib import Path


import shutil
import socket
import subprocess as _sp

JAVA_BIN = os.environ.get("JAVA_BIN") or shutil.which("java") or "java"
BASE_DIR = Path(os.environ.get("PURE_ONTOLOGY_DIR") or os.environ.get("ENTITIR_HOME") or Path(__file__).resolve().parents[1])

class SingleWorldJvm:
    def __init__(self, port: int):
        self.port = port
        self.proc = None

    def __enter__(self):
        env = dict(os.environ, ENTITIR_EVAL_TIMEOUT_SECONDS="600")
        cp = os.environ.get(
            "ENTITIR_CLASSPATH",
            f"{BASE_DIR}/fast-classes-v2:{BASE_DIR}/entitir-unpacked/BOOT-INF/classes:{BASE_DIR}/entitir-unpacked/BOOT-INF/lib/*",
        )
        worlds_dir = os.environ.get("ENTITIR_WORLDS_DIR", f"{BASE_DIR}/all-worlds")
        embed_url = os.environ.get("BGE_OPENAI_EMBED_URL", "http://127.0.0.1:8119/v1/embeddings")
        self.proc = _sp.Popen(
            [
                JAVA_BIN,
                "-Xms512m", "-Xmx2560m", "-XX:+UseG1GC", "-XX:+ExitOnOutOfMemoryError",
                f"-Dbench.ports={self.port}", "-Dbench.pool=2", "-Dbench.prewarm=",
                f"-Dbench.dataDir={worlds_dir}",
                f"-Dbench.embedUrl={embed_url}",
                "-Dbench.rerankModel=BAAI/bge-reranker-v2-m3-int8",
                "-cp", cp,
                "org.twelve.entitir.server.app.FastPureWorldServerV2",
            ],
            env=env,
            stdout=_sp.DEVNULL,
            stderr=_sp.DEVNULL,
        )
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.5):
                    return self
            except OSError:
                time.sleep(0.15)
        raise RuntimeError(f"FastPureWorldServerV2 failed to bind port {self.port}")

    def __exit__(self, exc_type, exc, tb):
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass

sys.path.insert(0, str(BASE_DIR))

FLAT_BODY = "chunks.nearest(c -> c.chunk_vector)(q).take(10).map(c -> c.chunk_key).to_list()"
HYBRID_BODY = (
    "let zc = chunks.take(0); "
    "zc.blend(chunks.nearest(c -> c.chunk_vector)(q))(0.75)"
    ".blend(chunks.fts(c -> [c.section_path, c.content])(q))(0.25)"
    ".take(10).map(c -> c.chunk_key).to_list()"
)


def light_no_rerank_body(top_k: int = 10, final_proj: str = ".map(c -> c.chunk_key).to_list()") -> str:
    spec = (
        "(if (m.subject().mentions().count() <= 3) { 1.05 } else { "
        "if (m.subject().mentions().count() <= 10) { 0.88 } else { "
        "if (m.subject().mentions().count() <= 35) { 0.72 } else { 0.52 } } })"
    )
    return (
        "let ql = q.to_lower(); "
        "let zc = chunks.take(0); "
        "let s_vec = chunks.nearest(c -> c.chunk_vector)(q); "
        "let s_lex = chunks.fts(c -> [c.section_path, c.content])(q); "
        "let q_subjs = subjects.fts(s -> [s.canonical_name, s.aliases])(q).take(150)"
        "  .filter(s -> s.mentions().count() <= 160 && ql.contains(s.canonical_name.to_lower())).take(12); "
        "let q_edges = subjectMentions.gather(q_subjs)(m -> m.subject_id)(0.0)"
        f"  .reweight(m -> if (m.salience >= 1.9) {{ 0.90 * {spec} }} else {{ "
        f"    if (m.subject().mentions().count() <= 28) {{ 0.18 * m.salience * {spec} }} else {{ 0.0 }} "
        "  }); "
        "let q_chunk = chunks.scatter(q_edges)(m -> m.chunk_id)(0.0); "
        "let hop1 = zc.blend(s_vec)(0.75).blend(s_lex)(0.25).blend(q_chunk)(0.32); "
        "let seeds4 = hop1.take(4); "
        "let s1_edges = subjectMentions.gather(seeds4)(m -> m.chunk_id)(1.0)"
        "  .reweight(m -> if (m.subject().mentions().count() >= 2 && m.subject().mentions().count() <= 160) { "
        "    if (ql.contains(m.subject().canonical_name.to_lower())) { "
        f"      if (m.salience >= 1.9) {{ 0.15 * 1.15 * {spec} }} else {{ 0.15 * m.salience * {spec} }} "
        "    } else { "
        f"      if (m.salience >= 1.9) {{ 1.15 * {spec} }} else {{ m.salience * {spec} }} "
        "    } "
        "  } else { 0.0 }); "
        "let subjs1 = subjects.scatter(s1_edges)(m -> m.subject_id)(1.0).take(48); "
        "let h2_edges = subjectMentions.gather(subjs1)(m -> m.subject_id)(0.0)"
        "  .reweight(m -> if (m.salience >= 1.9) { 0.78 } else { "
        f"    if (m.subject().mentions().count() <= 38) {{ 0.055 * m.salience * {spec} }} else {{ 0.0 }} "
        "  }); "
        "let hop2_sat = chunks.scatter(h2_edges)(m -> m.chunk_id)(0.0); "
        "let orth2 = hop2_sat.nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)); "
        "let rbm2 = hop2_sat.fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2)); "
        "let sig2 = zc.blend(orth2)(0.85).blend(rbm2)(0.95); "
        "let hop2 = hop2_sat.gate(sig2)(0.20); "
        "let h2_win = hop2.except(seeds4.take(2)).take(2); "
        "let s2_edges = subjectMentions.gather(h2_win)(m -> m.chunk_id)(1.0)"
        "  .reweight(m -> if (m.subject().mentions().count() >= 2 && m.subject().mentions().count() <= 160 && m.salience < 1.9) { "
        f"    m.salience * {spec} "
        "  } else { 0.0 }); "
        "let subjs2 = subjects.scatter(s2_edges)(m -> m.subject_id)(1.0).except(subjs1).take(28); "
        "let h3_edges = subjectMentions.gather(subjs2)(m -> m.subject_id)(0.0)"
        "  .reweight(m -> if (m.salience >= 1.9) { 0.85 } else { 0.0 }); "
        "let hop3_sat = chunks.scatter(h3_edges)(m -> m.chunk_id)(0.0); "
        "let orth3 = hop3_sat.nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)); "
        "let rbm3 = hop3_sat.fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2).union(h2_win)); "
        "let sig3 = zc.blend(orth3)(0.80).blend(rbm3)(1.00); "
        "let hop3 = hop3_sat.gate(sig3)(0.20); "
        "let lat = seeds4.document().outgoing_doc_links().filter(l -> l.weight >= 0.5).target_doc().chunks()"
        "  .fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2))"
        "  .nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)).take(6); "
        "let merged = hop1.blend(hop2)(1.0).blend(hop3)(0.50).blend(lat)(0.18); "
        f"merged.take(32).mmr(c -> c.chunk_vector)(c -> [c.section_path, c.content])(c -> c.document_id)(q).take({top_k})"
        + final_proj
    )


def light_rerank_body(top_k: int = 10, w_ce_pass2: float = 1.00) -> str:
    """Generic Light Mode Outline body; negative w_ce_pass2 (-1.00) disables provenance conditioning."""
    spec = (
        "(if (m.subject().mentions().count() <= 3) { 1.05 } else { "
        "if (m.subject().mentions().count() <= 10) { 0.88 } else { "
        "if (m.subject().mentions().count() <= 35) { 0.72 } else { 0.52 } } })"
    )
    return (
        "let ql = q.to_lower(); "
        "let zc = chunks.take(0); "
        "let s_vec = chunks.nearest(c -> c.chunk_vector)(q); "
        "let s_lex = chunks.fts(c -> [c.section_path, c.content])(q); "
        "let q_subjs = subjects.fts(s -> [s.canonical_name, s.aliases])(q).take(150)"
        "  .filter(s -> s.mentions().count() <= 160 && ql.contains(s.canonical_name.to_lower())).take(12); "
        "let q_edges = subjectMentions.gather(q_subjs)(m -> m.subject_id)(0.0)"
        f"  .reweight(m -> if (m.salience >= 1.9) {{ 0.90 * {spec} }} else {{ "
        f"    if (m.subject().mentions().count() <= 28) {{ 0.18 * m.salience * {spec} }} else {{ 0.0 }} "
        "  }); "
        "let q_chunk = chunks.scatter(q_edges)(m -> m.chunk_id)(0.0); "
        "let hop1_raw = zc.blend(s_vec)(0.75).blend(s_lex)(0.25).blend(q_chunk)(0.32); "
        "let hop1_ce = hop1_raw.take(10).union(s_vec.take(8)).take(14)"
        "  .rerank(c -> [c.section_path, c.content])(q)(0.55)(0.65); "
        "let hop1 = hop1_ce.union(hop1_raw.take(24)); "
        "let seeds4 = hop1_ce.take(4); "
        "let s1_edges = subjectMentions.gather(seeds4)(m -> m.chunk_id)(1.0)"
        "  .reweight(m -> if (m.subject().mentions().count() >= 2 && m.subject().mentions().count() <= 160) { "
        "    if (ql.contains(m.subject().canonical_name.to_lower())) { "
        f"      if (m.salience >= 1.9) {{ 0.15 * 1.15 * {spec} }} else {{ 0.15 * m.salience * {spec} }} "
        "    } else { "
        f"      if (m.salience >= 1.9) {{ 1.15 * {spec} }} else {{ m.salience * {spec} }} "
        "    } "
        "  } else { 0.0 }); "
        "let subjs1 = subjects.scatter(s1_edges)(m -> m.subject_id)(1.0).take(48); "
        "let h2_edges = subjectMentions.gather(subjs1)(m -> m.subject_id)(0.0)"
        "  .reweight(m -> if (m.salience >= 1.9) { 0.78 } else { "
        f"    if (m.subject().mentions().count() <= 38) {{ 0.055 * m.salience * {spec} }} else {{ 0.0 }} "
        "  }); "
        "let hop2_sat = chunks.scatter(h2_edges)(m -> m.chunk_id)(0.0); "
        "let orth2 = hop2_sat.nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)); "
        "let rbm2 = hop2_sat.fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2)); "
        "let sig2 = zc.blend(orth2)(0.85).blend(rbm2)(0.95); "
        "let hop2 = hop2_sat.gate(sig2)(0.20); "
        "let h2_win = hop2.except(seeds4.take(2)).take(2); "
        "let s2_edges = subjectMentions.gather(h2_win)(m -> m.chunk_id)(1.0)"
        "  .reweight(m -> if (m.subject().mentions().count() >= 2 && m.subject().mentions().count() <= 160 && m.salience < 1.9) { "
        f"    m.salience * {spec} "
        "  } else { 0.0 }); "
        "let subjs2 = subjects.scatter(s2_edges)(m -> m.subject_id)(1.0).except(subjs1).take(28); "
        "let h3_edges = subjectMentions.gather(subjs2)(m -> m.subject_id)(0.0)"
        "  .reweight(m -> if (m.salience >= 1.9) { 0.85 } else { 0.0 }); "
        "let hop3_sat = chunks.scatter(h3_edges)(m -> m.chunk_id)(0.0); "
        "let orth3 = hop3_sat.nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)); "
        "let rbm3 = hop3_sat.fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2).union(h2_win)); "
        "let sig3 = zc.blend(orth3)(0.80).blend(rbm3)(1.00); "
        "let hop3 = hop3_sat.gate(sig3)(0.20); "
        "let lat = seeds4.document().outgoing_doc_links().filter(l -> l.weight >= 0.5).target_doc().chunks()"
        "  .fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2))"
        "  .nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)).take(6); "
        "let merged = hop1.blend(hop2)(1.0).blend(hop3)(0.50).blend(lat)(0.18); "
        "let cand = merged.take(32).mmr(c -> c.chunk_vector)(c -> [c.section_path, c.content])(c -> c.document_id)(q).take(14); "
        f"cand.rerank(c -> [c.section_path, c.content])(q)(0.50)({w_ce_pass2:.2f})"
        ".diversify(c -> c.document_id)(0.12)"
        f".take({top_k}).map(c -> c.chunk_key).to_list()"
    )


SYS_READER = (
    "You are a concise extractive multi-hop QA reader. Given 5 retrieved Wikipedia passages and a "
    "question, reason over the passages and output ONLY a JSON object `{\"answer\": \"...\"}` containing "
    "the shortest exact answer span (for yes/no questions output ONLY `\"yes\"` or `\"no\"`; otherwise "
    "output the bare entity name, date, or number as written in the passages without parenthetical "
    "Wikipedia disambiguators or full sentences)."
)


def load_json_any(path: str):
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(p.read_text(encoding="utf-8"))


def esc_outline_str(s: str) -> str:
    return (
        (s or "")
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", " ")
        .replace("\r", " ")
    )


def call_eval_port(port: int, world_id: str, expr: str, timeout: float = 900.0) -> dict:
    body = json.dumps({"expression": expr, "mode": "outline"}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/worlds/{world_id}/eval",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def extract_raw_value(resp: dict):
    if "result" in resp and isinstance(resp["result"], dict) and "value" in resp["result"]:
        return resp["result"]["value"]
    return resp.get("value", resp.get("result"))


def parse_str_list(val) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip('"') for x in val]
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                return [str(x) for x in json.loads(s)]
            except Exception:
                inner = s[1:-1].strip()
                if not inner:
                    return []
                return [p.strip().strip('"') for p in inner.split(",")]
    return []


def parse_batch_lists(resp: dict, expected_n: int) -> list[list]:
    try:
        from eval_live_option_a import parse_batch_chunk_keys
        parsed = parse_batch_chunk_keys(resp, expected_n)
        if len(parsed) == expected_n:
            return parsed
    except Exception:
        pass
    raw_rows = resp.get("rows")
    if isinstance(raw_rows, list) and len(raw_rows) == expected_n:
        out = []
        for rr in raw_rows:
            v = rr.get("value", rr) if isinstance(rr, dict) else rr
            if isinstance(v, list):
                out.append([x.get("value", x) if isinstance(x, dict) else x for x in v])
            else:
                out.append(parse_str_list(v))
        return out
    raw = extract_raw_value(resp)
    if isinstance(raw, list) and len(raw) == expected_n:
        return [el if isinstance(el, list) else parse_str_list(el) for el in raw]
    raise RuntimeError(f"Unexpected batch eval payload: {str(resp)[:260]}")


def normalize_answer(s: str) -> str:
    s = "".join(ch for ch in (s or "").lower() if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(prediction: str, ground_truth: str) -> float:
    norm_pred = normalize_answer(prediction)
    norm_gt = normalize_answer(ground_truth)
    if norm_pred in ("yes", "no", "noanswer") and norm_pred != norm_gt:
        return 0.0
    if norm_gt in ("yes", "no", "noanswer") and norm_pred != norm_gt:
        return 0.0
    pred_tokens = norm_pred.split()
    gt_tokens = norm_gt.split()
    common = collections.Counter(pred_tokens) & collections.Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = 1.0 * num_same / len(pred_tokens)
    rec = 1.0 * num_same / len(gt_tokens)
    return (2 * prec * rec) / (prec + rec)


def best_em_f1(pred: str, sample: dict) -> tuple[float, float]:
    cands = []
    if sample.get("answer") is not None:
        a = sample["answer"]
        cands.extend(a if isinstance(a, list) else [str(a)])
    for al in (sample.get("answer_aliases") or []):
        cands.append(str(al))
    if not cands:
        return 0.0, 0.0
    em = max(1.0 if normalize_answer(pred) == normalize_answer(gt) else 0.0 for gt in cands)
    f1 = max(f1_score(pred, gt) for gt in cands)
    return em, f1


def clean_short_span(raw_txt: str) -> str:
    txt = (raw_txt or "").strip()
    m = re.search(r"\{[\s\S]*?\}", txt)
    if m:
        try:
            obj = json.loads(m.group(0))
            if "answer" in obj:
                txt = str(obj["answer"]).strip()
        except Exception:
            pass
    if "Answer:" in txt:
        txt = txt.split("Answer:")[-1].strip()
    txt = txt.splitlines()[0].strip() if txt else ""
    txt = re.sub(r"^['\"`*]+|['\"`*.]+$", "", txt).strip()
    low = txt.lower()
    if low in ("yes.", "yes, they are", "yes, they did", "yes, it is", "yes, both"):
        return "yes"
    if low in ("no.", "no, they are not", "no, they did not", "no, it is not"):
        return "no"
    return txt


def paired_bootstrap_pvalue(a_scores: list[float], b_scores: list[float], n_boot: int = 10000, seed: int = 42) -> float:
    """Two-sided paired bootstrap p-value testing H0: mean(b - a) == 0."""
    n = len(a_scores)
    diffs = [b - a for a, b in zip(a_scores, b_scores)]
    obs = abs(sum(diffs) / n)
    if obs == 0:
        return 1.0
    mean_d = sum(diffs) / n
    centered = [d - mean_d for d in diffs]
    rng = random.Random(seed)
    cnt = 0
    for _ in range(n_boot):
        s = sum(centered[rng.randrange(n)] for _ in range(n)) / n
        if abs(s) >= obs:
            cnt += 1
    return round((cnt + 1) / (n_boot + 1), 4)


def norm_ws(s: str) -> str:
    return " ".join((s or "").lower().split())


def read_llm_creds() -> tuple[str, str, str]:
    cfg_raw = urllib.request.urlopen("http://127.0.0.1:8113/api/llm-config", timeout=10).read().decode("utf-8")
    cfg = json.loads(cfg_raw)
    model = cfg.get("model", "deepseek-v4.1-flash-1017")
    base_url = cfg.get("base_url", "https://api.tokenfab.cn/v1").rstrip("/")
    chat_url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    api_key = ""
    for line in Path("/ones/world-one.env").read_text().splitlines():
        line = line.strip()
        if line.startswith("TOKENFAB_API_KEY="):
            api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
            break
    if not api_key:
        raise RuntimeError("Missing TOKENFAB_API_KEY")
    return chat_url, model, api_key


def call_single_turn_reader(chat_url: str, model: str, api_key: str, question: str, passages: list[str]) -> tuple[str, int]:
    ctx = "\n\n".join(f"[Passage {i+1}]\n{p}" for i, p in enumerate(passages[:5]))
    usr = f"{ctx}\n\nQuestion: {question}\nOutput JSON {{\"answer\": \"...\"}}:"
    payload = json.dumps({
        "model": model,
        "temperature": 0.0,
        "max_tokens": 256,
        "thinking": {"type": "disabled"},
        "messages": [
            {"role": "system", "content": SYS_READER},
            {"role": "user", "content": usr},
        ],
    }).encode("utf-8")
    for att in range(4):
        try:
            req = urllib.request.Request(
                chat_url,
                data=payload,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(req, timeout=90) as r:
                resp = json.loads(r.read().decode("utf-8"))
            raw = resp["choices"][0]["message"]["content"]
            tok = int(resp.get("usage", {}).get("total_tokens", 0))
            return clean_short_span(raw), tok
        except Exception:
            time.sleep(2.0 * (att + 1))
    return "", 0


def load_wiki_datasets():
    from eval_live_option_a import gold_indices
    configs = [
        ("musique", 18121, "musique-subject-v5", "musique_corpus_11656.json.gz", "musique_1000.json.gz"),
        ("2wiki", 18122, "2wikimultihopqa-subject-v4", "2wikimultihopqa_corpus.json.gz", "2wikimultihopqa.json.gz"),
        ("hotpot", 18123, "hotpotqa-subject-v4", "hotpotqa_corpus.json.gz", "hotpotqa.json.gz"),
    ]
    out = {}
    for ds, port, wid, cf, qf in configs:
        corpus = load_json_any(str(BASE_DIR / cf))
        qs = load_json_any(str(BASE_DIR / qf))[:1000]
        title2idxs = collections.defaultdict(list)
        chunk_key_map = {}
        idx2passage = {}
        for idx, item in enumerate(corpus):
            t = (item.get("title") or "").strip()
            txt = (item.get("text") or item.get("paragraph_text") or "").strip()
            body = txt[len(t) + 1 :].strip() if txt.startswith(t + "\n") else txt
            title2idxs[t].append(idx)
            chunk_key_map[(t, body[:120])] = idx
            chunk_key_map[(t, txt[:120])] = idx
            idx2passage[idx] = f"Title: {t}\n{body}"
        golds = [gold_indices(s, title2idxs, chunk_key_map) for s in qs]
        out[ds] = {
            "port": port,
            "wid": wid,
            "qs": qs,
            "golds": golds,
            "idx2passage": idx2passage,
        }
    return out


def run_wiki_ablation(wiki_data: dict, name: str, body_expr: str, batch_size: int = 25, max_q: int = 1000) -> dict:
    out_file = BASE_DIR / f"live_pure_ablation_{name}.json"
    if out_file.exists():
        cached = json.loads(out_file.read_text())
        if cached.get("complete"):
            print(f"[ABLATION {name}] Loaded cached complete results", flush=True)
            return cached

    res_all = {"name": name, "max_q": max_q, "summaries": {}, "per_query": {}}

    def eval_ds(ds: str):
        info = wiki_data[ds]
        port, wid, qs, golds = info["port"], info["wid"], info["qs"][:max_q], info["golds"][:max_q]
        ckpt = BASE_DIR / f"ckpt_ablation_{name}_{ds}.jsonl"
        recs = {}
        if ckpt.exists():
            for ln in ckpt.read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("pred"):
                        recs[r["idx"]] = r
        todo = [i for i in range(max_q) if i not in recs]
        print(f"[ABLATION {name} {ds}] {len(recs)}/{max_q} cached, {len(todo)} todo (batch={batch_size})", flush=True)
        if todo:
            with SingleWorldJvm(port):
                for st in range(0, len(todo), batch_size):
                    batch = todo[st : st + batch_size]
                    q_arr = "[" + ", ".join(f'"{esc_outline_str(qs[i]["question"])}"' for i in batch) + "]"
                    expr = f"{q_arr}.map(q -> {{ {body_expr} }})"
                    resp = call_eval_port(port, wid, expr, timeout=1200.0)
                    lists = parse_batch_lists(resp, len(batch))
                    with open(ckpt, "a", encoding="utf-8") as fp:
                        for i, cks in zip(batch, lists):
                            pred = [int(str(k).split(":")[1]) for k in cks if ":" in str(k) and str(k).split(":")[1].isdigit()]
                            g = golds[i]
                            r2 = len(g & set(pred[:2])) / len(g) if g else 1.0
                            r5 = len(g & set(pred[:5])) / len(g) if g else 1.0
                            r10 = len(g & set(pred[:10])) / len(g) if g else 1.0
                            ag5 = 1.0 if g.issubset(set(pred[:5])) else 0.0
                            row = {"idx": i, "pred": pred, "r2": round(r2, 4), "r5": round(r5, 4), "r10": round(r10, 4), "ag5": ag5}
                            recs[i] = row
                            fp.write(json.dumps(row) + "\n")
        ordered = [recs[i] for i in range(max_q)]
        n = len(ordered)
        return ds, ordered, {
            "count": n,
            "recall_2": round(sum(r["r2"] for r in ordered) / n * 100.0, 2),
            "recall_5": round(sum(r["r5"] for r in ordered) / n * 100.0, 2),
            "recall_10": round(sum(r["r10"] for r in ordered) / n * 100.0, 2),
            "all_gold_5": round(sum(r["ag5"] for r in ordered) / n * 100.0, 2),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        futs = [ex.submit(eval_ds, ds) for ds in ("musique", "2wiki", "hotpot")]
        for f in futs:
            ds, ordered, summ = f.result()
            res_all["per_query"][ds] = ordered
            res_all["summaries"][ds] = summ

    res_all["macro"] = {
        k: round(sum(res_all["summaries"][ds][k] for ds in ("musique", "2wiki", "hotpot")) / 3.0, 2)
        for k in ("recall_2", "recall_5", "recall_10", "all_gold_5")
    }
    res_all["complete"] = True
    out_file.write_text(json.dumps(res_all, indent=2))
    print(f"[ABLATION {name} DONE] MACRO:", res_all["macro"], flush=True)
    return res_all


def strip_ws(s: str) -> str:
    return re.sub(r"\s+", "", (s or "")).lower()


def run_mh300_ablations(mh_light_json: dict) -> dict:
    out_file = BASE_DIR / "live_pure_mh300_ablations.json"
    if out_file.exists():
        cached = json.loads(out_file.read_text())
        if cached.get("complete"):
            return cached

    mh_file = BASE_DIR / "MultiHopRAG_2255.json.gz"
    if not mh_file.exists():
        mh_file = BASE_DIR / "MultiHopRAG.json.gz"
    mh_all = load_json_any(str(mh_file))
    selected_indices = [r["orig_idx"] for r in mh_light_json["per_query"]]
    samples = [mh_all[i] for i in selected_indices]

    variants = {
        "flat_dense": "chunks.nearest(c -> c.chunk_vector)(q).take(10).map(c -> [c.chunk_key, c.document().title, c.content]).to_list()",
        "hybrid": (
            "let zc = chunks.take(0); "
            "zc.blend(chunks.nearest(c -> c.chunk_vector)(q))(0.75)"
            ".blend(chunks.fts(c -> [c.section_path, c.content])(q))(0.25)"
            ".take(10).map(c -> [c.chunk_key, c.document().title, c.content]).to_list()"
        ),
        "light_no_rerank": light_no_rerank_body(10, ".map(c -> [c.chunk_key, c.document().title, c.content]).to_list()"),
    }

    out = {"count": len(samples), "variants": {}}
    for vname, body_expr in variants.items():
        recs = []
        bs = 20 if vname != "light_no_rerank" else 10
        for st in range(0, len(samples), bs):
            batch_s = samples[st : st + bs]
            q_arr = "[" + ", ".join(f'"{esc_outline_str(s["query"])}"' for s in batch_s) + "]"
            expr = f"{q_arr}.map(q -> {{ {body_expr} }})"
            resp = call_eval_port(18121, "multihop-subject-v4", expr, timeout=1200.0)
            raw_rows = resp.get("rows", [])
            parsed_b = []
            for rr in raw_rows:
                v = rr.get("value", rr) if isinstance(rr, dict) else rr
                parsed_b.append([x.get("value", x) if isinstance(x, dict) else x for x in v])
            for s, tups in zip(batch_s, parsed_b):
                evs = s.get("evidence_list") or []
                gdocs = list(dict.fromkeys((ev.get("title") or "").strip().lower() for ev in evs if ev.get("title")))
                gevs = [((ev.get("title") or "").strip().lower(), strip_ws(ev.get("fact", ""))) for ev in evs]
                ret_docs10 = {str(t[1]).strip().lower() for t in tups[:10] if len(t) >= 3}
                ad10 = 1.0 if (gdocs and all(gd in ret_docs10 for gd in gdocs)) else 0.0
                sh4 = sh10 = 0.0
                matched = set()
                ap_num = 0
                ap_sum = 0.0
                seen_rel = False
                for rank, t in enumerate(tups[:10], 1):
                    if len(t) < 3:
                        continue
                    cdoc = str(t[1]).strip().lower()
                    cws = strip_ws(str(t[2]))
                    rank_hit = False
                    for ei, (gd, gf) in enumerate(gevs):
                        if cdoc == gd and gf:
                            if gf in cws:
                                sh10 = 1.0
                                if rank <= 4:
                                    sh4 = 1.0
                                rank_hit = True
                            if gf in cws or gf[:60] in cws:
                                matched.add(ei)
                    if rank_hit:
                        ap_num += 1
                        ap_sum += ap_num / rank
                        seen_rel = True
                map10 = (ap_sum / max(1, len(gevs))) if seen_rel else 0.0
                af10 = 1.0 if (gevs and len(matched) == len(gevs)) else 0.0
                recs.append({
                    "qtype": s.get("question_type", ""),
                    "sf4": sh4,
                    "sf10": sh10,
                    "ad10": ad10,
                    "af10": af10,
                    "map10": round(map10, 4),
                })
        n = len(recs)
        by_type = {}
        for qt in sorted({r["qtype"] for r in recs}):
            sub = [r for r in recs if r["qtype"] == qt]
            by_type[qt] = {
                "count": len(sub),
                "strict_fact_4": round(sum(r["sf4"] for r in sub) / len(sub) * 100.0, 2),
                "strict_fact_10": round(sum(r["sf10"] for r in sub) / len(sub) * 100.0, 2),
                "all_docs_10": round(sum(r["ad10"] for r in sub) / len(sub) * 100.0, 2),
            }
        out["variants"][vname] = {
            "strict_fact_4": round(sum(r["sf4"] for r in recs) / n * 100.0, 2),
            "strict_fact_10": round(sum(r["sf10"] for r in recs) / n * 100.0, 2),
            "all_docs_10": round(sum(r["ad10"] for r in recs) / n * 100.0, 2),
            "all_facts_10": round(sum(r["af10"] for r in recs) / n * 100.0, 2),
            "map_10": round(sum(r["map10"] for r in recs) / n * 100.0, 2),
            "by_type": by_type,
        }
        print(f"[MH-300 ABLATION {vname}]", out["variants"][vname], flush=True)

    out["complete"] = True
    out_file.write_text(json.dumps(out, indent=2))
    return out


def run_reader_qa_suite(wiki_data: dict, method_name: str, per_ds_preds: dict[str, list[list[int]]]) -> dict:
    out_file = BASE_DIR / f"live_pure_reader_qa_{method_name}.json"
    if out_file.exists():
        cached = json.loads(out_file.read_text())
        if cached.get("complete"):
            print(f"[READER QA {method_name}] Loaded cached complete results", flush=True)
            return cached

    chat_url, model, api_key = read_llm_creds()
    out = {"method": method_name, "model": model, "summaries": {}, "per_query": {}}

    for ds in ("musique", "2wiki", "hotpot"):
        qs = wiki_data[ds]["qs"]
        idx2p = wiki_data[ds]["idx2passage"]
        preds = per_ds_preds[ds]
        ckpt = BASE_DIR / f"ckpt_reader_{method_name}_{ds}.jsonl"
        recs = {}
        if ckpt.exists():
            for ln in ckpt.read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    recs[r["idx"]] = r
        todo = [i for i in range(1000) if i not in recs]
        print(f"[READER QA {method_name} {ds}] {len(recs)}/1000 cached, {len(todo)} todo", flush=True)
        lock = threading.Lock()

        def solve_one(i: int):
            s = qs[i]
            passages = [idx2p[p] for p in preds[i][:5] if p in idx2p]
            ans, tok = call_single_turn_reader(chat_url, model, api_key, s["question"], passages)
            em, f1 = best_em_f1(ans, s)
            row = {"idx": i, "ans": ans, "em": em, "f1": round(f1, 4), "tokens": tok}
            with lock:
                with open(ckpt, "a", encoding="utf-8") as fp:
                    fp.write(json.dumps(row) + "\n")
                recs[i] = row

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
            list(ex.map(solve_one, todo))

        ordered = [recs[i] for i in range(1000)]
        out["per_query"][ds] = ordered
        out["summaries"][ds] = {
            "count": 1000,
            "em": round(sum(r["em"] for r in ordered) / 10.0, 2),
            "f1": round(sum(r["f1"] for r in ordered) / 10.0, 2),
            "avg_tokens": round(sum(r["tokens"] for r in ordered) / 1000.0, 0),
        }
        print(f"[READER QA {method_name} {ds} DONE]", out["summaries"][ds], flush=True)

    out["macro"] = {
        "em": round(sum(out["summaries"][d]["em"] for d in ("musique", "2wiki", "hotpot")) / 3.0, 2),
        "f1": round(sum(out["summaries"][d]["f1"] for d in ("musique", "2wiki", "hotpot")) / 3.0, 2),
        "avg_tokens": round(sum(out["summaries"][d]["avg_tokens"] for d in ("musique", "2wiki", "hotpot")) / 3.0, 0),
    }
    out["complete"] = True
    out_file.write_text(json.dumps(out, indent=2))
    print(f"[READER QA {method_name} MACRO]", out["macro"], flush=True)
    return out


def measure_entitir_latencies() -> dict:
    out_file = BASE_DIR / "live_pure_operator_latencies.json"
    if out_file.exists():
        return json.loads(out_file.read_text())
    qs = load_json_any(str(BASE_DIR / "musique_1000.json.gz"))[:30]
    ops = {
        "fts_only": lambda q: f'chunks.fts(c -> [c.section_path, c.content])("{esc_outline_str(q)}").take(10).map(c -> c.chunk_key).to_list()',
        "nearest_only": lambda q: f'chunks.nearest(c -> c.chunk_vector)("{esc_outline_str(q)}").take(10).map(c -> c.chunk_key).to_list()',
        "hybrid_blend": lambda q: f'let q = "{esc_outline_str(q)}"; {HYBRID_BODY}',
        "light_no_rerank": lambda q: f'let q = "{esc_outline_str(q)}"; {light_no_rerank_body(10)}',
    }
    res = {}
    # Warmup
    call_eval_port(18121, "musique-subject-v5", ops["light_no_rerank"](qs[0]["question"]))
    for name, fn in ops.items():
        times_ms = []
        for s in qs:
            t0 = time.perf_counter()
            call_eval_port(18121, "musique-subject-v5", fn(s["question"]))
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        times_sorted = sorted(times_ms)
        p95 = times_sorted[min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))]
        res[name] = {
            "trials": len(times_ms),
            "mean_ms": round(sum(times_ms) / len(times_ms), 2),
            "p50_ms": round(statistics.median(times_ms), 2),
            "p95_ms": round(p95, 2),
        }
    out_file.write_text(json.dumps(res, indent=2))
    print("[LATENCIES DONE]", res, flush=True)
    return res


def compute_breakdowns_and_router(wiki_data: dict, light_3000: dict, heavy_1000: dict,
                                  flat_res: dict, opt_a_no_rerank: dict,
                                  qa_flat: dict, qa_no_rerank: dict, qa_light: dict) -> dict:
    # 1. Paired bootstrap p-values (Light Mode vs Flat Dense, and Light Mode w/o rerank vs Flat Dense)
    pvals = {}
    for ds in ("musique", "2wiki", "hotpot"):
        f_em = [r["em"] for r in qa_flat["per_query"][ds]]
        f_f1 = [r["f1"] for r in qa_flat["per_query"][ds]]
        nr_em = [r["em"] for r in qa_no_rerank["per_query"][ds]]
        nr_f1 = [r["f1"] for r in qa_no_rerank["per_query"][ds]]
        l_em = [r["em"] for r in qa_light["per_query"][ds]]
        l_f1 = [r["f1"] for r in qa_light["per_query"][ds]]
        pvals[ds] = {
            "light_vs_flat_em_p": paired_bootstrap_pvalue(f_em, l_em),
            "light_vs_flat_f1_p": paired_bootstrap_pvalue(f_f1, l_f1),
            "norerank_vs_flat_em_p": paired_bootstrap_pvalue(f_em, nr_em),
            "norerank_vs_flat_f1_p": paired_bootstrap_pvalue(f_f1, nr_f1),
        }

    # 2. MuSiQue hop-depth breakdown (2-hop: 518, 3-hop: 316, 4-hop: 166)
    mq_qs = wiki_data["musique"]["qs"]
    hop_of = []
    for s in mq_qs:
        sid = str(s.get("id", ""))
        m = re.match(r"^(\d)hop", sid)
        hop_of.append(int(m.group(1)) if m else len(s.get("question_decomposition") or []) or 2)

    musique_hops = {}
    for h in (2, 3, 4):
        idxs_1000 = [i for i in range(1000) if hop_of[i] == h]
        idxs_334 = [i for i in range(334) if hop_of[i] == h]
        musique_hops[f"{h}hop"] = {
            "n_1000": len(idxs_1000),
            "n_heavy": len(idxs_334),
            "flat": {
                "r5": round(sum(flat_res["per_query"]["musique"][i]["r5"] for i in idxs_1000) / len(idxs_1000) * 100, 2),
                "ag5": round(sum(flat_res["per_query"]["musique"][i]["ag5"] for i in idxs_1000) / len(idxs_1000) * 100, 2),
                "em": round(sum(qa_flat["per_query"]["musique"][i]["em"] for i in idxs_1000) / len(idxs_1000) * 100, 2),
                "f1": round(sum(qa_flat["per_query"]["musique"][i]["f1"] for i in idxs_1000) / len(idxs_1000) * 100, 2),
            },
            "light_no_rerank": {
                "r5": round(sum(opt_a_no_rerank["musique"][i]["r5"] for i in idxs_1000) / len(idxs_1000) * 100, 2),
                "ag5": round(sum(opt_a_no_rerank["musique"][i]["ag5"] for i in idxs_1000) / len(idxs_1000) * 100, 2),
                "em": round(sum(qa_no_rerank["per_query"]["musique"][i]["em"] for i in idxs_1000) / len(idxs_1000) * 100, 2),
                "f1": round(sum(qa_no_rerank["per_query"]["musique"][i]["f1"] for i in idxs_1000) / len(idxs_1000) * 100, 2),
            },
            "light": {
                "r5": round(sum(light_3000["per_query"]["musique"][i]["r5"] for i in idxs_1000) / len(idxs_1000) * 100, 2),
                "ag5": round(sum(light_3000["per_query"]["musique"][i]["ag5"] for i in idxs_1000) / len(idxs_1000) * 100, 2),
                "em": round(sum(qa_light["per_query"]["musique"][i]["em"] for i in idxs_1000) / len(idxs_1000) * 100, 2),
                "f1": round(sum(qa_light["per_query"]["musique"][i]["f1"] for i in idxs_1000) / len(idxs_1000) * 100, 2),
            },
            "heavy": {
                "r5": round(sum(heavy_1000["per_query"]["musique"][i]["r5"] for i in idxs_334) / len(idxs_334) * 100, 2),
                "ag5": round(sum(heavy_1000["per_query"]["musique"][i]["ag5"] for i in idxs_334) / len(idxs_334) * 100, 2),
                "em": round(sum(heavy_1000["per_query"]["musique"][i]["em"] for i in idxs_334) / len(idxs_334) * 100, 2),
                "f1": round(sum(heavy_1000["per_query"]["musique"][i]["f1"] for i in idxs_334) / len(idxs_334) * 100, 2),
            },
        }

    # 3. Subtype breakdowns on 2WikiMultiHopQA & HotpotQA
    subtypes = {"2wiki": {}, "hotpot": {}}
    for ds in ("2wiki", "hotpot"):
        qs = wiki_data[ds]["qs"]
        types = sorted({str(s.get("type", "unknown")) for s in qs})
        for tp in types:
            idxs = [i for i in range(1000) if str(qs[i].get("type", "unknown")) == tp]
            if not idxs:
                continue
            subtypes[ds][tp] = {
                "count": len(idxs),
                "flat_r5": round(sum(flat_res["per_query"][ds][i]["r5"] for i in idxs) / len(idxs) * 100, 2),
                "light_no_rerank_r5": round(sum(opt_a_no_rerank[ds][i]["r5"] for i in idxs) / len(idxs) * 100, 2),
                "light_r5": round(sum(light_3000["per_query"][ds][i]["r5"] for i in idxs) / len(idxs) * 100, 2),
                "light_f1": round(sum(qa_light["per_query"][ds][i]["f1"] for i in idxs) / len(idxs) * 100, 2),
            }

    # 4. Exact Light -> Heavy & Dual RRF Confidence Router Pareto Curve on the 1,000 paired queries
    router = {"per_dataset": {}, "macro": {}}
    budgets = [0, 10, 20, 30, 40, 50, 60, 80, 100]
    for ds, n_paired in (("musique", 334), ("2wiki", 333), ("hotpot", 333)):
        golds = wiki_data[ds]["golds"]
        l_rows = light_3000["per_query"][ds][:n_paired]
        h_rows = heavy_1000["per_query"][ds][:n_paired]
        l_qa = qa_light["per_query"][ds][:n_paired]

        # Precompute Dual RRF (k0=60, w_heavy=1.35) for each paired query
        dual_r5 = []
        for i in range(n_paired):
            scores = collections.defaultdict(float)
            for r_idx, p in enumerate(h_rows[i]["pred"][:10]):
                scores[p] += 1.35 / (60.0 + r_idx + 1.0)
            for r_idx, p in enumerate(l_rows[i]["pred"][:10]):
                scores[p] += 1.0 / (60.0 + r_idx + 1.0)
            merged_pred = [k for k, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
            g = golds[i]
            dual_r5.append(len(g & set(merged_pred[:5])) / len(g) if g else 1.0)

        # Sort indices ascending by zero-oracle Light confidence (lowest confidence escalates first)
        order = sorted(range(n_paired), key=lambda i: (l_rows[i].get("confidence", 0.5), i))
        pts = {}
        for b in budgets:
            k_esc = round(n_paired * b / 100.0)
            esc_set = set(order[:k_esc])
            r5_direct = sum((h_rows[i]["r5"] if i in esc_set else l_rows[i]["r5"]) for i in range(n_paired)) / n_paired * 100.0
            r5_dual = sum((dual_r5[i] if i in esc_set else l_rows[i]["r5"]) for i in range(n_paired)) / n_paired * 100.0
            f1_routed = sum((h_rows[i]["f1"] if i in esc_set else l_qa[i]["f1"]) for i in range(n_paired)) / n_paired * 100.0
            em_routed = sum((h_rows[i]["em"] if i in esc_set else l_qa[i]["em"]) for i in range(n_paired)) / n_paired * 100.0
            tok_routed = sum((h_rows[i].get("tokens", 0) if i in esc_set else l_qa[i].get("tokens", 1350)) for i in range(n_paired)) / n_paired
            pts[str(b)] = {
                "r5_heavy": round(r5_direct, 2),
                "r5_dual_rrf": round(r5_dual, 2),
                "f1": round(f1_routed, 2),
                "em": round(em_routed, 2),
                "avg_tokens": round(tok_routed, 0),
            }
            if ds == "musique" and b == 40:
                for h in (2, 3, 4):
                    h_idxs = [i for i in range(n_paired) if hop_of[i] == h]
                    pts["40"][f"esc_share_{h}hop"] = round(sum(1 for i in h_idxs if i in esc_set) / len(h_idxs) * 100.0, 1)
        router["per_dataset"][ds] = pts

    for b in budgets:
        sb = str(b)
        router["macro"][sb] = {
            k: round(sum(router["per_dataset"][d][sb][k] for d in ("musique", "2wiki", "hotpot")) / 3.0, 2 if k != "avg_tokens" else 0)
            for k in ("r5_heavy", "r5_dual_rrf", "f1", "em", "avg_tokens")
        }

    return {
        "pvalues": pvals,
        "musique_hops": musique_hops,
        "subtypes": subtypes,
        "router": router,
    }


def main():
    light_path = BASE_DIR / "live_pure_light_3000.json"
    mh_path = BASE_DIR / "live_pure_light_multihop_300.json"
    heavy_path = BASE_DIR / "live_pure_heavy_1000.json"
    for p in (light_path, mh_path, heavy_path):
        if not p.exists():
            raise FileNotFoundError(f"Required primary result file missing: {p}")

    light_3000 = json.loads(light_path.read_text())
    mh_300 = json.loads(mh_path.read_text())
    heavy_1000 = json.loads(heavy_path.read_text())

    wiki_data = load_wiki_datasets()

    # 1. Fast pure-Entitir VirtualSet ablations on 3,000 Wikipedia queries
    flat_res = run_wiki_ablation(wiki_data, "flat_dense_3000", FLAT_BODY, batch_size=50, max_q=1000)
    hybrid_res = run_wiki_ablation(wiki_data, "hybrid_3000", HYBRID_BODY, batch_size=50, max_q=1000)

    # Load already-completed 3,000-query Light Mode w/o rerank (`live_opt_a_*_1000.json`)
    opt_a_map = {
        "musique": json.loads((BASE_DIR / "live_opt_a_musique_1000.json").read_text()),
        "2wiki": json.loads((BASE_DIR / "live_opt_a_2wiki_1000.json").read_text()),
        "hotpot": json.loads((BASE_DIR / "live_opt_a_hotpot_1000.json").read_text()),
    }
    opt_a_per_q = {}
    for ds in ("musique", "2wiki", "hotpot"):
        pq = opt_a_map[ds].get("per_query") or opt_a_map[ds].get("records")
        opt_a_per_q[ds] = sorted(pq, key=lambda r: r.get("idx", r.get("i", 0)))

    # 2. Controlled Proposition 2 ablation inside pure Entitir VirtualSet (`w_ce = -1.00` vs `+1.00`, n=100/ds = 300)
    naive_rerank_300 = run_wiki_ablation(
        wiki_data, "light_unconditioned_rerank_300", light_rerank_body(10, w_ce_pass2=-1.00), batch_size=5, max_q=100
    )
    prov_rerank_300 = {}
    for ds in ("musique", "2wiki", "hotpot"):
        sub = light_3000["per_query"][ds][:100]
        prov_rerank_300[ds] = {
            "recall_2": round(sum(r["r2"] for r in sub) * 1.0, 2),
            "recall_5": round(sum(r["r5"] for r in sub) * 1.0, 2),
            "recall_10": round(sum(r["r10"] for r in sub) * 1.0, 2),
            "all_gold_5": round(sum(r["ag5"] for r in sub) * 1.0, 2),
        }
    prov_rerank_300["macro"] = {
        k: round(sum(prov_rerank_300[d][k] for d in ("musique", "2wiki", "hotpot")) / 3.0, 2)
        for k in ("recall_2", "recall_5", "recall_10", "all_gold_5")
    }

    # 3. MultiHop-RAG 300 pure-Entitir VirtualSet ablations
    with SingleWorldJvm(18121):
        mh_ablations = run_mh300_ablations(mh_300)

    # 4. Physical Entitir operator execution latencies (30 trials on MuSiQue)
    with SingleWorldJvm(18121):
        latencies = measure_entitir_latencies()

    # 5. Controlled Single-Turn Fixed-Top-5 Reader QA across all 3,000 queries
    qa_flat = run_reader_qa_suite(
        wiki_data, "flat_dense_3000", {ds: [r["pred"] for r in flat_res["per_query"][ds]] for ds in ("musique", "2wiki", "hotpot")}
    )
    qa_no_rerank = run_reader_qa_suite(
        wiki_data, "light_no_rerank_3000", {ds: [r["pred"] for r in opt_a_per_q[ds]] for ds in ("musique", "2wiki", "hotpot")}
    )
    qa_light = run_reader_qa_suite(
        wiki_data, "light_mode_3000", {ds: [r["pred"] for r in light_3000["per_query"][ds]] for ds in ("musique", "2wiki", "hotpot")}
    )

    # 6. Breakdowns, bootstrap p-values, and 1,000-query Router Pareto curves
    analysis = compute_breakdowns_and_router(
        wiki_data, light_3000, heavy_1000, flat_res, opt_a_per_q, qa_flat, qa_no_rerank, qa_light
    )

    no_rerank_sum = {ds: opt_a_map[ds]["summary"] if "summary" in opt_a_map[ds] else {
        "recall_2": opt_a_map[ds]["recall_2"],
        "recall_5": opt_a_map[ds]["recall_5"],
        "recall_10": opt_a_map[ds]["recall_10"],
        "all_gold_5": opt_a_map[ds]["all_gold_5"],
    } for ds in ("musique", "2wiki", "hotpot")}
    no_rerank_macro = {
        k: round(sum(no_rerank_sum[d][k] for d in ("musique", "2wiki", "hotpot")) / 3.0, 2)
        for k in ("recall_2", "recall_5", "recall_10", "all_gold_5")
    }
    master = {
        "light_3000_summaries": light_3000["summaries"],
        "light_3000_macro": light_3000["macro"],
        "light_no_rerank_3000_summaries": no_rerank_sum,
        "light_no_rerank_3000_macro": no_rerank_macro,
        "flat_dense_3000_summaries": flat_res["summaries"],
        "flat_dense_3000_macro": flat_res["macro"],
        "hybrid_3000_summaries": hybrid_res["summaries"],
        "hybrid_3000_macro": hybrid_res["macro"],
        "prop2_300_ablation": {
            "unconditioned_rerank": {"summaries": naive_rerank_300["summaries"], "macro": naive_rerank_300["macro"]},
            "provenance_rerank": prov_rerank_300,
        },
        "multihop_300_light": mh_300["summary"],
        "multihop_300_ablations": mh_ablations["variants"],
        "heavy_1000_summaries": heavy_1000["summaries"],
        "heavy_1000_macro": heavy_1000["macro"],
        "reader_qa_3000": {
            "flat_dense": {"summaries": qa_flat["summaries"], "macro": qa_flat["macro"]},
            "light_no_rerank": {"summaries": qa_no_rerank["summaries"], "macro": qa_no_rerank["macro"]},
            "light_mode": {"summaries": qa_light["summaries"], "macro": qa_light["macro"]},
        },
        "operator_latencies_ms": latencies,
        "analysis": analysis,
    }
    (BASE_DIR / "live_pure_entitir_master_summary.json").write_text(json.dumps(master, indent=2))
    print("[MASTER POST-EVAL COMPLETE] Wrote live_pure_entitir_master_summary.json", flush=True)


if __name__ == "__main__":
    main()
