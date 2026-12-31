import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.twelve.entitir.ontology.db.PostgreSQLRepository;
import org.twelve.entitir.ontology.event.InMemoryEventBus;
import org.twelve.entitir.ontology.vector.TextEmbedder;
import org.twelve.entitir.ontology.vector.VectorCodec;
import org.twelve.entitir.ontology.world.OntologyWorld;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.*;
import java.time.Duration;
import java.util.*;

/**
 * Real End-to-End PostgreSQL HNSW + GIN FTS + B-Tree FK Multi-Hop Join Scaling Benchmark.
 * Scales w_musique_subject_v5 across 11,656 / 100,000 / 250,000 chunks (up to ~5.6M SubjectMentions)
 * and measures live nearest, fts, hybrid, and full 2-3-hop Light Mode w/o rerank latencies & Recall@5.
 */
public final class TkdePgScaleBench {
    private static final ObjectMapper JSON = new ObjectMapper();

    private static final String SPEC =
        "(if (m.subject().mentions().count() <= 3) { 1.05 } else { " +
        "if (m.subject().mentions().count() <= 10) { 0.88 } else { " +
        "if (m.subject().mentions().count() <= 35) { 0.72 } else { 0.52 } } })";

    private static String lightNoRerankExpr(String qEsc) {
        return
            "let q = \"" + qEsc + "\"; " +
            "let ql = q.to_lower(); let zc = chunks.take(0); " +
            "let s_vec = chunks.nearest(c -> c.chunk_vector)(q); " +
            "let s_lex = chunks.fts(c -> [c.section_path, c.content])(q); " +
            "let q_subjs = subjects.fts(s -> [s.canonical_name, s.aliases])(q).take(150)" +
            "  .filter(s -> s.mentions().count() <= 160 && ql.contains(s.canonical_name.to_lower())).take(12); " +
            "let q_edges = subjectMentions.gather(q_subjs)(m -> m.subject_id)(0.0)" +
            "  .reweight(m -> if (m.salience >= 1.9) { 0.90 * " + SPEC + " } else { " +
            "    if (m.subject().mentions().count() <= 28) { 0.18 * m.salience * " + SPEC + " } else { 0.0 } }); " +
            "let q_chunk = chunks.scatter(q_edges)(m -> m.chunk_id)(0.0); " +
            "let hop1 = zc.blend(s_vec)(0.75).blend(s_lex)(0.25).blend(q_chunk)(0.32); " +
            "let seeds4 = hop1.take(4); " +
            "let s1_edges = subjectMentions.gather(seeds4)(m -> m.chunk_id)(1.0)" +
            "  .reweight(m -> if (m.subject().mentions().count() >= 2 && m.subject().mentions().count() <= 160) { " +
            "    if (ql.contains(m.subject().canonical_name.to_lower())) { " +
            "      if (m.salience >= 1.9) { 0.15 * 1.15 * " + SPEC + " } else { 0.15 * m.salience * " + SPEC + " } " +
            "    } else { " +
            "      if (m.salience >= 1.9) { 1.15 * " + SPEC + " } else { m.salience * " + SPEC + " } " +
            "    } } else { 0.0 }); " +
            "let subjs1 = subjects.scatter(s1_edges)(m -> m.subject_id)(1.0).take(48); " +
            "let h2_edges = subjectMentions.gather(subjs1)(m -> m.subject_id)(0.0)" +
            "  .reweight(m -> if (m.salience >= 1.9) { 0.78 } else { " +
            "    if (m.subject().mentions().count() <= 38) { 0.055 * m.salience * " + SPEC + " } else { 0.0 } }); " +
            "let hop2_sat = chunks.scatter(h2_edges)(m -> m.chunk_id)(0.0); " +
            "let orth2 = hop2_sat.nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)); " +
            "let rbm2 = hop2_sat.fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2)); " +
            "let sig2 = zc.blend(orth2)(0.85).blend(rbm2)(0.95); " +
            "let hop2 = hop2_sat.gate(sig2)(0.20); " +
            "let h2_win = hop2.except(seeds4.take(2)).take(2); " +
            "let s2_edges = subjectMentions.gather(h2_win)(m -> m.chunk_id)(1.0)" +
            "  .reweight(m -> if (m.subject().mentions().count() >= 2 && m.subject().mentions().count() <= 160 && m.salience < 1.9) { " +
            "    m.salience * " + SPEC + " } else { 0.0 }); " +
            "let subjs2 = subjects.scatter(s2_edges)(m -> m.subject_id)(1.0).except(subjs1).take(28); " +
            "let h3_edges = subjectMentions.gather(subjs2)(m -> m.subject_id)(0.0)" +
            "  .reweight(m -> if (m.salience >= 1.9) { 0.85 } else { 0.0 }); " +
            "let hop3_sat = chunks.scatter(h3_edges)(m -> m.chunk_id)(0.0); " +
            "let orth3 = hop3_sat.nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)); " +
            "let rbm3 = hop3_sat.fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2).union(h2_win)); " +
            "let sig3 = zc.blend(orth3)(0.80).blend(rbm3)(1.00); " +
            "let hop3 = hop3_sat.gate(sig3)(0.20); " +
            "let lat = seeds4.document().outgoing_doc_links().filter(l -> l.weight >= 0.5).target_doc().chunks()" +
            "  .fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2))" +
            "  .nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)).take(6); " +
            "let merged = hop1.blend(hop2)(0.80).blend(hop3)(0.50).blend(lat)(0.18).blend(s_vec.take(14))(0.20); " +
            "merged.take(48).mmr(c -> c.chunk_vector)(c -> [c.section_path, c.content])(c -> c.document_id)(q).take(10).map(c -> c.chunk_key).to_list()";
    }

    private static String esc(String s) {
        return s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", " ").replace("\r", " ");
    }

    private static double pct(List<Double> sorted, double p) {
        int idx = Math.min(sorted.size() - 1, Math.max(0, (int) Math.floor(sorted.size() * p)));
        return Math.round(sorted.get(idx) * 100.0) / 100.0;
    }

    private static double scoreR5(Object raw, Set<Integer> gold) {
        if (gold.isEmpty()) return 1.0;
        Set<Integer> top5 = new HashSet<>();
        if (raw instanceof List<?> lst) {
            int n = Math.min(5, lst.size());
            for (int i = 0; i < n; i++) {
                String ks = String.valueOf(lst.get(i));
                if (ks.startsWith("p:")) {
                    try { top5.add(Integer.parseInt(ks.substring(2).split("#")[0])); } catch (Exception ignore) {}
                }
            }
        }
        int hit = 0;
        for (int g : gold) if (top5.contains(g)) hit++;
        return (double) hit / gold.size();
    }

    private static void copyBaseTable(Connection pc, String srcSchema, String dstSchema, String table) throws SQLException {
        List<String> cols = new ArrayList<>();
        String sql =
            "SELECT c1.column_name FROM information_schema.columns c1 " +
            "JOIN information_schema.columns c2 ON c1.column_name = c2.column_name " +
            "WHERE c1.table_schema = ? AND c1.table_name = ? AND c2.table_schema = ? AND c2.table_name = ? " +
            "ORDER BY c2.ordinal_position";
        try (PreparedStatement ps = pc.prepareStatement(sql)) {
            ps.setString(1, srcSchema);
            ps.setString(2, table);
            ps.setString(3, dstSchema);
            ps.setString(4, table);
            try (ResultSet rs = ps.executeQuery()) {
                while (rs.next()) cols.add(rs.getString(1));
            }
        }
        String colList = String.join(", ", cols);
        try (Statement st = pc.createStatement()) {
            st.execute("INSERT INTO " + dstSchema + "." + table + " (" + colList + ") SELECT " + colList + " FROM " + srcSchema + "." + table);
        }
    }

    public static void main(String[] args) throws Exception {
        String pgUrl = args[0];
        String pgUser = args[1];
        String pgPass = args[2];
        String snapPath = args[3];
        String queriesPath = args[4];
        String outPath = args[5];
        String scalesCsv = args.length > 6 ? args[6] : "11656,100000,250000";

        JsonNode snap = JSON.readTree(Files.readString(Path.of(snapPath)));
        List<String> defs = new ArrayList<>();
        for (JsonNode d : snap.path("ontologyDefinitions")) defs.add(d.asText());

        JsonNode qRoot = JSON.readTree(Files.readString(Path.of(queriesPath)));
        List<String> queries = new ArrayList<>();
        List<Set<Integer>> golds = new ArrayList<>();
        for (JsonNode qn : qRoot) {
            queries.add(qn.path("question").asText());
            Set<Integer> gs = new HashSet<>();
            for (JsonNode g : qn.path("gold")) gs.add(g.asInt());
            golds.add(gs);
        }

        HttpClient http = HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1).connectTimeout(Duration.ofSeconds(10)).build();
        Map<String, float[]> embCache = new HashMap<>();
        TextEmbedder embedder = new TextEmbedder() {
            @Override public String model() { return "BAAI/bge-base-en-v1.5"; }
            @Override public int dims() { return 768; }
            @Override public float[] embed(String text) {
                String k = text == null ? "" : text;
                float[] hit = embCache.get(k);
                if (hit != null) return hit;
                try {
                    byte[] payload = JSON.writeValueAsBytes(Map.of("model", model(), "input", List.of(k)));
                    HttpRequest req = HttpRequest.newBuilder(URI.create("http://127.0.0.1:18119/v1/embeddings"))
                        .timeout(Duration.ofSeconds(120)).header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofByteArray(payload)).build();
                    HttpResponse<byte[]> resp = http.send(req, HttpResponse.BodyHandlers.ofByteArray());
                    JsonNode arr = JSON.readTree(resp.body()).path("data").get(0).path("embedding");
                    float[] v = new float[arr.size()];
                    for (int i = 0; i < v.length; i++) v[i] = (float) arr.get(i).asDouble();
                    embCache.put(k, v);
                    return v;
                } catch (Exception e) { throw new RuntimeException(e); }
            }
        };
        for (String q : queries) embedder.embed(q);

        Properties baseProps = new Properties();
        baseProps.setProperty("user", pgUser);
        baseProps.setProperty("password", pgPass);
        List<Object[]> baseChunks = new ArrayList<>();
        long maxDocId, maxChunkId, maxSubjId, maxMentionId;
        try (Connection c = DriverManager.getConnection(pgUrl, baseProps); Statement st = c.createStatement()) {
            try (ResultSet rs = st.executeQuery(
                "SELECT (SELECT coalesce(max(id),0) FROM w_musique_subject_v5.document)," +
                " (SELECT coalesce(max(id),0) FROM w_musique_subject_v5.chunk)," +
                " (SELECT coalesce(max(id),0) FROM w_musique_subject_v5.subject)," +
                " (SELECT coalesce(max(id),0) FROM w_musique_subject_v5.subjectmention)")) {
                rs.next();
                maxDocId = rs.getLong(1) + 100L;
                maxChunkId = rs.getLong(2) + 100L;
                maxSubjId = rs.getLong(3) + 100L;
                maxMentionId = rs.getLong(4) + 100L;
            }
            try (ResultSet rs = st.executeQuery(
                "SELECT id, document_id, chunk_key, content, embed_text, chunk_vector::text, chunk_index, start_char, end_char, section_path " +
                "FROM w_musique_subject_v5.chunk ORDER BY id")) {
                while (rs.next()) {
                    baseChunks.add(new Object[]{
                        rs.getLong(1), rs.getLong(2), rs.getString(3), rs.getString(4), rs.getString(5),
                        rs.getString(6), rs.getLong(7), rs.getLong(8), rs.getLong(9), rs.getString(10)
                    });
                }
            }
        }
        int baseN = baseChunks.size();
        System.out.println("[TkdePgScaleBench] Loaded " + baseN + " base chunks from w_musique_subject_v5");

        Map<String, Object> scalesOut = new LinkedHashMap<>();
        for (String sStr : scalesCsv.split(",")) {
            int targetChunks = Integer.parseInt(sStr.trim());
            String schema = "tkde_scale_" + targetChunks;
            System.out.println("=== Scaling to " + targetChunks + " chunks in schema " + schema + " ===");
            System.out.flush();

            try (Connection admin = DriverManager.getConnection(pgUrl, baseProps); Statement st = admin.createStatement()) {
                st.execute("DROP SCHEMA IF EXISTS " + schema + " CASCADE");
                st.execute("CREATE SCHEMA " + schema);
            }

            Properties sProps = new Properties();
            sProps.putAll(baseProps);
            sProps.setProperty("currentSchema", schema + ",public");

            try (PostgreSQLRepository pgRepo = new PostgreSQLRepository(pgUrl, sProps, 300)) {
                OntologyWorld world = OntologyWorld.builder()
                    .definitions(defs)
                    .repository(pgRepo)
                    .eventBus(new InMemoryEventBus())
                    .textEmbedder(embedder)
                    .build();

                long tLoad0 = System.nanoTime();
                try (Connection pc = DriverManager.getConnection(pgUrl, sProps)) {
                    pc.setAutoCommit(false);
                    try (Statement st = pc.createStatement()) {
                        st.execute("ALTER TABLE chunk ALTER COLUMN chunk_vector TYPE public.vector(768) USING chunk_vector::public.vector(768)");
                        st.execute("ALTER TABLE document ALTER COLUMN summary_vector TYPE public.vector(768) USING summary_vector::public.vector(768)");
                        st.execute("ALTER TABLE subject ALTER COLUMN subject_vector TYPE public.vector(768) USING subject_vector::public.vector(768)");
                    }
                    copyBaseTable(pc, "w_musique_subject_v5", schema, "folder");
                    copyBaseTable(pc, "w_musique_subject_v5", schema, "document");
                    copyBaseTable(pc, "w_musique_subject_v5", schema, "documentlink");
                    copyBaseTable(pc, "w_musique_subject_v5", schema, "subject");
                    copyBaseTable(pc, "w_musique_subject_v5", schema, "chunk");
                    copyBaseTable(pc, "w_musique_subject_v5", schema, "subjectmention");
                    pc.commit();

                    int replicas = (targetChunks + baseN - 1) / baseN;
                    Random rng = new Random(42);
                    int inserted = baseN;
                    for (int r = 1; r < replicas && inserted < targetChunks; r++) {
                        int need = Math.min(baseN, targetChunks - inserted);
                        long dOff = r * maxDocId;
                        long cOff = r * maxChunkId;
                        long sOff = r * maxSubjId;
                        long mOff = r * maxMentionId;
                        try (Statement st = pc.createStatement()) {
                            st.execute("INSERT INTO document (id, folder_id, doc_key, title, file_path, summary, summary_vector, author, updated_date, updated_at, tags, sync_status) " +
                                "SELECT id+" + dOff + ", folder_id, 'r" + r + ":'||doc_key, '[R" + r + "] '||title, file_path, summary, summary_vector, author, updated_date, updated_at, tags, sync_status " +
                                "FROM w_musique_subject_v5.document");
                            st.execute("INSERT INTO subject (id, subject_key, canonical_name, aliases, summary, subject_vector, kind, sync_status, doc_freq, idf) " +
                                "SELECT id+" + sOff + ", 'r" + r + ":'||subject_key, canonical_name||' R" + r + "', aliases, summary, subject_vector, kind, sync_status, doc_freq, idf " +
                                "FROM w_musique_subject_v5.subject");
                        }
                        try (PreparedStatement pch = pc.prepareStatement(
                            "INSERT INTO chunk (id, document_id, chunk_key, content, embed_text, chunk_vector, chunk_index, start_char, end_char, section_path, sync_status) " +
                            "VALUES (?,?,?,?,?,?::public.vector(768),?,?,?,?,'SYNCED')")) {
                            for (int i = 0; i < need; i++) {
                                Object[] b = baseChunks.get(i);
                                float[] fv = VectorCodec.parse("vec:" + b[5]);
                                double nsq = 0.0;
                                int step = 1 + ((r * 31 + i) % 7);
                                for (int j = 0; j < fv.length; j += step) {
                                    fv[j] += (float) ((rng.nextDouble() - 0.5) * 0.22);
                                }
                                for (float x : fv) nsq += (double) x * x;
                                float inv = (float) (1.0 / Math.sqrt(Math.max(1e-12, nsq)));
                                for (int j = 0; j < fv.length; j++) fv[j] *= inv;
                                pch.setLong(1, (Long) b[0] + cOff);
                                pch.setLong(2, (Long) b[1] + dOff);
                                pch.setString(3, "dist:" + (inserted + i));
                                pch.setString(4, "[Distractor R" + r + "] " + b[3]);
                                pch.setString(5, (String) b[4]);
                                pch.setString(6, VectorCodec.brackets(fv));
                                pch.setLong(7, (Long) b[6]);
                                pch.setLong(8, (Long) b[7]);
                                pch.setLong(9, (Long) b[8]);
                                pch.setString(10, "[R" + r + "] " + b[9]);
                                pch.addBatch();
                                if ((i + 1) % 2000 == 0) pch.executeBatch();
                            }
                            pch.executeBatch();
                        }
                        long maxBaseCid = (Long) baseChunks.get(need - 1)[0];
                        try (Statement st = pc.createStatement()) {
                            st.execute("INSERT INTO subjectmention (id, subject_id, chunk_id, sentence_idx, salience, role, sync_status) " +
                                "SELECT id+" + mOff + ", CASE WHEN id % 10 = 0 THEN subject_id ELSE subject_id+" + sOff + " END, " +
                                "chunk_id+" + cOff + ", sentence_idx, salience, role, sync_status " +
                                "FROM w_musique_subject_v5.subjectmention WHERE chunk_id <= " + maxBaseCid);
                        }
                        pc.commit();
                        inserted += need;
                    }
                    double loadSec = (System.nanoTime() - tLoad0) / 1e9;

                    long tHnsw0 = System.nanoTime();
                    try (Statement st = pc.createStatement()) {
                        st.execute("SET maintenance_work_mem = '512MB'");
                        st.execute("CREATE INDEX idx_chunk_vec_hnsw ON chunk USING hnsw (chunk_vector public.vector_cosine_ops) WITH (m = 16, ef_construction = 64)");
                    }
                    pc.commit();
                    double hnswSec = (System.nanoTime() - tHnsw0) / 1e9;

                    long tGin0 = System.nanoTime();
                    pgRepo.createFtsGinIndex("chunk", List.of("section_path", "content"));
                    pgRepo.createFtsGinIndex("subject", List.of("canonical_name", "aliases"));
                    double ginSec = (System.nanoTime() - tGin0) / 1e9;

                    long tFk0 = System.nanoTime();
                    try (Statement st = pc.createStatement()) {
                        st.execute("CREATE INDEX idx_chunk_doc_fk ON chunk (document_id)");
                        st.execute("CREATE INDEX idx_doc_folder_fk ON document (folder_id)");
                        st.execute("CREATE INDEX idx_sm_chunk_fk ON subjectmention (chunk_id)");
                        st.execute("CREATE INDEX idx_sm_subj_fk ON subjectmention (subject_id)");
                        st.execute("CREATE INDEX idx_dl_src_fk ON documentlink (source_doc_id)");
                        st.execute("ANALYZE folder");
                        st.execute("ANALYZE document");
                        st.execute("ANALYZE chunk");
                        st.execute("ANALYZE subject");
                        st.execute("ANALYZE subjectmention");
                    }
                    pc.commit();
                    double fkSec = (System.nanoTime() - tFk0) / 1e9;

                    long nChunks, nSubjs, nMentions;
                    try (Statement st = pc.createStatement();
                         ResultSet rs = st.executeQuery("SELECT (SELECT count(*) FROM chunk), (SELECT count(*) FROM subject), (SELECT count(*) FROM subjectmention)")) {
                        rs.next();
                        nChunks = rs.getLong(1);
                        nSubjs = rs.getLong(2);
                        nMentions = rs.getLong(3);
                    }
                    System.out.printf("[PG-BUILD %d] chunks=%d subjects=%d mentions=%d | load=%.1fs hnsw=%.1fs gin=%.1fs fk=%.1fs%n",
                        targetChunks, nChunks, nSubjs, nMentions, loadSec, hnswSec, ginSec, fkSec);
                    System.out.flush();

                    int warm = Math.min(5, queries.size());
                    for (int w = 0; w < warm; w++) {
                        String qEsc = esc(queries.get(w));
                        world.eval("chunks.nearest(c -> c.chunk_vector)(\"" + qEsc + "\").take(10).map(c -> c.chunk_key).to_list()");
                        world.eval("chunks.fts(c -> [c.section_path, c.content])(\"" + qEsc + "\").take(10).map(c -> c.chunk_key).to_list()");
                        world.eval(lightNoRerankExpr(qEsc));
                    }

                    int nEval = Math.min(30, queries.size());
                    List<Double> msNearest = new ArrayList<>(), msFts = new ArrayList<>(), msHybrid = new ArrayList<>(), msLight = new ArrayList<>();
                    double r5Nearest = 0.0, r5Hybrid = 0.0, r5Light = 0.0;
                    for (int qi = 0; qi < nEval; qi++) {
                        String qEsc = esc(queries.get(qi));
                        Set<Integer> g = golds.get(qi);

                        long s0 = System.nanoTime();
                        Object rN = world.eval("chunks.nearest(c -> c.chunk_vector)(\"" + qEsc + "\").take(10).map(c -> c.chunk_key).to_list()").toJava();
                        msNearest.add((System.nanoTime() - s0) / 1e6);
                        r5Nearest += scoreR5(rN, g);

                        long s1 = System.nanoTime();
                        world.eval("chunks.fts(c -> [c.section_path, c.content])(\"" + qEsc + "\").take(10).map(c -> c.chunk_key).to_list()").toJava();
                        msFts.add((System.nanoTime() - s1) / 1e6);

                        long s2 = System.nanoTime();
                        Object rH = world.eval("let zc = chunks.take(0); zc.blend(chunks.nearest(c -> c.chunk_vector)(\"" + qEsc + "\"))(0.75).blend(chunks.fts(c -> [c.section_path, c.content])(\"" + qEsc + "\"))(0.25).take(10).map(c -> c.chunk_key).to_list()").toJava();
                        msHybrid.add((System.nanoTime() - s2) / 1e6);
                        r5Hybrid += scoreR5(rH, g);

                        long s3 = System.nanoTime();
                        Object rL = world.eval(lightNoRerankExpr(qEsc)).toJava();
                        msLight.add((System.nanoTime() - s3) / 1e6);
                        r5Light += scoreR5(rL, g);
                    }

                    Collections.sort(msNearest); Collections.sort(msFts); Collections.sort(msHybrid); Collections.sort(msLight);
                    Map<String, Object> sr = new LinkedHashMap<>();
                    sr.put("chunks", nChunks);
                    sr.put("subjects", nSubjs);
                    sr.put("subject_mentions", nMentions);
                    sr.put("total_tuples", nChunks + nSubjs + nMentions);
                    sr.put("load_s", Math.round(loadSec * 100.0) / 100.0);
                    sr.put("hnsw_build_s", Math.round(hnswSec * 100.0) / 100.0);
                    sr.put("gin_build_s", Math.round(ginSec * 100.0) / 100.0);
                    sr.put("fk_analyze_s", Math.round(fkSec * 100.0) / 100.0);
                    sr.put("nearest_p50_ms", pct(msNearest, 0.50));
                    sr.put("nearest_p95_ms", pct(msNearest, 0.95));
                    sr.put("fts_gin_p50_ms", pct(msFts, 0.50));
                    sr.put("fts_gin_p95_ms", pct(msFts, 0.95));
                    sr.put("hybrid_p50_ms", pct(msHybrid, 0.50));
                    sr.put("hybrid_p95_ms", pct(msHybrid, 0.95));
                    sr.put("light_no_rerank_multihop_p50_ms", pct(msLight, 0.50));
                    sr.put("light_no_rerank_multihop_p95_ms", pct(msLight, 0.95));
                    sr.put("nearest_r5_pct", Math.round((r5Nearest / nEval) * 10000.0) / 100.0);
                    sr.put("hybrid_r5_pct", Math.round((r5Hybrid / nEval) * 10000.0) / 100.0);
                    sr.put("light_no_rerank_r5_pct", Math.round((r5Light / nEval) * 10000.0) / 100.0);
                    scalesOut.put(String.valueOf(targetChunks), sr);
                    System.out.println("[PG-SCALE-DONE " + targetChunks + "] " + JSON.writeValueAsString(sr));
                    System.out.flush();
                }
            } finally {
                try (Connection admin = DriverManager.getConnection(pgUrl, baseProps); Statement st = admin.createStatement()) {
                    st.execute("DROP SCHEMA IF EXISTS " + schema + " CASCADE");
                }
            }
        }

        Map<String, Object> report = new LinkedHashMap<>();
        report.put("host", "4-vCPU Xeon Platinum (PostgreSQL 16 + pgvector 1.0.0 HNSW + GIN FTS)");
        report.put("n_eval_queries", Math.min(30, queries.size()));
        report.put("scales", scalesOut);
        Files.writeString(Path.of(outPath), JSON.writerWithDefaultPrettyPrinter().writeValueAsString(report));
        System.out.println("TKDE_PG_SCALE_COMPLETE -> " + outPath);
    }
}
