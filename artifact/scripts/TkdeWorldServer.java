import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import org.twelve.entitir.ontology.db.EntitirRepository;
import org.twelve.entitir.ontology.db.PostgreSQLRepository;
import org.twelve.entitir.ontology.db.SQLiteRepository;
import org.twelve.entitir.ontology.event.InMemoryEventBus;
import org.twelve.entitir.ontology.vector.TextEmbedder;
import org.twelve.entitir.ontology.vector.TextReranker;
import org.twelve.entitir.ontology.vector.VectorRuntime;
import org.twelve.entitir.ontology.world.OntologyWorld;
import org.twelve.gcp.interpreter.value.Value;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.*;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;

public final class TkdeWorldServer {
    private static final ObjectMapper JSON = new ObjectMapper();
    private static final Map<String, String[]> DEFAULT_WORLDS = Map.of(
        "musique",  new String[]{"w_musique_subject_v5", "/var/tmp/tkde-step2/data/worlds/musique-subject-v5/snapshot.json", "/var/tmp/tkde-step2/sqlite/musique.db"},
        "2wiki",    new String[]{"w_2wikimultihopqa_subject_v4", "/var/tmp/tkde-step2/data/worlds/2wikimultihopqa-subject-v4/snapshot.json", "/var/tmp/tkde-step2/sqlite/2wiki.db"},
        "hotpot",   new String[]{"w_hotpotqa_subject_v4", "/var/tmp/tkde-step2/data/worlds/hotpotqa-subject-v4/snapshot.json", "/var/tmp/tkde-step2/sqlite/hotpot.db"},
        "multihop", new String[]{"w_7d16f41c_e5c8_49d5_b0a9_c7203a031556", "/var/tmp/tkde-step2/data/worlds/7d16f41c-e5c8-49d5-b0a9-c7203a031556/snapshot.json", "/var/tmp/tkde-step2/sqlite/multihop.db"}
    );

    private static final class WorldEntry {
        final AutoCloseable repo;
        final OntologyWorld world;
        WorldEntry(AutoCloseable repo, OntologyWorld world) {
            this.repo = repo;
            this.world = world;
        }
    }

    private static final Map<String, BlockingQueue<WorldEntry>> WORLD_POOLS = new ConcurrentHashMap<>();
    private static String pgUrl, pgUser, pgPass;
    private static boolean preferSqlite;
    private static int poolSize;
    private static TextEmbedder embedder;

    public static void main(String[] args) throws Exception {
        int port = Integer.parseInt(System.getProperty("bench.port", "18120"));
        pgUrl = System.getProperty("bench.pgUrl", "jdbc:postgresql://127.0.0.1:5432/tkde_bench");
        pgUser = System.getProperty("bench.pgUser", "tkde_bench");
        pgPass = System.getProperty("bench.pgPass", System.getenv().getOrDefault("TKDE_PG_PASS", "tkde_bench"));
        preferSqlite = Boolean.parseBoolean(System.getProperty("bench.preferSqlite", "true"));
        poolSize = Math.max(1, Integer.parseInt(System.getProperty("bench.pool", "3")));
        String bgeBase = System.getProperty("bench.bgeBase", "http://127.0.0.1:18119");

        HttpClient http = HttpClient.newBuilder()
            .version(HttpClient.Version.HTTP_1_1)
            .connectTimeout(Duration.ofSeconds(10))
            .build();

        embedder = new HttpBgeEmbedder(http, URI.create(bgeBase + "/v1/embeddings"), "BAAI/bge-base-en-v1.5", 768);
        TextReranker reranker = new HttpBgeReranker(http, URI.create(bgeBase + "/v1/rerank"), "BAAI/bge-reranker-v2-m3-int8");
        VectorRuntime.installReranker(reranker);

        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", port), 64);
        server.setExecutor(Executors.newFixedThreadPool(4));

        server.createContext("/health", ex -> sendJson(ex, 200, Map.of(
            "ok", true,
            "loaded_worlds", new ArrayList<>(WORLD_POOLS.keySet()),
            "poolSize", poolSize,
            "preferSqlite", preferSqlite,
            "reuseWithinEval", Boolean.getBoolean("entitir.rerank.reuseWithinEval"),
            "reuseScoredVectors", Boolean.getBoolean("entitir.sqlite.reuseScoredVectors")
        )));

        server.createContext("/evict", ex -> {
            try {
                JsonNode req = JSON.readTree(ex.getRequestBody());
                String w = req.path("world").asText("");
                List<String> keys = w.equals("*") ? new ArrayList<>(WORLD_POOLS.keySet()) : List.of(w);
                for (String k : keys) {
                    BlockingQueue<WorldEntry> q = WORLD_POOLS.remove(k);
                    if (q != null) {
                        WorldEntry e;
                        while ((e = q.poll()) != null) try { e.repo.close(); } catch (Exception ignore) {}
                    }
                }
                System.gc();
                sendJson(ex, 200, Map.of("ok", true, "loaded_worlds", new ArrayList<>(WORLD_POOLS.keySet())));
            } catch (Exception e) {
                sendJson(ex, 500, Map.of("ok", false, "error", String.valueOf(e)));
            }
        });

        server.createContext("/eval", ex -> {
            long t0 = System.nanoTime();
            try {
                JsonNode req = JSON.readTree(ex.getRequestBody());
                String wKey = req.path("world").asText("");
                String expr = req.path("expression").asText("");
                String schema = req.path("schema").asText("");
                String snapshot = req.path("snapshot").asText("");
                if (expr.isBlank()) {
                    sendJson(ex, 400, Map.of("ok", false, "error", "empty expression"));
                    return;
                }
                BlockingQueue<WorldEntry> pool = getOrLoadPool(wKey, schema, snapshot);
                WorldEntry entry = pool.take();
                Value val;
                try {
                    val = entry.world.eval(expr);
                } finally {
                    pool.put(entry);
                }
                Object javaVal = (val == null) ? null : val.toJava();
                double ms = (System.nanoTime() - t0) / 1e6;
                Map<String, Object> out = new LinkedHashMap<>();
                out.put("ok", true);
                out.put("value", javaVal);
                out.put("elapsed_ms", Math.round(ms * 100.0) / 100.0);
                sendJson(ex, 200, out);
            } catch (Throwable t) {
                double ms = (System.nanoTime() - t0) / 1e6;
                Map<String, Object> out = new LinkedHashMap<>();
                out.put("ok", false);
                out.put("error", t.getClass().getSimpleName() + ": " + t.getMessage());
                out.put("elapsed_ms", Math.round(ms * 100.0) / 100.0);
                sendJson(ex, 500, out);
            }
        });

        server.start();
        System.out.println("[TkdeWorldServer] Listening on http://127.0.0.1:" + port
            + " (pool=" + poolSize + ", preferSqlite=" + preferSqlite
            + ", reuseWithinEval=" + Boolean.getBoolean("entitir.rerank.reuseWithinEval")
            + ", reuseScoredVectors=" + Boolean.getBoolean("entitir.sqlite.reuseScoredVectors") + ")");
        System.out.flush();
    }

    private static BlockingQueue<WorldEntry> getOrLoadPool(String key, String schemaOverride, String snapOverride) throws Exception {
        String cacheKey = !key.isBlank() ? key : schemaOverride;
        BlockingQueue<WorldEntry> existing = WORLD_POOLS.get(cacheKey);
        if (existing != null) return existing;
        synchronized (WORLD_POOLS) {
            existing = WORLD_POOLS.get(cacheKey);
            if (existing != null) return existing;
            String schema = schemaOverride;
            String snapPath = snapOverride;
            String sqlitePath = null;
            if ((schema == null || schema.isBlank()) && DEFAULT_WORLDS.containsKey(key)) {
                schema = DEFAULT_WORLDS.get(key)[0];
                snapPath = DEFAULT_WORLDS.get(key)[1];
                sqlitePath = DEFAULT_WORLDS.get(key)[2];
            }
            if (snapPath == null || snapPath.isBlank()) {
                throw new IllegalArgumentException("Unknown world: " + key);
            }
            JsonNode snap = JSON.readTree(Files.readString(Path.of(snapPath)));
            List<String> defs = new ArrayList<>();
            for (JsonNode d : snap.path("ontologyDefinitions")) defs.add(d.asText());

            BlockingQueue<WorldEntry> pool = new ArrayBlockingQueue<>(poolSize);
            String backendDesc = "";
            for (int pi = 0; pi < poolSize; pi++) {
                EntitirRepository repo;
                AutoCloseable closeable;
                if (preferSqlite && sqlitePath != null && Files.exists(Path.of(sqlitePath))) {
                    SQLiteRepository sq = new SQLiteRepository("jdbc:sqlite:" + sqlitePath, 300);
                    repo = sq;
                    closeable = sq;
                    backendDesc = "sqlite:" + sqlitePath;
                } else {
                    Properties props = new Properties();
                    props.setProperty("user", pgUser);
                    props.setProperty("password", pgPass);
                    props.setProperty("currentSchema", schema + ",public");
                    PostgreSQLRepository pg = new PostgreSQLRepository(pgUrl, props, 300);
                    repo = pg;
                    closeable = pg;
                    backendDesc = "pg:" + schema;
                }
                OntologyWorld world = OntologyWorld.builder()
                    .definitions(defs)
                    .repository(repo)
                    .eventBus(new InMemoryEventBus())
                    .textEmbedder(embedder)
                    .build();
                pool.put(new WorldEntry(closeable, world));
            }
            WORLD_POOLS.put(cacheKey, pool);
            System.out.println("[TkdeWorldServer] Loaded pool(" + poolSize + ") " + cacheKey + " -> " + backendDesc + " (" + defs.size() + " defs)");
            System.out.flush();
            return pool;
        }
    }

    private static void sendJson(HttpExchange ex, int status, Object body) throws IOException {
        byte[] bytes = JSON.writeValueAsBytes(body);
        ex.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
        ex.sendResponseHeaders(status, bytes.length);
        try (OutputStream os = ex.getResponseBody()) { os.write(bytes); }
    }

    static final class HttpBgeEmbedder implements TextEmbedder {
        private final HttpClient http;
        private final URI uri;
        private final String model;
        private final int dims;
        private final Map<String, float[]> cache = Collections.synchronizedMap(new LinkedHashMap<>(4096, 0.75f, true) {
            @Override protected boolean removeEldestEntry(Map.Entry<String, float[]> eldest) { return size() > 16384; }
        });
        HttpBgeEmbedder(HttpClient http, URI uri, String model, int dims) {
            this.http = http; this.uri = uri; this.model = model; this.dims = dims;
        }
        @Override public String model() { return model; }
        @Override public int dims() { return dims; }
        @Override public float[] embed(String text) {
            String k = text == null ? "" : text;
            float[] hit = cache.get(k);
            if (hit != null) return hit;
            try {
                byte[] payload = JSON.writeValueAsBytes(Map.of("model", model, "input", List.of(k)));
                HttpRequest req = HttpRequest.newBuilder(uri).timeout(Duration.ofSeconds(120))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofByteArray(payload)).build();
                HttpResponse<byte[]> resp = http.send(req, HttpResponse.BodyHandlers.ofByteArray());
                if (resp.statusCode() != 200) throw new RuntimeException("embed HTTP " + resp.statusCode());
                JsonNode arr = JSON.readTree(resp.body()).path("data").get(0).path("embedding");
                float[] v = new float[arr.size()];
                for (int i = 0; i < v.length; i++) v[i] = (float) arr.get(i).asDouble();
                cache.put(k, v);
                return v;
            } catch (Exception e) { throw new RuntimeException("Embedder failed: " + e.getMessage(), e); }
        }
    }

    static final class HttpBgeReranker implements TextReranker {
        private final HttpClient http;
        private final URI uri;
        private final String model;
        HttpBgeReranker(HttpClient http, URI uri, String model) {
            this.http = http; this.uri = uri; this.model = model;
        }
        @Override public String model() { return model; }
        @Override public float[] score(String query, List<String> documents) {
            return scorePairs(Collections.nCopies(documents.size(), query), documents);
        }
        @Override public float[] scorePairs(List<String> queries, List<String> documents) {
            try {
                byte[] payload = JSON.writeValueAsBytes(Map.of("queries", queries, "documents", documents));
                HttpRequest req = HttpRequest.newBuilder(uri).timeout(Duration.ofSeconds(300))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofByteArray(payload)).build();
                HttpResponse<byte[]> resp = http.send(req, HttpResponse.BodyHandlers.ofByteArray());
                if (resp.statusCode() != 200) throw new RuntimeException("rerank HTTP " + resp.statusCode());
                JsonNode arr = JSON.readTree(resp.body()).path("logits");
                float[] out = new float[arr.size()];
                for (int i = 0; i < out.length; i++) out[i] = (float) arr.get(i).asDouble();
                return out;
            } catch (Exception e) { throw new RuntimeException("Reranker failed: " + e.getMessage(), e); }
        }
    }
}
