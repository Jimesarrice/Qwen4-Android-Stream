package com.mobiinfer.demo;

import java.io.BufferedReader;
import java.io.File;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import org.json.JSONObject;

/** Text-stream adapter to the optional MobiInfer v0.4.7 Android JNI runtime. */
public final class LlamaEngine {
    private native void init(String libraryDirectory);
    private native int load(String model, String experts, int memoryMiB, int context);
    private native int prepare();
    private native int processUserPrompt(String prompt, int maxTokens);
    private native String generateNextToken();
    private native double[] readPerformanceStatsNative();
    private native void unload();

    private static void check(int status, String operation) {
        if (status != 0) throw new IllegalStateException(operation + " failed (" + status + ")");
    }

    private void respond(String prompt, int maxTokens) throws Exception {
        if (prompt.trim().isEmpty() || maxTokens <= 0)
            throw new IllegalArgumentException("Expected nonempty prompt and positive max_tokens");
        long start = System.nanoTime();
        check(processUserPrompt(prompt, maxTokens), "submit");
        long first = 0;
        String piece;
        while ((piece = generateNextToken()) != null) {
            if (piece.isEmpty()) continue;
            if (first == 0) first = System.nanoTime();
            System.out.println(new JSONObject().put("delta", piece));
        }
        long end = System.nanoTime();
        double[] stats = readPerformanceStatsNative();
        if (first == 0 || stats[2] <= 0 || stats[3] <= 0)
            throw new IllegalStateException("Missing generated output or decode metrics");
        System.out.println(new JSONObject().put("done", true)
            .put("prompt_tokens", (int) stats[1]).put("completion_tokens", (int) stats[3])
            .put("prefill_ms", stats[0]).put("decode_ms", stats[2])
            .put("decode_tok_s", 1000 * stats[3] / stats[2])
            .put("ttft_s", (first - start) / 1e9).put("elapsed_s", (end - start) / 1e9));
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 4)
            throw new IllegalArgumentException("Expected library_dir weights_dir memory_MiB context");
        File lib = new File(args[0]);
        System.load(new File(lib, "libmobiinfer.so").getAbsolutePath());
        LlamaEngine engine = new LlamaEngine();
        engine.init(lib.getAbsolutePath());
        File root = new File(args[1]);
        check(engine.load(new File(root, "dense/minicpm47-q2kdense-q1exp-30tps.gguf").getPath(),
            new File(root, "experts").getPath(), Integer.parseInt(args[2]),
            Integer.parseInt(args[3])), "load");
        check(engine.prepare(), "prepare");
        try {
            System.out.println(new JSONObject().put("ready", true));
            BufferedReader input = new BufferedReader(
                new InputStreamReader(System.in, StandardCharsets.UTF_8));
            String line;
            while ((line = input.readLine()) != null) {
                JSONObject request = new JSONObject(line);
                engine.respond(request.getString("prompt"), request.optInt("max_tokens", 64));
            }
        } finally {
            engine.unload();
        }
    }
}
