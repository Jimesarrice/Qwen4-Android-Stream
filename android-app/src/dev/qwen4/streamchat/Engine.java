package dev.qwen4.streamchat;

import android.content.Context;
import android.os.SystemClock;
import android.util.Log;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.Proxy;
import java.net.URL;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.CancellationException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static java.nio.charset.StandardCharsets.UTF_8;

final class Engine {
    private static final String TAG = "Qwen4Stream";
    private static final Pattern LISTENING =
            Pattern.compile("^bmoe-server .+ listening on http://127\\.0\\.0\\.1:(\\d+)/?$");
    private final Context context;
    private final File nativeDirectory;
    private final File state;
    private volatile Session session;
    private boolean npuFailed;

    Engine(Context context) {
        this.context = context.getApplicationContext();
        nativeDirectory = new File(context.getApplicationInfo().nativeLibraryDir);
        state = new File(context.getNoBackupFilesDir(), "engine");
    }

    void generate(File model, boolean useNpu, AtomicBoolean cancelled, JSONArray messages,
                  Consumer<String> status, Consumer<String> answer) throws Exception {
        Session running;
        try {
            running = ready(model, useNpu && !npuFailed, cancelled, status);
        } catch (IOException failure) {
            if (!useNpu || npuFailed || cancelled.get()) throw failure;
            Log.w(TAG, "HTP startup failed, using CPU", failure);
            npuFailed = true;
            stop();
            status.accept("NPU 初始化失败，正在切换 CPU");
            running = ready(model, false, cancelled, status);
        }
        boolean onNpu = running.npu;
        status.accept(onNpu ? "NPU 投影 · 正在生成" :
                useNpu ? "CPU 回退 · 正在生成" : "CPU · 正在生成");
        JSONObject body = new JSONObject().put("model", running.modelId)
                .put("messages", messages).put("max_tokens", 256)
                .put("temperature", 0).put("stream", true);
        HttpURLConnection http = running.open("/v1/chat/completions", 90000);
        try {
            byte[] bytes = body.toString().getBytes(UTF_8);
            http.setRequestMethod("POST");
            http.setRequestProperty("Content-Type", "application/json; charset=utf-8");
            http.setRequestProperty("Accept", "text/event-stream");
            http.setDoOutput(true);
            http.setFixedLengthStreamingMode(bytes.length);
            try (OutputStream out = http.getOutputStream()) {
                out.write(bytes);
            }
            checkResponse(http);
            if (stream(http, cancelled, answer).trim().isEmpty()) {
                throw new IOException("模型未返回文本，可尝试换一种问法");
            }
            status.accept(onNpu ? "NPU 投影 · 就绪" : useNpu ? "CPU 回退 · 就绪" : "CPU · 就绪");
        } finally {
            http.disconnect();
        }
    }

    private static String stream(HttpURLConnection http, AtomicBoolean cancelled,
                                 Consumer<String> answer) throws Exception {
        StringBuilder text = new StringBuilder();
        try (BufferedReader in = new BufferedReader(new InputStreamReader(http.getInputStream(), UTF_8))) {
            for (String line; (line = in.readLine()) != null; ) {
                checkCancelled(cancelled);
                if (!line.startsWith("data:")) continue;
                String data = line.substring(5).trim();
                if (data.equals("[DONE]")) return text.toString();
                JSONObject event = new JSONObject(data);
                JSONObject error = event.optJSONObject("error");
                if (error != null) throw new IOException(error.optString("message", "生成失败"));
                JSONArray choices = event.optJSONArray("choices");
                JSONObject choice = choices == null ? null : choices.optJSONObject(0);
                JSONObject delta = choice == null ? null : choice.optJSONObject("delta");
                if (delta == null || delta.isNull("content")) continue;
                JSONObject detail = event.optJSONObject("bmoe");
                if (detail != null && detail.optBoolean("reset")) text.setLength(0);
                text.append(delta.getString("content"));
                answer.accept(text.toString());
            }
        }
        checkCancelled(cancelled);
        throw new IOException("回复连接中断");
    }

    private Session ready(File model, boolean npu, AtomicBoolean cancelled,
                          Consumer<String> status) throws Exception {
        checkCancelled(cancelled);
        Session running = session;
        if (running != null && running.isAlive() && running.npu == npu && running.modelId != null) {
            return running;
        }
        if (running != null) {
            running.stop();
            if (!running.awaitExit()) throw new IOException("上一个引擎仍在退出");
        }
        checkCancelled(cancelled);
        status.accept(npu ? "正在加载模型与 NPU 后端…" : "正在加载模型（CPU）…");
        Files.createDirectories(state.toPath());
        if (npu) prepareDsp();
        String key = UUID.randomUUID().toString();
        Files.write(new File(state, "key").toPath(), key.getBytes(UTF_8));
        checkCancelled(cancelled);
        if (npu) {
            NpuConnection service = new NpuConnection(context);
            running = new Session(null, service, service.start(), key);
        } else {
            Process process = startCpu(model);
            running = new Session(process, null, process.getInputStream(), key);
        }
        session = running;
        try {
            checkCancelled(cancelled);
            long deadline = SystemClock.elapsedRealtime() + 90000;
            while (SystemClock.elapsedRealtime() < deadline) {
                checkCancelled(cancelled);
                if (!running.isAlive()) throw new IOException("引擎启动失败 · " + running.lastLog);
                if (running.port != 0) {
                    JSONObject info = running.get("/api/info");
                    if (info != null && "error".equals(info.optString("state"))) {
                        throw new IOException("模型加载失败 · " + info.optString("error", running.lastLog));
                    }
                    if (info != null && "ready".equals(info.optString("state"))) {
                        running.modelId = running.getModelId(model);
                        return running;
                    }
                }
                Thread.sleep(350);
            }
            throw new IOException("模型加载超时");
        } catch (Exception e) {
            stop();
            throw e;
        }
    }

    private void prepareDsp() throws IOException {
        File dsp = new File(state, "dsp");
        Files.createDirectories(dsp.toPath());
        for (String name : context.getAssets().list("dsp")) {
            try (InputStream in = context.getAssets().open("dsp/" + name)) {
                Files.copy(in, new File(dsp, name).toPath(), StandardCopyOption.REPLACE_EXISTING);
            }
        }
    }

    private Process startCpu(File model) throws IOException {
        File launcher = new File(nativeDirectory, "libqwen4-launcher.so");
        ProcessBuilder builder = new ProcessBuilder(launcher.getPath(), "serve", model.getPath());
        builder.directory(state).redirectErrorStream(true);
        Map<String, String> env = builder.environment();
        env.put("LD_LIBRARY_PATH", nativeDirectory.getPath());
        env.put("Q4_APP_STATE_DIR", state.getPath());
        env.put("Q4_APP_PARENT_PID", Integer.toString(android.os.Process.myPid()));
        return builder.start();
    }

    void stop() {
        Session current = session;
        if (current != null) current.stop();
    }

    void resetFallback() {
        npuFailed = false;
    }

    private static void checkCancelled(AtomicBoolean cancelled) {
        if (cancelled.get() || Thread.currentThread().isInterrupted()) throw new CancellationException();
    }

    private static void checkResponse(HttpURLConnection http) throws Exception {
        int code = http.getResponseCode();
        if (code >= 200 && code < 300) return;
        try (InputStream in = http.getErrorStream()) {
            if (in != null) {
                String body = readText(in, 8192);
                try {
                    JSONObject error = new JSONObject(body).optJSONObject("error");
                    if (error != null) throw new IOException(error.optString("message", "HTTP " + code));
                } catch (org.json.JSONException ignored) {
                    // The response may be a plain HTTP error.
                }
            }
        }
        throw new IOException("引擎请求失败 · HTTP " + code);
    }

    static String readText(InputStream in, int limit) throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        byte[] buffer = new byte[4096];
        while (bytes.size() < limit) {
            int n = in.read(buffer, 0, Math.min(buffer.length, limit - bytes.size()));
            if (n == -1) break;
            bytes.write(buffer, 0, n);
        }
        return new String(bytes.toByteArray(), UTF_8);
    }

    private static final class Session {
        final Process process;
        final NpuConnection service;
        final boolean npu;
        final String key;
        volatile int port;
        volatile String lastLog = "请检查模型与可用内存";
        String modelId;

        boolean isAlive() { return npu ? service.isAlive() : process.isAlive(); }
        void stop() {
            if (npu) service.close();
            else process.destroyForcibly();
        }
        boolean awaitExit() throws InterruptedException {
            return npu ? service.exited.await(2, TimeUnit.SECONDS) : process.waitFor(2, TimeUnit.SECONDS);
        }

        Session(Process process, NpuConnection service, InputStream output, String key) {
            this.process = process;
            this.service = service;
            this.npu = service != null;
            this.key = key;
            Thread reader = new Thread(() -> {
                try (BufferedReader log = new BufferedReader(new InputStreamReader(output, UTF_8))) {
                    for (String line; (line = log.readLine()) != null; ) {
                        lastLog = line.length() > 240 ? line.substring(0, 240) : line;
                        Matcher match = LISTENING.matcher(line);
                        boolean listening = match.matches();
                        if (listening) port = Integer.parseInt(match.group(1));
                        if (listening || line.startsWith("q4_lite:") || line.contains("HTP0")
                                || line.contains("load_backend:") || line.contains("ggml-hex:")
                                || line.contains("answer:") || line.startsWith("qwen4-stream:")) {
                            Log.i(TAG, line);
                        }
                    }
                } catch (IOException ignored) {
                    // A cancelled or stopped child closes the output pipe.
                }
            }, "qwen4-engine-log");
            reader.start();
        }

        HttpURLConnection open(String path, int readTimeout) throws IOException {
            URL url = new URL("http://127.0.0.1:" + port + path);
            HttpURLConnection http = (HttpURLConnection) url.openConnection(Proxy.NO_PROXY);
            http.setInstanceFollowRedirects(false);
            http.setUseCaches(false);
            http.setConnectTimeout(1500);
            http.setReadTimeout(readTimeout);
            http.setRequestProperty("Authorization", "Bearer " + key);
            return http;
        }

        JSONObject get(String path) throws Exception {
            HttpURLConnection http = open(path, 1500);
            try {
                checkResponse(http);
                try (InputStream in = http.getInputStream()) {
                    return new JSONObject(readText(in, 16384));
                }
            } catch (java.net.SocketTimeoutException | java.net.ConnectException starting) {
                return null;
            } finally {
                http.disconnect();
            }
        }

        String getModelId(File model) throws Exception {
            JSONObject list = get("/v1/models");
            JSONArray data = list == null ? null : list.optJSONArray("data");
            JSONObject first = data == null ? null : data.optJSONObject(0);
            String id = first == null ? "" : first.optString("id");
            if (id.isEmpty()) throw new IOException("引擎未报告已加载的模型 · " + model.getName());
            return id;
        }
    }
}
