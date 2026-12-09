package dev.qwen4.streamchat;

import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.provider.OpenableColumns;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.util.List;
import java.util.function.Consumer;

final class Models {
    private final Context context;
    private final File directory;
    private final JSONArray manifest;
    final boolean minicpm;

    Models(Context context, boolean minicpm) throws Exception {
        this.minicpm = minicpm;
        this.context = context.getApplicationContext();
        File root = context.getExternalFilesDir("models");
        if (root == null) throw new IOException("手机存储暂不可用");
        directory = minicpm ? new File(root, "minicpm") : root;
        Files.createDirectories(directory.toPath());
        try (InputStream in = context.getAssets().open(minicpm ? "minicpm.json" : "model.json")) {
            manifest = new JSONArray(Engine.readText(in, 8192));
        }
    }

    File first() {
        return file(manifest.optJSONObject(0));
    }

    int present() {
        int count = 0;
        for (int i = 0; i < manifest.length(); i++) {
            JSONObject shard = manifest.optJSONObject(i);
            File file = file(shard);
            if (file.isFile() && file.canRead() && file.length() == shard.optLong("Size")) count++;
        }
        return count;
    }

    private File file(JSONObject shard) {
        return new File(directory, new File(shard.optString("Path")).getName());
    }

    void importFiles(List<Uri> uris, Consumer<String> progress) throws Exception {
        for (Uri uri : uris) {
            String name;
            try (Cursor cursor = context.getContentResolver().query(
                    uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
                if (cursor == null || !cursor.moveToFirst()) throw new IOException("无法读取所选文件名");
                name = cursor.getString(0);
            }
            JSONObject shard = null;
            for (int i = 0; i < manifest.length(); i++) {
                JSONObject entry = manifest.getJSONObject(i);
                if (file(entry).getName().equals(name)) {
                    shard = entry;
                    break;
                }
            }
            if (shard == null) throw new IOException("所选文件与当前模型清单不匹配：" + name);
            copy(uri, shard, progress);
        }
    }

    private void copy(Uri uri, JSONObject shard, Consumer<String> progress) throws Exception {
        File target = file(shard);
        long size = shard.getLong("Size");
        if (target.isFile() && target.length() == size) return;
        File pending = new File(directory, target.getName() + ".partial");
        Files.deleteIfExists(pending.toPath());
        if (directory.getUsableSpace() < size) throw new IOException("手机可用空间不足");
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        byte[] buffer = new byte[1024 * 1024];
        int lastPercent = -1;
        long written = 0;
        try {
            try (InputStream in = context.getContentResolver().openInputStream(uri);
                 OutputStream out = Files.newOutputStream(pending.toPath())) {
                if (in == null) throw new IOException("无法打开所选 GGUF 文件");
                for (int n; (n = in.read(buffer)) != -1; ) {
                    if (Thread.currentThread().isInterrupted()) throw new IOException("导入已中断");
                    written += n;
                    if (written > size) throw new IOException("所选分片大小与清单不符");
                    out.write(buffer, 0, n);
                    digest.update(buffer, 0, n);
                    int percent = (int) (100 * written / size);
                    if (percent != lastPercent) {
                        progress.accept("正在导入并校验分片  " + percent + "%");
                        lastPercent = percent;
                    }
                }
            }
            StringBuilder checksum = new StringBuilder();
            for (byte b : digest.digest()) checksum.append(Character.forDigit((b & 255) >> 4, 16))
                    .append(Character.forDigit(b & 15, 16));
            if (written != size || !checksum.toString().equalsIgnoreCase(shard.getString("Sha256"))) {
                throw new IOException("分片校验失败，请重新取得原始 GGUF 文件");
            }
            Files.move(pending.toPath(), target.toPath(),
                    StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(pending.toPath());
        }
    }
}
