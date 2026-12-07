package dev.qwen4.streamchat;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.text.InputFilter;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.view.inputmethod.InputMethodManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

import static java.nio.charset.StandardCharsets.UTF_8;

public final class ChatActivity extends Activity {
    private static final int IMPORT = 1;
    private static final int INK = Color.rgb(23, 45, 43);
    private static final int MUTED = Color.rgb(69, 95, 88);
    private static final int PAPER = Color.rgb(246, 248, 246);
    private static final int MINT = Color.rgb(220, 237, 228);
    private static final int GREEN = Color.rgb(20, 93, 80);
    private static final int HISTORY_LIMIT = 32;
    private static final int CONTEXT_BYTES = 3200;

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final List<Turn> turns = new ArrayList<>();
    private final AtomicBoolean cancelled = new AtomicBoolean();
    private SharedPreferences prefs;
    private Engine engine;
    private Models models;
    private ScrollView scroll;
    private LinearLayout conversation;
    private TextView status;
    private EditText composer;
    private Button send;
    private Button settings;
    private Button clear;
    private Button importModels;
    private Engine.Mode mode;
    private boolean busy;
    private boolean generating;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        prefs = getSharedPreferences("chat", MODE_PRIVATE);
        mode = Engine.Mode.fromIndex(prefs.getInt("mode", prefs.getBoolean("npu", false) ? 1 : 0));
        engine = new Engine(this);
        restoreTurns();
        buildView();
        try {
            models = new Models(this);
            refresh();
        } catch (Exception e) {
            status.setText("模型目录不可用 · " + e.getMessage());
        }
        if (saved != null) composer.setText(saved.getString("draft", ""));
    }

    @Override
    protected void onStart() {
        super.onStart();
        if (!busy && models != null) refresh();
    }

    @Override
    protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        out.putString("draft", composer.getText().toString());
    }

    private void buildView() {
        LinearLayout root = column();
        root.setBackgroundColor(PAPER);
        root.setPadding(dp(18), 0, dp(18), 0);
        root.setOnApplyWindowInsetsListener((view, insets) -> {
            int left, top, right, bottom;
            if (android.os.Build.VERSION.SDK_INT >= 30) {
                android.graphics.Insets edge = insets.getInsets(android.view.WindowInsets.Type.systemBars()
                        | android.view.WindowInsets.Type.displayCutout() | android.view.WindowInsets.Type.ime());
                left = edge.left; top = edge.top; right = edge.right; bottom = edge.bottom;
            } else {
                left = insets.getSystemWindowInsetLeft(); top = insets.getSystemWindowInsetTop();
                right = insets.getSystemWindowInsetRight(); bottom = insets.getSystemWindowInsetBottom();
            }
            view.setPadding(dp(18) + left, dp(8) + top, dp(18) + right, dp(8) + bottom);
            return insets;
        });

        LinearLayout bar = row();
        TextView title = label("Qwen4", 26, INK);
        title.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        bar.addView(title, new LinearLayout.LayoutParams(0, dp(48), 1));
        clear = button("新对话", false);
        clear.setOnClickListener(v -> new AlertDialog.Builder(this).setTitle("开始新对话？")
                .setMessage("当前对话记录将被清除。")
                .setNegativeButton("取消", null)
                .setPositiveButton("新对话", (dialog, which) -> {
                    turns.clear();
                    saveTurns();
                    drawTurns();
                    refresh();
                }).show());
        bar.addView(clear);
        settings = button("模型", false);
        settings.setOnClickListener(v -> showSettings());
        bar.addView(settings);
        root.addView(bar);

        status = label("", 13, MUTED);
        status.setPadding(0, dp(4), 0, dp(10));
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        root.addView(status);

        importModels = button("导入 GGUF 分片", true);
        importModels.setOnClickListener(v -> pickModels());
        root.addView(importModels);
        scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        conversation = column();
        scroll.addView(conversation);
        root.addView(scroll, new LinearLayout.LayoutParams(-1, 0, 1));

        LinearLayout compose = row();
        compose.setGravity(Gravity.BOTTOM);
        compose.setBaselineAligned(false);
        compose.setPadding(0, dp(8), 0, 0);
        composer = new EditText(this);
        composer.setTextColor(INK);
        composer.setHintTextColor(MUTED);
        composer.setHint("输入消息");
        composer.setTextSize(16);
        composer.setMaxLines(5);
        composer.setInputType(android.text.InputType.TYPE_CLASS_TEXT
                | android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        composer.setFilters(new InputFilter[]{new InputFilter.LengthFilter(1600)});
        composer.setPadding(dp(14), dp(12), dp(14), dp(12));
        composer.setBackground(panel(Color.WHITE, 16));
        LinearLayout.LayoutParams input = new LinearLayout.LayoutParams(0, -2, 1);
        input.rightMargin = dp(8);
        compose.addView(composer, input);
        send = button("发送", true);
        send.setEnabled(false);
        send.setOnClickListener(v -> {
            if (generating) stopGeneration();
            else submit();
        });
        compose.addView(send);
        root.addView(compose);
        setContentView(root);
        drawTurns();
    }

    private void refresh() {
        int present = models == null ? 0 : models.present();
        if (present == 2) status.setText("35B-A3B · UD-IQ2_M · " + mode.label);
        else status.setText("首次使用需要导入两片 UD-IQ2_M 模型（" + present + "/2）");
        controls();
    }

    private void controls() {
        boolean ready = models != null && models.present() == 2;
        importModels.setVisibility(ready ? View.GONE : View.VISIBLE);
        importModels.setEnabled(!busy);
        clear.setEnabled(!busy && !turns.isEmpty());
        settings.setEnabled(!busy);
        composer.setEnabled(!busy && ready);
        send.setText(generating ? "停止" : "发送");
        send.setEnabled(generating ? !cancelled.get() : !busy && ready);
        if (busy) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }

    private void showSettings() {
        new AlertDialog.Builder(this).setTitle("Qwen4-35B-A3B")
                .setSingleChoiceItems(new String[]{Engine.Mode.CPU.label, Engine.Mode.NPU.label, Engine.Mode.HYBRID.label}, mode.ordinal(),
                        (dialog, index) -> {
                            mode = Engine.Mode.fromIndex(index);
                            prefs.edit().putInt("mode", mode.ordinal()).apply();
                            engine.resetFallback();
                            engine.stop();
                            refresh();
                            dialog.dismiss();
                        })
                .setNeutralButton("导入 GGUF", (dialog, which) -> pickModels())
                .setNegativeButton("关闭", null).show();
    }

    private void pickModels() {
        if (models == null) return;
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("*/*")
                .addCategory(Intent.CATEGORY_OPENABLE).putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
        startActivityForResult(intent, IMPORT);
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request != IMPORT || result != RESULT_OK || data == null || models == null) return;
        List<Uri> files = new ArrayList<>();
        ClipData clip = data.getClipData();
        if (clip != null) {
            for (int i = 0; i < clip.getItemCount(); i++) files.add(clip.getItemAt(i).getUri());
        } else if (data.getData() != null) {
            files.add(data.getData());
        }
        if (files.isEmpty()) return;
        busy = true;
        controls();
        status.setText("正在检查所选模型…");
        worker.execute(() -> {
            String error = null;
            try {
                models.importFiles(files, this::postStatus);
            } catch (Exception e) {
                error = "导入失败 · " + e.getMessage();
            }
            String resultText = error;
            runOnUiThread(() -> {
                if (isDestroyed()) return;
                busy = false;
                refresh();
                if (resultText != null) status.setText(resultText);
            });
        });
    }

    private void submit() {
        String prompt = composer.getText().toString().trim();
        if (prompt.isEmpty() || busy || models == null || models.present() != 2) return;
        JSONArray messages;
        try {
            messages = buildMessages(prompt);
        } catch (Exception e) {
            status.setText(e.getMessage());
            return;
        }
        composer.setText("");
        getSystemService(InputMethodManager.class).hideSoftInputFromWindow(composer.getWindowToken(), 0);
        Turn turn = new Turn(prompt, "", false);
        turns.add(turn);
        if (turns.size() > HISTORY_LIMIT) turns.remove(0);
        drawTurns();
        saveTurns();
        busy = true;
        generating = true;
        cancelled.set(false);
        controls();
        status.setText("正在准备推理…");
        Engine.Mode requested = mode;
        worker.execute(() -> {
            String error = null;
            try {
                engine.generate(models.first(), requested, cancelled, messages, this::postStatus, text ->
                    runOnUiThread(() -> {
                        if (isDestroyed() || cancelled.get()) return;
                        turn.answer = text;
                        turn.bubble.setText(text);
                        turn.bubble.setVisibility(View.VISIBLE);
                        showLatest();
                    }));
            } catch (Exception e) {
                error = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
            }
            String resultText = error;
            runOnUiThread(() -> {
                if (isDestroyed()) return;
                boolean stopped = cancelled.get();
                turn.complete = !stopped && resultText == null;
                generating = false;
                busy = false;
                saveTurns();
                controls();
                if (stopped) status.setText("生成已停止");
                else if (resultText != null) status.setText("生成失败 · " + resultText);
            });
        });
    }

    private JSONArray buildMessages(String prompt) throws Exception {
        int budget = CONTEXT_BYTES - prompt.getBytes(UTF_8).length;
        if (budget < 0) throw new IllegalArgumentException("消息太长，请缩短后再发送");
        List<Turn> recent = new ArrayList<>();
        for (int i = turns.size() - 1; i >= 0; i--) {
            Turn turn = turns.get(i);
            if (!turn.complete) continue;
            budget -= 30 + turn.prompt.getBytes(UTF_8).length + turn.answer.getBytes(UTF_8).length;
            if (budget < 0) break;
            recent.add(turn);
        }
        JSONArray messages = new JSONArray();
        for (int i = recent.size() - 1; i >= 0; i--) {
            Turn turn = recent.get(i);
            messages.put(message("user", turn.prompt)).put(message("assistant", turn.answer));
        }
        return messages.put(message("user", prompt));
    }

    private static JSONObject message(String role, String content) throws JSONException {
        return new JSONObject().put("role", role).put("content", content);
    }

    private void stopGeneration() {
        cancelled.set(true);
        engine.stop();
        controls();
        status.setText("正在停止…");
    }

    private void postStatus(String text) {
        runOnUiThread(() -> {
            if (!isDestroyed() && (!generating || !cancelled.get())) status.setText(text);
        });
    }

    @Override
    protected void onStop() {
        if (generating) stopGeneration();
        else engine.stop();
        super.onStop();
    }

    @Override
    protected void onDestroy() {
        worker.shutdownNow();
        super.onDestroy();
    }

    private void restoreTurns() {
        try {
            JSONArray history = new JSONArray(prefs.getString("turns", "[]"));
            for (int i = 0; i < history.length(); i++) {
                JSONObject turn = history.getJSONObject(i);
                turns.add(new Turn(turn.getString("prompt"), turn.getString("answer"),
                        turn.optBoolean("complete")));
            }
        } catch (JSONException ignored) {
            turns.clear();
        }
    }

    private void saveTurns() {
        JSONArray history = new JSONArray();
        try {
            for (Turn turn : turns) {
                history.put(new JSONObject().put("prompt", turn.prompt).put("answer", turn.answer)
                        .put("complete", turn.complete));
            }
        } catch (JSONException invalid) {
            return;
        }
        prefs.edit().putString("turns", history.toString()).apply();
    }

    private void drawTurns() {
        conversation.removeAllViews();
        if (turns.isEmpty()) {
            TextView intro = label("开始一段本地对话", 23, INK);
            intro.setGravity(Gravity.CENTER);
            intro.setPadding(0, dp(32), 0, dp(32));
            conversation.addView(intro, new LinearLayout.LayoutParams(-1, 0, 1));
        }
        for (Turn turn : turns) {
            bubble(turn.prompt, true);
            turn.bubble = bubble(turn.answer, false);
            if (turn.answer.isEmpty()) turn.bubble.setVisibility(View.GONE);
        }
        showLatest();
    }

    private TextView bubble(String text, boolean user) {
        TextView view = label(text, 16, INK);
        view.setTextIsSelectable(true);
        view.setMaxWidth(dp(620));
        view.setPadding(dp(14), dp(10), dp(14), dp(10));
        view.setBackground(panel(user ? MINT : Color.WHITE, 15));
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(-2, -2);
        params.gravity = user ? Gravity.END : Gravity.START;
        params.setMargins(user ? dp(24) : 0, dp(7), user ? 0 : dp(24), dp(4));
        conversation.addView(view, params);
        return view;
    }

    private void showLatest() {
        scroll.post(() -> scroll.smoothScrollTo(0, conversation.getHeight()));
    }

    private LinearLayout column() {
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        return layout;
    }

    private LinearLayout row() {
        LinearLayout layout = new LinearLayout(this);
        layout.setGravity(Gravity.CENTER_VERTICAL);
        return layout;
    }

    private TextView label(String text, int size, int color) {
        TextView view = new TextView(this);
        view.setText(text);
        view.setTextSize(size);
        view.setTextColor(color);
        view.setGravity(Gravity.CENTER_VERTICAL);
        return view;
    }

    private Button button(String text, boolean primary) {
        Button button = new Button(this);
        button.setAllCaps(false);
        button.setText(text);
        int color = primary ? Color.WHITE : GREEN;
        button.setTextColor(new ColorStateList(new int[][]{new int[]{-android.R.attr.state_enabled}, new int[0]},
                new int[]{MUTED, color}));
        button.setMinWidth(0);
        button.setMinimumWidth(0);
        button.setMinimumHeight(dp(48));
        button.setPadding(dp(13), 0, dp(13), 0);
        button.setBackground(new RippleDrawable(ColorStateList.valueOf(0x280F3B29),
                panel(primary ? GREEN : PAPER, 14), null));
        return button;
    }

    private GradientDrawable panel(int color, int radius) {
        GradientDrawable shape = new GradientDrawable();
        shape.setColor(color);
        shape.setCornerRadius(dp(radius));
        return shape;
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    private static final class Turn {
        final String prompt;
        String answer;
        boolean complete;
        TextView bubble;

        Turn(String prompt, String answer, boolean complete) {
            this.prompt = prompt;
            this.answer = answer;
            this.complete = complete;
        }
    }
}
