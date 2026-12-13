package io.github.stiben7.bhrecomp;

import android.app.NativeActivity;
import android.content.SharedPreferences;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewConfiguration;
import android.widget.LinearLayout;
import android.widget.PopupWindow;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.Switch;
import android.widget.TextView;

/* The native game owns the screen; this layer adds the floating settings
   button, the settings panel and the performance readout as popup windows
   above it. Settings are saved in SharedPreferences and sent to the native
   side through nativeSet. */
public class GameActivity extends NativeActivity {
    static final int SET_RENDER_SCALE = 0, SET_TEX_SCALE = 1, SET_LINEAR = 2, SET_VOLUME = 3, SET_POST_FX = 4, SET_TEX_DUMP = 5, SET_TEX_HD = 6, SET_RELIEF = 7, SET_TOUCH = 8, SET_NO_FOG = 9, SET_VIEW_DIST = 10, SET_AO = 11;

    /* NativeActivity loads the library on its own, which Java's JNI lookup does not see */
    static { System.loadLibrary("bhrecomp"); }

    static native void nativeSet(int id, float value);
    static native long nativeFrames();

    static final int ACCENT = 0xFF4C8DFF, CARD = 0xEB12161E, CHIP = 0x1FFFFFFF, TEXT = 0xFFF2F4F8, SUBTLE = 0xFF9AA3B2;

    SharedPreferences prefs;
    final Handler handler = new Handler(Looper.getMainLooper());
    PopupWindow cogWin, panelWin, statsWin;
    CogView cog;
    TextView panelStats, statsText;
    long lastFrames = -1, lastTime;
    float fps;
    boolean shown;

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        prefs = getSharedPreferences("settings", MODE_PRIVATE);
        applyAll();
    }

    @Override public void onWindowFocusChanged(boolean focus) {
        super.onWindowFocusChanged(focus);
        if (focus) hideSystemBars();
        if (focus && !shown) { shown = true; getWindow().getDecorView().post(this::showOverlay); }
    }

    @Override protected void onDestroy() {
        handler.removeCallbacksAndMessages(null);
        for (PopupWindow w : new PopupWindow[] {cogWin, panelWin, statsWin}) if (w != null) w.dismiss();
        super.onDestroy();
    }

    void hideSystemBars() {
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY | View.SYSTEM_UI_FLAG_FULLSCREEN
                | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_LAYOUT_STABLE
                | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN);
    }

    /* ------------------------------------------------------------ settings */

    float renderScale() { return prefs.getFloat("render_scale", 4f); }
    int texScale() { return prefs.getInt("tex_scale", 4); }

    void applyAll() {
        nativeSet(SET_RENDER_SCALE, renderScale());
        nativeSet(SET_TEX_SCALE, texScale());
        nativeSet(SET_LINEAR, prefs.getBoolean("linear", false) ? 1 : 0);
        nativeSet(SET_VOLUME, prefs.getFloat("volume", 1f));
        nativeSet(SET_POST_FX, prefs.getBoolean("post_fx", true) ? 1 : 0);
        nativeSet(SET_TEX_HD, prefs.getBoolean("tex_hd", true) ? 1 : 0);
        nativeSet(SET_RELIEF, prefs.getBoolean("relief", true) ? 1 : 0);
        nativeSet(SET_TOUCH, prefs.getBoolean("touch", true) ? 1 : 0);
        nativeSet(SET_NO_FOG, prefs.getBoolean("no_fog", false) ? 1 : 0);
        nativeSet(SET_AO, prefs.getBoolean("ao", true) ? 1 : 0);
        nativeSet(SET_VIEW_DIST, Math.min(prefs.getFloat("view_dist", 1f), 4f));
        nativeSet(SET_TEX_DUMP, prefs.getBoolean("tex_dump", false) ? 1 : 0);
    }

    int dp(float v) { return (int) TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics()); }

    /* ------------------------------------------------------------- overlay */

    void showOverlay() {
        View root = getWindow().getDecorView();
        cog = new CogView();
        int size = dp(prefs.getInt("cog_size", 48));
        cogWin = new PopupWindow(cog, size, size, false);
        cogWin.setTouchable(true);
        cogWin.setClippingEnabled(false);
        cog.setAlpha(prefs.getInt("cog_alpha", 70) / 100f);
        int x = prefs.getInt("cog_x", root.getWidth() - size - dp(16)), y = prefs.getInt("cog_y", dp(16));
        cogWin.showAtLocation(root, Gravity.TOP | Gravity.START, x, y);

        statsText = label("", 13, TEXT);
        statsText.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        statsText.setPadding(dp(10), dp(5), dp(10), dp(5));
        statsText.setBackground(rounded(0xB3000000, 10));
        statsWin = new PopupWindow(statsText, LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT, false);
        statsWin.setTouchable(false);
        if (prefs.getBoolean("show_stats", false)) statsWin.showAtLocation(root, Gravity.TOP | Gravity.START, dp(12), dp(12));

        handler.post(tick);
    }

    final Runnable tick = new Runnable() {
        @Override public void run() {
            long now = System.nanoTime(), frames = nativeFrames();
            if (lastFrames >= 0 && now > lastTime) {
                float inst = (frames - lastFrames) * 1e9f / (now - lastTime);
                fps = fps == 0 ? inst : fps * 0.6f + inst * 0.4f;
            }
            lastFrames = frames; lastTime = now;
            float s = renderScale();
            String ms = fps > 0.5f ? String.format("%.1f ms", 1000f / fps) : "-- ms";
            String line = String.format("%.0f FPS  ·  %s", fps, ms);
            if (statsText != null) statsText.setText(line);
            if (panelStats != null) panelStats.setText(line + "  ·  " + (int) (480 * s) + "×" + (int) (272 * s));
            handler.postDelayed(this, 500);
        }
    };

    /* a gear drawn in code: dark disc, white teeth */
    class CogView extends View {
        final Paint bg = new Paint(Paint.ANTI_ALIAS_FLAG), fg = new Paint(Paint.ANTI_ALIAS_FLAG);
        float downX, downY; int startX, startY; boolean dragging;
        final int slop = ViewConfiguration.get(GameActivity.this).getScaledTouchSlop();

        CogView() {
            super(GameActivity.this);
            bg.setColor(0xCC10141B);
            fg.setColor(Color.WHITE);
        }

        @Override protected void onDraw(Canvas c) {
            float w = getWidth(), r = w / 2f;
            c.drawCircle(r, r, r, bg);
            Path p = new Path();
            int teeth = 8;
            float outer = r * 0.62f, inner = r * 0.48f;
            for (int i = 0; i < teeth * 2; i++) {
                double a0 = Math.PI * 2 * i / (teeth * 2), a1 = Math.PI * 2 * (i + 1) / (teeth * 2);
                float rad = i % 2 == 0 ? outer : inner;
                float x0 = r + (float) Math.cos(a0) * rad, y0 = r + (float) Math.sin(a0) * rad;
                float x1 = r + (float) Math.cos(a1) * rad, y1 = r + (float) Math.sin(a1) * rad;
                if (i == 0) p.moveTo(x0, y0); else p.lineTo(x0, y0);
                p.lineTo(x1, y1);
            }
            p.close();
            p.addCircle(r, r, r * 0.2f, Path.Direction.CCW);
            p.setFillType(Path.FillType.EVEN_ODD);
            c.drawPath(p, fg);
        }

        @Override public boolean onTouchEvent(MotionEvent e) {
            switch (e.getActionMasked()) {
            case MotionEvent.ACTION_DOWN:
                downX = e.getRawX(); downY = e.getRawY(); dragging = false;
                int[] loc = new int[2]; getLocationOnScreen(loc); startX = loc[0]; startY = loc[1];
                return true;
            case MotionEvent.ACTION_MOVE:
                float dx = e.getRawX() - downX, dy = e.getRawY() - downY;
                if (!dragging && Math.hypot(dx, dy) > slop) dragging = true;
                if (dragging) cogWin.update(startX + (int) dx, startY + (int) dy, -1, -1);
                return true;
            case MotionEvent.ACTION_UP:
                if (dragging) {
                    int[] l = new int[2]; getLocationOnScreen(l);
                    prefs.edit().putInt("cog_x", l[0]).putInt("cog_y", l[1]).apply();
                } else togglePanel();
                return true;
            }
            return false;
        }
    }

    /* --------------------------------------------------------------- panel */

    GradientDrawable rounded(int color, float radiusDp) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(color);
        g.setCornerRadius(dp(radiusDp));
        return g;
    }

    TextView label(String s, float sp, int color) {
        TextView t = new TextView(this);
        t.setText(s);
        t.setTextSize(sp);
        t.setTextColor(color);
        return t;
    }

    void section(LinearLayout parent, String title) {
        TextView t = label(title.toUpperCase(), 12, ACCENT);
        t.setTypeface(Typeface.DEFAULT_BOLD);
        t.setLetterSpacing(0.08f);
        t.setPadding(0, dp(18), 0, dp(6));
        parent.addView(t);
    }

    interface IntChoice { void pick(int index); }

    void segmented(LinearLayout parent, String title, String[] options, int selected, IntChoice onPick) {
        parent.addView(label(title, 15, TEXT));
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setPadding(0, dp(6), 0, dp(8));
        TextView[] chips = new TextView[options.length];
        for (int i = 0; i < options.length; i++) {
            final int idx = i;
            TextView c = label(options[i], 14, TEXT);
            c.setGravity(Gravity.CENTER);
            c.setPadding(dp(6), dp(9), dp(6), dp(9));
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1);
            if (i > 0) lp.leftMargin = dp(6);
            row.addView(c, lp);
            chips[i] = c;
            c.setOnClickListener(v -> {
                for (int k = 0; k < chips.length; k++) style(chips[k], k == idx);
                onPick.pick(idx);
            });
            style(c, i == selected);
        }
        parent.addView(row);
    }

    void style(TextView chip, boolean on) {
        chip.setBackground(rounded(on ? ACCENT : CHIP, 10));
        chip.setTypeface(on ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);
    }

    void toggle(LinearLayout parent, String title, boolean on, IntChoice onChange) {
        Switch s = new Switch(this);
        s.setText(title);
        s.setTextSize(15);
        s.setTextColor(TEXT);
        s.setChecked(on);
        s.setPadding(0, dp(6), 0, dp(6));
        s.setOnCheckedChangeListener((b, v) -> onChange.pick(v ? 1 : 0));
        parent.addView(s);
    }

    void slider(LinearLayout parent, String title, int min, int max, int value, String unit, IntChoice onChange) {
        LinearLayout head = new LinearLayout(this);
        head.setOrientation(LinearLayout.HORIZONTAL);
        TextView name = label(title, 15, TEXT), val = label(value + unit, 14, SUBTLE);
        head.addView(name, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
        head.addView(val);
        parent.addView(head);
        SeekBar bar = new SeekBar(this);
        bar.setMax(max - min);
        bar.setProgress(value - min);
        bar.setPadding(dp(4), dp(10), dp(4), dp(10));
        bar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar sb, int p, boolean user) { val.setText((p + min) + unit); onChange.pick(p + min); }
            @Override public void onStartTrackingTouch(SeekBar sb) {}
            @Override public void onStopTrackingTouch(SeekBar sb) {}
        });
        parent.addView(bar);
    }

    void togglePanel() {
        if (panelWin != null && panelWin.isShowing()) { panelWin.dismiss(); return; }
        View root = getWindow().getDecorView();

        LinearLayout body = new LinearLayout(this);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setPadding(dp(22), dp(18), dp(22), dp(18));

        LinearLayout header = new LinearLayout(this);
        header.setGravity(Gravity.CENTER_VERTICAL);
        TextView title = label("Settings", 22, TEXT);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        header.addView(title, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
        TextView close = label("✕", 20, SUBTLE);
        close.setPadding(dp(12), dp(4), dp(4), dp(4));
        close.setOnClickListener(v -> panelWin.dismiss());
        header.addView(close);
        body.addView(header);

        section(body, "Performance");
        panelStats = label("…", 15, TEXT);
        panelStats.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        panelStats.setPadding(dp(12), dp(10), dp(12), dp(10));
        panelStats.setBackground(rounded(CHIP, 10));
        body.addView(panelStats);
        toggle(body, "Show performance overlay", prefs.getBoolean("show_stats", false), v -> {
            prefs.edit().putBoolean("show_stats", v == 1).apply();
            if (v == 1 && !statsWin.isShowing()) statsWin.showAtLocation(root, Gravity.TOP | Gravity.START, dp(12), dp(12));
            if (v == 0) statsWin.dismiss();
        });

        section(body, "Graphics");
        final float[] scales = {1, 2, 3, 4};
        int si = 3;
        for (int i = 0; i < scales.length; i++) if (scales[i] == renderScale()) si = i;
        segmented(body, "Resolution", new String[] {"Native", "2×", "3×", "4× 1080p"}, si, i -> {
            prefs.edit().putFloat("render_scale", scales[i]).apply();
            nativeSet(SET_RENDER_SCALE, scales[i]);
        });
        final int[] tex = {1, 2, 4, 8, 16, 32};
        int ti = 0;
        for (int i = 0; i < tex.length; i++) if (tex[i] == texScale()) ti = i;
        segmented(body, "UI & texture upscaling", new String[] {"Off", "2×", "4×", "8×", "16×", "32×"}, ti, i -> {
            prefs.edit().putInt("tex_scale", tex[i]).apply();
            nativeSet(SET_TEX_SCALE, tex[i]);
        });
        toggle(body, "HD texture pack (textures/replace)", prefs.getBoolean("tex_hd", true), v -> {
            prefs.edit().putBoolean("tex_hd", v == 1).apply();
            nativeSet(SET_TEX_HD, v);
        });
        toggle(body, "Surface relief lighting", prefs.getBoolean("relief", true), v -> {
            prefs.edit().putBoolean("relief", v == 1).apply();
            nativeSet(SET_RELIEF, v);
        });
        toggle(body, "Ambient occlusion (contact shadows)", prefs.getBoolean("ao", true), v -> {
            prefs.edit().putBoolean("ao", v == 1).apply();
            nativeSet(SET_AO, v);
        });
        toggle(body, "Remove fog", prefs.getBoolean("no_fog", false), v -> {
            prefs.edit().putBoolean("no_fog", v == 1).apply();
            nativeSet(SET_NO_FOG, v);
        });
        final float[] dists = {1, 2, 3, 4};
        int di = 0;
        for (int i = 0; i < dists.length; i++) if (dists[i] == prefs.getFloat("view_dist", 1f)) di = i;
        segmented(body, "View distance", new String[] {"Game", "2×", "3×", "4×"}, di, i -> {
            prefs.edit().putFloat("view_dist", dists[i]).apply();
            nativeSet(SET_VIEW_DIST, dists[i]);
        });
        toggle(body, "Dump textures for packs (textures/dump)", prefs.getBoolean("tex_dump", false), v -> {
            prefs.edit().putBoolean("tex_dump", v == 1).apply();
            nativeSet(SET_TEX_DUMP, v);
        });
        toggle(body, "Smooth texture filtering", prefs.getBoolean("linear", false), v -> {
            prefs.edit().putBoolean("linear", v == 1).apply();
            nativeSet(SET_LINEAR, v);
        });

        toggle(body, "Post effects (glow, depth blur)", prefs.getBoolean("post_fx", true), v -> {
            prefs.edit().putBoolean("post_fx", v == 1).apply();
            nativeSet(SET_POST_FX, v);
        });

        section(body, "Controls");
        toggle(body, "Touch controls (left half: stick, right half: buttons)", prefs.getBoolean("touch", true), v -> {
            prefs.edit().putBoolean("touch", v == 1).apply();
            nativeSet(SET_TOUCH, v);
        });

        section(body, "Audio");
        slider(body, "Volume", 0, 100, (int) (prefs.getFloat("volume", 1f) * 100), "%", v -> {
            prefs.edit().putFloat("volume", v / 100f).apply();
            nativeSet(SET_VOLUME, v / 100f);
        });

        section(body, "Settings button");
        slider(body, "Size", 32, 96, prefs.getInt("cog_size", 48), " dp", v -> {
            prefs.edit().putInt("cog_size", v).apply();
            cogWin.update(dp(v), dp(v));
        });
        slider(body, "Opacity", 15, 100, prefs.getInt("cog_alpha", 70), "%", v -> {
            prefs.edit().putInt("cog_alpha", v).apply();
            cog.setAlpha(v / 100f);
        });

        ScrollView scroll = new ScrollView(this);
        scroll.addView(body);
        scroll.setBackground(rounded(CARD, 24));
        scroll.setVerticalScrollBarEnabled(false);
        int h = (int) (root.getHeight() * 0.92f);
        panelWin = new PopupWindow(scroll, dp(380), h, true);
        panelWin.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
        panelWin.setOutsideTouchable(true);
        panelWin.setElevation(dp(12));
        panelWin.setOnDismissListener(() -> { panelStats = null; hideSystemBars(); });
        panelWin.showAtLocation(root, Gravity.CENTER, 0, 0);
    }
}
