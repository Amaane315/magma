package com.amaane.magma;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.ClipDrawable;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.LayerDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;
import android.text.TextUtils;
import android.util.DisplayMetrics;
import android.view.Gravity;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;
import android.widget.Toast;

public final class MainActivity extends Activity implements SurfaceHolder.Callback {

    static {
        System.loadLibrary("magma_engine");
    }

    private static final int REQ_IMPORT_VIDEO = 1001;

    public static native String nativeInitEngine(String cacheDir);
    public static native void nativeStartVulkan(Surface surface);
    public static native void nativeStopVulkan();
    public static native void nativeOnTouch(int action, float x, float y, float x2, float y2, int pointerCount);
    public static native void nativeSetEngineMode(int mode);
    public static native String nativeEditorAction(int actionId, float value);
    public static native String nativeImportVideoFd(int fd, String name);
    public static native String nativeImportVideoMultiFd(int videoFd, int audioFd, int proxyFd0, int proxyFd1, int proxyFd2, String name);
    public static native String nativeExecKernelCmd(String cmd);
    public static native void nativeOnTrimMemory(int level);
    public static native String nativeGetStatusBar();
    public static native String nativeGetFpsHud();
    public static native String nativeGetKernelConsole(int minLevel);
    public static native long nativeGetKernelSeq();
    public static native void nativeRunStressTest();
    public static native void nativeClearConsole();
    public static native String nativeDumpDiagnostics(String cacheDir);

    private static final class SliderBinding {
        final SeekBar bar;
        final int defVal;
        SliderBinding(SeekBar b, int d) { bar = b; defVal = d; }
    }

    private TextView statusBarView;
    private TextView hudView;
    private TextView consoleView;
    private TextView leftCardView;
    private TextView rightCardView;
    private TextView mediaInfoView;
    private TextView audioInfoView;
    private TextView deliverInfoView;
    private final TextView[] rulerTicks = new TextView[7];
    private ScrollView consoleScroll;
    private LinearLayout klogPanel;
    private LinearLayout editStrip;
    private LinearLayout pageDrawerContainer;
    private final View[] pagePanels = new View[6];
    private final Button[] pageButtons = new Button[6];
    private final SliderBinding[] colorSliders = new SliderBinding[6];
    private final SliderBinding[] geomSliders = new SliderBinding[6];

    private int activePage = 1;
    private boolean hudOpen = false;
    private boolean klogOpen = false;
    private int engineMode = 0;
    private int filterLevel = 0;
    private boolean shellMode = false;
    private long lastRenderedSeq = -1L;
    private int lastSurfW = -1;
    private int lastSurfH = -1;

    private String lastStatusText = "";
    private String lastRulerText = "";
    private String lastSideText = "";
    private String lastMediaText = "";

    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable ticker = new Runnable() {
        @Override
        public void run() {
            String st = "MAGMA " + nativeGetStatusBar();
            if (!st.equals(lastStatusText)) {
                lastStatusText = st;
                statusBarView.setText(st);
            }

            if (!hudOpen) {
                String sideInfo = nativeEditorAction(29, 0f);
                if (!sideInfo.equals(lastSideText)) {
                    lastSideText = sideInfo;
                    int sep = sideInfo.indexOf("|||");
                    if (sep > 0) {
                        leftCardView.setText(sideInfo.substring(0, sep));
                        rightCardView.setText(sideInfo.substring(sep + 3));
                    }
                }
            }

            if (activePage == 1) {
                String r = nativeEditorAction(26, 0f);
                if (!r.equals(lastRulerText)) {
                    lastRulerText = r;
                    String[] parts = r.split("\\|");
                    for (int i = 0; i < 7 && i < parts.length; i++) {
                        rulerTicks[i].setText(parts[i]);
                    }
                }
            } else if (activePage == 0 || activePage == 4 || activePage == 5) {
                String m = nativeEditorAction(27, 0f);
                if (!m.equals(lastMediaText)) {
                    lastMediaText = m;
                    if (activePage == 0) mediaInfoView.setText(m);
                    else if (activePage == 4) audioInfoView.setText(m);
                    else deliverInfoView.setText(m);
                }
            }

            if (hudOpen) {
                hudView.setText(nativeGetFpsHud());
            }
            if (klogOpen && !shellMode) {
                long seq = nativeGetKernelSeq();
                if (seq != lastRenderedSeq) {
                    lastRenderedSeq = seq;
                    consoleView.setText(nativeGetKernelConsole(filterLevel));
                    consoleScroll.post(() -> consoleScroll.fullScroll(View.FOCUS_DOWN));
                }
            }
            boolean playing = "1".equals(nativeEditorAction(30, 0f));
            long nextDelay = (playing && !hudOpen && !klogOpen) ? 1000L : 333L;
            handler.postDelayed(this, nextDelay);
        }
    };

    private GradientDrawable makePillBg(String fillHex, String strokeHex, float radiusPx) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(Color.parseColor(fillHex));
        gd.setCornerRadius(radiusPx);
        gd.setStroke(2, Color.parseColor(strokeHex));
        return gd;
    }

    private Button makeBtn(String label, String bgHex, View.OnClickListener onClick) {
        Button b = new Button(this);
        b.setText(label);
        b.setTextSize(8.2f);
        b.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        b.setTextColor(Color.parseColor("#F5ECE6"));
        b.setBackground(makePillBg(bgHex, "#3A3A48", 10f));
        b.setPadding(12, 5, 12, 5);
        b.setMinHeight(0);
        b.setMinimumHeight(0);
        b.setMinWidth(0);
        b.setMinimumWidth(0);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
        );
        lp.setMargins(5, 0, 0, 0);
        b.setLayoutParams(lp);
        b.setOnClickListener(onClick);
        return b;
    }

    private void styleProSeekBar(SeekBar sb) {
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(Color.parseColor("#2A2A36"));
        bg.setCornerRadius(6f);

        GradientDrawable prog = new GradientDrawable();
        prog.setColor(Color.parseColor("#F25A22"));
        prog.setCornerRadius(6f);
        ClipDrawable clip = new ClipDrawable(prog, Gravity.START, ClipDrawable.HORIZONTAL);

        LayerDrawable ld = new LayerDrawable(new Drawable[]{bg, clip});
        ld.setId(0, android.R.id.background);
        ld.setId(1, android.R.id.progress);
        sb.setProgressDrawable(ld);

        GradientDrawable thumb = new GradientDrawable();
        thumb.setShape(GradientDrawable.OVAL);
        thumb.setSize(22, 22);
        thumb.setColor(Color.parseColor("#FFF4EC"));
        thumb.setStroke(4, Color.parseColor("#F25A22"));
        sb.setThumb(thumb);
        sb.setSplitTrack(false);
        sb.setPadding(12, 8, 12, 8);
    }

    private LinearLayout makeSlider(
            String label, int max, int defVal, int actionId, float minOut, float maxOut,
            String unit, SliderBinding[] store, int slotIdx) {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(8, 2, 8, 2);
        box.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        final float initVal = minOut + ((float) defVal / (float) max) * (maxOut - minOut);
        final TextView tv = new TextView(this);
        tv.setText(String.format("%s  %.2f%s", label, initVal, unit));
        tv.setTextColor(Color.parseColor("#D8CFC8"));
        tv.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        tv.setTextSize(8.0f);

        SeekBar sb = new SeekBar(this);
        sb.setMax(max);
        sb.setProgress(defVal);
        styleProSeekBar(sb);
        sb.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                float val = minOut + ((float) progress / (float) max) * (maxOut - minOut);
                tv.setText(String.format("%s  %.2f%s", label, val, unit));
                if (fromUser) {
                    nativeEditorAction(actionId, val);
                }
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) {}
            @Override public void onStopTrackingTouch(SeekBar seekBar) {}
        });

        if (store != null && slotIdx >= 0 && slotIdx < store.length) {
            store[slotIdx] = new SliderBinding(sb, defVal);
        }
        box.addView(tv);
        box.addView(sb);
        return box;
    }

    private void resetSliders(SliderBinding[] arr) {
        for (SliderBinding s : arr) {
            if (s != null) s.bar.setProgress(s.defVal);
        }
    }

    private void openVideoPicker() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("video/*");
        startActivityForResult(i, REQ_IMPORT_VIDEO);
    }

    private void switchPage(int pageIdx) {
        activePage = pageIdx;
        lastMediaText = "";
        nativeEditorAction(5, (float) pageIdx);
        editStrip.setVisibility(pageIdx == 1 ? View.VISIBLE : View.GONE);
        pageDrawerContainer.setVisibility(pageIdx == 1 ? View.GONE : View.VISIBLE);
        for (int i = 0; i < 6; i++) {
            if (pagePanels[i] != null) {
                pagePanels[i].setVisibility(i == pageIdx ? View.VISIBLE : View.GONE);
            }
            if (pageButtons[i] != null) {
                pageButtons[i].setBackground(makePillBg(
                        i == pageIdx ? "#E6D94B1A" : "#CC181820",
                        i == pageIdx ? "#FF8C5A" : "#2D2D3A",
                        10f));
            }
        }
    }

    private String queryDisplayName(Uri uri) {
        try (Cursor c = getContentResolver().query(uri, null, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                int idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (idx >= 0) return c.getString(idx);
            }
        } catch (Throwable ignored) {}
        return "clip.mp4";
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        try {
            getWindow().setSustainedPerformanceMode(true);
        } catch (Throwable ignored) {}

        DisplayMetrics dm = getResources().getDisplayMetrics();
        int screenH = Math.min(dm.widthPixels, dm.heightPixels);
        int screenW = Math.max(dm.widthPixels, dm.heightPixels);
        int topSafe = Math.max(46, Math.round(screenH * 0.068f));
        int bottomNavH = Math.max(52, Math.round(screenH * 0.082f));
        int editStripBottom = Math.round(screenH * 0.39f);
        int drawerH = Math.round(screenH * 0.385f);
        int sideCardW = Math.round(screenW * 0.205f);
        int sideCardH = Math.round(screenH * 0.36f);
        int rulerLeftMargin = Math.round(screenW * 0.082f);

        String bootStatus = nativeInitEngine(getCacheDir().getAbsolutePath());

        FrameLayout root = new FrameLayout(this);
        SurfaceView surfaceView = new SurfaceView(this);
        surfaceView.getHolder().addCallback(this);
        surfaceView.setOnTouchListener((v, ev) -> {
            int cnt = ev.getPointerCount();
            float x1 = ev.getX(0);
            float y1 = ev.getY(0);
            float x2 = cnt > 1 ? ev.getX(1) : 0f;
            float y2 = cnt > 1 ? ev.getY(1) : 0f;
            nativeOnTouch(ev.getActionMasked(), x1, y1, x2, y2, cnt);
            return true;
        });
        root.addView(surfaceView);

        // === 1. Pro Studio Top Bar ===
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setBackgroundColor(Color.parseColor("#F00C0C10"));
        topBar.setPadding(12, 5, 12, 5);

        statusBarView = new TextView(this);
        statusBarView.setTextColor(Color.parseColor("#F5EAE2"));
        statusBarView.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        statusBarView.setTextSize(8.4f);
        statusBarView.setSingleLine(true);
        statusBarView.setEllipsize(TextUtils.TruncateAt.END);
        statusBarView.setText("MAGMA " + bootStatus);
        statusBarView.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        topBar.addView(statusBarView);

        topBar.addView(makeBtn("|<", "#CC1B1B24", v -> nativeEditorAction(14, -9999f)));
        topBar.addView(makeBtn("-1F", "#CC1B1B24", v -> nativeEditorAction(14, -0.033f)));
        topBar.addView(makeBtn("PLAY", "#CC1E4E34", v -> nativeEditorAction(1, 0f)));
        topBar.addView(makeBtn("+1F", "#CC1B1B24", v -> nativeEditorAction(14, 0.033f)));
        topBar.addView(makeBtn("HUD", "#CC173640", v -> {
            hudOpen = !hudOpen;
            hudView.setVisibility(hudOpen ? View.VISIBLE : View.GONE);
            leftCardView.setVisibility(hudOpen ? View.GONE : View.VISIBLE);
        }));
        topBar.addView(makeBtn("KLOG", "#CC362016", v -> {
            klogOpen = !klogOpen;
            klogPanel.setVisibility(klogOpen ? View.VISIBLE : View.GONE);
            if (klogOpen) lastRenderedSeq = -1L;
        }));
        final Button modeBtn = makeBtn("LIVE", "#CC1E2F44", null);
        modeBtn.setOnClickListener(v -> {
            engineMode = (engineMode == 0) ? 1 : 0;
            modeBtn.setText(engineMode == 0 ? "LIVE" : "IDLE");
            nativeSetEngineMode(engineMode);
        });
        topBar.addView(modeBtn);

        root.addView(topBar, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.TOP));

        // === 1B. DaVinci Rounded Glass Left & Right Info Cards ===
        leftCardView = new TextView(this);
        leftCardView.setTextColor(Color.parseColor("#E6DDD6"));
        leftCardView.setBackground(makePillBg("#C8111118", "#2B2B38", 14f));
        leftCardView.setTypeface(Typeface.MONOSPACE);
        leftCardView.setTextSize(8.1f);
        leftCardView.setPadding(12, 10, 12, 10);
        FrameLayout.LayoutParams lcLp = new FrameLayout.LayoutParams(sideCardW, sideCardH, Gravity.TOP | Gravity.START);
        lcLp.setMargins(10, topSafe + 8, 0, 0);
        root.addView(leftCardView, lcLp);

        rightCardView = new TextView(this);
        rightCardView.setTextColor(Color.parseColor("#B6F2D2"));
        rightCardView.setBackground(makePillBg("#C8111118", "#2B2B38", 14f));
        rightCardView.setTypeface(Typeface.MONOSPACE);
        rightCardView.setTextSize(8.1f);
        rightCardView.setPadding(12, 10, 12, 10);
        FrameLayout.LayoutParams rcLp = new FrameLayout.LayoutParams(sideCardW, sideCardH, Gravity.TOP | Gravity.END);
        rcLp.setMargins(0, topSafe + 8, 10, 0);
        root.addView(rightCardView, rcLp);

        // === 2. EDIT Page Toolbar + Aligned 7-Slot Ruler ===
        editStrip = new LinearLayout(this);
        editStrip.setOrientation(LinearLayout.VERTICAL);
        editStrip.setBackground(makePillBg("#E012121A", "#2A2A36", 12f));
        editStrip.setPadding(10, 5, 10, 4);

        LinearLayout editBtns = new LinearLayout(this);
        editBtns.setOrientation(LinearLayout.HORIZONTAL);
        editBtns.setGravity(Gravity.CENTER_VERTICAL);
        editBtns.addView(makeBtn("+IMP", "#DDB83B12", v -> openVideoPicker()));
        editBtns.addView(makeBtn("SPLIT", "#CC3B2620", v -> {
            String m = nativeEditorAction(2, 0f);
            if (!m.isEmpty()) Toast.makeText(this, m, Toast.LENGTH_SHORT).show();
        }));
        editBtns.addView(makeBtn("DEL", "#CC4A1A1A", v -> nativeEditorAction(3, 0f)));
        editBtns.addView(makeBtn("UNDO", "#CC262632", v -> {
            String m = nativeEditorAction(4, 0f);
            if (!m.isEmpty()) Toast.makeText(this, m, Toast.LENGTH_SHORT).show();
        }));
        editBtns.addView(makeBtn("REDO", "#CC262E38", v -> {
            String m = nativeEditorAction(31, 0f);
            if (!m.isEmpty()) Toast.makeText(this, m, Toast.LENGTH_SHORT).show();
        }));
        editBtns.addView(makeBtn("+V", "#CC1E4478", v -> Toast.makeText(this, nativeEditorAction(15, 0f), Toast.LENGTH_SHORT).show()));
        editBtns.addView(makeBtn("+FX", "#CC5A2468", v -> Toast.makeText(this, nativeEditorAction(15, 1f), Toast.LENGTH_SHORT).show()));
        editBtns.addView(makeBtn("+A", "#CC185640", v -> Toast.makeText(this, nativeEditorAction(15, 2f), Toast.LENGTH_SHORT).show()));
        editBtns.addView(makeBtn("Z-", "#CC22222C", v -> nativeEditorAction(13, 0.75f)));
        editBtns.addView(makeBtn("Z+", "#CC22222C", v -> nativeEditorAction(13, 1.33f)));
        editStrip.addView(editBtns);

        LinearLayout rulerRow = new LinearLayout(this);
        rulerRow.setOrientation(LinearLayout.HORIZONTAL);
        rulerRow.setPadding(Math.max(0, rulerLeftMargin - 10), 4, 6, 0);
        for (int i = 0; i < 7; i++) {
            TextView tv = new TextView(this);
            tv.setTextColor(Color.parseColor("#AFA49C"));
            tv.setTypeface(Typeface.MONOSPACE);
            tv.setTextSize(7.9f);
            tv.setGravity(i == 6 ? Gravity.END : (i == 0 ? Gravity.START : Gravity.CENTER_HORIZONTAL));
            tv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
            tv.setText("00:00");
            rulerTicks[i] = tv;
            rulerRow.addView(tv);
        }
        editStrip.addView(rulerRow);

        FrameLayout.LayoutParams editStripLp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM);
        editStripLp.setMargins(10, 0, 10, editStripBottom);
        root.addView(editStrip, editStripLp);

        // === 3. DaVinci Page-Specific Studio Drawer ===
        pageDrawerContainer = new LinearLayout(this);
        pageDrawerContainer.setOrientation(LinearLayout.VERTICAL);
        pageDrawerContainer.setBackground(makePillBg("#F0111118", "#2E2E3C", 14f));
        pageDrawerContainer.setPadding(14, 10, 14, 10);
        pageDrawerContainer.setVisibility(View.GONE);

        // Page 0: MEDIA POOL
        LinearLayout mediaPanel = new LinearLayout(this);
        mediaPanel.setOrientation(LinearLayout.VERTICAL);
        LinearLayout mediaActs = new LinearLayout(this);
        mediaActs.setOrientation(LinearLayout.HORIZONTAL);
        mediaActs.addView(makeBtn("+IMPORT VIDEO (MP4/MOV)", "#DDB83B12", v -> openVideoPicker()));
        mediaActs.addView(makeBtn("OPEN EDIT TIMELINE", "#CC1E4E34", v -> switchPage(1)));
        mediaPanel.addView(mediaActs);
        mediaInfoView = new TextView(this);
        mediaInfoView.setTextColor(Color.parseColor("#E6DDD6"));
        mediaInfoView.setTypeface(Typeface.MONOSPACE);
        mediaInfoView.setTextSize(8.6f);
        mediaInfoView.setPadding(6, 10, 6, 4);
        mediaPanel.addView(mediaInfoView);
        pagePanels[0] = mediaPanel;
        pageDrawerContainer.addView(mediaPanel);

        // Page 2: COLOR GRADING + ANALYTICAL LUTS + AMD CAS
        LinearLayout colorPanel = new LinearLayout(this);
        colorPanel.setOrientation(LinearLayout.VERTICAL);
        LinearLayout lutBar = new LinearLayout(this);
        lutBar.setOrientation(LinearLayout.HORIZONTAL);
        String[] luts = {"REC.709", "CINEMA", "TEAL-ORG", "NOIR", "WARM", "VIBRANT"};
        for (int i = 0; i < luts.length; i++) {
            final int lid = i;
            lutBar.addView(makeBtn(luts[i], "#CC262034", v -> nativeEditorAction(18, (float) lid)));
        }
        lutBar.addView(makeBtn("UV-FIX", "#CC1E3844", v -> Toast.makeText(this, nativeEditorAction(24, 0f), Toast.LENGTH_SHORT).show()));
        lutBar.addView(makeBtn("RESET", "#CC6A1E16", v -> {
            nativeEditorAction(12, 0f);
            resetSliders(colorSliders);
            Toast.makeText(this, "Color, LUT & Chroma Reset", Toast.LENGTH_SHORT).show();
        }));
        colorPanel.addView(lutBar);

        LinearLayout cRow1 = new LinearLayout(this);
        cRow1.setOrientation(LinearLayout.HORIZONTAL);
        cRow1.addView(makeSlider("EXP", 100, 50, 6, -1.0f, 1.0f, "EV", colorSliders, 0));
        cRow1.addView(makeSlider("CON", 100, 33, 7, 0.5f, 2.0f, "x", colorSliders, 1));
        cRow1.addView(makeSlider("SAT", 100, 50, 8, 0.0f, 2.0f, "x", colorSliders, 2));
        colorPanel.addView(cRow1);

        LinearLayout cRow2 = new LinearLayout(this);
        cRow2.setOrientation(LinearLayout.HORIZONTAL);
        cRow2.addView(makeSlider("VIG", 100, 0, 9, 0.0f, 1.0f, "", colorSliders, 3));
        cRow2.addView(makeSlider("CAS", 100, 30, 16, 0.0f, 1.0f, "", colorSliders, 4));
        cRow2.addView(makeSlider("TEMP", 100, 50, 17, -1.0f, 1.0f, "", colorSliders, 5));
        colorPanel.addView(cRow2);
        pagePanels[2] = colorPanel;
        pageDrawerContainer.addView(colorPanel);

        // Page 3: 3D / TRANSFORM STUDIO
        LinearLayout fx3dPanel = new LinearLayout(this);
        fx3dPanel.setOrientation(LinearLayout.VERTICAL);
        LinearLayout fxTop = new LinearLayout(this);
        fxTop.setOrientation(LinearLayout.HORIZONTAL);
        fxTop.addView(makeBtn("RESET 3D/XFORM", "#CC6A1E16", v -> {
            nativeEditorAction(23, 0f);
            resetSliders(geomSliders);
            Toast.makeText(this, "3D & Transform Reset", Toast.LENGTH_SHORT).show();
        }));
        fx3dPanel.addView(fxTop);

        LinearLayout gRow1 = new LinearLayout(this);
        gRow1.setOrientation(LinearLayout.HORIZONTAL);
        gRow1.addView(makeSlider("ZOOM", 100, 25, 10, 0.5f, 2.5f, "x", geomSliders, 0));
        gRow1.addView(makeSlider("ROT", 100, 50, 22, -3.14f, 3.14f, "r", geomSliders, 1));
        gRow1.addView(makeSlider("TILT-X", 100, 50, 11, -0.6f, 0.6f, "", geomSliders, 2));
        fx3dPanel.addView(gRow1);

        LinearLayout gRow2 = new LinearLayout(this);
        gRow2.setOrientation(LinearLayout.HORIZONTAL);
        gRow2.addView(makeSlider("PAN-X", 100, 50, 20, -0.5f, 0.5f, "", geomSliders, 3));
        gRow2.addView(makeSlider("PAN-Y", 100, 50, 21, -0.5f, 0.5f, "", geomSliders, 4));
        gRow2.addView(makeSlider("TILT-Y", 100, 50, 19, -0.6f, 0.6f, "", geomSliders, 5));
        fx3dPanel.addView(gRow2);
        pagePanels[3] = fx3dPanel;
        pageDrawerContainer.addView(fx3dPanel);

        // Page 4: LIVE AAUDIO MIXER
        LinearLayout audioPanel = new LinearLayout(this);
        audioPanel.setOrientation(LinearLayout.VERTICAL);
        LinearLayout aRow = new LinearLayout(this);
        aRow.setOrientation(LinearLayout.HORIZONTAL);
        aRow.setGravity(Gravity.CENTER_VERTICAL);
        aRow.addView(makeBtn("MUTE / UNMUTE", "#CC185640", v -> Toast.makeText(this, nativeEditorAction(28, -1f), Toast.LENGTH_SHORT).show()));
        aRow.addView(makeSlider("MASTER GAIN", 100, 50, 28, 0.0f, 2.0f, "x", null, -1));
        audioPanel.addView(aRow);
        audioInfoView = new TextView(this);
        audioInfoView.setTextColor(Color.parseColor("#B0DEC8"));
        audioInfoView.setTypeface(Typeface.MONOSPACE);
        audioInfoView.setTextSize(8.6f);
        audioInfoView.setPadding(6, 10, 6, 4);
        audioPanel.addView(audioInfoView);
        pagePanels[4] = audioPanel;
        pageDrawerContainer.addView(audioPanel);

        // Page 5: DELIVER & KERNEL v6 DIAGNOSTICS
        LinearLayout delivPanel = new LinearLayout(this);
        delivPanel.setOrientation(LinearLayout.VERTICAL);
        LinearLayout dBtns = new LinearLayout(this);
        dBtns.setOrientation(LinearLayout.HORIZONTAL);
        dBtns.addView(makeBtn("8-CORE STRESS", "#CC3B1D10", v -> nativeRunStressTest()));
        dBtns.addView(makeBtn("SAVE DUMP (DISK)", "#CC18442C", v -> {
            String msg = nativeDumpDiagnostics(getCacheDir().getAbsolutePath());
            Toast.makeText(this, msg, Toast.LENGTH_LONG).show();
        }));
        dBtns.addView(makeBtn("COPY TOP SUMMARY", "#CC1E3446", v -> {
            String sum = nativeExecKernelCmd("top");
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) cm.setPrimaryClip(ClipData.newPlainText("MagmaTop", sum));
            Toast.makeText(this, "Copied KTrace TOP Summary", Toast.LENGTH_SHORT).show();
        }));
        delivPanel.addView(dBtns);
        deliverInfoView = new TextView(this);
        deliverInfoView.setTextColor(Color.parseColor("#E6DDD6"));
        deliverInfoView.setTypeface(Typeface.MONOSPACE);
        deliverInfoView.setTextSize(8.6f);
        deliverInfoView.setPadding(6, 10, 6, 4);
        delivPanel.addView(deliverInfoView);
        pagePanels[5] = delivPanel;
        pageDrawerContainer.addView(delivPanel);

        FrameLayout.LayoutParams drawerLp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, drawerH, Gravity.BOTTOM);
        drawerLp.setMargins(10, 0, 10, bottomNavH);
        root.addView(pageDrawerContainer, drawerLp);

        // === 4. Bottom DaVinci 6-Page Navigation Bar ===
        LinearLayout pageBar = new LinearLayout(this);
        pageBar.setOrientation(LinearLayout.HORIZONTAL);
        pageBar.setGravity(Gravity.CENTER);
        pageBar.setBackgroundColor(Color.parseColor("#F509090D"));
        pageBar.setPadding(8, 5, 8, 5);
        String[] pageNames = {"MEDIA", "EDIT", "COLOR", "3D/FX", "AUDIO", "DELIVER"};
        for (int i = 0; i < 6; i++) {
            final int pidx = i;
            Button pb = makeBtn(pageNames[i], "#CC181820", v -> switchPage(pidx));
            LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            blp.setMargins(4, 0, 4, 0);
            pb.setLayoutParams(blp);
            pageButtons[i] = pb;
            pageBar.addView(pb);
        }
        root.addView(pageBar, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM));

        // === 5. Toggleable Kernel v6 Telemetry HUD ===
        hudView = new TextView(this);
        hudView.setTextColor(Color.parseColor("#7CFFB2"));
        hudView.setBackground(makePillBg("#E608090C", "#2A4A38", 12f));
        hudView.setTypeface(Typeface.MONOSPACE);
        hudView.setTextSize(8.0f);
        hudView.setPadding(12, 8, 12, 8);
        hudView.setVisibility(View.GONE);
        FrameLayout.LayoutParams hudLp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.TOP | Gravity.START);
        hudLp.setMargins(10, topSafe + 4, 10, 0);
        root.addView(hudView, hudLp);

        // === 6. Toggleable Kernel v6 KTrace Console ===
        klogPanel = new LinearLayout(this);
        klogPanel.setOrientation(LinearLayout.VERTICAL);
        klogPanel.setBackground(makePillBg("#F409080B", "#3A2824", 14f));
        klogPanel.setPadding(10, 8, 10, 8);
        klogPanel.setVisibility(View.GONE);

        LinearLayout kTools = new LinearLayout(this);
        kTools.setOrientation(LinearLayout.HORIZONTAL);
        final Button filterBtn = makeBtn("ALL", "#CC2B1410", null);
        filterBtn.setOnClickListener(v -> {
            filterLevel = (filterLevel + 1) % 3;
            filterBtn.setText(filterLevel == 0 ? "ALL" : (filterLevel == 1 ? "WARN+" : "ERR+"));
            lastRenderedSeq = -1L;
        });
        kTools.addView(filterBtn);
        kTools.addView(makeBtn("STRESS", "#CC3B1D10", v -> nativeRunStressTest()));
        kTools.addView(makeBtn("SAVE DUMP", "#CC18442C", v -> {
            String msg = nativeDumpDiagnostics(getCacheDir().getAbsolutePath());
            Toast.makeText(this, msg, Toast.LENGTH_LONG).show();
        }));
        kTools.addView(makeBtn("COPY VIEW", "#CC1E3852", v -> {
            CharSequence txt = consoleView.getText();
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null && txt != null) {
                cm.setPrimaryClip(ClipData.newPlainText("MagmaView", txt));
            }
            Toast.makeText(this, "Copied ONLY current view (" + (txt != null ? txt.length() : 0) + " chars)", Toast.LENGTH_SHORT).show();
        }));
        kTools.addView(makeBtn("CLR", "#CC3A1818", v -> {
            nativeClearConsole();
            lastRenderedSeq = -1L;
        }));
        kTools.addView(makeBtn("LIVE-LOG", "#CC1B3440", v -> {
            shellMode = false;
            lastRenderedSeq = -1L;
        }));
        kTools.addView(makeBtn("CLOSE", "#CC22222C", v -> {
            klogOpen = false;
            klogPanel.setVisibility(View.GONE);
        }));
        klogPanel.addView(kTools);

        // === Interactive Kernel v8 Disk Flight-Recorder Shell Bar ===
        LinearLayout kShellBar = new LinearLayout(this);
        kShellBar.setOrientation(LinearLayout.HORIZONTAL);
        kShellBar.setGravity(Gravity.CENTER_VERTICAL);
        kShellBar.setPadding(0, 6, 0, 4);

        final EditText cmdInput = new EditText(this);
        cmdInput.setHint("kshell> top | frames | spikes | proxy | audio | grep X | ls | rmtmp");
        cmdInput.setHintTextColor(Color.parseColor("#777078"));
        cmdInput.setTextColor(Color.parseColor("#7CFFB2"));
        cmdInput.setTypeface(Typeface.MONOSPACE);
        cmdInput.setTextSize(8.2f);
        cmdInput.setSingleLine(true);
        cmdInput.setBackground(makePillBg("#DD14141D", "#333344", 8f));
        cmdInput.setPadding(10, 5, 10, 5);
        cmdInput.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        kShellBar.addView(cmdInput);

        final java.util.function.Consumer<String> runShell = (c) -> {
            shellMode = true;
            String out = nativeExecKernelCmd(c);
            consoleView.setText("$ " + c + "\n" + out);
            consoleScroll.post(() -> consoleScroll.fullScroll(View.FOCUS_UP));
        };
        kShellBar.addView(makeBtn("RUN", "#CC225036", v -> runShell.accept(cmdInput.getText().toString())));
        kShellBar.addView(makeBtn("TOP", "#CC2E223A", v -> runShell.accept("top")));
        kShellBar.addView(makeBtn("FRAMES", "#CC223244", v -> runShell.accept("frames 30")));
        kShellBar.addView(makeBtn("SPIKES", "#CC4A2018", v -> runShell.accept("spikes 30")));
        kShellBar.addView(makeBtn("LS", "#CC262632", v -> runShell.accept("ls")));
        kShellBar.addView(makeBtn("RMTMP", "#CC5A1C1C", v -> runShell.accept("rmtmp")));
        klogPanel.addView(kShellBar);

        consoleView = new TextView(this);
        consoleView.setTextColor(Color.parseColor("#F4DFD0"));
        consoleView.setTypeface(Typeface.MONOSPACE);
        consoleView.setTextSize(8.2f);
        consoleView.setPadding(8, 6, 8, 6);
        consoleView.setTextIsSelectable(true);

        consoleScroll = new ScrollView(this);
        consoleScroll.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        consoleScroll.addView(consoleView);
        klogPanel.addView(consoleScroll);

        FrameLayout.LayoutParams kLp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT);
        kLp.setMargins(12, topSafe, 12, bottomNavH);
        root.addView(klogPanel, kLp);

        setContentView(root);
        switchPage(1);
    }

    @Override
    public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        nativeOnTrimMemory(level);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_IMPORT_VIDEO && resultCode == RESULT_OK && data != null) {
            Uri uri = data.getData();
            if (uri != null) {
                String name = queryDisplayName(uri);
                try (ParcelFileDescriptor pVid = getContentResolver().openFileDescriptor(uri, "r");
                     ParcelFileDescriptor pAud = getContentResolver().openFileDescriptor(uri, "r");
                     ParcelFileDescriptor pPx0 = getContentResolver().openFileDescriptor(uri, "r");
                     ParcelFileDescriptor pPx1 = getContentResolver().openFileDescriptor(uri, "r");
                     ParcelFileDescriptor pPx2 = getContentResolver().openFileDescriptor(uri, "r")) {
                    if (pVid != null) {
                        int afd = pAud != null ? pAud.getFd() : -1;
                        int x0 = pPx0 != null ? pPx0.getFd() : -1;
                        int x1 = pPx1 != null ? pPx1.getFd() : -1;
                        int x2 = pPx2 != null ? pPx2.getFd() : -1;
                        String res = nativeImportVideoMultiFd(pVid.getFd(), afd, x0, x1, x2, name);
                        Toast.makeText(this, res, Toast.LENGTH_LONG).show();
                    }
                } catch (Throwable e) {
                    Toast.makeText(this, "Import error: " + e.getMessage(), Toast.LENGTH_SHORT).show();
                }
            }
        }
    }

    @Override
    public void surfaceCreated(SurfaceHolder holder) {}

    @Override
    public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {
        if (width > 0 && height > 0 && (width != lastSurfW || height != lastSurfH)) {
            lastSurfW = width;
            lastSurfH = height;
            nativeStartVulkan(holder.getSurface());
            handler.removeCallbacks(ticker);
            handler.post(ticker);
        }
    }

    @Override
    public void surfaceDestroyed(SurfaceHolder holder) {
        handler.removeCallbacks(ticker);
        lastSurfW = -1;
        lastSurfH = -1;
        nativeStopVulkan();
    }
}
