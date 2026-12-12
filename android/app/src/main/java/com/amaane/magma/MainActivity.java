package com.amaane.magma;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.Color;
import android.graphics.Typeface;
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
    public static native void nativeOnTrimMemory(int level);
    public static native String nativeGetStatusBar();
    public static native String nativeGetFpsHud();
    public static native String nativeGetKernelConsole(int minLevel);
    public static native long nativeGetKernelSeq();
    public static native void nativeRunStressTest();
    public static native void nativeClearConsole();
    public static native String nativeDumpDiagnostics(String cacheDir);

    private TextView statusBarView;
    private TextView hudView;
    private TextView consoleView;
    private TextView rulerView;
    private TextView mediaInfoView;
    private TextView deliverInfoView;
    private ScrollView consoleScroll;
    private LinearLayout klogPanel;
    private LinearLayout editStrip;
    private LinearLayout pageDrawerContainer;
    private final View[] pagePanels = new View[6];
    private final Button[] pageButtons = new Button[6];

    private int activePage = 1; // 0=MEDIA, 1=EDIT, 2=COLOR, 3=3D/FX, 4=AUDIO, 5=DELIVER
    private boolean hudOpen = false;
    private boolean klogOpen = false;
    private int engineMode = 0;
    private int filterLevel = 0;
    private long lastRenderedSeq = -1L;
    private int lastSurfW = -1;
    private int lastSurfH = -1;

    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable ticker = new Runnable() {
        @Override
        public void run() {
            statusBarView.setText("MAGMA " + nativeGetStatusBar());
            if (activePage == 1) {
                rulerView.setText(nativeEditorAction(26, 0f));
            } else if (activePage == 0) {
                mediaInfoView.setText(nativeEditorAction(27, 0f));
            } else if (activePage == 5) {
                deliverInfoView.setText(nativeEditorAction(27, 0f));
            }
            if (hudOpen) {
                hudView.setText(nativeGetFpsHud());
            }
            if (klogOpen) {
                long seq = nativeGetKernelSeq();
                if (seq != lastRenderedSeq) {
                    lastRenderedSeq = seq;
                    consoleView.setText(nativeGetKernelConsole(filterLevel));
                    consoleScroll.post(() -> consoleScroll.fullScroll(View.FOCUS_DOWN));
                }
            }
            handler.postDelayed(this, 250);
        }
    };

    private Button makeBtn(String label, String bgHex, View.OnClickListener onClick) {
        Button b = new Button(this);
        b.setText(label);
        b.setTextSize(8.5f);
        b.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        b.setTextColor(Color.parseColor("#FFEFE5"));
        b.setBackgroundColor(Color.parseColor(bgHex));
        b.setPadding(10, 4, 10, 4);
        b.setMinHeight(0);
        b.setMinimumHeight(0);
        b.setMinWidth(0);
        b.setMinimumWidth(0);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
        );
        lp.setMargins(4, 0, 0, 0);
        b.setLayoutParams(lp);
        b.setOnClickListener(onClick);
        return b;
    }

    private LinearLayout makeSlider(String label, int max, int defVal, int actionId, float minOut, float maxOut) {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(6, 2, 6, 2);
        box.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setTextColor(Color.parseColor("#FFD6BE"));
        tv.setTypeface(Typeface.MONOSPACE);
        tv.setTextSize(8.2f);

        SeekBar sb = new SeekBar(this);
        sb.setMax(max);
        sb.setProgress(defVal);
        sb.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                if (fromUser) {
                    float t = (float) progress / (float) max;
                    nativeEditorAction(actionId, minOut + t * (maxOut - minOut));
                }
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) {}
            @Override public void onStopTrackingTouch(SeekBar seekBar) {}
        });
        box.addView(tv);
        box.addView(sb);
        return box;
    }

    private void openVideoPicker() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("video/*");
        startActivityForResult(i, REQ_IMPORT_VIDEO);
    }

    private void switchPage(int pageIdx) {
        activePage = pageIdx;
        nativeEditorAction(5, (float) pageIdx);
        editStrip.setVisibility(pageIdx == 1 ? View.VISIBLE : View.GONE);
        pageDrawerContainer.setVisibility(pageIdx == 1 ? View.GONE : View.VISIBLE);
        for (int i = 0; i < 6; i++) {
            if (pagePanels[i] != null) {
                pagePanels[i].setVisibility(i == pageIdx ? View.VISIBLE : View.GONE);
            }
            if (pageButtons[i] != null) {
                pageButtons[i].setBackgroundColor(Color.parseColor(
                        i == pageIdx ? "#DDCC4414" : "#CC18171C"));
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
        int topSafe = Math.max(46, Math.round(screenH * 0.065f));
        int bottomNavH = Math.max(52, Math.round(screenH * 0.082f));
        int editStripBottom = Math.round(screenH * 0.39f);
        int drawerH = Math.round(screenH * 0.38f);
        int rulerLeftPad = Math.round(screenW * 0.082f);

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

        // === 1. Slim Single-Line Top Bar ===
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setBackgroundColor(Color.parseColor("#E80B0A0D"));
        topBar.setPadding(10, 4, 10, 4);

        statusBarView = new TextView(this);
        statusBarView.setTextColor(Color.parseColor("#FFE8D6"));
        statusBarView.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        statusBarView.setTextSize(8.6f);
        statusBarView.setSingleLine(true);
        statusBarView.setEllipsize(TextUtils.TruncateAt.END);
        statusBarView.setText("MAGMA " + bootStatus);
        statusBarView.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        topBar.addView(statusBarView);

        topBar.addView(makeBtn("|<", "#CC1E1D24", v -> nativeEditorAction(14, -9999f)));
        topBar.addView(makeBtn("-1F", "#CC1E1D24", v -> nativeEditorAction(14, -0.033f)));
        topBar.addView(makeBtn("PLAY", "#CC244A32", v -> nativeEditorAction(1, 0f)));
        topBar.addView(makeBtn("+1F", "#CC1E1D24", v -> nativeEditorAction(14, 0.033f)));
        topBar.addView(makeBtn("HUD", "#CC1A353C", v -> {
            hudOpen = !hudOpen;
            hudView.setVisibility(hudOpen ? View.VISIBLE : View.GONE);
        }));
        topBar.addView(makeBtn("KLOG", "#CC2E1D14", v -> {
            klogOpen = !klogOpen;
            klogPanel.setVisibility(klogOpen ? View.VISIBLE : View.GONE);
            if (klogOpen) lastRenderedSeq = -1L;
        }));
        final Button modeBtn = makeBtn("LIVE", "#CC223344", null);
        modeBtn.setOnClickListener(v -> {
            engineMode = (engineMode == 0) ? 1 : 0;
            modeBtn.setText(engineMode == 0 ? "LIVE" : "IDLE");
            nativeSetEngineMode(engineMode);
        });
        topBar.addView(modeBtn);

        root.addView(topBar, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.TOP));

        // === 2. EDIT Page Toolbar + Synced Real Timecode Ruler ===
        editStrip = new LinearLayout(this);
        editStrip.setOrientation(LinearLayout.VERTICAL);
        editStrip.setBackgroundColor(Color.parseColor("#D8100F14"));
        editStrip.setPadding(10, 4, 10, 3);

        LinearLayout editBtns = new LinearLayout(this);
        editBtns.setOrientation(LinearLayout.HORIZONTAL);
        editBtns.setGravity(Gravity.CENTER_VERTICAL);
        editBtns.addView(makeBtn("+IMP", "#CC993312", v -> openVideoPicker()));
        editBtns.addView(makeBtn("SPLIT", "#CC3B2620", v -> {
            String m = nativeEditorAction(2, 0f);
            if (!m.isEmpty()) Toast.makeText(this, m, Toast.LENGTH_SHORT).show();
        }));
        editBtns.addView(makeBtn("DEL", "#CC4A1A1A", v -> nativeEditorAction(3, 0f)));
        editBtns.addView(makeBtn("UNDO", "#CC2A262E", v -> nativeEditorAction(4, 0f)));
        editBtns.addView(makeBtn("+V", "#CC224477", v -> Toast.makeText(this, nativeEditorAction(15, 0f), Toast.LENGTH_SHORT).show()));
        editBtns.addView(makeBtn("+FX", "#CC5A2468", v -> Toast.makeText(this, nativeEditorAction(15, 1f), Toast.LENGTH_SHORT).show()));
        editBtns.addView(makeBtn("+A", "#CC1A553E", v -> Toast.makeText(this, nativeEditorAction(15, 2f), Toast.LENGTH_SHORT).show()));
        editBtns.addView(makeBtn("Z-", "#CC24242A", v -> nativeEditorAction(13, 0.75f)));
        editBtns.addView(makeBtn("Z+", "#CC24242A", v -> nativeEditorAction(13, 1.33f)));
        editStrip.addView(editBtns);

        rulerView = new TextView(this);
        rulerView.setTextColor(Color.parseColor("#C8B8AC"));
        rulerView.setTypeface(Typeface.MONOSPACE);
        rulerView.setTextSize(8.2f);
        rulerView.setPadding(rulerLeftPad, 2, 4, 0);
        rulerView.setText("00:00.0    00:02.5    00:05.0    00:07.5    00:10.0    00:12.5    00:15.0");
        editStrip.addView(rulerView);

        FrameLayout.LayoutParams editStripLp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM);
        editStripLp.setMargins(10, 0, 10, editStripBottom);
        root.addView(editStrip, editStripLp);

        // === 3. DaVinci Page-Specific Bottom Workspace Drawer ===
        pageDrawerContainer = new LinearLayout(this);
        pageDrawerContainer.setOrientation(LinearLayout.VERTICAL);
        pageDrawerContainer.setBackgroundColor(Color.parseColor("#EB0F0E13"));
        pageDrawerContainer.setPadding(14, 10, 14, 10);
        pageDrawerContainer.setVisibility(View.GONE);

        // Page 0: MEDIA POOL
        LinearLayout mediaPanel = new LinearLayout(this);
        mediaPanel.setOrientation(LinearLayout.VERTICAL);
        LinearLayout mediaActs = new LinearLayout(this);
        mediaActs.setOrientation(LinearLayout.HORIZONTAL);
        mediaActs.addView(makeBtn("+IMPORT VIDEO (MP4/MOV)", "#CC993312", v -> openVideoPicker()));
        mediaActs.addView(makeBtn("OPEN EDIT TIMELINE", "#CC224430", v -> switchPage(1)));
        mediaPanel.addView(mediaActs);
        mediaInfoView = new TextView(this);
        mediaInfoView.setTextColor(Color.parseColor("#E8DDD4"));
        mediaInfoView.setTypeface(Typeface.MONOSPACE);
        mediaInfoView.setTextSize(9.0f);
        mediaInfoView.setPadding(4, 8, 4, 4);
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
            lutBar.addView(makeBtn(luts[i], "#CC2D2234", v -> nativeEditorAction(18, (float) lid)));
        }
        lutBar.addView(makeBtn("UV-FIX", "#CC223A44", v -> Toast.makeText(this, nativeEditorAction(24, 0f), Toast.LENGTH_SHORT).show()));
        lutBar.addView(makeBtn("RESET", "#CC661E16", v -> nativeEditorAction(12, 0f)));
        colorPanel.addView(lutBar);

        LinearLayout cRow1 = new LinearLayout(this);
        cRow1.setOrientation(LinearLayout.HORIZONTAL);
        cRow1.addView(makeSlider("EXPOSURE", 100, 50, 6, -1.0f, 1.0f));
        cRow1.addView(makeSlider("CONTRAST", 100, 33, 7, 0.5f, 2.0f));
        cRow1.addView(makeSlider("SATURATION", 100, 50, 8, 0.0f, 2.0f));
        colorPanel.addView(cRow1);

        LinearLayout cRow2 = new LinearLayout(this);
        cRow2.setOrientation(LinearLayout.HORIZONTAL);
        cRow2.addView(makeSlider("VIGNETTE", 100, 0, 9, 0.0f, 1.0f));
        cRow2.addView(makeSlider("AMD CAS SHARP", 100, 30, 16, 0.0f, 1.0f));
        cRow2.addView(makeSlider("TEMP (COOL/WARM)", 100, 50, 17, -1.0f, 1.0f));
        colorPanel.addView(cRow2);
        pagePanels[2] = colorPanel;
        pageDrawerContainer.addView(colorPanel);

        // Page 3: 3D / TRANSFORM STUDIO
        LinearLayout fx3dPanel = new LinearLayout(this);
        fx3dPanel.setOrientation(LinearLayout.VERTICAL);
        LinearLayout fxTop = new LinearLayout(this);
        fxTop.setOrientation(LinearLayout.HORIZONTAL);
        fxTop.addView(makeBtn("RESET 3D/XFORM", "#CC661E16", v -> nativeEditorAction(23, 0f)));
        fx3dPanel.addView(fxTop);

        LinearLayout gRow1 = new LinearLayout(this);
        gRow1.setOrientation(LinearLayout.HORIZONTAL);
        gRow1.addView(makeSlider("2D ZOOM", 100, 25, 10, 0.5f, 2.5f));
        gRow1.addView(makeSlider("ROTATION", 100, 50, 22, -3.14f, 3.14f));
        gRow1.addView(makeSlider("3D TILT-X", 100, 50, 11, -0.6f, 0.6f));
        fx3dPanel.addView(gRow1);

        LinearLayout gRow2 = new LinearLayout(this);
        gRow2.setOrientation(LinearLayout.HORIZONTAL);
        gRow2.addView(makeSlider("PAN-X", 100, 50, 20, -0.5f, 0.5f));
        gRow2.addView(makeSlider("PAN-Y", 100, 50, 21, -0.5f, 0.5f));
        gRow2.addView(makeSlider("3D TILT-Y", 100, 50, 19, -0.6f, 0.6f));
        fx3dPanel.addView(gRow2);
        pagePanels[3] = fx3dPanel;
        pageDrawerContainer.addView(fx3dPanel);

        // Page 4: AUDIO MIXER
        LinearLayout audioPanel = new LinearLayout(this);
        audioPanel.setOrientation(LinearLayout.VERTICAL);
        LinearLayout aRow = new LinearLayout(this);
        aRow.setOrientation(LinearLayout.HORIZONTAL);
        aRow.addView(makeBtn("MUTE / UNMUTE", "#CC1B4B38", v -> Toast.makeText(this, nativeEditorAction(28, -1f), Toast.LENGTH_SHORT).show()));
        aRow.addView(makeSlider("MASTER GAIN (0%..200%)", 100, 50, 28, 0.0f, 2.0f));
        audioPanel.addView(aRow);
        TextView aNote = new TextView(this);
        aNote.setText("Audio Mixer ready — AAudio real-time DSP bus scheduled for M5.");
        aNote.setTextColor(Color.parseColor("#A8C8BC"));
        aNote.setTypeface(Typeface.MONOSPACE);
        aNote.setTextSize(8.8f);
        aNote.setPadding(6, 10, 6, 4);
        audioPanel.addView(aNote);
        pagePanels[4] = audioPanel;
        pageDrawerContainer.addView(audioPanel);

        // Page 5: DELIVER & PROXY ENGINE
        LinearLayout delivPanel = new LinearLayout(this);
        delivPanel.setOrientation(LinearLayout.VERTICAL);
        LinearLayout dBtns = new LinearLayout(this);
        dBtns.setOrientation(LinearLayout.HORIZONTAL);
        dBtns.addView(makeBtn("8-CORE STRESS", "#CC3B1D10", v -> nativeRunStressTest()));
        dBtns.addView(makeBtn("DUMP KERNEL v4", "#CC1B3A26", v -> {
            String dump = nativeDumpDiagnostics(getCacheDir().getAbsolutePath());
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) cm.setPrimaryClip(ClipData.newPlainText("MagmaDiag", dump));
            Toast.makeText(this, "Copied Kernel v4 Dump", Toast.LENGTH_SHORT).show();
        }));
        delivPanel.addView(dBtns);
        deliverInfoView = new TextView(this);
        deliverInfoView.setTextColor(Color.parseColor("#E8DDD4"));
        deliverInfoView.setTypeface(Typeface.MONOSPACE);
        deliverInfoView.setTextSize(9.0f);
        deliverInfoView.setPadding(4, 8, 4, 4);
        delivPanel.addView(deliverInfoView);
        pagePanels[5] = delivPanel;
        pageDrawerContainer.addView(delivPanel);

        FrameLayout.LayoutParams drawerLp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, drawerH, Gravity.BOTTOM);
        drawerLp.setMargins(10, 0, 10, bottomNavH);
        root.addView(pageDrawerContainer, drawerLp);

        // === 4. Bottom DaVinci Resolve 6-Page Navigation Bar ===
        LinearLayout pageBar = new LinearLayout(this);
        pageBar.setOrientation(LinearLayout.HORIZONTAL);
        pageBar.setGravity(Gravity.CENTER);
        pageBar.setBackgroundColor(Color.parseColor("#F008080A"));
        pageBar.setPadding(8, 5, 8, 5);
        String[] pageNames = {"MEDIA", "EDIT", "COLOR", "3D/FX", "AUDIO", "DELIVER"};
        for (int i = 0; i < 6; i++) {
            final int pidx = i;
            Button pb = makeBtn(pageNames[i], i == 1 ? "#DDCC4414" : "#CC18171C", v -> switchPage(pidx));
            LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            blp.setMargins(4, 0, 4, 0);
            pb.setLayoutParams(blp);
            pageButtons[i] = pb;
            pageBar.addView(pb);
        }
        root.addView(pageBar, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM));

        // === 5. Toggleable Kernel v4 Telemetry HUD ===
        hudView = new TextView(this);
        hudView.setTextColor(Color.parseColor("#7CFFB2"));
        hudView.setBackgroundColor(Color.parseColor("#D4070808"));
        hudView.setTypeface(Typeface.MONOSPACE);
        hudView.setTextSize(8.6f);
        hudView.setPadding(12, 8, 12, 8);
        hudView.setVisibility(View.GONE);
        FrameLayout.LayoutParams hudLp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.TOP | Gravity.START);
        hudLp.setMargins(12, topSafe, 12, 0);
        root.addView(hudView, hudLp);

        // === 6. Toggleable Kernel v4 Console Drawer ===
        klogPanel = new LinearLayout(this);
        klogPanel.setOrientation(LinearLayout.VERTICAL);
        klogPanel.setBackgroundColor(Color.parseColor("#EC080606"));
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
        kTools.addView(makeBtn("DUMP/COPY", "#CC1B3A26", v -> {
            String dump = nativeDumpDiagnostics(getCacheDir().getAbsolutePath());
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) cm.setPrimaryClip(ClipData.newPlainText("MagmaDiag", dump));
            Toast.makeText(this, "Saved & Copied Kernel v4 Dump", Toast.LENGTH_SHORT).show();
        }));
        kTools.addView(makeBtn("CLR", "#CC331818", v -> {
            nativeClearConsole();
            lastRenderedSeq = -1L;
        }));
        kTools.addView(makeBtn("CLOSE", "#CC222226", v -> {
            klogOpen = false;
            klogPanel.setVisibility(View.GONE);
        }));
        klogPanel.addView(kTools);

        consoleView = new TextView(this);
        consoleView.setTextColor(Color.parseColor("#F4DFD0"));
        consoleView.setTypeface(Typeface.MONOSPACE);
        consoleView.setTextSize(8.6f);
        consoleView.setPadding(8, 6, 8, 6);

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
                try (ParcelFileDescriptor pfd = getContentResolver().openFileDescriptor(uri, "r")) {
                    if (pfd != null) {
                        String res = nativeImportVideoFd(pfd.getFd(), name);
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
