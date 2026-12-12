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
    private ScrollView consoleScroll;
    private LinearLayout klogPanel;
    private LinearLayout fxDrawer;

    private boolean hudOpen = false;
    private boolean klogOpen = false;
    private boolean fxOpen = false;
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

    private LinearLayout makeSliderRow(String label, int max, int defVal, int actionId, float minOut, float maxOut) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.VERTICAL);
        row.setPadding(0, 4, 0, 4);
        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setTextColor(Color.parseColor("#FFD6BE"));
        tv.setTypeface(Typeface.MONOSPACE);
        tv.setTextSize(9.0f);

        SeekBar sb = new SeekBar(this);
        sb.setMax(max);
        sb.setProgress(defVal);
        sb.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                if (fromUser) {
                    float t = (float) progress / (float) max;
                    float val = minOut + t * (maxOut - minOut);
                    nativeEditorAction(actionId, val);
                }
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) {}
            @Override public void onStopTrackingTouch(SeekBar seekBar) {}
        });
        row.addView(tv);
        row.addView(sb);
        return row;
    }

    private String queryDisplayName(Uri uri) {
        try (Cursor c = getContentResolver().query(uri, null, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                int idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (idx >= 0) {
                    return c.getString(idx);
                }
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

        // === 1. Strict Single-Line Slim Studio Top Bar ===
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setBackgroundColor(Color.parseColor("#E60B0A0C"));
        topBar.setPadding(10, 5, 10, 5);

        statusBarView = new TextView(this);
        statusBarView.setTextColor(Color.parseColor("#FFE8D6"));
        statusBarView.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        statusBarView.setTextSize(8.8f);
        statusBarView.setSingleLine(true);
        statusBarView.setEllipsize(TextUtils.TruncateAt.END);
        statusBarView.setText("MAGMA " + bootStatus);
        statusBarView.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        topBar.addView(statusBarView);

        topBar.addView(makeBtn("+IMP", "#CC993312", v -> {
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.setType("video/*");
            startActivityForResult(i, REQ_IMPORT_VIDEO);
        }));
        topBar.addView(makeBtn("PLAY", "#CC264430", v -> nativeEditorAction(1, 0f)));
        topBar.addView(makeBtn("SPLIT", "#CC362420", v -> {
            String msg = nativeEditorAction(2, 0f);
            if (!msg.isEmpty()) Toast.makeText(this, msg, Toast.LENGTH_SHORT).show();
        }));
        topBar.addView(makeBtn("DEL", "#CC441A1A", v -> nativeEditorAction(3, 0f)));
        topBar.addView(makeBtn("UNDO", "#CC2A262A", v -> nativeEditorAction(4, 0f)));
        topBar.addView(makeBtn("FX", "#CC5A2468", v -> {
            fxOpen = !fxOpen;
            fxDrawer.setVisibility(fxOpen ? View.VISIBLE : View.GONE);
        }));
        topBar.addView(makeBtn("HUD", "#CC1B3438", v -> {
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

        FrameLayout.LayoutParams topLp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.TOP);
        root.addView(topBar, topLp);

        // === 2. Toggleable Kernel v3 Telemetry HUD ===
        hudView = new TextView(this);
        hudView.setTextColor(Color.parseColor("#7CFFB2"));
        hudView.setBackgroundColor(Color.parseColor("#CC070808"));
        hudView.setTypeface(Typeface.MONOSPACE);
        hudView.setTextSize(8.8f);
        hudView.setPadding(12, 8, 12, 8);
        hudView.setVisibility(View.GONE);
        FrameLayout.LayoutParams hudLp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.TOP | Gravity.START);
        hudLp.setMargins(12, 58, 12, 0);
        root.addView(hudView, hudLp);

        // === 3. Toggleable Real-Time FX & 3D Inspector Drawer ===
        fxDrawer = new LinearLayout(this);
        fxDrawer.setOrientation(LinearLayout.VERTICAL);
        fxDrawer.setBackgroundColor(Color.parseColor("#E6120F14"));
        fxDrawer.setPadding(16, 12, 16, 12);
        fxDrawer.setVisibility(View.GONE);
        fxDrawer.addView(makeSliderRow("EXPOSURE", 100, 50, 6, -1.0f, 1.0f));
        fxDrawer.addView(makeSliderRow("CONTRAST", 100, 36, 7, 0.5f, 2.0f));
        fxDrawer.addView(makeSliderRow("SATURATION", 100, 52, 8, 0.0f, 2.0f));
        fxDrawer.addView(makeSliderRow("VIGNETTE", 100, 22, 9, 0.0f, 1.0f));
        fxDrawer.addView(makeSliderRow("2D ZOOM", 100, 25, 10, 0.5f, 2.5f));
        fxDrawer.addView(makeSliderRow("3D TILT-X", 100, 50, 11, -0.6f, 0.6f));
        fxDrawer.addView(makeBtn("RESET FX/3D", "#CC772211", v -> nativeEditorAction(12, 0f)));
        FrameLayout.LayoutParams fxLp = new FrameLayout.LayoutParams(420, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.TOP | Gravity.END);
        fxLp.setMargins(0, 58, 14, 0);
        root.addView(fxDrawer, fxLp);

        // === 4. Toggleable Kernel v3 Console Drawer ===
        klogPanel = new LinearLayout(this);
        klogPanel.setOrientation(LinearLayout.VERTICAL);
        klogPanel.setBackgroundColor(Color.parseColor("#E6080606"));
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
            if (cm != null) {
                cm.setPrimaryClip(ClipData.newPlainText("MagmaDiag", dump));
            }
            Toast.makeText(this, "Saved & Copied Kernel v3 Dump", Toast.LENGTH_SHORT).show();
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
        consoleView.setTextSize(8.8f);
        consoleView.setPadding(8, 6, 8, 6);

        consoleScroll = new ScrollView(this);
        consoleScroll.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        consoleScroll.addView(consoleView);
        klogPanel.addView(consoleScroll);

        FrameLayout.LayoutParams kLp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT);
        kLp.setMargins(12, 58, 12, 12);
        root.addView(klogPanel, kLp);

        setContentView(root);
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
