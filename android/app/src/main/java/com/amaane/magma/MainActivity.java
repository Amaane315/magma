package com.amaane.magma;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.graphics.Color;
import android.graphics.Typeface;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

public final class MainActivity extends Activity implements SurfaceHolder.Callback {

    static {
        System.loadLibrary("magma_engine");
    }

    public static native String nativeInitEngine(String cacheDir);
    public static native void nativeStartVulkan(Surface surface);
    public static native void nativeStopVulkan();
    public static native void nativeOnTouch(int action, float x, float y);
    public static native void nativeSetEngineMode(int mode);
    public static native String nativeGetFpsHud();
    public static native String nativeGetKernelConsole(int minLevel);
    public static native long nativeGetKernelSeq();
    public static native void nativeRunStressTest();
    public static native void nativeClearConsole();

    private TextView fpsView;
    private TextView consoleView;
    private ScrollView consoleScroll;
    private boolean consoleOpen = false; // Default OFF so pure Vulkan SDF Timeline is visible immediately
    private int engineMode = 0; // 0 = LIVE, 1 = IDLE (0-FPS)
    private int filterLevel = 0;
    private long lastRenderedSeq = -1L;

    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable ticker = new Runnable() {
        @Override
        public void run() {
            fpsView.setText(nativeGetFpsHud());
            if (consoleOpen) {
                long seq = nativeGetKernelSeq();
                if (seq != lastRenderedSeq) {
                    lastRenderedSeq = seq;
                    consoleView.setText(nativeGetKernelConsole(filterLevel));
                    consoleScroll.post(() -> consoleScroll.fullScroll(View.FOCUS_DOWN));
                }
            }
            handler.postDelayed(this, 500);
        }
    };

    private Button makeBtn(String label, View.OnClickListener onClick) {
        Button b = new Button(this);
        b.setText(label);
        b.setTextSize(9.5f);
        b.setTextColor(Color.parseColor("#FFE8D6"));
        b.setBackgroundColor(Color.parseColor("#CC2B1410"));
        b.setPadding(14, 5, 14, 5);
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
            nativeOnTouch(ev.getActionMasked(), ev.getX(), ev.getY());
            return true;
        });
        root.addView(surfaceView);

        LinearLayout overlay = new LinearLayout(this);
        overlay.setOrientation(LinearLayout.VERTICAL);
        overlay.setPadding(12, 8, 12, 8);

        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.TOP);

        fpsView = new TextView(this);
        fpsView.setTextColor(Color.parseColor("#7CFFB2"));
        fpsView.setBackgroundColor(Color.parseColor("#AA000000"));
        fpsView.setTypeface(Typeface.MONOSPACE);
        fpsView.setTextSize(9.0f);
        fpsView.setPadding(10, 6, 10, 6);
        fpsView.setText("BOOT: " + bootStatus);
        LinearLayout.LayoutParams fpsLp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        fpsView.setLayoutParams(fpsLp);
        topBar.addView(fpsView);

        LinearLayout btnBar = new LinearLayout(this);
        btnBar.setOrientation(LinearLayout.HORIZONTAL);

        final Button modeBtn = makeBtn("LIVE", null);
        modeBtn.setOnClickListener(v -> {
            engineMode = (engineMode == 0) ? 1 : 0;
            modeBtn.setText(engineMode == 0 ? "LIVE" : "IDLE");
            nativeSetEngineMode(engineMode);
        });
        btnBar.addView(modeBtn);

        btnBar.addView(makeBtn("KLOG", v -> {
            consoleOpen = !consoleOpen;
            consoleScroll.setVisibility(consoleOpen ? View.VISIBLE : View.GONE);
            if (consoleOpen) {
                lastRenderedSeq = -1L;
            }
        }));
        final Button filterBtn = makeBtn("ALL", null);
        filterBtn.setOnClickListener(v -> {
            filterLevel = (filterLevel + 1) % 3;
            filterBtn.setText(filterLevel == 0 ? "ALL" : (filterLevel == 1 ? "WARN+" : "ERR+"));
            lastRenderedSeq = -1L;
        });
        btnBar.addView(filterBtn);
        btnBar.addView(makeBtn("STRESS", v -> nativeRunStressTest()));
        btnBar.addView(makeBtn("COPY", v -> {
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) {
                String dump = nativeGetFpsHud() + "\n--- MAGMA KERNEL CONSOLE ---\n" + nativeGetKernelConsole(0);
                cm.setPrimaryClip(ClipData.newPlainText("MagmaKLog", dump));
                Toast.makeText(this, "Copied KLog", Toast.LENGTH_SHORT).show();
            }
        }));
        btnBar.addView(makeBtn("CLR", v -> {
            nativeClearConsole();
            lastRenderedSeq = -1L;
        }));
        topBar.addView(btnBar);

        overlay.addView(topBar);

        consoleView = new TextView(this);
        consoleView.setTextColor(Color.parseColor("#F4DFD0"));
        consoleView.setTypeface(Typeface.MONOSPACE);
        consoleView.setTextSize(9.0f);
        consoleView.setPadding(12, 8, 12, 8);

        consoleScroll = new ScrollView(this);
        consoleScroll.setBackgroundColor(Color.parseColor("#BB080606"));
        consoleScroll.setVisibility(View.GONE);
        LinearLayout.LayoutParams csLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f);
        csLp.setMargins(0, 6, 0, 0);
        consoleScroll.setLayoutParams(csLp);
        consoleScroll.addView(consoleView);
        overlay.addView(consoleScroll);

        root.addView(overlay);
        setContentView(root);
    }

    @Override
    public void surfaceCreated(SurfaceHolder holder) {
        nativeStartVulkan(holder.getSurface());
        handler.post(ticker);
    }

    @Override
    public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {}

    @Override
    public void surfaceDestroyed(SurfaceHolder holder) {
        handler.removeCallbacks(ticker);
        nativeStopVulkan();
    }
}
