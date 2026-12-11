package com.amaane.magma;

import android.app.Activity;
import android.graphics.Color;
import android.graphics.Typeface;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.WindowManager;
import android.widget.FrameLayout;
import android.widget.ScrollView;
import android.widget.TextView;

public final class MainActivity extends Activity implements SurfaceHolder.Callback {

    static {
        System.loadLibrary("magma_engine");
    }

    public static native String nativeInitM1(String cacheDir);
    public static native void nativeStartVulkan(Surface surface);
    public static native void nativeStopVulkan();
    public static native String nativeGetTelemetry();

    private TextView hudView;
    private String staticReport = "";
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable ticker = new Runnable() {
        @Override
        public void run() {
            hudView.setText(nativeGetTelemetry() + "\n\n" + staticReport);
            handler.postDelayed(this, 500);
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        try {
            getWindow().setSustainedPerformanceMode(true);
        } catch (Throwable ignored) {}

        staticReport = nativeInitM1(getCacheDir().getAbsolutePath());

        FrameLayout root = new FrameLayout(this);
        SurfaceView surfaceView = new SurfaceView(this);
        surfaceView.getHolder().addCallback(this);

        hudView = new TextView(this);
        hudView.setTextColor(Color.parseColor("#FFE8D6"));
        hudView.setTypeface(Typeface.MONOSPACE);
        hudView.setTextSize(10.5f);
        hudView.setPadding(24, 20, 24, 20);
        hudView.setText(staticReport);

        ScrollView scroller = new ScrollView(this);
        scroller.setBackgroundColor(Color.parseColor("#66000000"));
        scroller.addView(hudView);

        root.addView(surfaceView);
        root.addView(scroller);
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
