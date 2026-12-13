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
    private TextView editBinText;
    private TextView editInspectorText;
    private TextView editTimecodeView;
    private TextView genericLeftCard;
    private TextView genericRightCard;
    private TextView mediaInfoView;
    private TextView audioInfoView;
    private TextView deliverInfoView;
    private final TextView[] rulerTicks = new TextView[7];
    private ScrollView consoleScroll;
    private LinearLayout klogPanel;

    // Premiere Pro EDIT Page Chrome
    private FrameLayout editOverlayGroup;
    private StudioWidgets.AudioMeterView audioMeterView;

    // DaVinci Resolve COLOR Page Chrome
    private FrameLayout colorOverlayGroup;
    private final StudioWidgets.ColorWheelView[] colorWheels = new StudioWidgets.ColorWheelView[4];
    private StudioWidgets.CurveScopeView curveScopeView;
    private StudioWidgets.RgbParadeView rgbParadeView;
    private StudioWidgets.NodeGraphView nodeGraphView;

    // Generic Drawer (MEDIA / 3D-FX / AUDIO / DELIVER)
    private LinearLayout pageDrawerContainer;
    private final View[] pagePanels = new View[6];
    private final Button[] pageButtons = new Button[6];
    private final SliderBinding[] colorSliders = new SliderBinding[6];
    private final SliderBinding[] geomSliders = new SliderBinding[6];

    private int activePage = 1; // 0=MEDIA, 1=EDIT(Premiere), 2=COLOR(DaVinci), 3=3D/FX, 4=AUDIO, 5=DELIVER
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
    private String lastScopeText = "";

    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable ticker = new Runnable() {
        @Override
        public void run() {
            String st = "MAGMA " + nativeGetStatusBar();
            if (!st.equals(lastStatusText)) {
                lastStatusText = st;
                statusBarView.setText(st);
            }

            String sideInfo = nativeEditorAction(29, 0f);
            if (!sideInfo.equals(lastSideText)) {
                lastSideText = sideInfo;
                String[] p = sideInfo.split("\\|\\|\\|");
                if (p.length >= 4) {
                    if (activePage == 1) {
                        editBinText.setText(p[0]);
                        editInspectorText.setText(p[1]);
                        editTimecodeView.setText(p[2]);
                        try {
                            audioMeterView.setLevel(Float.parseFloat(p[3]));
                        } catch (Throwable ignored) {}
                    } else if (activePage != 2) {
                        if (!hudOpen) genericLeftCard.setText(p[0]);
                        genericRightCard.setText(p[1]);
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
            } else if (activePage == 2) {
                updateColorScopesFromEngine();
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
            long nextDelay = (playing && !hudOpen && !klogOpen && activePage != 1) ? 800L : 300L;
            handler.postDelayed(this, nextDelay);
        }
    };

    private void updateColorScopesFromEngine() {
        String s = nativeEditorAction(50, 0f);
        if (s.equals(lastScopeText)) return;
        lastScopeText = s;
        String[] f = s.split("\\|");
        if (f.length < 20) return;
        try {
            float exp = Float.parseFloat(f[0]);
            float con = Float.parseFloat(f[1]);
            float sat = Float.parseFloat(f[2]);
            float temp = Float.parseFloat(f[3]);
            float cas = Float.parseFloat(f[4]);
            int lutId = Integer.parseInt(f[5]);
            float liftY = Float.parseFloat(f[6]);
            float gamY = Float.parseFloat(f[7]);
            float gainY = Float.parseFloat(f[8]);
            float offY = Float.parseFloat(f[9]);
            float lr = Float.parseFloat(f[10]), lg = Float.parseFloat(f[11]), lb = Float.parseFloat(f[12]);
            float gr = Float.parseFloat(f[13]), gg = Float.parseFloat(f[14]), gb = Float.parseFloat(f[15]);
            float gnr = Float.parseFloat(f[16]), gng = Float.parseFloat(f[17]), gnb = Float.parseFloat(f[18]);
            boolean primOn = "1".equals(f[19]);
            curveScopeView.updateParams(exp, con, liftY, gamY, gainY, offY);
            rgbParadeView.updateChannels(exp, temp, sat, lr, lg, lb, gr, gg, gb, gnr, gng, gnb);
            nodeGraphView.updateNodes(primOn, lutId, cas);
        } catch (Throwable ignored) {}
    }

    private GradientDrawable makePanelBg(String fillHex, String strokeHex, float radiusPx) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(Color.parseColor(fillHex));
        gd.setCornerRadius(radiusPx);
        gd.setStroke(2, Color.parseColor(strokeHex));
        return gd;
    }

    private Button makeBtn(String label, String bgHex, View.OnClickListener onClick) {
        Button b = new Button(this);
        b.setText(label);
        b.setTextSize(8.0f);
        b.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        b.setTextColor(Color.parseColor("#F2EAE4"));
        b.setBackground(makePanelBg(bgHex, "#383A46", 8f));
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

    private Button makeToolBtn(String label, String bgHex, View.OnClickListener onClick) {
        Button b = makeBtn(label, bgHex, onClick);
        b.setTextSize(7.6f);
        b.setPadding(4, 6, 4, 6);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f);
        lp.setMargins(0, 2, 0, 2);
        b.setLayoutParams(lp);
        return b;
    }

    private void styleProSeekBar(SeekBar sb) {
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(Color.parseColor("#2A2C36"));
        bg.setCornerRadius(5f);

        GradientDrawable prog = new GradientDrawable();
        prog.setColor(Color.parseColor("#E88824"));
        prog.setCornerRadius(5f);
        ClipDrawable clip = new ClipDrawable(prog, Gravity.START, ClipDrawable.HORIZONTAL);

        LayerDrawable ld = new LayerDrawable(new Drawable[]{bg, clip});
        ld.setId(0, android.R.id.background);
        ld.setId(1, android.R.id.progress);
        sb.setProgressDrawable(ld);

        GradientDrawable thumb = new GradientDrawable();
        thumb.setShape(GradientDrawable.OVAL);
        thumb.setSize(18, 18);
        thumb.setColor(Color.parseColor("#FFF4EC"));
        thumb.setStroke(3, Color.parseColor("#E88824"));
        sb.setThumb(thumb);
        sb.setSplitTrack(false);
        sb.setPadding(8, 4, 8, 4);
    }

    private LinearLayout makeSlider(
            String label, int max, int defVal, int actionId, float minOut, float maxOut,
            String unit, SliderBinding[] store, int slotIdx, boolean refreshScopes) {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(4, 1, 4, 1);
        box.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        final float initVal = minOut + ((float) defVal / (float) max) * (maxOut - minOut);
        final TextView tv = new TextView(this);
        tv.setText(String.format("%s %.2f%s", label, initVal, unit));
        tv.setTextColor(Color.parseColor("#C8C2BC"));
        tv.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        tv.setTextSize(7.4f);

        SeekBar sb = new SeekBar(this);
        sb.setMax(max);
        sb.setProgress(defVal);
        styleProSeekBar(sb);
        sb.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                float val = minOut + ((float) progress / (float) max) * (maxOut - minOut);
                tv.setText(String.format("%s %.2f%s", label, val, unit));
                if (fromUser) {
                    nativeEditorAction(actionId, val);
                    if (refreshScopes) updateColorScopesFromEngine();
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
        lastSideText = "";
        lastScopeText = "";
        nativeEditorAction(5, (float) pageIdx);

        editOverlayGroup.setVisibility(pageIdx == 1 ? View.VISIBLE : View.GONE);
        colorOverlayGroup.setVisibility(pageIdx == 2 ? View.VISIBLE : View.GONE);

        boolean generic = (pageIdx != 1 && pageIdx != 2);
        pageDrawerContainer.setVisibility(generic ? View.VISIBLE : View.GONE);
        genericLeftCard.setVisibility(generic && !hudOpen ? View.VISIBLE : View.GONE);
        genericRightCard.setVisibility(generic ? View.VISIBLE : View.GONE);

        for (int i = 0; i < 6; i++) {
            if (pagePanels[i] != null) {
                pagePanels[i].setVisibility(i == pageIdx ? View.VISIBLE : View.GONE);
            }
            if (pageButtons[i] != null) {
                pageButtons[i].setBackground(makePanelBg(
                        i == pageIdx ? "#E6D9581A" : "#CC181920",
                        i == pageIdx ? "#FF9C52" : "#2D303C",
                        8f));
            }
        }
        if (pageIdx == 2) updateColorScopesFromEngine();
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
        int H = Math.min(dm.widthPixels, dm.heightPixels);
        int W = Math.max(dm.widthPixels, dm.heightPixels);
        int topSafe = Math.max(42, Math.round(H * 0.068f));
        int bottomNavH = Math.max(48, Math.round(H * 0.078f));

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

        // === 1. Global Slim Studio Top Bar ===
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setBackgroundColor(Color.parseColor("#F2111216"));
        topBar.setPadding(10, 4, 10, 4);

        statusBarView = new TextView(this);
        statusBarView.setTextColor(Color.parseColor("#F2EAE2"));
        statusBarView.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        statusBarView.setTextSize(8.2f);
        statusBarView.setSingleLine(true);
        statusBarView.setEllipsize(TextUtils.TruncateAt.END);
        statusBarView.setText("MAGMA " + bootStatus);
        statusBarView.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        topBar.addView(statusBarView);

        topBar.addView(makeBtn("|<", "#CC1B1D26", v -> nativeEditorAction(14, -9999f)));
        topBar.addView(makeBtn("-1F", "#CC1B1D26", v -> nativeEditorAction(14, -0.033f)));
        topBar.addView(makeBtn("PLAY", "#CC1D4E34", v -> nativeEditorAction(1, 0f)));
        topBar.addView(makeBtn("+1F", "#CC1B1D26", v -> nativeEditorAction(14, 0.033f)));
        topBar.addView(makeBtn("HUD", "#CC173640", v -> {
            hudOpen = !hudOpen;
            hudView.setVisibility(hudOpen ? View.VISIBLE : View.GONE);
            if (activePage != 1 && activePage != 2) {
                genericLeftCard.setVisibility(hudOpen ? View.GONE : View.VISIBLE);
            }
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

        // =========================================================================
        // === 2. PREMIERE PRO EDIT WORKSPACE (matches 1000017943.png architecture)
        // =========================================================================
        editOverlayGroup = new FrameLayout(this);

        // 2A. Top-Left: Project / Media Bin (0.5%..22% W, 7%..50.5% H)
        LinearLayout projBin = new LinearLayout(this);
        projBin.setOrientation(LinearLayout.VERTICAL);
        projBin.setBackground(makePanelBg("#E81B1C22", "#353844", 6f));
        projBin.setPadding(8, 6, 8, 6);
        LinearLayout binHdr = new LinearLayout(this);
        binHdr.setOrientation(LinearLayout.HORIZONTAL);
        binHdr.setGravity(Gravity.CENTER_VERTICAL);
        TextView binTitle = new TextView(this);
        binTitle.setText("PROJECT BIN");
        binTitle.setTextColor(Color.parseColor("#E8B038"));
        binTitle.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        binTitle.setTextSize(8.0f);
        binTitle.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        binHdr.addView(binTitle);
        binHdr.addView(makeBtn("+IMP", "#DDB83B12", v -> openVideoPicker()));
        projBin.addView(binHdr);

        editBinText = new TextView(this);
        editBinText.setTextColor(Color.parseColor("#DCD6D0"));
        editBinText.setTypeface(Typeface.MONOSPACE);
        editBinText.setTextSize(7.8f);
        editBinText.setPadding(2, 6, 2, 2);
        projBin.addView(editBinText);

        FrameLayout.LayoutParams binLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.214f), Math.round(H * 0.432f), Gravity.TOP | Gravity.START);
        binLp.setMargins(Math.round(W * 0.005f), topSafe + 4, 0, 0);
        editOverlayGroup.addView(projBin, binLp);

        // 2B. Top-Center: Source / Effect Controls Panel (22.4%..48.6% W, 7%..50.5% H)
        LinearLayout effPanel = new LinearLayout(this);
        effPanel.setOrientation(LinearLayout.VERTICAL);
        effPanel.setBackground(makePanelBg("#E81B1C22", "#353844", 6f));
        effPanel.setPadding(10, 6, 10, 6);
        TextView effHdr = new TextView(this);
        effHdr.setText("EFFECT CONTROLS  |  SOURCE");
        effHdr.setTextColor(Color.parseColor("#88B8E8"));
        effHdr.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        effHdr.setTextSize(8.0f);
        effPanel.addView(effHdr);

        editInspectorText = new TextView(this);
        editInspectorText.setTextColor(Color.parseColor("#D4D8E0"));
        editInspectorText.setTypeface(Typeface.MONOSPACE);
        editInspectorText.setTextSize(7.9f);
        editInspectorText.setPadding(2, 8, 2, 4);
        effPanel.addView(editInspectorText);

        LinearLayout quickFxBtns = new LinearLayout(this);
        quickFxBtns.setOrientation(LinearLayout.HORIZONTAL);
        quickFxBtns.addView(makeBtn("COLOR", "#CC2D223C", v -> switchPage(2)));
        quickFxBtns.addView(makeBtn("3D/XFORM", "#CC223244", v -> switchPage(3)));
        quickFxBtns.addView(makeBtn("AUDIO", "#CC1B4636", v -> switchPage(4)));
        effPanel.addView(quickFxBtns);

        FrameLayout.LayoutParams effLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.262f), Math.round(H * 0.432f), Gravity.TOP | Gravity.START);
        effLp.setMargins(Math.round(W * 0.224f), topSafe + 4, 0, 0);
        editOverlayGroup.addView(effPanel, effLp);

        // 2C. Under Program Monitor (Top-Right): Premiere Amber Timecode + Transport Strip
        LinearLayout progBar = new LinearLayout(this);
        progBar.setOrientation(LinearLayout.HORIZONTAL);
        progBar.setGravity(Gravity.CENTER_VERTICAL);
        progBar.setBackground(makePanelBg("#E8181920", "#323540", 5f));
        progBar.setPadding(10, 3, 10, 3);

        editTimecodeView = new TextView(this);
        editTimecodeView.setText("00:00:00 / 00:15:00");
        editTimecodeView.setTextColor(Color.parseColor("#F0B830"));
        editTimecodeView.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        editTimecodeView.setTextSize(8.8f);
        editTimecodeView.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        progBar.addView(editTimecodeView);

        progBar.addView(makeBtn("|<", "#CC22242E", v -> nativeEditorAction(14, -9999f)));
        progBar.addView(makeBtn("-1F", "#CC22242E", v -> nativeEditorAction(14, -0.033f)));
        progBar.addView(makeBtn("PLAY", "#CC1F5036", v -> nativeEditorAction(1, 0f)));
        progBar.addView(makeBtn("+1F", "#CC22242E", v -> nativeEditorAction(14, 0.033f)));
        progBar.addView(makeBtn("CUT", "#CC4C2A22", v -> {
            String m = nativeEditorAction(2, 0f);
            if (!m.isEmpty()) Toast.makeText(this, m, Toast.LENGTH_SHORT).show();
        }));
        FrameLayout.LayoutParams pbLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.495f), Math.round(H * 0.052f), Gravity.TOP | Gravity.START);
        pbLp.setMargins(Math.round(W * 0.495f), Math.round(H * 0.452f), 0, 0);
        editOverlayGroup.addView(progBar, pbLp);

        // 2D. Bottom-Left Vertical Premiere Tool Strip (0.5%..4.8% W, 51.2%..91.6% H)
        LinearLayout toolStrip = new LinearLayout(this);
        toolStrip.setOrientation(LinearLayout.VERTICAL);
        toolStrip.setBackground(makePanelBg("#EB181920", "#323540", 5f));
        toolStrip.setPadding(3, 4, 3, 4);
        toolStrip.addView(makeToolBtn("IMP", "#CC993312", v -> openVideoPicker()));
        toolStrip.addView(makeToolBtn("CUT", "#CC442820", v -> {
            String m = nativeEditorAction(2, 0f);
            if (!m.isEmpty()) Toast.makeText(this, m, Toast.LENGTH_SHORT).show();
        }));
        toolStrip.addView(makeToolBtn("DEL", "#CC521A1A", v -> nativeEditorAction(3, 0f)));
        toolStrip.addView(makeToolBtn("UND", "#CC262834", v -> {
            String m = nativeEditorAction(4, 0f);
            if (!m.isEmpty()) Toast.makeText(this, m, Toast.LENGTH_SHORT).show();
        }));
        toolStrip.addView(makeToolBtn("RED", "#CC26303C", v -> {
            String m = nativeEditorAction(31, 0f);
            if (!m.isEmpty()) Toast.makeText(this, m, Toast.LENGTH_SHORT).show();
        }));
        toolStrip.addView(makeToolBtn("+V", "#CC1E4478", v -> Toast.makeText(this, nativeEditorAction(15, 0f), Toast.LENGTH_SHORT).show()));
        toolStrip.addView(makeToolBtn("+FX", "#CC5A2468", v -> Toast.makeText(this, nativeEditorAction(15, 1f), Toast.LENGTH_SHORT).show()));
        toolStrip.addView(makeToolBtn("+A", "#CC185640", v -> Toast.makeText(this, nativeEditorAction(15, 2f), Toast.LENGTH_SHORT).show()));

        FrameLayout.LayoutParams tsLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.044f), Math.round(H * 0.402f), Gravity.TOP | Gravity.START);
        tsLp.setMargins(Math.round(W * 0.005f), Math.round(H * 0.514f), 0, 0);
        editOverlayGroup.addView(toolStrip, tsLp);

        // 2E. Bottom-Center Timeline Header + Synced 7-Slot Ruler (5.3%..94.4% W, 51.4%..58.6% H)
        LinearLayout tlHeader = new LinearLayout(this);
        tlHeader.setOrientation(LinearLayout.VERTICAL);
        tlHeader.setBackground(makePanelBg("#E416171E", "#2F323E", 5f));
        tlHeader.setPadding(8, 3, 8, 2);

        LinearLayout tlMiniBar = new LinearLayout(this);
        tlMiniBar.setOrientation(LinearLayout.HORIZONTAL);
        tlMiniBar.setGravity(Gravity.CENTER_VERTICAL);
        TextView seqName = new TextView(this);
        seqName.setText("SEQUENCE 01  [MAGMA 60Hz]");
        seqName.setTextColor(Color.parseColor("#E8B038"));
        seqName.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        seqName.setTextSize(7.8f);
        seqName.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        tlMiniBar.addView(seqName);
        tlMiniBar.addView(makeBtn("Z-", "#CC22242E", v -> nativeEditorAction(13, 0.75f)));
        tlMiniBar.addView(makeBtn("Z+", "#CC22242E", v -> nativeEditorAction(13, 1.33f)));
        tlHeader.addView(tlMiniBar);

        LinearLayout rulerRow = new LinearLayout(this);
        rulerRow.setOrientation(LinearLayout.HORIZONTAL);
        rulerRow.setPadding(Math.round(W * 0.062f), 2, 4, 0);
        for (int i = 0; i < 7; i++) {
            TextView tv = new TextView(this);
            tv.setTextColor(Color.parseColor("#9DA4B2"));
            tv.setTypeface(Typeface.MONOSPACE);
            tv.setTextSize(7.6f);
            tv.setGravity(i == 6 ? Gravity.END : (i == 0 ? Gravity.START : Gravity.CENTER_HORIZONTAL));
            tv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
            tv.setText("00:00");
            rulerTicks[i] = tv;
            rulerRow.addView(tv);
        }
        tlHeader.addView(rulerRow);

        FrameLayout.LayoutParams tlhLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.892f), Math.round(H * 0.072f), Gravity.TOP | Gravity.START);
        tlhLp.setMargins(Math.round(W * 0.053f), Math.round(H * 0.514f), 0, 0);
        editOverlayGroup.addView(tlHeader, tlhLp);

        // 2F. Bottom-Right Stereo Audio VU Meter (95%..99.5% W, 51.4%..91.6% H)
        audioMeterView = new StudioWidgets.AudioMeterView(this);
        FrameLayout.LayoutParams vuLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.044f), Math.round(H * 0.402f), Gravity.TOP | Gravity.START);
        vuLp.setMargins(Math.round(W * 0.950f), Math.round(H * 0.514f), 0, 0);
        editOverlayGroup.addView(audioMeterView, vuLp);

        root.addView(editOverlayGroup, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        // =========================================================================
        // === 3. DAVINCI RESOLVE COLOR STUDIO (matches 1000017944.jpg architecture)
        // =========================================================================
        colorOverlayGroup = new FrameLayout(this);
        colorOverlayGroup.setVisibility(View.GONE);

        // 3A. Top-Left: Gallery / LUT Stills Grid (0.5%..21.5% W, 7%..49.8% H)
        LinearLayout lutGallery = new LinearLayout(this);
        lutGallery.setOrientation(LinearLayout.VERTICAL);
        lutGallery.setBackground(makePanelBg("#EC14151B", "#2D303C", 6f));
        lutGallery.setPadding(8, 6, 8, 6);
        TextView galHdr = new TextView(this);
        galHdr.setText("GALLERY  |  LUTS");
        galHdr.setTextColor(Color.parseColor("#E89B2D"));
        galHdr.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        galHdr.setTextSize(8.0f);
        lutGallery.addView(galHdr);

        String[] lutNames = {"REC.709", "CINEMA", "TEAL-ORG", "NOIR", "WARM", "VIBRANT"};
        String[] lutCols = {"#CC252834", "#CC2B253A", "#CC16343A", "#CC222226", "#CC3E2B1A", "#CC361E34"};
        for (int row = 0; row < 3; row++) {
            LinearLayout r = new LinearLayout(this);
            r.setOrientation(LinearLayout.HORIZONTAL);
            r.setPadding(0, 4, 0, 0);
            for (int col = 0; col < 2; col++) {
                final int lid = row * 2 + col;
                Button lb = makeBtn(lutNames[lid], lutCols[lid], v -> {
                    nativeEditorAction(18, (float) lid);
                    updateColorScopesFromEngine();
                });
                LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
                blp.setMargins(2, 2, 2, 2);
                lb.setLayoutParams(blp);
                r.addView(lb);
            }
            lutGallery.addView(r);
        }
        LinearLayout lutUtil = new LinearLayout(this);
        lutUtil.setOrientation(LinearLayout.HORIZONTAL);
        lutUtil.setPadding(0, 8, 0, 0);
        Button uvBtn = makeBtn("UV-FIX", "#CC1B3642", v -> Toast.makeText(this, nativeEditorAction(24, 0f), Toast.LENGTH_SHORT).show());
        uvBtn.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        Button rstBtn = makeBtn("RESET ALL", "#CC6B1E18", v -> {
            nativeEditorAction(12, 0f);
            resetSliders(colorSliders);
            for (StudioWidgets.ColorWheelView cw : colorWheels) {
                if (cw != null) cw.resetValues();
            }
            updateColorScopesFromEngine();
            Toast.makeText(this, "All Color Wheels, Sliders & LUT Reset", Toast.LENGTH_SHORT).show();
        });
        rstBtn.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        lutUtil.addView(uvBtn);
        lutUtil.addView(rstBtn);
        lutGallery.addView(lutUtil);

        FrameLayout.LayoutParams galLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.210f), Math.round(H * 0.428f), Gravity.TOP | Gravity.START);
        galLp.setMargins(Math.round(W * 0.005f), topSafe + 4, 0, 0);
        colorOverlayGroup.addView(lutGallery, galLp);

        // 3B. Top-Right: DaVinci Node Graph + Primary Trim Sliders (78.5%..99.5% W, 7%..49.8% H)
        LinearLayout nodeDock = new LinearLayout(this);
        nodeDock.setOrientation(LinearLayout.VERTICAL);
        nodeDock.setBackground(makePanelBg("#EC14151B", "#2D303C", 6f));
        nodeDock.setPadding(6, 4, 6, 4);

        nodeGraphView = new StudioWidgets.NodeGraphView(this);
        nodeGraphView.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, Math.round(H * 0.14f)));
        nodeDock.addView(nodeGraphView);

        LinearLayout trim1 = new LinearLayout(this);
        trim1.setOrientation(LinearLayout.HORIZONTAL);
        trim1.addView(makeSlider("EXP", 100, 50, 6, -1.0f, 1.0f, "", colorSliders, 0, true));
        trim1.addView(makeSlider("CON", 100, 33, 7, 0.5f, 2.0f, "", colorSliders, 1, true));
        nodeDock.addView(trim1);

        LinearLayout trim2 = new LinearLayout(this);
        trim2.setOrientation(LinearLayout.HORIZONTAL);
        trim2.addView(makeSlider("SAT", 100, 50, 8, 0.0f, 2.0f, "", colorSliders, 2, true));
        trim2.addView(makeSlider("TEMP", 100, 50, 17, -1.0f, 1.0f, "", colorSliders, 5, true));
        nodeDock.addView(trim2);

        LinearLayout trim3 = new LinearLayout(this);
        trim3.setOrientation(LinearLayout.HORIZONTAL);
        trim3.addView(makeSlider("CAS", 100, 30, 16, 0.0f, 1.0f, "", colorSliders, 4, true));
        trim3.addView(makeSlider("VIG", 100, 0, 9, 0.0f, 1.0f, "", colorSliders, 3, true));
        nodeDock.addView(trim3);

        FrameLayout.LayoutParams ndLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.210f), Math.round(H * 0.428f), Gravity.TOP | Gravity.END);
        ndLp.setMargins(0, topSafe + 4, Math.round(W * 0.005f), 0);
        colorOverlayGroup.addView(nodeDock, ndLp);

        // 3C. Bottom Half: 4 Interactive DaVinci Color Wheels | Curves+Histogram | RGB Parade Scopes
        LinearLayout colorBottom = new LinearLayout(this);
        colorBottom.setOrientation(LinearLayout.HORIZONTAL);
        colorBottom.setBackground(makePanelBg("#F0111218", "#2D303C", 6f));
        colorBottom.setPadding(6, 4, 6, 4);

        // Left 54%: 4 Color Wheels (LIFT / GAMMA / GAIN / OFFSET)
        LinearLayout wheelRow = new LinearLayout(this);
        wheelRow.setOrientation(LinearLayout.HORIZONTAL);
        wheelRow.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 54f));
        String[] wNames = {"LIFT", "GAMMA", "GAIN", "OFFSET"};
        int[] baseIds = {32, 36, 40, 44};
        for (int i = 0; i < 4; i++) {
            final int wIdx = i;
            final int baseId = baseIds[i];
            StudioWidgets.ColorWheelView wheel = new StudioWidgets.ColorWheelView(this, wNames[i], new StudioWidgets.OnWheelListener() {
                @Override
                public void onChanged(float r, float g, float b, float y) {
                    nativeEditorAction(baseId, r);
                    nativeEditorAction(baseId + 1, g);
                    nativeEditorAction(baseId + 2, b);
                    nativeEditorAction(baseId + 3, y);
                    updateColorScopesFromEngine();
                }
                @Override
                public void onReset() {
                    nativeEditorAction(48, (float) wIdx);
                    updateColorScopesFromEngine();
                }
            });
            wheel.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f));
            colorWheels[i] = wheel;
            wheelRow.addView(wheel);
        }
        colorBottom.addView(wheelRow);

        // Center 23%: Curves + Histogram
        curveScopeView = new StudioWidgets.CurveScopeView(this);
        LinearLayout.LayoutParams cLp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 23f);
        cLp.setMargins(6, 0, 4, 0);
        colorBottom.addView(curveScopeView, cLp);

        // Right 23%: RGB Parade Scopes
        rgbParadeView = new StudioWidgets.RgbParadeView(this);
        LinearLayout.LayoutParams pLp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 23f);
        pLp.setMargins(4, 0, 0, 0);
        colorBottom.addView(rgbParadeView, pLp);

        FrameLayout.LayoutParams cbLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.990f), Math.round(H * 0.405f), Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        cbLp.setMargins(0, 0, 0, bottomNavH + 2);
        colorOverlayGroup.addView(colorBottom, cbLp);

        root.addView(colorOverlayGroup, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        // =========================================================================
        // === 4. Generic Info Cards + Drawer for MEDIA / 3D-FX / AUDIO / DELIVER
        // =========================================================================
        genericLeftCard = new TextView(this);
        genericLeftCard.setTextColor(Color.parseColor("#E6DDD6"));
        genericLeftCard.setBackground(makePanelBg("#CC13141B", "#2E313E", 10f));
        genericLeftCard.setTypeface(Typeface.MONOSPACE);
        genericLeftCard.setTextSize(8.0f);
        genericLeftCard.setPadding(10, 8, 10, 8);
        genericLeftCard.setVisibility(View.GONE);
        FrameLayout.LayoutParams glcLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.205f), Math.round(H * 0.36f), Gravity.TOP | Gravity.START);
        glcLp.setMargins(8, topSafe + 6, 0, 0);
        root.addView(genericLeftCard, glcLp);

        genericRightCard = new TextView(this);
        genericRightCard.setTextColor(Color.parseColor("#B6F2D2"));
        genericRightCard.setBackground(makePanelBg("#CC13141B", "#2E313E", 10f));
        genericRightCard.setTypeface(Typeface.MONOSPACE);
        genericRightCard.setTextSize(8.0f);
        genericRightCard.setPadding(10, 8, 10, 8);
        genericRightCard.setVisibility(View.GONE);
        FrameLayout.LayoutParams grcLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.205f), Math.round(H * 0.36f), Gravity.TOP | Gravity.END);
        grcLp.setMargins(0, topSafe + 6, 8, 0);
        root.addView(genericRightCard, grcLp);

        pageDrawerContainer = new LinearLayout(this);
        pageDrawerContainer.setOrientation(LinearLayout.VERTICAL);
        pageDrawerContainer.setBackground(makePanelBg("#F013141B", "#2E313E", 10f));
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
        gRow1.addView(makeSlider("ZOOM", 100, 25, 10, 0.5f, 2.5f, "x", geomSliders, 0, false));
        gRow1.addView(makeSlider("ROT", 100, 50, 22, -3.14f, 3.14f, "r", geomSliders, 1, false));
        gRow1.addView(makeSlider("TILT-X", 100, 50, 11, -0.6f, 0.6f, "", geomSliders, 2, false));
        fx3dPanel.addView(gRow1);
        LinearLayout gRow2 = new LinearLayout(this);
        gRow2.setOrientation(LinearLayout.HORIZONTAL);
        gRow2.addView(makeSlider("PAN-X", 100, 50, 20, -0.5f, 0.5f, "", geomSliders, 3, false));
        gRow2.addView(makeSlider("PAN-Y", 100, 50, 21, -0.5f, 0.5f, "", geomSliders, 4, false));
        gRow2.addView(makeSlider("TILT-Y", 100, 50, 19, -0.6f, 0.6f, "", geomSliders, 5, false));
        fx3dPanel.addView(gRow2);
        pagePanels[3] = fx3dPanel;
        pageDrawerContainer.addView(fx3dPanel);

        // Page 4: AUDIO MIXER
        LinearLayout audioPanel = new LinearLayout(this);
        audioPanel.setOrientation(LinearLayout.VERTICAL);
        LinearLayout aRow = new LinearLayout(this);
        aRow.setOrientation(LinearLayout.HORIZONTAL);
        aRow.setGravity(Gravity.CENTER_VERTICAL);
        aRow.addView(makeBtn("MUTE / UNMUTE", "#CC185640", v -> Toast.makeText(this, nativeEditorAction(28, -1f), Toast.LENGTH_SHORT).show()));
        aRow.addView(makeSlider("MASTER GAIN", 100, 50, 28, 0.0f, 2.0f, "x", null, -1, false));
        audioPanel.addView(aRow);
        audioInfoView = new TextView(this);
        audioInfoView.setTextColor(Color.parseColor("#B0DEC8"));
        audioInfoView.setTypeface(Typeface.MONOSPACE);
        audioInfoView.setTextSize(8.6f);
        audioInfoView.setPadding(6, 10, 6, 4);
        audioPanel.addView(audioInfoView);
        pagePanels[4] = audioPanel;
        pageDrawerContainer.addView(audioPanel);

        // Page 5: DELIVER & DIAGNOSTICS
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
                FrameLayout.LayoutParams.MATCH_PARENT, Math.round(H * 0.395f), Gravity.BOTTOM);
        drawerLp.setMargins(10, 0, 10, bottomNavH + 2);
        root.addView(pageDrawerContainer, drawerLp);

        // === 5. Bottom 6-Page Navigation Bar ===
        LinearLayout pageBar = new LinearLayout(this);
        pageBar.setOrientation(LinearLayout.HORIZONTAL);
        pageBar.setGravity(Gravity.CENTER);
        pageBar.setBackgroundColor(Color.parseColor("#F50C0D12"));
        pageBar.setPadding(8, 4, 8, 4);
        String[] pageNames = {"MEDIA", "EDIT", "COLOR", "3D/FX", "AUDIO", "DELIVER"};
        for (int i = 0; i < 6; i++) {
            final int pidx = i;
            Button pb = makeBtn(pageNames[i], "#CC181920", v -> switchPage(pidx));
            LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            blp.setMargins(4, 0, 4, 0);
            pb.setLayoutParams(blp);
            pageButtons[i] = pb;
            pageBar.addView(pb);
        }
        root.addView(pageBar, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM));

        // === 6. Compact Non-Overlapping HUD ===
        hudView = new TextView(this);
        hudView.setTextColor(Color.parseColor("#7CFFB2"));
        hudView.setBackground(makePanelBg("#EE090B0E", "#2A4A38", 10f));
        hudView.setTypeface(Typeface.MONOSPACE);
        hudView.setTextSize(6.6f);
        hudView.setPadding(8, 6, 8, 6);
        hudView.setVisibility(View.GONE);
        FrameLayout.LayoutParams hudLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.275f), FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.TOP | Gravity.START);
        hudLp.setMargins(8, topSafe + 4, 0, 0);
        root.addView(hudView, hudLp);

        // === 7. Toggleable Kernel v8 KTrace Console & Interactive Shell ===
        klogPanel = new LinearLayout(this);
        klogPanel.setOrientation(LinearLayout.VERTICAL);
        klogPanel.setBackground(makePanelBg("#F4090A0E", "#3A2824", 12f));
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
            if (cm != null && txt != null) cm.setPrimaryClip(ClipData.newPlainText("MagmaView", txt));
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

        LinearLayout kShellBar = new LinearLayout(this);
        kShellBar.setOrientation(LinearLayout.HORIZONTAL);
        kShellBar.setGravity(Gravity.CENTER_VERTICAL);
        kShellBar.setPadding(0, 6, 0, 4);

        final EditText cmdInput = new EditText(this);
        cmdInput.setHint("kshell> top | frames | spikes | proxy | audio | ls | rmtmp | rmall");
        cmdInput.setHintTextColor(Color.parseColor("#777078"));
        cmdInput.setTextColor(Color.parseColor("#7CFFB2"));
        cmdInput.setTypeface(Typeface.MONOSPACE);
        cmdInput.setTextSize(8.0f);
        cmdInput.setSingleLine(true);
        cmdInput.setBackground(makePanelBg("#DD14151E", "#333648", 8f));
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
        consoleView.setTextSize(8.0f);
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
