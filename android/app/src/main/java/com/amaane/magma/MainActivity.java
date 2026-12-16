package com.amaane.magma;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.ClipDrawable;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.LayerDrawable;
import android.media.MediaCodecInfo;
import android.media.MediaCodecList;
import android.media.MediaScannerConnection;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.Looper;
import android.os.ParcelFileDescriptor;
import android.provider.MediaStore;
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
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.OutputStream;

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
    public static native String nativeStartExport(int srcVidFd, int srcAudFd, int outFd, int codecHevc, int shortSide, int targetFps, int bitrateMbps, int includeAudio, int vfiModel);
    public static native void nativeSetRifeModelsDir(String modelsDir);
    public static native String nativeProbeRifeEngine();
    public static native void nativeCancelExport();
    public static native String nativeGetExportStatus();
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

    private Uri lastImportedUri = null;
    private String lastImportedName = "magma_clip.mp4";
    private File activeExportTmp = null;
    private String activeExportName = "";
    private volatile String lastPublishedMsg = "";
    private SurfaceView mainSurfaceView;
    private int lastDisplayRot = -1;
    private float lastAudioGain = 1.0f;
    private final java.util.concurrent.ConcurrentHashMap<String, Uri> publicLogUris = new java.util.concurrent.ConcurrentHashMap<>();
    private final java.util.concurrent.ConcurrentHashMap<String, Long> mirroredLogSizes = new java.util.concurrent.ConcurrentHashMap<>();
    private final java.util.concurrent.atomic.AtomicBoolean logSyncBusy = new java.util.concurrent.atomic.AtomicBoolean(false);
    private volatile boolean publicLogsCleaned = false;
    private long lastLogSyncMs = 0L;
    private long lastAutoDumpSeq = -1L;

    // Export Settings (Deliver Page)
    private boolean expHevc = false;
    private int expShortSide = 1080;
    private int expFps = 60;
    private int expBitrateMbps = 24;
    private boolean expIncludeAudio = true;
    private int expVfiModel = 0; // 0=LITE (rife-v4.25-lite), 1=MAX (rife-v4.25-heavy)
    private volatile boolean rifeModelsReady = false;

    private TextView statusBarView, hudView, consoleView;
    private TextView editBinText, editInspectorText, editTimecodeView;
    private TextView mediaBinText, mediaMetaText;
    private TextView fx3dInspectorText;
    private TextView audioBusText, audioInfoView;
    private TextView deliverConfigText, deliverQueueText, deliverProbeText, deliverSpecCard;
    private ProgressBar exportProgressBar;
    private final java.util.ArrayList<Button> delivCodecBtns = new java.util.ArrayList<>();
    private final java.util.ArrayList<Button> delivResBtns = new java.util.ArrayList<>();
    private final java.util.ArrayList<Button> delivFpsBtns = new java.util.ArrayList<>();
    private final java.util.ArrayList<Button> delivBitBtns = new java.util.ArrayList<>();
    private final java.util.ArrayList<Button> delivVfiBtns = new java.util.ArrayList<>();

    private final TextView[] rulerTicks = new TextView[7];
    private ScrollView consoleScroll;
    private LinearLayout klogPanel;

    private final FrameLayout[] pageGroups = new FrameLayout[6];
    private final Button[] pageButtons = new Button[6];
    private final StudioWidgets.ColorWheelView[] colorWheels = new StudioWidgets.ColorWheelView[4];
    private StudioWidgets.CurveScopeView curveScopeView;
    private StudioWidgets.RgbParadeView rgbParadeView;
    private StudioWidgets.NodeGraphView nodeGraphView;
    private StudioWidgets.AudioMeterView editVuMeter;
    private StudioWidgets.AudioMeterView fairlightVuL;
    private StudioWidgets.AudioMeterView fairlightVuM;
    private StudioWidgets.FairlightEqView fairlightEqView;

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

    private String lastStatusText = "", lastRulerText = "", lastSideText = "", lastMediaText = "", lastScopeText = "";

    private int getCurrentDisplayRotation() {
        try {
            if (Build.VERSION.SDK_INT >= 30 && getDisplay() != null) {
                return getDisplay().getRotation();
            }
            return getWindowManager().getDefaultDisplay().getRotation();
        } catch (Throwable ignored) {
            return 0;
        }
    }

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
                    float lvl = 0f;
                    try { lvl = Float.parseFloat(p[3]); } catch (Throwable ignored) {}
                    if (activePage == 1) {
                        editBinText.setText(p[0]);
                        editInspectorText.setText(p[1]);
                        editTimecodeView.setText(p[2]);
                        editVuMeter.setLevel(lvl);
                    } else if (activePage == 0) {
                        mediaMetaText.setText(p[1]);
                    } else if (activePage == 3) {
                        fx3dInspectorText.setText(p[1]);
                    } else if (activePage == 4) {
                        audioBusText.setText(p[1]);
                        fairlightVuL.setLevel(lvl);
                        fairlightVuM.setLevel(lvl);
                    }
                }
            }

            if (activePage == 1) {
                String r = nativeEditorAction(26, 0f);
                if (!r.equals(lastRulerText)) {
                    lastRulerText = r;
                    String[] parts = r.split("\\|");
                    for (int i = 0; i < 7 && i < parts.length; i++) rulerTicks[i].setText(parts[i]);
                }
            } else if (activePage == 2) {
                updateColorScopesFromEngine();
            } else if (activePage == 0 || activePage == 4) {
                String m = nativeEditorAction(27, 0f);
                if (!m.equals(lastMediaText)) {
                    lastMediaText = m;
                    if (activePage == 0) mediaBinText.setText(m);
                    else audioInfoView.setText(m);
                }
            } else if (activePage == 5) {
                updateExportUi();
            }

            if (activePage != 5 && activeExportTmp != null) {
                updateExportUi();
            }

            // Mirror <180KB split session logs to public Download/MagmaLogs/ every ~2.5s (paused during active export)
            long nowMs = System.currentTimeMillis();
            if (publicLogsCleaned && activeExportTmp == null && nowMs - lastLogSyncMs >= 2500L) {
                lastLogSyncMs = nowMs;
                syncSessionLogsToDownloadsAsync(false);
            }

            if (hudOpen) hudView.setText(nativeGetFpsHud());
            if (klogOpen && !shellMode) {
                long seq = nativeGetKernelSeq();
                if (seq != lastRenderedSeq) {
                    lastRenderedSeq = seq;
                    consoleView.setText(nativeGetKernelConsole(filterLevel));
                    consoleScroll.post(() -> consoleScroll.fullScroll(View.FOCUS_DOWN));
                }
            }
            boolean playing = "1".equals(nativeEditorAction(30, 0f));
            long nextDelay = (activeExportTmp != null && !hudOpen && !klogOpen)
                    ? 1000L
                    : ((playing && !hudOpen && !klogOpen && activePage != 1 && activePage != 5) ? 750L : 280L);
            handler.postDelayed(this, nextDelay);
        }
    };

    private void extractRifeModelsAsync() {
        final File root = new File(getFilesDir(), "rife_models");
        nativeSetRifeModelsDir(root.getAbsolutePath());
        new Thread(() -> {
            try {
                String[][] models = new String[][]{
                        {"rife-v4.25-lite", "10000000"},
                        {"rife-v4.25-heavy", "40000000"}
                };
                byte[] buf = new byte[256 * 1024];
                for (String[] spec : models) {
                    String mName = spec[0];
                    long minBin = Long.parseLong(spec[1]);
                    File mDir = new File(root, mName);
                    mDir.mkdirs();
                    String[] files = new String[]{"flownet.param", "flownet.bin"};
                    for (String fn : files) {
                        File dst = new File(mDir, fn);
                        long minSz = fn.endsWith(".bin") ? minBin : 10000L;
                        if (dst.isFile() && dst.length() >= minSz) {
                            continue;
                        }
                        File tmp = new File(mDir, fn + ".tmp");
                        try (java.io.InputStream in = getAssets().open(mName + "/" + fn);
                             FileOutputStream out = new FileOutputStream(tmp)) {
                            int n;
                            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                            out.flush();
                        }
                        if (dst.exists()) dst.delete();
                        tmp.renameTo(dst);
                    }
                }
                rifeModelsReady = true;
                nativeProbeRifeEngine();
            } catch (Throwable e) {
                nativeExecKernelCmd("uilog RIFE_EXTRACT_ERR: " + e.toString());
            }
        }, "magma-rife-ext").start();
    }

    private Uri findExistingPublicLogUri(String displayName) {
        if (Build.VERSION.SDK_INT < 29) return null;
        String[] proj = new String[]{MediaStore.MediaColumns._ID};
        String sel = MediaStore.MediaColumns.DISPLAY_NAME + "=? AND " + MediaStore.MediaColumns.RELATIVE_PATH + " LIKE ?";
        String[] args = new String[]{displayName, "%MagmaLogs%"};
        try (Cursor c = getContentResolver().query(MediaStore.Downloads.EXTERNAL_CONTENT_URI, proj, sel, args, null)) {
            if (c != null && c.moveToFirst()) {
                long id = c.getLong(0);
                return android.content.ContentUris.withAppendedId(MediaStore.Downloads.EXTERNAL_CONTENT_URI, id);
            }
        } catch (Throwable ignored) {}
        return null;
    }

    private void cleanPublicMagmaLogsAsync() {
        new Thread(() -> {
            int delOk = 0;
            int delFail = 0;
            try {
                if (Build.VERSION.SDK_INT >= 29) {
                    Uri[] roots = new Uri[]{
                            MediaStore.Downloads.EXTERNAL_CONTENT_URI,
                            MediaStore.Files.getContentUri("external")
                    };
                    String[] proj = new String[]{MediaStore.MediaColumns._ID, MediaStore.MediaColumns.DISPLAY_NAME};
                    String sel = "(" + MediaStore.MediaColumns.RELATIVE_PATH + " LIKE ?) OR ("
                            + MediaStore.MediaColumns.RELATIVE_PATH + " LIKE ? AND " + MediaStore.MediaColumns.DISPLAY_NAME + " LIKE ?)";
                    String[] args = new String[]{"%MagmaLogs%", "%Download%", "magma_%"};
                    for (Uri rootUri : roots) {
                        try (Cursor c = getContentResolver().query(rootUri, proj, sel, args, null)) {
                            if (c != null) {
                                while (c.moveToNext()) {
                                    long id = c.getLong(0);
                                    try {
                                        int rows = getContentResolver().delete(
                                                android.content.ContentUris.withAppendedId(rootUri, id),
                                                null,
                                                null
                                        );
                                        if (rows > 0) delOk += rows;
                                        else delFail++;
                                    } catch (Throwable ignored) {
                                        delFail++;
                                    }
                                }
                            }
                        } catch (Throwable ignored) {}
                    }
                } else {
                    File d = new File(getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS), "MagmaLogs");
                    File[] old = d.listFiles();
                    if (old != null) for (File f : old) { if (f.delete()) delOk++; else delFail++; }
                }
                publicLogUris.clear();
                mirroredLogSizes.clear();
                lastAutoDumpSeq = -1L;
                nativeExecKernelCmd("uilog LOGCLEAN: deleted=" + delOk + " blocked=" + delFail);
            } catch (Throwable ignored) {
            } finally {
                publicLogsCleaned = true;
            }
        }, "magma-lcln").start();
    }

    private void syncSessionLogsToDownloadsAsync(final boolean showToast) {
        if (!logSyncBusy.compareAndSet(false, true)) return;
        new Thread(() -> {
            int synced = 0;
            try {
                long curSeq = nativeGetKernelSeq();
                if (showToast || curSeq != lastAutoDumpSeq) {
                    lastAutoDumpSeq = curSeq;
                    nativeDumpDiagnostics(getCacheDir().getAbsolutePath());
                }
                File logDir = new File(new File(getCacheDir(), "magma_tmp"), "session_logs");
                File[] files = logDir.listFiles();
                if (files != null) {
                    for (File src : files) {
                        if (!src.isFile()) continue;
                        String name = src.getName();
                        long len = src.length();
                        if (len <= 0) continue;
                        Long prev = mirroredLogSizes.get(name);
                        if (!showToast && prev != null && prev == len) continue;

                        if (Build.VERSION.SDK_INT >= 29) {
                            Uri uri = publicLogUris.get(name);
                            if (uri == null) {
                                uri = findExistingPublicLogUri(name);
                                if (uri == null) {
                                    ContentValues cv = new ContentValues();
                                    cv.put(MediaStore.MediaColumns.DISPLAY_NAME, name);
                                    cv.put(MediaStore.MediaColumns.MIME_TYPE, "text/plain");
                                    cv.put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/MagmaLogs");
                                    uri = getContentResolver().insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv);
                                }
                                if (uri != null) publicLogUris.put(name, uri);
                            }
                            if (uri != null) {
                                boolean wrote = false;
                                try (FileInputStream in = new FileInputStream(src);
                                     OutputStream out = getContentResolver().openOutputStream(uri, "rwt")) {
                                    if (out != null) {
                                        byte[] buf = new byte[32 * 1024];
                                        int n;
                                        while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                                        out.flush();
                                        mirroredLogSizes.put(name, len);
                                        synced++;
                                        wrote = true;
                                    }
                                } catch (Throwable ignored) {}
                                if (!wrote) {
                                    try { getContentResolver().delete(uri, null, null); } catch (Throwable ignored) {}
                                    publicLogUris.remove(name);
                                }
                            }
                        } else {
                            File dstDir = new File(getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS), "MagmaLogs");
                            dstDir.mkdirs();
                            File dst = new File(dstDir, name);
                            try (FileInputStream in = new FileInputStream(src);
                                 FileOutputStream out = new FileOutputStream(dst)) {
                                byte[] buf = new byte[32 * 1024];
                                int n;
                                while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                            }
                            mirroredLogSizes.put(name, len);
                            synced++;
                        }
                    }
                }
            } catch (Throwable ignored) {
            } finally {
                logSyncBusy.set(false);
            }
            if (showToast) {
                final int cnt = synced;
                runOnUiThread(() -> Toast.makeText(
                        this,
                        "Logs ready (" + cnt + " files, <200KB each) -> Download/MagmaLogs/",
                        Toast.LENGTH_LONG
                ).show());
            }
        }, "magma-lsync").start();
    }

    private void syncGeomSliders(float zoom, float rot, float tx, float px, float py, float ty) {
        if (geomSliders[0] != null) geomSliders[0].bar.setProgress(Math.round(((zoom - 0.5f) / 2.0f) * 100f));
        if (geomSliders[1] != null) geomSliders[1].bar.setProgress(Math.round(((rot + 3.14f) / 6.28f) * 100f));
        if (geomSliders[2] != null) geomSliders[2].bar.setProgress(Math.round(((tx + 0.6f) / 1.2f) * 100f));
        if (geomSliders[3] != null) geomSliders[3].bar.setProgress(Math.round(((px + 0.5f) / 1.0f) * 100f));
        if (geomSliders[4] != null) geomSliders[4].bar.setProgress(Math.round(((py + 0.5f) / 1.0f) * 100f));
        if (geomSliders[5] != null) geomSliders[5].bar.setProgress(Math.round(((ty + 0.6f) / 1.2f) * 100f));
    }

    private void publishToGalleryAsync(final File srcTmp, final String displayName) {
        new Thread(() -> {
            String savedLoc = null;
            try {
                if (Build.VERSION.SDK_INT >= 29) {
                    ContentValues cv = new ContentValues();
                    cv.put(MediaStore.MediaColumns.DISPLAY_NAME, displayName);
                    cv.put(MediaStore.MediaColumns.MIME_TYPE, "video/mp4");
                    cv.put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/Magma");
                    cv.put(MediaStore.MediaColumns.IS_PENDING, 1);
                    Uri uri = getContentResolver().insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, cv);
                    if (uri != null) {
                        try (FileInputStream in = new FileInputStream(srcTmp);
                             OutputStream out = getContentResolver().openOutputStream(uri)) {
                            if (out != null) {
                                byte[] buf = new byte[128 * 1024];
                                int n;
                                while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                                out.flush();
                            }
                        }
                        ContentValues doneCv = new ContentValues();
                        doneCv.put(MediaStore.MediaColumns.IS_PENDING, 0);
                        getContentResolver().update(uri, doneCv, null, null);
                        savedLoc = "SAVED: Gallery -> Movies/Magma/" + displayName;
                    }
                } else {
                    File dir = new File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES), "Magma");
                    dir.mkdirs();
                    File dst = new File(dir, displayName);
                    try (FileInputStream in = new FileInputStream(srcTmp);
                         FileOutputStream out = new FileOutputStream(dst)) {
                        byte[] buf = new byte[128 * 1024];
                        int n;
                        while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                    }
                    MediaScannerConnection.scanFile(this, new String[]{dst.getAbsolutePath()}, new String[]{"video/mp4"}, null);
                    savedLoc = "SAVED: Gallery -> " + dst.getAbsolutePath();
                }
            } catch (Throwable e) {
                savedLoc = "Gallery save err: " + e.getMessage();
            } finally {
                srcTmp.delete();
            }
            final String msg = savedLoc != null ? savedLoc : "Export save failed";
            lastPublishedMsg = msg;
            nativeExecKernelCmd("uilog GALLERY_PUB: " + msg);
            runOnUiThread(() -> {
                Toast.makeText(this, msg, Toast.LENGTH_LONG).show();
                updateExportUi();
            });
        }, "magma-pub").start();
    }

    private void updateExportUi() {
        String raw = nativeGetExportStatus();
        String[] f = raw.split("\\|", 8);
        if (f.length >= 8) {
            int state = 0, pct = 0;
            try { state = Integer.parseInt(f[0]); pct = Integer.parseInt(f[1]); } catch (Throwable ignored) {}
            exportProgressBar.setProgress(pct);
            String stLbl = state == 1 ? "RENDERING" : (state == 2 ? "COMPLETE" : (state == 3 ? "HW-LIMIT/ERR" : (state == 4 ? "CANCELLED" : "IDLE")));
            String pubLine = (state == 2 && !lastPublishedMsg.isEmpty()) ? ("\n" + lastPublishedMsg) : "";
            deliverQueueText.setText("QUEUE [" + stLbl + "] " + pct + "%\n" + f[7]
                    + "\nFrames: " + f[2] + "/" + f[3] + " | Speed: " + f[4] + " fps | Elapsed: " + f[5] + "s | Size: " + f[6] + " MB"
                    + pubLine);

            if (activeExportTmp != null) {
                if (state == 2) {
                    File doneFile = activeExportTmp;
                    String pubName = activeExportName;
                    activeExportTmp = null;
                    if (doneFile.exists() && doneFile.length() > 1024) {
                        publishToGalleryAsync(doneFile, pubName);
                    } else {
                        doneFile.delete();
                    }
                } else if (state == 3 || state == 4) {
                    activeExportTmp.delete();
                    activeExportTmp = null;
                }
            }
        }
    }

    private void highlightGroup(java.util.ArrayList<Button> list, int activeIdx) {
        for (int i = 0; i < list.size(); i++) {
            boolean on = (i == activeIdx);
            list.get(i).setBackground(makePanelBg(
                    on ? "#E6D9581A" : "#CC222632",
                    on ? "#FFAA66" : "#383A46",
                    7f));
        }
    }

    private void refreshDeliverConfigLabel() {
        String resLbl = expShortSide == 4320 ? "8K (4320p)"
                : (expShortSide == 2160 ? "4K (2160p)"
                : (expShortSide == 1440 ? "2K (1440p)" : expShortSide + "p"));
        String vfiLbl = (expVfiModel == 1) ? "MAX (4.25-Heavy)" : "LITE (4.25-Lite)";
        deliverConfigText.setText(String.format(
                "TARGET: %s | %s | %d FPS | %d Mbps | VFI: %s | Audio: %s",
                expHevc ? "H.265 (HEVC)" : "H.264 (AVC)",
                resLbl, expFps, expBitrateMbps, vfiLbl, expIncludeAudio ? "ON" : "MUTE"
        ));
        highlightGroup(delivCodecBtns, expHevc ? 1 : 0);
        int rIdx = expShortSide == 720 ? 0 : (expShortSide == 1080 ? 1 : (expShortSide == 1440 ? 2 : (expShortSide == 2160 ? 3 : 4)));
        highlightGroup(delivResBtns, rIdx);
        int fIdx = expFps == 24 ? 0 : (expFps == 30 ? 1 : (expFps == 60 ? 2 : (expFps == 90 ? 3 : 4)));
        highlightGroup(delivFpsBtns, fIdx);
        int bIdx = expBitrateMbps == 24 ? 0 : (expBitrateMbps == 50 ? 1 : (expBitrateMbps == 100 ? 2 : (expBitrateMbps == 200 ? 3 : -1)));
        highlightGroup(delivBitBtns, bIdx);
        highlightGroup(delivVfiBtns, expVfiModel);

        if (deliverSpecCard != null) {
            boolean isSwPath = expShortSide > 1080;
            int maxPlayMbps = isSwPath
                    ? (expFps > 60 ? 200 : 120)
                    : (expFps > 60 ? (expHevc ? 100 : 120) : 100);
            int effMbps = Math.max(8, Math.min(expBitrateMbps, maxPlayMbps));
            String optFlow = (expVfiModel == 1)
                    ? "RIFE v4.25-HEAVY [MAX · 320x576 1x-Pair Flow -> Native 1080p/4K GPU Warp]"
                    : "RIFE v4.25-LITE  [LITE · 256x384 1x-Pair Flow -> Native 1080p/4K GPU Warp]";
            String capNote = isSwPath
                    ? "SW Codec2 (>1080p) | Bitrate: " + expBitrateMbps + "M req -> " + effMbps + "M active | 1.0s GOP"
                    : "HW Venus VPU | Bitrate: " + expBitrateMbps + "M req -> " + effMbps + "M active | 1.0s GOP | BT.709";
            deliverSpecCard.setText(
                    "PIPELINE : 2-Slot Async GPU MRT + Timeline Black-Gap Engine -> Exact-PTS MP4\n"
                  + "MOTION   : " + optFlow + "\n"
                  + "SILICON  : " + capNote + "\n"
                  + "OUTPUT   : Gallery -> Movies/Magma/ | Master: " + lastImportedName
            );
        }
    }

    private String probeDeviceEncoders() {
        StringBuilder sb = new StringBuilder("HW + SW ENCODER CAPS:\n");
        String[] mimes = {"video/avc", "video/hevc", "video/x-vnd.on2.vp9", "video/av01"};
        String[] tags = {"H.264", "H.265", "VP9", "AV1"};
        try {
            MediaCodecList mcl = new MediaCodecList(MediaCodecList.REGULAR_CODECS);
            MediaCodecInfo[] infos = mcl.getCodecInfos();
            for (int m = 0; m < mimes.length; m++) {
                String hwLine = null, swLine = null;
                for (MediaCodecInfo info : infos) {
                    if (!info.isEncoder()) continue;
                    String nm = info.getName().toLowerCase();
                    boolean isSw = nm.startsWith("c2.android.") || nm.startsWith("omx.google.");
                    for (String t : info.getSupportedTypes()) {
                        if (t.equalsIgnoreCase(mimes[m])) {
                            MediaCodecInfo.VideoCapabilities vc = info.getCapabilitiesForType(t).getVideoCapabilities();
                            if (vc != null) {
                                String line = String.format("%s %s: %dx%d %dfps %dM",
                                        tags[m], isSw ? "SW" : "HW",
                                        vc.getSupportedWidths().getUpper(),
                                        vc.getSupportedHeights().getUpper(),
                                        vc.getSupportedFrameRates().getUpper(),
                                        vc.getBitrateRange().getUpper() / 1_000_000);
                                if (!isSw && hwLine == null) hwLine = line;
                                if (isSw && swLine == null) swLine = line;
                            }
                        }
                    }
                }
                if (hwLine != null) sb.append(" ").append(hwLine).append("\n");
                if (swLine != null) sb.append(" ").append(swLine).append("\n");
            }
        } catch (Throwable e) {
            sb.append(" Probe err: ").append(e.getMessage());
        }
        return sb.toString();
    }

    private void updateColorScopesFromEngine() {
        String s = nativeEditorAction(50, 0f);
        if (s.equals(lastScopeText)) return;
        lastScopeText = s;
        String[] f = s.split("\\|");
        if (f.length < 20) return;
        try {
            float exp = Float.parseFloat(f[0]), con = Float.parseFloat(f[1]), sat = Float.parseFloat(f[2]);
            float temp = Float.parseFloat(f[3]), cas = Float.parseFloat(f[4]);
            int lutId = Integer.parseInt(f[5]);
            float liftY = Float.parseFloat(f[6]), gamY = Float.parseFloat(f[7]), gainY = Float.parseFloat(f[8]), offY = Float.parseFloat(f[9]);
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
        b.setTextSize(7.8f);
        b.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        b.setTextColor(Color.parseColor("#F2EAE4"));
        b.setBackground(makePanelBg(bgHex, "#383A46", 7f));
        b.setPadding(9, 4, 9, 4);
        b.setMinHeight(0);
        b.setMinimumHeight(0);
        b.setMinWidth(0);
        b.setMinimumWidth(0);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.setMargins(4, 0, 0, 0);
        b.setLayoutParams(lp);
        b.setOnClickListener(onClick);
        return b;
    }

    private Button makeFlexBtn(String label, String bgHex, View.OnClickListener onClick) {
        Button b = makeBtn(label, bgHex, onClick);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        lp.setMargins(2, 2, 2, 2);
        b.setLayoutParams(lp);
        return b;
    }

    private Button makeToolBtn(String label, String bgHex, View.OnClickListener onClick) {
        Button b = makeBtn(label, bgHex, onClick);
        b.setTextSize(7.4f);
        b.setPadding(3, 5, 3, 5);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f);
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
        LayerDrawable ld = new LayerDrawable(new Drawable[]{bg, new ClipDrawable(prog, Gravity.START, ClipDrawable.HORIZONTAL)});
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
                    if (actionId == 28) { lastAudioGain = val; if (fairlightEqView != null) fairlightEqView.setGain(val, false); }
                }
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) {}
            @Override public void onStopTrackingTouch(SeekBar seekBar) {}
        });
        if (store != null && slotIdx >= 0 && slotIdx < store.length) store[slotIdx] = new SliderBinding(sb, defVal);
        box.addView(tv);
        box.addView(sb);
        return box;
    }

    private void resetSliders(SliderBinding[] arr) {
        for (SliderBinding s : arr) if (s != null) s.bar.setProgress(s.defVal);
    }

    private void openVideoPicker() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("video/*");
        startActivityForResult(i, REQ_IMPORT_VIDEO);
    }

    private void launchDirectExport() {
        if (lastImportedUri == null) {
            Toast.makeText(this, "Import a video first (+IMP) before exporting!", Toast.LENGTH_SHORT).show();
            return;
        }
        if (activeExportTmp != null) {
            Toast.makeText(this, "Export already running!", Toast.LENGTH_SHORT).show();
            return;
        }
        // Direct one-tap export -> temp file -> auto-publishes to Gallery/Movies/Magma (NO picker, NO 0-byte files!)
        lastPublishedMsg = "";
        File tmpDir = new File(getCacheDir(), "magma_tmp");
        tmpDir.mkdirs();
        if (expFps > 30 && !rifeModelsReady) {
            Toast.makeText(this, "Preparing RIFE models (first launch)... wait 2s", Toast.LENGTH_SHORT).show();
            return;
        }
        String codecTag = expHevc ? "HEVC" : "H264";
        String vfiTag = (expVfiModel == 1) ? "MAX" : "LITE";
        activeExportName = "Magma_" + expShortSide + "p" + expFps + "_" + vfiTag + "_" + codecTag + "_" + (System.currentTimeMillis() / 1000L) + ".mp4";
        File outTmp = new File(tmpDir, "export_active.mp4");
        if (outTmp.exists()) outTmp.delete();

        try (ParcelFileDescriptor pSrcV = getContentResolver().openFileDescriptor(lastImportedUri, "r");
             ParcelFileDescriptor pSrcA = getContentResolver().openFileDescriptor(lastImportedUri, "r");
             ParcelFileDescriptor pOut = ParcelFileDescriptor.open(outTmp,
                     ParcelFileDescriptor.MODE_CREATE | ParcelFileDescriptor.MODE_TRUNCATE | ParcelFileDescriptor.MODE_READ_WRITE)) {
            if (pSrcV != null && pOut != null) {
                String msg = nativeStartExport(
                        pSrcV.getFd(),
                        pSrcA != null ? pSrcA.getFd() : -1,
                        pOut.getFd(),
                        expHevc ? 1 : 0,
                        expShortSide,
                        expFps,
                        expBitrateMbps,
                        expIncludeAudio ? 1 : 0,
                        expVfiModel);
                if (msg != null && msg.startsWith("Export error:")) {
                    outTmp.delete();
                    activeExportTmp = null;
                } else {
                    activeExportTmp = outTmp;
                }
                Toast.makeText(this, msg, Toast.LENGTH_SHORT).show();
                updateExportUi();
            } else {
                outTmp.delete();
            }
        } catch (Throwable e) {
            outTmp.delete();
            activeExportTmp = null;
            Toast.makeText(this, "Export launch error: " + e.getMessage(), Toast.LENGTH_SHORT).show();
        }
    }

    private void switchPage(int pageIdx) {
        activePage = pageIdx;
        lastMediaText = "";
        lastSideText = "";
        lastScopeText = "";
        nativeEditorAction(5, (float) pageIdx);
        for (int i = 0; i < 6; i++) {
            if (pageGroups[i] != null) pageGroups[i].setVisibility(i == pageIdx ? View.VISIBLE : View.GONE);
            if (pageButtons[i] != null) {
                pageButtons[i].setBackground(makePanelBg(
                        i == pageIdx ? "#E6D9581A" : "#CC181920",
                        i == pageIdx ? "#FF9C52" : "#2D303C",
                        8f));
            }
        }
        if (pageIdx == 2) updateColorScopesFromEngine();
        if (pageIdx == 5) updateExportUi();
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

    private TextView makeHdr(String title, String hexCol) {
        TextView tv = new TextView(this);
        tv.setText(title);
        tv.setTextColor(Color.parseColor(hexCol));
        tv.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        tv.setTextSize(8.0f);
        return tv;
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        try { getWindow().setSustainedPerformanceMode(true); } catch (Throwable ignored) {}

        DisplayMetrics dm = getResources().getDisplayMetrics();
        int H = Math.min(dm.widthPixels, dm.heightPixels);
        int W = Math.max(dm.widthPixels, dm.heightPixels);
        int topSafe = Math.max(42, Math.round(H * 0.068f));
        int bottomNavH = Math.max(48, Math.round(H * 0.078f));
        int sideW = Math.round(W * 0.212f);
        int sideH = Math.round(H * 0.428f);
        int botDockH = Math.round(H * 0.405f);

        final Thread.UncaughtExceptionHandler prevUeh = Thread.getDefaultUncaughtExceptionHandler();
        Thread.setDefaultUncaughtExceptionHandler((t, e) -> {
            try {
                nativeExecKernelCmd("uilog JAVA_CRASH[" + t.getName() + "]: " + e.toString());
            } catch (Throwable ignored) {}
            if (prevUeh != null) prevUeh.uncaughtException(t, e);
        });
        String bootStatus = nativeInitEngine(getCacheDir().getAbsolutePath());
        extractRifeModelsAsync();
        cleanPublicMagmaLogsAsync();

        FrameLayout root = new FrameLayout(this);
        SurfaceView surfaceView = new SurfaceView(this);
        mainSurfaceView = surfaceView;
        surfaceView.getHolder().addCallback(this);
        surfaceView.setOnTouchListener((v, ev) -> {
            int cnt = ev.getPointerCount();
            nativeOnTouch(ev.getActionMasked(), ev.getX(0), ev.getY(0),
                    cnt > 1 ? ev.getX(1) : 0f, cnt > 1 ? ev.getY(1) : 0f, cnt);
            return true;
        });
        root.addView(surfaceView);

        // === Global Slim Studio Top Bar ===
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
        topBar.addView(makeBtn("-1F", "#CC1B1D26", v -> nativeEditorAction(14, -0.0167f)));
        topBar.addView(makeBtn("PLAY", "#CC1D4E34", v -> nativeEditorAction(1, 0f)));
        topBar.addView(makeBtn("+1F", "#CC1B1D26", v -> nativeEditorAction(14, 0.0167f)));
        topBar.addView(makeBtn("HUD", "#CC173640", v -> {
            hudOpen = !hudOpen;
            hudView.setVisibility(hudOpen ? View.VISIBLE : View.GONE);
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

        // === PAGE 0: DAVINCI MEDIA STORAGE STUDIO ===
        FrameLayout mediaPage = new FrameLayout(this);
        LinearLayout mLeft = new LinearLayout(this);
        mLeft.setOrientation(LinearLayout.VERTICAL);
        mLeft.setBackground(makePanelBg("#EC14151B", "#2D303C", 6f));
        mLeft.setPadding(8, 6, 8, 6);
        mLeft.addView(makeHdr("MEDIA STORAGE", "#E89B2D"));
        mLeft.addView(makeToolBtn("+IMPORT MP4/MOV", "#DDB83B12", v -> openVideoPicker()));
        mLeft.addView(makeToolBtn("OPEN IN EDIT", "#CC1E4E34", v -> switchPage(1)));
        mLeft.addView(makeToolBtn("OPEN IN COLOR", "#CC2D223C", v -> switchPage(2)));
        mLeft.addView(makeToolBtn("EXPORT / DELIVER", "#CC223A52", v -> switchPage(5)));
        mLeft.addView(makeToolBtn("PURGE PROXY CACHE", "#CC5A1C1C", v -> {
            String res = nativeExecKernelCmd("rmall");
            Toast.makeText(this, res, Toast.LENGTH_SHORT).show();
        }));
        FrameLayout.LayoutParams mlLp = new FrameLayout.LayoutParams(sideW, sideH, Gravity.TOP | Gravity.START);
        mlLp.setMargins(Math.round(W * 0.005f), topSafe + 4, 0, 0);
        mediaPage.addView(mLeft, mlLp);

        LinearLayout mRight = new LinearLayout(this);
        mRight.setOrientation(LinearLayout.VERTICAL);
        mRight.setBackground(makePanelBg("#EC14151B", "#2D303C", 6f));
        mRight.setPadding(8, 6, 8, 6);
        mRight.addView(makeHdr("CLIP METADATA", "#7AD4F0"));
        mediaMetaText = new TextView(this);
        mediaMetaText.setTextColor(Color.parseColor("#D6DCE4"));
        mediaMetaText.setTypeface(Typeface.MONOSPACE);
        mediaMetaText.setTextSize(7.6f);
        mediaMetaText.setPadding(2, 6, 2, 2);
        mRight.addView(mediaMetaText);
        FrameLayout.LayoutParams mrLp = new FrameLayout.LayoutParams(sideW, sideH, Gravity.TOP | Gravity.END);
        mrLp.setMargins(0, topSafe + 4, Math.round(W * 0.005f), 0);
        mediaPage.addView(mRight, mrLp);

        LinearLayout mBot = new LinearLayout(this);
        mBot.setOrientation(LinearLayout.VERTICAL);
        mBot.setBackground(makePanelBg("#F0111218", "#2D303C", 6f));
        mBot.setPadding(10, 6, 10, 6);
        mBot.addView(makeHdr("MEDIA POOL  |  IMPORTED TIMELINE CLIPS", "#E8B038"));
        mediaBinText = new TextView(this);
        mediaBinText.setTextColor(Color.parseColor("#E6DDD6"));
        mediaBinText.setTypeface(Typeface.MONOSPACE);
        mediaBinText.setTextSize(8.4f);
        mediaBinText.setPadding(4, 8, 4, 4);
        mBot.addView(mediaBinText);
        FrameLayout.LayoutParams mbLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.990f), botDockH, Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        mbLp.setMargins(0, 0, 0, bottomNavH + 2);
        mediaPage.addView(mBot, mbLp);
        pageGroups[0] = mediaPage;
        root.addView(mediaPage);

        // === PAGE 1: PREMIERE PRO EDIT STUDIO ===
        FrameLayout editPage = new FrameLayout(this);
        LinearLayout projBin = new LinearLayout(this);
        projBin.setOrientation(LinearLayout.VERTICAL);
        projBin.setBackground(makePanelBg("#E81B1C22", "#353844", 6f));
        projBin.setPadding(8, 6, 8, 6);
        LinearLayout binHdr = new LinearLayout(this);
        binHdr.setOrientation(LinearLayout.HORIZONTAL);
        binHdr.setGravity(Gravity.CENTER_VERTICAL);
        TextView binTitle = makeHdr("PROJECT BIN", "#E8B038");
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
        editPage.addView(projBin, binLp);

        LinearLayout effPanel = new LinearLayout(this);
        effPanel.setOrientation(LinearLayout.VERTICAL);
        effPanel.setBackground(makePanelBg("#E81B1C22", "#353844", 6f));
        effPanel.setPadding(10, 6, 10, 6);
        effPanel.addView(makeHdr("EFFECT CONTROLS  |  SOURCE", "#88B8E8"));
        editInspectorText = new TextView(this);
        editInspectorText.setTextColor(Color.parseColor("#D4D8E0"));
        editInspectorText.setTypeface(Typeface.MONOSPACE);
        editInspectorText.setTextSize(7.8f);
        editInspectorText.setPadding(2, 6, 2, 4);
        effPanel.addView(editInspectorText);
        LinearLayout qfx = new LinearLayout(this);
        qfx.setOrientation(LinearLayout.HORIZONTAL);
        qfx.addView(makeFlexBtn("COLOR", "#CC2D223C", v -> switchPage(2)));
        qfx.addView(makeFlexBtn("3D/FX", "#CC223244", v -> switchPage(3)));
        qfx.addView(makeFlexBtn("AUDIO", "#CC1B4636", v -> switchPage(4)));
        effPanel.addView(qfx);
        FrameLayout.LayoutParams effLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.262f), Math.round(H * 0.432f), Gravity.TOP | Gravity.START);
        effLp.setMargins(Math.round(W * 0.224f), topSafe + 4, 0, 0);
        editPage.addView(effPanel, effLp);

        LinearLayout progBar = new LinearLayout(this);
        progBar.setOrientation(LinearLayout.HORIZONTAL);
        progBar.setGravity(Gravity.CENTER_VERTICAL);
        progBar.setBackground(makePanelBg("#E8181920", "#323540", 5f));
        progBar.setPadding(10, 3, 10, 3);
        editTimecodeView = new TextView(this);
        editTimecodeView.setText("00:00:00 / 00:15:00");
        editTimecodeView.setTextColor(Color.parseColor("#F0B830"));
        editTimecodeView.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        editTimecodeView.setTextSize(8.6f);
        editTimecodeView.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        progBar.addView(editTimecodeView);
        progBar.addView(makeBtn("|<", "#CC22242E", v -> nativeEditorAction(14, -9999f)));
        progBar.addView(makeBtn("-1F", "#CC22242E", v -> nativeEditorAction(14, -0.0167f)));
        progBar.addView(makeBtn("PLAY", "#CC1F5036", v -> nativeEditorAction(1, 0f)));
        progBar.addView(makeBtn("+1F", "#CC22242E", v -> nativeEditorAction(14, 0.0167f)));
        progBar.addView(makeBtn("CUT", "#CC4C2A22", v -> {
            String m = nativeEditorAction(2, 0f);
            if (!m.isEmpty()) Toast.makeText(this, m, Toast.LENGTH_SHORT).show();
        }));
        FrameLayout.LayoutParams pbLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.495f), Math.round(H * 0.052f), Gravity.TOP | Gravity.START);
        pbLp.setMargins(Math.round(W * 0.495f), Math.round(H * 0.452f), 0, 0);
        editPage.addView(progBar, pbLp);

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
        editPage.addView(toolStrip, tsLp);

        LinearLayout tlHeader = new LinearLayout(this);
        tlHeader.setOrientation(LinearLayout.VERTICAL);
        tlHeader.setBackground(makePanelBg("#E416171E", "#2F323E", 5f));
        tlHeader.setPadding(8, 3, 8, 2);
        LinearLayout tlMiniBar = new LinearLayout(this);
        tlMiniBar.setOrientation(LinearLayout.HORIZONTAL);
        tlMiniBar.setGravity(Gravity.CENTER_VERTICAL);
        TextView seqName = makeHdr("SEQUENCE 01  [MAGMA 60Hz]", "#E8B038");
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
        editPage.addView(tlHeader, tlhLp);

        editVuMeter = new StudioWidgets.AudioMeterView(this);
        FrameLayout.LayoutParams vuLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.044f), Math.round(H * 0.402f), Gravity.TOP | Gravity.START);
        vuLp.setMargins(Math.round(W * 0.950f), Math.round(H * 0.514f), 0, 0);
        editPage.addView(editVuMeter, vuLp);
        pageGroups[1] = editPage;
        root.addView(editPage);

        // === PAGE 2: DAVINCI RESOLVE COLOR STUDIO ===
        FrameLayout colorPage = new FrameLayout(this);
        LinearLayout lutGallery = new LinearLayout(this);
        lutGallery.setOrientation(LinearLayout.VERTICAL);
        lutGallery.setBackground(makePanelBg("#EC14151B", "#2D303C", 6f));
        lutGallery.setPadding(8, 6, 8, 6);
        lutGallery.addView(makeHdr("GALLERY  |  LUTS", "#E89B2D"));
        String[] lutNames = {"REC.709", "CINEMA", "TEAL-ORG", "NOIR", "WARM", "VIBRANT"};
        String[] lutCols = {"#CC252834", "#CC2B253A", "#CC16343A", "#CC222226", "#CC3E2B1A", "#CC361E34"};
        for (int row = 0; row < 3; row++) {
            LinearLayout r = new LinearLayout(this);
            r.setOrientation(LinearLayout.HORIZONTAL);
            r.setPadding(0, 4, 0, 0);
            for (int col = 0; col < 2; col++) {
                final int lid = row * 2 + col;
                r.addView(makeFlexBtn(lutNames[lid], lutCols[lid], v -> {
                    nativeEditorAction(18, (float) lid);
                    updateColorScopesFromEngine();
                }));
            }
            lutGallery.addView(r);
        }
        LinearLayout lutUtil = new LinearLayout(this);
        lutUtil.setOrientation(LinearLayout.HORIZONTAL);
        lutUtil.setPadding(0, 8, 0, 0);
        lutUtil.addView(makeFlexBtn("UV-FIX", "#CC1B3642", v -> Toast.makeText(this, nativeEditorAction(24, 0f), Toast.LENGTH_SHORT).show()));
        lutUtil.addView(makeFlexBtn("RESET ALL", "#CC6B1E18", v -> {
            nativeEditorAction(12, 0f);
            resetSliders(colorSliders);
            for (StudioWidgets.ColorWheelView cw : colorWheels) if (cw != null) cw.resetValues();
            updateColorScopesFromEngine();
            Toast.makeText(this, "All Color Wheels, Sliders & LUT Reset", Toast.LENGTH_SHORT).show();
        }));
        lutGallery.addView(lutUtil);
        FrameLayout.LayoutParams galLp = new FrameLayout.LayoutParams(sideW, sideH, Gravity.TOP | Gravity.START);
        galLp.setMargins(Math.round(W * 0.005f), topSafe + 4, 0, 0);
        colorPage.addView(lutGallery, galLp);

        LinearLayout nodeDock = new LinearLayout(this);
        nodeDock.setOrientation(LinearLayout.VERTICAL);
        nodeDock.setBackground(makePanelBg("#EC14151B", "#2D303C", 6f));
        nodeDock.setPadding(6, 4, 6, 4);
        nodeGraphView = new StudioWidgets.NodeGraphView(this);
        nodeGraphView.setLayoutParams(new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, Math.round(H * 0.14f)));
        nodeDock.addView(nodeGraphView);
        LinearLayout tr1 = new LinearLayout(this); tr1.setOrientation(LinearLayout.HORIZONTAL);
        tr1.addView(makeSlider("EXP", 100, 50, 6, -1.0f, 1.0f, "", colorSliders, 0, true));
        tr1.addView(makeSlider("CON", 150, 50, 7, 0.5f, 2.0f, "", colorSliders, 1, true));
        nodeDock.addView(tr1);
        LinearLayout tr2 = new LinearLayout(this); tr2.setOrientation(LinearLayout.HORIZONTAL);
        tr2.addView(makeSlider("SAT", 100, 50, 8, 0.0f, 2.0f, "", colorSliders, 2, true));
        tr2.addView(makeSlider("TEMP", 100, 50, 17, -1.0f, 1.0f, "", colorSliders, 5, true));
        nodeDock.addView(tr2);
        LinearLayout tr3 = new LinearLayout(this); tr3.setOrientation(LinearLayout.HORIZONTAL);
        tr3.addView(makeSlider("CAS", 100, 30, 16, 0.0f, 1.0f, "", colorSliders, 4, true));
        tr3.addView(makeSlider("VIG", 100, 0, 9, 0.0f, 1.0f, "", colorSliders, 3, true));
        nodeDock.addView(tr3);
        FrameLayout.LayoutParams ndLp = new FrameLayout.LayoutParams(sideW, sideH, Gravity.TOP | Gravity.END);
        ndLp.setMargins(0, topSafe + 4, Math.round(W * 0.005f), 0);
        colorPage.addView(nodeDock, ndLp);

        LinearLayout colorBottom = new LinearLayout(this);
        colorBottom.setOrientation(LinearLayout.HORIZONTAL);
        colorBottom.setBackground(makePanelBg("#F0111218", "#2D303C", 6f));
        colorBottom.setPadding(6, 4, 6, 4);
        LinearLayout wheelRow = new LinearLayout(this);
        wheelRow.setOrientation(LinearLayout.HORIZONTAL);
        wheelRow.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 54f));
        String[] wNames = {"LIFT", "GAMMA", "GAIN", "OFFSET"};
        int[] baseIds = {32, 36, 40, 44};
        for (int i = 0; i < 4; i++) {
            final int wIdx = i, baseId = baseIds[i];
            StudioWidgets.ColorWheelView wheel = new StudioWidgets.ColorWheelView(this, wNames[i], new StudioWidgets.OnWheelListener() {
                @Override public void onChanged(float r, float g, float b, float y) {
                    nativeEditorAction(baseId, r); nativeEditorAction(baseId + 1, g);
                    nativeEditorAction(baseId + 2, b); nativeEditorAction(baseId + 3, y);
                    updateColorScopesFromEngine();
                }
                @Override public void onReset() { nativeEditorAction(48, (float) wIdx); updateColorScopesFromEngine(); }
            });
            wheel.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f));
            colorWheels[i] = wheel;
            wheelRow.addView(wheel);
        }
        colorBottom.addView(wheelRow);
        curveScopeView = new StudioWidgets.CurveScopeView(this);
        LinearLayout.LayoutParams cLp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 23f);
        cLp.setMargins(6, 0, 4, 0);
        colorBottom.addView(curveScopeView, cLp);
        rgbParadeView = new StudioWidgets.RgbParadeView(this);
        LinearLayout.LayoutParams pLp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 23f);
        pLp.setMargins(4, 0, 0, 0);
        colorBottom.addView(rgbParadeView, pLp);
        FrameLayout.LayoutParams cbLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.990f), botDockH, Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        cbLp.setMargins(0, 0, 0, bottomNavH + 2);
        colorPage.addView(colorBottom, cbLp);
        pageGroups[2] = colorPage;
        root.addView(colorPage);

        // === PAGE 3: DAVINCI FUSION 3D/FX STUDIO ===
        FrameLayout fx3dPage = new FrameLayout(this);
        LinearLayout fLeft = new LinearLayout(this);
        fLeft.setOrientation(LinearLayout.VERTICAL);
        fLeft.setBackground(makePanelBg("#EC14151B", "#2D303C", 6f));
        fLeft.setPadding(8, 6, 8, 6);
        fLeft.addView(makeHdr("FUSION 3D PRESETS", "#C878F8"));
        fLeft.addView(makeToolBtn("CINEMA PUSH-IN", "#CC262238", v -> { syncGeomSliders(1.25f, 0f, 0f, 0f, 0f, 0f); Toast.makeText(this, nativeEditorAction(51, 0f), Toast.LENGTH_SHORT).show(); }));
        fLeft.addView(makeToolBtn("3D CARD LEFT", "#CC262238", v -> { syncGeomSliders(0.92f, 0f, 0.06f, 0f, 0f, -0.28f); Toast.makeText(this, nativeEditorAction(51, 1f), Toast.LENGTH_SHORT).show(); }));
        fLeft.addView(makeToolBtn("3D CARD RIGHT", "#CC262238", v -> { syncGeomSliders(0.92f, 0f, 0.06f, 0f, 0f, 0.28f); Toast.makeText(this, nativeEditorAction(51, 2f), Toast.LENGTH_SHORT).show(); }));
        fLeft.addView(makeToolBtn("DUTCH ANGLE", "#CC262238", v -> { syncGeomSliders(1.15f, 0.14f, 0f, 0f, 0f, 0f); Toast.makeText(this, nativeEditorAction(51, 3f), Toast.LENGTH_SHORT).show(); }));
        fLeft.addView(makeToolBtn("PUNCH-IN 145%", "#CC262238", v -> { syncGeomSliders(1.45f, 0f, 0f, 0f, -0.06f, 0f); Toast.makeText(this, nativeEditorAction(51, 4f), Toast.LENGTH_SHORT).show(); }));
        fLeft.addView(makeToolBtn("RESET 3D/XFORM", "#CC6B1E18", v -> {
            nativeEditorAction(23, 0f);
            resetSliders(geomSliders);
            Toast.makeText(this, "3D Transform Reset", Toast.LENGTH_SHORT).show();
        }));
        FrameLayout.LayoutParams flLp = new FrameLayout.LayoutParams(sideW, sideH, Gravity.TOP | Gravity.START);
        flLp.setMargins(Math.round(W * 0.005f), topSafe + 4, 0, 0);
        fx3dPage.addView(fLeft, flLp);

        LinearLayout fRight = new LinearLayout(this);
        fRight.setOrientation(LinearLayout.VERTICAL);
        fRight.setBackground(makePanelBg("#EC14151B", "#2D303C", 6f));
        fRight.setPadding(8, 6, 8, 6);
        fRight.addView(makeHdr("TRANSFORM INSPECTOR", "#88B8E8"));
        fx3dInspectorText = new TextView(this);
        fx3dInspectorText.setTextColor(Color.parseColor("#D6DCE4"));
        fx3dInspectorText.setTypeface(Typeface.MONOSPACE);
        fx3dInspectorText.setTextSize(7.6f);
        fx3dInspectorText.setPadding(2, 6, 2, 2);
        fRight.addView(fx3dInspectorText);
        FrameLayout.LayoutParams frLp = new FrameLayout.LayoutParams(sideW, sideH, Gravity.TOP | Gravity.END);
        frLp.setMargins(0, topSafe + 4, Math.round(W * 0.005f), 0);
        fx3dPage.addView(fRight, frLp);

        LinearLayout fBot = new LinearLayout(this);
        fBot.setOrientation(LinearLayout.VERTICAL);
        fBot.setBackground(makePanelBg("#F0111218", "#2D303C", 6f));
        fBot.setPadding(8, 4, 8, 4);
        StudioWidgets.FusionNodeView fNode = new StudioWidgets.FusionNodeView(this);
        fNode.setLayoutParams(new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, Math.round(botDockH * 0.40f)));
        fBot.addView(fNode);
        LinearLayout gRow1 = new LinearLayout(this); gRow1.setOrientation(LinearLayout.HORIZONTAL);
        gRow1.addView(makeSlider("ZOOM", 100, 25, 10, 0.5f, 2.5f, "x", geomSliders, 0, false));
        gRow1.addView(makeSlider("ROTATION", 100, 50, 22, -3.14f, 3.14f, "r", geomSliders, 1, false));
        gRow1.addView(makeSlider("3D TILT-X", 100, 50, 11, -0.6f, 0.6f, "", geomSliders, 2, false));
        fBot.addView(gRow1);
        LinearLayout gRow2 = new LinearLayout(this); gRow2.setOrientation(LinearLayout.HORIZONTAL);
        gRow2.addView(makeSlider("PAN-X", 100, 50, 20, -0.5f, 0.5f, "", geomSliders, 3, false));
        gRow2.addView(makeSlider("PAN-Y", 100, 50, 21, -0.5f, 0.5f, "", geomSliders, 4, false));
        gRow2.addView(makeSlider("3D TILT-Y", 100, 50, 19, -0.6f, 0.6f, "", geomSliders, 5, false));
        fBot.addView(gRow2);
        FrameLayout.LayoutParams fbLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.990f), botDockH, Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        fbLp.setMargins(0, 0, 0, bottomNavH + 2);
        fx3dPage.addView(fBot, fbLp);
        pageGroups[3] = fx3dPage;
        root.addView(fx3dPage);

        // === PAGE 4: DAVINCI FAIRLIGHT AUDIO STUDIO ===
        FrameLayout audioPage = new FrameLayout(this);
        LinearLayout aLeft = new LinearLayout(this);
        aLeft.setOrientation(LinearLayout.VERTICAL);
        aLeft.setBackground(makePanelBg("#EC14151B", "#2D303C", 6f));
        aLeft.setPadding(8, 6, 8, 6);
        aLeft.addView(makeHdr("FAIRLIGHT BUSES", "#30D88A"));
        audioBusText = new TextView(this);
        audioBusText.setTextColor(Color.parseColor("#C4E6D6"));
        audioBusText.setTypeface(Typeface.MONOSPACE);
        audioBusText.setTextSize(7.6f);
        audioBusText.setPadding(2, 6, 2, 6);
        aLeft.addView(audioBusText);
        aLeft.addView(makeToolBtn("MUTE / UNMUTE", "#CC185640", v -> {
            String m = nativeEditorAction(28, -1f);
            fairlightEqView.setGain(lastAudioGain, m.contains("MUTED"));
            Toast.makeText(this, m, Toast.LENGTH_SHORT).show();
        }));
        aLeft.addView(makeToolBtn("+ADD AUDIO TRACK", "#CC223A46", v -> Toast.makeText(this, nativeEditorAction(15, 2f), Toast.LENGTH_SHORT).show()));
        FrameLayout.LayoutParams alLp = new FrameLayout.LayoutParams(sideW, sideH, Gravity.TOP | Gravity.START);
        alLp.setMargins(Math.round(W * 0.005f), topSafe + 4, 0, 0);
        audioPage.addView(aLeft, alLp);

        LinearLayout aRight = new LinearLayout(this);
        aRight.setOrientation(LinearLayout.VERTICAL);
        aRight.setBackground(makePanelBg("#EC14151B", "#2D303C", 6f));
        aRight.setPadding(6, 4, 6, 4);
        fairlightEqView = new StudioWidgets.FairlightEqView(this);
        fairlightEqView.setLayoutParams(new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        aRight.addView(fairlightEqView);
        FrameLayout.LayoutParams arLp = new FrameLayout.LayoutParams(sideW, sideH, Gravity.TOP | Gravity.END);
        arLp.setMargins(0, topSafe + 4, Math.round(W * 0.005f), 0);
        audioPage.addView(aRight, arLp);

        LinearLayout aBot = new LinearLayout(this);
        aBot.setOrientation(LinearLayout.HORIZONTAL);
        aBot.setBackground(makePanelBg("#F0111218", "#2D303C", 6f));
        aBot.setPadding(10, 6, 10, 6);
        LinearLayout aMixCtrl = new LinearLayout(this);
        aMixCtrl.setOrientation(LinearLayout.VERTICAL);
        aMixCtrl.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f));
        aMixCtrl.addView(makeHdr("FAIRLIGHT MIXER  |  CALLBACK-SPSC LOW-LATENCY BUS", "#30D88A"));
        LinearLayout gainRow = new LinearLayout(this);
        gainRow.setOrientation(LinearLayout.HORIZONTAL);
        gainRow.setPadding(0, 6, 8, 6);
        gainRow.addView(makeSlider("MASTER GAIN (0%..200%)", 100, 50, 28, 0.0f, 2.0f, "x", null, -1, false));
        aMixCtrl.addView(gainRow);
        audioInfoView = new TextView(this);
        audioInfoView.setTextColor(Color.parseColor("#B4DEC8"));
        audioInfoView.setTypeface(Typeface.MONOSPACE);
        audioInfoView.setTextSize(8.2f);
        aMixCtrl.addView(audioInfoView);
        aBot.addView(aMixCtrl);

        fairlightVuL = new StudioWidgets.AudioMeterView(this);
        aBot.addView(fairlightVuL, new LinearLayout.LayoutParams(Math.round(W * 0.045f), LinearLayout.LayoutParams.MATCH_PARENT));
        fairlightVuM = new StudioWidgets.AudioMeterView(this);
        LinearLayout.LayoutParams fvmLp = new LinearLayout.LayoutParams(Math.round(W * 0.045f), LinearLayout.LayoutParams.MATCH_PARENT);
        fvmLp.setMargins(8, 0, 0, 0);
        aBot.addView(fairlightVuM, fvmLp);
        FrameLayout.LayoutParams abLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.990f), botDockH, Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        abLp.setMargins(0, 0, 0, bottomNavH + 2);
        audioPage.addView(aBot, abLp);
        pageGroups[4] = audioPage;
        root.addView(audioPage);

        // === PAGE 5: DAVINCI DELIVER EXPORT STUDIO (DIRECT GALLERY + HW/SW FALLBACK + OPTICAL FLOW) ===
        FrameLayout deliverPage = new FrameLayout(this);
        LinearLayout dLeft = new LinearLayout(this);
        dLeft.setOrientation(LinearLayout.VERTICAL);
        dLeft.setBackground(makePanelBg("#EC14151B", "#2D303C", 6f));
        dLeft.setPadding(8, 6, 8, 6);
        dLeft.addView(makeHdr("RENDER SETTINGS", "#F09B28"));

        LinearLayout codRow = new LinearLayout(this); codRow.setOrientation(LinearLayout.HORIZONTAL);
        Button cb0 = makeFlexBtn("H.264", "#CC263848", v -> { expHevc = false; refreshDeliverConfigLabel(); });
        Button cb1 = makeFlexBtn("H.265/HEVC", "#CC36264A", v -> { expHevc = true; refreshDeliverConfigLabel(); });
        delivCodecBtns.add(cb0); delivCodecBtns.add(cb1);
        codRow.addView(cb0); codRow.addView(cb1);
        dLeft.addView(codRow);

        LinearLayout resRow1 = new LinearLayout(this); resRow1.setOrientation(LinearLayout.HORIZONTAL);
        Button rb0 = makeFlexBtn("720p", "#CC222632", v -> { expShortSide = 720; refreshDeliverConfigLabel(); });
        Button rb1 = makeFlexBtn("1080p", "#CC222632", v -> { expShortSide = 1080; refreshDeliverConfigLabel(); });
        Button rb2 = makeFlexBtn("2K", "#CC222632", v -> { expShortSide = 1440; refreshDeliverConfigLabel(); });
        resRow1.addView(rb0); resRow1.addView(rb1); resRow1.addView(rb2);
        dLeft.addView(resRow1);

        LinearLayout resRow2 = new LinearLayout(this); resRow2.setOrientation(LinearLayout.HORIZONTAL);
        Button rb3 = makeFlexBtn("4K", "#CC3A281A", v -> { expShortSide = 2160; refreshDeliverConfigLabel(); });
        Button rb4 = makeFlexBtn("8K", "#CC4A2018", v -> { expShortSide = 4320; expHevc = true; refreshDeliverConfigLabel(); });
        delivResBtns.add(rb0); delivResBtns.add(rb1); delivResBtns.add(rb2); delivResBtns.add(rb3); delivResBtns.add(rb4);
        resRow2.addView(rb3); resRow2.addView(rb4);
        dLeft.addView(resRow2);

        LinearLayout fpsRow = new LinearLayout(this); fpsRow.setOrientation(LinearLayout.HORIZONTAL);
        int[] fpsChoices = {24, 30, 60, 90, 120};
        for (int fval : fpsChoices) {
            final int fv = fval;
            Button fb = makeFlexBtn(String.valueOf(fv), "#CC222632", v -> { expFps = fv; refreshDeliverConfigLabel(); });
            delivFpsBtns.add(fb);
            fpsRow.addView(fb);
        }
        dLeft.addView(fpsRow);

        LinearLayout bitRow = new LinearLayout(this); bitRow.setOrientation(LinearLayout.HORIZONTAL);
        int[] bitChoices = {24, 50, 100, 200};
        for (int bval : bitChoices) {
            final int bv = bval;
            Button bb = makeFlexBtn(bv + "M", "#CC222632", v -> { expBitrateMbps = bv; refreshDeliverConfigLabel(); });
            delivBitBtns.add(bb);
            bitRow.addView(bb);
        }
        dLeft.addView(bitRow);

        final Button audIncBtn = makeBtn("AUDIO: ON", "#CC185640", null);
        audIncBtn.setLayoutParams(new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));
        audIncBtn.setOnClickListener(v -> {
            expIncludeAudio = !expIncludeAudio;
            audIncBtn.setText(expIncludeAudio ? "AUDIO: ON (PASSTHROUGH)" : "AUDIO: OFF (VIDEO ONLY)");
            refreshDeliverConfigLabel();
        });
        dLeft.addView(audIncBtn);

        LinearLayout vfiRow = new LinearLayout(this);
        vfiRow.setOrientation(LinearLayout.HORIZONTAL);
        vfiRow.setPadding(0, 3, 0, 0);
        Button vf0 = makeFlexBtn("LITE · 4.25\n11M FAST", "#CC222632", v -> { expVfiModel = 0; refreshDeliverConfigLabel(); });
        Button vf1 = makeFlexBtn("MAX · 4.25\n42M HQ", "#CC222632", v -> { expVfiModel = 1; refreshDeliverConfigLabel(); });
        vf0.setTextSize(6.6f); vf0.setPadding(4, 3, 4, 3);
        vf1.setTextSize(6.6f); vf1.setPadding(4, 3, 4, 3);
        delivVfiBtns.add(vf0); delivVfiBtns.add(vf1);
        vfiRow.addView(vf0); vfiRow.addView(vf1);
        dLeft.addView(vfiRow);

        FrameLayout.LayoutParams dlLp = new FrameLayout.LayoutParams(sideW, sideH, Gravity.TOP | Gravity.START);
        dlLp.setMargins(Math.round(W * 0.005f), topSafe + 4, 0, 0);
        deliverPage.addView(dLeft, dlLp);

        LinearLayout dRight = new LinearLayout(this);
        dRight.setOrientation(LinearLayout.VERTICAL);
        dRight.setBackground(makePanelBg("#EC14151B", "#2D303C", 6f));
        dRight.setPadding(8, 6, 8, 6);
        dRight.addView(makeHdr("RENDER QUEUE & HW/SW CAPS", "#7AD4F0"));
        deliverProbeText = new TextView(this);
        deliverProbeText.setText(probeDeviceEncoders());
        deliverProbeText.setTextColor(Color.parseColor("#B6E6D0"));
        deliverProbeText.setTypeface(Typeface.MONOSPACE);
        deliverProbeText.setTextSize(6.9f);
        deliverProbeText.setPadding(2, 3, 2, 3);
        dRight.addView(deliverProbeText);

        exportProgressBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        exportProgressBar.setMax(100);
        exportProgressBar.setProgress(0);
        dRight.addView(exportProgressBar);

        deliverQueueText = new TextView(this);
        deliverQueueText.setTextColor(Color.parseColor("#F0E4D8"));
        deliverQueueText.setTypeface(Typeface.MONOSPACE);
        deliverQueueText.setTextSize(7.2f);
        deliverQueueText.setPadding(2, 3, 2, 2);
        dRight.addView(deliverQueueText);
        FrameLayout.LayoutParams drLp = new FrameLayout.LayoutParams(sideW, sideH, Gravity.TOP | Gravity.END);
        drLp.setMargins(0, topSafe + 4, Math.round(W * 0.005f), 0);
        deliverPage.addView(dRight, drLp);

        LinearLayout dBot = new LinearLayout(this);
        dBot.setOrientation(LinearLayout.VERTICAL);
        dBot.setBackground(makePanelBg("#F0111218", "#2D303C", 6f));
        dBot.setPadding(10, 6, 10, 6);
        deliverConfigText = makeHdr("TARGET: ...", "#F0B830");
        dBot.addView(deliverConfigText);

        LinearLayout presetRow = new LinearLayout(this);
        presetRow.setOrientation(LinearLayout.HORIZONTAL);
        presetRow.setPadding(0, 6, 0, 6);
        presetRow.addView(makeFlexBtn("1080p 60 HW", "#CC243044", v -> { expHevc = false; expShortSide = 1080; expFps = 60; expBitrateMbps = 24; refreshDeliverConfigLabel(); }));
        presetRow.addView(makeFlexBtn("1080p 90 AI-VFI", "#CC243844", v -> { expHevc = false; expShortSide = 1080; expFps = 90; expBitrateMbps = 50; refreshDeliverConfigLabel(); }));
        presetRow.addView(makeFlexBtn("1080p 120 AI-VFI", "#CC204248", v -> { expHevc = false; expShortSide = 1080; expFps = 120; expBitrateMbps = 50; refreshDeliverConfigLabel(); }));
        presetRow.addView(makeFlexBtn("2K 60 HEVC", "#CC34283C", v -> { expHevc = true; expShortSide = 1440; expFps = 60; expBitrateMbps = 50; refreshDeliverConfigLabel(); }));
        presetRow.addView(makeFlexBtn("4K 60 MASTER", "#CC3E241A", v -> { expHevc = true; expShortSide = 2160; expFps = 60; expBitrateMbps = 50; refreshDeliverConfigLabel(); }));
        dBot.addView(presetRow);

        LinearLayout actionRow = new LinearLayout(this);
        actionRow.setOrientation(LinearLayout.HORIZONTAL);
        actionRow.addView(makeFlexBtn("EXPORT TO GALLERY", "#E6D94816", v -> launchDirectExport()));
        actionRow.addView(makeFlexBtn("STOP RENDER", "#DD8E1E1E", v -> {
            nativeCancelExport();
            deliverQueueText.setText("QUEUE [STOPPING] Waiting for clean GPU/encoder shutdown...");
            Toast.makeText(this, "Stopping render cleanly...", Toast.LENGTH_SHORT).show();
        }));
        actionRow.addView(makeFlexBtn("8-CORE STRESS", "#CC3B1D10", v -> nativeRunStressTest()));
        actionRow.addView(makeFlexBtn("SILICON BENCH", "#CC1B3A4A", v -> {
            deliverProbeText.setText("Running Kernel v9 Silicon Benchmark...");
            new Thread(() -> {
                String res = nativeExecKernelCmd("bench");
                runOnUiThread(() -> {
                    deliverProbeText.setText(res);
                    Toast.makeText(this, "Kernel v9 Silicon Benchmark complete", Toast.LENGTH_SHORT).show();
                });
            }, "magma-bench").start();
        }));
        actionRow.addView(makeFlexBtn("SAVE DUMP", "#CC18442C", v -> {
            nativeDumpDiagnostics(getCacheDir().getAbsolutePath());
            syncSessionLogsToDownloadsAsync(true);
        }));
        actionRow.addView(makeFlexBtn("COPY TOP", "#CC1E3446", v -> {
            String sum = nativeExecKernelCmd("top");
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) cm.setPrimaryClip(ClipData.newPlainText("MagmaTop", sum));
            Toast.makeText(this, "Copied KTrace TOP Summary", Toast.LENGTH_SHORT).show();
        }));
        dBot.addView(actionRow);

        deliverSpecCard = new TextView(this);
        deliverSpecCard.setTextColor(Color.parseColor("#C8D0DC"));
        deliverSpecCard.setBackground(makePanelBg("#DD151720", "#2A2E3C", 8f));
        deliverSpecCard.setTypeface(Typeface.MONOSPACE);
        deliverSpecCard.setTextSize(8.0f);
        deliverSpecCard.setPadding(12, 10, 12, 10);
        LinearLayout.LayoutParams scLp = new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f);
        scLp.setMargins(0, 8, 0, 0);
        dBot.addView(deliverSpecCard, scLp);

        FrameLayout.LayoutParams dbLp = new FrameLayout.LayoutParams(
                Math.round(W * 0.990f), botDockH, Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        dbLp.setMargins(0, 0, 0, bottomNavH + 2);
        deliverPage.addView(dBot, dbLp);
        pageGroups[5] = deliverPage;
        root.addView(deliverPage);
        refreshDeliverConfigLabel();

        // === Bottom 6-Page Navigation Bar ===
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

        // === Compact Non-Overlapping HUD ===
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

        // === Toggleable Kernel v8 KTrace Console & Interactive Shell ===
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
            nativeDumpDiagnostics(getCacheDir().getAbsolutePath());
            syncSessionLogsToDownloadsAsync(true);
        }));
        kTools.addView(makeBtn("COPY VIEW", "#CC1E3852", v -> {
            CharSequence txt = consoleView.getText();
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null && txt != null) cm.setPrimaryClip(ClipData.newPlainText("MagmaView", txt));
            Toast.makeText(this, "Copied ONLY current view (" + (txt != null ? txt.length() : 0) + " chars)", Toast.LENGTH_SHORT).show();
        }));
        kTools.addView(makeBtn("CLR", "#CC3A1818", v -> { nativeClearConsole(); lastRenderedSeq = -1L; }));
        kTools.addView(makeBtn("LIVE-LOG", "#CC1B3440", v -> { shellMode = false; lastRenderedSeq = -1L; }));
        kTools.addView(makeBtn("CLOSE", "#CC22222C", v -> { klogOpen = false; klogPanel.setVisibility(View.GONE); }));
        klogPanel.addView(kTools);

        LinearLayout kShellBar = new LinearLayout(this);
        kShellBar.setOrientation(LinearLayout.HORIZONTAL);
        kShellBar.setGravity(Gravity.CENTER_VERTICAL);
        kShellBar.setPadding(0, 6, 0, 4);
        final EditText cmdInput = new EditText(this);
        cmdInput.setHint("kshell> bench | vfi | top | frames | spikes | health | ls | rmtmp");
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
        kShellBar.addView(makeBtn("BENCH", "#CC1B3A4A", v -> runShell.accept("bench")));
        kShellBar.addView(makeBtn("VFI", "#CC2A3E22", v -> runShell.accept("vfi")));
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
        consoleScroll.setLayoutParams(new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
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
    protected void onPause() {
        super.onPause();
        if (publicLogsCleaned) {
            nativeDumpDiagnostics(getCacheDir().getAbsolutePath());
            syncSessionLogsToDownloadsAsync(false);
        }
    }

    @Override
    public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        nativeOnTrimMemory(level);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null) return;
        Uri uri = data.getData();
        if (uri == null) return;

        if (requestCode == REQ_IMPORT_VIDEO) {
            lastImportedUri = uri;
            lastImportedName = queryDisplayName(uri);
            try (ParcelFileDescriptor pVid = getContentResolver().openFileDescriptor(uri, "r");
                 ParcelFileDescriptor pAud = getContentResolver().openFileDescriptor(uri, "r");
                 ParcelFileDescriptor pPx0 = getContentResolver().openFileDescriptor(uri, "r");
                 ParcelFileDescriptor pPx1 = getContentResolver().openFileDescriptor(uri, "r");
                 ParcelFileDescriptor pPx2 = getContentResolver().openFileDescriptor(uri, "r")) {
                if (pVid != null) {
                    String res = nativeImportVideoMultiFd(
                            pVid.getFd(),
                            pAud != null ? pAud.getFd() : -1,
                            pPx0 != null ? pPx0.getFd() : -1,
                            pPx1 != null ? pPx1.getFd() : -1,
                            pPx2 != null ? pPx2.getFd() : -1,
                            lastImportedName);
                    Toast.makeText(this, res, Toast.LENGTH_LONG).show();
                    refreshDeliverConfigLabel();
                }
            } catch (Throwable e) {
                Toast.makeText(this, "Import error: " + e.getMessage(), Toast.LENGTH_SHORT).show();
            }
        }
    }

    @Override public void surfaceCreated(SurfaceHolder holder) {}

    @Override
    public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {
        int curRot = getCurrentDisplayRotation();
        if (width > 0 && height > 0 && (width != lastSurfW || height != lastSurfH || curRot != lastDisplayRot)) {
            lastSurfW = width;
            lastSurfH = height;
            lastDisplayRot = curRot;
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
