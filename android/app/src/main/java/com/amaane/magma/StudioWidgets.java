package com.amaane.magma;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.graphics.Shader;
import android.graphics.SweepGradient;
import android.graphics.Typeface;
import android.view.MotionEvent;
import android.view.View;

public final class StudioWidgets {

    public interface OnWheelListener {
        void onChanged(float r, float g, float b, float y);
        void onReset();
    }

    /** DaVinci Resolve Primary Color Wheel (360-deg HSV ring + touch crosshair + bottom Y luminance dial). */
    public static final class ColorWheelView extends View {
        private final String title;
        private final OnWheelListener listener;
        private final Paint ringPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint bgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint gridPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint puckPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint barBgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint barFgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

        private float dx = 0f, dy = 0f, lumY = 0f;
        private float rVal = 0f, gVal = 0f, bVal = 0f;
        private int dragTarget = 0; // 1 = wheel, 2 = Y bar
        private long lastTapMs = 0L;
        private float cx, cy, rad;
        private final RectF barRect = new RectF();
        private boolean shaderReady = false;

        public ColorWheelView(Context ctx, String title, OnWheelListener listener) {
            super(ctx);
            this.title = title;
            this.listener = listener;
            bgPaint.setColor(Color.parseColor("#14151B"));
            bgPaint.setStyle(Paint.Style.FILL);
            ringPaint.setStyle(Paint.Style.STROKE);
            gridPaint.setColor(Color.parseColor("#303340"));
            gridPaint.setStrokeWidth(1.5f);
            puckPaint.setStyle(Paint.Style.FILL);
            textPaint.setTypeface(Typeface.MONOSPACE);
            textPaint.setTextAlign(Paint.Align.CENTER);
            barBgPaint.setColor(Color.parseColor("#252730"));
            barFgPaint.setColor(Color.parseColor("#E89B2D"));
        }

        public void resetValues() {
            dx = 0f; dy = 0f; lumY = 0f;
            rVal = 0f; gVal = 0f; bVal = 0f;
            invalidate();
        }

        private void recomputeRgb() {
            float mag = (float) Math.hypot(dx, dy);
            if (mag < 0.01f) {
                rVal = 0f; gVal = 0f; bVal = 0f;
            } else {
                double th = Math.atan2(dy, dx);
                rVal = (float) (Math.cos(th) * mag);
                gVal = (float) (Math.cos(th - 2.0943951) * mag);
                bVal = (float) (Math.cos(th - 4.1887902) * mag);
            }
            if (listener != null) {
                listener.onChanged(rVal, gVal, bVal, lumY);
            }
        }

        @Override
        protected void onSizeChanged(int w, int h, int oldw, int oldh) {
            super.onSizeChanged(w, h, oldw, oldh);
            shaderReady = false;
        }

        @Override
        protected void onDraw(Canvas c) {
            float w = getWidth();
            float h = getHeight();
            if (w < 20 || h < 20) return;

            float topPad = h * 0.14f;
            float botPad = h * 0.24f;
            float avail = Math.min(w - 16f, h - topPad - botPad);
            rad = Math.max(18f, avail * 0.45f);
            cx = w * 0.5f;
            cy = topPad + (h - topPad - botPad) * 0.5f;

            if (!shaderReady) {
                int[] sweep = new int[]{
                        Color.rgb(255, 55, 55),
                        Color.rgb(245, 225, 45),
                        Color.rgb(45, 225, 95),
                        Color.rgb(45, 210, 235),
                        Color.rgb(70, 95, 255),
                        Color.rgb(225, 55, 215),
                        Color.rgb(255, 55, 55)
                };
                ringPaint.setShader(new SweepGradient(cx, cy, sweep, null));
                shaderReady = true;
            }

            // Title
            textPaint.setColor(Color.parseColor("#C8C2BC"));
            textPaint.setTextSize(Math.max(15f, h * 0.075f));
            c.drawText(title, cx, topPad * 0.78f, textPaint);

            // Inner dark disc + crosshair
            c.drawCircle(cx, cy, rad, bgPaint);
            c.drawLine(cx - rad * 0.85f, cy, cx + rad * 0.85f, cy, gridPaint);
            c.drawLine(cx, cy - rad * 0.85f, cx, cy + rad * 0.85f, gridPaint);

            // Outer 360-deg HSV ring
            ringPaint.setStrokeWidth(Math.max(5f, rad * 0.14f));
            c.drawCircle(cx, cy, rad, ringPaint);

            // Draggable center puck
            float px = cx + dx * (rad * 0.85f);
            float py = cy + dy * (rad * 0.85f);
            puckPaint.setColor(Color.parseColor("#FFFFFF"));
            c.drawCircle(px, py, Math.max(5f, rad * 0.12f), puckPaint);
            puckPaint.setColor(Color.parseColor("#F25A22"));
            c.drawCircle(px, py, Math.max(3f, rad * 0.06f), puckPaint);

            // Bottom Master Luminance (Y) bar
            float barTop = h - botPad * 0.86f;
            float barH = Math.max(8f, botPad * 0.24f);
            barRect.set(w * 0.10f, barTop, w * 0.90f, barTop + barH);
            c.drawRoundRect(barRect, 4f, 4f, barBgPaint);
            float midX = barRect.centerX();
            float curX = midX + lumY * (barRect.width() * 0.5f);
            c.drawRoundRect(Math.min(midX, curX), barTop, Math.max(midX, curX), barTop + barH, 3f, 3f, barFgPaint);
            c.drawCircle(curX, barRect.centerY(), barH * 0.72f, puckPaint);

            // Compact non-clipping numeric RGBY readout
            textPaint.setColor(Color.parseColor("#9AA0AE"));
            textPaint.setTextSize(Math.max(10.5f, Math.min(13.5f, w * 0.056f)));
            String num = String.format("%.1f %.1f %.1f | Y%+.1f", rVal, gVal, bVal, lumY);
            c.drawText(num, cx, h - 4f, textPaint);
        }

        @Override
        public boolean onTouchEvent(MotionEvent ev) {
            float x = ev.getX();
            float y = ev.getY();
            int act = ev.getActionMasked();
            if (act == MotionEvent.ACTION_DOWN) {
                long now = System.currentTimeMillis();
                if (now - lastTapMs < 280L) {
                    resetValues();
                    if (listener != null) listener.onReset();
                    lastTapMs = 0L;
                    return true;
                }
                lastTapMs = now;
                dragTarget = (y >= barRect.top - 18f) ? 2 : 1;
            }
            if (act == MotionEvent.ACTION_DOWN || act == MotionEvent.ACTION_MOVE) {
                if (dragTarget == 1 && rad > 1f) {
                    float nx = (x - cx) / (rad * 0.85f);
                    float ny = (y - cy) / (rad * 0.85f);
                    float len = (float) Math.hypot(nx, ny);
                    if (len > 1f) { nx /= len; ny /= len; }
                    dx = nx; dy = ny;
                    recomputeRgb();
                    invalidate();
                } else if (dragTarget == 2 && barRect.width() > 1f) {
                    float t = ((x - barRect.left) / barRect.width()) * 2f - 1f;
                    lumY = Math.max(-1f, Math.min(1f, t));
                    recomputeRgb();
                    invalidate();
                }
                return true;
            }
            if (act == MotionEvent.ACTION_UP || act == MotionEvent.ACTION_CANCEL) {
                dragTarget = 0;
            }
            return true;
        }
    }

    /** DaVinci Resolve Curves + Shaded Luma Histogram Panel. */
    public static final class CurveScopeView extends View {
        private final Paint gridP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint histP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint curveP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint txtP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path histPath = new Path();
        private final Path curvePath = new Path();
        private float exp = 0f, con = 1f, liftY = 0f, gamY = 0f, gainY = 0f, offY = 0f;

        public CurveScopeView(Context ctx) {
            super(ctx);
            gridP.setColor(Color.parseColor("#252834"));
            gridP.setStrokeWidth(1.2f);
            histP.setColor(Color.parseColor("#55788296"));
            histP.setStyle(Paint.Style.FILL);
            curveP.setColor(Color.parseColor("#F0E6DC"));
            curveP.setStyle(Paint.Style.STROKE);
            curveP.setStrokeWidth(3.0f);
            txtP.setColor(Color.parseColor("#9DA4B2"));
            txtP.setTypeface(Typeface.MONOSPACE);
            txtP.setTextSize(17f);
        }

        public void updateParams(float exp, float con, float liftY, float gamY, float gainY, float offY) {
            if (Math.abs(this.exp - exp) < 0.005f && Math.abs(this.con - con) < 0.005f
                    && Math.abs(this.liftY - liftY) < 0.005f && Math.abs(this.gamY - gamY) < 0.005f
                    && Math.abs(this.gainY - gainY) < 0.005f && Math.abs(this.offY - offY) < 0.005f) {
                return;
            }
            this.exp = exp; this.con = con; this.liftY = liftY;
            this.gamY = gamY; this.gainY = gainY; this.offY = offY;
            invalidate();
        }

        private float evalTone(float x) {
            float v = x * (float) Math.pow(2.0, exp * 1.1);
            float gMul = Math.max(0.15f, 1.0f + gainY * 0.65f);
            v *= gMul;
            float lVal = liftY * 0.32f;
            v = v * (1.0f - lVal) + lVal + offY * 0.28f;
            float gamExp = Math.max(0.25f, Math.min(3.0f, 1.0f - gamY * 0.55f));
            v = (float) Math.pow(Math.max(0f, v), gamExp);
            v = (v - 0.5f) * con + 0.5f;
            return Math.max(0f, Math.min(1f, v));
        }

        @Override
        protected void onDraw(Canvas c) {
            float w = getWidth(), h = getHeight();
            if (w < 30 || h < 30) return;
            c.drawColor(Color.parseColor("#111217"));
            float padL = 10f, padT = 24f, padR = 10f, padB = 10f;
            float gw = w - padL - padR, gh = h - padT - padB;
            c.drawText("CURVES & HISTOGRAM", padL, 18f, txtP);

            for (int i = 0; i <= 4; i++) {
                float gx = padL + gw * i / 4f;
                float gy = padT + gh * i / 4f;
                c.drawLine(gx, padT, gx, padT + gh, gridP);
                c.drawLine(padL, gy, padL + gw, gy, gridP);
            }

            // Shaded analytical histogram reflecting current tone distribution
            histPath.reset();
            histPath.moveTo(padL, padT + gh);
            for (int i = 0; i <= 32; i++) {
                float u = i / 32f;
                float mapped = evalTone(u);
                float bell = (float) (Math.exp(-Math.pow((mapped - 0.48f) * 3.4f, 2.0)) * 0.72
                        + Math.exp(-Math.pow((mapped - 0.22f) * 5.0f, 2.0)) * 0.28);
                histPath.lineTo(padL + u * gw, padT + gh * (1f - bell));
            }
            histPath.lineTo(padL + gw, padT + gh);
            histPath.close();
            c.drawPath(histPath, histP);

            // Live Primaries Spline Curve
            curvePath.reset();
            for (int i = 0; i <= 32; i++) {
                float u = i / 32f;
                float y = evalTone(u);
                float px = padL + u * gw;
                float py = padT + gh * (1f - y);
                if (i == 0) curvePath.moveTo(px, py);
                else curvePath.lineTo(px, py);
            }
            c.drawPath(curvePath, curveP);
        }
    }

    /** DaVinci Resolve RGB Parade Scope Panel. */
    public static final class RgbParadeView extends View {
        private final Paint gridP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint traceP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint txtP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private float rGain = 1f, gGain = 1f, bGain = 1f;
        private float rLift = 0f, gLift = 0f, bLift = 0f;
        private float sat = 1f;

        public RgbParadeView(Context ctx) {
            super(ctx);
            gridP.setColor(Color.parseColor("#232630"));
            gridP.setStrokeWidth(1.2f);
            traceP.setStyle(Paint.Style.FILL);
            txtP.setColor(Color.parseColor("#9DA4B2"));
            txtP.setTypeface(Typeface.MONOSPACE);
            txtP.setTextSize(17f);
        }

        public void updateChannels(float exp, float temp, float sat,
                                   float lr, float lg, float lb, float gr, float gg, float gb, float gnr, float gng, float gnb) {
            float eMul = (float) Math.pow(2.0, exp * 0.9);
            float nRG = Math.max(0.15f, (1f + temp * 0.22f + gnr * 0.55f + gr * 0.25f) * eMul);
            float nGG = Math.max(0.15f, (1f + temp * 0.04f + gng * 0.55f + gg * 0.25f) * eMul);
            float nBG = Math.max(0.15f, (1f - temp * 0.22f + gnb * 0.55f + gb * 0.25f) * eMul);
            if (Math.abs(nRG - rGain) < 0.008f && Math.abs(nGG - gGain) < 0.008f
                    && Math.abs(nBG - bGain) < 0.008f && Math.abs(lr - rLift) < 0.008f && Math.abs(sat - this.sat) < 0.01f) {
                return;
            }
            rGain = nRG; gGain = nGG; bGain = nBG;
            rLift = lr * 0.25f; gLift = lg * 0.25f; bLift = lb * 0.25f;
            this.sat = sat;
            invalidate();
        }

        @Override
        protected void onDraw(Canvas c) {
            float w = getWidth(), h = getHeight();
            if (w < 30 || h < 30) return;
            c.drawColor(Color.parseColor("#111217"));
            float padT = 24f, padB = 10f, gh = h - padT - padB;
            c.drawText("SCOPES: RGB PARADE", 10f, 18f, txtP);

            for (int i = 0; i <= 4; i++) {
                float gy = padT + gh * i / 4f;
                c.drawLine(8f, gy, w - 8f, gy, gridP);
            }

            float colW = (w - 24f) / 3f;
            int[] cols = {Color.argb(185, 240, 62, 62), Color.argb(185, 58, 224, 96), Color.argb(185, 72, 128, 255)};
            float[] gains = {rGain, gGain, bGain};
            float[] lifts = {rLift, gLift, bLift};

            for (int ch = 0; ch < 3; ch++) {
                float x0 = 8f + ch * (colW + 4f);
                traceP.setColor(cols[ch]);
                int slices = 16;
                float sw = colW / slices;
                for (int s = 0; s < slices; s++) {
                    float u = s / (float) (slices - 1);
                    float wave = (float) (0.38 + 0.26 * Math.sin(u * 5.2 + ch * 1.1) + 0.14 * Math.cos(u * 11.0));
                    float hi = Math.max(0.05f, Math.min(0.98f, wave * gains[ch] * (0.7f + 0.3f * sat) + lifts[ch]));
                    float lo = Math.max(0.02f, Math.min(hi - 0.08f, 0.14f + lifts[ch] + 0.08f * (float) Math.sin(u * 3.1)));
                    c.drawRect(x0 + s * sw, padT + gh * (1f - hi), x0 + (s + 1) * sw - 1f, padT + gh * (1f - lo), traceP);
                }
            }
        }
    }

    /** DaVinci Resolve Node Pipeline Graph (IN -> 01:PRIM -> 02:LUT -> 03:CAS -> OUT). */
    public static final class NodeGraphView extends View {
        private final Paint lineP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint boxP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint strokeP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint txtP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private boolean primActive = false, lutActive = false, casActive = true;
        private String lutName = "REC709";

        public NodeGraphView(Context ctx) {
            super(ctx);
            lineP.setColor(Color.parseColor("#6E788A"));
            lineP.setStrokeWidth(2.4f);
            boxP.setStyle(Paint.Style.FILL);
            strokeP.setStyle(Paint.Style.STROKE);
            strokeP.setStrokeWidth(2.2f);
            txtP.setTypeface(Typeface.MONOSPACE);
            txtP.setTextAlign(Paint.Align.CENTER);
        }

        public void updateNodes(boolean prim, int lutId, float cas) {
            String[] names = {"REC709", "CINEMA", "TEAL", "NOIR", "WARM", "VIBR"};
            String ln = names[Math.max(0, Math.min(5, lutId))];
            boolean ca = cas > 0.03f;
            boolean la = lutId > 0;
            if (prim == primActive && la == lutActive && ca == casActive && ln.equals(lutName)) return;
            primActive = prim; lutActive = la; casActive = ca; lutName = ln;
            invalidate();
        }

        @Override
        protected void onDraw(Canvas c) {
            float w = getWidth(), h = getHeight();
            if (w < 40 || h < 40) return;
            c.drawColor(Color.parseColor("#111217"));
            txtP.setColor(Color.parseColor("#9DA4B2"));
            txtP.setTextSize(16f);
            c.drawText("COLOR NODE GRAPH", w * 0.5f, 20f, txtP);

            String[] labels = {"01 PRIM", "02 " + lutName, "03 CAS/ACES"};
            boolean[] active = {primActive, lutActive, casActive};
            float cy = h * 0.58f;
            float nw = (w - 36f) / 3f;
            float nh = Math.min(46f, h * 0.42f);

            c.drawLine(8f, cy, w - 8f, cy, lineP);
            for (int i = 0; i < 3; i++) {
                float x0 = 10f + i * (nw + 8f);
                RectF r = new RectF(x0, cy - nh * 0.5f, x0 + nw, cy + nh * 0.5f);
                boxP.setColor(Color.parseColor(active[i] ? "#1E2A26" : "#1A1B22"));
                strokeP.setColor(Color.parseColor(active[i] ? "#32D48A" : "#3E4252"));
                c.drawRoundRect(r, 8f, 8f, boxP);
                c.drawRoundRect(r, 8f, 8f, strokeP);
                txtP.setColor(Color.parseColor(active[i] ? "#E6FFF2" : "#9AA0AE"));
                txtP.setTextSize(14f);
                c.drawText(labels[i], r.centerX(), r.centerY() + 5f, txtP);
            }
        }
    }

    /** Premiere Pro Stereo Vertical Audio VU dB Meter (0..-60dB). */
    public static final class AudioMeterView extends View {
        private final Paint bgP = new Paint();
        private final Paint segP = new Paint();
        private final Paint txtP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private float level = 0f;

        public AudioMeterView(Context ctx) {
            super(ctx);
            bgP.setColor(Color.parseColor("#0D0E12"));
            txtP.setColor(Color.parseColor("#7E8492"));
            txtP.setTypeface(Typeface.MONOSPACE);
            txtP.setTextSize(13f);
            txtP.setTextAlign(Paint.Align.CENTER);
        }

        public void setLevel(float lvl) {
            float cl = Math.max(0f, Math.min(1f, lvl));
            if (Math.abs(cl - level) < 0.02f) return;
            level = cl;
            invalidate();
        }

        @Override
        protected void onDraw(Canvas c) {
            float w = getWidth(), h = getHeight();
            if (w < 12 || h < 40) return;
            c.drawRect(0, 0, w, h, bgP);
            c.drawText("dB", w * 0.5f, 16f, txtP);

            float top = 22f, bot = h - 8f, mh = bot - top;
            int bars = 24;
            float bh = (mh - bars * 2f) / bars;
            float colW = (w - 10f) * 0.45f;
            float lLvl = level;
            float rLvl = Math.max(0f, level * 0.92f);

            for (int i = 0; i < bars; i++) {
                float frac = (float) (i + 1) / bars;
                float y1 = bot - i * (bh + 2f);
                float y0 = y1 - bh;
                int litCol = frac > 0.85f ? Color.parseColor("#F03E3E")
                        : (frac > 0.65f ? Color.parseColor("#F0B828") : Color.parseColor("#24C86E"));
                int offCol = Color.parseColor("#1A1D24");

                segP.setColor(lLvl >= frac ? litCol : offCol);
                c.drawRect(4f, y0, 4f + colW, y1, segP);
                segP.setColor(rLvl >= frac ? litCol : offCol);
                c.drawRect(w - 4f - colW, y0, w - 4f, y1, segP);
            }
        }
    }

    /** DaVinci Fusion 3D/FX Pipeline Node Graph. */
    public static final class FusionNodeView extends View {
        private final Paint lineP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint boxP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint strokeP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint txtP = new Paint(Paint.ANTI_ALIAS_FLAG);

        public FusionNodeView(Context ctx) {
            super(ctx);
            lineP.setColor(Color.parseColor("#6E788A"));
            lineP.setStrokeWidth(2.6f);
            boxP.setStyle(Paint.Style.FILL);
            strokeP.setStyle(Paint.Style.STROKE);
            strokeP.setStrokeWidth(2.2f);
            txtP.setTypeface(Typeface.MONOSPACE);
            txtP.setTextAlign(Paint.Align.CENTER);
        }

        @Override
        protected void onDraw(Canvas c) {
            float w = getWidth(), h = getHeight();
            if (w < 60 || h < 40) return;
            c.drawColor(Color.parseColor("#111218"));
            txtP.setColor(Color.parseColor("#9DA4B2"));
            txtP.setTextSize(16f);
            c.drawText("FUSION NODE FLOW  (GPU ZERO-COPY PIPELINE)", w * 0.5f, 20f, txtP);

            String[] nodes = {"MediaIn1", "Xform2D", "DVE_3D", "ColorGrade", "MediaOut1"};
            String[] colors = {"#3080D8", "#E88824", "#984EE8", "#26C87A", "#E84838"};
            float cy = h * 0.58f;
            float nw = (w - 84f) / 5f;
            float nh = Math.min(48f, h * 0.42f);
            c.drawLine(18f, cy, w - 18f, cy, lineP);
            for (int i = 0; i < 5; i++) {
                float x0 = 14f + i * (nw + 14f);
                RectF r = new RectF(x0, cy - nh * 0.5f, x0 + nw, cy + nh * 0.5f);
                boxP.setColor(Color.parseColor("#191C26"));
                strokeP.setColor(Color.parseColor(colors[i]));
                c.drawRoundRect(r, 8f, 8f, boxP);
                c.drawRoundRect(r, 8f, 8f, strokeP);
                txtP.setColor(Color.parseColor("#EDE7E0"));
                txtP.setTextSize(15f);
                c.drawText(nodes[i], r.centerX(), r.centerY() + 5f, txtP);
            }
        }
    }

    /** DaVinci Fairlight Parametric EQ + Gain Curve Display. */
    public static final class FairlightEqView extends View {
        private final Paint gridP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint curveP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint fillP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint txtP = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path p = new Path();
        private float gain = 1.0f;
        private boolean muted = false;

        public FairlightEqView(Context ctx) {
            super(ctx);
            gridP.setColor(Color.parseColor("#232834"));
            gridP.setStrokeWidth(1.2f);
            curveP.setColor(Color.parseColor("#30D88A"));
            curveP.setStyle(Paint.Style.STROKE);
            curveP.setStrokeWidth(3f);
            fillP.setColor(Color.parseColor("#3330D88A"));
            fillP.setStyle(Paint.Style.FILL);
            txtP.setColor(Color.parseColor("#9DA4B2"));
            txtP.setTypeface(Typeface.MONOSPACE);
            txtP.setTextSize(15f);
        }

        public void setGain(float g, boolean m) {
            if (Math.abs(g - gain) < 0.01f && m == muted) return;
            gain = g; muted = m;
            invalidate();
        }

        @Override
        protected void onDraw(Canvas c) {
            float w = getWidth(), h = getHeight();
            if (w < 40 || h < 40) return;
            c.drawColor(Color.parseColor("#111318"));
            c.drawText(muted ? "FAIRLIGHT EQ [MUTED]" : String.format("FAIRLIGHT EQ | %.0f%%", gain * 100f), 10f, 18f, txtP);
            float pt = 26f, pb = 14f, gh = h - pt - pb;
            for (int i = 0; i <= 4; i++) {
                float gy = pt + gh * i / 4f;
                c.drawLine(8f, gy, w - 8f, gy, gridP);
            }
            float baseY = pt + gh * (muted ? 0.92f : (0.75f - (gain * 0.25f)));
            p.reset();
            p.moveTo(8f, pt + gh);
            for (int i = 0; i <= 24; i++) {
                float u = i / 24f;
                float bump = muted ? 0f : (float) (Math.sin(u * Math.PI) * 14f * (gain - 0.5f));
                float y = Math.max(pt + 4f, Math.min(pt + gh - 2f, baseY - bump));
                p.lineTo(8f + u * (w - 16f), y);
            }
            p.lineTo(w - 8f, pt + gh);
            p.close();
            c.drawPath(p, fillP);
            curveP.setColor(Color.parseColor(muted ? "#884444" : "#30D88A"));
            c.drawLine(8f, Math.max(pt + 4f, Math.min(pt + gh - 2f, baseY)), w - 8f, Math.max(pt + 4f, Math.min(pt + gh - 2f, baseY)), curveP);
        }
    }
}
