package com.amaane.magma

import android.app.Activity
import android.graphics.Color
import android.graphics.Typeface
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.TextView

class MainActivity : Activity(), SurfaceHolder.Callback {

    companion object {
        init { System.loadLibrary("magma_engine") }
        @JvmStatic external fun nativeProbeHardware(): String
        @JvmStatic external fun nativeStartVulkan(surface: Surface)
        @JvmStatic external fun nativeStopVulkan()
        @JvmStatic external fun nativeGetTelemetry(): String
    }

    private lateinit var hudView: TextView
    private var staticReport: String = ""
    private val handler = Handler(Looper.getMainLooper())
    private val ticker = object : Runnable {
        override fun run() {
            hudView.text = "${nativeGetTelemetry()}\n\n$staticReport"
            handler.postDelayed(this, 500)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        window.setSustainedPerformanceMode(true)

        staticReport = nativeProbeHardware()

        val root = FrameLayout(this)
        val surfaceView = SurfaceView(this)
        surfaceView.holder.addCallback(this)

        hudView = TextView(this).apply {
            setTextColor(Color.parseColor("#FFE8D6"))
            setBackgroundColor(Color.parseColor("#77000000"))
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setPadding(24, 24, 24, 24)
            text = staticReport
        }

        root.addView(surfaceView)
        root.addView(hudView)
        setContentView(root)
    }

    override fun surfaceCreated(holder: SurfaceHolder) {
        nativeStartVulkan(holder.surface)
        handler.post(ticker)
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {}

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        handler.removeCallbacks(ticker)
        nativeStopVulkan()
    }
}
