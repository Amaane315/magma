# Tensomic Magma — Architecture & Codebase Memory

- **Studio:** Tensomic | **App:** Magma | **Package:** `com.amaane.magma`
- **Native Lib:** `libmagma_engine.so` (`arm64-v8a`, Android 9–17+ / API 28–37+, 16KB page aligned)
- **Android Shell:** Zero-Kotlin pure framework `MainActivity.java` + R8 shrink
- **Rust Edition:** `2024` | **Crates:** `ash 0.38` (`std,loaded`), `jni 0.22`, `libc 0.2`
- **Current Stage:** `M2.8` (iOS-Grade Deferred Boot, `smaps_rollup` `phys_footprint` Accounting, Zero-Discard FP16 Shader, Two-Phase Ready All-Core Scheduler, Kernel v3 Auto-Bottleneck Diagnostics, Single-Line Studio Header & Shader-Rendered Track/Tool Labels)

## Exported JNI Symbols (`com.amaane.magma.MainActivity`)
- `Java_com_amaane_magma_MainActivity_nativeInitEngine`
- `Java_com_amaane_magma_MainActivity_nativeStartVulkan`
- `Java_com_amaane_magma_MainActivity_nativeStopVulkan`
- `Java_com_amaane_magma_MainActivity_nativeOnTouch`
- `Java_com_amaane_magma_MainActivity_nativeSetEngineMode`
- `Java_com_amaane_magma_MainActivity_nativeEditorAction`
- `Java_com_amaane_magma_MainActivity_nativeImportVideoFd`
- `Java_com_amaane_magma_MainActivity_nativeOnTrimMemory`
- `Java_com_amaane_magma_MainActivity_nativeGetStatusBar`
- `Java_com_amaane_magma_MainActivity_nativeGetFpsHud`
- `Java_com_amaane_magma_MainActivity_nativeGetKernelConsole`
- `Java_com_amaane_magma_MainActivity_nativeGetKernelSeq`
- `Java_com_amaane_magma_MainActivity_nativeRunStressTest`
- `Java_com_amaane_magma_MainActivity_nativeClearConsole`
- `Java_com_amaane_magma_MainActivity_nativeDumpDiagnostics`
