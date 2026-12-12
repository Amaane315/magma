# Tensomic Magma — Architecture & Codebase Memory

- **Studio:** Tensomic | **App:** Magma | **Package:** `com.amaane.magma`
- **Native Lib:** `libmagma_engine.so` (`arm64-v8a`, Android 9–17+ / API 28–37+, 16KB page aligned)
- **Android Shell:** Zero-Kotlin pure framework `MainActivity.java` + R8 shrink
- **Rust Edition:** `2024` | **Crates:** `ash 0.38` (`std,loaded`), `jni 0.22`, `libc 0.2`
- **Current Stage:** `M2.5` (Kernel v2 Hardware Sensors + True Vulkan Pre-Rotation + Full Interactive Pro NLE Timeline + Live FX/3D Shader + Pure Rust MP4 SAF Importer)

## Verified Gates
- **M0:** Adreno 619 (Vulkan 1.1.128, Subgroup 64, FP16, AHB, YCbCr, DisplayTiming) + 2 Big / 6 Little topology PASS.
- **M1:** TLSF 4MB (`23ns/op`, 0 leaks), Cold `tmp/` PASS, All-8-Core Work-Stealing **`5.12x` speedup / `0.27ms` skew** PASS.
- **M2:** `AChoreographer` VSync locked `60.0 FPS` (`1%Low: 57.5`, `Spikes: 0`, `Drops: 0`, `Flicker: 0`, `ACQ: 0.13ms`, `Jit: ±0.28ms`) PASS.
- **M2.5 (Active):** Fixed 90° Android Vulkan pre-rotation (`IDENTITY/ROT90/ROT180/ROT270`), fixed pure GPU silicon timestamp (`wait_dst_stage_mask=TOP_OF_PIPE`), Kernel v2 live Big/Little MHz + °C + GPU% + PageFault watchdog, interactive multi-track NLE (Select/Trim/Move/Split/Delete/Undo/PinchZoom/FX-3D Inspector), and Pure Rust MP4 SAF box probe (`mvhd`/`tkhd`/`stss`/`stsz`).

## Exported JNI Symbols (`com.amaane.magma.MainActivity`)
- `Java_com_amaane_magma_MainActivity_nativeInitEngine`
- `Java_com_amaane_magma_MainActivity_nativeStartVulkan`
- `Java_com_amaane_magma_MainActivity_nativeStopVulkan`
- `Java_com_amaane_magma_MainActivity_nativeOnTouch`
- `Java_com_amaane_magma_MainActivity_nativeSetEngineMode`
- `Java_com_amaane_magma_MainActivity_nativeEditorAction`
- `Java_com_amaane_magma_MainActivity_nativeImportVideoFd`
- `Java_com_amaane_magma_MainActivity_nativeGetStatusBar`
- `Java_com_amaane_magma_MainActivity_nativeGetFpsHud`
- `Java_com_amaane_magma_MainActivity_nativeGetKernelConsole`
- `Java_com_amaane_magma_MainActivity_nativeGetKernelSeq`
- `Java_com_amaane_magma_MainActivity_nativeRunStressTest`
- `Java_com_amaane_magma_MainActivity_nativeClearConsole`
- `Java_com_amaane_magma_MainActivity_nativeDumpDiagnostics`
