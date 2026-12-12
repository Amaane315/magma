# Tensomic Magma — Architecture & Codebase Memory

- **Studio:** Tensomic | **App:** Magma | **Package:** `com.amaane.magma`
- **Native Lib:** `libmagma_engine.so` (`arm64-v8a`, Android 9–17+ / API 28–37+, 16KB page aligned)
- **Android Shell:** Zero-Kotlin pure framework `MainActivity.java` + R8 shrink
- **Rust Edition:** `2024` | **Crates:** `ash 0.38` (`std,loaded`), `jni 0.22`, `libc 0.2`
- **Current Stage:** `M2` (1-Draw-Call Vulkan SDF UI + Interactive Timeline Scrubbing + `AChoreographer` VSync Pacing + Engine 1/2 Switcher)

## Verified Gates
- **M0:** Adreno 619 (Vulkan 1.1.128, Subgroup 64, FP16, AHB, YCbCr, DisplayTiming) + 2 Big / 6 Little topology PASS.
- **M1:** TLSF 4MB (`24ns/op`, 0 leaks), Cold `tmp/` mmap+DONTNEED PASS, All-8-Core Work-Stealing **`5.09x` speedup / `0.27ms` skew** PASS.
- **M1.5/M1.6:** Kernel Flight-Recorder Console + `sigaction` crash blackbox + `VkQueryPool` GPU timestamps PASS.
- **M2 (Active):** Pure Vulkan SPIR-V 1-draw-call SDF UI (`sdf_ui.vert`/`frag`), `AChoreographer` VSync pacing, touch scrubbing, Engine 1 (`IDLE` 0-FPS) <-> Engine 2 (`LIVE` VSync).

## Exported JNI Symbols (`com.amaane.magma.MainActivity`)
- `Java_com_amaane_magma_MainActivity_nativeInitEngine`
- `Java_com_amaane_magma_MainActivity_nativeStartVulkan`
- `Java_com_amaane_magma_MainActivity_nativeStopVulkan`
- `Java_com_amaane_magma_MainActivity_nativeOnTouch`
- `Java_com_amaane_magma_MainActivity_nativeSetEngineMode`
- `Java_com_amaane_magma_MainActivity_nativeGetFpsHud`
- `Java_com_amaane_magma_MainActivity_nativeGetKernelConsole`
- `Java_com_amaane_magma_MainActivity_nativeGetKernelSeq`
- `Java_com_amaane_magma_MainActivity_nativeRunStressTest`
- `Java_com_amaane_magma_MainActivity_nativeClearConsole`
