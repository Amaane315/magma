# Tensomic Magma — Architecture & Codebase Memory

- **Studio:** Tensomic | **App:** Magma | **Package:** `com.amaane.magma`
- **Native Lib:** `libmagma_engine.so` (`arm64-v8a`, Android 9–17+ / API 28–37+, 16KB page aligned)
- **Android Shell:** Zero-Kotlin pure framework `MainActivity.java` + R8 shrink
- **Rust Edition:** `2024` | **Crates:** `ash 0.38` (`std,loaded`), `jni 0.22`, `libc 0.2`
- **Current Stage:** `M1.6` (Persistent Pinned Work-Stealing Pool, Live `dlsym` ADPF + AThermal, 2-In-Flight Vulkan Swapchain, Live RSS/Thermal/ASCII Sparkline HUD, Zero-Wasted-Redraw Kernel Console)

## Crate Map
1. `engine/ve-hal`: ARM64 `cntvct_el0` timer, NEON FMA topology probe, `dlsym` ADPF (`APerformanceHintManager`) & `AThermalManager` (Android 9–17+ safe).
2. `engine/ve-diag`: 512-slot lock-free kernel ring buffer, `sigaction` crash blackbox, Rust panic hook, 120-frame FPS/1%-Low/P99/Jitter/RSS/Thermal/ASCII-graph monitor.
3. `engine/ve-mem`: O(1) TLSF Hot-RAM Arena (4 MiB) + Cold `tmp/` `mmap`/`DONTNEED`.
4. `engine/ve-sched`: Persistent Pinned All-Core Worker Pool + Lock-Free Dynamic Micro-Tile Work-Stealing.
5. `engine/ve-vulkan`: Vulkan 1.1+ probe + 2-in-flight Big-Core swapchain loop with ADPF work-duration reporting & per-slot `VkQueryPool` GPU timestamps.
6. `engine/ve-android`: `cdylib` (`libmagma_engine.so`) JNI bridge (`jni 0.22`).

## Exported JNI Symbols (`com.amaane.magma.MainActivity`)
- `Java_com_amaane_magma_MainActivity_nativeInitEngine`
- `Java_com_amaane_magma_MainActivity_nativeStartVulkan`
- `Java_com_amaane_magma_MainActivity_nativeStopVulkan`
- `Java_com_amaane_magma_MainActivity_nativeGetFpsHud`
- `Java_com_amaane_magma_MainActivity_nativeGetKernelConsole`
- `Java_com_amaane_magma_MainActivity_nativeGetKernelSeq`
- `Java_com_amaane_magma_MainActivity_nativeRunStressTest`
- `Java_com_amaane_magma_MainActivity_nativeClearConsole`
