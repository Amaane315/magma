# Tensomic Magma — Architecture & Codebase Memory

- **Studio:** Tensomic | **App:** Magma | **Package:** `com.amaane.magma`
- **Native Lib:** `libmagma_engine.so` (`arm64-v8a`, Android 9–17+ / API 28–37+, 16KB page aligned)
- **Android Shell:** Zero-Kotlin pure framework `MainActivity.java` + R8 shrink
- **Rust Edition:** `2024` | **Crates:** `ash 0.38` (`std,loaded`), `jni 0.22`, `libc 0.2`
- **Current Stage:** `M1.5` (Kernel-Grade Flight Recorder `ve-diag`, Hardware `vkCmdWriteTimestamp` GPU Profiler, 1% Low/P99/Flicker Monitor, Native `sigaction` Crash Blackbox)

## Verified Silicon Baseline (Adreno 619)
- CPU: 6x Little (1804 MHz, S_i=0.33, 8.3%) + 2x Big (2208 MHz, S_i=1.00, 25.2%)
- VE-MEM: 4MB TLSF Arena = 24 ns/op (0 B leaks), Cold tmp/ mmap+DONTNEED PASS
- VE-SCHED: All-8-Core Speedup = 3.14x (6/8 cores synced within 0.07ms; C3/C5 preempted by OS)
- GPU: Adreno 619 (Vulkan 1.1.128, Subgroup 64, FP16=true, AHB=true, YCbCr=true, DisplayTiming=true)

## Crate Map
1. `engine/ve-hal`: ARM64 `cntvct_el0` timer, NEON FMA topology probe, dynamic `dlsym` Android API probe.
2. `engine/ve-diag`: Lock-free 512-slot `dmesg`-style kernel ring buffer, async-signal-safe `sigaction` crash blackbox (`magma_last_crash.log`), Rust panic hook, 120-frame rolling FPS/1%-Low/P99/Jitter/Spike/Drop/Flicker analyzer.
3. `engine/ve-mem`: O(1) TLSF Hot-RAM Arena (4 MiB) + Cold `tmp/` `mmap`/`DONTNEED`.
4. `engine/ve-sched`: Heterogeneous All-Core Weighted Pool (`W_i = W * S_i / sum(S_j)`).
5. `engine/ve-vulkan`: Vulkan 1.1+ probe + Big-Core swapchain loop with hardware `VkQueryPool` GPU timestamps & sub-stage profiling.
6. `engine/ve-android`: `cdylib` (`libmagma_engine.so`) JNI bridge (`jni 0.22`).

## Exported JNI Symbols (`com.amaane.magma.MainActivity`)
- `Java_com_amaane_magma_MainActivity_nativeInitEngine`
- `Java_com_amaane_magma_MainActivity_nativeStartVulkan`
- `Java_com_amaane_magma_MainActivity_nativeStopVulkan`
- `Java_com_amaane_magma_MainActivity_nativeGetFpsHud`
- `Java_com_amaane_magma_MainActivity_nativeGetKernelConsole`
- `Java_com_amaane_magma_MainActivity_nativeRunStressTest`
- `Java_com_amaane_magma_MainActivity_nativeClearConsole`
