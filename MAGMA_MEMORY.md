# Tensomic Magma — Architecture & Codebase Memory

- **Studio:** Tensomic | **App:** Magma | **Package:** `com.amaane.magma`
- **Native Lib:** `libmagma_engine.so` (`arm64-v8a`, Android 9–17+ / API 28–37+, 16KB page aligned)
- **Android Shell:** Zero-Kotlin pure framework `MainActivity.java` + R8 shrink (Sub-500KB APK)
- **Rust Edition:** `2024` | **Crates:** `ash 0.38` (`std,loaded` only), `jni 0.22`, `libc 0.2`
- **Current Stage:** `M1` (Size & Android 9–17+ Hardening + `ve-mem` TLSF/Cold-tmp + `ve-sched` All-Core Weighted Pool)

## Verified Silicon Baseline (Adreno 619)
- CPU: 6x Little (1804 MHz, S_i=0.33, 8.4%) + 2x Big (2208 MHz, S_i=1.00, 25.6%)
- GPU: Adreno 619 (Vulkan 1.1.128, Subgroup 64, FP16=true, AHB=true, YCbCr=true, DisplayTiming=true, MemBudget=false)

## Crate Map
1. `engine/ve-hal`: ARM64 `cntvct_el0` ASM timer, NEON FMA empirical Big/LITTLE probe, dynamic `dlsym` Android 9–17+ API probe.
2. `engine/ve-mem`: O(1) TLSF Hot-RAM Arena (4 MiB slab), Cold `tmp/` `mmap` + `MADV_DONTNEED`/`POSIX_FADV_DONTNEED`, `/proc/meminfo` RAM cap.
3. `engine/ve-sched`: Heterogeneous All-Core Pinned Worker Pool (`W_i = W * S_i / sum(S_j)`) + live skew/speedup benchmark.
4. `engine/ve-vulkan`: Vulkan 1.1+ capability probe + Big-Core pinned swapchain loop.
5. `engine/ve-android`: `cdylib` (`libmagma_engine.so`) using `jni 0.22` (`EnvUnowned`).

## Exported JNI Symbols (`com.amaane.magma.MainActivity`)
- `Java_com_amaane_magma_MainActivity_nativeInitM1`
- `Java_com_amaane_magma_MainActivity_nativeStartVulkan`
- `Java_com_amaane_magma_MainActivity_nativeStopVulkan`
- `Java_com_amaane_magma_MainActivity_nativeGetTelemetry`
