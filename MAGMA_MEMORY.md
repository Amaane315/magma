# Tensomic Magma — Architecture & Codebase Memory

- **Studio:** Tensomic
- **App Name:** Magma
- **Package ID:** `com.amaane.magma`
- **Native Shared Lib:** `libmagma_engine.so` (`arm64-v8a`, Android API 29+)
- **Rust Edition:** `2024` (Latest Stable)
- **Verified Crates:** `ash = "0.38"`, `jni = "0.22"` (`0.22.4`), `libc = "0.2"`
- **Current Stage:** `M0` (Foundation + Silicon HAL Probe + Live Vulkan + Persistent Signing CI)

## Milestones
- **M0 (Active):** Silicon Probe (`cntvct_el0` ASM timer, empirical Big/LITTLE NEON FMA weights, Vulkan 1.1+ Subgroup/FP16/TBDR/AHB/YCbCr probe) + Big-Core pinned Swapchain loop.
- **M1:** `ve-mem` (O(1) TLSF Hot-RAM + Cold `tmp/` `mmap` `POSIX_FADV_DONTNEED`) + `ve-sched` (All-Core Work-Stealing $W_i = W \cdot S_i / \sum S_j$) + `ve-adb` (Wireless ADB Optimize Mode + auto-restore).
- **M2:** Zero-overhead 1-draw-call Vulkan SDF UI + Telemetry HUD + Engine 1/2 Switcher.
- **M3:** Zero-copy VPU (`AMediaCodec` -> `AImageReader` -> `AHardwareBuffer` -> Vulkan YCbCr) + MP4 `stss` indexer + 720p Short-GOP proxy.
- **M4:** Frostbite FrameGraph + FP16 TBDR Single-Pass Uber-Shader + 2D/3D (`glam`/`gltf`) + Auto-Flatten cache.
- **M5:** `AAudio` MMAP Exclusive + ARM64 NEON ASM audio mixer/waveform + Audio-Master sync.
- **M6:** 5-Stage Heterogeneous Pipelined Native 2K/4K Export + exact PTS bridge + `AThermal` PID lock.

## Exported JNI Symbols (`com.amaane.magma.MainActivity`)
- `Java_com_amaane_magma_MainActivity_nativeProbeHardware`
- `Java_com_amaane_magma_MainActivity_nativeStartVulkan`
- `Java_com_amaane_magma_MainActivity_nativeStopVulkan`
- `Java_com_amaane_magma_MainActivity_nativeGetTelemetry`

## Strict Allowed ELF `NEEDED` Libraries
`libc.so`, `libm.so`, `libdl.so`, `liblog.so`, `libandroid.so`, `libvulkan.so`, `libmediandk.so`, `libaaudio.so`
