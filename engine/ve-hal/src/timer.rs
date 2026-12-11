#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn read_ticks() -> u64 {
    let cnt: u64;
    unsafe {
        core::arch::asm!(
            "isb",
            "mrs {0}, cntvct_el0",
            out(reg) cnt,
            options(nomem, nostack, preserves_flags),
        );
    }
    cnt
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn tick_freq_hz() -> u64 {
    let freq: u64;
    unsafe {
        core::arch::asm!(
            "mrs {0}, cntfrq_el0",
            out(reg) freq,
            options(nomem, nostack, preserves_flags),
        );
    }
    freq.max(1)
}

#[cfg(not(target_arch = "aarch64"))]
pub fn read_ticks() -> u64 {
    0
}

#[cfg(not(target_arch = "aarch64"))]
pub fn tick_freq_hz() -> u64 {
    1_000_000_000
}

#[inline(always)]
pub fn ticks_to_ns(delta_ticks: u64) -> u64 {
    let freq = tick_freq_hz() as u128;
    ((delta_ticks as u128) * 1_000_000_000u128 / freq) as u64
}
