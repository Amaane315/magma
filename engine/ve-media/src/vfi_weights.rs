use std::collections::HashMap;

pub const MAGMA_VFI_V1_BIN: &[u8] = include_bytes!("../assets/magma_vfi_v1.bin");
pub const EXPECTED_TENSORS: usize = 94;
pub const EXPECTED_PARAMS: usize = 222_240;

#[derive(Clone, Copy, Debug, Default)]
pub struct LayerSpan {
    pub w_off: u32,
    pub b_off: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DsBlockSpans {
    pub dw: LayerSpan,
    pub pw: LayerSpan,
}

#[derive(Clone, Debug)]
pub struct MagmaVfiWeights {
    pub data_f32: Vec<f32>,
    pub enc_l0_in: LayerSpan,
    pub enc_l0_b: [DsBlockSpans; 2],
    pub enc_l1_in: LayerSpan,
    pub enc_l1_b: [DsBlockSpans; 2],
    pub enc_l2_in: LayerSpan,
    pub enc_l2_b: [DsBlockSpans; 3],
    pub attn_q: LayerSpan,
    pub attn_k: LayerSpan,
    pub attn_v: LayerSpan,
    pub attn_out: LayerSpan,
    pub dec_l2_in: LayerSpan,
    pub dec_l2_b: [DsBlockSpans; 4],
    pub dec_l2_head: LayerSpan,
    pub dec_l1_in: LayerSpan,
    pub dec_l1_b: [DsBlockSpans; 3],
    pub dec_l1_head: LayerSpan,
    pub dec_l0_in: LayerSpan,
    pub dec_l0_b: [DsBlockSpans; 3],
    pub dec_l0_head: LayerSpan,
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

#[inline]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

impl MagmaVfiWeights {
    pub fn load_embedded() -> Result<Self, String> {
        Self::parse_mvfi(MAGMA_VFI_V1_BIN)
    }

    pub fn parse_mvfi(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < 16 || &raw[0..4] != b"MVFI" {
            return Err("Invalid MVFI header".to_string());
        }
        let version = rd_u32(raw, 4);
        let num_tensors = rd_u32(raw, 8) as usize;
        let dtype = rd_u32(raw, 12);
        if version != 1 || dtype != 1 || num_tensors != EXPECTED_TENSORS {
            return Err(format!("Unsupported MVFI v={version} dtype={dtype} n={num_tensors}"));
        }

        let mut data_f32 = Vec::with_capacity(EXPECTED_PARAMS);
        let mut index: HashMap<String, (u32, [u32; 4])> = HashMap::with_capacity(num_tensors);
        let mut pos = 16usize;

        for t in 0..num_tensors {
            if pos + 64 > raw.len() {
                return Err(format!("Truncated MVFI header #{t}"));
            }
            let nb = &raw[pos..pos + 32];
            let ne = nb.iter().position(|&c| c == 0).unwrap_or(32);
            let name = core::str::from_utf8(&nb[..ne])
                .map_err(|_| format!("Bad tensor name #{t}"))?
                .to_string();
            let shape = [
                rd_u32(raw, pos + 36),
                rd_u32(raw, pos + 40),
                rd_u32(raw, pos + 44),
                rd_u32(raw, pos + 48),
            ];
            let raw_bytes = rd_u32(raw, pos + 52) as usize;
            let pad_bytes = rd_u32(raw, pos + 56) as usize;
            pos += 64;

            if raw_bytes % 2 != 0 || pad_bytes < raw_bytes || pos + pad_bytes > raw.len() {
                return Err(format!("Corrupt MVFI payload '{name}'"));
            }
            let f32_off = data_f32.len() as u32;
            for ch in raw[pos..pos + raw_bytes].chunks_exact(2) {
                let v = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                if !v.is_finite() {
                    return Err(format!("Non-finite weight in '{name}'"));
                }
                data_f32.push(v);
            }
            pos += pad_bytes;
            index.insert(name, (f32_off, shape));
        }

        if data_f32.len() != EXPECTED_PARAMS {
            return Err(format!("Param count {} != {EXPECTED_PARAMS}", data_f32.len()));
        }

        let get_l = |prefix: &str, oc: u32, ic: u32, k: u32| -> Result<LayerSpan, String> {
            let wn = format!("{prefix}.weight");
            let bn = format!("{prefix}.bias");
            let &(w_off, ws) = index.get(&wn).ok_or_else(|| format!("Missing {wn}"))?;
            let &(b_off, bs) = index.get(&bn).ok_or_else(|| format!("Missing {bn}"))?;
            if ws != [oc, ic, k, k] || bs != [oc, 1, 1, 1] {
                return Err(format!("Shape mismatch on {prefix}: w={ws:?} b={bs:?}"));
            }
            Ok(LayerSpan { w_off, b_off })
        };
        let get_ds = |p: &str, ch: u32| -> Result<DsBlockSpans, String> {
            Ok(DsBlockSpans {
                dw: get_l(&format!("{p}.dw"), ch, 1, 3)?,
                pw: get_l(&format!("{p}.pw"), ch, ch, 1)?,
            })
        };

        Ok(Self {
            data_f32,
            enc_l0_in: get_l("enc_l0_in", 24, 4, 3)?,
            enc_l0_b: [get_ds("enc_l0_b0", 24)?, get_ds("enc_l0_b1", 24)?],
            enc_l1_in: get_l("enc_l1_in", 48, 24, 3)?,
            enc_l1_b: [get_ds("enc_l1_b0", 48)?, get_ds("enc_l1_b1", 48)?],
            enc_l2_in: get_l("enc_l2_in", 96, 48, 3)?,
            enc_l2_b: [get_ds("enc_l2_b0", 96)?, get_ds("enc_l2_b1", 96)?, get_ds("enc_l2_b2", 96)?],
            attn_q: get_l("attn.q", 96, 100, 1)?,
            attn_k: get_l("attn.k", 96, 100, 1)?,
            attn_v: get_l("attn.v", 96, 100, 1)?,
            attn_out: get_l("attn.out", 48, 96, 1)?,
            dec_l2_in: get_l("dec_l2_in", 96, 288, 1)?,
            dec_l2_b: [
                get_ds("dec_l2_b0", 96)?,
                get_ds("dec_l2_b1", 96)?,
                get_ds("dec_l2_b2", 96)?,
                get_ds("dec_l2_b3", 96)?,
            ],
            dec_l2_head: get_l("dec_l2_head", 8, 96, 1)?,
            dec_l1_in: get_l("dec_l1_in", 64, 104, 1)?,
            dec_l1_b: [get_ds("dec_l1_b0", 64)?, get_ds("dec_l1_b1", 64)?, get_ds("dec_l1_b2", 64)?],
            dec_l1_head: get_l("dec_l1_head", 8, 64, 1)?,
            dec_l0_in: get_l("dec_l0_in", 32, 56, 1)?,
            dec_l0_b: [get_ds("dec_l0_b0", 32)?, get_ds("dec_l0_b1", 32)?, get_ds("dec_l0_b2", 32)?],
            dec_l0_head: get_l("dec_l0_head", 8, 32, 1)?,
        })
    }
}
