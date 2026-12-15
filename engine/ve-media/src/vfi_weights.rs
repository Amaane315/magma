use std::collections::HashMap;

pub const MAGMA_VFI_V1_BIN: &[u8] = include_bytes!("../assets/magma_vfi_v1.bin");
pub const EXPECTED_TENSORS: usize = 94;
pub const EXPECTED_PARAMS: usize = 222_240;

#[derive(Clone, Copy, Debug, Default)]
pub struct LayerSpan {
    pub w_off: u32, // offset in uvec2 units (each uvec2 = 4 FP16 = 8 bytes)
    pub b_off: u32, // offset in uvec2 units
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DsBlockSpans {
    pub dw: LayerSpan,
    pub pw: LayerSpan,
}

#[derive(Clone, Debug)]
pub struct MagmaVfiWeights {
    pub data_u32: Vec<u32>, // 2 u32s per uvec2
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
fn f16_is_finite(bits: u16) -> bool {
    ((bits >> 10) & 0x1F) != 31
}

#[inline]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn pack2(a: u16, b: u16) -> u32 {
    (a as u32) | ((b as u32) << 16)
}

impl MagmaVfiWeights {
    pub fn load_embedded() -> Result<Self, String> {
        Self::parse_and_pack_fp16(MAGMA_VFI_V1_BIN)
    }

    pub fn parse_and_pack_fp16(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < 16 || &raw[0..4] != b"MVFI" {
            return Err("Invalid MVFI header".to_string());
        }
        let version = rd_u32(raw, 4);
        let num_tensors = rd_u32(raw, 8) as usize;
        let dtype = rd_u32(raw, 12);
        if version != 1 || dtype != 1 || num_tensors != EXPECTED_TENSORS {
            return Err(format!("Unsupported MVFI v={version} dtype={dtype} n={num_tensors}"));
        }

        let mut tensors: HashMap<String, ([u32; 4], Vec<u16>)> = HashMap::with_capacity(num_tensors);
        let mut pos = 16usize;
        let mut total_params = 0usize;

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
            let mut vals = Vec::with_capacity(raw_bytes / 2);
            for ch in raw[pos..pos + raw_bytes].chunks_exact(2) {
                let bits = u16::from_le_bytes([ch[0], ch[1]]);
                if !f16_is_finite(bits) {
                    return Err(format!("Non-finite FP16 weight in '{name}'"));
                }
                vals.push(bits);
            }
            total_params += vals.len();
            pos += pad_bytes;
            tensors.insert(name, (shape, vals));
        }

        if total_params != EXPECTED_PARAMS {
            return Err(format!("Param count {total_params} != {EXPECTED_PARAMS}"));
        }

        let mut data_u32: Vec<u32> = Vec::with_capacity(EXPECTED_PARAMS / 2);

        let pack_bias = |data: &mut Vec<u32>, bn: &str, oc: usize| -> Result<u32, String> {
            let (bs, bv) = tensors.get(bn).ok_or_else(|| format!("Missing {bn}"))?;
            if *bs != [oc as u32, 1, 1, 1] || oc % 4 != 0 {
                return Err(format!("Bad bias shape {bn}: {bs:?}"));
            }
            let off = (data.len() / 2) as u32;
            for g in 0..(oc / 4) {
                data.push(pack2(bv[g * 4], bv[g * 4 + 1]));
                data.push(pack2(bv[g * 4 + 2], bv[g * 4 + 3]));
            }
            Ok(off)
        };

        let pack_pw = |data: &mut Vec<u32>, prefix: &str, oc: usize, ic: usize| -> Result<LayerSpan, String> {
            let wn = format!("{prefix}.weight");
            let bn = format!("{prefix}.bias");
            let (ws, wv) = tensors.get(&wn).ok_or_else(|| format!("Missing {wn}"))?;
            if *ws != [oc as u32, ic as u32, 1, 1] || oc % 8 != 0 || ic % 4 != 0 {
                return Err(format!("Bad pw shape {wn}: {ws:?}"));
            }
            let w_off = (data.len() / 2) as u32;
            let oc8_cnt = oc / 8;
            let ic4_cnt = ic / 4;
            for oc8 in 0..oc8_cnt {
                for ic4 in 0..ic4_cnt {
                    for m in 0..8 {
                        let base = (oc8 * 8 + m) * ic + ic4 * 4;
                        data.push(pack2(wv[base], wv[base + 1]));
                        data.push(pack2(wv[base + 2], wv[base + 3]));
                    }
                }
            }
            let b_off = pack_bias(data, &bn, oc)?;
            Ok(LayerSpan { w_off, b_off })
        };

        let pack_c3 = |data: &mut Vec<u32>, prefix: &str, oc: usize, ic: usize| -> Result<LayerSpan, String> {
            let wn = format!("{prefix}.weight");
            let bn = format!("{prefix}.bias");
            let (ws, wv) = tensors.get(&wn).ok_or_else(|| format!("Missing {wn}"))?;
            if *ws != [oc as u32, ic as u32, 3, 3] || oc % 8 != 0 || ic % 4 != 0 {
                return Err(format!("Bad c3 shape {wn}: {ws:?}"));
            }
            let w_off = (data.len() / 2) as u32;
            let oc8_cnt = oc / 8;
            let ic4_cnt = ic / 4;
            for oc8 in 0..oc8_cnt {
                for k9 in 0..9 {
                    for ic4 in 0..ic4_cnt {
                        for m in 0..8 {
                            let c0 = ic4 * 4;
                            let o = oc8 * 8 + m;
                            let v0 = wv[(o * ic + c0) * 9 + k9];
                            let v1 = wv[(o * ic + c0 + 1) * 9 + k9];
                            let v2 = wv[(o * ic + c0 + 2) * 9 + k9];
                            let v3 = wv[(o * ic + c0 + 3) * 9 + k9];
                            data.push(pack2(v0, v1));
                            data.push(pack2(v2, v3));
                        }
                    }
                }
            }
            let b_off = pack_bias(data, &bn, oc)?;
            Ok(LayerSpan { w_off, b_off })
        };

        let pack_dw = |data: &mut Vec<u32>, prefix: &str, ch: usize| -> Result<LayerSpan, String> {
            let wn = format!("{prefix}.weight");
            let bn = format!("{prefix}.bias");
            let (ws, wv) = tensors.get(&wn).ok_or_else(|| format!("Missing {wn}"))?;
            if *ws != [ch as u32, 1, 3, 3] || ch % 4 != 0 {
                return Err(format!("Bad dw shape {wn}: {ws:?}"));
            }
            let w_off = (data.len() / 2) as u32;
            for g in 0..(ch / 4) {
                let c0 = g * 4;
                for k9 in 0..9 {
                    data.push(pack2(wv[c0 * 9 + k9], wv[(c0 + 1) * 9 + k9]));
                    data.push(pack2(wv[(c0 + 2) * 9 + k9], wv[(c0 + 3) * 9 + k9]));
                }
            }
            let b_off = pack_bias(data, &bn, ch)?;
            Ok(LayerSpan { w_off, b_off })
        };

        let pack_ds = |data: &mut Vec<u32>, p: &str, ch: usize| -> Result<DsBlockSpans, String> {
            let dw = pack_dw(data, &format!("{p}.dw"), ch)?;
            let pw = pack_pw(data, &format!("{p}.pw"), ch, ch)?;
            Ok(DsBlockSpans { dw, pw })
        };

        let enc_l0_in = pack_c3(&mut data_u32, "enc_l0_in", 24, 4)?;
        let enc_l0_b = [
            pack_ds(&mut data_u32, "enc_l0_b0", 24)?,
            pack_ds(&mut data_u32, "enc_l0_b1", 24)?,
        ];
        let enc_l1_in = pack_c3(&mut data_u32, "enc_l1_in", 48, 24)?;
        let enc_l1_b = [
            pack_ds(&mut data_u32, "enc_l1_b0", 48)?,
            pack_ds(&mut data_u32, "enc_l1_b1", 48)?,
        ];
        let enc_l2_in = pack_c3(&mut data_u32, "enc_l2_in", 96, 48)?;
        let enc_l2_b = [
            pack_ds(&mut data_u32, "enc_l2_b0", 96)?,
            pack_ds(&mut data_u32, "enc_l2_b1", 96)?,
            pack_ds(&mut data_u32, "enc_l2_b2", 96)?,
        ];
        let attn_q = pack_pw(&mut data_u32, "attn.q", 96, 100)?;
        let attn_k = pack_pw(&mut data_u32, "attn.k", 96, 100)?;
        let attn_v = pack_pw(&mut data_u32, "attn.v", 96, 100)?;
        let attn_out = pack_pw(&mut data_u32, "attn.out", 48, 96)?;
        let dec_l2_in = pack_pw(&mut data_u32, "dec_l2_in", 96, 288)?;
        let dec_l2_b = [
            pack_ds(&mut data_u32, "dec_l2_b0", 96)?,
            pack_ds(&mut data_u32, "dec_l2_b1", 96)?,
            pack_ds(&mut data_u32, "dec_l2_b2", 96)?,
            pack_ds(&mut data_u32, "dec_l2_b3", 96)?,
        ];
        let dec_l2_head = pack_pw(&mut data_u32, "dec_l2_head", 8, 96)?;
        let dec_l1_in = pack_pw(&mut data_u32, "dec_l1_in", 64, 104)?;
        let dec_l1_b = [
            pack_ds(&mut data_u32, "dec_l1_b0", 64)?,
            pack_ds(&mut data_u32, "dec_l1_b1", 64)?,
            pack_ds(&mut data_u32, "dec_l1_b2", 64)?,
        ];
        let dec_l1_head = pack_pw(&mut data_u32, "dec_l1_head", 8, 64)?;
        let dec_l0_in = pack_pw(&mut data_u32, "dec_l0_in", 32, 56)?;
        let dec_l0_b = [
            pack_ds(&mut data_u32, "dec_l0_b0", 32)?,
            pack_ds(&mut data_u32, "dec_l0_b1", 32)?,
            pack_ds(&mut data_u32, "dec_l0_b2", 32)?,
        ];
        let dec_l0_head = pack_pw(&mut data_u32, "dec_l0_head", 8, 32)?;

        Ok(Self {
            data_u32,
            enc_l0_in,
            enc_l0_b,
            enc_l1_in,
            enc_l1_b,
            enc_l2_in,
            enc_l2_b,
            attn_q,
            attn_k,
            attn_v,
            attn_out,
            dec_l2_in,
            dec_l2_b,
            dec_l2_head,
            dec_l1_in,
            dec_l1_b,
            dec_l1_head,
            dec_l0_in,
            dec_l0_b,
            dec_l0_head,
        })
    }
}
