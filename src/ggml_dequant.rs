//! Exact IEEE-754 float conversions (F16/BF16/F32) and GGML block metadata and row dequantization (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`).

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q4_1: u32 = 3;
pub const GGML_TYPE_Q5_0: u32 = 6;
pub const GGML_TYPE_Q5_1: u32 = 7;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q8_1: u32 = 9;
pub const GGML_TYPE_Q2_K: u32 = 10;
pub const GGML_TYPE_Q3_K: u32 = 11;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_Q8_K: u32 = 15;
pub const GGML_TYPE_BF16: u32 = 30;

pub fn ggml_type_name(t: u32) -> &'static str {
    match t {
        GGML_TYPE_F32 => "F32",
        GGML_TYPE_F16 => "F16",
        GGML_TYPE_Q4_0 => "Q4_0",
        GGML_TYPE_Q4_1 => "Q4_1",
        GGML_TYPE_Q5_0 => "Q5_0",
        GGML_TYPE_Q5_1 => "Q5_1",
        GGML_TYPE_Q8_0 => "Q8_0",
        GGML_TYPE_Q8_1 => "Q8_1",
        GGML_TYPE_Q2_K => "Q2_K",
        GGML_TYPE_Q3_K => "Q3_K",
        GGML_TYPE_Q4_K => "Q4_K",
        GGML_TYPE_Q5_K => "Q5_K",
        GGML_TYPE_Q6_K => "Q6_K",
        GGML_TYPE_Q8_K => "Q8_K",
        GGML_TYPE_BF16 => "BF16",
        _ => "UNKNOWN",
    }
}

/// Returns `(block_elements, block_bytes)` for known GGML types.
pub fn ggml_type_block_info(t: u32) -> Option<(usize, usize)> {
    match t {
        GGML_TYPE_F32 => Some((1, 4)),
        GGML_TYPE_F16 => Some((1, 2)),
        GGML_TYPE_Q4_0 => Some((32, 18)),
        GGML_TYPE_Q4_1 => Some((32, 20)),
        GGML_TYPE_Q5_0 => Some((32, 22)),
        GGML_TYPE_Q5_1 => Some((32, 24)),
        GGML_TYPE_Q8_0 => Some((32, 34)),
        GGML_TYPE_Q8_1 => Some((32, 36)),
        GGML_TYPE_Q2_K => Some((256, 84)),
        GGML_TYPE_Q3_K => Some((256, 110)),
        GGML_TYPE_Q4_K => Some((256, 144)),
        GGML_TYPE_Q5_K => Some((256, 176)),
        GGML_TYPE_Q6_K => Some((256, 210)),
        GGML_TYPE_Q8_K => Some((256, 292)),
        GGML_TYPE_BF16 => Some((1, 2)),
        _ => None,
    }
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
pub fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let frac = (h & 0x03FF) as u32;

    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127 - 14;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        if frac == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (frac << 13)
        }
    } else {
        let e = (exp as u32) + (127 - 15);
        sign | (e << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs_bits = bits & 0x7FFF_FFFF;

    if abs_bits > 0x7F80_0000 {
        let nan_payload = ((abs_bits >> 13) & 0x03FF) as u16;
        return sign | 0x7E00 | nan_payload.max(1);
    }
    if abs_bits >= 0x4780_0000 {
        return sign | 0x7C00;
    }
    if abs_bits < 0x3880_0000 {
        if abs_bits < 0x3300_0000 {
            return sign;
        }
        let exp = (abs_bits >> 23) as i32;
        let shift = 126 - exp;
        let mant = (abs_bits & 0x007F_FFFF) | 0x0080_0000;
        let half_way = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let rem = mant & rem_mask;
        let mut res = (mant >> shift) as u16;
        if rem > half_way || (rem == half_way && (res & 1) != 0) {
            res += 1;
        }
        return sign | res;
    }

    let exp = ((abs_bits >> 23) - (127 - 15)) as u16;
    let mant = abs_bits & 0x007F_FFFF;
    let lsb = (mant >> 13) & 1;
    let rounded = mant + 0x0FFF + lsb;
    if (rounded & 0x0080_0000) != 0 {
        let new_exp = exp + 1;
        if new_exp >= 0x1F {
            return sign | 0x7C00;
        }
        sign | (new_exp << 10)
    } else {
        sign | (exp << 10) | ((rounded >> 13) as u16)
    }
}

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Dequantize one row of `out.len()` elements from `raw_row` into `out`.
pub fn dequantize_row_to_f32(
    ggml_type: u32,
    raw_row: &[u8],
    out: &mut [f32],
) -> Result<(), String> {
    let k = out.len();
    match ggml_type {
        GGML_TYPE_F32 => {
            if raw_row.len() != k * 4 {
                return Err(format!("F32 row len mismatch: {} != {}", raw_row.len(), k * 4));
            }
            for (i, dst) in out.iter_mut().enumerate() {
                let off = i * 4;
                *dst = f32::from_le_bytes([
                    raw_row[off],
                    raw_row[off + 1],
                    raw_row[off + 2],
                    raw_row[off + 3],
                ]);
            }
            Ok(())
        }
        GGML_TYPE_F16 => {
            if raw_row.len() != k * 2 {
                return Err(format!("F16 row len mismatch: {} != {}", raw_row.len(), k * 2));
            }
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = f16_to_f32(read_u16_le(raw_row, i * 2));
            }
            Ok(())
        }
        GGML_TYPE_BF16 => {
            if raw_row.len() != k * 2 {
                return Err(format!("BF16 row len mismatch: {} != {}", raw_row.len(), k * 2));
            }
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = bf16_to_f32(read_u16_le(raw_row, i * 2));
            }
            Ok(())
        }
        GGML_TYPE_Q8_0 => dequant_q8_0(raw_row, out),
        GGML_TYPE_Q4_K => dequant_q4_k(raw_row, out),
        GGML_TYPE_Q5_K => dequant_q5_k(raw_row, out),
        GGML_TYPE_Q6_K => dequant_q6_k(raw_row, out),
        other => Err(format!(
            "unsupported GGML type for dequantization: {} ({})",
            other,
            ggml_type_name(other)
        )),
    }
}

fn dequant_q8_0(raw_row: &[u8], out: &mut [f32]) -> Result<(), String> {
    const QK: usize = 32;
    const BBYTES: usize = 34;
    if out.len() % QK != 0 {
        return Err(format!("Q8_0 row len {} not divisible by 32", out.len()));
    }
    let nb = out.len() / QK;
    if raw_row.len() != nb * BBYTES {
        return Err(format!("Q8_0 raw len {} != {}", raw_row.len(), nb * BBYTES));
    }
    for i in 0..nb {
        let blk = &raw_row[i * BBYTES..(i + 1) * BBYTES];
        let d = f16_to_f32(read_u16_le(blk, 0));
        let dst = &mut out[i * QK..(i + 1) * QK];
        for j in 0..QK {
            dst[j] = (blk[2 + j] as i8 as f32) * d;
        }
    }
    Ok(())
}

fn dequant_q4_k(raw_row: &[u8], out: &mut [f32]) -> Result<(), String> {
    const QK: usize = 256;
    const BBYTES: usize = 144;
    if out.len() % QK != 0 {
        return Err(format!("Q4_K row len {} not divisible by 256", out.len()));
    }
    let nb = out.len() / QK;
    if raw_row.len() != nb * BBYTES {
        return Err(format!("Q4_K raw len {} != {}", raw_row.len(), nb * BBYTES));
    }
    for i in 0..nb {
        let blk = &raw_row[i * BBYTES..(i + 1) * BBYTES];
        let d = f16_to_f32(read_u16_le(blk, 0));
        let min = f16_to_f32(read_u16_le(blk, 2));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let dst = &mut out[i * QK..(i + 1) * QK];

        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1_u) = get_scale_min_k4(is, scales);
            let (sc2, m2_u) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let m1 = min * (m1_u as f32);
            let d2 = d * (sc2 as f32);
            let m2 = min * (m2_u as f32);

            let ql = &qs[chunk * 32..(chunk + 1) * 32];
            let y_base = chunk * 64;
            for l in 0..32 {
                dst[y_base + l] = d1 * ((ql[l] & 0x0F) as f32) - m1;
                dst[y_base + 32 + l] = d2 * ((ql[l] >> 4) as f32) - m2;
            }
        }
    }
    Ok(())
}

fn dequant_q5_k(raw_row: &[u8], out: &mut [f32]) -> Result<(), String> {
    const QK: usize = 256;
    const BBYTES: usize = 176;
    if out.len() % QK != 0 {
        return Err(format!("Q5_K row len {} not divisible by 256", out.len()));
    }
    let nb = out.len() / QK;
    if raw_row.len() != nb * BBYTES {
        return Err(format!("Q5_K raw len {} != {}", raw_row.len(), nb * BBYTES));
    }
    for i in 0..nb {
        let blk = &raw_row[i * BBYTES..(i + 1) * BBYTES];
        let d = f16_to_f32(read_u16_le(blk, 0));
        let min = f16_to_f32(read_u16_le(blk, 2));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let dst = &mut out[i * QK..(i + 1) * QK];

        for chunk in 0..4 {
            let is = chunk * 2;
            let u1 = 1u8 << (2 * chunk);
            let u2 = 2u8 << (2 * chunk);
            let (sc1, m1_u) = get_scale_min_k4(is, scales);
            let (sc2, m2_u) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let m1 = min * (m1_u as f32);
            let d2 = d * (sc2 as f32);
            let m2 = min * (m2_u as f32);

            let ql = &qs[chunk * 32..(chunk + 1) * 32];
            let y_base = chunk * 64;
            for l in 0..32 {
                let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                dst[y_base + l] = d1 * (((ql[l] & 0x0F) + h1) as f32) - m1;
                dst[y_base + 32 + l] = d2 * (((ql[l] >> 4) + h2) as f32) - m2;
            }
        }
    }
    Ok(())
}

fn dequant_q6_k(raw_row: &[u8], out: &mut [f32]) -> Result<(), String> {
    const QK: usize = 256;
    const BBYTES: usize = 210;
    if out.len() % QK != 0 {
        return Err(format!("Q6_K row len {} not divisible by 256", out.len()));
    }
    let nb = out.len() / QK;
    if raw_row.len() != nb * BBYTES {
        return Err(format!("Q6_K raw len {} != {}", raw_row.len(), nb * BBYTES));
    }
    for i in 0..nb {
        let blk = &raw_row[i * BBYTES..(i + 1) * BBYTES];
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = f16_to_f32(read_u16_le(blk, 208));
        let dst = &mut out[i * QK..(i + 1) * QK];

        for half in 0..2 {
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];
            let y = &mut dst[half * 128..(half + 1) * 128];

            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i8 - 32;
                let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;

                y[l] = d * (sc[is] as i8 as f32) * (q1 as f32);
                y[l + 32] = d * (sc[is + 2] as i8 as f32) * (q2 as f32);
                y[l + 64] = d * (sc[is + 4] as i8 as f32) * (q3 as f32);
                y[l + 96] = d * (sc[is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
    Ok(())
}
