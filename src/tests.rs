//! This file answers one question: What does the patcher preserve, change, and refuse?
//! It provides: Small GGUF and VLP fixtures and checks of both writer paths.
//! Read order: Fixture builders, dequantization and writer checks, then admission tests.
//! Why this file exists: Real checkpoints are too large for these byte-level regression tests.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::export_lora::{run_export_lora, LoraDtype};
use crate::ggml_dequant::{
    bf16_to_f32, dequantize_row_to_f32, f16_to_f32, f32_to_bf16_rne, f32_to_f16, GGML_TYPE_BF16,
    GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};
use crate::gguf::{
    align_up, write_gguf_header_and_infos, write_zero_pad, GgufFile, GgufValue, WriteTensorSpec,
    GGUF_DEFAULT_ALIGNMENT,
};
use crate::patch_gguf::run_patch_gguf;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("wp_test_{tag}_{}_{}", std::process::id(), id));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn b64_encode(bytes: &[u8]) -> String {
    const ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = if chunk.len() > 1 { chunk[1] as usize } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as usize } else { 0 };
        out.push(ALPHA[b0 >> 2] as char);
        out.push(ALPHA[((b0 & 3) << 4) | (b1 >> 4)] as char);
        out.push(if chunk.len() > 1 { ALPHA[((b1 & 15) << 2) | (b2 >> 6)] as char } else { '=' });
        out.push(if chunk.len() > 2 { ALPHA[b2 & 63] as char } else { '=' });
    }
    out
}

fn f32s_to_b64(vals: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    b64_encode(&bytes)
}

fn write_vlp_file(path: &PathBuf, layer: u32, unit: u32, label: &str, gate: &[f32], up: &[f32], down: &[f32]) {
    let json = format!(
        "{{\n  \"version\": 2,\n  \"base_model\": \"test\",\n  \"description\": \"test\",\n  \"operations\": [{{\n    \"op\": \"program_ffn_neuron\",\n    \"layer\": {layer},\n    \"unit\": {unit},\n    \"label\": \"{label}\",\n    \"gate_row_b64\": \"{}\",\n    \"up_row_b64\": \"{}\",\n    \"down_col_b64\": \"{}\"\n  }}]\n}}\n",
        f32s_to_b64(gate),
        f32s_to_b64(up),
        f32s_to_b64(down),
    );
    std::fs::write(path, json).unwrap();
}

fn make_q4_k_block(d: f32, dmin: f32, scale0: u8, min0: u8, q_low: u8, q_high: u8) -> [u8; 144] {
    let mut b = [0u8; 144];
    b[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
    b[2..4].copy_from_slice(&f32_to_f16(dmin).to_le_bytes());
    b[4] = scale0 & 63;
    b[8] = min0 & 63;
    for l in 0..32 {
        b[16 + l] = (q_low & 0x0F) | ((q_high & 0x0F) << 4);
    }
    b
}

fn make_q6_k_block(d: f32, scale0: i8, q_val: i8) -> [u8; 210] {
    let mut b = [0u8; 210];
    let q_u = (q_val + 32) as u8;
    let ql_nibble = q_u & 0x0F;
    let qh_bits = (q_u >> 4) & 0x03;
    for l in 0..32 {
        b[l] = ql_nibble;
        b[128 + l] = qh_bits;
    }
    for s in 0..16 {
        b[192 + s] = scale0 as u8;
    }
    b[208..210].copy_from_slice(&f32_to_f16(d).to_le_bytes());
    b
}

fn build_synthetic_gguf(path: &PathBuf, n_embd: usize, n_ff: usize, quiet_slot: usize) {
    let kv = vec![
        ("general.architecture".to_string(), GgufValue::Str("qwen35".to_string())),
        ("general.alignment".to_string(), GgufValue::U32(32)),
    ];
    let g_bytes = (n_ff * (n_embd / 256) * 144) as u64;
    let d_bytes = (n_embd * (n_ff / 256) * 210) as u64;
    let norm_bytes = (n_embd * 4) as u64;

    let mut off = 0u64;
    let mut specs = Vec::new();
    for (name, dims, ty, nb) in [
        ("blk.0.attn_norm.weight", vec![n_embd as u64], GGML_TYPE_F32, norm_bytes),
        ("blk.0.ffn_gate.weight", vec![n_embd as u64, n_ff as u64], GGML_TYPE_Q4_K, g_bytes),
        ("blk.0.ffn_up.weight", vec![n_embd as u64, n_ff as u64], GGML_TYPE_Q4_K, g_bytes),
        ("blk.0.ffn_down.weight", vec![n_ff as u64, n_embd as u64], GGML_TYPE_Q6_K, d_bytes),
    ] {
        off = align_up(off, GGUF_DEFAULT_ALIGNMENT);
        specs.push(WriteTensorSpec { name: name.to_string(), dims, ggml_type: ty, offset: off, nbytes: nb });
        off += nb;
    }

    let mut w = BufWriter::new(File::create(path).unwrap());
    let data_off = write_gguf_header_and_infos(&mut w, &kv, &specs, GGUF_DEFAULT_ALIGNMENT).unwrap();
    let mut rel = 0u64;

    // 1. attn_norm
    for i in 0..n_embd {
        w.write_all(&((i as f32) * 0.25 + 1.0).to_le_bytes()).unwrap();
    }
    rel += norm_bytes;

    // 2 & 3. gate and up: all rows scale=2 except `quiet_slot` has scale=0 (zero norm!)
    for &is_up in &[false, true] {
        let spec = &specs[if is_up { 2 } else { 1 }];
        write_zero_pad(&mut w, spec.offset - rel).unwrap();
        rel = spec.offset;
        let loud = make_q4_k_block(0.5, 0.0, 2, 0, 3, 1);
        let quiet = make_q4_k_block(0.0, 0.0, 0, 0, 0, 0);
        for u in 0..n_ff {
            let blk = if u == quiet_slot { &quiet } else { &loud };
            for _ in 0..(n_embd / 256) {
                w.write_all(blk).unwrap();
            }
        }
        rel += g_bytes;
    }

    // 4. down: Q6_K
    write_zero_pad(&mut w, specs[3].offset - rel).unwrap();
    rel = specs[3].offset;
    let dblk = make_q6_k_block(0.25, 2, 4);
    for _j in 0..n_embd {
        for _ in 0..(n_ff / 256) {
            w.write_all(&dblk).unwrap();
        }
    }
    rel += d_bytes;
    let end_pad = align_up(data_off + rel, GGUF_DEFAULT_ALIGNMENT) - (data_off + rel);
    write_zero_pad(&mut w, end_pad).unwrap();
    w.flush().unwrap();
}

#[test]
fn test_f16_bf16_roundtrip_and_rne() {
    for &v in &[0.0f32, -0.0, 1.0, -2.5, 0.0001, 65504.0, 123.456] {
        let h = f32_to_f16(v);
        let back = f16_to_f32(h);
        assert!((v - back).abs() <= v.abs() * 1e-3 + 1e-6, "v={v} back={back}");
    }
    // Round-to-nearest-even tie check: 1.0 + 2^-8 (even mantissa -> rounds down), 1.0 + 3*2^-8 (odd -> rounds up)
    let even_tie = f32::from_bits(0x3F80_8000);
    assert_eq!(f32_to_bf16_rne(even_tie), 0x3F80);
    let odd_tie = f32::from_bits(0x3F81_8000);
    assert_eq!(f32_to_bf16_rne(odd_tie), 0x3F82);
    assert!((bf16_to_f32(0x3F80) - 1.0).abs() < 1e-7);
}

#[test]
fn test_dequant_q8_0_q4_k_q5_k_q6_k() {
    // Q8_0
    let mut q8 = [0u8; 34];
    q8[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
    q8[2] = (-4i8) as u8;
    q8[3] = 6i8 as u8;
    let mut out32 = [0.0f32; 32];
    dequantize_row_to_f32(GGML_TYPE_Q8_0, &q8, &mut out32).unwrap();
    assert!((out32[0] - (-2.0)).abs() < 1e-6);
    assert!((out32[1] - 3.0).abs() < 1e-6);

    // Q4_K
    let q4 = make_q4_k_block(0.5, 0.25, 2, 1, 5, 7);
    let mut out256 = [0.0f32; 256];
    dequantize_row_to_f32(GGML_TYPE_Q4_K, &q4, &mut out256).unwrap();
    assert!((out256[0] - (0.5 * 2.0 * 5.0 - 0.25 * 1.0)).abs() < 1e-5);
    assert!((out256[32] - 0.0).abs() < 1e-5);

    // Q5_K
    let mut q5 = [0u8; 176];
    q5[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
    q5[4] = 1; // sc0=1
    q5[16] = 1; // qh[0] bit 0 -> +16 on elem 0
    q5[48] = 3; // ql[0] low=3 -> 3+16=19
    dequantize_row_to_f32(GGML_TYPE_Q5_K, &q5, &mut out256).unwrap();
    assert!((out256[0] - 19.0).abs() < 1e-5);

    // Q6_K
    let q6 = make_q6_k_block(0.5, 3, -4);
    dequantize_row_to_f32(GGML_TYPE_Q6_K, &q6, &mut out256).unwrap();
    assert!((out256[0] - (0.5 * 3.0 * -4.0)).abs() < 1e-5);
}

#[test]
fn test_gguf_fail_closed_bad_magic_and_version() {
    let dir = temp_dir("bad_gguf");
    let bad_magic = dir.join("bad_magic.gguf");
    std::fs::write(&bad_magic, b"NOPE\x03\x00\x00\x00").unwrap();
    assert!(GgufFile::open(&bad_magic).is_err());

    let bad_ver = dir.join("bad_ver.gguf");
    std::fs::write(&bad_ver, b"GGUF\x02\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00").unwrap();
    let err = GgufFile::open(&bad_ver).unwrap_err();
    assert!(err.contains("unsupported GGUF version 2"), "err={err}");
}

#[test]
fn test_patch_gguf_promotion_verbatim_and_relocate() {
    let dir = temp_dir("patch_reloc");
    let base_gguf = dir.join("base.gguf");
    build_synthetic_gguf(&base_gguf, 256, 512, 19);

    let vlp1 = dir.join("p1.vlp");
    let vlp2 = dir.join("p2.vlp");
    let gate1 = vec![0.5f32; 256];
    let up1 = vec![-0.25f32; 256];
    let down1 = vec![1.5f32; 256];
    let gate2 = vec![-0.75f32; 256];
    let up2 = vec![0.125f32; 256];
    let down2 = vec![-2.0f32; 256];
    write_vlp_file(&vlp1, 0, 7, "n1", &gate1, &up1, &down1);
    write_vlp_file(&vlp2, 0, 7, "n2_colliding", &gate2, &up2, &down2);

    // 1. Collision MUST fail closed without --relocate
    let fail_out = dir.join("fail.gguf");
    let err = run_patch_gguf(&base_gguf, &fail_out, &[vlp1.clone(), vlp2.clone()], false, &[], None).unwrap_err();
    assert!(err.contains("collision"), "unexpected err: {err}");

    // 2. With --relocate, n2 must move to quiet slot 19
    let ok_out = dir.join("ok.gguf");
    let sum = run_patch_gguf(&base_gguf, &ok_out, &[vlp1.clone(), vlp2.clone()], true, &[], None).unwrap();
    assert_eq!(sum.untouched_tensors, 1);
    assert_eq!(sum.promoted_tensors, 3);
    assert_eq!(sum.relocations[0].assigned_unit, 7);
    assert!(!sum.relocations[0].relocated);
    assert_eq!(sum.relocations[1].assigned_unit, 19);
    assert!(sum.relocations[1].relocated);

    let base_parsed = GgufFile::open(&base_gguf).unwrap();
    let ok_parsed = GgufFile::open(&ok_out).unwrap();
    assert_eq!(ok_parsed.get_str("weightpatcher.applied_units"), Some("0:7,0:19"));
    assert_eq!(ok_parsed.find_tensor("blk.0.ffn_gate.weight").unwrap().ggml_type, GGML_TYPE_BF16);
    assert_eq!(ok_parsed.find_tensor("blk.0.ffn_down.weight").unwrap().ggml_type, GGML_TYPE_BF16);

    // Verify untouched attn_norm bytes are identical
    let mut bf = File::open(&base_gguf).unwrap();
    let mut of = File::open(&ok_out).unwrap();
    let bt = base_parsed.find_tensor("blk.0.attn_norm.weight").unwrap();
    let ot = ok_parsed.find_tensor("blk.0.attn_norm.weight").unwrap();
    let mut b_bytes = vec![0u8; bt.nbytes as usize];
    let mut o_bytes = vec![0u8; ot.nbytes as usize];
    bf.seek(SeekFrom::Start(base_parsed.data_offset + bt.offset)).unwrap();
    bf.read_exact(&mut b_bytes).unwrap();
    of.seek(SeekFrom::Start(ok_parsed.data_offset + ot.offset)).unwrap();
    of.read_exact(&mut o_bytes).unwrap();
    assert_eq!(b_bytes, o_bytes);

    // 3. Sequential patch onto ok_out targeting unit 7 without --relocate MUST also refuse
    let vlp3 = dir.join("p3.vlp");
    write_vlp_file(&vlp3, 0, 7, "n3", &gate1, &up1, &down1);
    let seq_err = run_patch_gguf(&ok_out, &dir.join("seq_fail.gguf"), &[vlp3], false, &[], None).unwrap_err();
    assert!(seq_err.contains("collision"), "unexpected seq err: {seq_err}");
}

#[test]
fn test_export_lora_exact_linear_equivalence() {
    let dir = temp_dir("lora_eq");
    let base_gguf = dir.join("base.gguf");
    build_synthetic_gguf(&base_gguf, 256, 512, 19);

    let vlp1 = dir.join("p1.vlp");
    let vlp2 = dir.join("p2.vlp");
    let gate1: Vec<f32> = (0..256).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let up1: Vec<f32> = (0..256).map(|i| ((i % 5) as f32) * 0.2 - 0.4).collect();
    let down1: Vec<f32> = (0..256).map(|i| ((i % 11) as f32) * 0.05).collect();
    let gate2: Vec<f32> = (0..256).map(|i| -0.2 + (i as f32) * 0.001).collect();
    let up2: Vec<f32> = (0..256).map(|i| 0.3 - (i as f32) * 0.001).collect();
    let down2: Vec<f32> = (0..256).map(|i| ((i % 3) as f32) - 1.0).collect();
    write_vlp_file(&vlp1, 0, 7, "n1", &gate1, &up1, &down1);
    write_vlp_file(&vlp2, 0, 19, "n2", &gate2, &up2, &down2);

    let patched_gguf = dir.join("patched.gguf");
    run_patch_gguf(&base_gguf, &patched_gguf, &[vlp1.clone(), vlp2.clone()], false, &[], None).unwrap();

    let lora_gguf = dir.join("adapter_f32.gguf");
    let sum = run_export_lora(&base_gguf, &lora_gguf, &[vlp1, vlp2], LoraDtype::F32, false, &[], None).unwrap();
    assert_eq!(sum.tensor_count, 6);
    assert!((sum.alpha - 2.0).abs() < 1e-6);

    let base_f = GgufFile::open(&base_gguf).unwrap();
    let patch_f = GgufFile::open(&patched_gguf).unwrap();
    let lora_f = GgufFile::open(&lora_gguf).unwrap();

    let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.013).sin()).collect();
    let w_base_g = read_f32_matrix(&base_gguf, &base_f, "blk.0.ffn_gate.weight");
    let w_patch_g = read_f32_matrix(&patched_gguf, &patch_f, "blk.0.ffn_gate.weight");
    let a_g = read_f32_matrix(&lora_gguf, &lora_f, "blk.0.ffn_gate.weight.lora_a");
    let b_g = read_f32_matrix(&lora_gguf, &lora_f, "blk.0.ffn_gate.weight.lora_b");

    // Verify y_base + B*(A*x) == y_patched for all 512 rows of ffn_gate
    let ax = matvec(&a_g, 2, 256, &x);
    let bax = matvec(&b_g, 512, 2, &ax);
    let y_base = matvec(&w_base_g, 512, 256, &x);
    let y_patch = matvec(&w_patch_g, 512, 256, &x);
    for u in 0..512 {
        let lhs = y_base[u] + bax[u];
        let rhs = y_patch[u];
        assert!((lhs - rhs).abs() < 0.05, "gate row {u} mismatch: lhs={lhs} rhs={rhs}");
    }
}

fn read_f32_matrix(path: &PathBuf, gguf: &GgufFile, name: &str) -> Vec<f32> {
    let t = gguf.find_tensor(name).unwrap();
    let ne0 = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let mut f = File::open(path).unwrap();
    f.seek(SeekFrom::Start(gguf.data_offset + t.offset)).unwrap();
    let row_bytes = (t.nbytes as usize) / rows;
    let mut raw = vec![0u8; row_bytes];
    let mut out = vec![0.0f32; rows * ne0];
    for r in 0..rows {
        f.read_exact(&mut raw).unwrap();
        dequantize_row_to_f32(t.ggml_type, &raw, &mut out[r * ne0..(r + 1) * ne0]).unwrap();
    }
    out
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
        .collect()
}

#[test]
fn v1_and_v2_have_the_same_neuron_program_but_unknown_versions_fail() {
    let dir = temp_dir("vlp_versions");
    let path = dir.join("known.vlp");
    write_vlp_file(&path, 55, 17408, "append", &[1.0], &[2.0], &[3.0]);
    let v2 = crate::vlp::load_vlp(&path).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, text.replace("\"version\": 2", "\"version\": 1")).unwrap();
    let v1 = crate::vlp::load_vlp(&path).unwrap();
    assert_eq!(v1.version, 1);
    assert_eq!(v1.ops.len(), 1);
    let (a, b) = (&v1.ops[0], &v2.ops[0]);
    assert_eq!((a.layer, a.unit), (b.layer, b.unit));
    assert_eq!((&a.gate_row, &a.up_row, &a.down_col), (&b.gate_row, &b.up_row, &b.down_col));
    std::fs::write(&path, text.replace("\"version\": 2", "\"version\": 3")).unwrap();
    assert!(crate::vlp::load_vlp(&path).unwrap_err().contains("unsupported .vlp version 3"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn both_writers_refuse_a_split_base_before_creating_output() {
    let dir = temp_dir("split");
    let base = dir.join("shard.gguf");
    let patch = dir.join("patch.vlp");
    let out = dir.join("out.gguf");
    let mut f = File::create(&base).unwrap();
    let kv = [("split.count".to_string(), GgufValue::U16(2))];
    write_gguf_header_and_infos(&mut f, &kv, &[], 32).unwrap();
    drop(f);
    let patches = [patch];
    let bake = run_patch_gguf(&base, &out, &patches, false, &[], None).unwrap_err();
    let lora = run_export_lora(&base, &out, &patches, LoraDtype::F16, false, &[], None).unwrap_err();
    assert_eq!(bake, lora);
    assert!(bake.contains("split.count=2"));
    assert!(!out.exists());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn output_and_receipt_cannot_truncate_a_hard_link_to_the_input() {
    let dir = temp_dir("output_alias");
    let input = dir.join("base.gguf");
    let alias = dir.join("write-here");
    std::fs::write(&input, b"original bytes").unwrap();
    std::fs::hard_link(&input, &alias).unwrap();
    assert!(crate::output::create_new(&alias).is_err());
    assert!(crate::output::write_new(&alias, b"receipt").is_err());
    assert_eq!(std::fs::read(&input).unwrap(), b"original bytes");
    std::fs::remove_dir_all(dir).unwrap();
}
