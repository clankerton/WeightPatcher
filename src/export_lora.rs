//! This file answers one question: How does a VLP become a llama.cpp adapter?
//! It provides: Delta extraction from the exact base and the GGUF LoRA writer.
//! Read order: Base validation, target reads, adapter factors, then file and receipt output.
//! Why this file exists: The adapter lets users try the edit without copying the model.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::ggml_dequant::{
    dequantize_row_to_f32, f32_to_f16, ggml_type_block_info, GGML_TYPE_F16, GGML_TYPE_F32,
};
use crate::gguf::{
    align_up, write_gguf_header_and_infos, write_zero_pad, GgufFile, GgufValue, WriteTensorSpec,
    GGUF_DEFAULT_ALIGNMENT,
};
use crate::json_b64::json_escape;
use crate::vlp::{
    format_applied_units_kv, load_vlp, resolve_slot_assignments, validate_ops_against_gguf,
    RelocationRecord, VlpOp,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraDtype {
    F16,
    F32,
}

impl LoraDtype {
    pub fn ggml_type(self) -> u32 {
        match self {
            LoraDtype::F16 => GGML_TYPE_F16,
            LoraDtype::F32 => GGML_TYPE_F32,
        }
    }

    pub fn elem_bytes(self) -> usize {
        match self {
            LoraDtype::F16 => 2,
            LoraDtype::F32 => 4,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            LoraDtype::F16 => "f16",
            LoraDtype::F32 => "f32",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExportLoraSummary {
    pub out_bytes: u64,
    pub tensor_count: usize,
    pub alpha: f32,
    pub relocations: Vec<RelocationRecord>,
    pub elapsed_secs: f64,
}

pub fn run_export_lora(
    base_path: &Path,
    out_path: &Path,
    vlp_paths: &[PathBuf],
    dtype: LoraDtype,
    relocate: bool,
    quiet_slots: &[u32],
    receipt_path: Option<&Path>,
) -> Result<ExportLoraSummary, String> {
    if vlp_paths.is_empty() {
        return Err("at least one --vlp patch is required".to_string());
    }

    let t0 = Instant::now();
    let gguf = GgufFile::open(base_path)?;
    gguf.require_unsplit_base()?;
    let arch = gguf
        .get_str("general.architecture")
        .ok_or_else(|| "base GGUF missing 'general.architecture'".to_string())?
        .to_string();

    let mut all_ops = Vec::new();
    for vp in vlp_paths {
        let patch = load_vlp(vp)?;
        all_ops.extend(patch.ops);
    }

    let layer_dims = validate_ops_against_gguf(&gguf, &all_ops)?;
    let mut base_file = File::open(base_path)
        .map_err(|e| format!("open '{}': {e}", base_path.display()))?;
    let (resolved, occupied) = resolve_slot_assignments(
        &mut base_file,
        &gguf,
        all_ops,
        &layer_dims,
        relocate,
        quiet_slots,
    )?;

    let mut by_layer: BTreeMap<u32, Vec<VlpOp>> = BTreeMap::new();
    let mut records = Vec::with_capacity(resolved.len());
    for (op, rec) in resolved {
        by_layer.entry(op.layer).or_default().push(op);
        records.push(rec);
    }

    let r_max = by_layer.values().map(|v| v.len()).max().unwrap_or(1);
    let alpha = r_max as f32;
    let alignment = GGUF_DEFAULT_ALIGNMENT;

    let mut kv = vec![
        ("general.type".to_string(), GgufValue::Str("adapter".to_string())),
        ("general.architecture".to_string(), GgufValue::Str(arch.clone())),
        ("adapter.type".to_string(), GgufValue::Str("lora".to_string())),
        ("adapter.lora.alpha".to_string(), GgufValue::F32(alpha)),
        (
            "weightpatcher.version".to_string(),
            GgufValue::Str(env!("CARGO_PKG_VERSION").to_string()),
        ),
        (
            "weightpatcher.applied_units".to_string(),
            GgufValue::Str(format_applied_units_kv(&occupied)),
        ),
    ];
    let _ = &mut kv;

    let mut specs: Vec<WriteTensorSpec> = Vec::new();
    let mut payloads: Vec<Vec<f32>> = Vec::new();
    let mut cur_off = 0u64;

    for (&layer, ops) in &by_layer {
        let (n_embd, n_ff) = layer_dims[&layer];
        let r = ops.len();
        let layer_scale = (r as f32) / (r_max as f32);

        let orig_gate = read_selected_rows(
            &mut base_file,
            &gguf,
            &format!("blk.{layer}.ffn_gate.weight"),
            n_embd,
            ops,
        )?;
        let orig_up = read_selected_rows(
            &mut base_file,
            &gguf,
            &format!("blk.{layer}.ffn_up.weight"),
            n_embd,
            ops,
        )?;
        let orig_down = read_down_columns(
            &mut base_file,
            &gguf,
            &format!("blk.{layer}.ffn_down.weight"),
            n_ff,
            n_embd,
            ops,
        )?;

        // 1. blk.{L}.ffn_gate.weight.lora_a: [n_embd, r]
        let mut gate_a = vec![0.0f32; r * n_embd];
        for (k, op) in ops.iter().enumerate() {
            for j in 0..n_embd {
                gate_a[k * n_embd + j] = op.gate_row[j] - orig_gate[k][j];
            }
        }
        push_tensor(&mut specs, &mut payloads, &mut cur_off, alignment, dtype,
            format!("blk.{layer}.ffn_gate.weight.lora_a"), vec![n_embd as u64, r as u64], gate_a);

        // 2. blk.{L}.ffn_gate.weight.lora_b: [r, n_ff]
        let mut gate_b = vec![0.0f32; n_ff * r];
        for (k, op) in ops.iter().enumerate() {
            gate_b[(op.unit as usize) * r + k] = layer_scale;
        }
        push_tensor(&mut specs, &mut payloads, &mut cur_off, alignment, dtype,
            format!("blk.{layer}.ffn_gate.weight.lora_b"), vec![r as u64, n_ff as u64], gate_b);

        // 3. blk.{L}.ffn_up.weight.lora_a: [n_embd, r]
        let mut up_a = vec![0.0f32; r * n_embd];
        for (k, op) in ops.iter().enumerate() {
            for j in 0..n_embd {
                up_a[k * n_embd + j] = op.up_row[j] - orig_up[k][j];
            }
        }
        push_tensor(&mut specs, &mut payloads, &mut cur_off, alignment, dtype,
            format!("blk.{layer}.ffn_up.weight.lora_a"), vec![n_embd as u64, r as u64], up_a);

        // 4. blk.{L}.ffn_up.weight.lora_b: [r, n_ff]
        let mut up_b = vec![0.0f32; n_ff * r];
        for (k, op) in ops.iter().enumerate() {
            up_b[(op.unit as usize) * r + k] = layer_scale;
        }
        push_tensor(&mut specs, &mut payloads, &mut cur_off, alignment, dtype,
            format!("blk.{layer}.ffn_up.weight.lora_b"), vec![r as u64, n_ff as u64], up_b);

        // 5. blk.{L}.ffn_down.weight.lora_a: [n_ff, r]
        let mut down_a = vec![0.0f32; r * n_ff];
        for (k, op) in ops.iter().enumerate() {
            down_a[k * n_ff + (op.unit as usize)] = 1.0;
        }
        push_tensor(&mut specs, &mut payloads, &mut cur_off, alignment, dtype,
            format!("blk.{layer}.ffn_down.weight.lora_a"), vec![n_ff as u64, r as u64], down_a);

        // 6. blk.{L}.ffn_down.weight.lora_b: [r, n_embd]
        let mut down_b = vec![0.0f32; n_embd * r];
        for (k, op) in ops.iter().enumerate() {
            for j in 0..n_embd {
                down_b[j * r + k] = (op.down_col[j] - orig_down[k][j]) * layer_scale;
            }
        }
        push_tensor(&mut specs, &mut payloads, &mut cur_off, alignment, dtype,
            format!("blk.{layer}.ffn_down.weight.lora_b"), vec![r as u64, n_embd as u64], down_b);
    }

    let out_file = crate::output::create_new(out_path)?;
    let mut w = BufWriter::with_capacity(1024 * 1024, out_file);
    let data_offset = write_gguf_header_and_infos(&mut w, &kv, &specs, alignment)?;

    let mut written_rel = 0u64;
    for (spec, data) in specs.iter().zip(payloads.iter()) {
        let pad = spec.offset - written_rel;
        write_zero_pad(&mut w, pad)?;
        written_rel += pad;
        match dtype {
            LoraDtype::F16 => {
                let mut bytes = Vec::with_capacity(data.len() * 2);
                for &v in data {
                    bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
                w.write_all(&bytes)
                    .map_err(|e| format!("write '{}': {e}", spec.name))?;
            }
            LoraDtype::F32 => {
                let mut bytes = Vec::with_capacity(data.len() * 4);
                for &v in data {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                w.write_all(&bytes)
                    .map_err(|e| format!("write '{}': {e}", spec.name))?;
            }
        }
        written_rel += spec.nbytes;
    }

    let final_pad = align_up(data_offset + written_rel, alignment) - (data_offset + written_rel);
    write_zero_pad(&mut w, final_pad)?;
    w.flush().map_err(|e| format!("flush '{}': {e}", out_path.display()))?;
    drop(w);

    let out_bytes = std::fs::metadata(out_path)
        .map_err(|e| format!("stat '{}': {e}", out_path.display()))?
        .len();
    let elapsed_secs = t0.elapsed().as_secs_f64();

    let summary = ExportLoraSummary {
        out_bytes,
        tensor_count: specs.len(),
        alpha,
        relocations: records,
        elapsed_secs,
    };

    if let Some(rp) = receipt_path {
        write_lora_receipt(rp, base_path, out_path, &arch, dtype, &occupied, &summary)?;
    }
    Ok(summary)
}

#[allow(clippy::too_many_arguments)]
fn push_tensor(
    specs: &mut Vec<WriteTensorSpec>,
    payloads: &mut Vec<Vec<f32>>,
    cur_off: &mut u64,
    alignment: u64,
    dtype: LoraDtype,
    name: String,
    dims: Vec<u64>,
    data: Vec<f32>,
) {
    let nbytes = (data.len() * dtype.elem_bytes()) as u64;
    *cur_off = align_up(*cur_off, alignment);
    specs.push(WriteTensorSpec {
        name,
        dims,
        ggml_type: dtype.ggml_type(),
        offset: *cur_off,
        nbytes,
    });
    *cur_off += nbytes;
    payloads.push(data);
}

fn read_selected_rows(
    base_file: &mut File,
    gguf: &GgufFile,
    tensor_name: &str,
    n_embd: usize,
    ops: &[VlpOp],
) -> Result<Vec<Vec<f32>>, String> {
    let t = gguf
        .find_tensor(tensor_name)
        .ok_or_else(|| format!("missing tensor '{tensor_name}'"))?;
    let (be, bb) = ggml_type_block_info(t.ggml_type)
        .ok_or_else(|| format!("unsupported quant type {} on '{tensor_name}'", t.ggml_type))?;
    let row_bytes = (n_embd / be) * bb;
    let mut raw = vec![0u8; row_bytes];
    let mut out = Vec::with_capacity(ops.len());
    for op in ops {
        let off = gguf.data_offset + t.offset + (op.unit as u64) * (row_bytes as u64);
        base_file
            .seek(SeekFrom::Start(off))
            .map_err(|e| format!("seek '{tensor_name}': {e}"))?;
        base_file
            .read_exact(&mut raw)
            .map_err(|e| format!("read '{tensor_name}' row {}: {e}", op.unit))?;
        let mut row = vec![0.0f32; n_embd];
        dequantize_row_to_f32(t.ggml_type, &raw, &mut row)?;
        out.push(row);
    }
    Ok(out)
}

fn read_down_columns(
    base_file: &mut File,
    gguf: &GgufFile,
    tensor_name: &str,
    n_ff: usize,
    n_embd: usize,
    ops: &[VlpOp],
) -> Result<Vec<Vec<f32>>, String> {
    let t = gguf
        .find_tensor(tensor_name)
        .ok_or_else(|| format!("missing tensor '{tensor_name}'"))?;
    let (be, bb) = ggml_type_block_info(t.ggml_type)
        .ok_or_else(|| format!("unsupported quant type {} on '{tensor_name}'", t.ggml_type))?;
    let row_bytes = (n_ff / be) * bb;
    let mut raw = vec![0u8; row_bytes];
    let mut row = vec![0.0f32; n_ff];
    let mut cols = vec![vec![0.0f32; n_embd]; ops.len()];

    base_file
        .seek(SeekFrom::Start(gguf.data_offset + t.offset))
        .map_err(|e| format!("seek '{tensor_name}': {e}"))?;
    for j in 0..n_embd {
        base_file
            .read_exact(&mut raw)
            .map_err(|e| format!("read '{tensor_name}' row {j}: {e}"))?;
        dequantize_row_to_f32(t.ggml_type, &raw, &mut row)?;
        for (k, op) in ops.iter().enumerate() {
            cols[k][j] = row[op.unit as usize];
        }
    }
    Ok(cols)
}

fn write_lora_receipt(
    path: &Path,
    base_path: &Path,
    out_path: &Path,
    arch: &str,
    dtype: LoraDtype,
    occupied: &HashSet<(u32, u32)>,
    summary: &ExportLoraSummary,
) -> Result<(), String> {
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str("  \"command\": \"export-lora\",\n");
    s.push_str(&format!("  \"architecture\": {},\n", json_escape(arch)));
    s.push_str(&format!("  \"dtype\": {},\n", json_escape(dtype.name())));
    s.push_str(&format!("  \"base_path\": {},\n", json_escape(&base_path.display().to_string())));
    s.push_str(&format!("  \"out_path\": {},\n", json_escape(&out_path.display().to_string())));
    s.push_str(&format!("  \"out_bytes\": {},\n", summary.out_bytes));
    s.push_str(&format!("  \"tensor_count\": {},\n", summary.tensor_count));
    s.push_str(&format!("  \"alpha\": {:.1},\n", summary.alpha));
    s.push_str(&format!(
        "  \"applied_units\": {},\n",
        json_escape(&format_applied_units_kv(occupied))
    ));
    s.push_str(&format!("  \"elapsed_secs\": {:.3},\n", summary.elapsed_secs));
    s.push_str("  \"assignments\": [\n");
    for (idx, r) in summary.relocations.iter().enumerate() {
        let comma = if idx + 1 < summary.relocations.len() { "," } else { "" };
        let qstr = match r.quietness_score {
            Some(q) => format!("{q:.6}"),
            None => "null".to_string(),
        };
        s.push_str(&format!(
            "    {{\"source_patch\": {}, \"label\": {}, \"layer\": {}, \"requested_unit\": {}, \"assigned_unit\": {}, \"relocated\": {}, \"quietness_score\": {}}}{}\n",
            json_escape(&r.source_patch),
            json_escape(&r.label),
            r.layer,
            r.requested_unit,
            r.assigned_unit,
            r.relocated,
            qstr,
            comma
        ));
    }
    s.push_str("  ]\n}\n");
    crate::output::write_new(path, s.as_bytes())
}
