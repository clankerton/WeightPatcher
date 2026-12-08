//! This file answers one question: How does a VLP edit become a standalone GGUF?
//! It provides: Unchanged tensor streaming and BF16 output for the edited matrices.
//! Read order: Target discovery, layout and copy loop, then row writers and receipt.
//! Why this file exists: A separate model file can carry the edit without an adapter loader.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::ggml_dequant::{
    dequantize_row_to_f32, f32_to_bf16_rne, ggml_type_block_info, ggml_type_name, GGML_TYPE_BF16,
};
use crate::gguf::{
    align_up, set_or_append_kv, write_gguf_header_and_infos, write_zero_pad, GgufFile, GgufValue,
    WriteTensorSpec,
};
use crate::json_b64::json_escape;
use crate::vlp::{
    format_applied_units_kv, load_vlp, resolve_slot_assignments, validate_ops_against_gguf,
    RelocationRecord, VlpOp,
};

#[derive(Debug, Clone)]
pub struct PatchGgufSummary {
    pub base_bytes: u64,
    pub out_bytes: u64,
    pub untouched_tensors: usize,
    pub promoted_tensors: usize,
    pub relocations: Vec<RelocationRecord>,
    pub elapsed_secs: f64,
}

enum TargetRole {
    Gate(u32),
    Up(u32),
    Down(u32),
}

fn parse_target_role(name: &str, patched_layers: &BTreeSet<u32>) -> Option<TargetRole> {
    let rest = name.strip_prefix("blk.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
    let layer: u32 = layer_str.parse().ok()?;
    if !patched_layers.contains(&layer) {
        return None;
    }
    match suffix {
        "ffn_gate.weight" => Some(TargetRole::Gate(layer)),
        "ffn_up.weight" => Some(TargetRole::Up(layer)),
        "ffn_down.weight" => Some(TargetRole::Down(layer)),
        _ => None,
    }
}

pub fn run_patch_gguf(
    base_path: &Path,
    out_path: &Path,
    vlp_paths: &[PathBuf],
    relocate: bool,
    quiet_slots: &[u32],
    receipt_path: Option<&Path>,
) -> Result<PatchGgufSummary, String> {
    if vlp_paths.is_empty() {
        return Err("at least one --vlp patch is required".to_string());
    }
    if base_path == out_path {
        return Err("--out must differ from --base".to_string());
    }

    let t0 = Instant::now();
    let gguf = GgufFile::open(base_path)?;
    gguf.require_unsplit_base()?;
    let base_bytes = std::fs::metadata(base_path)
        .map_err(|e| format!("stat '{}': {e}", base_path.display()))?
        .len();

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

    let mut patched_layers: BTreeSet<u32> = BTreeSet::new();
    let mut ops_by_layer_unit: HashMap<(u32, u32), VlpOp> = HashMap::new();
    let mut ops_by_layer: HashMap<u32, Vec<VlpOp>> = HashMap::new();
    let mut records = Vec::with_capacity(resolved.len());
    for (op, rec) in resolved {
        patched_layers.insert(op.layer);
        ops_by_layer_unit.insert((op.layer, op.unit), op.clone());
        ops_by_layer.entry(op.layer).or_default().push(op);
        records.push(rec);
    }

    let mut out_kv = gguf.kv.clone();
    set_or_append_kv(
        &mut out_kv,
        "weightpatcher.version",
        GgufValue::Str(env!("CARGO_PKG_VERSION").to_string()),
    );
    set_or_append_kv(
        &mut out_kv,
        "weightpatcher.applied_units",
        GgufValue::Str(format_applied_units_kv(&occupied)),
    );
    let layers_str = patched_layers
        .iter()
        .map(|l| l.to_string())
        .collect::<Vec<_>>()
        .join(",");
    set_or_append_kv(
        &mut out_kv,
        "weightpatcher.patched_layers",
        GgufValue::Str(layers_str),
    );

    let mut out_specs = Vec::with_capacity(gguf.tensors.len());
    let mut cur_off = 0u64;
    let mut untouched_tensors = 0usize;
    let mut promoted_tensors = 0usize;

    for t in &gguf.tensors {
        let is_target = parse_target_role(&t.name, &patched_layers).is_some();
        let (out_type, out_nbytes) = if is_target {
            promoted_tensors += 1;
            let elems: u64 = t.dims.iter().copied().product();
            (GGML_TYPE_BF16, elems * 2)
        } else {
            untouched_tensors += 1;
            (t.ggml_type, t.nbytes)
        };
        cur_off = align_up(cur_off, gguf.alignment);
        out_specs.push(WriteTensorSpec {
            name: t.name.clone(),
            dims: t.dims.clone(),
            ggml_type: out_type,
            offset: cur_off,
            nbytes: out_nbytes,
        });
        cur_off += out_nbytes;
    }

    let out_file = crate::output::create_new(out_path)?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, out_file);
    let out_data_offset = write_gguf_header_and_infos(&mut w, &out_kv, &out_specs, gguf.alignment)?;

    let mut copy_buf = vec![0u8; 8 * 1024 * 1024];
    let mut written_rel = 0u64;

    for (src, dst) in gguf.tensors.iter().zip(out_specs.iter()) {
        let pad = dst.offset - written_rel;
        write_zero_pad(&mut w, pad)?;
        written_rel += pad;

        match parse_target_role(&src.name, &patched_layers) {
            None => {
                base_file
                    .seek(SeekFrom::Start(gguf.data_offset + src.offset))
                    .map_err(|e| format!("seek '{}': {e}", src.name))?;
                let mut rem = src.nbytes;
                while rem > 0 {
                    let take = (rem as usize).min(copy_buf.len());
                    base_file
                        .read_exact(&mut copy_buf[..take])
                        .map_err(|e| format!("read '{}': {e}", src.name))?;
                    w.write_all(&copy_buf[..take])
                        .map_err(|e| format!("write '{}': {e}", src.name))?;
                    rem -= take as u64;
                }
            }
            Some(TargetRole::Gate(layer)) => {
                stream_gate_or_up(
                    &mut base_file,
                    &mut w,
                    gguf.data_offset + src.offset,
                    src.ggml_type,
                    src.dims[0] as usize,
                    src.dims[1] as usize,
                    layer,
                    true,
                    &ops_by_layer_unit,
                )?;
            }
            Some(TargetRole::Up(layer)) => {
                stream_gate_or_up(
                    &mut base_file,
                    &mut w,
                    gguf.data_offset + src.offset,
                    src.ggml_type,
                    src.dims[0] as usize,
                    src.dims[1] as usize,
                    layer,
                    false,
                    &ops_by_layer_unit,
                )?;
            }
            Some(TargetRole::Down(layer)) => {
                let layer_ops = &ops_by_layer[&layer];
                stream_down(
                    &mut base_file,
                    &mut w,
                    gguf.data_offset + src.offset,
                    src.ggml_type,
                    src.dims[0] as usize,
                    src.dims[1] as usize,
                    layer_ops,
                )?;
            }
        }
        written_rel += dst.nbytes;
    }

    let final_pad = align_up(out_data_offset + written_rel, gguf.alignment) - (out_data_offset + written_rel);
    write_zero_pad(&mut w, final_pad)?;
    w.flush().map_err(|e| format!("flush '{}': {e}", out_path.display()))?;
    drop(w);

    let out_bytes = std::fs::metadata(out_path)
        .map_err(|e| format!("stat '{}': {e}", out_path.display()))?
        .len();
    let elapsed_secs = t0.elapsed().as_secs_f64();

    let summary = PatchGgufSummary {
        base_bytes,
        out_bytes,
        untouched_tensors,
        promoted_tensors,
        relocations: records,
        elapsed_secs,
    };

    if let Some(rp) = receipt_path {
        write_patch_receipt(rp, base_path, out_path, &gguf, &summary)?;
    }

    Ok(summary)
}

#[allow(clippy::too_many_arguments)]
fn stream_gate_or_up<W: Write>(
    base_file: &mut File,
    w: &mut W,
    src_abs_offset: u64,
    src_type: u32,
    n_embd: usize,
    n_ff: usize,
    layer: u32,
    is_gate: bool,
    ops_by_layer_unit: &HashMap<(u32, u32), VlpOp>,
) -> Result<(), String> {
    let (be, bb) = ggml_type_block_info(src_type).ok_or_else(|| {
        format!(
            "unsupported source type {} ({}) on blk.{layer}.ffn_{}",
            src_type,
            ggml_type_name(src_type),
            if is_gate { "gate" } else { "up" }
        )
    })?;
    let src_row_bytes = (n_embd / be) * bb;
    let mut raw_row = vec![0u8; src_row_bytes];
    let mut f32_row = vec![0.0f32; n_embd];
    let mut bf16_row = vec![0u8; n_embd * 2];

    base_file
        .seek(SeekFrom::Start(src_abs_offset))
        .map_err(|e| format!("seek error: {e}"))?;

    for u in 0..n_ff {
        base_file
            .read_exact(&mut raw_row)
            .map_err(|e| format!("read row {u}: {e}"))?;
        if let Some(op) = ops_by_layer_unit.get(&(layer, u as u32)) {
            let vals = if is_gate { &op.gate_row } else { &op.up_row };
            encode_f32_to_bf16_bytes(vals, &mut bf16_row);
            w.write_all(&bf16_row)
                .map_err(|e| format!("write bf16 row {u}: {e}"))?;
        } else if src_type == GGML_TYPE_BF16 {
            w.write_all(&raw_row)
                .map_err(|e| format!("write raw bf16 row {u}: {e}"))?;
        } else {
            dequantize_row_to_f32(src_type, &raw_row, &mut f32_row)?;
            encode_f32_to_bf16_bytes(&f32_row, &mut bf16_row);
            w.write_all(&bf16_row)
                .map_err(|e| format!("write bf16 row {u}: {e}"))?;
        }
    }
    Ok(())
}

fn stream_down<W: Write>(
    base_file: &mut File,
    w: &mut W,
    src_abs_offset: u64,
    src_type: u32,
    n_ff: usize,
    n_embd: usize,
    layer_ops: &[VlpOp],
) -> Result<(), String> {
    let (be, bb) = ggml_type_block_info(src_type).ok_or_else(|| {
        format!(
            "unsupported source type {} ({}) on ffn_down",
            src_type,
            ggml_type_name(src_type)
        )
    })?;
    let src_row_bytes = (n_ff / be) * bb;
    let mut raw_row = vec![0u8; src_row_bytes];
    let mut f32_row = vec![0.0f32; n_ff];
    let mut bf16_row = vec![0u8; n_ff * 2];

    base_file
        .seek(SeekFrom::Start(src_abs_offset))
        .map_err(|e| format!("seek error: {e}"))?;

    for j in 0..n_embd {
        base_file
            .read_exact(&mut raw_row)
            .map_err(|e| format!("read down row {j}: {e}"))?;
        if src_type == GGML_TYPE_BF16 {
            bf16_row.copy_from_slice(&raw_row);
        } else {
            dequantize_row_to_f32(src_type, &raw_row, &mut f32_row)?;
            encode_f32_to_bf16_bytes(&f32_row, &mut bf16_row);
        }
        for op in layer_ops {
            let u = op.unit as usize;
            let b = f32_to_bf16_rne(op.down_col[j]).to_le_bytes();
            bf16_row[u * 2] = b[0];
            bf16_row[u * 2 + 1] = b[1];
        }
        w.write_all(&bf16_row)
            .map_err(|e| format!("write down bf16 row {j}: {e}"))?;
    }
    Ok(())
}

fn encode_f32_to_bf16_bytes(src: &[f32], dst: &mut [u8]) {
    for (i, &v) in src.iter().enumerate() {
        let b = f32_to_bf16_rne(v).to_le_bytes();
        dst[i * 2] = b[0];
        dst[i * 2 + 1] = b[1];
    }
}

fn write_patch_receipt(
    path: &Path,
    base_path: &Path,
    out_path: &Path,
    gguf: &GgufFile,
    summary: &PatchGgufSummary,
) -> Result<(), String> {
    let arch = gguf.get_str("general.architecture").unwrap_or("unknown");
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str(&format!("  \"command\": \"patch-gguf\",\n"));
    s.push_str(&format!("  \"architecture\": {},\n", json_escape(arch)));
    s.push_str(&format!("  \"base_path\": {},\n", json_escape(&base_path.display().to_string())));
    s.push_str(&format!("  \"out_path\": {},\n", json_escape(&out_path.display().to_string())));
    s.push_str(&format!("  \"base_bytes\": {},\n", summary.base_bytes));
    s.push_str(&format!("  \"out_bytes\": {},\n", summary.out_bytes));
    s.push_str(&format!("  \"untouched_tensors\": {},\n", summary.untouched_tensors));
    s.push_str(&format!("  \"promoted_tensors\": {},\n", summary.promoted_tensors));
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
