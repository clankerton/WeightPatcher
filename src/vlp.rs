//! This file answers one question: How are v1 and v2 neuron programs decoded and assigned to GGUF slots?
//! It provides: Patch parsing, tensor shape checks, and collision handling.
//! Read order: Operation decoder, base validation, quietness, then assignment.
//! Why this file exists: Both writers need to agree on the exact weights and slots to edit.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::ggml_dequant::{dequantize_row_to_f32, ggml_type_block_info};
use crate::gguf::GgufFile;
use crate::json_b64::{decode_f32_vec_b64, parse_json};

#[derive(Debug, Clone)]
pub struct VlpOp {
    pub label: String,
    pub layer: u32,
    pub unit: u32,
    pub gate_row: Vec<f32>,
    pub up_row: Vec<f32>,
    pub down_col: Vec<f32>,
    pub source_patch: String,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct VlpPatch {
    pub path: String,
    pub version: u64,
    pub base_model: String,
    pub description: String,
    pub ops: Vec<VlpOp>,
}

#[derive(Debug, Clone)]
pub struct RelocationRecord {
    pub source_patch: String,
    pub label: String,
    pub layer: u32,
    pub requested_unit: u32,
    pub assigned_unit: u32,
    pub relocated: bool,
    pub quietness_score: Option<f64>,
}

pub fn load_vlp(path: &Path) -> Result<VlpPatch, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let root = parse_json(&text)
        .map_err(|e| format!("failed to parse JSON in '{}': {e}", path.display()))?;

    let version = root
        .get("version")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("'{}' missing integer 'version'", path.display()))?;
    // Both producer versions encode program_ffn_neuron using these same
    // three little-endian f32 vectors. Other operations remain unsupported.
    if !matches!(version, 1 | 2) {
        return Err(format!(
            "'{}' has unsupported .vlp version {version} (expected 1 or 2)",
            path.display()
        ));
    }

    let base_model = root
        .get("base_model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let description = root
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let ops_arr = root
        .get("operations")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("'{}' missing 'operations' array", path.display()))?;
    if ops_arr.is_empty() {
        return Err(format!("'{}' has empty 'operations' array", path.display()));
    }

    let source_patch = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string());

    let mut ops = Vec::with_capacity(ops_arr.len());
    for (idx, item) in ops_arr.iter().enumerate() {
        let op_name = item
            .get("op")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("'{}' op[{idx}] missing 'op'", path.display()))?;
        if op_name != "program_ffn_neuron" {
            return Err(format!(
                "'{}' op[{idx}] unsupported op '{op_name}' (expected 'program_ffn_neuron')",
                path.display()
            ));
        }
        let layer_u64 = item
            .get("layer")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("'{}' op[{idx}] missing 'layer'", path.display()))?;
        let unit_u64 = item
            .get("unit")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("'{}' op[{idx}] missing 'unit'", path.display()))?;
        let layer = u32::try_from(layer_u64)
            .map_err(|_| format!("layer {layer_u64} out of u32 range"))?;
        let unit = u32::try_from(unit_u64)
            .map_err(|_| format!("unit {unit_u64} out of u32 range"))?;
        let label = item
            .get("label")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let gate_b64 = item
            .get("gate_row_b64")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("'{}' op[{idx}] missing 'gate_row_b64'", path.display()))?;
        let up_b64 = item
            .get("up_row_b64")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("'{}' op[{idx}] missing 'up_row_b64'", path.display()))?;
        let down_b64 = item
            .get("down_col_b64")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("'{}' op[{idx}] missing 'down_col_b64'", path.display()))?;

        let gate_row = decode_f32_vec_b64(gate_b64)?;
        let up_row = decode_f32_vec_b64(up_b64)?;
        let down_col = decode_f32_vec_b64(down_b64)?;
        if gate_row.is_empty()
            || gate_row.len() != up_row.len()
            || gate_row.len() != down_col.len()
        {
            return Err(format!(
                "'{}' op[{idx}] vector length mismatch: gate={}, up={}, down={}",
                path.display(),
                gate_row.len(),
                up_row.len(),
                down_col.len()
            ));
        }

        ops.push(VlpOp {
            label,
            layer,
            unit,
            gate_row,
            up_row,
            down_col,
            source_patch: source_patch.clone(),
        });
    }

    Ok(VlpPatch {
        path: path.display().to_string(),
        version,
        base_model,
        description,
        ops,
    })
}

pub fn parse_applied_units_kv(s: &str) -> HashSet<(u32, u32)> {
    let mut out = HashSet::new();
    for tok in s.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if let Some((l_str, u_str)) = t.split_once(':') {
            if let (Ok(l), Ok(u)) = (l_str.trim().parse::<u32>(), u_str.trim().parse::<u32>()) {
                out.insert((l, u));
            }
        }
    }
    out
}

pub fn format_applied_units_kv(set: &HashSet<(u32, u32)>) -> String {
    let mut items: Vec<(u32, u32)> = set.iter().copied().collect();
    items.sort_unstable();
    items
        .into_iter()
        .map(|(l, u)| format!("{l}:{u}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Validates that target layer tensors exist in `gguf` and match `[n_embd, n_ff]` shapes.
/// Returns `map[layer] = (n_embd, n_ff)`.
pub fn validate_ops_against_gguf(
    gguf: &GgufFile,
    ops: &[VlpOp],
) -> Result<HashMap<u32, (usize, usize)>, String> {
    let mut layer_dims: HashMap<u32, (usize, usize)> = HashMap::new();
    for op in ops {
        let (n_embd, n_ff) = if let Some(&dims) = layer_dims.get(&op.layer) {
            dims
        } else {
            let g_name = format!("blk.{}.ffn_gate.weight", op.layer);
            let u_name = format!("blk.{}.ffn_up.weight", op.layer);
            let d_name = format!("blk.{}.ffn_down.weight", op.layer);
            let g = gguf
                .find_tensor(&g_name)
                .ok_or_else(|| format!("missing tensor '{g_name}' in base GGUF"))?;
            let u = gguf
                .find_tensor(&u_name)
                .ok_or_else(|| format!("missing tensor '{u_name}' in base GGUF"))?;
            let d = gguf
                .find_tensor(&d_name)
                .ok_or_else(|| format!("missing tensor '{d_name}' in base GGUF"))?;
            if g.dims.len() != 2 || u.dims.len() != 2 || d.dims.len() != 2 {
                return Err(format!("layer {} ffn tensors are not 2D", op.layer));
            }
            let n_embd = g.dims[0] as usize;
            let n_ff = g.dims[1] as usize;
            if u.dims != [n_embd as u64, n_ff as u64] || d.dims != [n_ff as u64, n_embd as u64] {
                return Err(format!(
                    "layer {} ffn shape mismatch: gate={:?}, up={:?}, down={:?}",
                    op.layer, g.dims, u.dims, d.dims
                ));
            }
            layer_dims.insert(op.layer, (n_embd, n_ff));
            (n_embd, n_ff)
        };

        if op.gate_row.len() != n_embd {
            return Err(format!(
                "op '{}' layer {} expects n_embd={}, got {}",
                op.label,
                op.layer,
                n_embd,
                op.gate_row.len()
            ));
        }
        if (op.unit as usize) >= n_ff {
            return Err(format!(
                "op '{}' layer {} unit {} out of range (n_ff={n_ff}); \
                 this tool cannot add FFN slots; use the intended pre-widened base for an appended-slot patch",
                op.label, op.layer, op.unit
            ));
        }
    }
    Ok(layer_dims)
}

/// Streams `blk.{L}.ffn_{gate,up,down}.weight` row-by-row to compute
/// `score[u] = ||gate[u]||_2 * ||up[u]||_2 * ||down[:, u]||_2` with low RAM.
pub fn compute_layer_quietness_scores(
    base_file: &mut File,
    gguf: &GgufFile,
    layer: u32,
) -> Result<Vec<f64>, String> {
    let g_t = gguf
        .find_tensor(&format!("blk.{layer}.ffn_gate.weight"))
        .ok_or_else(|| format!("missing blk.{layer}.ffn_gate.weight"))?;
    let u_t = gguf
        .find_tensor(&format!("blk.{layer}.ffn_up.weight"))
        .ok_or_else(|| format!("missing blk.{layer}.ffn_up.weight"))?;
    let d_t = gguf
        .find_tensor(&format!("blk.{layer}.ffn_down.weight"))
        .ok_or_else(|| format!("missing blk.{layer}.ffn_down.weight"))?;

    let n_embd = g_t.dims[0] as usize;
    let n_ff = g_t.dims[1] as usize;

    let mut gate_l2 = vec![0.0f64; n_ff];
    let mut up_l2 = vec![0.0f64; n_ff];
    let mut down_sq = vec![0.0f64; n_ff];

    // 1. gate [n_embd, n_ff]
    {
        let (be, bb) = ggml_type_block_info(g_t.ggml_type)
            .ok_or_else(|| format!("unsupported gate quant type {}", g_t.ggml_type))?;
        let row_bytes = (n_embd / be) * bb;
        let mut raw = vec![0u8; row_bytes];
        let mut row = vec![0.0f32; n_embd];
        base_file
            .seek(SeekFrom::Start(gguf.data_offset + g_t.offset))
            .map_err(|e| format!("seek error: {e}"))?;
        for u in 0..n_ff {
            base_file
                .read_exact(&mut raw)
                .map_err(|e| format!("read gate row {u}: {e}"))?;
            dequantize_row_to_f32(g_t.ggml_type, &raw, &mut row)?;
            let sum_sq: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
            gate_l2[u] = sum_sq.sqrt();
        }
    }

    // 2. up [n_embd, n_ff]
    {
        let (be, bb) = ggml_type_block_info(u_t.ggml_type)
            .ok_or_else(|| format!("unsupported up quant type {}", u_t.ggml_type))?;
        let row_bytes = (n_embd / be) * bb;
        let mut raw = vec![0u8; row_bytes];
        let mut row = vec![0.0f32; n_embd];
        base_file
            .seek(SeekFrom::Start(gguf.data_offset + u_t.offset))
            .map_err(|e| format!("seek error: {e}"))?;
        for u in 0..n_ff {
            base_file
                .read_exact(&mut raw)
                .map_err(|e| format!("read up row {u}: {e}"))?;
            dequantize_row_to_f32(u_t.ggml_type, &raw, &mut row)?;
            let sum_sq: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
            up_l2[u] = sum_sq.sqrt();
        }
    }

    // 3. down [n_ff, n_embd]
    {
        let (be, bb) = ggml_type_block_info(d_t.ggml_type)
            .ok_or_else(|| format!("unsupported down quant type {}", d_t.ggml_type))?;
        let row_bytes = (n_ff / be) * bb;
        let mut raw = vec![0u8; row_bytes];
        let mut row = vec![0.0f32; n_ff];
        base_file
            .seek(SeekFrom::Start(gguf.data_offset + d_t.offset))
            .map_err(|e| format!("seek error: {e}"))?;
        for j in 0..n_embd {
            base_file
                .read_exact(&mut raw)
                .map_err(|e| format!("read down row {j}: {e}"))?;
            dequantize_row_to_f32(d_t.ggml_type, &raw, &mut row)?;
            for u in 0..n_ff {
                let v = row[u] as f64;
                down_sq[u] += v * v;
            }
        }
    }

    let mut scores = Vec::with_capacity(n_ff);
    for u in 0..n_ff {
        scores.push(gate_l2[u] * up_l2[u] * down_sq[u].sqrt());
    }
    Ok(scores)
}

pub fn resolve_slot_assignments(
    base_file: &mut File,
    gguf: &GgufFile,
    ops: Vec<VlpOp>,
    layer_dims: &HashMap<u32, (usize, usize)>,
    relocate: bool,
    quiet_slots: &[u32],
) -> Result<(Vec<(VlpOp, RelocationRecord)>, HashSet<(u32, u32)>), String> {
    let mut occupied: HashSet<(u32, u32)> = gguf
        .get_str("weightpatcher.applied_units")
        .map(parse_applied_units_kv)
        .unwrap_or_default();
    let mut score_cache: HashMap<u32, Vec<f64>> = HashMap::new();
    let mut resolved = Vec::with_capacity(ops.len());

    for mut op in ops {
        let req_unit = op.unit;
        if !occupied.contains(&(op.layer, req_unit)) {
            occupied.insert((op.layer, req_unit));
            let rec = RelocationRecord {
                source_patch: op.source_patch.clone(),
                label: op.label.clone(),
                layer: op.layer,
                requested_unit: req_unit,
                assigned_unit: req_unit,
                relocated: false,
                quietness_score: None,
            };
            resolved.push((op, rec));
            continue;
        }

        if !relocate {
            return Err(format!(
                "slot collision at layer {} unit {} (label '{}', patch '{}'); pass --relocate to automatically move colliding neurons onto the quietest unused slot",
                op.layer, req_unit, op.label, op.source_patch
            ));
        }

        let &(_, n_ff) = layer_dims
            .get(&op.layer)
            .ok_or_else(|| format!("missing layer {} dims", op.layer))?;

        let mut chosen: Option<(u32, Option<f64>)> = None;
        for &cand in quiet_slots {
            if (cand as usize) < n_ff && !occupied.contains(&(op.layer, cand)) {
                chosen = Some((cand, None));
                break;
            }
        }

        if chosen.is_none() {
            if !score_cache.contains_key(&op.layer) {
                let sc = compute_layer_quietness_scores(base_file, gguf, op.layer)?;
                score_cache.insert(op.layer, sc);
            }
            let scores = &score_cache[&op.layer];
            let mut best_u: Option<u32> = None;
            let mut best_s = f64::INFINITY;
            for (u_idx, &s) in scores.iter().enumerate() {
                let u = u_idx as u32;
                if !occupied.contains(&(op.layer, u)) && s < best_s {
                    best_s = s;
                    best_u = Some(u);
                }
            }
            if let Some(u) = best_u {
                chosen = Some((u, Some(best_s)));
            }
        }

        let (assigned, q_score) = chosen.ok_or_else(|| {
            format!(
                "no unused quiet slot available in layer {} (n_ff={n_ff})",
                op.layer
            )
        })?;
        occupied.insert((op.layer, assigned));
        op.unit = assigned;
        let rec = RelocationRecord {
            source_patch: op.source_patch.clone(),
            label: op.label.clone(),
            layer: op.layer,
            requested_unit: req_unit,
            assigned_unit: assigned,
            relocated: true,
            quietness_score: q_score,
        };
        resolved.push((op, rec));
    }

    Ok((resolved, occupied))
}
