//! This file answers one question: How does the command line reach the patch writers?
//! It provides: Inspection, argument parsing, and dispatch.
//! Read order: Help, dispatch, inspect, shared arguments, then writer commands.
//! Why this file exists: The CLI reports what was written and why a request failed.

mod export_lora;
mod ggml_dequant;
mod gguf;
mod json_b64;
mod output;
mod patch_gguf;
#[cfg(test)]
mod tests;
mod vlp;

use std::path::PathBuf;
use std::process::ExitCode;

use export_lora::{run_export_lora, LoraDtype};
use ggml_dequant::ggml_type_name;
use gguf::GgufFile;
use patch_gguf::run_patch_gguf;

fn print_help() {
    println!(
        "weight-patcher {} — zero-dependency GGUF neuron patcher & LoRA exporter\n\
         \n\
         USAGE:\n\
         \x20 weight-patcher inspect <model.gguf>\n\
         \x20 weight-patcher patch-gguf --base <in.gguf> --out <out.gguf> --vlp <p.vlp> [--vlp <p2.vlp> ...] [--relocate] [--quiet-slots <u1,u2,...>] [--receipt <out.json>]\n\
         \x20 weight-patcher export-lora --base <in.gguf> --out <adapter.gguf> --vlp <p.vlp> [--vlp <p2.vlp> ...] [--dtype f16|f32] [--relocate] [--quiet-slots <u1,u2,...>] [--receipt <out.json>]\n\
         \x20 weight-patcher --help | --version",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_help();
        return ExitCode::SUCCESS;
    }
    if args[0] == "-V" || args[0] == "--version" {
        println!("weight-patcher {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }

    let res = match args[0].as_str() {
        "inspect" => cmd_inspect(&args[1..]),
        "patch-gguf" => cmd_patch_gguf(&args[1..]),
        "export-lora" => cmd_export_lora(&args[1..]),
        other => Err(format!("unknown subcommand '{other}' (try --help)")),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    if args.len() != 1 {
        return Err("usage: weight-patcher inspect <model.gguf>".to_string());
    }
    let path = PathBuf::from(&args[0]);
    let gguf = GgufFile::open(&path)?;
    let arch = gguf.get_str("general.architecture").unwrap_or("unknown");
    let gtype = gguf.get_str("general.type").unwrap_or("model");
    println!("path: {}", path.display());
    println!(
        "gguf: v{} | alignment={} | data_offset={} | tensors={} | kv={}",
        gguf.version,
        gguf.alignment,
        gguf.data_offset,
        gguf.tensors.len(),
        gguf.kv.len()
    );
    println!("general.type={gtype} | general.architecture={arch}");
    for (k, v) in &gguf.kv {
        if k.starts_with("weightpatcher.") || k.starts_with("adapter.") || k.starts_with("split.") {
            println!("kv: {k} = {v:?}");
        }
    }

    let mut ffn_layers: Vec<(u32, String, String, Vec<u64>)> = Vec::new();
    for t in &gguf.tensors {
        if let Some(rest) = t.name.strip_prefix("blk.") {
            if let Some((l_str, suf)) = rest.split_once('.') {
                if suf.starts_with("ffn_") && suf.ends_with(".weight") {
                    if let Ok(l) = l_str.parse::<u32>() {
                        ffn_layers.push((
                            l,
                            suf.to_string(),
                            ggml_type_name(t.ggml_type).to_string(),
                            t.dims.clone(),
                        ));
                    }
                }
            }
        }
    }
    ffn_layers.sort_by_key(|x| (x.0, x.1.clone()));
    if let Some(&(max_l, _, _, _)) = ffn_layers.last() {
        println!("ffn layers: max_layer={max_l}");
        for (l, suf, ty, dims) in ffn_layers.iter().filter(|x| x.0 == max_l || x.0 == 0) {
            println!("  blk.{l}.{suf}: type={ty} dims={dims:?}");
        }
    }
    for t in gguf.tensors.iter().filter(|t| t.name.contains(".lora_")) {
        println!(
            "  lora: {} type={} dims={:?} nbytes={}",
            t.name,
            ggml_type_name(t.ggml_type),
            t.dims,
            t.nbytes
        );
    }
    Ok(())
}

struct CommonPatchArgs {
    base: PathBuf,
    out: PathBuf,
    vlps: Vec<PathBuf>,
    relocate: bool,
    quiet_slots: Vec<u32>,
    receipt: Option<PathBuf>,
    dtype: LoraDtype,
}

fn parse_common_args(args: &[String], allow_dtype: bool) -> Result<CommonPatchArgs, String> {
    let mut base: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut vlps = Vec::new();
    let mut relocate = false;
    let mut quiet_slots = Vec::new();
    let mut receipt: Option<PathBuf> = None;
    let mut dtype = LoraDtype::F16;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--base" => {
                i += 1;
                base = Some(PathBuf::from(args.get(i).ok_or("--base requires a path")?));
            }
            "--out" => {
                i += 1;
                out = Some(PathBuf::from(args.get(i).ok_or("--out requires a path")?));
            }
            "--vlp" => {
                i += 1;
                vlps.push(PathBuf::from(args.get(i).ok_or("--vlp requires a path")?));
            }
            "--relocate" => relocate = true,
            "--quiet-slots" => {
                i += 1;
                let s = args.get(i).ok_or("--quiet-slots requires comma-separated ints")?;
                for tok in s.split(',') {
                    let t = tok.trim();
                    if !t.is_empty() {
                        let u: u32 = t.parse().map_err(|_| format!("invalid slot '{t}'"))?;
                        quiet_slots.push(u);
                    }
                }
            }
            "--receipt" => {
                i += 1;
                receipt = Some(PathBuf::from(args.get(i).ok_or("--receipt requires a path")?));
            }
            "--dtype" if allow_dtype => {
                i += 1;
                let d = args.get(i).ok_or("--dtype requires f16 or f32")?;
                dtype = match d.as_str() {
                    "f16" => LoraDtype::F16,
                    "f32" => LoraDtype::F32,
                    other => return Err(format!("unsupported --dtype '{other}' (expected f16 or f32)")),
                };
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    Ok(CommonPatchArgs {
        base: base.ok_or("missing required --base")?,
        out: out.ok_or("missing required --out")?,
        vlps,
        relocate,
        quiet_slots,
        receipt,
        dtype,
    })
}

fn cmd_patch_gguf(args: &[String]) -> Result<(), String> {
    let p = parse_common_args(args, false)?;
    let sum = run_patch_gguf(
        &p.base,
        &p.out,
        &p.vlps,
        p.relocate,
        &p.quiet_slots,
        p.receipt.as_deref(),
    )?;
    println!(
        "patch-gguf ok: untouched={} promoted={} base_bytes={} out_bytes={} (+{} MiB) elapsed={:.2}s",
        sum.untouched_tensors,
        sum.promoted_tensors,
        sum.base_bytes,
        sum.out_bytes,
        (sum.out_bytes as i64 - sum.base_bytes as i64) / (1024 * 1024),
        sum.elapsed_secs
    );
    for r in &sum.relocations {
        if r.relocated {
            println!(
                "  relocated '{}' (layer {}): {} -> {} (quietness={:.4})",
                r.label,
                r.layer,
                r.requested_unit,
                r.assigned_unit,
                r.quietness_score.unwrap_or(0.0)
            );
        } else {
            println!("  applied '{}' (layer {} unit {})", r.label, r.layer, r.assigned_unit);
        }
    }
    Ok(())
}

fn cmd_export_lora(args: &[String]) -> Result<(), String> {
    let p = parse_common_args(args, true)?;
    let sum = run_export_lora(
        &p.base,
        &p.out,
        &p.vlps,
        p.dtype,
        p.relocate,
        &p.quiet_slots,
        p.receipt.as_deref(),
    )?;
    println!(
        "export-lora ok: dtype={} tensors={} alpha={:.1} out_bytes={} ({:.1} KiB) elapsed={:.2}s",
        p.dtype.name(),
        sum.tensor_count,
        sum.alpha,
        sum.out_bytes,
        sum.out_bytes as f64 / 1024.0,
        sum.elapsed_secs
    );
    for r in &sum.relocations {
        if r.relocated {
            println!(
                "  relocated '{}' (layer {}): {} -> {} (quietness={:.4})",
                r.label,
                r.layer,
                r.requested_unit,
                r.assigned_unit,
                r.quietness_score.unwrap_or(0.0)
            );
        }
    }
    Ok(())
}
