//! This file answers one question: How does WeightPatcher read and write GGUF v3 containers?
//! It provides: Header parsing, tensor byte ranges, base admission, and metadata writing.
//! Read order: Wire types, reader and base checks, then writer.
//! Why this file exists: Both patch writers need the same tensor layout and byte ranges.

use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::Path;

use crate::ggml_dequant::{ggml_type_block_info, ggml_type_name};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_VERSION: u32 = 3;
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array { elem_type: u32, items: Vec<GgufValue> },
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn type_id(&self) -> u32 {
        match self {
            GgufValue::U8(_) => 0,
            GgufValue::I8(_) => 1,
            GgufValue::U16(_) => 2,
            GgufValue::I16(_) => 3,
            GgufValue::U32(_) => 4,
            GgufValue::I32(_) => 5,
            GgufValue::F32(_) => 6,
            GgufValue::Bool(_) => 7,
            GgufValue::Str(_) => 8,
            GgufValue::Array { .. } => 9,
            GgufValue::U64(_) => 10,
            GgufValue::I64(_) => 11,
            GgufValue::F64(_) => 12,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::U8(v) => Some((*v).into()),
            GgufValue::U16(v) => Some((*v).into()),
            GgufValue::U32(v) => Some(*v as u64),
            GgufValue::U64(v) => Some(*v),
            GgufValue::I32(v) if *v >= 0 => Some(*v as u64),
            GgufValue::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
    pub nbytes: u64,
}

#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub kv: Vec<(String, GgufValue)>,
    pub tensors: Vec<GgufTensorInfo>,
}

#[derive(Debug, Clone)]
pub struct WriteTensorSpec {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
    pub nbytes: u64,
}

pub fn align_up(offset: u64, alignment: u64) -> u64 {
    if alignment <= 1 {
        return offset;
    }
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

pub fn compute_tensor_nbytes(dims: &[u64], ggml_type: u32) -> Option<u64> {
    let (blk_elems, blk_bytes) = ggml_type_block_info(ggml_type)?;
    if dims.is_empty() {
        return Some(0);
    }
    let ne0 = dims[0] as usize;
    if ne0 % blk_elems != 0 {
        return None;
    }
    let rows: u64 = dims[1..].iter().copied().product();
    let row_bytes = ((ne0 / blk_elems) * blk_bytes) as u64;
    Some(rows * row_bytes)
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
            .len();
        let mut r = CountingReader::new(BufReader::with_capacity(1024 * 1024, file));

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)
            .map_err(|e| format!("failed to read GGUF magic: {e}"))?;
        if &magic != GGUF_MAGIC {
            return Err(format!(
                "'{}' is not a GGUF file (bad magic {:?})",
                path.display(),
                magic
            ));
        }

        let version = r.read_u32()?;
        if version != GGUF_VERSION {
            return Err(format!(
                "unsupported GGUF version {version} in '{}' (expected {GGUF_VERSION})",
                path.display()
            ));
        }

        let tensor_count = r.read_u64()?;
        let kv_count = r.read_u64()?;

        let mut kv = Vec::with_capacity(kv_count.min(65536) as usize);
        let mut alignment = GGUF_DEFAULT_ALIGNMENT;
        for _ in 0..kv_count {
            let key = r.read_string()?;
            let val = r.read_value()?;
            if key == "general.alignment" {
                if let Some(a) = val.as_u64() {
                    if a == 0 || !a.is_power_of_two() {
                        return Err(format!("invalid general.alignment: {a}"));
                    }
                    alignment = a;
                }
            }
            kv.push((key, val));
        }

        let mut tensors = Vec::with_capacity(tensor_count.min(65536) as usize);
        for _ in 0..tensor_count {
            let name = r.read_string()?;
            let n_dims = r.read_u32()?;
            if n_dims > 8 {
                return Err(format!("tensor '{name}' has invalid n_dims={n_dims}"));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(r.read_u64()?);
            }
            let ggml_type = r.read_u32()?;
            let offset = r.read_u64()?;
            let nbytes = compute_tensor_nbytes(&dims, ggml_type).unwrap_or(0);
            tensors.push(GgufTensorInfo {
                name,
                dims,
                ggml_type,
                offset,
                nbytes,
            });
        }

        let data_offset = align_up(r.pos, alignment);
        if data_offset > file_len {
            return Err(format!(
                "GGUF data_offset {data_offset} exceeds file length {file_len}"
            ));
        }

        // Fill fallback byte lengths for any unknown/exotic quant types using offset spans.
        let need_span = tensors.iter().any(|t| t.nbytes == 0 && !t.dims.is_empty());
        if need_span {
            let mut order: Vec<usize> = (0..tensors.len()).collect();
            order.sort_by_key(|&i| tensors[i].offset);
            for idx in 0..order.len() {
                let ti = order[idx];
                if tensors[ti].nbytes == 0 && !tensors[ti].dims.is_empty() {
                    let end = if idx + 1 < order.len() {
                        tensors[order[idx + 1]].offset
                    } else {
                        file_len - data_offset
                    };
                    tensors[ti].nbytes = end.saturating_sub(tensors[ti].offset);
                }
            }
        }

        for t in &tensors {
            let end = data_offset
                .checked_add(t.offset)
                .and_then(|x| x.checked_add(t.nbytes))
                .ok_or_else(|| format!("tensor '{}' offset overflow", t.name))?;
            if end > file_len {
                return Err(format!(
                    "tensor '{}' ({}) out of bounds: end={} > file_len={}",
                    t.name,
                    ggml_type_name(t.ggml_type),
                    end,
                    file_len
                ));
            }
        }

        Ok(Self {
            version,
            alignment,
            data_offset,
            kv,
            tensors,
        })
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.kv
            .iter()
            .find(|(k, _)| k == key)
            .and_then(|(_, v)| v.as_str())
    }

    pub fn find_tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// A shard's tensor offsets only describe that file, not a whole model.
    pub fn require_unsplit_base(&self) -> Result<(), String> {
        for (key, val) in &self.kv {
            let limit = match key.as_str() {
                "split.count" => 1,
                "split.no" => 0,
                _ => continue,
            };
            match val.as_u64() {
                Some(n) if n <= limit => {},
                Some(n) => return Err(format!(
                    "split GGUF bases are not supported ({key}={n}); supply an unsplit dense GGUF"
                )),
                None => return Err(format!("invalid GGUF shard metadata: {key} must be a nonnegative integer")),
            }
        }
        Ok(())
    }
}

pub fn set_or_append_kv(kv: &mut Vec<(String, GgufValue)>, key: &str, val: GgufValue) {
    if let Some((_, slot)) = kv.iter_mut().find(|(k, _)| k == key) {
        *slot = val;
    } else {
        kv.push((key.to_string(), val));
    }
}

pub fn write_gguf_header_and_infos<W: Write>(
    w: &mut W,
    kv: &[(String, GgufValue)],
    tensors: &[WriteTensorSpec],
    alignment: u64,
) -> Result<u64, String> {
    let mut cw = CountingWriter { inner: w, pos: 0 };
    cw.write_all(GGUF_MAGIC)?;
    cw.write_u32(GGUF_VERSION)?;
    cw.write_u64(tensors.len() as u64)?;
    cw.write_u64(kv.len() as u64)?;

    for (k, v) in kv {
        cw.write_string(k)?;
        cw.write_u32(v.type_id())?;
        cw.write_value_body(v)?;
    }

    for t in tensors {
        cw.write_string(&t.name)?;
        cw.write_u32(t.dims.len() as u32)?;
        for &d in &t.dims {
            cw.write_u64(d)?;
        }
        cw.write_u32(t.ggml_type)?;
        cw.write_u64(t.offset)?;
    }

    let data_offset = align_up(cw.pos, alignment);
    let pad = data_offset - cw.pos;
    write_zero_pad(&mut cw.inner, pad)?;
    Ok(data_offset)
}

pub fn write_zero_pad<W: Write>(w: &mut W, n: u64) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    const ZEROS: [u8; 4096] = [0u8; 4096];
    let mut rem = n as usize;
    while rem > 0 {
        let take = rem.min(ZEROS.len());
        w.write_all(&ZEROS[..take])
            .map_err(|e| format!("failed to write padding: {e}"))?;
        rem -= take;
    }
    Ok(())
}

struct CountingReader<R: Read> {
    inner: R,
    pos: u64,
}

impl<R: Read> CountingReader<R> {
    fn new(inner: R) -> Self {
        Self { inner, pos: 0 }
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), String> {
        self.inner
            .read_exact(buf)
            .map_err(|e| format!("read error at {}: {e}", self.pos))?;
        self.pos += buf.len() as u64;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let mut b = [0u8; 2];
        self.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_string(&mut self) -> Result<String, String> {
        let len = self.read_u64()? as usize;
        if len > 128 * 1024 * 1024 {
            return Err(format!("implausible GGUF string len {len}"));
        }
        let mut buf = vec![0u8; len];
        self.read_exact(&mut buf)?;
        String::from_utf8(buf).map_err(|e| format!("invalid UTF-8 in GGUF string: {e}"))
    }

    fn read_value(&mut self) -> Result<GgufValue, String> {
        let ty = self.read_u32()?;
        self.read_value_body(ty)
    }

    fn read_value_body(&mut self, ty: u32) -> Result<GgufValue, String> {
        match ty {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_u16()? as i16)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_u32()? as i32)),
            6 => Ok(GgufValue::F32(f32::from_bits(self.read_u32()?))),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::Str(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()? as usize;
                let mut items = Vec::with_capacity(len.min(1_048_576));
                for _ in 0..len {
                    items.push(self.read_value_body(elem_type)?);
                }
                Ok(GgufValue::Array { elem_type, items })
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::F64(f64::from_bits(self.read_u64()?))),
            other => Err(format!("unknown GGUF value type {other} at {}", self.pos)),
        }
    }
}

struct CountingWriter<'a, W: Write> {
    inner: &'a mut W,
    pos: u64,
}

impl<'a, W: Write> CountingWriter<'a, W> {
    fn write_all(&mut self, buf: &[u8]) -> Result<(), String> {
        self.inner
            .write_all(buf)
            .map_err(|e| format!("write error: {e}"))?;
        self.pos += buf.len() as u64;
        Ok(())
    }

    fn write_u8(&mut self, v: u8) -> Result<(), String> {
        self.write_all(&[v])
    }

    fn write_u16(&mut self, v: u16) -> Result<(), String> {
        self.write_all(&v.to_le_bytes())
    }

    fn write_u32(&mut self, v: u32) -> Result<(), String> {
        self.write_all(&v.to_le_bytes())
    }

    fn write_u64(&mut self, v: u64) -> Result<(), String> {
        self.write_all(&v.to_le_bytes())
    }

    fn write_string(&mut self, s: &str) -> Result<(), String> {
        let bytes = s.as_bytes();
        self.write_u64(bytes.len() as u64)?;
        self.write_all(bytes)
    }

    fn write_value_body(&mut self, v: &GgufValue) -> Result<(), String> {
        match v {
            GgufValue::U8(x) => self.write_u8(*x),
            GgufValue::I8(x) => self.write_u8(*x as u8),
            GgufValue::U16(x) => self.write_u16(*x),
            GgufValue::I16(x) => self.write_u16(*x as u16),
            GgufValue::U32(x) => self.write_u32(*x),
            GgufValue::I32(x) => self.write_u32(*x as u32),
            GgufValue::F32(x) => self.write_u32(x.to_bits()),
            GgufValue::Bool(x) => self.write_u8(if *x { 1 } else { 0 }),
            GgufValue::Str(s) => self.write_string(s),
            GgufValue::Array { elem_type, items } => {
                self.write_u32(*elem_type)?;
                self.write_u64(items.len() as u64)?;
                for item in items {
                    self.write_value_body(item)?;
                }
                Ok(())
            }
            GgufValue::U64(x) => self.write_u64(*x),
            GgufValue::I64(x) => self.write_u64(*x as u64),
            GgufValue::F64(x) => self.write_u64(x.to_bits()),
        }
    }
}
