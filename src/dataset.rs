//! Dataset storage and text-to-binary conversion.
//!
//! # Binary format `MFD1` (little endian)
//!
//! ```text
//! magic       4   b"MFD1"
//! version     u16 = 1
//! flags       u16 bit0 = one-hot classification labels
//! feature_dim u32
//! target_dim  u32
//! count       u32
//! label_count u32
//! labels      label_count * (u16 len ++ UTF-8)
//! features    count * feature_dim * f32   (row-major)
//! targets     count * target_dim  * f32   (row-major)
//! crc32       u32 over every previous byte
//! ```
//!
//! Features and targets are stored in separate contiguous blocks, which is
//! exactly the layout the flat MLP consumes: zero per-sample allocation and a
//! single sequential read.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::crc::crc32_update;
use crate::error::{Error, Result};

pub const MAGIC: [u8; 4] = *b"MFD1";
pub const VERSION: u16 = 1;
pub const HEADER_LEN: usize = 24;
pub const MAX_DIM: usize = 1_000_000;
pub const MAX_COUNT: usize = 100_000_000;
pub const MAX_LABELS: usize = 100_000;

// ---------------------------------------------------------------------------
// Checked little-endian helpers
// ---------------------------------------------------------------------------

fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32_block<R: Read>(r: &mut R, n: usize) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(n);
    let mut buf = [0u8; 4 * 4096];
    let mut left = n;
    while left > 0 {
        let take = left.min(4096);
        r.read_exact(&mut buf[..take * 4])?;
        for chunk in buf[..take * 4].as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*chunk));
        }
        left -= take;
    }
    Ok(out)
}

fn write_f32_block<W: Write>(w: &mut W, values: &[f32]) -> Result<()> {
    let mut buf = Vec::with_capacity(4 * 4096);
    for chunk in values.chunks(4096) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

struct CrcWriter<W: Write> {
    inner: W,
    crc: u32,
}

impl<W: Write> CrcWriter<W> {
    fn new(inner: W) -> Self {
        CrcWriter { inner, crc: 0 }
    }
    fn into_parts(self) -> (W, u32) {
        (self.inner, self.crc)
    }
}

impl<W: Write> Write for CrcWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.crc = crc32_update(self.crc, &buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct CrcReader<R: Read> {
    inner: R,
    crc: u32,
}

impl<R: Read> CrcReader<R> {
    fn new(inner: R) -> Self {
        CrcReader { inner, crc: 0 }
    }
    fn crc(&self) -> u32 {
        self.crc
    }
}

impl<R: Read> Read for CrcReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.crc = crc32_update(self.crc, &buf[..n]);
        Ok(n)
    }
}

// ---------------------------------------------------------------------------
// Dataset
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Dataset {
    pub feature_dim: usize,
    pub target_dim: usize,
    pub count: usize,
    pub labels: Vec<String>,
    pub features: Vec<f32>,
    pub targets: Vec<f32>,
    /// CRC-32 of the on-disk body (also acts as the dataset fingerprint).
    pub crc: u32,
}

impl Dataset {
    pub fn is_classification(&self) -> bool {
        !self.labels.is_empty()
    }

    pub fn validate(&self) -> Result<()> {
        if self.feature_dim == 0 || self.target_dim == 0 {
            return Err(Error::msg("数据集的 feature_dim/target_dim 必须大于 0"));
        }
        if self.count == 0 {
            return Err(Error::msg("数据集为空"));
        }
        if self.features.len() != self.count * self.feature_dim {
            return Err(Error::msg(format!(
                "features 长度 {} != count {} * feature_dim {}",
                self.features.len(),
                self.count,
                self.feature_dim
            )));
        }
        if self.targets.len() != self.count * self.target_dim {
            return Err(Error::msg(format!(
                "targets 长度 {} != count {} * target_dim {}",
                self.targets.len(),
                self.count,
                self.target_dim
            )));
        }
        if !self.labels.is_empty() && self.labels.len() != self.target_dim {
            return Err(Error::msg(format!(
                "标签表 {} 项与 target_dim {} 不一致",
                self.labels.len(),
                self.target_dim
            )));
        }
        Ok(())
    }

    pub fn sample(&self, i: usize) -> (&[f32], &[f32]) {
        let f = &self.features[i * self.feature_dim..(i + 1) * self.feature_dim];
        let t = &self.targets[i * self.target_dim..(i + 1) * self.target_dim];
        (f, t)
    }

    /// Row-major per-sample payload used by the work protocol.
    pub fn pack_indices(&self, indices: &[usize]) -> Vec<f32> {
        let stride = self.feature_dim + self.target_dim;
        let mut out = Vec::with_capacity(indices.len() * stride);
        for &i in indices {
            let (f, t) = self.sample(i);
            out.extend_from_slice(f);
            out.extend_from_slice(t);
        }
        out
    }

    pub fn save(&self, path: &Path) -> Result<u64> {
        self.validate()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp = tmp_path(path);
        let file = File::create(&tmp)?;
        let mut w = CrcWriter::new(BufWriter::new(file));
        w.write_all(&MAGIC)?;
        w.write_all(&VERSION.to_le_bytes())?;
        let flags: u16 = if self.is_classification() { 1 } else { 0 };
        w.write_all(&flags.to_le_bytes())?;
        w.write_all(&(self.feature_dim as u32).to_le_bytes())?;
        w.write_all(&(self.target_dim as u32).to_le_bytes())?;
        w.write_all(&(self.count as u32).to_le_bytes())?;
        w.write_all(&(self.labels.len() as u32).to_le_bytes())?;
        for label in &self.labels {
            let b = label.as_bytes();
            if b.len() > u16::MAX as usize {
                return Err(Error::msg("标签太长"));
            }
            w.write_all(&(b.len() as u16).to_le_bytes())?;
            w.write_all(b)?;
        }
        write_f32_block(&mut w, &self.features)?;
        write_f32_block(&mut w, &self.targets)?;
        w.flush()?;
        let (mut bw, crc) = w.into_parts();
        bw.write_all(&crc.to_le_bytes())?;
        bw.flush()?;
        let file = bw
            .into_inner()
            .map_err(|e| Error::msg(format!("写数据集失败: {}", e.into_error())))?;
        file.sync_all()?;
        drop(file);
        crate::platform::replace_file(&tmp, path)?;
        Ok(crc as u64)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .map_err(|e| Error::msg(format!("打开数据集 {} 失败: {e}", path.display())))?;
        let len = file.metadata()?.len();
        if len < (HEADER_LEN + 4) as u64 {
            return Err(Error::msg(format!(
                "数据集 {} 太小，不是 MFD1 文件",
                path.display()
            )));
        }
        let body_len = (len - 4) as usize;

        // Read the footer without disturbing the main cursor.
        let mut footer_reader = file.try_clone()?;
        footer_reader.seek(SeekFrom::End(-4))?;
        let mut fb = [0u8; 4];
        footer_reader.read_exact(&mut fb)?;
        let want_crc = u32::from_le_bytes(fb);

        let mut file = file;
        file.seek(SeekFrom::Start(0))?;
        let mut r = CrcReader::new(BufReader::new(file.take(body_len as u64)));

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if magic != MAGIC {
            return Err(Error::msg(format!("{} 不是 MFD1 数据集", path.display())));
        }
        let version = read_u16(&mut r)?;
        if version != VERSION {
            return Err(Error::msg(format!("不支持的 MFD1 版本 {version}")));
        }
        let flags = read_u16(&mut r)?;
        if flags & !1 != 0 {
            return Err(Error::msg(format!("数据集 flags 非法: {flags:#x}")));
        }
        let feature_dim = read_u32(&mut r)? as usize;
        let target_dim = read_u32(&mut r)? as usize;
        let count = read_u32(&mut r)? as usize;
        let label_count = read_u32(&mut r)? as usize;
        if feature_dim == 0 || feature_dim > MAX_DIM || target_dim == 0 || target_dim > MAX_DIM {
            return Err(Error::msg(format!(
                "维度非法: feature_dim={feature_dim}, target_dim={target_dim}"
            )));
        }
        if count == 0 || count > MAX_COUNT {
            return Err(Error::msg(format!("样本数非法: {count}")));
        }
        if label_count > MAX_LABELS || label_count > target_dim {
            return Err(Error::msg(format!("标签数非法: {label_count}")));
        }
        let mut labels = Vec::with_capacity(label_count);
        let mut label_bytes = 0usize;
        for _ in 0..label_count {
            let n = read_u16(&mut r)? as usize;
            label_bytes += 2 + n;
            let mut b = vec![0u8; n];
            r.read_exact(&mut b)?;
            labels.push(String::from_utf8(b).map_err(|_| Error::msg("数据集标签不是 UTF-8"))?);
        }
        if flags & 1 != 0 && labels.is_empty() {
            return Err(Error::msg("数据集标记为分类，但没有标签表"));
        }
        if flags & 1 == 0 && !labels.is_empty() {
            return Err(Error::msg("数据集有标签表但未标记为分类"));
        }
        let floats = count
            .checked_mul(feature_dim + target_dim)
            .ok_or_else(|| Error::msg("数据集尺寸溢出"))?;
        let data_bytes = floats
            .checked_mul(4)
            .ok_or_else(|| Error::msg("数据集尺寸溢出"))?;
        let expected = HEADER_LEN + label_bytes + data_bytes;
        if expected != body_len {
            return Err(Error::msg(format!(
                "数据集长度不符: 文件 body={body_len}, 头部声明={expected}"
            )));
        }

        let features = read_f32_block(&mut r, count * feature_dim)?;
        let targets = read_f32_block(&mut r, count * target_dim)?;
        let got_crc = r.crc();
        if got_crc != want_crc {
            return Err(Error::msg(format!(
                "数据集 CRC 校验失败: 文件尾 {want_crc:#010x}, 实际 {got_crc:#010x}"
            )));
        }
        let ds = Dataset {
            feature_dim,
            target_dim,
            count,
            labels,
            features,
            targets,
            crc: got_crc,
        };
        ds.validate()?;
        Ok(ds)
    }

    pub fn summary(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "样本数: {}\n特征维度: {}\n目标维度: {}\n",
            self.count, self.feature_dim, self.target_dim
        ));
        if self.is_classification() {
            s.push_str(&format!("任务: 分类（one-hot），类别: {:?}\n", self.labels));
        } else {
            s.push_str("任务: 回归（MSE）\n");
        }
        s.push_str(&format!("CRC32: {:#010x}\n", self.crc));
        s
    }

    pub fn describe(&self) -> String {
        let mut out = self.summary();
        let (mut fmin, mut fmax, mut fsum) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f64);
        for &v in &self.features {
            fmin = fmin.min(v);
            fmax = fmax.max(v);
            fsum += v as f64;
        }
        let fmean = if self.features.is_empty() {
            0.0
        } else {
            fsum / self.features.len() as f64
        };
        out.push_str(&format!(
            "特征范围: [{fmin:.6}, {fmax:.6}]  均值: {fmean:.6}\n"
        ));
        let (mut tmin, mut tmax) = (f32::INFINITY, f32::NEG_INFINITY);
        for &v in &self.targets {
            tmin = tmin.min(v);
            tmax = tmax.max(v);
        }
        out.push_str(&format!("目标范围: [{tmin:.6}, {tmax:.6}]\n"));
        if self.is_classification() {
            let mut counts = vec![0usize; self.target_dim];
            for i in 0..self.count {
                let t = &self.targets[i * self.target_dim..(i + 1) * self.target_dim];
                if let Some((idx, _)) = t
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                {
                    counts[idx] += 1;
                }
            }
            out.push_str("类别分布: ");
            for (i, c) in counts.iter().enumerate() {
                out.push_str(&format!(
                    "{}={} ",
                    self.labels.get(i).map(|s| s.as_str()).unwrap_or("?"),
                    c
                ));
            }
            out.push('\n');
        }
        out.push_str("\n前 5 行:\n");
        for i in 0..self.count.min(5) {
            let (f, t) = self.sample(i);
            out.push_str(&format!("  [{i}] x={f:?} y={t:?}\n"));
        }
        out
    }
}

fn tmp_path(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| "dataset".into());
    name.push(".tmp");
    path.with_file_name(name)
}

// ---------------------------------------------------------------------------
// Text -> bin conversion
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Delim {
    Auto,
    Comma,
    Tab,
    Semicolon,
    Pipe,
    Whitespace,
}

impl Delim {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Delim::Auto,
            "," | "comma" => Delim::Comma,
            "\\t" | "tab" => Delim::Tab,
            ";" | "semicolon" => Delim::Semicolon,
            "|" | "pipe" => Delim::Pipe,
            "space" | "whitespace" | "ws" => Delim::Whitespace,
            other => return Err(Error::msg(format!("未知分隔符: {other}"))),
        })
    }

    fn split(self, line: &str) -> Vec<&str> {
        match self {
            Delim::Comma => line.split(',').map(str::trim).collect(),
            Delim::Tab => line.split('\t').map(str::trim).collect(),
            Delim::Semicolon => line.split(';').map(str::trim).collect(),
            Delim::Pipe => line.split('|').map(str::trim).collect(),
            Delim::Whitespace => line.split_whitespace().collect(),
            Delim::Auto => unreachable!("Auto must be resolved before splitting"),
        }
    }

    fn resolve(self, sample: &str) -> Delim {
        if self != Delim::Auto {
            return self;
        }
        if sample.contains('\t') {
            Delim::Tab
        } else if sample.contains(',') {
            Delim::Comma
        } else if sample.contains(';') {
            Delim::Semicolon
        } else if sample.contains('|') {
            Delim::Pipe
        } else {
            Delim::Whitespace
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderMode {
    Auto,
    Yes,
    No,
}

impl HeaderMode {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => HeaderMode::Auto,
            "yes" | "true" | "1" => HeaderMode::Yes,
            "no" | "false" | "0" => HeaderMode::No,
            other => return Err(Error::msg(format!("未知 header 模式: {other}"))),
        })
    }
}

#[derive(Clone, Debug)]
pub enum TargetSpec {
    Last(usize),
    Indices(Vec<usize>),
}

impl TargetSpec {
    pub fn parse(s: &str) -> Result<Self> {
        let s = s.trim();
        if s.is_empty() {
            return Ok(TargetSpec::Last(1));
        }
        if let Some(n) = s.strip_prefix("last:") {
            let n: usize = n.trim().parse()?;
            if n == 0 {
                return Err(Error::msg("last:N 的 N 必须大于 0"));
            }
            return Ok(TargetSpec::Last(n));
        }
        let s = s.strip_prefix("idx:").unwrap_or(s);
        let mut idx = Vec::new();
        for part in s.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            idx.push(part.parse::<usize>()?);
        }
        if idx.is_empty() {
            return Err(Error::msg("目标列列表为空"));
        }
        Ok(TargetSpec::Indices(idx))
    }
}

#[derive(Clone, Debug)]
pub struct ConvertOptions {
    pub inputs: Vec<PathBuf>,
    pub output: PathBuf,
    pub targets: TargetSpec,
    /// When set, this column is a class name and targets become one-hot.
    pub label_col: Option<usize>,
    pub header: HeaderMode,
    pub delim: Delim,
}

#[derive(Clone, Debug)]
pub struct ConvertSummary {
    pub feature_dim: usize,
    pub target_dim: usize,
    pub count: usize,
    pub labels: Vec<String>,
    pub bytes: u64,
}

struct FileText {
    path: PathBuf,
    text: String,
    delim: Delim,
    skip_header: bool,
}

fn is_ignorable(line: &str) -> bool {
    let t = line.trim();
    t.is_empty() || t.starts_with('#') || t.starts_with("//")
}

fn looks_like_header(fields: &[&str], label_col: Option<usize>) -> bool {
    if fields.is_empty() {
        return false;
    }
    if let Some(lc) = label_col {
        if fields.len() <= lc {
            return true;
        }
    }
    fields.iter().enumerate().any(|(i, f)| {
        if Some(i) == label_col {
            return f.trim().is_empty();
        }
        f.trim().parse::<f64>().is_err()
    })
}

pub fn convert_text(opts: &ConvertOptions) -> Result<ConvertSummary> {
    if opts.inputs.is_empty() {
        return Err(Error::msg("至少需要一个输入文本文件"));
    }
    let mut files = Vec::new();
    for path in &opts.inputs {
        let raw = fs::read_to_string(path).map_err(|e| {
            Error::msg(format!(
                "读取 {} 失败（需要 UTF-8 文本）: {e}",
                path.display()
            ))
        })?;
        let text = raw.strip_prefix('\u{feff}').unwrap_or(&raw).to_string();
        let first = text
            .lines()
            .find(|l| !is_ignorable(l))
            .ok_or_else(|| Error::msg(format!("{} 没有数据行", path.display())))?;
        // Auto is resolved per file, so files with different delimiters work.
        let resolved = opts.delim.resolve(first);
        files.push(FileText {
            path: path.clone(),
            text,
            delim: resolved,
            skip_header: false,
        });
    }
    // Decide per file whether the first logical line is a header.
    for f in &mut files {
        let mut lines = f.text.lines().filter(|l| !is_ignorable(l));
        if let Some(first) = lines.next() {
            let fields = f.delim.split(first);
            f.skip_header = match opts.header {
                HeaderMode::Yes => true,
                HeaderMode::No => false,
                HeaderMode::Auto => looks_like_header(&fields, opts.label_col),
            };
        }
    }

    // Pass 1: validate shape, count rows, build the label vocabulary.
    let mut ncols: Option<usize> = None;
    let mut rows = 0usize;
    let mut labels: Vec<String> = Vec::new();
    let mut label_index: HashMap<String, usize> = HashMap::new();
    for f in &files {
        let mut first_data = true;
        for (lineno, line) in f.text.lines().enumerate() {
            if is_ignorable(line) {
                continue;
            }
            if first_data && f.skip_header {
                first_data = false;
                continue;
            }
            first_data = false;
            let fields = f.delim.split(line);
            let n = match ncols {
                Some(n) => {
                    if fields.len() != n {
                        return Err(Error::msg(format!(
                            "{}:{} 列数 {} 与首行 {} 不一致",
                            f.path.display(),
                            lineno + 1,
                            fields.len(),
                            n
                        )));
                    }
                    n
                }
                None => {
                    if fields.len() < 2 {
                        return Err(Error::msg(format!(
                            "{}:{} 只有 {} 列，至少需要 1 个特征 + 1 个目标",
                            f.path.display(),
                            lineno + 1,
                            fields.len()
                        )));
                    }
                    ncols = Some(fields.len());
                    fields.len()
                }
            };
            let _ = n;
            if let Some(lc) = opts.label_col {
                if lc >= ncols.unwrap() {
                    return Err(Error::msg(format!("label-col {lc} 超出列数 {n}")));
                }
                let label = fields[lc].trim();
                if label.is_empty() {
                    return Err(Error::msg(format!(
                        "{}:{} 标签列为空",
                        f.path.display(),
                        lineno + 1
                    )));
                }
                if !label_index.contains_key(label) {
                    label_index.insert(label.to_string(), labels.len());
                    labels.push(label.to_string());
                }
                // Other columns must be numeric.
                for (i, field) in fields.iter().enumerate() {
                    if i == lc {
                        continue;
                    }
                    parse_f32(field).map_err(|e| {
                        Error::msg(format!(
                            "{}:{} 第 {} 列: {e}",
                            f.path.display(),
                            lineno + 1,
                            i + 1
                        ))
                    })?;
                }
            } else {
                for (i, field) in fields.iter().enumerate() {
                    parse_f32(field).map_err(|e| {
                        Error::msg(format!(
                            "{}:{} 第 {} 列: {e}",
                            f.path.display(),
                            lineno + 1,
                            i + 1
                        ))
                    })?;
                }
            }
            rows += 1;
            if rows > MAX_COUNT {
                return Err(Error::msg(format!("样本数超过上限 {MAX_COUNT}")));
            }
        }
    }
    let ncols = ncols.ok_or_else(|| Error::msg("没有解析到任何数据行"))?;
    if rows == 0 {
        return Err(Error::msg("没有解析到任何数据行"));
    }

    let (feature_idx, target_idx, target_dim, classification) = if let Some(lc) = opts.label_col {
        if lc >= ncols {
            return Err(Error::msg(format!("label-col {lc} 超出列数 {ncols}")));
        }
        let feat: Vec<usize> = (0..ncols).filter(|&i| i != lc).collect();
        if feat.is_empty() {
            return Err(Error::msg("没有特征列"));
        }
        let td = labels.len();
        if td < 2 {
            return Err(Error::msg("分类任务至少需要 2 个类别"));
        }
        (feat, Vec::new(), td, true)
    } else {
        let targets = match &opts.targets {
            TargetSpec::Last(n) => {
                if *n >= ncols {
                    return Err(Error::msg(format!(
                        "目标列 last:{n} 会占满全部 {ncols} 列，没有特征列"
                    )));
                }
                (ncols - n..ncols).collect::<Vec<_>>()
            }
            TargetSpec::Indices(v) => {
                for &i in v {
                    if i >= ncols {
                        return Err(Error::msg(format!("目标列 {i} 超出列数 {ncols}")));
                    }
                }
                v.clone()
            }
        };
        if targets.is_empty() {
            return Err(Error::msg("没有目标列"));
        }
        let tset: std::collections::HashSet<usize> = targets.iter().copied().collect();
        let feat: Vec<usize> = (0..ncols).filter(|i| !tset.contains(i)).collect();
        if feat.is_empty() {
            return Err(Error::msg("没有特征列"));
        }
        let td = targets.len();
        (feat, targets, td, false)
    };

    let feature_dim = feature_idx.len();
    if feature_dim > MAX_DIM || target_dim > MAX_DIM {
        return Err(Error::msg("维度超过上限"));
    }
    let mut features = vec![0f32; rows * feature_dim];
    let mut targets = vec![0f32; rows * target_dim];
    let mut row = 0usize;
    for f in &files {
        let mut first_data = true;
        for (lineno, line) in f.text.lines().enumerate() {
            if is_ignorable(line) {
                continue;
            }
            if first_data && f.skip_header {
                first_data = false;
                continue;
            }
            first_data = false;
            let fields = f.delim.split(line);
            let ctx = |i: usize, e: Error| {
                Error::msg(format!(
                    "{}:{} 第 {} 列: {e}",
                    f.path.display(),
                    lineno + 1,
                    i + 1
                ))
            };
            if classification {
                let lc = opts.label_col.unwrap();
                let label = fields[lc].trim();
                let idx = *label_index
                    .get(label)
                    .ok_or_else(|| Error::msg("内部错误：标签不在词表中"))?;
                for (k, &col) in feature_idx.iter().enumerate() {
                    features[row * feature_dim + k] =
                        parse_f32(fields[col]).map_err(|e| ctx(col, e))?;
                }
                targets[row * target_dim + idx] = 1.0;
            } else {
                for (k, &col) in feature_idx.iter().enumerate() {
                    features[row * feature_dim + k] =
                        parse_f32(fields[col]).map_err(|e| ctx(col, e))?;
                }
                for (k, &col) in target_idx.iter().enumerate() {
                    targets[row * target_dim + k] =
                        parse_f32(fields[col]).map_err(|e| ctx(col, e))?;
                }
            }
            row += 1;
        }
    }
    if row != rows {
        return Err(Error::msg(format!("内部错误：行数 {} != {}", row, rows)));
    }
    let ds = Dataset {
        feature_dim,
        target_dim,
        count: rows,
        labels: labels.clone(),
        features,
        targets,
        crc: 0,
    };
    ds.save(&opts.output)?;
    let bytes = fs::metadata(&opts.output)?.len();
    Ok(ConvertSummary {
        feature_dim,
        target_dim,
        count: rows,
        labels,
        bytes,
    })
}

fn parse_f32(s: &str) -> Result<f32> {
    let t = s.trim();
    if t.is_empty() {
        return Err(Error::msg("空字段"));
    }
    let v: f32 = t
        .parse()
        .map_err(|_| Error::msg(format!("`{t}` 不是数字")))?;
    if !v.is_finite() {
        return Err(Error::msg(format!("`{t}` 不是有限浮点数")));
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("microforge-{tag}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn bin_roundtrip() {
        let dir = temp_dir("bin");
        let path = dir.join("data.bin");
        let ds = Dataset {
            feature_dim: 3,
            target_dim: 2,
            count: 4,
            labels: vec![],
            features: (0..12).map(|i| i as f32 * 0.5).collect(),
            targets: (0..8).map(|i| -(i as f32)).collect(),
            crc: 0,
        };
        ds.save(&path).unwrap();
        let got = Dataset::load(&path).unwrap();
        assert_eq!(got.feature_dim, 3);
        assert_eq!(got.target_dim, 2);
        assert_eq!(got.count, 4);
        assert_eq!(got.features, ds.features);
        assert_eq!(got.targets, ds.targets);
        assert_eq!(
            got.crc,
            crate::crc::crc32(
                &fs::read(&path).unwrap()[..fs::metadata(&path).unwrap().len() as usize - 4]
            )
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn text_csv_regression_and_header() {
        let dir = temp_dir("txt-reg");
        let input = dir.join("in.csv");
        fs::write(&input, "x1,x2,y\n0,0,-1\n0,1,1\n1,0,1\n1,1,-1\n").unwrap();
        let out = dir.join("out.bin");
        let opts = ConvertOptions {
            inputs: vec![input],
            output: out.clone(),
            targets: TargetSpec::Last(1),
            label_col: None,
            header: HeaderMode::Auto,
            delim: Delim::Auto,
        };
        let s = convert_text(&opts).unwrap();
        assert_eq!(s.feature_dim, 2);
        assert_eq!(s.target_dim, 1);
        assert_eq!(s.count, 4);
        let ds = Dataset::load(&out).unwrap();
        assert_eq!(ds.sample(0), (&[0.0, 0.0][..], &[-1.0][..]));
        assert_eq!(ds.sample(3), (&[1.0, 1.0][..], &[-1.0][..]));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn text_multifile_classification() {
        let dir = temp_dir("txt-cls");
        let a = dir.join("a.txt");
        let b = dir.join("b.txt");
        fs::write(&a, "1 2 cat\n3 4 dog\n").unwrap();
        fs::write(&b, "5 6 cat\n7 8 bird\n").unwrap();
        let out = dir.join("out.bin");
        let opts = ConvertOptions {
            inputs: vec![a, b],
            output: out.clone(),
            targets: TargetSpec::Last(1),
            label_col: Some(2),
            header: HeaderMode::No,
            delim: Delim::Auto,
        };
        let s = convert_text(&opts).unwrap();
        assert_eq!(s.count, 4);
        assert_eq!(s.feature_dim, 2);
        assert_eq!(s.target_dim, 3);
        assert_eq!(s.labels, vec!["cat", "dog", "bird"]);
        let ds = Dataset::load(&out).unwrap();
        assert_eq!(ds.sample(0).1, &[1.0, 0.0, 0.0]);
        assert_eq!(ds.sample(1).1, &[0.0, 1.0, 0.0]);
        assert_eq!(ds.sample(3).1, &[0.0, 0.0, 1.0]);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn corrupt_bin_rejected() {
        let dir = temp_dir("bin-bad");
        let path = dir.join("d.bin");
        let ds = Dataset {
            feature_dim: 1,
            target_dim: 1,
            count: 2,
            labels: vec![],
            features: vec![1.0, 2.0],
            targets: vec![3.0, 4.0],
            crc: 0,
        };
        ds.save(&path).unwrap();
        let mut bytes = fs::read(&path).unwrap();
        let n = bytes.len();
        bytes[n - 8] ^= 1;
        fs::write(&path, bytes).unwrap();
        assert!(Dataset::load(&path).is_err());
        fs::remove_dir_all(&dir).ok();
    }
}
