//! Tokenized corpus storage (`MFTC`), an mmap reader, a streaming writer and a
//! multi-threaded prefetch [`DataLoader`].
//!
//! # Format `MFTC` (little endian)
//!
//! ```text
//! offset  size               field
//! 0       4                  magic = b"MFTC"
//! 4       2                  version = 1
//! 6       2                  dtype (1 = u16, 2 = u32)
//! 8       4                  vocab_size
//! 12      4                  doc_count
//! 16      8                  token_count
//! 24      8                  flags = 0
//! 32      8 * doc_count      document start offsets (token indices)
//! ...     token_count*width  tokens (width = 2 for u16, 4 for u32)
//! ...     4                  CRC-32 over every preceding byte
//! ```
//!
//! Tokens are grouped into documents and documents never cross: document `i`
//! owns the token range `offsets[i] .. offsets[i+1]` (`token_count` for the last
//! document).  A training sample is always taken from inside one document, so
//! the model never sees a sentence boundary as a target.
//!
//! [`TokenCorpus::open`] validates the header, the exact file length, the
//! monotonic document offsets and every token id, but deliberately does **not**
//! scan the CRC (a full pass over a multi-gigabyte shard on every open would be
//! wasteful); use [`TokenCorpus::open_verified`] or
//! [`TokenCorpus::verify_crc`] when the bytes must be trusted.
//!
//! # Sampling
//!
//! Each [`DataLoader`] worker owns a [`crate::rng::Rng`] seeded with
//! `seed + worker_index`, so workers do not lock-step or repeat each other's
//! stream.  For every sample a worker picks a random document that is long
//! enough for `seq_len + 1` tokens, picks a random start inside it and copies
//! `tokens[start .. start + seq_len + 1]`; the input is the first `seq_len`
//! tokens and the target is the same window shifted by one, which yields the
//! usual next-token training pair without crossing a document boundary.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::crc::crc32_update;
use crate::error::{Error, Result};
use crate::rng::Rng;

pub const MAGIC: [u8; 4] = *b"MFTC";
pub const VERSION: u16 = 1;
pub const HEADER_LEN: usize = 32;
pub const CRC_LEN: usize = 4;
/// The format reserves `flags` for future extensions; version 1 defines none.
const FLAGS_NONE: u64 = 0;

// ---------------------------------------------------------------------------
// Dtype
// ---------------------------------------------------------------------------

/// Token integer width on disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    /// 16-bit little-endian ids, 2 bytes per token.
    U16,
    /// 32-bit little-endian ids, 4 bytes per token.
    U32,
}

impl Dtype {
    /// Parse a human readable dtype (`u16`, `uint16`, `u32`, `uint32`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "u16" | "uint16" => Ok(Dtype::U16),
            "u32" | "uint32" => Ok(Dtype::U32),
            other => Err(Error::msg(format!(
                "未知 dtype {other:?}（支持 u16 / u32）"
            ))),
        }
    }

    /// Size of one token in bytes.
    pub fn width(self) -> usize {
        match self {
            Dtype::U16 => 2,
            Dtype::U32 => 4,
        }
    }

    /// Stable name used in messages, CLI flags and reports.
    pub fn label(self) -> &'static str {
        match self {
            Dtype::U16 => "u16",
            Dtype::U32 => "u32",
        }
    }

    fn code(self) -> u16 {
        match self {
            Dtype::U16 => 1,
            Dtype::U32 => 2,
        }
    }

    fn from_code(code: u16) -> Result<Self> {
        match code {
            1 => Ok(Dtype::U16),
            2 => Ok(Dtype::U32),
            other => Err(Error::msg(format!(
                "未知 dtype 代码 {other}（1 = u16, 2 = u32）"
            ))),
        }
    }
}

// ---------------------------------------------------------------------------
// Checked little-endian readers
// ---------------------------------------------------------------------------

fn u16_at(bytes: &[u8], off: usize) -> u16 {
    let mut b = [0u8; 2];
    b.copy_from_slice(&bytes[off..off + 2]);
    u16::from_le_bytes(b)
}

fn u32_at(bytes: &[u8], off: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&bytes[off..off + 4]);
    u32::from_le_bytes(b)
}

fn u64_at(bytes: &[u8], off: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[off..off + 8]);
    u64::from_le_bytes(b)
}

// ---------------------------------------------------------------------------
// Read-only file mapping: mmap on Unix, whole-file buffer elsewhere
// ---------------------------------------------------------------------------

#[cfg(unix)]
mod map_sys {
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;
    use std::os::raw::{c_int, c_void};
    use std::path::Path;

    use crate::error::{Error, Result};

    const PROT_READ: c_int = 1;
    const MAP_PRIVATE: c_int = 2;
    const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;
    const MADV_SEQUENTIAL: c_int = 2;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }

    pub struct MmapFile {
        ptr: *mut c_void,
        len: usize,
    }

    impl MmapFile {
        pub fn map(file: &File, path: &Path) -> Result<Self> {
            let len = file.metadata()?.len();
            if len == 0 {
                return Err(Error::msg(format!(
                    "语料文件 {} 为空（0 字节），拒绝 mmap",
                    path.display()
                )));
            }
            let len = usize::try_from(len).map_err(|_| {
                Error::msg(format!("语料文件 {} 过大，超出 usize 范围", path.display()))
            })?;
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr.is_null() || ptr == MAP_FAILED {
                return Err(Error::msg(format!(
                    "mmap 语料文件 {}（{len} 字节）失败: {}",
                    path.display(),
                    io::Error::last_os_error()
                )));
            }
            unsafe {
                madvise(ptr, len, MADV_SEQUENTIAL);
            }
            Ok(MmapFile { ptr, len })
        }

        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
        }
    }

    impl Drop for MmapFile {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                unsafe {
                    munmap(self.ptr, self.len);
                }
            }
        }
    }

    unsafe impl Send for MmapFile {}
    unsafe impl Sync for MmapFile {}
}

#[cfg(not(unix))]
mod map_sys {
    use std::fs::File;
    use std::path::Path;

    use crate::error::{Error, Result};

    pub struct MmapFile {
        data: Vec<u8>,
    }

    impl MmapFile {
        pub fn map(_file: &File, path: &Path) -> Result<Self> {
            let data = std::fs::read(path)
                .map_err(|e| Error::msg(format!("读取语料 {} 失败: {e}", path.display())))?;
            if data.is_empty() {
                return Err(Error::msg(format!(
                    "语料文件 {} 为空（0 字节）",
                    path.display()
                )));
            }
            Ok(MmapFile { data })
        }

        pub fn as_slice(&self) -> &[u8] {
            &self.data
        }
    }
}

use map_sys::MmapFile;

// ---------------------------------------------------------------------------
// Small I/O helpers
// ---------------------------------------------------------------------------

/// A temp path in the destination directory so the final `rename` is atomic.
fn temp_sibling(path: &Path, tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| String::from("corpus.mftc"));
    path.with_file_name(format!(
        ".{name}.{}.{nanos}.{seq}.{tag}.tmp",
        std::process::id()
    ))
}

/// A `Write` adapter that feeds every byte into a running CRC-32.
struct CrcSink<W: Write> {
    inner: W,
    crc: u32,
}

impl<W: Write> CrcSink<W> {
    fn new(inner: W) -> Self {
        CrcSink { inner, crc: 0 }
    }

    fn into_parts(self) -> (W, u32) {
        (self.inner, self.crc)
    }
}

impl<W: Write> Write for CrcSink<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.crc = crc32_update(self.crc, &buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

// ---------------------------------------------------------------------------
// Streaming writer
// ---------------------------------------------------------------------------

/// Builds an `MFTC` shard without ever holding the token payload in memory.
///
/// Tokens are appended to a temporary sibling file as they arrive; only the
/// `doc_count * 8` document offsets are kept in RAM.  [`TokenShardWriter::finish`]
/// then writes the header and offset table, copies the payload through the CRC
/// sink, appends the checksum and atomically renames the result into place.
///
/// Dropping a writer without calling [`TokenShardWriter::finish`] leaves the
/// temporary payload file behind (the destination is never touched).
pub struct TokenShardWriter {
    path: PathBuf,
    payload_path: PathBuf,
    dtype: Dtype,
    vocab_size: u32,
    payload: BufWriter<File>,
    offsets: Vec<u64>,
    token_count: u64,
}

impl TokenShardWriter {
    /// Create a writer that will produce `path`.
    ///
    /// A temporary `<path>.tmp` sibling is created immediately; it is removed by
    /// [`TokenShardWriter::finish`].
    pub fn new(path: &Path, dtype: Dtype, vocab_size: u32) -> Result<Self> {
        if vocab_size == 0 {
            return Err(Error::msg("vocab_size 必须大于 0"));
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let payload_path = temp_sibling(path, "payload");
        let file = File::create(&payload_path).map_err(|e| {
            Error::msg(format!("创建临时分片 {} 失败: {e}", payload_path.display()))
        })?;
        Ok(TokenShardWriter {
            path: path.to_path_buf(),
            payload_path,
            dtype,
            vocab_size,
            payload: BufWriter::new(file),
            offsets: Vec::new(),
            token_count: 0,
        })
    }

    /// Append one document.  Ids are checked against `vocab_size` and, for
    /// [`Dtype::U16`], against the 16-bit range before anything is written.
    pub fn add_doc(&mut self, tokens: &[u32]) -> Result<()> {
        if self.offsets.len() >= u32::MAX as usize {
            return Err(Error::msg("文档数超过 u32 上限"));
        }
        let doc = self.offsets.len();
        if self.token_count.checked_add(tokens.len() as u64).is_none() {
            return Err(Error::msg("token 总数超过 u64 上限"));
        }
        for (i, &t) in tokens.iter().enumerate() {
            if t >= self.vocab_size {
                return Err(Error::msg(format!(
                    "文档 {doc} 的第 {i} 个 token = {t} 超出 vocab_size {}",
                    self.vocab_size
                )));
            }
            if self.dtype == Dtype::U16 && t > u16::MAX as u32 {
                return Err(Error::msg(format!(
                    "文档 {doc} 的第 {i} 个 token = {t} 超出 u16 范围（dtype = u16）"
                )));
            }
        }

        let width = self.dtype.width();
        let mut buf = Vec::with_capacity(tokens.len().min(4096) * width);
        for chunk in tokens.chunks(4096) {
            buf.clear();
            for &t in chunk {
                match self.dtype {
                    Dtype::U16 => buf.extend_from_slice(&(t as u16).to_le_bytes()),
                    Dtype::U32 => buf.extend_from_slice(&t.to_le_bytes()),
                }
            }
            self.payload.write_all(&buf)?;
        }

        self.offsets.push(self.token_count);
        self.token_count += tokens.len() as u64;
        Ok(())
    }

    /// Write header + offsets + payload + CRC and atomically rename into place.
    pub fn finish(self) -> Result<()> {
        let payload_path = self.payload_path.clone();
        let out_tmp = temp_sibling(&self.path, "final");
        let result = self.write_output(&out_tmp);
        // The payload temp is always disposable once the output exists (or the
        // build failed); the half-written output is dropped on failure.
        let _ = fs::remove_file(&payload_path);
        if result.is_err() {
            let _ = fs::remove_file(&out_tmp);
        }
        result
    }

    fn write_output(self, out_tmp: &Path) -> Result<()> {
        let TokenShardWriter {
            path,
            payload_path,
            dtype,
            vocab_size,
            payload,
            offsets,
            token_count,
        } = self;

        // Flush and close the payload before copying it back out.
        let file = payload
            .into_inner()
            .map_err(|e| Error::msg(format!("刷新临时分片失败: {}", e.into_error())))?;
        file.sync_all()?;
        drop(file);

        let payload_len = fs::metadata(&payload_path)?.len();
        let expected_payload = token_count
            .checked_mul(dtype.width() as u64)
            .ok_or_else(|| Error::msg("token 字节数溢出 u64"))?;
        if payload_len != expected_payload {
            return Err(Error::msg(format!(
                "临时分片长度 {payload_len} 与 token 数 {token_count} * {} 不一致",
                dtype.width()
            )));
        }

        let doc_count =
            u32::try_from(offsets.len()).map_err(|_| Error::msg("文档数超过 u32 上限"))?;

        let out = File::create(out_tmp)
            .map_err(|e| Error::msg(format!("创建分片 {} 失败: {e}", out_tmp.display())))?;
        let mut w = CrcSink::new(BufWriter::new(out));

        w.write_all(&MAGIC)?;
        w.write_all(&VERSION.to_le_bytes())?;
        w.write_all(&dtype.code().to_le_bytes())?;
        w.write_all(&vocab_size.to_le_bytes())?;
        w.write_all(&doc_count.to_le_bytes())?;
        w.write_all(&token_count.to_le_bytes())?;
        w.write_all(&FLAGS_NONE.to_le_bytes())?;
        for &off in &offsets {
            w.write_all(&off.to_le_bytes())?;
        }

        let mut src = BufReader::new(File::open(&payload_path).map_err(|e| {
            Error::msg(format!(
                "重新打开临时分片 {} 失败: {e}",
                payload_path.display()
            ))
        })?);
        let copied = io::copy(&mut src, &mut w)?;
        if copied != payload_len {
            return Err(Error::msg(format!(
                "拷贝 token 载荷不完整: 期望 {payload_len} 字节，实际 {copied}"
            )));
        }

        w.flush()?;
        let (mut bw, crc) = w.into_parts();
        bw.write_all(&crc.to_le_bytes())?;
        bw.flush()?;
        let file = bw
            .into_inner()
            .map_err(|e| Error::msg(format!("写分片失败: {}", e.into_error())))?;
        file.sync_all()?;
        drop(file);
        crate::platform::replace_file(out_tmp, &path)
            .map_err(|e| Error::msg(format!("重命名分片 {} 失败: {e}", path.display())))?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// mmap reader
// ---------------------------------------------------------------------------

/// A read-only, memory-mapped `MFTC` shard.
///
/// `open` validates the structure and every token id in one sequential pass.
/// The CRC is *not* computed on open; call [`TokenCorpus::verify_crc`] (or use
/// [`TokenCorpus::open_verified`]) for that.
pub struct TokenCorpus {
    map: MmapFile,
    path: PathBuf,
    dtype: Dtype,
    vocab_size: u32,
    doc_count: u32,
    token_count: u64,
    offsets_off: usize,
    tokens_off: usize,
    crc_off: usize,
}

impl TokenCorpus {
    /// mmap `path` and validate its `MFTC` structure (without a CRC scan).
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .map_err(|e| Error::msg(format!("打开语料 {} 失败: {e}", path.display())))?;
        let file_len = file.metadata()?.len();
        if file_len == 0 {
            return Err(Error::msg(format!(
                "语料文件 {} 为空（0 字节），不是 MFTC 文件",
                path.display()
            )));
        }
        if file_len < (HEADER_LEN + CRC_LEN) as u64 {
            return Err(Error::msg(format!(
                "语料文件 {} 过短（{file_len} 字节），不是 MFTC 文件",
                path.display()
            )));
        }

        let map = MmapFile::map(&file, path)?;
        drop(file);
        let bytes = map.as_slice();

        if bytes[0..4] != MAGIC {
            return Err(Error::msg(format!(
                "语料文件 {} 魔数不是 MFTC",
                path.display()
            )));
        }
        let version = u16_at(bytes, 4);
        if version != VERSION {
            return Err(Error::msg(format!(
                "语料文件 {} 版本 {version} 不受支持（期望 {VERSION}）",
                path.display()
            )));
        }
        let dtype = Dtype::from_code(u16_at(bytes, 6))?;
        let vocab_size = u32_at(bytes, 8);
        if vocab_size == 0 {
            return Err(Error::msg(format!(
                "语料文件 {} 的 vocab_size = 0",
                path.display()
            )));
        }
        let doc_count = u32_at(bytes, 12);
        let token_count = u64_at(bytes, 16);
        let flags = u64_at(bytes, 24);
        if flags != FLAGS_NONE {
            return Err(Error::msg(format!(
                "语料文件 {} 带未知 flags {flags:#x}",
                path.display()
            )));
        }

        // Exact length: header + offsets + tokens + crc.  Compute in u128 so a
        // hostile header cannot overflow `usize`.
        let offsets_off = HEADER_LEN;
        let tokens_off = HEADER_LEN as u128 + doc_count as u128 * 8;
        let crc_off = tokens_off + token_count as u128 * dtype.width() as u128;
        let expected = crc_off + CRC_LEN as u128;
        if expected != bytes.len() as u128 {
            return Err(Error::msg(format!(
                "语料文件 {} 长度 {} 与头声明不一致（doc_count {doc_count}, token_count {token_count}, dtype {} 需要 {} 字节）",
                path.display(),
                bytes.len(),
                dtype.label(),
                expected
            )));
        }
        let tokens_off = tokens_off as usize;
        let crc_off = crc_off as usize;

        // Document offsets must be monotonic and inside [0, token_count].
        let mut prev = 0u64;
        for (i, chunk) in bytes[offsets_off..tokens_off]
            .as_chunks::<8>()
            .0
            .iter()
            .enumerate()
        {
            let off = u64::from_le_bytes(*chunk);
            if off > token_count {
                return Err(Error::msg(format!(
                    "文档 {i} 起始偏移 {off} 超过 token_count {token_count}"
                )));
            }
            if off < prev {
                return Err(Error::msg(format!(
                    "文档 {i} 起始偏移 {off} 逆序（前一个为 {prev}）"
                )));
            }
            prev = off;
        }

        // Token ids must all be inside the vocabulary.
        match dtype {
            Dtype::U16 => {
                for (i, chunk) in bytes[tokens_off..crc_off]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .enumerate()
                {
                    let t = u16::from_le_bytes(*chunk) as u32;
                    if t >= vocab_size {
                        return Err(Error::msg(format!(
                            "token[{i}] = {t} 超出 vocab_size {vocab_size}"
                        )));
                    }
                }
            }
            Dtype::U32 => {
                for (i, chunk) in bytes[tokens_off..crc_off]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .enumerate()
                {
                    let t = u32::from_le_bytes(*chunk);
                    if t >= vocab_size {
                        return Err(Error::msg(format!(
                            "token[{i}] = {t} 超出 vocab_size {vocab_size}"
                        )));
                    }
                }
            }
        }

        Ok(TokenCorpus {
            map,
            path: path.to_path_buf(),
            dtype,
            vocab_size,
            doc_count,
            token_count,
            offsets_off,
            tokens_off,
            crc_off,
        })
    }

    /// Like [`TokenCorpus::open`], but also verify the trailing CRC-32.
    pub fn open_verified(path: &Path) -> Result<Self> {
        let corpus = Self::open(path)?;
        corpus.verify_crc()?;
        Ok(corpus)
    }

    /// Recompute the CRC-32 over every byte before the footer and compare it
    /// with the stored value.
    pub fn verify_crc(&self) -> Result<()> {
        let bytes = self.map.as_slice();
        let want = u32_at(bytes, self.crc_off);
        let got = crc32_update(0, &bytes[..self.crc_off]);
        if got != want {
            return Err(Error::msg(format!(
                "CRC 校验失败: 文件 {} 记录 {want:#010x}, 实际 {got:#010x}",
                self.path.display()
            )));
        }
        Ok(())
    }

    pub fn token_count(&self) -> u64 {
        self.token_count
    }

    pub fn doc_count(&self) -> u32 {
        self.doc_count
    }

    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    #[allow(dead_code)]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Token range `[start, end)` of document `doc`.
    ///
    /// Documents are contiguous and never cross, so the last document simply
    /// runs until `token_count`.
    pub fn doc_range(&self, doc: usize) -> Result<std::ops::Range<usize>> {
        if doc >= self.doc_count as usize {
            return Err(Error::msg(format!(
                "文档下标 {doc} 超出 doc_count {}",
                self.doc_count
            )));
        }
        let start = self.offset_at(doc);
        let end = if doc + 1 < self.doc_count as usize {
            self.offset_at(doc + 1)
        } else {
            self.token_count
        };
        let start = usize::try_from(start)
            .map_err(|_| Error::msg(format!("文档 {doc} 起始偏移 {start} 超出 usize")))?;
        let end = usize::try_from(end)
            .map_err(|_| Error::msg(format!("文档 {doc} 结束偏移 {end} 超出 usize")))?;
        if start > end {
            return Err(Error::msg(format!("文档 {doc} 的范围非法: {start}..{end}")));
        }
        Ok(start..end)
    }

    /// Read one token by its global index.
    #[allow(dead_code)]
    pub fn token_at(&self, index: usize) -> Result<u32> {
        if index as u64 >= self.token_count {
            return Err(Error::msg(format!(
                "token 下标 {index} 超出 token_count {}",
                self.token_count
            )));
        }
        let bytes = self.map.as_slice();
        let off = self.tokens_off + index * self.dtype.width();
        match self.dtype {
            Dtype::U16 => Ok(u16_at(bytes, off) as u32),
            Dtype::U32 => Ok(u32_at(bytes, off)),
        }
    }

    /// Copy `tokens[start .. end]` into `out`, replacing its previous contents.
    #[allow(clippy::ptr_arg)] // the fixed public API takes `&mut Vec<u32>`
    pub fn copy_range(&self, start: usize, end: usize, out: &mut Vec<u32>) -> Result<()> {
        if start > end {
            return Err(Error::msg(format!(
                "copy_range: start {start} 大于 end {end}"
            )));
        }
        if end as u64 > self.token_count {
            return Err(Error::msg(format!(
                "copy_range: end {end} 超出 token_count {}",
                self.token_count
            )));
        }
        let width = self.dtype.width();
        let bytes = self.map.as_slice();
        let from = self.tokens_off + start * width;
        let to = self.tokens_off + end * width;
        out.clear();
        out.reserve(end - start);
        match self.dtype {
            Dtype::U16 => {
                for chunk in bytes[from..to].as_chunks::<2>().0 {
                    out.push(u16::from_le_bytes(*chunk) as u32);
                }
            }
            Dtype::U32 => {
                for chunk in bytes[from..to].as_chunks::<4>().0 {
                    out.push(u32::from_le_bytes(*chunk));
                }
            }
        }
        Ok(())
    }

    fn offset_at(&self, doc: usize) -> u64 {
        let off = self.offsets_off + doc * 8;
        u64_at(self.map.as_slice(), off)
    }
}

// ---------------------------------------------------------------------------
// DataLoader
// ---------------------------------------------------------------------------

/// One prefetched training batch: `batch_size` rows of `seq_len` tokens each,
/// laid out contiguously, with `target` being `input` shifted by one position
/// and still confined to the same document as its row.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct Batch {
    pub input: Vec<u32>,
    pub target: Vec<u32>,
    pub batch_size: usize,
    pub seq_len: usize,
}

/// Multi-threaded sampled loader over a [`TokenCorpus`].
///
/// Workers sample documents and stream [`Batch`] values through a bounded
/// channel; when the consumer is slower than the workers the `send` blocks,
/// which is the backpressure that keeps memory bounded.  Dropping the loader
/// raises a stop flag and drops the receiver, which wakes any worker blocked in
/// `send`, and then joins every thread (no deadlock).
pub struct DataLoader {
    rx: Option<Receiver<Result<Batch>>>,
    stop: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
}

impl DataLoader {
    /// Spawn `workers` prefetch threads (at least one).
    ///
    /// Fails up front when no document is long enough for `seq_len + 1` tokens,
    /// so a worker error later means a genuine I/O problem.
    pub fn new(
        corpus: Arc<TokenCorpus>,
        batch_size: usize,
        seq_len: usize,
        workers: usize,
        seed: u64,
    ) -> Result<Self> {
        if batch_size == 0 {
            return Err(Error::msg("batch_size 必须大于 0"));
        }
        if seq_len == 0 {
            return Err(Error::msg("seq_len 必须大于 0"));
        }
        let need = seq_len
            .checked_add(1)
            .ok_or_else(|| Error::msg("seq_len 过大"))?;
        if batch_size.checked_mul(seq_len).is_none() {
            return Err(Error::msg("batch_size * seq_len 过大"));
        }
        let workers = workers.max(1);
        let doc_count = corpus.doc_count() as usize;
        if doc_count == 0 {
            return Err(Error::msg("语料库没有文档（doc_count = 0），无法采样"));
        }

        // Precompute the documents that can hold one full sample.  This is
        // `4 * doc_count` bytes and makes every draw O(1) without rejection
        // loops when most documents are short.
        let mut eligible: Vec<u32> = Vec::new();
        for doc in 0..doc_count {
            let range = corpus.doc_range(doc)?;
            if range.end - range.start >= need {
                eligible.push(doc as u32);
            }
        }
        if eligible.is_empty() {
            return Err(Error::msg(format!(
                "没有文档长度 >= seq_len + 1 = {need}（共 {doc_count} 个文档），无法构造训练样本"
            )));
        }
        let eligible = Arc::new(eligible);

        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel::<Result<Batch>>(workers.saturating_mul(2).max(2));
        let mut handles: Vec<JoinHandle<()>> = Vec::with_capacity(workers);

        for worker in 0..workers {
            let tx = tx.clone();
            let worker_stop = Arc::clone(&stop);
            let worker_corpus = Arc::clone(&corpus);
            let worker_docs = Arc::clone(&eligible);
            let spawned = thread::Builder::new()
                .name(format!("mftc-loader-{worker}"))
                .spawn(move || {
                    let mut rng = Rng::new(seed.wrapping_add(worker as u64));
                    loop {
                        if worker_stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let item = sample_batch(
                            worker_corpus.as_ref(),
                            worker_docs.as_slice(),
                            &mut rng,
                            batch_size,
                            seq_len,
                        );
                        let failed = item.is_err();
                        if tx.send(item).is_err() {
                            break;
                        }
                        if failed {
                            // No point letting the other workers flood a
                            // channel the consumer will abandon.
                            worker_stop.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                });
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(e) => {
                    stop.store(true, Ordering::Relaxed);
                    // The receiver is still alive here, but dropping it and
                    // joining the already-spawned workers prevents leaks.
                    drop(rx);
                    for handle in handles.drain(..) {
                        let _ = handle.join();
                    }
                    return Err(Error::msg(format!("启动 DataLoader 工作线程失败: {e}")));
                }
            }
        }
        drop(tx);

        Ok(DataLoader {
            rx: Some(rx),
            stop,
            handles,
        })
    }

    /// Block until the next prefetched batch is ready.
    pub fn next_batch(&mut self) -> Result<Batch> {
        let rx = self
            .rx
            .as_ref()
            .ok_or_else(|| Error::msg("DataLoader 已关闭"))?;
        match rx.recv() {
            Ok(item) => item,
            Err(_) => Err(Error::msg("DataLoader 工作线程已全部退出")),
        }
    }
}

impl Drop for DataLoader {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // Dropping the receiver makes a blocked `SyncSender::send` return an
        // error, so no worker can wait on the consumer forever.
        self.rx.take();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Draw `batch_size` windows that each live inside one document.
fn sample_batch(
    corpus: &TokenCorpus,
    documents: &[u32],
    rng: &mut Rng,
    batch_size: usize,
    seq_len: usize,
) -> Result<Batch> {
    let need = seq_len + 1;
    let mut input = Vec::with_capacity(batch_size * seq_len);
    let mut target = Vec::with_capacity(batch_size * seq_len);
    let mut window = Vec::with_capacity(need);
    for _ in 0..batch_size {
        let doc = documents[rng.below(documents.len())] as usize;
        let range = corpus.doc_range(doc)?;
        let len = range.end - range.start;
        if len < need {
            return Err(Error::msg(format!(
                "文档 {doc} 长度 {len} 不足以容纳 {need} 个 token"
            )));
        }
        // `len >= need`, so the inclusive upper bound `len - need` is valid.
        let start = range.start + rng.below(len - need + 1);
        window.clear();
        corpus.copy_range(start, start + need, &mut window)?;
        target.extend_from_slice(&window[1..]);
        window.truncate(seq_len);
        input.extend_from_slice(&window);
    }
    Ok(Batch {
        input,
        target,
        batch_size,
        seq_len,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "microforge-corpus-{}-{nanos}-{tag}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_shard(path: &Path, dtype: Dtype, vocab: u32, docs: &[Vec<u32>]) {
        let mut writer = TokenShardWriter::new(path, dtype, vocab).unwrap();
        for doc in docs {
            writer.add_doc(doc).unwrap();
        }
        writer.finish().unwrap();
    }

    #[test]
    fn dtype_parse_width_label() {
        assert_eq!(Dtype::parse("u16").unwrap(), Dtype::U16);
        assert_eq!(Dtype::parse("U32").unwrap(), Dtype::U32);
        assert_eq!(Dtype::parse("uint16").unwrap(), Dtype::U16);
        assert!(Dtype::parse("float32").is_err());
        assert_eq!(Dtype::U16.width(), 2);
        assert_eq!(Dtype::U32.width(), 4);
        assert_eq!(Dtype::U16.label(), "u16");
        assert_eq!(Dtype::U32.label(), "u32");
    }

    #[test]
    fn u16_roundtrip() {
        let dir = temp_dir("u16");
        let path = dir.join("corpus-u16.mftc");
        let docs = vec![vec![1u32, 2, 3], vec![4, 5], vec![6, 7, 8, 9], vec![10]];
        write_shard(&path, Dtype::U16, 64, &docs);

        let corpus = TokenCorpus::open_verified(&path).unwrap();
        assert_eq!(corpus.dtype(), Dtype::U16);
        assert_eq!(corpus.vocab_size(), 64);
        assert_eq!(corpus.doc_count(), 4);
        assert_eq!(corpus.token_count(), 10);
        assert_eq!(corpus.path(), path.as_path());

        // `copy_range` replaces the destination buffer, so gather one doc at a
        // time and concatenate.
        let mut flat = Vec::new();
        for doc in 0..corpus.doc_count() as usize {
            let range = corpus.doc_range(doc).unwrap();
            let mut part = Vec::new();
            corpus
                .copy_range(range.start, range.end, &mut part)
                .unwrap();
            flat.extend_from_slice(&part);
        }
        let want: Vec<u32> = docs.iter().flatten().copied().collect();
        assert_eq!(flat, want);
        corpus.verify_crc().unwrap();
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn u32_roundtrip() {
        let dir = temp_dir("u32");
        let path = dir.join("corpus-u32.mftc");
        let docs = vec![
            vec![0u32, 70_000, 1],
            vec![131_000, 65_535, 65_536],
            vec![199_999],
        ];
        write_shard(&path, Dtype::U32, 200_000, &docs);

        let corpus = TokenCorpus::open_verified(&path).unwrap();
        assert_eq!(corpus.dtype(), Dtype::U32);
        assert_eq!(corpus.vocab_size(), 200_000);
        assert_eq!(corpus.doc_count(), 3);
        assert_eq!(corpus.token_count(), 7);
        for (i, &want) in docs.iter().flatten().enumerate() {
            assert_eq!(corpus.token_at(i).unwrap(), want);
        }
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn doc_ranges_token_at_copy_range() {
        let dir = temp_dir("ranges");
        let path = dir.join("ranges.mftc");
        let doc0: Vec<u32> = (0..10).collect();
        let doc1: Vec<u32> = (100..105).collect();
        let doc2: Vec<u32> = (200..207).collect();
        write_shard(
            &path,
            Dtype::U16,
            1024,
            &[doc0.clone(), doc1.clone(), doc2.clone()],
        );

        let corpus = TokenCorpus::open_verified(&path).unwrap();
        assert_eq!(corpus.doc_range(0).unwrap(), 0..10);
        assert_eq!(corpus.doc_range(1).unwrap(), 10..15);
        assert_eq!(corpus.doc_range(2).unwrap(), 15..22);

        assert_eq!(corpus.token_at(0).unwrap(), 0);
        assert_eq!(corpus.token_at(9).unwrap(), 9);
        assert_eq!(corpus.token_at(10).unwrap(), 100);
        assert_eq!(corpus.token_at(15).unwrap(), 200);
        assert_eq!(corpus.token_at(21).unwrap(), 206);

        // copy_range replaces the buffer and can straddle documents: the
        // loader never does this, but the reader must be exact.
        let mut buf = vec![999; 3];
        corpus.copy_range(8, 12, &mut buf).unwrap();
        assert_eq!(buf, vec![8, 9, 100, 101]);
        let mut empty = vec![1, 2];
        corpus.copy_range(22, 22, &mut empty).unwrap();
        assert!(empty.is_empty());

        assert!(corpus.doc_range(3).is_err());
        assert!(corpus.token_at(22).is_err());
        assert!(corpus.copy_range(0, 23, &mut buf).is_err());
        assert!(corpus.copy_range(5, 4, &mut buf).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn corrupted_crc_is_rejected() {
        let dir = temp_dir("crc");
        let path = dir.join("crc.mftc");
        let docs = vec![vec![1u32, 2, 3, 4], vec![5, 6, 7]];
        write_shard(&path, Dtype::U32, 100, &docs);
        TokenCorpus::open_verified(&path).unwrap();

        // Corrupt the footer CRC: `open` still succeeds (no full CRC scan on
        // open), but both verification paths reject the file.
        let mut bytes = fs::read(&path).unwrap();
        let len = bytes.len();
        bytes[len - 1] ^= 0xFF;
        fs::write(&path, &bytes).unwrap();
        assert!(TokenCorpus::open(&path).is_ok());
        assert!(TokenCorpus::open(&path).unwrap().verify_crc().is_err());
        assert!(TokenCorpus::open_verified(&path).is_err());

        // Corrupt one token byte (the low byte of the first token: the id stays
        // < vocab_size so the structural validation still passes).
        let mut bytes = fs::read(&path).unwrap();
        let tokens_off = HEADER_LEN + 2 * 8;
        bytes[tokens_off] ^= 0x01;
        fs::write(&path, &bytes).unwrap();
        assert!(TokenCorpus::open(&path).is_ok());
        assert!(TokenCorpus::open(&path).unwrap().verify_crc().is_err());
        assert!(TokenCorpus::open_verified(&path).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bad_header_and_truncation_rejected() {
        let dir = temp_dir("header");
        let docs = vec![vec![1u32, 2, 3], vec![4, 5]];
        let path = dir.join("bad.mftc");
        write_shard(&path, Dtype::U16, 32, &docs);

        // Wrong magic.
        let mut bytes = fs::read(&path).unwrap();
        bytes[0] ^= 0xFF;
        fs::write(&path, &bytes).unwrap();
        assert!(TokenCorpus::open(&path).is_err());

        // Unsupported version.
        let mut bytes = fs::read(&path).unwrap();
        bytes[0] ^= 0xFF; // restore magic
        bytes[4] = 2;
        fs::write(&path, &bytes).unwrap();
        assert!(TokenCorpus::open(&path).is_err());

        // Truncated file: the declared length no longer matches.
        let path2 = dir.join("short.mftc");
        write_shard(&path2, Dtype::U16, 32, &docs);
        let len = fs::metadata(&path2).unwrap().len();
        let file = fs::OpenOptions::new().write(true).open(&path2).unwrap();
        file.set_len(len - 1).unwrap();
        drop(file);
        assert!(TokenCorpus::open(&path2).is_err());

        // Empty file is rejected before mmap.
        let path3 = dir.join("empty.mftc");
        fs::write(&path3, b"").unwrap();
        assert!(TokenCorpus::open(&path3).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn writer_validates_ids() {
        let dir = temp_dir("writer-check");
        let path = dir.join("w.mftc");
        // vocab is large enough for 65_536, but dtype u16 cannot store it.
        let mut writer = TokenShardWriter::new(&path, Dtype::U16, 70_000).unwrap();
        assert!(writer.add_doc(&[65_536]).is_err());
        assert!(writer.add_doc(&[70_000]).is_err());
        assert!(writer.add_doc(&[1, 2, 3]).is_ok());
        drop(writer);

        assert!(TokenShardWriter::new(&dir.join("zero.mftc"), Dtype::U32, 0).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn dataloader_shapes_shift_and_document_boundaries() {
        let dir = temp_dir("loader");
        let path = dir.join("loader.mftc");
        // Three documents with disjoint, easily recognisable token bands.
        let doc0: Vec<u32> = (0..16).collect();
        let doc1: Vec<u32> = (1000..1016).collect();
        let doc2: Vec<u32> = (2000..2016).collect();
        write_shard(
            &path,
            Dtype::U32,
            3000,
            &[doc0.clone(), doc1.clone(), doc2.clone()],
        );
        let corpus = Arc::new(TokenCorpus::open_verified(&path).unwrap());

        let batch_size = 4usize;
        let seq_len = 8usize;
        let mut loader = DataLoader::new(Arc::clone(&corpus), batch_size, seq_len, 3, 42).unwrap();

        for _ in 0..25 {
            let batch = loader.next_batch().unwrap();
            assert_eq!(batch.batch_size, batch_size);
            assert_eq!(batch.seq_len, seq_len);
            assert_eq!(batch.input.len(), batch_size * seq_len);
            assert_eq!(batch.target.len(), batch_size * seq_len);

            for row in 0..batch_size {
                let base = row * seq_len;
                let tokens = &batch.input[base..base + seq_len];
                let band = tokens[0] / 1000 * 1000; // 0, 1000 or 2000
                for &t in tokens {
                    assert!(
                        (band..band + 16).contains(&t),
                        "row {row} crossed a document: token {t} not in band {band}"
                    );
                }
                // Target is the same window shifted by one and never leaves
                // the row's document either.
                for i in 0..seq_len - 1 {
                    assert_eq!(batch.target[base + i], batch.input[base + i + 1]);
                }
                let last = batch.target[base + seq_len - 1];
                assert!(
                    (band..band + 16).contains(&last),
                    "target shift crossed a document: token {last} not in band {band}"
                );
            }
        }
        drop(loader);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn dataloader_rejects_short_documents_and_empty_corpus() {
        let dir = temp_dir("loader-errors");
        let short = dir.join("short.mftc");
        write_shard(&short, Dtype::U16, 100, &[vec![1, 2, 3, 4], vec![5, 6, 7]]);
        let corpus = Arc::new(TokenCorpus::open_verified(&short).unwrap());
        // seq_len + 1 = 5 tokens are needed, the longest doc has 4.
        let err = match DataLoader::new(Arc::clone(&corpus), 2, 4, 2, 1) {
            Ok(_) => panic!("短文档不应能构造 DataLoader"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("没有"), "unexpected error: {err}");
        assert!(DataLoader::new(Arc::clone(&corpus), 0, 1, 1, 1).is_err());
        assert!(DataLoader::new(Arc::clone(&corpus), 1, 0, 1, 1).is_err());

        let empty = dir.join("empty-corpus.mftc");
        write_shard(&empty, Dtype::U16, 100, &[]);
        let corpus = Arc::new(TokenCorpus::open(&empty).unwrap());
        assert_eq!(corpus.doc_count(), 0);
        assert!(DataLoader::new(corpus, 1, 1, 1, 1).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn dataloader_drop_does_not_deadlock() {
        let dir = temp_dir("loader-drop");
        let path = dir.join("drop.mftc");
        let docs: Vec<Vec<u32>> = (0..4)
            .map(|d| (0..32).map(|i| d * 100 + i).collect())
            .collect();
        write_shard(&path, Dtype::U16, 1024, &docs);
        let corpus = Arc::new(TokenCorpus::open_verified(&path).unwrap());

        // Deep prefetch queue that the consumer never drains: dropping must
        // wake the blocked workers and join them.
        let mut loader = DataLoader::new(corpus, 8, 16, 4, 7).unwrap();
        let _ = loader.next_batch().unwrap();
        drop(loader);
        fs::remove_dir_all(&dir).ok();
    }
}
