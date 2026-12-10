//! Byte-level BPE tokenizer, on-disk format `MFBP` (version 1).
//!
//! The tokenizer learns merges over *bytes* rather than characters: the base
//! vocabulary is the 256 single-byte strings and every merge appends one new
//! token.  Because the base alphabet covers every byte, any valid UTF-8 input
//! can be represented and, more importantly, reconstructed exactly, without
//! the `<unk>` handling a word/subword vocabulary would need.
//!
//! # Exact-roundtrip chunking (BBPE)
//!
//! Before counting pairs, a text is cut into line chunks: a chunk ends right
//! after every `\n` and the newline byte stays inside the chunk.  The chunks
//! are contiguous and cover every byte of the input, so concatenating them
//! reproduces `text` byte for byte.  BPE merges are only ever applied *inside*
//! a chunk, which means a merge may span spaces and punctuation inside a line
//! (true byte-level BPE) but never crosses a line boundary.  The same chunking
//! is used for training and for encoding, and the token table stores raw bytes,
//! therefore
//!
//! ```text
//! bpe.decode(&bpe.encode(text)) == text
//! ```
//!
//! holds for every `text: &str`, including CJK text and emoji.
//!
//! # Training ([`Bpe::train`])
//!
//! 1. Split every input text into chunks and count how often each *unique*
//!    byte string occurs.  At most `max_unique` chunks are kept — most
//!    frequent first, ties broken by the raw bytes — so the per-merge cost is
//!    proportional to the number of distinct chunks, not to the corpus size.
//! 2. Start with the 256 byte tokens.
//! 3. Count weighted adjacent pairs over the unique chunks, pick the most
//!    frequent pair with a count of at least 2 (ties: lexicographically
//!    smallest `(left, right)` id pair), append token id `256 + merge_index`
//!    and merge every occurrence of that pair in every chunk.
//! 4. Stop at `requested_vocab`, at [`MAX_VOCAB`], or when no pair occurs
//!    twice.
//!
//! # Encoding ([`Bpe::encode`])
//!
//! Each chunk starts as its byte ids and is reduced by always applying the
//! adjacent pair with the smallest merge rank (rank == merge index).  The
//! implementation drives that order with a binary heap plus a linked list of
//! live positions, so encoding a chunk costs `O(n log n)` instead of
//! rescanning it for every single merge; the resulting segmentation is the
//! same as the naive "rescan for the lowest-rank pair" loop.
//!
//! # File format (`MFBP`)
//!
//! ```text
//! magic   [u8; 4] = b"MFBP"
//! version u16     = 1
//! flags   u16     = 0
//! vocab   u32     = 256 + merge_count
//! merges  u32     = merge_count
//! pairs   [ (u32 left, u32 right); merge_count ]
//! crc     u32     = CRC-32 over every preceding byte
//! ```
//!
//! [`Bpe::save`] writes a `.tmp` file and renames it into place, so a crash
//! during a save cannot destroy a good tokenizer.  [`Bpe::load`] validates the
//! magic, version, exact length, CRC and the merge graph before rebuilding the
//! merge ranks and the token byte strings.

use std::cmp::Reverse;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::crc::{crc32, crc32_update};
use crate::error::{Error, Result};

/// Number of base tokens: one for every possible byte value.

#[derive(Default)]
struct FastHasher(u64);

impl FastHasher {
    #[inline]
    fn mix(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 ^= self.0 >> 32;
    }
}

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.mix(b as u64);
        }
    }
    fn write_u32(&mut self, v: u32) {
        self.mix(v as u64);
    }
    fn write_u64(&mut self, v: u64) {
        self.mix(v);
    }
    fn write_usize(&mut self, v: usize) {
        self.mix(v as u64);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;
type FastSet<T> = HashSet<T, BuildHasherDefault<FastHasher>>;

#[inline]
fn pack_pair(a: u32, b: u32) -> u32 {
    (a << 16) | (b & 0xffff)
}

#[inline]
fn unpack_pair(k: u32) -> (u32, u32) {
    (k >> 16, k & 0xffff)
}

const NONE: u32 = u32::MAX;

#[inline]
fn occ_id(cid: u32, pos: u32) -> u64 {
    ((cid as u64) << 32) | pos as u64
}

#[inline]
fn occ_split(o: u64) -> (u32, u32) {
    ((o >> 32) as u32, (o & 0xffff_ffff) as u32)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Cand {
    count: u64,
    pair: u32,
}

impl Ord for Cand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.count
            .cmp(&other.count)
            .then_with(|| other.pair.cmp(&self.pair))
    }
}

impl PartialOrd for Cand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub const BASE_VOCAB: u32 = 256;

/// Hard upper bound on the vocabulary: no token id ever exceeds `u16::MAX`.
pub const MAX_VOCAB: u32 = 65535;

/// Magic bytes at the start of an `MFBP` file.
const MAGIC: [u8; 4] = *b"MFBP";
/// On-disk format version understood by [`Bpe::load`].
const VERSION: u16 = 1;
/// Bytes before the merge table: magic + version + flags + vocab + count.
const HEADER_LEN: usize = 16;
/// Smallest legal file: header + CRC, i.e. a byte-only tokenizer.
const MIN_FILE_LEN: usize = HEADER_LEN + 4;

/// A trained byte-level BPE tokenizer.
///
/// The vocabulary is implicit: ids `0..256` are the raw byte values and id
/// `256 + i` is `merges[i]`.  `ranks` is the reverse map from a pair to its
/// merge index, used by [`Bpe::encode`]; `token_bytes` holds the byte string of
/// every token and is what makes decoding (and therefore the exact roundtrip)
/// trivial.
#[derive(Clone, Debug)]
pub struct Bpe {
    /// `merges[i] = (left, right)`; the resulting token id is `256 + i`.
    merges: Vec<(u32, u32)>,
    /// Byte string of every token, indexed by token id.
    token_bytes: Vec<Vec<u8>>,
    /// Pair -> merge index (== rank).  Every pair is created at most once.
    ranks: HashMap<(u32, u32), u32>,
}

impl Bpe {
    /// Train a tokenizer on `texts`.
    ///
    /// `requested_vocab` is the target vocabulary size and must lie in
    /// `[BASE_VOCAB, MAX_VOCAB]`; training stops early when no pair occurs at
    /// least twice.  `max_unique` caps the number of distinct chunks kept for
    /// training (word-frequency BPE) and must be non-zero.  At least one input
    /// text must be non-empty.
    ///
    /// The result is deterministic: the same arguments always produce the same
    /// merges, independent of hash-map iteration order.
    pub fn train(texts: &[String], requested_vocab: usize, max_unique: usize) -> Result<Self> {
        if !(BASE_VOCAB as usize..=MAX_VOCAB as usize).contains(&requested_vocab) {
            return Err(Error::msg(format!(
                "词表大小 {requested_vocab} 非法, 必须在 [{BASE_VOCAB}, {MAX_VOCAB}] 之间"
            )));
        }
        if max_unique == 0 {
            return Err(Error::msg("max_unique 必须大于 0"));
        }
        if texts.iter().all(|t| t.is_empty()) {
            return Err(Error::msg("训练语料为空"));
        }

        // 1. Count unique chunks, weighted by how often they occur.  Large
        // inputs are counted in parallel; the chunk list itself is capped so a
        // corpus made of millions of tiny lines cannot exhaust memory.
        let mut all: Vec<&str> = Vec::new();
        for text in texts {
            all.extend(split_chunks(text));
        }
        const MAX_CHUNKS: usize = 4_000_000;
        if all.len() > MAX_CHUNKS {
            let step = all.len().div_ceil(MAX_CHUNKS);
            let mut kept = Vec::with_capacity(MAX_CHUNKS);
            let mut i = 0usize;
            while i < all.len() {
                kept.push(all[i]);
                i += step;
            }
            all = kept;
        }
        let mut counts: FastMap<Vec<u8>, u64> = FastMap::default();
        let nt = crate::kernels::par_threads().min(all.len().max(1));
        if nt > 1 && all.len() >= 4096 {
            let parts: Vec<FastMap<Vec<u8>, u64>> = std::thread::scope(|s| {
                let mut hs = Vec::with_capacity(nt);
                for t in 0..nt {
                    let lo = t * all.len() / nt;
                    let hi = (t + 1) * all.len() / nt;
                    let slice = &all[lo..hi];
                    hs.push(s.spawn(move || {
                        let mut m: FastMap<Vec<u8>, u64> = FastMap::default();
                        for c in slice {
                            *m.entry(c.as_bytes().to_vec()).or_insert(0) += 1;
                        }
                        m
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for m in parts {
                for (k, v) in m {
                    *counts.entry(k).or_insert(0) += v;
                }
            }
        } else {
            for c in &all {
                *counts.entry(c.as_bytes().to_vec()).or_insert(0) += 1;
            }
        }
        // Keep the most frequent chunks; ties break on the raw bytes so the
        // selection does not depend on the hash map's iteration order.
        let mut unique: Vec<(u64, Vec<u8>)> = counts
            .into_iter()
            .map(|(bytes, count)| (count, bytes))
            .collect();
        unique.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        unique.truncate(max_unique);
        let mut chunks: Vec<Chunk> = unique
            .into_iter()
            .map(|(freq, bytes)| {
                let tok: Vec<u32> = bytes.into_iter().map(u32::from).collect();
                let n = tok.len();
                let mut next = vec![NONE; n];
                let mut prev = vec![NONE; n];
                for i in 0..n.saturating_sub(1) {
                    next[i] = (i + 1) as u32;
                }
                for i in 1..n {
                    prev[i] = (i - 1) as u32;
                }
                Chunk {
                    tok,
                    next,
                    prev,
                    alive: vec![1u8; n],
                    freq,
                }
            })
            .collect();

        // 2. Incremental merge state: weighted pair counts + pair -> occurrence set.
        let mut pair_counts: FastMap<u32, u64> = FastMap::default();
        let mut pair_occ: FastMap<u32, FastSet<u64>> = FastMap::default();
        for (cid, c) in chunks.iter().enumerate() {
            for pos in 0..c.tok.len().saturating_sub(1) {
                let k = pack_pair(c.tok[pos], c.tok[pos + 1]);
                *pair_counts.entry(k).or_insert(0) += c.freq;
                pair_occ
                    .entry(k)
                    .or_default()
                    .insert(occ_id(cid as u32, pos as u32));
            }
        }
        let mut heap: BinaryHeap<Cand> = BinaryHeap::new();
        for (&k, &cnt) in pair_counts.iter() {
            if cnt >= 2 {
                heap.push(Cand { count: cnt, pair: k });
            }
        }

        // 3. Base vocabulary: every single byte is a token.
        let mut merges: Vec<(u32, u32)> = Vec::new();
        let mut ranks: HashMap<(u32, u32), u32> = HashMap::new();
        let mut token_bytes: Vec<Vec<u8>> = (0..BASE_VOCAB).map(|b| vec![b as u8]).collect();

        // 4. Grow the vocabulary incrementally, updating only the occurrences of
        // the chosen pair and their immediate neighbours.
        while BASE_VOCAB as usize + merges.len() < requested_vocab {
            let mut chosen: Option<u32> = None;
            while let Some(c) = heap.pop() {
                if pair_counts.get(&c.pair).copied() == Some(c.count) && c.count >= 2 {
                    chosen = Some(c.pair);
                    break;
                }
            }
            let key = match chosen {
                Some(k) => k,
                None => break,
            };
            let (left_tok, right_tok) = unpack_pair(key);
            let rank = merges.len() as u32;
            let new_id = BASE_VOCAB + rank;

            let mut occs = pair_occ
                .remove(&key)
                .map(|s| s.into_iter().collect::<Vec<u64>>())
                .unwrap_or_default();
            occs.sort_unstable();
            pair_counts.remove(&key);

            for oid in occs {
                let (cid, pos) = occ_split(oid);
                let ci = cid as usize;
                let pi = pos as usize;
                if chunks[ci].alive[pi] == 0 {
                    continue;
                }
                let right = chunks[ci].next[pi];
                if right == NONE || chunks[ci].alive[right as usize] == 0 {
                    continue;
                }
                if chunks[ci].tok[pi] != left_tok || chunks[ci].tok[right as usize] != right_tok
                {
                    continue;
                }
                let prev = chunks[ci].prev[pi];
                let after = chunks[ci].next[right as usize];
                if prev != NONE {
                    occ_remove(&chunks, cid, prev, &mut pair_counts, &mut pair_occ, &mut heap);
                }
                if after != NONE {
                    occ_remove(&chunks, cid, right, &mut pair_counts, &mut pair_occ, &mut heap);
                }
                {
                    let ch = &mut chunks[ci];
                    ch.tok[pi] = new_id;
                    ch.alive[right as usize] = 0;
                    ch.next[pi] = after;
                    if after != NONE {
                        ch.prev[after as usize] = pos;
                    }
                }
                if prev != NONE {
                    occ_add(&chunks, cid, prev, &mut pair_counts, &mut pair_occ, &mut heap);
                }
                if after != NONE {
                    occ_add(&chunks, cid, pos, &mut pair_counts, &mut pair_occ, &mut heap);
                }
            }

            let mut merged = token_bytes[left_tok as usize].clone();
            merged.extend_from_slice(&token_bytes[right_tok as usize]);
            token_bytes.push(merged);
            merges.push((left_tok, right_tok));
            ranks.insert((left_tok, right_tok), rank);
        }

        Ok(Bpe {
            merges,
            token_bytes,
            ranks,
        })
    }

    /// Encode `text` into token ids.
    ///
    /// The text is split exactly like during training, so no token ever spans
    /// a chunk boundary.  Every chunk is reduced by repeatedly applying the
    /// adjacent pair with the smallest merge rank until no pair matches; the
    /// heap-based implementation produces the same segmentation as that
    /// straightforward description.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len());
        for chunk in split_chunks(text) {
            let tokens: Vec<u32> = chunk.bytes().map(u32::from).collect();
            merge_chunk(tokens, &self.ranks, &mut out);
        }
        out
    }

    /// Decode token ids back into a string.
    ///
    /// Every id must be `< vocab_size()`, and the concatenated bytes must form
    /// valid UTF-8; otherwise an error is returned instead of lossy output.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            let token = self.token_bytes.get(id as usize).ok_or_else(|| {
                Error::msg(format!(
                    "token id {id} 超出词表范围 (vocab_size = {})",
                    self.vocab_size()
                ))
            })?;
            bytes.extend_from_slice(token);
        }
        String::from_utf8(bytes).map_err(|e| Error::msg(format!("token 序列不是合法 UTF-8: {e}")))
    }

    /// Decode for display, replacing any invalid UTF-8 boundary with U+FFFD.
    ///
    /// Byte-level generation can sample a token that starts/ends in the middle
    /// of a multi-byte character; [`Bpe::decode`] rejects that, while a CLI
    /// still wants to show the generated bytes.
    pub fn decode_lossy(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(token) = self.token_bytes.get(id as usize) {
                bytes.extend_from_slice(token);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Streaming variant of [`Bpe::train`] for very large inputs.
    ///
    /// Lines are sampled with a fixed byte stride so that at most `max_bytes`
    /// of text (and therefore bounded memory) feed the merge statistics; the
    /// sample is spread uniformly over the whole input and is deterministic.
    /// Inputs no larger than `max_bytes` are used in full.
    pub fn train_sampled(
        paths: &[PathBuf],
        requested_vocab: usize,
        max_unique: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        if max_bytes == 0 {
            return Err(Error::msg("采样字节数必须大于 0"));
        }
        let mut total: u64 = 0;
        for p in paths {
            total = total.saturating_add(std::fs::metadata(p).map(|m| m.len()).unwrap_or(0));
        }
        if total == 0 {
            return Err(Error::msg("训练语料为空"));
        }
        let stride = if total > max_bytes as u64 {
            total.div_ceil(max_bytes as u64)
        } else {
            1
        };
        let mut sampled = String::with_capacity((total.min(max_bytes as u64)) as usize + 4096);
        let mut since: u64 = 0;
        'outer: for p in paths {
            let f = File::open(p)
                .map_err(|e| Error::msg(format!("打开 {} 失败: {e}", p.display())))?;
            let mut r = BufReader::new(f);
            let mut buf: Vec<u8> = Vec::new();
            loop {
                buf.clear();
                let n = r
                    .read_until(b'\n', &mut buf)
                    .map_err(|e| Error::msg(format!("读取 {} 失败: {e}", p.display())))?;
                if n == 0 {
                    break;
                }
                since = since.saturating_add(n as u64);
                if since >= stride {
                    since = 0;
                    match std::str::from_utf8(&buf) {
                        Ok(s) => sampled.push_str(s),
                        Err(_) => sampled.push_str(&String::from_utf8_lossy(&buf)),
                    }
                    if sampled.len() >= max_bytes {
                        break 'outer;
                    }
                }
            }
        }
        if sampled.trim().is_empty() {
            return Err(Error::msg("采样后语料为空"));
        }
        Self::train(std::slice::from_ref(&sampled), requested_vocab, max_unique)
    }

    /// Atomically write the tokenizer to `path` (`.tmp` + rename).
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut out = Writer::new();
        out.raw(&MAGIC);
        out.u16(VERSION);
        out.u16(0);
        out.u32(self.vocab_size());
        out.u32(self.merges.len() as u32);
        // The CRC covers the header and the merge table; fold it in while
        // serialising instead of keeping a second copy of the body.
        let mut crc = crc32(&out.buf);
        for &(left, right) in &self.merges {
            let start = out.buf.len();
            out.u32(left);
            out.u32(right);
            crc = crc32_update(crc, &out.buf[start..]);
        }
        out.u32(crc);

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp = tmp_path(path);
        let file = File::create(&tmp)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(&out.buf)?;
        writer.flush()?;
        let file = writer
            .into_inner()
            .map_err(|e| Error::msg(format!("写 tokenizer 失败: {}", e.into_error())))?;
        file.sync_all()?;
        drop(file);
        crate::platform::replace_file(&tmp, path)?;
        Ok(())
    }

    /// Load a tokenizer written by [`Bpe::save`].
    ///
    /// Magic, version, exact file length, CRC and the merge graph are all
    /// validated before any byte table is rebuilt.
    pub fn load(path: &Path) -> Result<Self> {
        let mut file = File::open(path)
            .map_err(|e| Error::msg(format!("打开 tokenizer {} 失败: {e}", path.display())))?;
        let len = file.metadata()?.len() as usize;
        if len < MIN_FILE_LEN {
            return Err(Error::msg("BPE 文件过短"));
        }
        let mut bytes = Vec::with_capacity(len);
        file.read_to_end(&mut bytes)?;
        let len = bytes.len();
        if len < MIN_FILE_LEN {
            return Err(Error::msg("BPE 文件过短"));
        }
        let body_len = len - 4;
        let stored_crc = u32::from_le_bytes([
            bytes[body_len],
            bytes[body_len + 1],
            bytes[body_len + 2],
            bytes[body_len + 3],
        ]);
        let actual_crc = crc32(&bytes[..body_len]);
        if stored_crc != actual_crc {
            return Err(Error::msg(format!(
                "BPE 文件 CRC 校验失败: 文件尾 {stored_crc:#010x}, 实际 {actual_crc:#010x}"
            )));
        }

        let mut r = Reader::new(&bytes[..body_len]);
        let mut magic = [0u8; 4];
        r.raw(&mut magic)?;
        if magic != MAGIC {
            return Err(Error::msg("不是 MFBP tokenizer 文件"));
        }
        let version = r.u16()?;
        if version != VERSION {
            return Err(Error::msg(format!("不支持的 BPE 文件版本 {version}")));
        }
        let _flags = r.u16()?;
        let vocab_size = r.u32()?;
        if !(BASE_VOCAB..=MAX_VOCAB).contains(&vocab_size) {
            return Err(Error::msg(format!("BPE 词表大小 {vocab_size} 非法")));
        }
        let merge_count = r.u32()? as usize;
        if merge_count > (MAX_VOCAB - BASE_VOCAB) as usize {
            return Err(Error::msg(format!("BPE merge 数量 {merge_count} 非法")));
        }
        if vocab_size != BASE_VOCAB + merge_count as u32 {
            return Err(Error::msg(format!(
                "BPE vocab_size {vocab_size} 与 merge 数量 {merge_count} 不一致"
            )));
        }
        let expected_len = HEADER_LEN + merge_count * 8;
        if body_len != expected_len {
            return Err(Error::msg(format!(
                "BPE 文件长度 {body_len} 与 merge 数量 {merge_count} 不符"
            )));
        }

        // Rebuild the byte table and the rank map from the merge list.  A pair
        // may only reference tokens that existed before its merge, and no pair
        // may be merged twice (training can never produce that).
        let mut merges: Vec<(u32, u32)> = Vec::with_capacity(merge_count);
        let mut ranks: HashMap<(u32, u32), u32> = HashMap::with_capacity(merge_count);
        let mut seen: HashSet<(u32, u32)> = HashSet::with_capacity(merge_count);
        let mut token_bytes: Vec<Vec<u8>> = (0..BASE_VOCAB).map(|b| vec![b as u8]).collect();
        for index in 0..merge_count {
            let left = r.u32()?;
            let right = r.u32()?;
            let limit = BASE_VOCAB + index as u32;
            if left >= limit || right >= limit {
                return Err(Error::msg(format!(
                    "BPE merge {index} 引用了尚未定义的 token ({left}, {right})"
                )));
            }
            let pair = (left, right);
            if !seen.insert(pair) {
                return Err(Error::msg(format!(
                    "BPE merge {index} 重复: ({left}, {right})"
                )));
            }
            let mut merged = token_bytes[left as usize].clone();
            merged.extend_from_slice(&token_bytes[right as usize]);
            token_bytes.push(merged);
            merges.push(pair);
            ranks.insert(pair, index as u32);
        }
        if !r.at_end() {
            return Err(Error::msg("BPE 文件尾部有多余字节"));
        }

        Ok(Bpe {
            merges,
            token_bytes,
            ranks,
        })
    }

    /// Current vocabulary size, including the 256 byte tokens.
    pub fn vocab_size(&self) -> u32 {
        self.token_bytes.len() as u32
    }

    /// Learned merges in merge order: `merges()[i]` produced token id `256 + i`.
    pub fn merges(&self) -> &[(u32, u32)] {
        self.merges.as_slice()
    }

    /// Raw byte string of token `id` (base byte tokens included).
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        &self.token_bytes[id as usize]
    }
}

/// One unique chunk kept for training.
struct Chunk {
    tok: Vec<u32>,
    next: Vec<u32>,
    prev: Vec<u32>,
    alive: Vec<u8>,
    freq: u64,
}

fn occ_add(
    chunks: &[Chunk],
    cid: u32,
    left: u32,
    counts: &mut FastMap<u32, u64>,
    index: &mut FastMap<u32, FastSet<u64>>,
    heap: &mut BinaryHeap<Cand>,
) {
    let c = &chunks[cid as usize];
    let left_i = left as usize;
    let right = c.next[left_i];
    if right == NONE {
        return;
    }
    let k = pack_pair(c.tok[left_i], c.tok[right as usize]);
    let e = counts.entry(k).or_insert(0);
    *e += c.freq;
    let now = *e;
    if now >= 2 {
        heap.push(Cand { count: now, pair: k });
    }
    index.entry(k).or_default().insert(occ_id(cid, left));
}

fn occ_remove(
    chunks: &[Chunk],
    cid: u32,
    left: u32,
    counts: &mut FastMap<u32, u64>,
    index: &mut FastMap<u32, FastSet<u64>>,
    heap: &mut BinaryHeap<Cand>,
) {
    let c = &chunks[cid as usize];
    let left_i = left as usize;
    let right = c.next[left_i];
    if right == NONE {
        return;
    }
    let k = pack_pair(c.tok[left_i], c.tok[right as usize]);
    if let Some(cnt) = counts.get_mut(&k) {
        *cnt = cnt.saturating_sub(c.freq);
        let now = *cnt;
        if now == 0 {
            counts.remove(&k);
        } else if now >= 2 {
            heap.push(Cand { count: now, pair: k });
        }
    }
    if let Some(set) = index.get_mut(&k) {
        set.remove(&occ_id(cid, left));
        if set.is_empty() {
            index.remove(&k);
        }
    }
}

/// Replace every non-overlapping occurrence of `pair` in `tokens` with
/// `new_id`.
/// Encode one chunk by repeatedly applying the lowest-rank adjacent pair.
///
/// `next`/`prev` form a linked list of live positions in `tokens`; `alive`
/// marks positions that still carry a token.  The heap holds `(rank, left
/// position)` candidates.  Entries are validated lazily when popped, which is
/// correct because a merge of rank `r` can only create pairs of rank `> r`
/// (the new token did not exist when those higher-ranked merges were learned).
fn merge_chunk(mut tokens: Vec<u32>, ranks: &HashMap<(u32, u32), u32>, out: &mut Vec<u32>) {
    let n = tokens.len();
    if n == 0 {
        return;
    }
    if n == 1 || ranks.is_empty() {
        out.extend_from_slice(&tokens);
        return;
    }

    // next[i] == n is the end-of-chunk sentinel; prev[0] == n as well.
    let mut next: Vec<usize> = (1..=n).collect();
    let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { n } else { i - 1 }).collect();
    let mut alive = vec![true; n];
    let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();
    for (i, w) in tokens.windows(2).enumerate() {
        if let Some(&rank) = ranks.get(&(w[0], w[1])) {
            heap.push(Reverse((rank, i)));
        }
    }

    while let Some(Reverse((rank, i))) = heap.pop() {
        if !alive[i] {
            continue;
        }
        let j = next[i];
        if j >= n || !alive[j] {
            continue;
        }
        // Re-check the pair: `i` may have been merged with a different right
        // neighbour since this entry was pushed.
        if ranks.get(&(tokens[i], tokens[j])).copied() != Some(rank) {
            continue;
        }
        tokens[i] = BASE_VOCAB + rank;
        alive[j] = false;
        let after = next[j];
        next[i] = after;
        if after < n {
            prev[after] = i;
        }
        let before = prev[i];
        if before < n && alive[before] {
            if let Some(&r) = ranks.get(&(tokens[before], tokens[i])) {
                heap.push(Reverse((r, before)));
            }
        }
        if after < n {
            if let Some(&r) = ranks.get(&(tokens[i], tokens[after])) {
                heap.push(Reverse((r, i)));
            }
        }
    }

    let mut i = 0;
    while i < n {
        out.push(tokens[i]);
        i = next[i];
    }
}

/// Split `text` into maximal alternating runs of whitespace / non-whitespace.
///
/// The returned slices are contiguous, begin on `char` boundaries and cover
/// every byte of `text` in order, so concatenating them reproduces `text`
/// exactly.  Training and encoding both use this function; together with the
/// byte-exact token table it is what makes the roundtrip lossless.
fn split_chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut begin = 0usize;
    for (i, ch) in text.char_indices() {
        if ch == '\n' {
            let end = i + ch.len_utf8();
            chunks.push(&text[begin..end]);
            begin = end;
        }
    }
    if begin < text.len() {
        chunks.push(&text[begin..]);
    }
    chunks
}

/// `path` with `.tmp` appended to its file name, used for atomic saves.
fn tmp_path(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| "tokenizer.mfbp".into());
    name.push(".tmp");
    path.with_file_name(name)
}

/// Little-endian serializer: the whole file is small enough to build in memory
/// before the atomic write.
struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Writer {
            buf: Vec::with_capacity(4096),
        }
    }
    fn raw(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }
    fn u16(&mut self, value: u16) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }
    fn u32(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }
}

/// Bounds-checked little-endian reader over the CRC-verified file body.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.remaining() < n {
            return Err(Error::msg("BPE 文件被截断"));
        }
        let slice = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }
    fn raw(&mut self, out: &mut [u8]) -> Result<()> {
        out.copy_from_slice(self.take(out.len())?);
        Ok(())
    }
    fn u16(&mut self) -> Result<u16> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }
    fn u32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
    fn at_end(&self) -> bool {
        self.pos == self.buf.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn corpus() -> Vec<String> {
        vec![
            "the quick brown fox jumps over the lazy dog".to_string(),
            "the quick brown fox jumps over the lazy cat".to_string(),
            "the quick brown fox jumps over the lazy dog again".to_string(),
            "pack my box with five dozen liquor jugs".to_string(),
            "the lazy dog sleeps while the quick fox jumps".to_string(),
        ]
    }

    fn unicode_corpus() -> Vec<String> {
        vec![
            "你好，世界！字节级 BPE 分词器可以精确保留原文。".to_string(),
            "机器学习与自然语言处理：训练、编码、解码、保存、加载。".to_string(),
            "emoji 😀🎉🚀 和中文混排也能逐字节还原。".to_string(),
            "你好，世界！再来一次：😀🎉🚀".to_string(),
        ]
    }

    /// Unique directory under `std::env::temp_dir()` for one test.
    fn temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "microforge-bpe-{tag}-{}-{nanos}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn ascii_roundtrip() {
        let texts = corpus();
        let bpe = Bpe::train(&texts, 400, 512).unwrap();
        assert!(bpe.vocab_size() > BASE_VOCAB);
        for text in &texts {
            let ids = bpe.encode(text);
            assert!(!ids.is_empty());
            assert_eq!(bpe.decode(&ids).unwrap(), *text);
        }
        // Text that was never part of the corpus must still roundtrip,
        // including the empty string and whitespace-only runs.
        for text in [
            "",
            " ",
            "\n\t  \r\n",
            "the quick brown fox jumps",
            "zzzzzz",
            "a b a b a b",
        ] {
            let ids = bpe.encode(text);
            assert_eq!(bpe.decode(&ids).unwrap(), text);
        }
    }

    #[test]
    fn unicode_roundtrip() {
        let texts = unicode_corpus();
        let bpe = Bpe::train(&texts, 600, 512).unwrap();
        for text in &texts {
            let ids = bpe.encode(text);
            assert!(!ids.is_empty());
            assert_eq!(bpe.decode(&ids).unwrap(), *text);
        }
        // Mixed scripts, combining marks and multi-byte whitespace (U+3000).
        let mixed = "中文\u{3000}全角空格 😀🎉🚀 café naïve e\u{301} 日本語テキスト";
        let ids = bpe.encode(mixed);
        assert_eq!(bpe.decode(&ids).unwrap(), mixed);
    }

    #[test]
    fn bbpe_merges_across_whitespace() {
        let bpe = Bpe::train(&["a b a b a b".to_string()], 257, 8).unwrap();
        assert_eq!(bpe.vocab_size(), 257);
        let first = bpe.decode(&[BASE_VOCAB]).unwrap();
        assert_eq!(first, " b".to_string());
    }

    #[test]
    fn training_is_deterministic() {
        let texts = corpus();
        let a = Bpe::train(&texts, 320, 3).unwrap();
        let b = Bpe::train(&texts, 320, 3).unwrap();
        assert_eq!(a.vocab_size(), b.vocab_size());
        assert_eq!(a.merges(), b.merges());
        for text in &texts {
            assert_eq!(a.encode(text), b.encode(text));
        }
        // A third run must agree as well (no hash-order dependence).
        let c = Bpe::train(&texts, 320, 3).unwrap();
        assert_eq!(a.merges(), c.merges());
    }

    #[test]
    fn vocab_size_bounds() {
        let texts = corpus();

        // The smallest allowed vocabulary is exactly the byte alphabet.
        let base = Bpe::train(&texts, BASE_VOCAB as usize, 1).unwrap();
        assert_eq!(base.vocab_size(), BASE_VOCAB);
        assert!(base.merges().is_empty());

        let small = Bpe::train(&texts, 300, 16).unwrap();
        assert!(small.vocab_size() >= BASE_VOCAB);
        assert!(small.vocab_size() <= 300);

        // Training stops early when the corpus cannot supply more merges.
        let max = Bpe::train(&texts, MAX_VOCAB as usize, 1024).unwrap();
        assert!(max.vocab_size() >= BASE_VOCAB);
        assert!(max.vocab_size() <= MAX_VOCAB);

        assert!(Bpe::train(&texts, (BASE_VOCAB - 1) as usize, 8).is_err());
        assert!(Bpe::train(&texts, (MAX_VOCAB + 1) as usize, 8).is_err());
        assert!(Bpe::train(&texts, 300, 0).is_err());
        assert!(Bpe::train(&[], 300, 8).is_err());
        assert!(Bpe::train(&["".to_string()], 300, 8).is_err());
    }

    #[test]
    fn save_load_roundtrip() {
        let texts = unicode_corpus();
        let bpe = Bpe::train(&texts, 600, 512).unwrap();
        let dir = temp_dir("save");
        let path = dir.join("tokenizer.mfbp");
        bpe.save(&path).unwrap();

        let loaded = Bpe::load(&path).unwrap();
        assert_eq!(loaded.vocab_size(), bpe.vocab_size());
        assert_eq!(loaded.merges(), bpe.merges());
        for text in &texts {
            let ids = bpe.encode(text);
            assert_eq!(loaded.encode(text), ids);
            assert_eq!(loaded.decode(&ids).unwrap(), *text);
        }

        // Corrupting one byte of the merge table must be rejected by the CRC.
        let mut bytes = fs::read(&path).unwrap();
        let at = bytes.len() / 2;
        bytes[at] ^= 0xFF;
        let bad = dir.join("corrupt.mfbp");
        fs::write(&bad, &bytes).unwrap();
        assert!(Bpe::load(&bad).is_err());

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn decode_invalid_id() {
        let bpe = Bpe::train(&corpus(), 300, 64).unwrap();
        let vocab = bpe.vocab_size();
        assert!(bpe.decode(&[vocab]).is_err());
        assert!(bpe.decode(&[u32::MAX]).is_err());
        // A byte token whose bytes are not valid UTF-8 must fail cleanly
        // instead of returning replacement characters.
        assert!(bpe.decode(&[0xFF]).is_err());
        // Valid byte tokens still decode.
        assert_eq!(bpe.decode(&[b'h'.into(), b'i'.into()]).unwrap(), "hi");
    }
}
