//! Text cleaning and near-duplicate detection for a small/medium corpus.
//!
//! The module is deliberately dependency free, like the rest of the project:
//! hashing is FNV-1a 64, the MinHash "permutations" are splitmix64 mixes with
//! fixed seeds, and the LSH buckets live in ordered maps, so two runs over the
//! same input always produce the same keep mask.
//!
//! # Pipeline
//!
//! 1. [`clean_text`] normalizes line endings, drops control characters,
//!    collapses whitespace, drops low-quality repeated-character lines and
//!    rejects documents outside the configured length window.
//! 2. [`shingles`] turns the document into normalized word n-gram hashes
//!    (char n-grams or a whole-string hash for very short documents).
//! 3. [`signature`] compresses the shingle set into a fixed-size MinHash
//!    sketch.
//! 4. [`Deduper`] keeps accepted sketches plus one LSH bucket table per band
//!    and rejects a new sketch when it is close enough to an accepted one.
//!
//! # MinHash
//!
//! For a shingle set `S`, MinHash applies `k` different permutations to `S`
//! and keeps the minimum element under each permutation. The fraction of
//! positions where two sketches agree is an unbiased estimate of the Jaccard
//! similarity `|A ∩ B| / |A ∪ B|`. Here each "permutation" is
//! `mix64(shingle_hash ^ seed_i)` for a fixed, deterministic `seed_i`, which
//! is much cheaper than materializing real permutations and is good enough
//! for deduplication. The estimate has standard error about
//! `sqrt(J * (1 - J) / k)`, so use more hashes when the threshold is close to
//! the similarity you are trying to separate.
//!
//! # LSH bands
//!
//! A sketch of `bands * rows_per_band` values is split into `bands` bands of
//! `rows_per_band` consecutive values. Every band is hashed into one bucket
//! per band. Two sketches become candidates only when they share at least one
//! band bucket. For true similarity `s` (and ideal permutations) the
//! probability of sharing a band is
//!
//! ```text
//! P(candidate) = 1 - (1 - s^rows_per_band)^bands
//! ```
//!
//! so more bands raise recall and more rows per band raise specificity around
//! the threshold. The classical choice keeps `bands * rows_per_band` equal to
//! the sketch length (`hashes`).
//!
//! # False positives and false negatives (caveat)
//!
//! LSH only proposes *candidates*; the final decision compares the two
//! sketches position by position and requires the estimate to be
//! `>= threshold`, so a band collision alone never marks a document as a
//! duplicate. The comparison is still a *sampled* estimate, however: a pair
//! whose real Jaccard similarity is below `threshold` can land above it by
//! chance (especially with few hashes), and a true near-duplicate can be kept
//! when its sketch estimates below the threshold or when its bands happen not
//! to collide. Raising `hashes` reduces estimate noise; choosing `bands` and
//! `rows_per_band` so that the collision curve is steep around the threshold
//! reduces errors in both directions. Bucket keys are 64-bit hashes, so hash
//! collisions can add extra candidates, but those are removed by the exact
//! sketch comparison. Deduplication is therefore best effort: for a legal,
//! archival or evaluation corpus, inspect a sample of the rejected documents
//! before discarding data.
//!
//! Memory: the [`Deduper`] stores only accepted sketches (`k` `u64` values
//! each) and one bucket entry per band per accepted document, never the full
//! shingle sets of the corpus.

use std::collections::BTreeMap;

use crate::error::{Error, Result};

// FNV-1a 64 parameters.  The hash is fixed by the constants below; there is
// no per-process hashing seed, which keeps every result reproducible.
const FNV_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

/// Step used to derive independent MinHash permutations.  Also the splitmix64
/// increment constant, chosen so consecutive seeds are well spread out.
const SEED_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

/// Separator mixed into word n-grams so that `["ab", "c"]` and `["a", "bc"]`
/// do not hash to the same value.
const WORD_SEPARATOR: u8 = 0x1F;

// ---------------------------------------------------------------------------
// Cleaning
// ---------------------------------------------------------------------------

/// Text cleaning limits.
///
/// Lengths are counted in Unicode scalar values (`char`), not bytes, and
/// include the `\n` separators between kept lines.  The defaults are meant for
/// ordinary prose: they drop near-empty fragments and pathological inputs
/// without throwing away short but meaningful sentences.
#[derive(Clone, Debug)]
pub struct CleanOptions {
    /// Minimum cleaned document length in characters; shorter documents are
    /// rejected (return `None`).
    pub min_chars: usize,
    /// Maximum cleaned document length in characters; longer documents are
    /// rejected (return `None`) rather than truncated, so callers can decide
    /// whether to split them first.
    pub max_chars: usize,
    /// Maximum allowed run length of one repeated character inside a line.
    /// A line whose run is longer than this is dropped as low quality (spam,
    /// separators, ASCII art).  `0` drops every non-empty line, so keep this
    /// at a small positive value such as `6`-`10`.
    pub max_repeat: usize,
}

impl Default for CleanOptions {
    fn default() -> Self {
        CleanOptions {
            min_chars: 20,
            max_chars: 2_000_000,
            max_repeat: 8,
        }
    }
}

/// Normalize text for deduplication.
///
/// The transformation is:
/// * `\r\n` and lone `\r` become `\n`;
/// * control characters other than newline and tab are removed;
/// * tabs and other whitespace inside a line collapse to one space;
/// * each line is trimmed and empty lines are dropped;
/// * lines containing a run of one character longer than `max_repeat` are
///   dropped (the rest of the document is kept);
/// * the result is rejected when it is empty, shorter than
///   [`CleanOptions::min_chars`] or longer than [`CleanOptions::max_chars`].
///
/// Cleaning is idempotent: feeding the output back in yields the same text
/// (given the same options), which keeps signatures stable across pipeline
/// stages.
///
/// Returns `None` for rejected documents.
pub fn clean_text(input: &str, opts: &CleanOptions) -> Option<String> {
    let normalized = normalize_newlines(input);
    let mut out = String::with_capacity(normalized.len());
    let mut total_chars = 0usize;
    let mut emitted_line = false;

    for raw_line in normalized.split('\n') {
        let mut line = String::with_capacity(raw_line.len());
        let mut last_space = false;
        for ch in raw_line.chars() {
            if ch == '\t' {
                // Tabs are allowed control characters, but whitespace runs
                // collapse to a single space anyway.
                if !last_space {
                    line.push(' ');
                    last_space = true;
                }
                continue;
            }
            if ch.is_control() {
                // Drop control characters outright; they are not content and
                // must not split or join words.
                continue;
            }
            if ch.is_whitespace() {
                if !last_space {
                    line.push(' ');
                    last_space = true;
                }
                continue;
            }
            line.push(ch);
            last_space = false;
        }

        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if has_long_repeat(line, opts.max_repeat) {
            continue;
        }

        let line_chars = line.chars().count();
        let projected = total_chars
            .saturating_add(usize::from(emitted_line))
            .saturating_add(line_chars);
        // Reject as soon as the document cannot fit, without building the
        // rest of an oversized string.
        if projected > opts.max_chars {
            return None;
        }
        if emitted_line {
            out.push('\n');
        }
        out.push_str(line);
        total_chars = projected;
        emitted_line = true;
    }

    if !emitted_line || total_chars < opts.min_chars || total_chars > opts.max_chars {
        return None;
    }
    Some(out)
}

fn normalize_newlines(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            out.push('\n');
        } else {
            out.push(ch);
        }
    }
    out
}

/// True when any run of one identical character in `line` is longer than
/// `max_repeat`.  Whitespace has already been collapsed to single spaces.
fn has_long_repeat(line: &str, max_repeat: usize) -> bool {
    let mut last: Option<char> = None;
    let mut run = 0usize;
    for ch in line.chars() {
        if Some(ch) == last {
            run += 1;
            if run > max_repeat {
                return true;
            }
        } else {
            last = Some(ch);
            run = 1;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Hashing and shingles
// ---------------------------------------------------------------------------

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a_update(FNV_OFFSET_BASIS, bytes)
}

/// Lowercase, alphanumeric-only word tokens.  Punctuation and case are
/// normalized away so that "Hello,  WORLD!" and "hello world" produce the
/// same shingles.
fn normalized_words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    for raw in text.split_whitespace() {
        let word: String = raw
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(|c| c.to_lowercase())
            .filter(|c| c.is_alphanumeric())
            .collect();
        if !word.is_empty() {
            words.push(word);
        }
    }
    words
}

/// Compact lowercase alphanumeric characters used by the char n-gram
/// fallback.  Keeping only alphanumerics makes the fallback robust to
/// punctuation and whitespace differences.
fn compact_chars(text: &str) -> Vec<char> {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .filter(|c| c.is_alphanumeric())
        .collect()
}

fn hash_char_slice(chars: &[char]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    let mut buf = [0u8; 4];
    for &ch in chars {
        hash = fnv1a_update(hash, ch.encode_utf8(&mut buf).as_bytes());
    }
    hash
}

fn hash_word_window(window: &[String]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for (i, word) in window.iter().enumerate() {
        if i > 0 {
            hash ^= WORD_SEPARATOR as u64;
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash = fnv1a_update(hash, word.as_bytes());
    }
    hash
}

fn char_ngrams(text: &str, ngram: usize) -> Vec<u64> {
    let chars = compact_chars(text);
    if chars.is_empty() {
        return Vec::new();
    }
    if chars.len() < ngram {
        // Too short for the requested char n-gram: hash the whole string so
        // the document still contributes one deterministic shingle.
        return vec![hash_char_slice(&chars)];
    }
    let mut out = Vec::with_capacity(chars.len() - ngram + 1);
    for window in chars.windows(ngram) {
        out.push(hash_char_slice(window));
    }
    out
}

/// Shingle a document into normalized n-gram hashes (FNV-1a 64).
///
/// Word n-grams are used whenever the document has at least `ngram` words.
/// Otherwise the document falls back to char n-grams over the compacted
/// lowercase alphanumeric text, or to a single whole-string hash when it is
/// even shorter than `ngram` characters.  That fallback keeps a one-word or
/// CJK-only document usable instead of producing an empty sketch.
///
/// `ngram == 0` is treated as `1`.  The returned vector preserves window
/// order and may contain duplicate hashes (repeated n-grams); this is
/// irrelevant to MinHash and keeps the function cheap.  An input with no
/// alphanumeric characters at all (empty or punctuation-only) has no
/// shingles and yields an empty vector.
pub fn shingles(text: &str, ngram: usize) -> Vec<u64> {
    let ngram = ngram.max(1);
    let words = normalized_words(text);
    if words.len() >= ngram {
        let mut out = Vec::with_capacity(words.len() - ngram + 1);
        for window in words.windows(ngram) {
            out.push(hash_word_window(window));
        }
        return out;
    }
    char_ngrams(text, ngram)
}

// ---------------------------------------------------------------------------
// MinHash signatures
// ---------------------------------------------------------------------------

/// splitmix64 finalizer: a bijective 64-bit mix with good avalanche, used to
/// derive the independent permutations from fixed seeds.
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn seed_for(i: usize) -> u64 {
    mix64(SEED_STEP.wrapping_mul(i as u64 + 1))
}

/// Build a MinHash sketch with `hashes` values for `text`.
///
/// Each sketch position is the minimum of `mix64(shingle_hash ^ seed_i)` over
/// all shingles, which approximates the minimum of the shingle set under the
/// `i`-th pseudo-random permutation.  The position-wise equality ratio of two
/// sketches estimates the Jaccard similarity of their shingle sets.
///
/// `ngram == 0` is treated as `1`.  `hashes == 0` returns an empty sketch.
/// A document with no shingles (empty or punctuation-only) returns the FNV-1a
/// hash of the empty string in every position, so even such a document has a
/// well-defined, stable sketch instead of `u64::MAX` sentinels.
pub fn signature(text: &str, hashes: usize, ngram: usize) -> Vec<u64> {
    if hashes == 0 {
        return Vec::new();
    }
    let shingle_hashes = shingles(text, ngram);
    if shingle_hashes.is_empty() {
        let empty = fnv1a64(b"");
        return vec![empty; hashes];
    }

    let seeds: Vec<u64> = (0..hashes).map(seed_for).collect();
    let mut sig = vec![u64::MAX; hashes];
    for shingle in shingle_hashes {
        for (slot, &seed) in sig.iter_mut().zip(seeds.iter()) {
            let value = mix64(shingle ^ seed);
            if value < *slot {
                *slot = value;
            }
        }
    }
    sig
}

/// Position-wise equality ratio of two sketches, an estimate of the Jaccard
/// similarity of the underlying shingle sets.
///
/// The sketches are expected to have the same length (that is the contract of
/// [`signature`] with the same `hashes` argument).  If they differ, missing
/// positions count as unequal and the ratio is divided by the longer length,
/// so mismatched sketches never look more similar than they are.  Two empty
/// sketches are considered identical (`1.0`).
pub fn signature_jaccard(a: &[u64], b: &[u64]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let common = a.len().min(b.len());
    let longest = a.len().max(b.len());
    let equal = a
        .iter()
        .take(common)
        .zip(b.iter().take(common))
        .filter(|(x, y)| x == y)
        .count();
    equal as f64 / longest as f64
}

// ---------------------------------------------------------------------------
// LSH deduplicator
// ---------------------------------------------------------------------------

fn band_key(band: &[u64]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for &value in band {
        hash = fnv1a_update(hash, &value.to_le_bytes());
    }
    hash
}

/// Incremental LSH-backed deduplicator.
///
/// Accepted sketches are retained (for exact candidate verification) together
/// with one bucket table per band.  A candidate is any previously accepted
/// document that shares at least one band bucket with the new sketch; the new
/// sketch is a duplicate when its estimated similarity to a candidate is
/// `>= threshold`, otherwise it is accepted and indexed.
///
/// Only candidates from the LSH buckets are compared, so the cost per document
/// is proportional to the bucket sizes rather than to the whole corpus.
/// Duplicates are not indexed, which keeps the buckets and the stored sketch
/// list limited to unique documents.
///
/// The band count and rows per band should satisfy
/// `bands * rows_per_band == signature.len()`; shorter signatures use fewer
/// bands and are handled gracefully.
///
/// Determinism: bucket lookup only, no iteration-order-dependent decisions;
/// candidate indices are sorted before comparison.  Bucket tables use
/// `BTreeMap` so there is no hasher randomization anywhere.
#[derive(Debug)]
pub struct Deduper {
    threshold: f64,
    bands: usize,
    rows_per_band: usize,
    /// One bucket table per band: band hash -> indices into `signatures`.
    buckets: Vec<BTreeMap<u64, Vec<usize>>>,
    /// Sketches of accepted (unique) documents, in acceptance order.
    signatures: Vec<Vec<u64>>,
    total_seen: usize,
}

impl Deduper {
    /// Create a deduplicator.
    ///
    /// * `threshold` must be in `[0, 1]` (NaN and infinities are rejected);
    ///   a pair is a near-duplicate when its estimated Jaccard similarity is
    ///   greater than or equal to this value.
    /// * `bands` is the number of LSH bands (at least 1).
    /// * `rows_per_band` is the number of sketch positions per band (at least
    ///   1).
    ///
    /// For a sketch length of `k`, the usual configuration is
    /// `bands * rows_per_band == k`.
    pub fn new(threshold: f64, bands: usize, rows_per_band: usize) -> Result<Self> {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(Error::msg(format!(
                "相似度阈值必须在 [0, 1] 区间内，收到 {threshold}"
            )));
        }
        if bands == 0 {
            return Err(Error::msg("bands 必须大于 0"));
        }
        if rows_per_band == 0 {
            return Err(Error::msg("rows_per_band 必须大于 0"));
        }
        if bands.checked_mul(rows_per_band).is_none() {
            return Err(Error::msg(format!(
                "bands({bands}) * rows_per_band({rows_per_band}) 超出 usize 范围"
            )));
        }
        Ok(Deduper {
            threshold,
            bands,
            rows_per_band,
            buckets: (0..bands).map(|_| BTreeMap::new()).collect(),
            signatures: Vec::new(),
            total_seen: 0,
        })
    }

    /// Number of bands actually used for a sketch of this length.  Empty
    /// sketches still get one band so that they can be compared/deduplicated.
    fn active_bands(&self, signature_len: usize) -> usize {
        if signature_len == 0 {
            1
        } else {
            signature_len.div_ceil(self.rows_per_band).min(self.bands)
        }
    }

    /// Consider one sketch.
    ///
    /// Returns `true` when the document is new/unique (and remembers it), and
    /// `false` when it is a duplicate of a previously accepted document.
    /// `total_seen` is incremented on every call, including duplicates;
    /// duplicates are not added to the buckets or to the stored sketches.
    pub fn consider(&mut self, signature: &[u64]) -> bool {
        self.total_seen += 1;
        let active = self.active_bands(signature.len());

        // Collect candidates from every band bucket the sketch falls into.
        // Sorted + deduplicated so the result does not depend on bucket order.
        let mut candidates: Vec<usize> = Vec::new();
        for band in 0..active {
            let start = band * self.rows_per_band;
            let end = (start + self.rows_per_band).min(signature.len());
            let key = band_key(&signature[start..end]);
            if let Some(indices) = self.buckets[band].get(&key) {
                candidates.extend_from_slice(indices);
            }
        }
        candidates.sort_unstable();
        candidates.dedup();

        for index in candidates {
            if signature_jaccard(&self.signatures[index], signature) >= self.threshold {
                return false;
            }
        }

        let index = self.signatures.len();
        self.signatures.push(signature.to_vec());
        for band in 0..active {
            let start = band * self.rows_per_band;
            let end = (start + self.rows_per_band).min(signature.len());
            let key = band_key(&signature[start..end]);
            self.buckets[band].entry(key).or_default().push(index);
        }
        true
    }

    /// Number of accepted (unique) documents.
    #[allow(dead_code)]
    pub fn unique_count(&self) -> usize {
        self.signatures.len()
    }

    /// Number of sketches passed to [`Deduper::consider`], duplicates included.
    #[allow(dead_code)]
    pub fn total_seen(&self) -> usize {
        self.total_seen
    }
}

// ---------------------------------------------------------------------------
// Whole-corpus helper
// ---------------------------------------------------------------------------

/// Clean and deduplicate a corpus, returning a keep mask parallel to `docs`.
///
/// Each document is cleaned with [`CleanOptions::default`]; documents that
/// clean to `None` (empty, too short, too long, low quality) get `false`.
/// Surviving documents are sketched with `hashes` values and `ngram` word
/// n-grams, then fed to a [`Deduper`] with the given `threshold` and `bands`.
/// A document is kept only when no previously kept document is similar
/// enough, so the mask always starts with `true` for the first usable
/// document.
///
/// `rows_per_band` is derived as `hashes / bands` (integer division); when
/// `hashes` is not divisible by `bands`, the leftover sketch positions still
/// participate in the exact similarity comparison but not in banding.
///
/// Errors are returned for an invalid threshold, `bands == 0`, `hashes == 0`,
/// or `hashes < bands` (which would leave a band without any row).
///
/// The mask has the same length as `docs`, so callers can zip it with the
/// original inputs.
#[allow(dead_code)]
pub fn dedup_documents(
    docs: &[String],
    threshold: f64,
    ngram: usize,
    hashes: usize,
    bands: usize,
) -> Result<Vec<bool>> {
    if hashes == 0 {
        return Err(Error::msg("hashes 必须大于 0"));
    }
    if bands == 0 {
        return Err(Error::msg("bands 必须大于 0"));
    }
    if hashes < bands {
        return Err(Error::msg(format!(
            "hashes({hashes}) 必须不少于 bands({bands})，否则每个 band 没有行"
        )));
    }
    let rows_per_band = hashes / bands;
    let mut deduper = Deduper::new(threshold, bands, rows_per_band)?;
    let opts = CleanOptions::default();

    let mut keep = vec![false; docs.len()];
    for (index, doc) in docs.iter().enumerate() {
        let Some(cleaned) = clean_text(doc, &opts) else {
            continue;
        };
        if cleaned.is_empty() {
            // clean_text already guarantees this, kept as a safety net.
            continue;
        }
        let sketch = signature(&cleaned, hashes, ngram);
        keep[index] = deduper.consider(&sketch);
    }
    Ok(keep)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn options(min_chars: usize, max_chars: usize, max_repeat: usize) -> CleanOptions {
        CleanOptions {
            min_chars,
            max_chars,
            max_repeat,
        }
    }

    fn numbered_words(count: usize) -> Vec<String> {
        (0..count).map(|i| format!("token{i}")).collect()
    }

    #[test]
    fn fnv1a_known_vectors() {
        assert_eq!(fnv1a64(b""), 0xCBF2_9CE4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xAF63_DC4C_8601_EC8C);
        assert_eq!(fnv1a64(b"foobar"), 0x8594_4171_F739_67E8);
    }

    #[test]
    fn clean_removes_control_chars_and_low_quality_repeats() {
        // CRLF, a lone CR, control characters, tabs, padding and a spam line.
        let raw = "  Hello\u{7}\u{1f}  WORLD! \r\n\r\n\tsecond\tline\nxxxxxxxxxxxx\nrust\r\n";
        let opts = options(5, 1_000, 6);
        let cleaned = clean_text(raw, &opts).expect("document should survive cleaning");
        assert_eq!(cleaned, "Hello WORLD!\nsecond line\nrust");
        assert!(!cleaned.chars().any(|c| c.is_control() && c != '\n'));

        // A single char repeated more than max_repeat drops only that line.
        assert_eq!(
            clean_text("aaa", &options(1, 100, 3)).as_deref(),
            Some("aaa")
        );
        assert!(clean_text("aaaa", &options(1, 100, 3)).is_none());
        assert!(clean_text("xxxxxxxxxx", &options(1, 100, 4)).is_none());

        // Empty and whitespace-only input, plus the length window.
        assert!(clean_text("", &options(0, 100, 8)).is_none());
        assert!(clean_text(" \t\r\n ", &options(0, 100, 8)).is_none());
        assert!(clean_text("tiny", &options(10, 100, 8)).is_none());
        assert!(clean_text("this is far too long", &options(1, 10, 8)).is_none());

        // Cleaning is idempotent for accepted documents.
        let opts = options(5, 1_000, 6);
        let once = clean_text(raw, &opts).unwrap();
        let twice = clean_text(&once, &opts).unwrap();
        assert_eq!(once, twice);
    }

    #[test]
    fn signature_jaccard_basics() {
        assert_eq!(signature_jaccard(&[], &[]), 1.0);
        assert_eq!(signature_jaccard(&[1, 2, 3], &[1, 2, 3]), 1.0);
        assert_eq!(signature_jaccard(&[1, 2, 3, 4], &[1, 2, 3, 9]), 0.75);
        assert_eq!(signature_jaccard(&[1, 2], &[3, 4]), 0.0);
    }

    #[test]
    fn short_texts_fall_back_to_char_ngrams() {
        assert!(!shingles("hi", 5).is_empty());
        assert!(!shingles("hello", 3).is_empty());
        assert!(shingles("", 3).is_empty());
        assert!(shingles("...!!!", 3).is_empty());
        assert_eq!(shingles("hi", 5), shingles("hi", 5));

        // Case, punctuation and whitespace normalize away before hashing.
        assert_eq!(
            signature("Hello,   WORLD!", 16, 2),
            signature("hello world", 16, 2)
        );
    }

    #[test]
    fn signature_is_stable_and_deterministic() {
        let text = "Deterministic hashing keeps the dedup mask reproducible across runs.";
        let first = signature(text, 32, 4);
        let second = signature(text, 32, 4);
        assert_eq!(first, second);
        assert_eq!(first.len(), 32);
        assert_eq!(shingles(text, 4), shingles(text, 4));

        // Cleaning normalizes whitespace/punctuation, so the sketch is equal
        // for the cleaned and the raw form.
        let cleaned = clean_text(
            text,
            &CleanOptions {
                min_chars: 1,
                ..Default::default()
            },
        )
        .expect("text should survive cleaning");
        assert_eq!(signature(&cleaned, 32, 4), first);

        // A different document produces a different sketch.
        assert_ne!(
            first,
            signature(
                "A completely different sentence about ocean currents and tides.",
                32,
                4
            )
        );

        // k = 0 and ngram = 0 are well-defined.
        assert!(signature(text, 0, 4).is_empty());
        assert!(!signature(text, 8, 0).is_empty());
    }

    #[test]
    fn identical_documents_are_deduplicated() {
        let text = "The quick brown fox jumps over the lazy dog near the river bank at dawn.";
        let a = signature(text, 64, 3);
        let b = signature(text, 64, 3);
        assert_eq!(a, b);

        let mut deduper = Deduper::new(0.8, 8, 8).unwrap();
        assert!(deduper.consider(&a));
        assert!(!deduper.consider(&b));
        assert_eq!(deduper.unique_count(), 1);
        assert_eq!(deduper.total_seen(), 2);
    }

    #[test]
    fn near_duplicates_above_threshold_are_deduplicated() {
        let base_words = numbered_words(220);
        let base = base_words.join(" ");
        let mut near_words = base_words.clone();
        for (i, word) in near_words.iter_mut().enumerate().skip(210) {
            *word = format!("replacement{i}");
        }
        let near = near_words.join(" ");

        let base_sig = signature(&base, 64, 5);
        let near_sig = signature(&near, 64, 5);
        assert!(
            signature_jaccard(&base_sig, &near_sig) >= 0.8,
            "test fixture must be a near duplicate"
        );

        let mut deduper = Deduper::new(0.8, 16, 4).unwrap();
        assert!(deduper.consider(&base_sig));
        assert!(!deduper.consider(&near_sig));
        assert_eq!(deduper.unique_count(), 1);
        assert_eq!(deduper.total_seen(), 2);
    }

    #[test]
    fn band_collision_below_threshold_is_not_a_duplicate() {
        // Both sketches share the first band, but only half the positions.
        let a = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let b = vec![1, 2, 3, 4, 20, 21, 22, 23];
        let mut deduper = Deduper::new(0.8, 2, 4).unwrap();
        assert!(deduper.consider(&a));
        assert_eq!(signature_jaccard(&a, &b), 0.5);
        assert!(deduper.consider(&b));
        assert_eq!(deduper.unique_count(), 2);
        assert_eq!(deduper.total_seen(), 2);
    }

    #[test]
    fn distinct_documents_are_kept() {
        let a = "Rust ownership and borrowing prevent data races at compile time without a garbage collector.";
        let b = "The Pacific Ocean covers about one third of the planet and hosts thousands of islands.";
        let mut deduper = Deduper::new(0.5, 8, 8).unwrap();
        assert!(deduper.consider(&signature(a, 64, 3)));
        assert!(deduper.consider(&signature(b, 64, 3)));
        assert_eq!(deduper.unique_count(), 2);
        assert_eq!(deduper.total_seen(), 2);
    }

    #[test]
    fn invalid_threshold_and_band_parameters_are_rejected() {
        assert!(Deduper::new(-0.1, 8, 8).is_err());
        assert!(Deduper::new(1.1, 8, 8).is_err());
        assert!(Deduper::new(f64::NAN, 8, 8).is_err());
        assert!(Deduper::new(f64::INFINITY, 8, 8).is_err());
        assert!(Deduper::new(0.8, 0, 8).is_err());
        assert!(Deduper::new(0.8, 8, 0).is_err());

        // Boundary values are valid.
        assert!(Deduper::new(0.0, 1, 1).is_ok());
        assert!(Deduper::new(1.0, 1, 1).is_ok());

        // dedup_documents validates hashes/bands as well as the threshold.
        let docs = vec!["some text that is long enough to survive cleaning".to_string()];
        assert!(dedup_documents(&docs, 0.8, 3, 64, 0).is_err());
        assert!(dedup_documents(&docs, 0.8, 3, 0, 8).is_err());
        assert!(dedup_documents(&docs, 0.8, 3, 4, 8).is_err());
        assert!(dedup_documents(&docs, 2.0, 3, 64, 8).is_err());
    }

    #[test]
    fn dedup_documents_builds_a_keep_mask() {
        let base_words = numbered_words(220);
        let base = base_words.join(" ");
        let mut near_words = base_words.clone();
        for (i, word) in near_words.iter_mut().enumerate().skip(210) {
            *word = format!("replacement{i}");
        }
        let near = near_words.join(" ");
        let distinct =
            "Entirely unrelated prose about mountains, glaciers and alpine weather patterns.";

        let docs = vec![
            base.clone(),
            near,
            base.clone(),
            "   ".to_string(),
            "short".to_string(),
            distinct.to_string(),
        ];
        let keep = dedup_documents(&docs, 0.8, 5, 64, 16).unwrap();
        assert_eq!(keep.len(), docs.len());
        assert_eq!(keep, vec![true, false, false, false, false, true]);
    }
}
