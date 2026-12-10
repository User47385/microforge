use std::borrow::Cow;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::bpe::Bpe;
use crate::corpus::TokenShardWriter;
use crate::error::{Error, Result};

const MIN_BLOCK: usize = 1 << 20;

fn flush_blocks(
    blocks: &mut Vec<String>,
    bpe: &Bpe,
    writer: &mut TokenShardWriter,
    threads: usize,
    docs: &mut usize,
    toks: &mut usize,
) -> Result<()> {
    let nb = blocks.len();
    if nb == 0 {
        return Ok(());
    }
    let nt = threads.min(nb).max(1);
    let mut results: Vec<Option<Vec<u32>>> = (0..nb).map(|_| None).collect();
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        for t in 0..nt {
            let lo = t * nb / nt;
            let hi = (t + 1) * nb / nt;
            let slice = &blocks[lo..hi];
            handles.push(s.spawn(move || {
                let mut v: Vec<(usize, Vec<u32>)> = Vec::with_capacity(hi - lo);
                for (i, b) in slice.iter().enumerate() {
                    v.push((lo + i, bpe.encode(b)));
                }
                v
            }));
        }
        for h in handles {
            let v = h.join().expect("分词线程异常退出");
            for (i, ids) in v {
                results[i] = Some(ids);
            }
        }
    });
    for ids in results {
        if let Some(ids) = ids {
            if !ids.is_empty() {
                writer.add_doc(&ids)?;
                *docs += 1;
                *toks += ids.len();
            }
        }
    }
    blocks.clear();
    Ok(())
}

fn flush_lines(
    lines: &mut Vec<String>,
    bpe: &Bpe,
    writer: &mut TokenShardWriter,
    threads: usize,
    docs: &mut usize,
    toks: &mut usize,
) -> Result<()> {
    let nb = lines.len();
    if nb == 0 {
        return Ok(());
    }
    let nt = threads.min(nb).max(1);
    let mut results: Vec<Option<Vec<u32>>> = (0..nb).map(|_| None).collect();
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        for t in 0..nt {
            let lo = t * nb / nt;
            let hi = (t + 1) * nb / nt;
            let slice = &lines[lo..hi];
            handles.push(s.spawn(move || {
                let mut v: Vec<(usize, Vec<u32>)> = Vec::with_capacity(hi - lo);
                for (i, line) in slice.iter().enumerate() {
                    v.push((lo + i, bpe.encode(line)));
                }
                v
            }));
        }
        for h in handles {
            let v = h.join().expect("分词线程异常退出");
            for (i, ids) in v {
                results[i] = Some(ids);
            }
        }
    });
    for ids in results {
        if let Some(ids) = ids {
            if !ids.is_empty() {
                writer.add_doc(&ids)?;
                *docs += 1;
                *toks += ids.len();
            }
        }
    }
    lines.clear();
    Ok(())
}

fn decode_line(buf: &[u8], first: bool) -> String {
    let text: Cow<str> = match std::str::from_utf8(buf) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(String::from_utf8_lossy(buf).into_owned()),
    };
    if first {
        text.trim_start_matches('\u{feff}').to_string()
    } else {
        text.into_owned()
    }
}

/// Tokenise a whole file in streaming blocks, encoding the blocks in parallel.
/// Peak memory is roughly `threads * block_bytes * 2`, independent of the
/// input size (a 2 GB corpus streams comfortably).
pub fn encode_file_blocks(
    path: &Path,
    bpe: &Bpe,
    writer: &mut TokenShardWriter,
    block_bytes: usize,
    threads: usize,
) -> Result<(usize, usize)> {
    let f = File::open(path)
        .map_err(|e| Error::msg(format!("打开 {} 失败: {e}", path.display())))?;
    let mut r = BufReader::new(f);
    let block_bytes = block_bytes.max(MIN_BLOCK);
    let threads = threads.max(1);
    let batch = threads.saturating_mul(2).max(2);
    let mut blocks: Vec<String> = Vec::with_capacity(batch);
    let mut cur = String::with_capacity(block_bytes + 4096);
    let mut buf: Vec<u8> = Vec::new();
    let mut docs = 0usize;
    let mut toks = 0usize;
    let mut first = true;
    loop {
        buf.clear();
        let n = r
            .read_until(b'\n', &mut buf)
            .map_err(|e| Error::msg(format!("读取 {} 失败: {e}", path.display())))?;
        if n == 0 {
            if !cur.is_empty() {
                blocks.push(std::mem::take(&mut cur));
            }
            if !blocks.is_empty() {
                flush_blocks(&mut blocks, bpe, writer, threads, &mut docs, &mut toks)?;
            }
            break;
        }
        let line = decode_line(&buf, first);
        first = false;
        cur.push_str(&line);
        if cur.len() >= block_bytes {
            blocks.push(std::mem::take(&mut cur));
        }
        if blocks.len() >= batch {
            flush_blocks(&mut blocks, bpe, writer, threads, &mut docs, &mut toks)?;
        }
    }
    Ok((docs, toks))
}

/// Tokenise a file line by line (one document per non-empty line) with the
/// encoding done in parallel batches.  Memory is bounded by `batch_bytes`.
pub fn encode_lines_parallel(
    path: &Path,
    bpe: &Bpe,
    writer: &mut TokenShardWriter,
    batch_bytes: usize,
    threads: usize,
) -> Result<(usize, usize)> {
    let f = File::open(path)
        .map_err(|e| Error::msg(format!("打开 {} 失败: {e}", path.display())))?;
    let mut r = BufReader::new(f);
    let batch_bytes = batch_bytes.max(MIN_BLOCK);
    let threads = threads.max(1);
    let mut lines: Vec<String> = Vec::new();
    let mut used = 0usize;
    let mut buf: Vec<u8> = Vec::new();
    let mut docs = 0usize;
    let mut toks = 0usize;
    let mut first = true;
    loop {
        buf.clear();
        let n = r
            .read_until(b'\n', &mut buf)
            .map_err(|e| Error::msg(format!("读取 {} 失败: {e}", path.display())))?;
        if n == 0 {
            break;
        }
        let mut line = decode_line(&buf, first);
        first = false;
        let trimmed_len = line.trim_end_matches(['\r', '\n']).len();
        line.truncate(trimmed_len);
        if line.trim().is_empty() {
            continue;
        }
        used += line.len() + 1;
        lines.push(line);
        if used >= batch_bytes {
            flush_lines(&mut lines, bpe, writer, threads, &mut docs, &mut toks)?;
            used = 0;
        }
    }
    flush_lines(&mut lines, bpe, writer, threads, &mut docs, &mut toks)?;
    Ok((docs, toks))
}
