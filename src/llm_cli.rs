//! CLI commands for the LLM data pipeline: BPE training, dedup, tokenization
//! and corpus inspection.  Kept separate from the MLP training CLI.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

use crate::bpe::Bpe;
use crate::cli::ArgMap;
use crate::corpus::{Dtype, TokenCorpus, TokenShardWriter};
use crate::dedup::{clean_text, signature, CleanOptions, Deduper};
use crate::error::{Error, Result};

fn input_files(a: &ArgMap, key: &str) -> Result<Vec<PathBuf>> {
    let raw = a
        .get(key)
        .ok_or_else(|| Error::msg(format!("缺少 --{key} 输入文件")))?;
    let files: Vec<PathBuf> = raw
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .collect();
    if files.is_empty() {
        return Err(Error::msg(format!("--{key} 为空")));
    }
    Ok(files)
}

fn read_text(path: &std::path::Path) -> Result<String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| Error::msg(format!("读取 {} 失败（需要 UTF-8）: {e}", path.display())))?;
    Ok(raw.strip_prefix('\u{feff}').unwrap_or(&raw).to_string())
}

pub fn bpe_train(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let inputs = input_files(&a, "in")?;
    let out = PathBuf::from(a.req("out")?);
    let vocab = a.usize_or("vocab", 8000)?;
    let max_unique = a.usize_or("max-unique", 100_000)?;
    if vocab > 65535 {
        return Err(Error::msg("BPE 词表上限是 65535（u16 token）"));
    }
    let max_bytes = a.usize_or("max-bytes", 16_000_000)?;
    let threads = crate::kernels::par_threads();
    println!(
        "BPE 训练: {} 个文件, 目标词表 {}, max-unique {}, 采样上限 {} MB, 线程 {}",
        inputs.len(),
        vocab,
        max_unique,
        max_bytes / 1_000_000,
        threads
    );
    let bpe = Bpe::train_sampled(&inputs, vocab, max_unique, max_bytes)?;
    bpe.save(&out)?;
    println!(
        "已写入 {}: vocab {}, merges {}",
        out.display(),
        bpe.vocab_size(),
        bpe.merges().len()
    );
    Ok(())
}

pub fn tokenize(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let model = PathBuf::from(a.req("model")?);
    let inputs = input_files(&a, "in")?;
    let out = PathBuf::from(a.req("out")?);
    let dtype = Dtype::parse(a.get("dtype").unwrap_or("u16"))?;
    let per_line = a.flag("per-line");
    let bpe = Bpe::load(&model)?;
    let mut writer = TokenShardWriter::new(&out, dtype, bpe.vocab_size())?;
    let mut docs = 0usize;
    let mut toks = 0usize;
    for path in &inputs {
        if per_line {
            let (d, t) = crate::stream_encode::encode_lines_parallel(
                path,
                &bpe,
                &mut writer,
                8_000_000,
                crate::kernels::par_threads(),
            )?;
            docs += d;
            toks += t;
        } else {
            let (d, t) = crate::stream_encode::encode_file_blocks(
                path,
                &bpe,
                &mut writer,
                4_000_000,
                crate::kernels::par_threads(),
            )?;
            docs += d;
            toks += t;
        }
    }
    writer.finish()?;
    println!(
        "已写入 {}: dtype {} docs {} tokens {} ~{} bytes",
        out.display(),
        dtype.label(),
        docs,
        toks,
        toks * dtype.width()
    );
    Ok(())
}

pub fn corpus_info(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let path = PathBuf::from(a.req("data")?);
    let verify = a.flag("verify");
    let corpus = if verify {
        TokenCorpus::open_verified(&path)?
    } else {
        TokenCorpus::open(&path)?
    };
    println!("语料: {}", path.display());
    println!("格式: MFTC/1   dtype: {}", corpus.dtype().label());
    println!(
        "词表: {}  文档: {}  token: {}",
        corpus.vocab_size(),
        corpus.doc_count(),
        corpus.token_count()
    );
    let mut min_doc = usize::MAX;
    let mut max_doc = 0usize;
    let mut total = 0usize;
    for d in 0..corpus.doc_count() {
        let r = corpus.doc_range(d as usize)?;
        let len = r.end - r.start;
        min_doc = min_doc.min(len);
        max_doc = max_doc.max(len);
        total += len;
    }
    if corpus.doc_count() > 0 {
        println!(
            "文档长度: min {}  max {}  avg {:.1}",
            min_doc,
            max_doc,
            total as f64 / corpus.doc_count() as f64
        );
    }
    if verify {
        println!("CRC: 校验通过");
    }
    Ok(())
}

pub fn dedup(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let inputs = input_files(&a, "in")?;
    let out = PathBuf::from(a.req("out")?);
    let threshold = a.f32_or("threshold", 0.8)? as f64;
    let ngram = a.usize_or("ngram", 5)?;
    let hashes = a.usize_or("hashes", 128)?;
    let bands = a.usize_or("bands", 16)?;
    let per_line = a.flag("per-line");
    let opts = CleanOptions::default();
    if hashes == 0 || bands == 0 || hashes < bands {
        return Err(Error::msg("需要 hashes >= bands > 0"));
    }
    let rows = hashes / bands;
    let mut deduper = Deduper::new(threshold, bands, rows)?;

    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = out.with_extension("dedup.tmp");
    let mut w = BufWriter::new(File::create(&tmp)?);
    let mut total = 0usize;
    let mut kept = 0usize;
    let mut write_unique = |doc: &str, w: &mut BufWriter<File>| -> Result<bool> {
        if deduper.consider(&signature(doc, hashes, ngram)) {
            if kept > 0 {
                w.write_all(b"\n\n")?;
            }
            w.write_all(doc.as_bytes())?;
            w.write_all(b"\n")?;
            kept += 1;
            Ok(true)
        } else {
            Ok(false)
        }
    };

    for path in &inputs {
        if per_line {
            // Streaming path: keep only signatures/buckets and the output file,
            // not the whole corpus in memory.
            let f = File::open(path)
                .map_err(|e| Error::msg(format!("打开 {} 失败: {e}", path.display())))?;
            let reader = BufReader::new(f);
            for (idx, line) in reader.lines().enumerate() {
                let mut line =
                    line.map_err(|e| Error::msg(format!("读取 {} 失败: {e}", path.display())))?;
                if idx == 0 {
                    line = line.trim_start_matches('\u{feff}').to_string();
                }
                let line = line.trim_end_matches('\r');
                if let Some(d) = clean_text(line, &opts) {
                    total += 1;
                    write_unique(&d, &mut w)?;
                }
            }
        } else {
            let text = read_text(path)?;
            if let Some(d) = clean_text(&text, &opts) {
                total += 1;
                write_unique(&d, &mut w)?;
            }
        }
    }
    w.flush()?;
    drop(w);
    crate::platform::replace_file(&tmp, &out)?;
    println!(
        "去重完成: 清洗后 {} 文档, 保留 {}, 丢弃 {} ({:.1}%), 阈值 {:.3}",
        total,
        kept,
        total - kept,
        if total > 0 {
            (total - kept) as f64 * 100.0 / total as f64
        } else {
            0.0
        },
        threshold
    );
    println!("已写入: {}", out.display());
    Ok(())
}
