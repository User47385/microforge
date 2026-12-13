//! Lazy dataset mode: point at a ModelScope / HuggingFace download folder and
//! let it detect formats, extract text in parallel, then train BPE + tokenize.
//!
//! Supported: txt/csv/tsv/json/jsonl (+ .gz/.zst), WARC/WAT/WET,
//! Parquet/Arrow (via an optional local pyarrow), and zip/tar archives.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::error::{Error, Result};

pub struct LazyOptions {
    pub input: PathBuf,
    pub out_dir: PathBuf,
    pub vocab: usize,
    pub threads: usize,
    /// Remove the intermediate extracted txt files after tokenization.
    pub clean: bool,
    /// Opt-in zip/tar extraction (off by default to avoid zip bombs).
    pub unpack: bool,
}

fn is_supported(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    [
        ".txt", ".text", ".csv", ".tsv", ".json", ".jsonl", ".parquet", ".arrow",
        ".warc", ".wat", ".wet",
    ]
    .iter()
    .any(|ext| n.ends_with(ext))
        || n.ends_with(".json.gz")
        || n.ends_with(".jsonl.gz")
        || n.ends_with(".csv.gz")
        || n.ends_with(".tsv.gz")
        || n.ends_with(".txt.gz")
        || n.ends_with(".warc.gz")
        || n.ends_with(".wat.gz")
        || n.ends_with(".wet.gz")
        || n.ends_with(".json.zst")
        || n.ends_with(".jsonl.zst")
        || n.ends_with(".csv.zst")
        || n.ends_with(".tsv.zst")
        || n.ends_with(".txt.zst")
}

fn is_archive(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.ends_with(".zip") || n.ends_with(".tar") || n.ends_with(".tar.gz") || n.ends_with(".tgz")
}

fn walk(dir: &Path, files: &mut Vec<PathBuf>) {
    let rd = match fs::read_dir(dir) {
        Ok(r) => r,
        Err(_) => return,
    };
    for ent in rd.flatten() {
        let p = ent.path();
        let name = ent.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            walk(&p, files);
        } else if p.is_file() && is_supported(&name) {
            files.push(p);
        }
    }
}

fn unpack_archives(dir: &Path, out: &Path, files: &mut Vec<PathBuf>) {
    let rd = match fs::read_dir(dir) {
        Ok(r) => r,
        Err(_) => return,
    };
    for ent in rd.flatten() {
        let p = ent.path();
        let name = ent.file_name().to_string_lossy().to_string();
        if name.starts_with('.') || !p.is_file() || !is_archive(&name) {
            continue;
        }
        let dest = out.join("unpack").join(format!(
            "{:x}",
            crate::crc::crc32(name.as_bytes())
        ));
        if fs::create_dir_all(&dest).is_err() {
            continue;
        }
        let low = name.to_ascii_lowercase();
        let ok = if low.ends_with(".zip") {
            std::process::Command::new("unzip")
                .args(["-q", "-o"])
                .arg(&p)
                .arg("-d")
                .arg(&dest)
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        } else {
            std::process::Command::new("tar")
                .arg("-xf")
                .arg(&p)
                .arg("-C")
                .arg(&dest)
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        };
        if !ok {
            eprintln!("警告: 解压失败 {}", p.display());
        }
        walk(&dest, files);
    }
}

fn open_reader(path: &Path) -> Result<Box<dyn Read>> {
    let name = path.file_name().unwrap_or_default().to_string_lossy().to_ascii_lowercase();
    if name.ends_with(".gz") {
        let child = std::process::Command::new("gzip")
            .arg("-dc")
            .arg(path)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| Error::msg(format!("gzip 不可用: {e}")))?;
        let out = child.stdout.ok_or_else(|| Error::msg("gzip stdout 失败"))?;
        return Ok(Box::new(out));
    }
    if name.ends_with(".zst") {
        let child = std::process::Command::new("zstd")
            .arg("-dc")
            .arg(path)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| Error::msg(format!("zstd 不可用: {e}")))?;
        let out = child.stdout.ok_or_else(|| Error::msg("zstd stdout 失败"))?;
        return Ok(Box::new(out));
    }
    Ok(Box::new(File::open(path)?))
}

fn write_doc(out: &mut impl Write, text: &str) -> std::io::Result<()> {
    let t = text.trim();
    if t.len() < 8 {
        return Ok(());
    }
    out.write_all(t.replace('\u{0}', " ").as_bytes())?;
    out.write_all(b"\n\n")
}

// --- CSV / TSV -------------------------------------------------------------

fn parse_csv_line(line: &str, delim: char) -> Vec<String> {
    let mut rec = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    for c in line.chars() {
        if quoted {
            if c == '"' {
                quoted = false;
            } else {
                field.push(c);
            }
        } else if c == '"' {
            quoted = true;
        } else if c == delim {
            rec.push(std::mem::take(&mut field));
        } else if c != '\r' && c != '\n' {
            field.push(c);
        }
    }
    rec.push(field);
    rec
}

fn extract_csv(path: &Path, out: &mut impl Write, delim: char) -> Result<()> {
    let mut lines = BufReader::new(open_reader(path)?).lines();
    let mut preview: Vec<Vec<String>> = Vec::new();
    while preview.len() < 256 {
        match lines.next() {
            Some(Ok(l)) if !l.trim().is_empty() => preview.push(parse_csv_line(&l, delim)),
            Some(Ok(_)) => continue,
            _ => break,
        }
    }
    if preview.is_empty() {
        return Ok(());
    }
    let keys = [
        "text", "content", "body", "document", "raw_content", "plain_text",
        "sentence", "passage", "article", "paragraph", "article_body", "input",
        "output", "question", "answer", "problem", "solution",
    ];
    let header_has_key = preview[0].iter().any(|h| {
        let h = h.trim().to_ascii_lowercase();
        keys.contains(&h.as_str())
    });
    let (col, rows) = if header_has_key {
        let hdr = preview.remove(0);
        let idx = hdr
            .iter()
            .position(|h| {
                let h = h.trim().to_ascii_lowercase();
                keys.contains(&h.as_str())
            })
            .unwrap_or(0);
        (idx, preview)
    } else {
        let ncol = preview.iter().map(|r| r.len()).max().unwrap_or(1).max(1);
        let mut best = (0usize, 0usize);
        for c in 0..ncol {
            let mut total = 0usize;
            for r in &preview {
                total += r.get(c).map(|s| s.trim().len()).unwrap_or(0);
            }
            if total > best.0 {
                best = (total, c);
            }
        }
        (best.1, preview)
    };
    for r in &rows {
        if let Some(v) = r.get(col) {
            let _ = write_doc(out, v);
        }
    }
    for line in lines.flatten() {
        if line.trim().is_empty() {
            continue;
        }
        let r = parse_csv_line(&line, delim);
        if let Some(v) = r.get(col) {
            let _ = write_doc(out, v);
        }
    }
    Ok(())
}

// --- JSON / JSONL / WAT ----------------------------------------------------

const JSON_KEYS: &[&str] = &[
    "text", "content", "body", "document", "raw_content", "plain_text",
    "sentence", "passage", "article", "paragraph", "article_body", "input",
    "output", "question", "answer", "problem", "solution", "Content", "Text",
];

fn extract_json<R: Read>(reader: R, out: &mut impl Write, collect_all: bool) -> Result<()> {
    let mut br = BufReader::new(reader);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let n = br.read_until(b'\n', &mut buf)?;
        if n == 0 {
            break;
        }
        let line = String::from_utf8_lossy(&buf);
        extract_json_str(&line, out, collect_all);
    }
    Ok(())
}

fn extract_json_str(s: &str, out: &mut impl Write, collect_all: bool) {
    let b = s.as_bytes();
    let mut i = 0usize;
    let mut last_key: Option<String> = None;
    while i < b.len() {
        if b[i] != b'"' {
            i += 1;
            continue;
        }
        // parse string
        let start = i + 1;
        let mut j = start;
        let mut esc = false;
        while j < b.len() {
            let c = b[j];
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                break;
            }
            j += 1;
        }
        if j >= b.len() {
            break;
        }
        let raw = &s[start..j];
        let val = json_unescape(raw);
        let mut k = j + 1;
        while k < b.len() && b[k].is_ascii_whitespace() {
            k += 1;
        }
        if k < b.len() && b[k] == b':' {
            last_key = Some(val);
        } else {
            let key_match = last_key
                .as_deref()
                .map(|k| JSON_KEYS.iter().any(|x| k.eq_ignore_ascii_case(x)))
                .unwrap_or(false);
            if key_match || collect_all {
                let _ = write_doc(out, &val);
            }
            last_key = None;
        }
        i = j + 1;
    }
}

fn json_unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('"') => out.push('"'),
            Some('\\') => out.push('\\'),
            Some('/') => out.push('/'),
            Some('u') => {
                let mut h = String::new();
                for _ in 0..4 {
                    if let Some(x) = it.next() {
                        h.push(x);
                    }
                }
                if let Ok(v) = u32::from_str_radix(&h, 16) {
                    if let Some(ch) = char::from_u32(v) {
                        out.push(ch);
                    }
                }
            }
            Some(x) => out.push(x),
            None => break,
        }
    }
    out
}

// --- WARC / WET ------------------------------------------------------------

fn strip_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    let mut in_script = false;
    let mut lower = String::new();
    for c in s.chars() {
        if c == '<' {
            in_tag = true;
            lower.clear();
        } else if c == '>' {
            in_tag = false;
            if lower.starts_with("script") || lower.starts_with("style") {
                in_script = true;
            } else if lower.starts_with("/script") || lower.starts_with("/style") {
                in_script = false;
            }
        } else if in_tag {
            lower.push(c.to_ascii_lowercase());
        } else if !in_script {
            out.push(c);
        }
    }
    out.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
}

fn extract_warc<R: Read>(reader: R, out: &mut impl Write, wet: bool) -> Result<()> {
    let mut br = BufReader::new(reader);
    loop {
        let mut line = String::new();
        if br.read_line(&mut line)? == 0 {
            break;
        }
        if !line.starts_with("WARC/") {
            continue;
        }
        let mut len = 0usize;
        let mut ctype = String::new();
        let mut wtype = String::new();
        loop {
            let mut h = String::new();
            if br.read_line(&mut h)? == 0 {
                return Ok(());
            }
            let h = h.trim_end();
            if h.is_empty() {
                break;
            }
            if let Some((k, v)) = h.split_once(':') {
                let k = k.trim().to_ascii_lowercase();
                if k == "content-length" {
                    len = v.trim().parse().unwrap_or(0);
                } else if k == "content-type" {
                    ctype = v.trim().to_ascii_lowercase();
                } else if k == "warc-type" {
                    wtype = v.trim().to_ascii_lowercase();
                }
            }
        }
        if len == 0 {
            continue;
        }
        let mut body = vec![0u8; len];
        br.read_exact(&mut body)?;
        if !(wet || wtype == "response") {
            continue;
        }
        let text = String::from_utf8_lossy(&body);
        let plain = if ctype.contains("html") || text.contains("<html") {
            strip_html(&text)
        } else {
            text.into_owned()
        };
        let _ = write_doc(out, &plain);
    }
    Ok(())
}

// --- plain text ------------------------------------------------------------

fn extract_txt<R: Read>(reader: R, out: &mut impl Write) -> Result<()> {
    let mut br = BufReader::new(reader);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let n = br.read_until(b'\n', &mut buf)?;
        if n == 0 {
            break;
        }
        let line = String::from_utf8_lossy(&buf);
        let t = line.trim();
        if !t.is_empty() {
            let _ = write_doc(out, t);
        }
    }
    Ok(())
}

// --- Parquet / Arrow via optional pyarrow ----------------------------------

fn extract_parquet(path: &Path, script: &Path, out: &mut impl Write) -> Result<()> {
    let child = std::process::Command::new("python3")
        .arg(script)
        .arg(path)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| Error::msg(format!("python3 不可用（Parquet/Arrow 需要 pyarrow）: {e}")))?;
    let stdout = child.stdout.ok_or_else(|| Error::msg("python 输出失败"))?;
    extract_txt(stdout, out)
}

const PARQUET_SCRIPT: &str = r#"
import sys
p = sys.argv[1]
keys = {"text","content","body","document","raw_content","plain_text","sentence",
        "passage","article","paragraph","input","output","question","answer",
        "problem","solution"}
try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyarrow.ipc as ipc
except Exception as e:
    sys.stderr.write("pyarrow missing: %s\n" % e)
    sys.exit(3)
low = p.lower()
if low.endswith(".parquet"):
    pf = pq.ParquetFile(p)
    it = pf.iter_batches(batch_size=4096)
else:
    try:
        rdr = ipc.open_file(p)
        it = rdr.iter_batches(batch_size=4096)
    except Exception:
        rdr = ipc.open_stream(p)
        it = rdr
out = sys.stdout
for batch in it:
    tbl = pa.Table.from_batches([batch])
    cols = [c for c in tbl.column_names if c.lower() in keys]
    if not cols:
        cols = [c for c in tbl.column_names if pa.types.is_string(tbl.schema.field(c).type)]
    if not cols:
        continue
    data = {c: tbl.column(c).to_pylist() for c in cols}
    n = tbl.num_rows
    for i in range(n):
        parts = [str(data[c][i]) for c in cols if data[c][i] is not None]
        if parts:
            out.write((" ".join(parts) + "\n\n").encode("utf-8", "replace"))
"#;

// --- worker ----------------------------------------------------------------

fn extract_file(
    src: &Path,
    dst: &Path,
    script: &Path,
    keep_all_json_strings: bool,
) -> Result<usize> {
    let name = src.file_name().unwrap_or_default().to_string_lossy().to_ascii_lowercase();
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut out = BufWriter::new(File::create(dst)?);
    if name.ends_with(".parquet") || name.ends_with(".arrow") {
        extract_parquet(src, script, &mut out)?;
    } else if name.contains(".csv") {
        extract_csv(src, &mut out, ',')?;
    } else if name.contains(".tsv") {
        extract_csv(src, &mut out, '\t')?;
    } else if name.contains(".warc") || name.contains(".wet") {
        extract_warc(open_reader(src)?, &mut out, name.contains(".wet"))?;
    } else if name.contains(".wat") {
        extract_json(open_reader(src)?, &mut out, true)?;
    } else if name.contains(".json") {
        extract_json(open_reader(src)?, &mut out, keep_all_json_strings)?;
    } else if name.ends_with(".txt") || name.ends_with(".text") || name.ends_with(".txt.gz") {
        extract_txt(open_reader(src)?, &mut out)?;
    } else {
        extract_txt(open_reader(src)?, &mut out)?;
    }
    out.flush()?;
    let size = fs::metadata(dst).map(|m| m.len()).unwrap_or(0);
    if size == 0 {
        let _ = fs::remove_file(dst);
    }
    Ok(size as usize)
}

fn walk_has_archive(dir: &Path) -> bool {
    let mut found = false;
    let rd = match fs::read_dir(dir) { Ok(r) => r, Err(_) => return false };
    for ent in rd.flatten() {
        let p = ent.path();
        let name = ent.file_name().to_string_lossy().to_ascii_lowercase();
        if name.starts_with('.') { continue; }
        if p.is_dir() {
            if walk_has_archive(&p) { found = true; }
        } else if p.is_file() && is_archive(&name) {
            found = true;
        }
    }
    found
}

pub fn run(opts: &LazyOptions) -> Result<()> {
    let input = &opts.input;
    if !input.is_dir() {
        return Err(Error::msg(format!("不是文件夹: {}", input.display())));
    }
    let out_dir = &opts.out_dir;
    fs::create_dir_all(out_dir.join("extracted"))?;
    let mut files = Vec::new();
    walk(input, &mut files);
    if opts.unpack {
        unpack_archives(input, out_dir, &mut files);
    } else {
        let has_archive = walk_has_archive(input);
        if has_archive {
            println!("提示: 发现 zip/tar 归档，默认不解压（防压缩炸弹）；加 --unpack 或菜单选 y 启用");
        }
    }
    if files.is_empty() {
        return Err(Error::msg(format!(
            "文件夹里没有支持的格式（{}）",
            input.display()
        )));
    }
    files.sort();
    println!(
        "懒人模式: 扫描到 {} 个文件，格式识别中（线程 {}）",
        files.len(),
        opts.threads
    );

    let script = out_dir.join("_parquet_extract.py");
    fs::write(&script, PARQUET_SCRIPT)?;
    let files = Arc::new(files);
    let next = Arc::new(AtomicUsize::new(0));
    let results: Arc<Mutex<Vec<PathBuf>>> = Arc::new(Mutex::new(Vec::new()));
    let errors: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let done = Arc::new(AtomicUsize::new(0));
    let total = files.len();
    let workers = opts.threads.max(1).min(total.max(1));
    std::thread::scope(|s| {
        for _ in 0..workers {
            let files = Arc::clone(&files);
            let next = Arc::clone(&next);
            let results = Arc::clone(&results);
            let errors = Arc::clone(&errors);
            let done = Arc::clone(&done);
            let script = script.clone();
            let extracted = out_dir.join("extracted");
            s.spawn(move || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= files.len() {
                    break;
                }
                let src = &files[i];
                let stem = src
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .replace(['/', '\\', ' '], "_");
                let dst = extracted.join(format!("{i:06}_{stem}.txt"));
                match extract_file(src, &dst, &script, false) {
                    Ok(bytes) if bytes > 0 => {
                        results.lock().unwrap().push(dst);
                    }
                    Ok(_) => {}
                    Err(e) => errors
                        .lock()
                        .unwrap()
                        .push(format!("{}: {e}", src.display())),
                }
                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                if n % 50 == 0 || n == total {
                    eprintln!("  提取进度 {n}/{total}");
                }
            });
        }
    });
    let mut outputs = results.lock().unwrap().clone();
    outputs.sort();
    let errs = errors.lock().unwrap().clone();
    if !errs.is_empty() {
        eprintln!("提取失败 {} 个文件，前 5 个:", errs.len());
        for e in errs.iter().take(5) {
            eprintln!("  {e}");
        }
    }
    if outputs.is_empty() {
        return Err(Error::msg("没有提取出任何文本（格式不支持或文件为空）"));
    }
    println!("提取完成: {} 个文本文件", outputs.len());
    let list = outputs
        .iter()
        .map(|p| p.to_string_lossy().to_string())
        .collect::<Vec<_>>()
        .join(",");

    let bpe_path = out_dir.join("corpus.bpe");
    let bin_path = out_dir.join("corpus.bin");
    let bpe_args: Vec<String> = vec![
        "--in".into(),
        list.clone(),
        "--out".into(),
        bpe_path.to_string_lossy().to_string(),
        "--vocab".into(),
        opts.vocab.to_string(),
        "--max-unique".into(),
        "200000".into(),
    ];
    crate::llm_cli::bpe_train(&bpe_args)?;
    let tok_args: Vec<String> = vec![
        "--model".into(),
        bpe_path.to_string_lossy().to_string(),
        "--in".into(),
        list,
        "--out".into(),
        bin_path.to_string_lossy().to_string(),
        "--dtype".into(),
        "u16".into(),
    ];
    crate::llm_cli::tokenize(&tok_args)?;
    if opts.clean {
        let _ = fs::remove_dir_all(out_dir.join("extracted"));
        let _ = fs::remove_file(&script);
        println!("已清理中间文本（可用 --keep 保留）");
    }
    println!("懒人模式完成:");
    println!("  BPE:  {}", bpe_path.display());
    println!("  语料: {}", bin_path.display());
    Ok(())
}
