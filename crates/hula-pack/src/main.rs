use clap::Parser;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

/// High-throughput parallel .jsonl / .jsonl.zst -> uint16 .bin shard packer for Loop30.
#[derive(Parser, Debug)]
#[command(name = "hula-pack")]
struct Args {
    /// Path to trained Hugging Face tokenizer.json (must have vocab <= 65535)
    #[arg(long)]
    tokenizer: PathBuf,

    /// Input files or directories containing .jsonl or .jsonl.zst files
    #[arg(long, required = true)]
    inputs: Vec<PathBuf>,

    /// Output directory for uint16 .bin shards + manifest.json
    #[arg(long)]
    out_dir: PathBuf,

    /// Domain label written into manifest.json (e.g. prose, code, synth)
    #[arg(long)]
    domain: String,

    /// Tokens per output .bin shard (default 100M tokens = 200 MB per shard)
    #[arg(long, default_value_t = 100_000_000)]
    shard_tokens: usize,

    /// Maximum total tokens to pack (0 = unlimited)
    #[arg(long, default_value_t = 0)]
    max_tokens: usize,

    /// Maximum tokens to take from each input file (0 = unlimited; keeps multi-language datasets balanced)
    #[arg(long, default_value_t = 0)]
    max_tokens_per_file: usize,

    /// EOS token string appended after each document
    #[arg(long, default_value = "<|eos|>")]
    eos_token: String,

    /// Batch size of raw JSON lines per parallel rayon encode wave
    #[arg(long, default_value_t = 2048)]
    batch_lines: usize,
}

#[derive(Deserialize)]
struct TextRow {
    text: String,
}

#[derive(Serialize)]
struct ShardInfo {
    file: String,
    tokens: usize,
}

#[derive(Serialize)]
struct PackManifest {
    domain: String,
    dtype: String,
    vocab_size: usize,
    eos_id: u16,
    total_tokens: usize,
    total_docs: usize,
    shards: Vec<ShardInfo>,
}

fn collect_input_files(inputs: &[PathBuf]) -> std::io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for p in inputs {
        if p.is_file() {
            files.push(p.clone());
        } else if p.is_dir() {
            for entry in fs::read_dir(p)? {
                let path = entry?.path();
                if path.is_dir() {
                    files.extend(collect_input_files(&[path])?);
                } else if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                    if name.ends_with(".jsonl") || name.ends_with(".jsonl.zst") {
                        files.push(path);
                    }
                }
            }
        }
    }
    files.sort();
    Ok(files)
}

fn open_line_reader(path: &Path) -> std::io::Result<Box<dyn BufRead>> {
    let f = File::open(path)?;
    if path
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.ends_with(".zst"))
        .unwrap_or(false)
    {
        let dec = zstd::stream::Decoder::new(f)?;
        Ok(Box::new(BufReader::with_capacity(1 << 20, dec)))
    } else {
        Ok(Box::new(BufReader::with_capacity(1 << 20, f)))
    }
}

struct ShardWriter {
    out_dir: PathBuf,
    domain: String,
    shard_tokens: usize,
    shard_idx: usize,
    cur_tokens: usize,
    writer: Option<BufWriter<File>>,
    shards: Vec<ShardInfo>,
    total_tokens: usize,
}

impl ShardWriter {
    fn new(out_dir: PathBuf, domain: String, shard_tokens: usize) -> Self {
        Self {
            out_dir,
            domain,
            shard_tokens,
            shard_idx: 0,
            cur_tokens: 0,
            writer: None,
            shards: Vec::new(),
            total_tokens: 0,
        }
    }

    fn open_next(&mut self) -> std::io::Result<()> {
        let name = format!("{}_{:04}.bin", self.domain, self.shard_idx);
        let path = self.out_dir.join(&name);
        self.writer = Some(BufWriter::with_capacity(4 << 20, File::create(path)?));
        self.cur_tokens = 0;
        Ok(())
    }

    fn flush_current(&mut self) -> std::io::Result<()> {
        if let Some(mut w) = self.writer.take() {
            w.flush()?;
            if self.cur_tokens > 0 {
                let name = format!("{}_{:04}.bin", self.domain, self.shard_idx);
                self.shards.push(ShardInfo {
                    file: name,
                    tokens: self.cur_tokens,
                });
                self.shard_idx += 1;
                self.cur_tokens = 0;
            }
        }
        Ok(())
    }

    fn write_tokens(&mut self, toks: &[u16], max_tokens: usize) -> std::io::Result<bool> {
        let mut offset = 0usize;
        while offset < toks.len() {
            if max_tokens > 0 && self.total_tokens >= max_tokens {
                return Ok(true);
            }
            if self.writer.is_none() {
                self.open_next()?;
            }
            let rem_shard = self.shard_tokens - self.cur_tokens;
            let rem_max = if max_tokens > 0 {
                max_tokens - self.total_tokens
            } else {
                usize::MAX
            };
            let take = (toks.len() - offset).min(rem_shard).min(rem_max);
            let slice = &toks[offset..offset + take];
            let w = self.writer.as_mut().unwrap();
            let mut bytes = Vec::with_capacity(take * 2);
            for &id in slice {
                bytes.extend_from_slice(&id.to_le_bytes());
            }
            w.write_all(&bytes)?;
            self.cur_tokens += take;
            self.total_tokens += take;
            offset += take;

            if self.cur_tokens >= self.shard_tokens {
                self.flush_current()?;
            }
        }
        Ok(max_tokens > 0 && self.total_tokens >= max_tokens)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    fs::create_dir_all(&args.out_dir)?;

    let tokenizer = Tokenizer::from_file(&args.tokenizer)
        .map_err(|e| format!("Failed to load tokenizer {:?}: {}", args.tokenizer, e))?;
    let vocab_size = tokenizer.get_vocab_size(true);
    if vocab_size > u16::MAX as usize {
        return Err(format!("Vocab size {} exceeds uint16 max", vocab_size).into());
    }
    let eos_id = tokenizer
        .token_to_id(&args.eos_token)
        .ok_or_else(|| format!("EOS token {} not found in tokenizer", args.eos_token))?
        as u16;

    let files = collect_input_files(&args.inputs)?;
    if files.is_empty() {
        return Err("No .jsonl or .jsonl.zst input files found".into());
    }
    eprintln!(
        "[hula-pack] domain={} files={} vocab={} eos_id={} max_tokens={}",
        args.domain,
        files.len(),
        vocab_size,
        eos_id,
        args.max_tokens
    );

    let mut sw = ShardWriter::new(args.out_dir.clone(), args.domain.clone(), args.shard_tokens);
    let mut total_docs = 0usize;
    let mut hit_limit = false;

    for file in &files {
        if hit_limit {
            break;
        }
        let mut reader = open_line_reader(file)?;
        let mut batch: Vec<String> = Vec::with_capacity(args.batch_lines);
        let mut line = String::new();
        let file_start_tokens = sw.total_tokens;
        let mut hit_file_limit = false;

        loop {
            batch.clear();
            for _ in 0..args.batch_lines {
                line.clear();
                let n = reader.read_line(&mut line)?;
                if n == 0 {
                    break;
                }
                if !line.trim().is_empty() {
                    batch.push(line.clone());
                }
            }
            if batch.is_empty() {
                break;
            }

            let encoded: Vec<Vec<u16>> = batch
                .par_iter()
                .filter_map(|raw| {
                    let row: TextRow = serde_json::from_str(raw).ok()?;
                    if row.text.is_empty() {
                        return None;
                    }
                    let enc = tokenizer.encode(row.text, false).ok()?;
                    let ids = enc.get_ids();
                    let mut out = Vec::with_capacity(ids.len() + 1);
                    for &id in ids {
                        out.push(id as u16);
                    }
                    out.push(eos_id);
                    Some(out)
                })
                .collect();

            for doc_toks in &encoded {
                total_docs += 1;
                if sw.write_tokens(doc_toks, args.max_tokens)? {
                    hit_limit = true;
                    break;
                }
                if args.max_tokens_per_file > 0
                    && (sw.total_tokens - file_start_tokens) >= args.max_tokens_per_file
                {
                    hit_file_limit = true;
                    break;
                }
            }
            if hit_limit || hit_file_limit {
                break;
            }
        }
        eprintln!(
            "[hula-pack] Processed {:?} -> total_tokens={:.2}M docs={}",
            file.file_name().unwrap(),
            sw.total_tokens as f64 / 1e6,
            total_docs
        );
    }

    sw.flush_current()?;

    let manifest = PackManifest {
        domain: args.domain,
        dtype: "uint16".to_string(),
        vocab_size,
        eos_id,
        total_tokens: sw.total_tokens,
        total_docs,
        shards: sw.shards,
    };
    let manifest_path = args.out_dir.join("manifest.json");
    serde_json::to_writer_pretty(File::create(&manifest_path)?, &manifest)?;
    eprintln!(
        "[hula-pack] Done! Wrote {} shards ({:.2}M tokens, {} docs) to {:?}",
        manifest.shards.len(),
        manifest.total_tokens as f64 / 1e6,
        manifest.total_docs,
        manifest_path
    );
    Ok(())
}
