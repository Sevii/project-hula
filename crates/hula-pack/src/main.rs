use clap::{Parser, ValueEnum};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

pub const ROLE_PAD: u8 = 0;
pub const ROLE_PROMPT: u8 = 1;
pub const ROLE_ANSWER: u8 = 2;
pub const ROLE_EOS: u8 = 3;

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum PackMode {
    Stream,
    Binpack,
}

/// High-throughput parallel .jsonl / .jsonl.zst -> uint16 .bin shard packer for Project Hula.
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

    /// Domain label written into manifest.json (e.g. prose, code, synth, prontoqa)
    #[arg(long)]
    domain: String,

    /// Packing mode: 'stream' (legacy flat stream) or 'binpack' (whole-document blocks padded to block_size + 1)
    #[arg(long, value_enum, default_value_t = PackMode::Stream)]
    pack_mode: PackMode,

    /// Sequence length T for binpack mode (each packed block has exact stride T + 1)
    #[arg(long, default_value_t = 2048)]
    block_size: usize,

    /// Emit uint8 .role.bin sidecar (0=pad, 1=prompt, 2=answer_body, 3=trailing_eos)
    #[arg(long, default_value_t = false)]
    emit_roles: bool,

    /// Lockstep twin-pair binpacking for counterfactual pairs ({pair_id, a, b} -> twin_a/ & twin_b/)
    #[arg(long, default_value_t = false)]
    paired_mode: bool,

    /// Tokens per output .bin shard (default 100M tokens = 200 MB per shard)
    #[arg(long, default_value_t = 100_000_000)]
    shard_tokens: usize,

    /// Maximum total tokens to pack (0 = unlimited; per twin in paired mode)
    #[arg(long, default_value_t = 0)]
    max_tokens: usize,

    /// Maximum tokens to take from each input file (0 = unlimited; keeps multi-language datasets balanced)
    #[arg(long, default_value_t = 0)]
    max_tokens_per_file: usize,

    /// EOS token string appended after each document
    #[arg(long, default_value = "<|eos|>")]
    eos_token: String,

    /// PAD token string used to fill binpack block tails
    #[arg(long, default_value = "<|pad|>")]
    pad_token: String,

    /// Batch size of raw JSON lines per parallel rayon encode wave
    #[arg(long, default_value_t = 2048)]
    batch_lines: usize,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum DocRow {
    Structured { prompt: String, answer: String },
    Text { text: String },
}

#[derive(Deserialize)]
struct PairedRow {
    #[allow(dead_code)]
    pair_id: Option<String>,
    a: DocRow,
    b: DocRow,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
struct ShardInfo {
    file: String,
    tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    role_file: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    edit_file: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
struct PackManifest {
    domain: String,
    dtype: String,
    vocab_size: usize,
    eos_id: u16,
    total_tokens: usize,
    total_docs: usize,
    shards: Vec<ShardInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pack_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    block_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    block_stride: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pad_id: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    has_roles: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    has_edits: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_blocks: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dropped_too_long: Option<usize>,
}

fn is_false(v: &bool) -> bool {
    !*v
}

#[derive(Serialize, Deserialize, Debug, Clone)]
struct PairedManifest {
    domain: String,
    pack_mode: String,
    block_size: usize,
    block_stride: usize,
    eos_id: u16,
    pad_id: u16,
    has_roles: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    has_edits: bool,
    total_pairs: usize,
    total_blocks: usize,
    dropped_too_long: usize,
    twin_a: String,
    twin_b: String,
}

struct EncodedDoc {
    tokens: Vec<u16>,
    roles: Vec<u8>,
    edits: Vec<u8>,
}

/// Compute document-local, token-aligned prompt edit masks for a counterfactual twin pair.
///
/// Marks unmatched prompt tokens (via prefix/suffix trimming + exact LCS) strictly when the pair's
/// answer tokens differ (`aa != ab`, both non-empty). Answer and EOS tokens are never marked.
fn compute_pair_prompt_edits(da: &EncodedDoc, db: &EncodedDoc) -> (Vec<u8>, Vec<u8>) {
    let mut edits_a = vec![0u8; da.tokens.len()];
    let mut edits_b = vec![0u8; db.tokens.len()];
    if da.roles.len() != da.tokens.len() || db.roles.len() != db.tokens.len() {
        return (edits_a, edits_b);
    }

    let ans_a: Vec<u16> = da
        .tokens
        .iter()
        .zip(da.roles.iter())
        .filter_map(|(&t, &r)| (r == ROLE_ANSWER).then_some(t))
        .collect();
    let ans_b: Vec<u16> = db
        .tokens
        .iter()
        .zip(db.roles.iter())
        .filter_map(|(&t, &r)| (r == ROLE_ANSWER).then_some(t))
        .collect();
    if ans_a.is_empty() || ans_b.is_empty() || ans_a == ans_b {
        return (edits_a, edits_b);
    }

    let pa_idx: Vec<usize> = da
        .roles
        .iter()
        .enumerate()
        .filter_map(|(i, &r)| (r == ROLE_PROMPT).then_some(i))
        .collect();
    let pb_idx: Vec<usize> = db
        .roles
        .iter()
        .enumerate()
        .filter_map(|(j, &r)| (r == ROLE_PROMPT).then_some(j))
        .collect();
    let pa: Vec<u16> = pa_idx.iter().map(|&i| da.tokens[i]).collect();
    let pb: Vec<u16> = pb_idx.iter().map(|&j| db.tokens[j]).collect();

    let mut prefix = 0usize;
    while prefix < pa.len() && prefix < pb.len() && pa[prefix] == pb[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < pa.len() - prefix
        && suffix < pb.len() - prefix
        && pa[pa.len() - 1 - suffix] == pb[pb.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let mid_a = &pa[prefix..pa.len() - suffix];
    let mid_b = &pb[prefix..pb.len() - suffix];
    let ma = mid_a.len();
    let mb = mid_b.len();
    if ma == 0 && mb == 0 {
        return (edits_a, edits_b);
    }
    if ma == 0 {
        for j in 0..mb {
            edits_b[pb_idx[prefix + j]] = 1;
        }
        return (edits_a, edits_b);
    }
    if mb == 0 {
        for i in 0..ma {
            edits_a[pa_idx[prefix + i]] = 1;
        }
        return (edits_a, edits_b);
    }

    if ma.saturating_mul(mb) <= 4_194_304 {
        let cols = mb + 1;
        let mut dp = vec![0u16; (ma + 1) * cols];
        for i in (0..ma).rev() {
            let row_cur = i * cols;
            let row_nxt = (i + 1) * cols;
            let ta = mid_a[i];
            for j in (0..mb).rev() {
                dp[row_cur + j] = if ta == mid_b[j] {
                    dp[row_nxt + j + 1] + 1
                } else {
                    dp[row_nxt + j].max(dp[row_cur + j + 1])
                };
            }
        }
        let mut matched_a = vec![false; ma];
        let mut matched_b = vec![false; mb];
        let (mut i, mut j) = (0usize, 0usize);
        while i < ma && j < mb {
            if mid_a[i] == mid_b[j] {
                matched_a[i] = true;
                matched_b[j] = true;
                i += 1;
                j += 1;
            } else if dp[(i + 1) * cols + j] >= dp[i * cols + j + 1] {
                i += 1;
            } else {
                j += 1;
            }
        }
        for i in 0..ma {
            if !matched_a[i] {
                edits_a[pa_idx[prefix + i]] = 1;
            }
        }
        for j in 0..mb {
            if !matched_b[j] {
                edits_b[pb_idx[prefix + j]] = 1;
            }
        }
    } else {
        for i in 0..ma {
            edits_a[pa_idx[prefix + i]] = 1;
        }
        for j in 0..mb {
            edits_b[pb_idx[prefix + j]] = 1;
        }
    }
    (edits_a, edits_b)
}

fn encode_doc_row(tokenizer: &Tokenizer, row: &DocRow, eos_id: u16, emit_roles: bool) -> Option<EncodedDoc> {
    match row {
        DocRow::Text { text } => {
            if text.is_empty() {
                return None;
            }
            let enc = tokenizer.encode(text.as_str(), false).ok()?;
            let ids = enc.get_ids();
            let mut tokens = Vec::with_capacity(ids.len() + 1);
            for &id in ids {
                tokens.push(id as u16);
            }
            tokens.push(eos_id);
            let roles = if emit_roles {
                vec![ROLE_PROMPT; tokens.len()]
            } else {
                Vec::new()
            };
            Some(EncodedDoc {
                tokens,
                roles,
                edits: Vec::new(),
            })
        }
        DocRow::Structured { prompt, answer } => {
            if prompt.is_empty() || answer.is_empty() {
                return None;
            }
            let mut full = String::with_capacity(prompt.len() + answer.len());
            full.push_str(prompt);
            full.push_str(answer);
            let enc = tokenizer.encode(full.as_str(), false).ok()?;
            let ids = enc.get_ids();
            let offsets = enc.get_offsets();
            let prompt_bytes = prompt.len();

            let mut tokens = Vec::with_capacity(ids.len() + 1);
            let mut roles = if emit_roles {
                Vec::with_capacity(ids.len() + 1)
            } else {
                Vec::new()
            };

            for (i, &id) in ids.iter().enumerate() {
                tokens.push(id as u16);
                if emit_roles {
                    let (_start, end) = offsets[i];
                    if end <= prompt_bytes {
                        roles.push(ROLE_PROMPT);
                    } else {
                        roles.push(ROLE_ANSWER);
                    }
                }
            }
            tokens.push(eos_id);
            if emit_roles {
                roles.push(ROLE_EOS);
            }
            Some(EncodedDoc {
                tokens,
                roles,
                edits: Vec::new(),
            })
        }
    }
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
    emit_roles: bool,
    emit_edits: bool,
    shard_idx: usize,
    cur_tokens: usize,
    writer: Option<BufWriter<File>>,
    role_writer: Option<BufWriter<File>>,
    edit_writer: Option<BufWriter<File>>,
    shards: Vec<ShardInfo>,
    total_tokens: usize,
}

impl ShardWriter {
    fn new(
        out_dir: PathBuf,
        domain: String,
        shard_tokens: usize,
        emit_roles: bool,
        emit_edits: bool,
    ) -> Self {
        Self {
            out_dir,
            domain,
            shard_tokens: shard_tokens.max(1),
            emit_roles,
            emit_edits,
            shard_idx: 0,
            cur_tokens: 0,
            writer: None,
            role_writer: None,
            edit_writer: None,
            shards: Vec::new(),
            total_tokens: 0,
        }
    }

    fn open_next(&mut self) -> std::io::Result<()> {
        let name = format!("{}_{:04}.bin", self.domain, self.shard_idx);
        let path = self.out_dir.join(&name);
        self.writer = Some(BufWriter::with_capacity(4 << 20, File::create(path)?));
        if self.emit_roles {
            let rname = format!("{}_{:04}.role.bin", self.domain, self.shard_idx);
            let rpath = self.out_dir.join(&rname);
            self.role_writer = Some(BufWriter::with_capacity(2 << 20, File::create(rpath)?));
        }
        if self.emit_edits {
            let ename = format!("{}_{:04}.edit.bin", self.domain, self.shard_idx);
            let epath = self.out_dir.join(&ename);
            self.edit_writer = Some(BufWriter::with_capacity(2 << 20, File::create(epath)?));
        }
        self.cur_tokens = 0;
        Ok(())
    }

    fn flush_current(&mut self) -> std::io::Result<()> {
        if let Some(mut w) = self.writer.take() {
            w.flush()?;
            let role_file = if let Some(mut rw) = self.role_writer.take() {
                rw.flush()?;
                Some(format!("{}_{:04}.role.bin", self.domain, self.shard_idx))
            } else {
                None
            };
            let edit_file = if let Some(mut ew) = self.edit_writer.take() {
                ew.flush()?;
                Some(format!("{}_{:04}.edit.bin", self.domain, self.shard_idx))
            } else {
                None
            };
            if self.cur_tokens > 0 {
                let name = format!("{}_{:04}.bin", self.domain, self.shard_idx);
                self.shards.push(ShardInfo {
                    file: name,
                    tokens: self.cur_tokens,
                    role_file,
                    edit_file,
                });
                self.shard_idx += 1;
                self.cur_tokens = 0;
            }
        }
        Ok(())
    }

    fn write_tokens(
        &mut self,
        toks: &[u16],
        roles: Option<&[u8]>,
        max_tokens: usize,
    ) -> std::io::Result<bool> {
        if self.emit_roles {
            let r = roles.expect("emit_roles=true requires roles slice");
            assert_eq!(toks.len(), r.len(), "tokens/roles length mismatch");
        }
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
            if self.emit_roles {
                let rslice = &roles.unwrap()[offset..offset + take];
                self.role_writer.as_mut().unwrap().write_all(rslice)?;
            }
            self.cur_tokens += take;
            self.total_tokens += take;
            offset += take;

            if self.cur_tokens >= self.shard_tokens {
                self.flush_current()?;
            }
        }
        Ok(max_tokens > 0 && self.total_tokens >= max_tokens)
    }

    /// Write an indivisible whole binpack block of exact length `block_stride`.
    fn write_block(
        &mut self,
        block_toks: &[u16],
        block_roles: Option<&[u8]>,
        block_edits: Option<&[u8]>,
    ) -> std::io::Result<()> {
        if self.writer.is_some() && self.cur_tokens + block_toks.len() > self.shard_tokens {
            self.flush_current()?;
        }
        if self.writer.is_none() {
            self.open_next()?;
        }
        let mut bytes = Vec::with_capacity(block_toks.len() * 2);
        for &id in block_toks {
            bytes.extend_from_slice(&id.to_le_bytes());
        }
        self.writer.as_mut().unwrap().write_all(&bytes)?;
        if self.emit_roles {
            let r = block_roles.expect("emit_roles=true requires block_roles");
            assert_eq!(block_toks.len(), r.len());
            self.role_writer.as_mut().unwrap().write_all(r)?;
        }
        if self.emit_edits {
            let e = block_edits.expect("emit_edits=true requires block_edits");
            assert_eq!(block_toks.len(), e.len());
            self.edit_writer.as_mut().unwrap().write_all(e)?;
        }
        self.cur_tokens += block_toks.len();
        self.total_tokens += block_toks.len();
        if self.cur_tokens >= self.shard_tokens {
            self.flush_current()?;
        }
        Ok(())
    }
}

struct BinpackBuffer {
    block_stride: usize,
    pad_id: u16,
    emit_roles: bool,
    emit_edits: bool,
    toks: Vec<u16>,
    roles: Vec<u8>,
    edits: Vec<u8>,
    blocks_flushed: usize,
}

impl BinpackBuffer {
    fn new(block_stride: usize, pad_id: u16, emit_roles: bool, emit_edits: bool) -> Self {
        Self {
            block_stride,
            pad_id,
            emit_roles,
            emit_edits,
            toks: Vec::with_capacity(block_stride),
            roles: if emit_roles {
                Vec::with_capacity(block_stride)
            } else {
                Vec::new()
            },
            edits: if emit_edits {
                Vec::with_capacity(block_stride)
            } else {
                Vec::new()
            },
            blocks_flushed: 0,
        }
    }

    fn is_empty(&self) -> bool {
        self.toks.is_empty()
    }

    fn fits(&self, doc_len: usize) -> bool {
        self.toks.len() + doc_len <= self.block_stride
    }

    fn push_doc(&mut self, doc: &EncodedDoc) {
        self.toks.extend_from_slice(&doc.tokens);
        if self.emit_roles {
            self.roles.extend_from_slice(&doc.roles);
        }
        if self.emit_edits {
            assert_eq!(doc.edits.len(), doc.tokens.len());
            self.edits.extend_from_slice(&doc.edits);
        }
    }

    fn flush_padded(&mut self, sw: &mut ShardWriter) -> std::io::Result<()> {
        if self.toks.is_empty() {
            return Ok(());
        }
        let pad_count = self.block_stride - self.toks.len();
        if pad_count > 0 {
            self.toks.resize(self.block_stride, self.pad_id);
            if self.emit_roles {
                self.roles.resize(self.block_stride, ROLE_PAD);
            }
            if self.emit_edits {
                self.edits.resize(self.block_stride, 0);
            }
        }
        sw.write_block(
            &self.toks,
            if self.emit_roles {
                Some(&self.roles)
            } else {
                None
            },
            if self.emit_edits {
                Some(&self.edits)
            } else {
                None
            },
        )?;
        self.toks.clear();
        self.roles.clear();
        self.edits.clear();
        self.blocks_flushed += 1;
        Ok(())
    }
}

fn run_pack(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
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
    let pad_id = if args.pack_mode == PackMode::Binpack || args.paired_mode {
        Some(
            tokenizer
                .token_to_id(&args.pad_token)
                .ok_or_else(|| format!("PAD token {} not found in tokenizer", args.pad_token))?
                as u16,
        )
    } else {
        None
    };

    let files = collect_input_files(&args.inputs)?;
    if files.is_empty() {
        return Err("No .jsonl or .jsonl.zst input files found".into());
    }

    if args.paired_mode {
        return run_paired_binpack(args, &tokenizer, &files, vocab_size, eos_id, pad_id.unwrap());
    }

    fs::create_dir_all(&args.out_dir)?;
    let block_stride = args.block_size + 1;
    let effective_shard_tokens = if args.pack_mode == PackMode::Binpack {
        (args.shard_tokens / block_stride).max(1) * block_stride
    } else {
        args.shard_tokens
    };

    eprintln!(
        "[hula-pack] domain={} mode={:?} files={} vocab={} eos_id={} emit_roles={} max_tokens={}",
        args.domain,
        args.pack_mode,
        files.len(),
        vocab_size,
        eos_id,
        args.emit_roles,
        args.max_tokens
    );

    let mut sw = ShardWriter::new(
        args.out_dir.clone(),
        args.domain.clone(),
        effective_shard_tokens,
        args.emit_roles,
        false,
    );
    let mut bp = if args.pack_mode == PackMode::Binpack {
        Some(BinpackBuffer::new(
            block_stride,
            pad_id.unwrap(),
            args.emit_roles,
            false,
        ))
    } else {
        None
    };

    let mut total_docs = 0usize;
    let mut dropped_too_long = 0usize;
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

            let encoded: Vec<EncodedDoc> = batch
                .par_iter()
                .filter_map(|raw| {
                    let row: DocRow = serde_json::from_str(raw).ok()?;
                    encode_doc_row(&tokenizer, &row, eos_id, args.emit_roles)
                })
                .collect();

            for doc in &encoded {
                match args.pack_mode {
                    PackMode::Stream => {
                        total_docs += 1;
                        let r_opt = if args.emit_roles {
                            Some(doc.roles.as_slice())
                        } else {
                            None
                        };
                        if sw.write_tokens(&doc.tokens, r_opt, args.max_tokens)? {
                            hit_limit = true;
                            break;
                        }
                    }
                    PackMode::Binpack => {
                        let buf = bp.as_mut().unwrap();
                        if doc.tokens.len() > block_stride {
                            dropped_too_long += 1;
                            continue;
                        }
                        if !buf.is_empty() && !buf.fits(doc.tokens.len()) {
                            buf.flush_padded(&mut sw)?;
                            if args.max_tokens > 0 && sw.total_tokens >= args.max_tokens {
                                hit_limit = true;
                                break;
                            }
                        }
                        buf.push_doc(doc);
                        total_docs += 1;
                    }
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
            "[hula-pack] Processed {:?} -> total_tokens={:.2}M docs={} dropped_too_long={}",
            file.file_name().unwrap(),
            sw.total_tokens as f64 / 1e6,
            total_docs,
            dropped_too_long
        );
    }

    if let Some(ref mut buf) = bp {
        if !hit_limit {
            buf.flush_padded(&mut sw)?;
        }
    }
    sw.flush_current()?;

    let is_binpack = args.pack_mode == PackMode::Binpack;
    let manifest = PackManifest {
        domain: args.domain.clone(),
        dtype: "uint16".to_string(),
        vocab_size,
        eos_id,
        total_tokens: sw.total_tokens,
        total_docs,
        shards: sw.shards,
        pack_mode: if is_binpack {
            Some("binpack".to_string())
        } else {
            None
        },
        block_size: if is_binpack {
            Some(args.block_size)
        } else {
            None
        },
        block_stride: if is_binpack {
            Some(block_stride)
        } else {
            None
        },
        pad_id: if is_binpack { pad_id } else { None },
        has_roles: if args.emit_roles { Some(true) } else { None },
        has_edits: None,
        total_blocks: bp.as_ref().map(|b| b.blocks_flushed),
        dropped_too_long: if is_binpack {
            Some(dropped_too_long)
        } else {
            None
        },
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

fn run_paired_binpack(
    args: &Args,
    tokenizer: &Tokenizer,
    files: &[PathBuf],
    vocab_size: usize,
    eos_id: u16,
    pad_id: u16,
) -> Result<(), Box<dyn std::error::Error>> {
    let block_stride = args.block_size + 1;
    let effective_shard_tokens = (args.shard_tokens / block_stride).max(1) * block_stride;

    let dir_a = args.out_dir.join("twin_a");
    let dir_b = args.out_dir.join("twin_b");
    fs::create_dir_all(&dir_a)?;
    fs::create_dir_all(&dir_b)?;

    let emit_edits = args.emit_roles;
    let mut sw_a = ShardWriter::new(
        dir_a.clone(),
        format!("{}_a", args.domain),
        effective_shard_tokens,
        args.emit_roles,
        emit_edits,
    );
    let mut sw_b = ShardWriter::new(
        dir_b.clone(),
        format!("{}_b", args.domain),
        effective_shard_tokens,
        args.emit_roles,
        emit_edits,
    );
    let mut buf_a = BinpackBuffer::new(block_stride, pad_id, args.emit_roles, emit_edits);
    let mut buf_b = BinpackBuffer::new(block_stride, pad_id, args.emit_roles, emit_edits);

    let mut total_pairs = 0usize;
    let mut dropped_too_long = 0usize;
    let mut hit_limit = false;

    for file in files {
        if hit_limit {
            break;
        }
        let mut reader = open_line_reader(file)?;
        let mut batch: Vec<String> = Vec::with_capacity(args.batch_lines);
        let mut line = String::new();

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

            let encoded: Vec<(EncodedDoc, EncodedDoc)> = batch
                .par_iter()
                .filter_map(|raw| {
                    let row: PairedRow = serde_json::from_str(raw).ok()?;
                    let mut da = encode_doc_row(tokenizer, &row.a, eos_id, args.emit_roles)?;
                    let mut db = encode_doc_row(tokenizer, &row.b, eos_id, args.emit_roles)?;
                    if emit_edits {
                        let (ea, eb) = compute_pair_prompt_edits(&da, &db);
                        da.edits = ea;
                        db.edits = eb;
                    }
                    Some((da, db))
                })
                .collect();

            for (da, db) in &encoded {
                if da.tokens.len() > block_stride || db.tokens.len() > block_stride {
                    dropped_too_long += 1;
                    continue;
                }
                if !buf_a.is_empty() && (!buf_a.fits(da.tokens.len()) || !buf_b.fits(db.tokens.len()))
                {
                    buf_a.flush_padded(&mut sw_a)?;
                    buf_b.flush_padded(&mut sw_b)?;
                    if args.max_tokens > 0 && sw_a.total_tokens >= args.max_tokens {
                        hit_limit = true;
                        break;
                    }
                }
                buf_a.push_doc(da);
                buf_b.push_doc(db);
                total_pairs += 1;
            }
            if hit_limit {
                break;
            }
        }
    }

    if !hit_limit && !buf_a.is_empty() {
        buf_a.flush_padded(&mut sw_a)?;
        buf_b.flush_padded(&mut sw_b)?;
    }
    sw_a.flush_current()?;
    sw_b.flush_current()?;

    assert_eq!(
        buf_a.blocks_flushed, buf_b.blocks_flushed,
        "lockstep twin block count diverged"
    );
    assert_eq!(
        sw_a.total_tokens, sw_b.total_tokens,
        "lockstep twin token count diverged"
    );

    let make_twin_manifest = |suffix: &str, sw: &ShardWriter, blocks: usize| PackManifest {
        domain: format!("{}_{}", args.domain, suffix),
        dtype: "uint16".to_string(),
        vocab_size,
        eos_id,
        total_tokens: sw.total_tokens,
        total_docs: total_pairs,
        shards: sw.shards.clone(),
        pack_mode: Some("binpack".to_string()),
        block_size: Some(args.block_size),
        block_stride: Some(block_stride),
        pad_id: Some(pad_id),
        has_roles: if args.emit_roles { Some(true) } else { None },
        has_edits: if emit_edits { Some(true) } else { None },
        total_blocks: Some(blocks),
        dropped_too_long: Some(dropped_too_long),
    };

    let man_a = make_twin_manifest("a", &sw_a, buf_a.blocks_flushed);
    let man_b = make_twin_manifest("b", &sw_b, buf_b.blocks_flushed);
    serde_json::to_writer_pretty(File::create(dir_a.join("manifest.json"))?, &man_a)?;
    serde_json::to_writer_pretty(File::create(dir_b.join("manifest.json"))?, &man_b)?;

    let paired_manifest = PairedManifest {
        domain: args.domain.clone(),
        pack_mode: "binpack".to_string(),
        block_size: args.block_size,
        block_stride,
        eos_id,
        pad_id,
        has_roles: args.emit_roles,
        has_edits: emit_edits,
        total_pairs,
        total_blocks: buf_a.blocks_flushed,
        dropped_too_long,
        twin_a: "twin_a".to_string(),
        twin_b: "twin_b".to_string(),
    };
    serde_json::to_writer_pretty(
        File::create(args.out_dir.join("paired_manifest.json"))?,
        &paired_manifest,
    )?;

    eprintln!(
        "[hula-pack] Paired binpack done! pairs={} blocks={} tokens_per_twin={:.2}M dropped={}",
        total_pairs,
        buf_a.blocks_flushed,
        sw_a.total_tokens as f64 / 1e6,
        dropped_too_long
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    run_pack(&args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;
    use tokenizers::AddedToken;

    fn make_test_tokenizer(tmp: &Path) -> PathBuf {
        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (i, tok) in [
            "<|pad|>", "<|eos|>", "Max", "is", "hot", "not", "Answer:", "True", "False", "a", "b",
            "c", "d", "e", "f", "g", "h",
        ]
        .iter()
        .enumerate()
        {
            vocab.insert((*tok).to_string(), i as u32);
        }
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<|pad|>".to_string())
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(WhitespaceSplit {}));
        tok.add_special_tokens(&[
            AddedToken::from("<|pad|>", true),
            AddedToken::from("<|eos|>", true),
        ]);
        let path = tmp.join("tok.json");
        tok.save(&path, false).unwrap();
        path
    }

    fn read_u16_file(path: &Path) -> Vec<u16> {
        let bytes = fs::read(path).unwrap();
        bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    #[test]
    fn test_binpack_four_roles_and_no_split_docs() {
        let tmp = std::env::temp_dir().join(format!(
            "hula_pack_test_binpack_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let tok_path = make_test_tokenizer(&tmp);
        let input_path = tmp.join("in.jsonl");
        // Each doc: "Max is hot Answer:" (4 toks) + " True" (1 tok) + <|eos|> (1 tok) = 6 toks
        // With block_size=12 -> block_stride=13 -> exactly 2 docs (12 toks) + 1 pad = 13 per block!
        let mut f = File::create(&input_path).unwrap();
        for i in 0..5 {
            let ans = if i % 2 == 0 { " True" } else { " False" };
            writeln!(
                f,
                r#"{{"prompt":"Max is hot Answer:","answer":"{}"}}"#,
                ans
            )
            .unwrap();
        }
        // Also add one too-long doc (15 toks > 13) to verify dropped_too_long
        writeln!(
            f,
            r#"{{"prompt":"a b c d e f g h a b c d e","answer":" True"}}"#
        )
        .unwrap();

        let out_dir = tmp.join("out");
        let args = Args {
            tokenizer: tok_path,
            inputs: vec![input_path],
            out_dir: out_dir.clone(),
            domain: "prontoqa".to_string(),
            pack_mode: PackMode::Binpack,
            block_size: 12,
            emit_roles: true,
            paired_mode: false,
            shard_tokens: 1000,
            max_tokens: 0,
            max_tokens_per_file: 0,
            eos_token: "<|eos|>".to_string(),
            pad_token: "<|pad|>".to_string(),
            batch_lines: 64,
        };
        run_pack(&args).unwrap();

        let man: PackManifest =
            serde_json::from_str(&fs::read_to_string(out_dir.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(man.total_docs, 5);
        assert_eq!(man.dropped_too_long, Some(1));
        assert_eq!(man.block_stride, Some(13));
        assert_eq!(man.total_blocks, Some(3)); // 2 + 2 + 1 docs across 3 blocks
        assert_eq!(man.total_tokens, 39);
        assert_eq!(man.has_roles, Some(true));

        let toks = read_u16_file(&out_dir.join(&man.shards[0].file));
        let roles = fs::read(out_dir.join(man.shards[0].role_file.as_ref().unwrap())).unwrap();
        assert_eq!(toks.len(), 39);
        assert_eq!(roles.len(), 39);

        // Verify block 0 exact layout: [1,1,1,1,2,3, 1,1,1,1,2,3, 0]
        assert_eq!(
            &roles[0..13],
            &[
                ROLE_PROMPT,
                ROLE_PROMPT,
                ROLE_PROMPT,
                ROLE_PROMPT,
                ROLE_ANSWER,
                ROLE_EOS,
                ROLE_PROMPT,
                ROLE_PROMPT,
                ROLE_PROMPT,
                ROLE_PROMPT,
                ROLE_ANSWER,
                ROLE_EOS,
                ROLE_PAD
            ]
        );
        // Verify trailing pad token matches pad_id=0
        assert_eq!(toks[12], 0);
        // Verify block 2 has 1 doc + 7 pads
        assert_eq!(&roles[26..32], &[1, 1, 1, 1, 2, 3]);
        assert!(roles[32..39].iter().all(|&r| r == ROLE_PAD));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_lockstep_paired_binpack() {
        let tmp = std::env::temp_dir().join(format!(
            "hula_pack_test_paired_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let tok_path = make_test_tokenizer(&tmp);
        let input_path = tmp.join("pairs.jsonl");
        let mut f = File::create(&input_path).unwrap();
        // Twin B has 1 extra word ("not"), so Twin A = 6 toks, Twin B = 7 toks
        // With block_size=13 -> block_stride=14: 2 pairs fit in A (12<=14) AND B (14<=14)!
        // 3rd pair forces BOTH to flush simultaneously!
        for i in 0..5 {
            writeln!(
                f,
                r#"{{"pair_id":"p{}","a":{{"prompt":"Max is hot Answer:","answer":" True"}},"b":{{"prompt":"Max is not hot Answer:","answer":" False"}}}}"#,
                i
            )
            .unwrap();
        }

        let out_dir = tmp.join("out_paired");
        let args = Args {
            tokenizer: tok_path,
            inputs: vec![input_path],
            out_dir: out_dir.clone(),
            domain: "prontoqa".to_string(),
            pack_mode: PackMode::Binpack,
            block_size: 13,
            emit_roles: true,
            paired_mode: true,
            shard_tokens: 1000,
            max_tokens: 0,
            max_tokens_per_file: 0,
            eos_token: "<|eos|>".to_string(),
            pad_token: "<|pad|>".to_string(),
            batch_lines: 64,
        };
        run_pack(&args).unwrap();

        let pm: PairedManifest = serde_json::from_str(
            &fs::read_to_string(out_dir.join("paired_manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(pm.total_pairs, 5);
        assert_eq!(pm.total_blocks, 3);
        assert_eq!(pm.block_stride, 14);

        let ma: PackManifest = serde_json::from_str(
            &fs::read_to_string(out_dir.join("twin_a/manifest.json")).unwrap(),
        )
        .unwrap();
        let mb: PackManifest = serde_json::from_str(
            &fs::read_to_string(out_dir.join("twin_b/manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(ma.total_blocks, mb.total_blocks);
        assert_eq!(ma.total_tokens, mb.total_tokens);
        assert_eq!(ma.total_tokens, 42);

        // Verify block 0 of twin_a has 2 EOS tokens and block 0 of twin_b has 2 EOS tokens
        let roles_a = fs::read(out_dir.join("twin_a").join(ma.shards[0].role_file.as_ref().unwrap())).unwrap();
        let roles_b = fs::read(out_dir.join("twin_b").join(mb.shards[0].role_file.as_ref().unwrap())).unwrap();
        assert_eq!(roles_a[0..14].iter().filter(|&&r| r == ROLE_EOS).count(), 2);
        assert_eq!(roles_b[0..14].iter().filter(|&&r| r == ROLE_EOS).count(), 2);
        assert_eq!(roles_a[28..42].iter().filter(|&&r| r == ROLE_EOS).count(), 1);
        assert_eq!(roles_b[28..42].iter().filter(|&&r| r == ROLE_EOS).count(), 1);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_legacy_stream_mode_unchanged() {
        let tmp = std::env::temp_dir().join(format!(
            "hula_pack_test_stream_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let tok_path = make_test_tokenizer(&tmp);
        let input_path = tmp.join("stream.jsonl");
        let mut f = File::create(&input_path).unwrap();
        writeln!(f, r#"{{"text":"Max is hot"}}"#).unwrap();
        writeln!(f, r#"{{"text":"Max is not hot"}}"#).unwrap();

        let out_dir = tmp.join("out_stream");
        let args = Args {
            tokenizer: tok_path,
            inputs: vec![input_path],
            out_dir: out_dir.clone(),
            domain: "prose".to_string(),
            pack_mode: PackMode::Stream,
            block_size: 2048,
            emit_roles: false,
            paired_mode: false,
            shard_tokens: 1000,
            max_tokens: 0,
            max_tokens_per_file: 0,
            eos_token: "<|eos|>".to_string(),
            pad_token: "<|pad|>".to_string(),
            batch_lines: 64,
        };
        run_pack(&args).unwrap();

        let raw_man = fs::read_to_string(out_dir.join("manifest.json")).unwrap();
        assert!(!raw_man.contains("pack_mode"));
        assert!(!raw_man.contains("has_roles"));
        let man: PackManifest = serde_json::from_str(&raw_man).unwrap();
        assert_eq!(man.total_docs, 2);
        assert_eq!(man.total_tokens, 9); // (3+1) + (4+1)

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_paired_edit_spans_aligned_per_doc_and_moved_not() {
        let tmp = std::env::temp_dir().join(format!(
            "hula_pack_test_edits_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let tok_path = make_test_tokenizer(&tmp);
        let tok = Tokenizer::from_file(&tok_path).unwrap();
        let not_id = tok.token_to_id("not").unwrap() as u16;
        let a_id = tok.token_to_id("a").unwrap() as u16;
        let b_id = tok.token_to_id("b").unwrap() as u16;
        let c_id = tok.token_to_id("c").unwrap() as u16;
        let d_id = tok.token_to_id("d").unwrap() as u16;

        let input_path = tmp.join("pairs_edits.jsonl");
        let mut f = File::create(&input_path).unwrap();
        // Pair 0: moved "not" across unchanged tokens "a b c d"; different lengths in pair 1 follow!
        // Twin A prompt: "Max is a b c d not hot Answer:" (9 toks), answer: " True" (1 tok) + EOS = 11
        // Twin B prompt: "Max is not a b c d hot Answer:" (9 toks), answer: " False" (1 tok) + EOS = 11
        writeln!(
            f,
            r#"{{"pair_id":"p0","a":{{"prompt":"Max is a b c d not hot Answer:","answer":" True"}},"b":{{"prompt":"Max is not a b c d hot Answer:","answer":" False"}}}}"#
        )
        .unwrap();
        // Pair 1: unequal token lengths ("a" vs "b c") AND edited final prompt token ("d" vs "e") in same block!
        // Twin A prompt: "Max a Answer:" (3 toks -> final prompt tok is "Answer:" unchanged; let's edit final prompt token!)
        // Twin A: prompt="a b c" (3) answer=" True" (1) + EOS = 5
        // Twin B: prompt="a b d e" (4) answer=" False" (1) + EOS = 6
        writeln!(
            f,
            r#"{{"pair_id":"p1","a":{{"prompt":"a b c","answer":" True"}},"b":{{"prompt":"a b d e","answer":" False"}}}}"#
        )
        .unwrap();
        // Pair 2: unflipped answer (" True" vs " True") -> zero edits marked!
        writeln!(
            f,
            r#"{{"pair_id":"p2","a":{{"prompt":"a b c","answer":" True"}},"b":{{"prompt":"a b d","answer":" True"}}}}"#
        )
        .unwrap();

        let out_dir = tmp.join("out_edits");
        let args = Args {
            tokenizer: tok_path,
            inputs: vec![input_path],
            out_dir: out_dir.clone(),
            domain: "twins".to_string(),
            pack_mode: PackMode::Binpack,
            block_size: 31, // block_stride=32 fits all 3 pairs in 1 block (11+5+5=21 vs 11+6+5=22)
            emit_roles: true,
            paired_mode: true,
            shard_tokens: 1000,
            max_tokens: 0,
            max_tokens_per_file: 0,
            eos_token: "<|eos|>".to_string(),
            pad_token: "<|pad|>".to_string(),
            batch_lines: 64,
        };
        run_pack(&args).unwrap();

        let pm: PairedManifest = serde_json::from_str(
            &fs::read_to_string(out_dir.join("paired_manifest.json")).unwrap(),
        )
        .unwrap();
        assert!(pm.has_edits);

        let ma: PackManifest = serde_json::from_str(
            &fs::read_to_string(out_dir.join("twin_a/manifest.json")).unwrap(),
        )
        .unwrap();
        let mb: PackManifest = serde_json::from_str(
            &fs::read_to_string(out_dir.join("twin_b/manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(ma.has_edits, Some(true));
        assert_eq!(mb.has_edits, Some(true));

        let toks_a = read_u16_file(&out_dir.join("twin_a").join(&ma.shards[0].file));
        let toks_b = read_u16_file(&out_dir.join("twin_b").join(&mb.shards[0].file));
        let edits_a = fs::read(out_dir.join("twin_a").join(ma.shards[0].edit_file.as_ref().unwrap())).unwrap();
        let edits_b = fs::read(out_dir.join("twin_b").join(mb.shards[0].edit_file.as_ref().unwrap())).unwrap();
        let roles_a = fs::read(out_dir.join("twin_a").join(ma.shards[0].role_file.as_ref().unwrap())).unwrap();
        let roles_b = fs::read(out_dir.join("twin_b").join(mb.shards[0].role_file.as_ref().unwrap())).unwrap();

        // Only prompt tokens may ever be marked edited
        for i in 0..edits_a.len() {
            if edits_a[i] != 0 {
                assert_eq!(roles_a[i], ROLE_PROMPT);
            }
            if edits_b[i] != 0 {
                assert_eq!(roles_b[i], ROLE_PROMPT);
            }
        }

        // Pair 0 (indices 0..11): ONLY the moved "not" token is marked on each side!
        let p0_ed_a: Vec<u16> = (0..11).filter(|&i| edits_a[i] == 1).map(|i| toks_a[i]).collect();
        let p0_ed_b: Vec<u16> = (0..11).filter(|&i| edits_b[i] == 1).map(|i| toks_b[i]).collect();
        assert_eq!(p0_ed_a, vec![not_id]);
        assert_eq!(p0_ed_b, vec![not_id]);

        // Pair 1: Twin A [11..16] has ONLY final prompt token "c" marked; Twin B [11..17] has "d", "e" marked!
        let e_id = tok.token_to_id("e").unwrap() as u16;
        let p1_ed_a: Vec<u16> = (11..16).filter(|&i| edits_a[i] == 1).map(|i| toks_a[i]).collect();
        let p1_ed_b: Vec<u16> = (11..17).filter(|&i| edits_b[i] == 1).map(|i| toks_b[i]).collect();
        assert_eq!(p1_ed_a, vec![c_id]);
        assert_eq!(p1_ed_b, vec![d_id, e_id]);
        assert_ne!(a_id, b_id);

        // Pair 2 (unflipped answer): Twin A [16..21] and Twin B [17..22] have ZERO edits marked!
        assert!(edits_a[16..].iter().all(|&e| e == 0));
        assert!(edits_b[17..].iter().all(|&e| e == 0));

        let _ = fs::remove_dir_all(&tmp);
    }
}
