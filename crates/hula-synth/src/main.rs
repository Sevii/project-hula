use clap::Parser;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

/// Deterministic synthetic arithmetic & state-tracking generator for Loop30.
/// Generates strictly disjoint val_id, val_ood, flagship 2D pointer-chasing grid,
/// and sharded .jsonl.zst training data with zero prompt leakage.
#[derive(Parser, Debug)]
#[command(name = "hula-synth")]
struct Args {
    /// Output directory for generated synth datasets
    #[arg(long)]
    out_dir: PathBuf,

    /// Approximate total uncompressed training bytes to generate (e.g. 800_000_000 for ~250M tokens)
    #[arg(long, default_value_t = 700_000_000)]
    train_bytes: usize,

    /// Uncompressed bytes per training shard
    #[arg(long, default_value_t = 100_000_000)]
    shard_bytes: usize,

    /// Number of eval examples per task family in val_id and val_ood
    #[arg(long, default_value_t = 600)]
    eval_per_task: usize,

    /// Number of examples per (length, hops) cell in the flagship 2D pointer-chasing grid
    #[arg(long, default_value_t = 150)]
    grid_per_cell: usize,

    /// Base random seed
    #[arg(long, default_value_t = 20261222)]
    seed: u64,
}

#[derive(Serialize)]
struct EvalRecord {
    prompt: String,
    answer: String,
    text: String,
    task: String,
    split: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    target_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hops: Option<usize>,
}

#[derive(Serialize)]
struct TrainRecord<'a> {
    text: &'a str,
    meta: TrainMeta<'a>,
}

#[derive(Serialize)]
struct TrainMeta<'a> {
    source: &'a str,
    task: &'a str,
}

fn hash_str(s: &str) -> u64 {
    let mut h = DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

/// Task 1: Multi-digit integer arithmetic (add, sub, mul, mod, chained expressions; no CoT)
fn gen_arithmetic(rng: &mut ChaCha8Rng, ood: bool) -> (String, String) {
    let mode = rng.gen_range(0..5);
    match mode {
        0 => {
            // Addition
            let digits = if ood { rng.gen_range(9..=12) } else { rng.gen_range(2..=8) };
            let lo = 10_i128.pow(digits - 1);
            let hi = 10_i128.pow(digits) - 1;
            let a = rng.gen_range(lo..=hi);
            let b = rng.gen_range(lo..=hi);
            (format!("CALC: {} + {} =", a, b), format!("{}", a + b))
        }
        1 => {
            // Subtraction
            let digits = if ood { rng.gen_range(9..=12) } else { rng.gen_range(2..=8) };
            let lo = 10_i128.pow(digits - 1);
            let hi = 10_i128.pow(digits) - 1;
            let a = rng.gen_range(lo..=hi);
            let b = rng.gen_range(lo..=hi);
            (format!("CALC: {} - {} =", a, b), format!("{}", a - b))
        }
        2 => {
            // Multiplication
            let (d1, d2) = if ood {
                (rng.gen_range(4..=5), rng.gen_range(3..=4))
            } else {
                (rng.gen_range(2..=4), rng.gen_range(2..=3))
            };
            let a = rng.gen_range(10_i128.pow(d1 - 1)..10_i128.pow(d1));
            let b = rng.gen_range(10_i128.pow(d2 - 1)..10_i128.pow(d2));
            (format!("CALC: {} * {} =", a, b), format!("{}", a * b))
        }
        3 => {
            // Modular arithmetic over large integer
            let digits = if ood { rng.gen_range(8..=11) } else { rng.gen_range(3..=7) };
            let a = rng.gen_range(10_i128.pow(digits - 1)..10_i128.pow(digits));
            let primes = [7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 61, 71, 89, 97];
            let p = *primes.choose(rng).unwrap() as i128;
            (format!("CALC: {} mod {} =", a, p), format!("{}", a % p))
        }
        _ => {
            // Chained left-to-right / parenthesized multi-op arithmetic
            let n_ops = if ood { rng.gen_range(6..=8) } else { rng.gen_range(2..=5) };
            let mut acc: i64 = rng.gen_range(1..=99);
            let mut expr = format!("{}", acc);
            for _ in 0..n_ops {
                let op = rng.gen_range(0..3);
                match op {
                    0 => {
                        let v: i64 = rng.gen_range(1..=99);
                        acc += v;
                        expr = format!("({} + {})", expr, v);
                    }
                    1 => {
                        let v: i64 = rng.gen_range(1..=99);
                        acc -= v;
                        expr = format!("({} - {})", expr, v);
                    }
                    _ => {
                        let v: i64 = rng.gen_range(2..=9);
                        acc = (acc * v).rem_euclid(10_000);
                        expr = format!("(({} * {}) mod 10000)", expr, v);
                    }
                }
            }
            (format!("CALC: {} =", expr), format!("{}", acc))
        }
    }
}

/// Task 2: Group word problem / Permutation composition in S_5 (NC^1-complete)
fn gen_perm_s5(rng: &mut ChaCha8Rng, ood: bool) -> (String, String) {
    let steps = if ood { rng.gen_range(17..=24) } else { rng.gen_range(4..=16) };
    let mut state = [0u8, 1, 2, 3, 4];
    let mut seq = String::with_capacity(steps * 12 + 32);
    seq.push_str("PERM5:");
    for _ in 0..steps {
        let mut p = [0u8, 1, 2, 3, 4];
        p.shuffle(rng);
        let mut next = [0u8; 5];
        for i in 0..5 {
            next[i] = p[state[i] as usize];
        }
        state = next;
        seq.push_str(&format!(" {}{}{}{}{}", p[0], p[1], p[2], p[3], p[4]));
    }
    let query_full = rng.gen_bool(0.5);
    if query_full {
        let ans = format!("{}{}{}{}{}", state[0], state[1], state[2], state[3], state[4]);
        (format!("{} | ALL =", seq), ans)
    } else {
        let q = rng.gen_range(0..5);
        (format!("{} | Q={} =", seq, q), format!("{}", state[q]))
    }
}

/// Task 3: Variable assignment & register mutation chains (mod 100)
fn gen_var_tracking(rng: &mut ChaCha8Rng, ood: bool) -> (String, String) {
    let n_vars = rng.gen_range(4..=8);
    let n_stmts = if ood { rng.gen_range(17..=24) } else { rng.gen_range(4..=16) };
    let names = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
    let mut vals = vec![0i32; n_vars];
    let mut prompt = String::with_capacity(n_stmts * 14 + 48);
    prompt.push_str("STATE:");
    // Initialize all active variables cleanly first
    for i in 0..n_vars {
        vals[i] = rng.gen_range(0..=19);
        prompt.push_str(&format!(" {}={};", names[i], vals[i]));
    }
    for _ in 0..n_stmts {
        let dst = rng.gen_range(0..n_vars);
        let kind = rng.gen_range(0..4);
        match kind {
            0 => {
                // dst = src + k
                let src = rng.gen_range(0..n_vars);
                let k = rng.gen_range(1..=9);
                vals[dst] = (vals[src] + k).rem_euclid(100);
                prompt.push_str(&format!(" {}={}+{};", names[dst], names[src], k));
            }
            1 => {
                // dst = src - k
                let src = rng.gen_range(0..n_vars);
                let k = rng.gen_range(1..=9);
                vals[dst] = (vals[src] - k).rem_euclid(100);
                prompt.push_str(&format!(" {}={}-{};", names[dst], names[src], k));
            }
            2 => {
                // dst = src1 + src2 (mod 100)
                let s1 = rng.gen_range(0..n_vars);
                let s2 = rng.gen_range(0..n_vars);
                vals[dst] = (vals[s1] + vals[s2]).rem_euclid(100);
                prompt.push_str(&format!(" {}={}+{};", names[dst], names[s1], names[s2]));
            }
            _ => {
                // Conditional swap/increment
                let c = rng.gen_range(0..n_vars);
                let src = rng.gen_range(0..n_vars);
                if vals[c] % 2 == 0 {
                    vals[dst] = (vals[src] + 3).rem_euclid(100);
                } else {
                    vals[dst] = (vals[src] - 2).rem_euclid(100);
                }
                prompt.push_str(&format!(" if {}%2==0 {}={}+3 else {}={}-2;", names[c], names[dst], names[src], names[dst], names[src]));
            }
        }
    }
    let q = rng.gen_range(0..n_vars);
    prompt.push_str(&format!(" | mod100 {} =", names[q]));
    (prompt, format!("{}", vals[q]))
}

/// Task 4 (Flagship): Length-controlled Multi-Hop Pointer Chasing.
/// Pads unused prompt space with irrelevant distractor mappings so prompt length
/// is held constant while varying dependent hop depth.
/// Each mapping " n012->n045;" is ~12 chars (~5-6 BPE tokens with digit split).
fn gen_pointer_chasing(rng: &mut ChaCha8Rng, hops: usize, target_tokens: usize) -> (String, String) {
    // With single-digit BPE splitting, " n012->n045;" is ~9 tokens (n + 3 digits + -> + n + 3 digits + ;)
    // Use 2-digit node IDs "p12->p34;" (~7 tokens per edge) or 3-digit if >90 edges needed.
    // Approximate tokens per edge: ~8 tokens; header/footer ~14 tokens.
    let approx_tokens_per_edge = 8usize;
    let overhead_tokens = 16usize;
    let total_edges = target_tokens
        .saturating_sub(overhead_tokens)
        .div_ceil(approx_tokens_per_edge)
        .max(hops + 2);

    // Build unique node IDs (zero-padded 3 digits for uniform token width: n000..n999)
    let pool_size = (total_edges + hops + 4).min(999);
    let mut nodes: Vec<u16> = (0..pool_size as u16).collect();
    nodes.shuffle(rng);

    // True chain of length `hops`: chain[0] -> chain[1] -> ... -> chain[hops]
    let chain: Vec<u16> = nodes[0..=hops].to_vec();
    let mut edges: Vec<(u16, u16)> = Vec::with_capacity(total_edges);
    for i in 0..hops {
        edges.push((chain[i], chain[i + 1]));
    }

    // Fill remaining edges with irrelevant distractor mappings whose keys don't collide with chain
    let mut used_keys: HashSet<u16> = chain[0..hops].iter().copied().collect();
    let mut idx = hops + 1;
    while edges.len() < total_edges {
        let src = if idx < nodes.len() {
            let v = nodes[idx];
            idx += 1;
            v
        } else {
            // Pick a fresh unused key in 0..1000
            let mut cand = rng.gen_range(0..1000u16);
            while used_keys.contains(&cand) {
                cand = (cand + 1) % 1000;
            }
            cand
        };
        if used_keys.insert(src) {
            let dst = rng.gen_range(0..1000u16);
            edges.push((src, dst));
        }
    }

    // Shuffle edge presentation order so hops jump backwards & forwards across the prompt
    edges.shuffle(rng);

    let mut prompt = String::with_capacity(edges.len() * 12 + 40);
    prompt.push_str("PTR:");
    for (u, v) in &edges {
        prompt.push_str(&format!(" n{:03}>n{:03};", u, v));
    }
    prompt.push_str(&format!(" | START=n{:03} HOPS={} =", chain[0], hops));
    let answer = format!("n{:03}", chain[hops]);
    (prompt, answer)
}

/// Task 5: Dyck-k bounded stack / modular counter state tracking
fn gen_dyck_counter(rng: &mut ChaCha8Rng, ood: bool) -> (String, String) {
    let is_dyck = rng.gen_bool(0.5);
    if is_dyck {
        let len = if ood { rng.gen_range(65..=128) } else { rng.gen_range(16..=64) };
        let max_depth = if ood { rng.gen_range(7..=8) } else { rng.gen_range(2..=6) };
        let open_ch = ['(', '[', '{', '<'];
        let close_ch = [')', ']', '}', '>'];
        let mut stack: Vec<usize> = Vec::new();
        let mut s = String::with_capacity(len + 32);
        s.push_str("STACK: ");
        for _ in 0..len {
            let push_prob = if stack.is_empty() {
                1.0
            } else if stack.len() >= max_depth {
                0.0
            } else {
                0.55
            };
            if rng.gen_bool(push_prob) {
                let kind = rng.gen_range(0..4);
                stack.push(kind);
                s.push(open_ch[kind]);
            } else {
                let kind = stack.pop().unwrap();
                s.push(close_ch[kind]);
            }
        }
        let ans = if let Some(&top) = stack.last() {
            format!("{}:{}", stack.len(), open_ch[top])
        } else {
            "0:E".to_string()
        };
        (format!("{} | TOP =", s), ans)
    } else {
        // Modular counter with +1, -1, +2, reset-half style ops
        let len = if ood { rng.gen_range(65..=128) } else { rng.gen_range(16..=64) };
        let modulus = *[7i32, 11, 13, 16, 19, 23].choose(rng).unwrap();
        let mut val = 0i32;
        let ops = ["+1", "-1", "+2", "-2", "*2"];
        let mut s = String::with_capacity(len * 3 + 32);
        s.push_str(&format!("CNT(mod {}):", modulus));
        for _ in 0..len {
            let op = *ops.choose(rng).unwrap();
            match op {
                "+1" => val = (val + 1).rem_euclid(modulus),
                "-1" => val = (val - 1).rem_euclid(modulus),
                "+2" => val = (val + 2).rem_euclid(modulus),
                "-2" => val = (val - 2).rem_euclid(modulus),
                "*2" => val = (val * 2).rem_euclid(modulus),
                _ => unreachable!(),
            }
            s.push(' ');
            s.push_str(op);
        }
        (format!("{} =", s), format!("{}", val))
    }
}

fn gen_task(rng: &mut ChaCha8Rng, task_idx: usize, ood: bool) -> (&'static str, String, String) {
    match task_idx {
        0 => {
            let (p, a) = gen_arithmetic(rng, ood);
            ("arithmetic", p, a)
        }
        1 => {
            let (p, a) = gen_perm_s5(rng, ood);
            ("perm_s5", p, a)
        }
        2 => {
            let (p, a) = gen_var_tracking(rng, ood);
            ("var_tracking", p, a)
        }
        3 => {
            let target_tok = *[128usize, 256, 512, 1024].choose(rng).unwrap();
            let hops = if ood { rng.gen_range(7..=10) } else { rng.gen_range(2..=6) };
            let (p, a) = gen_pointer_chasing(rng, hops, target_tok);
            ("pointer_chasing", p, a)
        }
        _ => {
            let (p, a) = gen_dyck_counter(rng, ood);
            ("dyck_counter", p, a)
        }
    }
}

fn write_eval_split(
    path: &PathBuf,
    rng: &mut ChaCha8Rng,
    ood: bool,
    split_name: &str,
    per_task: usize,
    forbidden: &mut HashSet<u64>,
) -> std::io::Result<usize> {
    let mut w = BufWriter::new(File::create(path)?);
    let mut count = 0usize;
    for task_idx in 0..5 {
        let mut generated = 0usize;
        while generated < per_task {
            let (task, prompt, answer) = gen_task(rng, task_idx, ood);
            let h = hash_str(&prompt);
            if !forbidden.insert(h) {
                continue;
            }
            let text = format!("{} {}", prompt, answer);
            let rec = EvalRecord {
                prompt,
                answer,
                text,
                task: task.to_string(),
                split: split_name.to_string(),
                target_tokens: None,
                hops: None,
            };
            serde_json::to_writer(&mut w, &rec)?;
            w.write_all(b"\n")?;
            generated += 1;
            count += 1;
        }
    }
    w.flush()?;
    Ok(count)
}

fn write_pointer_grid(
    path: &PathBuf,
    rng: &mut ChaCha8Rng,
    per_cell: usize,
    forbidden: &mut HashSet<u64>,
) -> std::io::Result<usize> {
    let lengths = [128usize, 256, 512, 1024];
    let hops_list = [2usize, 4, 6, 8, 10];
    let mut w = BufWriter::new(File::create(path)?);
    let mut count = 0usize;
    for &tlen in &lengths {
        for &hops in &hops_list {
            let mut generated = 0usize;
            while generated < per_cell {
                let (prompt, answer) = gen_pointer_chasing(rng, hops, tlen);
                let h = hash_str(&prompt);
                if !forbidden.insert(h) {
                    continue;
                }
                let text = format!("{} {}", prompt, answer);
                let rec = EvalRecord {
                    prompt,
                    answer,
                    text,
                    task: "pointer_chasing_grid".to_string(),
                    split: if hops <= 6 { "grid_id".to_string() } else { "grid_ood".to_string() },
                    target_tokens: Some(tlen),
                    hops: Some(hops),
                };
                serde_json::to_writer(&mut w, &rec)?;
                w.write_all(b"\n")?;
                generated += 1;
                count += 1;
            }
        }
    }
    w.flush()?;
    Ok(count)
}

fn main() -> std::io::Result<()> {
    let args = Args::parse();
    fs::create_dir_all(&args.out_dir)?;
    let train_dir = args.out_dir.join("train");
    let eval_dir = args.out_dir.join("eval");
    fs::create_dir_all(&train_dir)?;
    fs::create_dir_all(&eval_dir)?;

    let mut forbidden_prompts: HashSet<u64> = HashSet::new();

    // 1. Build strictly disjoint eval sets FIRST so training can never collide with them
    let mut rng_id = ChaCha8Rng::seed_from_u64(args.seed ^ 0xA11CE_0001);
    let n_id = write_eval_split(
        &eval_dir.join("val_id.jsonl"),
        &mut rng_id,
        false,
        "val_id",
        args.eval_per_task,
        &mut forbidden_prompts,
    )?;

    let mut rng_ood = ChaCha8Rng::seed_from_u64(args.seed ^ 0xB0B_0002);
    let n_ood = write_eval_split(
        &eval_dir.join("val_ood.jsonl"),
        &mut rng_ood,
        true,
        "val_ood",
        args.eval_per_task,
        &mut forbidden_prompts,
    )?;

    let mut rng_grid = ChaCha8Rng::seed_from_u64(args.seed ^ 0xC0DE_0003);
    let n_grid = write_pointer_grid(
        &eval_dir.join("pointer_grid.jsonl"),
        &mut rng_grid,
        args.grid_per_cell,
        &mut forbidden_prompts,
    )?;

    eprintln!(
        "[hula-synth] Wrote eval sets: val_id={}, val_ood={}, pointer_grid={} (unique prompt hashes protected: {})",
        n_id,
        n_ood,
        n_grid,
        forbidden_prompts.len()
    );

    // 2. Stream sharded .jsonl.zst training set (balanced across all 5 families)
    let mut rng_train = ChaCha8Rng::seed_from_u64(args.seed ^ 0x7777_0004);
    let mut total_bytes = 0usize;
    let mut shard_idx = 0usize;
    let mut total_examples = 0usize;
    let mut skipped_collisions = 0usize;

    // Task weights: slightly higher weight on pointer_chasing (longer) & arithmetic
    // Pack multiple short examples per document with newline separation? Better: one example per record
    // so hula-pack appends <|eos|> cleanly between independent problems!
    while total_bytes < args.train_bytes {
        let shard_path = train_dir.join(format!("synth_{:03}.jsonl.zst", shard_idx));
        let file = File::create(&shard_path)?;
        let mut enc = zstd::stream::Encoder::new(BufWriter::new(file), 3)?;
        let mut shard_bytes = 0usize;
        let mut line_buf = Vec::with_capacity(4096);

        while shard_bytes < args.shard_bytes && total_bytes < args.train_bytes {
            let task_idx = rng_train.gen_range(0..5);
            let (task, prompt, answer) = gen_task(&mut rng_train, task_idx, false);
            if forbidden_prompts.contains(&hash_str(&prompt)) {
                skipped_collisions += 1;
                continue;
            }
            let text = format!("{} {}", prompt, answer);
            let rec = TrainRecord {
                text: &text,
                meta: TrainMeta {
                    source: "hula_synth",
                    task,
                },
            };
            line_buf.clear();
            serde_json::to_writer(&mut line_buf, &rec)?;
            line_buf.push(b'\n');
            enc.write_all(&line_buf)?;
            shard_bytes += line_buf.len();
            total_bytes += line_buf.len();
            total_examples += 1;
        }
        enc.finish()?;
        eprintln!(
            "[hula-synth] Wrote {:?} ({:.1} MB uncompressed, total {:.1} / {:.1} MB)",
            shard_path.file_name().unwrap(),
            shard_bytes as f64 / 1e6,
            total_bytes as f64 / 1e6,
            args.train_bytes as f64 / 1e6
        );
        shard_idx += 1;
    }

    eprintln!(
        "[hula-synth] Done: {} train examples across {} shards (skipped {} eval collisions)",
        total_examples, shard_idx, skipped_collisions
    );
    Ok(())
}
