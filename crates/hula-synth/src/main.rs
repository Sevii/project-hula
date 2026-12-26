mod lua_exec;

use clap::{Parser, ValueEnum};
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

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum SynthMode {
    Synth,
    LuaExec,
}

/// Deterministic synthetic arithmetic, state-tracking & Lua 5.4 direct-execution generator.
/// Generates strictly disjoint val_id, val_ood, flagship 2D pointer-chasing grid,
/// and sharded .jsonl.zst training data with zero prompt leakage.
#[derive(Parser, Debug)]
#[command(name = "hula-synth")]
struct Args {
    /// Generator mode: 'synth' (legacy algorithmic tasks) or 'lua-exec' (procedural Lua 5.4 VM tasks)
    #[arg(long, value_enum, default_value_t = SynthMode::Synth)]
    mode: SynthMode,

    /// Emit structured {"prompt", "answer", "meta"} rows for hula-pack --emit-roles (synth mode)
    #[arg(long, default_value_t = false)]
    structured: bool,

    /// Emit per-step compact intermediate traces in lua-exec mode (opt-in; legacy RNG unchanged)
    #[arg(long, default_value_t = false)]
    emit_trace: bool,

    /// Reproduce frozen v1 Lua shards with nominal rather than measured built-in depths
    #[arg(long, default_value_t = false)]
    legacy_lua_builtins: bool,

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

    /// Number of paired (base, relevant, irrelevant) edit-sensitivity triples per family (ID & OOD)
    #[arg(long, default_value_t = 300)]
    edit_triples_per_task: usize,

    /// Disable the ProbeLoop edit-sensitivity tasks (reproduces v0.1 5-task Loop30 mix)
    #[arg(long, default_value_t = false)]
    no_edit_sensitivity: bool,

    /// Base random seed
    #[arg(long, default_value_t = 20261222)]
    seed: u64,
}

#[derive(Serialize)]
struct EditSensitivityRecord {
    task: String,
    split: String,
    base_prompt: String,
    base_answer: String,
    relevant_prompt: String,
    relevant_answer: String,
    irrelevant_prompt: String,
    irrelevant_answer: String,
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
struct StructuredTrainRecord<'a> {
    prompt: &'a str,
    answer: String,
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
/// Pads unused prompt space with indistinguishable distractor mappings drawn from
/// the exact same random 0..1000 node pool so prompt length is held constant while
/// varying dependent hop depth (zero node-ID range or out-degree leaks).
fn gen_pointer_chasing(rng: &mut ChaCha8Rng, hops: usize, target_tokens: usize) -> (String, String) {
    // With single-digit BPE splitting, " n012>n045;" is 10 tokens; header/footer ~20 tokens.
    let approx_tokens_per_edge = 10usize;
    let overhead_tokens = 20usize;
    let total_edges = target_tokens
        .saturating_sub(overhead_tokens)
        .div_ceil(approx_tokens_per_edge)
        .max(hops + 2)
        .min(998);

    // Sample all active node IDs uniformly from the full 0..1000 space (zero low-ID bias)
    let mut all_ids: Vec<u16> = (0..1000u16).collect();
    all_ids.shuffle(rng);
    let active_nodes: &[u16] = &all_ids[0..total_edges];

    // True chain of length `hops`: chain[0] -> chain[1] -> ... -> chain[hops]
    let chain: &[u16] = &active_nodes[0..=hops];
    let mut edges: Vec<(u16, u16)> = Vec::with_capacity(total_edges);
    for i in 0..hops {
        edges.push((chain[i], chain[i + 1]));
    }
    // Give chain[hops] an outgoing edge (to a non-self active node) so it has identical out-degree 1
    let tail_next = if total_edges > hops + 1 { active_nodes[hops + 1] } else { chain[0] };
    edges.push((chain[hops], tail_next));

    // Distractor edges: src in active_nodes[hops+1..], dst drawn uniformly from active_nodes (no self-loops)
    for &src in &active_nodes[hops + 1..] {
        let mut dst = active_nodes[rng.gen_range(0..active_nodes.len())];
        if dst == src {
            dst = active_nodes[(rng.gen_range(1..active_nodes.len())) % active_nodes.len()];
            if dst == src {
                dst = chain[0];
            }
        }
        edges.push((src, dst));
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
                0.50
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

struct EditTriple {
    base_prompt: String,
    base_answer: String,
    relevant_prompt: String,
    relevant_answer: String,
    irrelevant_prompt: String,
    irrelevant_answer: String,
}

/// Task 6: Counterfactual graph pointer-chasing with relevant vs. irrelevant edge edits.
/// Shortcut-free design:
///   - All node IDs sampled uniformly from 0..1000.
///   - Zero self-loops anywhere; every node has out-degree 1 (chain is a cycle, distractors form disjoint cycles of len >= 4).
///   - Relevant edit redirects an active hop into a disjoint distractor cycle so the walk continues through multiple edges
///     (relevant_answer != EDIT rhs whenever edit_hop < hops - 1, and rel_end != base_end always).
fn gen_graph_edit_triple(rng: &mut ChaCha8Rng, ood: bool) -> EditTriple {
    let hops = if ood { rng.gen_range(7..=10) } else { rng.gen_range(2..=6) };
    let n_distractors = if ood { rng.gen_range(14..=24) } else { rng.gen_range(10..=18) };
    let mut all_ids: Vec<u16> = (0..1000u16).collect();
    all_ids.shuffle(rng);

    // Primary cycle of length `hops + 1`: chain[0] -> chain[1] -> ... -> chain[hops] -> chain[0]
    let chain: Vec<u16> = all_ids[0..=hops].to_vec();
    let distractors: Vec<u16> = all_ids[hops + 1..hops + 1 + n_distractors].to_vec();
    let all_active: Vec<u16> = all_ids[0..hops + 1 + n_distractors].to_vec();

    // Build edge list where EVERY node has out-degree 1 and ZERO self-loops exist
    let mut edges: Vec<(u16, u16)> = Vec::with_capacity(all_active.len());
    for i in 0..chain.len() {
        edges.push((chain[i], chain[(i + 1) % chain.len()]));
    }
    // Split distractors into 2 disjoint cycles of length >= 4 so no single cycle stands out
    let split = distractors.len() / 2;
    let cyc_a = &distractors[..split];
    let cyc_b = &distractors[split..];
    for cyc in [cyc_a, cyc_b] {
        for i in 0..cyc.len() {
            edges.push((cyc[i], cyc[(i + 1) % cyc.len()]));
        }
    }

    let walk = |edge_list: &[(u16, u16)], patch: Option<(u16, u16)>| -> u16 {
        let mut cur = chain[0];
        for _ in 0..hops {
            if let Some((ps, pd)) = patch {
                if cur == ps {
                    cur = pd;
                    continue;
                }
            }
            if let Some(&(_, nxt)) = edge_list.iter().find(|&&(u, _)| u == cur) {
                cur = nxt;
            }
        }
        cur
    };

    // Relevant edit: redirect an active hop into a distractor cycle (disjoint from chain -> guaranteed rel_end != base_end)
    // Prefer edit_hop in 0..(hops-1) 80% of the time so the walk must traverse additional hops after the edit
    let edit_hop = if hops >= 2 && rng.gen_bool(0.8) {
        rng.gen_range(0..hops - 1)
    } else {
        rng.gen_range(0..hops)
    };
    let rel_src = chain[edit_hop];
    let rel_dst = *distractors.choose(rng).unwrap();
    let base_end = walk(&edges, None);
    let rel_end = walk(&edges, Some((rel_src, rel_dst)));
    debug_assert_eq!(base_end, chain[hops]);
    debug_assert_ne!(rel_end, base_end);

    // Irrelevant edit: redirect an off-path distractor edge to any non-self, non-identical active node
    let irr_src = *distractors.choose(rng).unwrap();
    let orig_irr_dst = edges.iter().find(|&&(u, _)| u == irr_src).unwrap().1;
    let mut irr_dst = *all_active.choose(rng).unwrap();
    while irr_dst == irr_src || irr_dst == orig_irr_dst {
        irr_dst = *all_active.choose(rng).unwrap();
    }
    let irr_end = walk(&edges, Some((irr_src, irr_dst)));
    debug_assert_eq!(irr_end, base_end);

    edges.shuffle(rng);
    let mut graph_str = String::with_capacity(edges.len() * 12 + 16);
    graph_str.push_str("GRAPH:");
    for (u, v) in &edges {
        graph_str.push_str(&format!(" n{:03}>n{:03};", u, v));
    }
    let suffix = format!("START=n{:03} HOPS={} =", chain[0], hops);

    EditTriple {
        base_prompt: format!("{} | EDIT: none | {}", graph_str, suffix),
        base_answer: format!("n{:03}", base_end),
        relevant_prompt: format!("{} | EDIT: n{:03}>n{:03} | {}", graph_str, rel_src, rel_dst, suffix),
        relevant_answer: format!("n{:03}", rel_end),
        irrelevant_prompt: format!("{} | EDIT: n{:03}>n{:03} | {}", graph_str, irr_src, irr_dst, suffix),
        irrelevant_answer: format!("n{:03}", irr_end),
    }
}

#[derive(Clone, Copy)]
enum StmtOp {
    AddConst(usize, usize, i32),       // dst = src + k
    SubConst(usize, usize, i32),       // dst = src - k
    AddVar(usize, usize, usize),       // dst = s1 + s2
    IfEven(usize, usize, usize),       // if cond%2==0 dst=src+3 else dst=src-2
}

fn eval_state_prog(init: &[i32], stmts: &[StmtOp], patch_init: Option<(usize, i32)>, query: usize) -> i32 {
    let mut vals = init.to_vec();
    if let Some((var, new_v)) = patch_init {
        vals[var] = new_v;
    }
    for &st in stmts {
        match st {
            StmtOp::AddConst(d, s, k) => vals[d] = (vals[s] + k).rem_euclid(100),
            StmtOp::SubConst(d, s, k) => vals[d] = (vals[s] - k).rem_euclid(100),
            StmtOp::AddVar(d, s1, s2) => vals[d] = (vals[s1] + vals[s2]).rem_euclid(100),
            StmtOp::IfEven(c, d, s) => {
                if vals[c] % 2 == 0 {
                    vals[d] = (vals[s] + 3).rem_euclid(100);
                } else {
                    vals[d] = (vals[s] - 2).rem_euclid(100);
                }
            }
        }
    }
    vals[query]
}

/// Task 7: Counterfactual register state-tracking with relevant vs. irrelevant input patches.
/// Shortcut-free design:
///   - Generates natural unified programs (same op distribution as var_tracking, incl. overwrites & if/else).
///   - No synthetic final statement and no isolated dead-variable syntax; discovers true relevant & irrelevant
///     initial-register patches by executing candidate patches against the program.
fn gen_state_edit_triple(rng: &mut ChaCha8Rng, ood: bool) -> EditTriple {
    let names = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
    let n_vars = 6usize;

    loop {
        let n_stmts = if ood { rng.gen_range(14..=20) } else { rng.gen_range(6..=12) };
        let mut init = vec![0i32; n_vars];
        for v in &mut init {
            *v = rng.gen_range(1..=19);
        }

        let mut stmts: Vec<StmtOp> = Vec::with_capacity(n_stmts);
        for _ in 0..n_stmts {
            let d = rng.gen_range(0..n_vars);
            match rng.gen_range(0..4) {
                0 => {
                    let s = rng.gen_range(0..n_vars);
                    let k = rng.gen_range(1..=9);
                    stmts.push(StmtOp::AddConst(d, s, k));
                }
                1 => {
                    let s = rng.gen_range(0..n_vars);
                    let k = rng.gen_range(1..=9);
                    stmts.push(StmtOp::SubConst(d, s, k));
                }
                2 => {
                    let s1 = rng.gen_range(0..n_vars);
                    let s2 = rng.gen_range(0..n_vars);
                    stmts.push(StmtOp::AddVar(d, s1, s2));
                }
                _ => {
                    let c = rng.gen_range(0..n_vars);
                    let s = rng.gen_range(0..n_vars);
                    stmts.push(StmtOp::IfEven(c, d, s));
                }
            }
        }

        let q_var = rng.gen_range(0..n_vars);
        let base_ans = eval_state_prog(&init, &stmts, None, q_var);

        let mut rel_cands: Vec<(usize, i32, i32)> = Vec::new();
        let mut irr_cands: Vec<(usize, i32, i32)> = Vec::new();

        for var in 0..n_vars {
            let mut new_val = rng.gen_range(0..=19);
            if new_val == init[var] {
                new_val = (new_val + rng.gen_range(1..=19)) % 20;
            }
            let patched = eval_state_prog(&init, &stmts, Some((var, new_val)), q_var);
            if patched != base_ans {
                rel_cands.push((var, new_val, patched));
            } else {
                // Confirm variable is truly irrelevant across a second distinct delta (not an accidental mod-100 collision)
                let alt_val = (init[var] + 7) % 20;
                if eval_state_prog(&init, &stmts, Some((var, alt_val)), q_var) == base_ans {
                    irr_cands.push((var, new_val, patched));
                }
            }
        }

        if rel_cands.is_empty() || irr_cands.is_empty() {
            continue;
        }

        let (rel_var, rel_val, rel_ans) = *rel_cands.choose(rng).unwrap();
        let (irr_var, irr_val, irr_ans) = *irr_cands.choose(rng).unwrap();

        let mut prog_str = String::with_capacity(n_stmts * 24 + 64);
        prog_str.push_str("PROG:");
        for i in 0..n_vars {
            prog_str.push_str(&format!(" {}={};", names[i], init[i]));
        }
        for &st in &stmts {
            match st {
                StmtOp::AddConst(d, s, k) => prog_str.push_str(&format!(" {}={}+{};", names[d], names[s], k)),
                StmtOp::SubConst(d, s, k) => prog_str.push_str(&format!(" {}={}-{};", names[d], names[s], k)),
                StmtOp::AddVar(d, s1, s2) => prog_str.push_str(&format!(" {}={}+{};", names[d], names[s1], names[s2])),
                StmtOp::IfEven(c, d, s) => prog_str.push_str(&format!(
                    " if {}%2==0 {}={}+3 else {}={}-2;",
                    names[c], names[d], names[s], names[d], names[s]
                )),
            }
        }
        let suffix = format!("mod100 {} =", names[q_var]);

        return EditTriple {
            base_prompt: format!("{} | PATCH: none | {}", prog_str, suffix),
            base_answer: format!("{}", base_ans),
            relevant_prompt: format!("{} | PATCH: init {}={} | {}", prog_str, names[rel_var], rel_val, suffix),
            relevant_answer: format!("{}", rel_ans),
            irrelevant_prompt: format!("{} | PATCH: init {}={} | {}", prog_str, names[irr_var], irr_val, suffix),
            irrelevant_answer: format!("{}", irr_ans),
        };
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
        4 => {
            let (p, a) = gen_dyck_counter(rng, ood);
            ("dyck_counter", p, a)
        }
        5 => {
            let tr = gen_graph_edit_triple(rng, ood);
            let roll = rng.gen_range(0..5);
            match roll {
                0 => ("graph_edit", tr.base_prompt, tr.base_answer),
                1 | 2 => ("graph_edit", tr.relevant_prompt, tr.relevant_answer),
                _ => ("graph_edit", tr.irrelevant_prompt, tr.irrelevant_answer),
            }
        }
        _ => {
            let tr = gen_state_edit_triple(rng, ood);
            let roll = rng.gen_range(0..5);
            match roll {
                0 => ("state_edit", tr.base_prompt, tr.base_answer),
                1 | 2 => ("state_edit", tr.relevant_prompt, tr.relevant_answer),
                _ => ("state_edit", tr.irrelevant_prompt, tr.irrelevant_answer),
            }
        }
    }
}

fn write_edit_sensitivity_eval(
    path: &PathBuf,
    rng: &mut ChaCha8Rng,
    per_task: usize,
    forbidden: &mut HashSet<u64>,
) -> std::io::Result<usize> {
    let mut w = BufWriter::new(File::create(path)?);
    let mut count = 0usize;
    for &(task_name, is_graph) in &[("graph_edit", true), ("state_edit", false)] {
        for &(split_name, ood) in &[("id", false), ("ood", true)] {
            let mut generated = 0usize;
            while generated < per_task {
                let tr = if is_graph {
                    gen_graph_edit_triple(rng, ood)
                } else {
                    gen_state_edit_triple(rng, ood)
                };
                let hb = hash_str(&tr.base_prompt);
                let hr = hash_str(&tr.relevant_prompt);
                let hi = hash_str(&tr.irrelevant_prompt);
                if forbidden.contains(&hb) || forbidden.contains(&hr) || forbidden.contains(&hi) {
                    continue;
                }
                forbidden.insert(hb);
                forbidden.insert(hr);
                forbidden.insert(hi);
                let rec = EditSensitivityRecord {
                    task: task_name.to_string(),
                    split: split_name.to_string(),
                    base_prompt: tr.base_prompt,
                    base_answer: tr.base_answer,
                    relevant_prompt: tr.relevant_prompt,
                    relevant_answer: tr.relevant_answer,
                    irrelevant_prompt: tr.irrelevant_prompt,
                    irrelevant_answer: tr.irrelevant_answer,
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    fs::create_dir_all(&args.out_dir)?;
    if args.mode == SynthMode::LuaExec {
        return lua_exec::run_lua_exec_generation(
            &args.out_dir,
            args.train_bytes,
            args.shard_bytes,
            args.eval_per_task,
            args.seed,
            args.emit_trace,
            args.legacy_lua_builtins,
        );
    }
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

    let n_edit = if !args.no_edit_sensitivity {
        let mut rng_edit = ChaCha8Rng::seed_from_u64(args.seed ^ 0xED17_0005);
        write_edit_sensitivity_eval(
            &eval_dir.join("edit_sensitivity.jsonl"),
            &mut rng_edit,
            args.edit_triples_per_task,
            &mut forbidden_prompts,
        )?
    } else {
        0
    };

    eprintln!(
        "[hula-synth] Wrote eval sets: val_id={}, val_ood={}, pointer_grid={}, edit_sensitivity={} (unique prompt hashes protected: {})",
        n_id,
        n_ood,
        n_grid,
        n_edit,
        forbidden_prompts.len()
    );

    // 2. Stream sharded .jsonl.zst training set balanced BY TEXT BYTES (~equal token share per task!)
    let n_train_tasks = if args.no_edit_sensitivity { 5 } else { 7 };
    let mut rng_train = ChaCha8Rng::seed_from_u64(args.seed ^ 0x7777_0004);
    let mut total_bytes = 0usize;
    let mut task_text_bytes = vec![0usize; n_train_tasks];
    let mut shard_idx = 0usize;
    let mut total_examples = 0usize;
    let mut skipped_collisions = 0usize;

    while total_bytes < args.train_bytes {
        let shard_path = train_dir.join(format!("synth_{:03}.jsonl.zst", shard_idx));
        let file = File::create(&shard_path)?;
        let mut enc = zstd::stream::Encoder::new(BufWriter::new(file), 3)?;
        let mut shard_bytes = 0usize;
        let mut line_buf = Vec::with_capacity(4096);

        while shard_bytes < args.shard_bytes && total_bytes < args.train_bytes {
            // Pick randomly among tasks within 8 KB of the current minimum text-byte budget
            let min_b = *task_text_bytes.iter().min().unwrap();
            let eligible: Vec<usize> = (0..n_train_tasks)
                .filter(|&i| task_text_bytes[i] <= min_b + 8192)
                .collect();
            let task_idx = *eligible.choose(&mut rng_train).unwrap();
            let (task, prompt, answer) = gen_task(&mut rng_train, task_idx, false);
            if forbidden_prompts.contains(&hash_str(&prompt)) {
                skipped_collisions += 1;
                continue;
            }
            let text = format!("{} {}", prompt, answer);
            task_text_bytes[task_idx] += text.len();
            line_buf.clear();
            if args.structured {
                let rec = StructuredTrainRecord {
                    prompt: &prompt,
                    answer: format!(" {}", answer),
                    meta: TrainMeta {
                        source: "hula_synth",
                        task,
                    },
                };
                serde_json::to_writer(&mut line_buf, &rec)?;
            } else {
                let rec = TrainRecord {
                    text: &text,
                    meta: TrainMeta {
                        source: "hula_synth",
                        task,
                    },
                };
                serde_json::to_writer(&mut line_buf, &rec)?;
            }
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
        "[hula-synth] Done: {} train examples across {} shards (skipped {} eval collisions); per-task text MB={:?}",
        total_examples,
        shard_idx,
        skipped_collisions,
        task_text_bytes.iter().map(|&b| (b as f64 / 1e6).round() as usize).collect::<Vec<_>>()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_graph_edit_triple_invariants_and_no_shortcuts() {
        let mut rng = ChaCha8Rng::seed_from_u64(12345);
        let mut eq_rhs_count = 0usize;
        let mut high_id_ans = 0usize;
        let total = 200usize;
        for ood in [false, true] {
            for _ in 0..(total / 2) {
                let tr = gen_graph_edit_triple(&mut rng, ood);
                assert_ne!(tr.relevant_answer, tr.base_answer);
                assert_eq!(tr.irrelevant_answer, tr.base_answer);
                assert_ne!(tr.base_prompt, tr.relevant_prompt);
                assert_ne!(tr.base_prompt, tr.irrelevant_prompt);

                // Assert ZERO self-loops anywhere in the graph
                let graph_part = tr.base_prompt.split('|').next().unwrap();
                for tok in graph_part.split(';') {
                    if let Some((u, v)) = tok.trim().strip_prefix("GRAPH:").unwrap_or(tok.trim()).trim().split_once('>') {
                        assert_ne!(u, v, "Self-loop shortcut found: {u}>{v}");
                    }
                }
                // Check EDIT rhs != relevant_answer on most examples (since multi-hop walk continues after edit)
                let edit_part = tr.relevant_prompt.split('|').nth(1).unwrap();
                let rhs = edit_part.split('>').nth(1).unwrap().trim();
                if rhs == tr.relevant_answer {
                    eq_rhs_count += 1;
                }
                let id_num: u16 = tr.base_answer[1..].parse().unwrap();
                if id_num >= 200 {
                    high_id_ans += 1;
                }
            }
        }
        // Previously 100% (200/200); now ~20% (only when edit_hop == hops - 1)
        assert!(eq_rhs_count < 70, "Too many relevant_answer == EDIT rhs: {eq_rhs_count}/{total}");
        // Node IDs must span the full 0..1000 range (not trapped in 0..35)
        assert!(high_id_ans > 120, "Node IDs not uniform over 0..1000: {high_id_ans}/{total}");
    }

    #[test]
    fn test_state_edit_triple_invariants_and_no_last_line_leak() {
        let mut rng = ChaCha8Rng::seed_from_u64(67890);
        let mut in_last_stmt = 0usize;
        let total = 200usize;
        for ood in [false, true] {
            for _ in 0..(total / 2) {
                let tr = gen_state_edit_triple(&mut rng, ood);
                assert_ne!(tr.relevant_answer, tr.base_answer);
                assert_eq!(tr.irrelevant_answer, tr.base_answer);
                assert_ne!(tr.base_prompt, tr.relevant_prompt);
                assert_ne!(tr.base_prompt, tr.irrelevant_prompt);

                let prog = tr.relevant_prompt.split('|').next().unwrap();
                let last_stmt = prog.split(';').rev().find(|s| !s.trim().is_empty()).unwrap();
                let patch = tr.relevant_prompt.split('|').nth(1).unwrap();
                let pv = patch.split("init ").nth(1).unwrap().chars().next().unwrap();
                if last_stmt.contains(pv) {
                    in_last_stmt += 1;
                }
            }
        }
        // Previously 100% (200/200); now should be natural frequency (< 50%)
        assert!(in_last_stmt < 110, "Relevant var leaks into last statement too often: {in_last_stmt}/{total}");
    }

    #[test]
    fn test_pointer_chasing_uniform_ids_and_no_self_loops() {
        let mut rng = ChaCha8Rng::seed_from_u64(999);
        let mut high_ans = 0usize;
        for _ in 0..100 {
            let (p, ans) = gen_pointer_chasing(&mut rng, 4, 128);
            let id_num: u16 = ans[1..].parse().unwrap();
            if id_num >= 200 {
                high_ans += 1;
            }
            let graph_part = p.split('|').next().unwrap();
            for tok in graph_part.split(';') {
                if let Some((u, v)) = tok.trim().strip_prefix("PTR:").unwrap_or(tok.trim()).trim().split_once('>') {
                    assert_ne!(u, v, "Self-loop in pointer_chasing: {u}>{v}");
                }
            }
        }
        assert!(high_ans > 60, "Pointer chasing answers skewed to low IDs: {high_ans}/100");
    }
}
