//! Procedural Lua 5.4 direct-execution ("Mental Lua VM") generator for Trapdoor Spider.
//!
//! Generates 6 Lua 5.4 construct families across exact execution-depth buckets:
//!   - D1 (1-2 ops), D2 (3-5 ops), D3 (6-8 ops) for training & val_id
//!   - D4 (9-14 ops) strictly held out for OOD test-time burrow extrapolation
//! Plus 25% minimal-edit counterfactual twin pairs (same structure, 1 semantic edit, distinct output).
//!
//! All arithmetic uses exact Lua 5.4 integer semantics (floored `//` and floored `%`, 1-indexed
//! arrays and inclusive `string.sub`, `0` and `""` truthy, only `false`/`nil` falsy).

use rand::seq::SliceRandom;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{BufWriter, Write};
use std::path::Path;

const VARS: &[&str] = &[
    "a", "b", "c", "x", "y", "z", "n", "k", "p", "q", "v", "s", "acc", "res", "cur", "idx", "val",
];
const WORDS: &[&str] = &[
    "alpha", "beta", "gamma", "delta", "lua", "hula", "spider", "loop", "code", "node", "edge",
    "core", "lane", "mask", "gate", "sync", "rank", "flux", "grid", "hash",
];
const FRAMES: &[(&str, &str)] = &[
    ("", "\nOutput:"),
    ("-- Predict Lua 5.4 return value\n", "\n-- Output:"),
    ("Lua:\n", "\nResult:"),
];

#[derive(Serialize)]
struct StructuredLuaRecord<'a> {
    prompt: String,
    answer: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    trace: Option<Vec<String>>,
    meta: LuaMeta<'a>,
}

#[derive(Serialize)]
struct LuaMeta<'a> {
    source: &'a str,
    family: &'a str,
    bucket: &'a str,
    ops: usize,
}

#[derive(Serialize)]
struct PairedSide {
    prompt: String,
    answer: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    trace: Option<Vec<String>>,
}

#[derive(Serialize)]
struct PairedLuaRecord<'a> {
    pair_id: String,
    family: &'a str,
    bucket: &'a str,
    ops: usize,
    a: PairedSide,
    b: PairedSide,
}

#[derive(Serialize)]
struct LuaEvalRecord<'a> {
    code: String,
    prompt: String,
    answer: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    trace: Option<Vec<String>>,
    family: &'a str,
    bucket: &'a str,
    ops: usize,
    split: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth_version: Option<u8>,
}

/// Exact Lua 5.4 floored integer division `a // b` (panics if b == 0).
#[inline]
fn lua_idiv(a: i64, b: i64) -> i64 {
    let q = a / b;
    let r = a % b;
    if r != 0 && ((r < 0) != (b < 0)) {
        q - 1
    } else {
        q
    }
}

/// Exact Lua 5.4 floored modulo `a % b`.
#[inline]
fn lua_mod(a: i64, b: i64) -> i64 {
    a - lua_idiv(a, b) * b
}

fn hash_code(s: &str) -> u64 {
    let mut h = DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

fn pick_distinct_vars(rng: &mut ChaCha8Rng, count: usize) -> Vec<&'static str> {
    let mut pool = VARS.to_vec();
    pool.shuffle(rng);
    pool.into_iter().take(count).collect()
}

fn format_prompt(rng: &mut ChaCha8Rng, code: &str) -> String {
    let (hdr, ftr) = *FRAMES.choose(rng).unwrap();
    format!("{}{}{}", hdr, code, ftr)
}

#[derive(Clone, Debug)]
pub struct GeneratedLua {
    pub code: String,
    pub answer: String,
    pub trace: Vec<String>,
    pub family: &'static str,
    pub ops: usize,
}

/// Family 1: Sequential local variable updates + optional `do ... end` scope shadowing.
fn gen_local_state(rng: &mut ChaCha8Rng, min_ops: usize, max_ops: usize) -> (GeneratedLua, Option<GeneratedLua>) {
    let vs = pick_distinct_vars(rng, 3);
    let (v0, v1, v2) = (vs[0], vs[1], vs[2]);
    let mut a: i64 = rng.gen_range(-20..=25);
    let mut b: i64 = rng.gen_range(-15..=20);
    let mut c: i64 = rng.gen_range(-10..=15);
    let n_ops = rng.gen_range(min_ops..=max_ops);

    let mut lines = vec![
        format!("local {} = {}", v0, a),
        format!("local {} = {}", v1, b),
        format!("local {} = {}", v2, c),
    ];

    // Record step ops so we can build a single-edit counterfactual twin on the initial value of v0
    let mut ops_spec: Vec<(usize, u8, i64)> = Vec::with_capacity(n_ops);
    let do_shadow = n_ops >= 3 && rng.gen_bool(0.45);
    let shadow_at = if do_shadow { rng.gen_range(1..n_ops) } else { usize::MAX };
    let shadow_val: i64 = rng.gen_range(-12..=18);

    for step in 0..n_ops {
        if step == shadow_at {
            lines.push(format!("do local {} = {} {} = {} + {} end", v0, shadow_val, v2, v2, v0));
            c += shadow_val;
            ops_spec.push((99, 0, shadow_val));
            continue;
        }
        let kind: u8 = rng.gen_range(0..5);
        let k: i64 = rng.gen_range(2..=7);
        match kind {
            0 => {
                lines.push(format!("{} = {} + {}", v0, v0, v1));
                a += b;
            }
            1 => {
                lines.push(format!("{} = {} - {}", v1, v1, k));
                b -= k;
            }
            2 => {
                lines.push(format!("{} = {} + {} * 2", v2, v2, v0));
                c += a * 2;
            }
            3 => {
                lines.push(format!("{} = {} // {}", v0, v0, k));
                a = lua_idiv(a, k);
            }
            _ => {
                lines.push(format!("{} = {} % {}", v1, v1, k));
                b = lua_mod(b, k);
            }
        }
        // Keep intermediate values bounded
        a = a.clamp(-500, 500);
        b = b.clamp(-500, 500);
        c = c.clamp(-500, 500);
        ops_spec.push((step, kind, k));
    }

    // Re-evaluate cleanly from exact emitted lines (no clamp mismatch!)
    let eval_fn = |init_a: i64, init_b: i64, init_c: i64| -> (String, i64, Vec<String>) {
        let mut xa = init_a;
        let mut xb = init_b;
        let mut xc = init_c;
        let mut tr: Vec<String> = Vec::with_capacity(ops_spec.len());
        let mut ls = vec![
            format!("local {} = {}", v0, xa),
            format!("local {} = {}", v1, xb),
            format!("local {} = {}", v2, xc),
        ];
        for &(tag, kind, k) in &ops_spec {
            if tag == 99 {
                ls.push(format!("do local {} = {}; {} = {} + {} end", v0, k, v2, v2, v0));
                xc += k;
                tr.push(format!("{}={}", v2, xc));
            } else {
                match kind {
                    0 => {
                        ls.push(format!("{} = {} + {}", v0, v0, v1));
                        xa += xb;
                        tr.push(format!("{}={}", v0, xa));
                    }
                    1 => {
                        ls.push(format!("{} = {} - {}", v1, v1, k));
                        xb -= k;
                        tr.push(format!("{}={}", v1, xb));
                    }
                    2 => {
                        ls.push(format!("{} = {} + {} * 2", v2, v2, v0));
                        xc += xa * 2;
                        tr.push(format!("{}={}", v2, xc));
                    }
                    3 => {
                        ls.push(format!("{} = {} // {}", v0, v0, k));
                        xa = lua_idiv(xa, k);
                        tr.push(format!("{}={}", v0, xa));
                    }
                    _ => {
                        ls.push(format!("{} = {} % {}", v1, v1, k));
                        xb = lua_mod(xb, k);
                        tr.push(format!("{}={}", v1, xb));
                    }
                }
            }
        }
        ls.push(format!("return {} + {} - {}", v0, v1, v2));
        (ls.join("\n"), xa + xb - xc, tr)
    };

    let init_a: i64 = rng.gen_range(-15..=20);
    let init_b: i64 = rng.gen_range(-15..=20);
    let init_c: i64 = rng.gen_range(-10..=15);
    let (code_a, ans_a, tr_a) = eval_fn(init_a, init_b, init_c);
    let delta = if rng.gen_bool(0.5) { 3 } else { -3 };
    let (code_b, ans_b, tr_b) = eval_fn(init_a + delta, init_b, init_c);

    let g_a = GeneratedLua {
        code: code_a,
        answer: ans_a.to_string(),
        trace: tr_a,
        family: "local_state",
        ops: n_ops,
    };
    let g_b = if ans_a != ans_b {
        Some(GeneratedLua {
            code: code_b,
            answer: ans_b.to_string(),
            trace: tr_b,
            family: "local_state",
            ops: n_ops,
        })
    } else {
        None
    };
    (g_a, g_b)
}

/// Family 2: Lua truthiness (0 and "" truthy; false/nil falsy) + if/elseif + and/or idioms.
fn gen_lua_truthiness(rng: &mut ChaCha8Rng, min_ops: usize, max_ops: usize, wide: bool) -> (GeneratedLua, Option<GeneratedLua>) {
    let vs = pick_distinct_vars(rng, 3);
    let (v0, v1, vr) = (vs[0], vs[1], vs[2]);
    let n_ops = rng.gen_range(min_ops..=max_ops);

    let vals: &[(&str, bool)] = &[("0", true), ("\"\"", true), ("false", false), ("nil", false), ("1", true)];
    let (lit0_a, tr0_a) = *vals.choose(rng).unwrap();
    // Choose a twin literal with opposite Lua truthiness!
    let opp: Vec<(&str, bool)> = vals.iter().copied().filter(|&(_, t)| t != tr0_a).collect();
    let (lit0_b, tr0_b) = *opp.choose(rng).unwrap();
    let (lit1, tr1) = *vals.choose(rng).unwrap();
    let init_r: i64 = if wide { rng.gen_range(1..=30) } else { 0 };
    let max_pq: i64 = if wide { 25 } else { 12 };

    let mut steps: Vec<(u8, i64, i64)> = Vec::with_capacity(n_ops);
    for _ in 0..n_ops {
        let kind: u8 = rng.gen_range(0..4);
        let p: i64 = rng.gen_range(1..=max_pq);
        let q: i64 = rng.gen_range(1..=max_pq);
        steps.push((kind, p, q));
    }

    let build = |l0: &str, t0: bool| -> (String, i64, Vec<String>) {
        let mut acc: i64 = init_r;
        let mut tr: Vec<String> = Vec::with_capacity(steps.len());
        let mut ls = vec![
            format!("local {} = {}", v0, l0),
            format!("local {} = {}", v1, lit1),
            format!("local {} = {}", vr, init_r),
        ];
        for &(kind, p, q) in &steps {
            match kind {
                0 => {
                    ls.push(format!("{} = {} + ({} and {} or {})", vr, vr, v0, p, q));
                    acc += if t0 { p } else { q };
                }
                1 => {
                    ls.push(format!("{} = {} + (not {} and {} or {})", vr, vr, v1, p, q));
                    acc += if !tr1 { p } else { q };
                }
                2 => {
                    ls.push(format!(
                        "if {} and {} then {} = {} + {} elseif {} then {} = {} + {} else {} = {} - {} end",
                        v0, v1, vr, vr, p, v0, vr, vr, q, vr, vr, p
                    ));
                    if t0 && tr1 {
                        acc += p;
                    } else if t0 {
                        acc += q;
                    } else {
                        acc -= p;
                    }
                }
                _ => {
                    ls.push(format!(
                        "if {} or {} then {} = {} + {} else {} = {} - {} end",
                        v0, v1, vr, vr, p, vr, vr, q
                    ));
                    if t0 || tr1 {
                        acc += p;
                    } else {
                        acc -= q;
                    }
                }
            }
            tr.push(format!("{}={}", vr, acc));
        }
        ls.push(format!("return {}", vr));
        (ls.join("\n"), acc, tr)
    };

    let (code_a, ans_a, tr_a) = build(lit0_a, tr0_a);
    let (code_b, ans_b, tr_b) = build(lit0_b, tr0_b);
    let g_a = GeneratedLua {
        code: code_a,
        answer: ans_a.to_string(),
        trace: tr_a,
        family: "lua_truthiness",
        ops: n_ops,
    };
    let g_b = if ans_a != ans_b {
        Some(GeneratedLua {
            code: code_b,
            answer: ans_b.to_string(),
            trace: tr_b,
            family: "lua_truthiness",
            ops: n_ops,
        })
    } else {
        None
    };
    (g_a, g_b)
}

/// Family 3: Numeric `for i = a, b, step do ... end` accumulators (core iterative looping task).
fn gen_numeric_for(rng: &mut ChaCha8Rng, min_iters: usize, max_iters: usize, wide: bool) -> (GeneratedLua, Option<GeneratedLua>) {
    let vs = pick_distinct_vars(rng, 2);
    let (vi, vacc) = (vs[0], vs[1]);
    let n_iters = rng.gen_range(min_iters..=max_iters) as i64;
    let mode: u8 = rng.gen_range(0..4);
    let start: i64 = if wide { rng.gen_range(1..=12) } else { rng.gen_range(1..=4) };
    let step: i64 = if mode == 3 {
        -1
    } else if rng.gen_bool(0.35) {
        2
    } else {
        1
    };
    let stop: i64 = if step > 0 {
        start + (n_iters - 1) * step
    } else {
        start + n_iters - 1
    };
    let (loop_a, loop_b) = if step < 0 { (stop, start) } else { (start, stop) };

    let thresh_a: i64 = if wide { rng.gen_range(2..=14) } else { rng.gen_range(2..=6) };
    let thresh_b: i64 = thresh_a + 1;
    let init_acc: i64 = if wide { rng.gen_range(-20..=40) } else { rng.gen_range(0..=5) };
    let add_k: i64 = if wide { rng.gen_range(1..=15) } else { rng.gen_range(1..=4) };

    let build = |thr: i64| -> (String, i64, Vec<String>) {
        let mut acc = init_acc;
        let mut tr: Vec<String> = Vec::with_capacity(n_iters as usize);
        let hdr = if step == 1 {
            format!("for {} = {}, {} do", vi, loop_a, loop_b)
        } else {
            format!("for {} = {}, {}, {} do", vi, loop_a, loop_b, step)
        };
        let body = match mode {
            0 => {
                // Conditional sum
                let mut x = loop_a;
                while (step > 0 && x <= loop_b) || (step < 0 && x >= loop_b) {
                    if x > thr {
                        acc += x;
                    } else {
                        acc += add_k;
                    }
                    tr.push(format!("{}={}", vacc, acc));
                    x += step;
                }
                format!(
                    "  if {} > {} then {} = {} + {} else {} = {} + {} end",
                    vi, thr, vacc, vacc, vi, vacc, vacc, add_k
                )
            }
            1 => {
                // Parity alternating accumulator
                let mut x = loop_a;
                while (step > 0 && x <= loop_b) || (step < 0 && x >= loop_b) {
                    if lua_mod(x, 2) == 0 {
                        acc += x + thr;
                    } else {
                        acc -= x;
                    }
                    tr.push(format!("{}={}", vacc, acc));
                    x += step;
                }
                format!(
                    "  if {} % 2 == 0 then {} = {} + {} + {} else {} = {} - {} end",
                    vi, vacc, vacc, vi, thr, vacc, vacc, vi
                )
            }
            2 => {
                // Running affine recurrence
                let mut x = loop_a;
                while (step > 0 && x <= loop_b) || (step < 0 && x >= loop_b) {
                    acc = acc + x * 2 - thr;
                    tr.push(format!("{}={}", vacc, acc));
                    x += step;
                }
                format!("  {} = {} + {} * 2 - {}", vacc, vacc, vi, thr)
            }
            _ => {
                // Countdown accumulator
                let mut x = loop_a;
                while x >= loop_b {
                    if x >= thr {
                        acc += x;
                    } else {
                        acc -= add_k;
                    }
                    tr.push(format!("{}={}", vacc, acc));
                    x -= 1;
                }
                format!(
                    "  if {} >= {} then {} = {} + {} else {} = {} - {} end",
                    vi, thr, vacc, vacc, vi, vacc, vacc, add_k
                )
            }
        };
        let code = format!(
            "local {} = {}\n{}\n{}\nend\nreturn {}",
            vacc, init_acc, hdr, body, vacc
        );
        (code, acc, tr)
    };

    let (code_a, ans_a, tr_a) = build(thresh_a);
    let (code_b, ans_b, tr_b) = build(thresh_b);
    let g_a = GeneratedLua {
        code: code_a,
        answer: ans_a.to_string(),
        trace: tr_a,
        family: "numeric_for",
        ops: n_iters as usize,
    };
    let g_b = if ans_a != ans_b {
        Some(GeneratedLua {
            code: code_b,
            answer: ans_b.to_string(),
            trace: tr_b,
            family: "numeric_for",
            ops: n_iters as usize,
        })
    } else {
        None
    };
    (g_a, g_b)
}

/// Family 4: 1-indexed Lua tables, `#t`, and table pointer-chasing `p = nxt[p]`.
fn gen_table_pointer(rng: &mut ChaCha8Rng, min_hops: usize, max_hops: usize) -> (GeneratedLua, Option<GeneratedLua>) {
    let vs = pick_distinct_vars(rng, 3);
    let (vt, vp, vk) = (vs[0], vs[1], vs[2]);
    let n_len: usize = rng.gen_range(4..=8);
    let n_hops: usize = rng.gen_range(min_hops..=max_hops);

    let mut nxt_a: Vec<usize> = (1..=n_len).collect();
    nxt_a.shuffle(rng);
    // Build twin by swapping two positions in nxt
    let mut nxt_b = nxt_a.clone();
    let i1 = rng.gen_range(0..n_len);
    let i2 = (i1 + rng.gen_range(1..n_len)) % n_len;
    nxt_b.swap(i1, i2);

    let start_p = rng.gen_range(1..=n_len);
    let use_sum = rng.gen_bool(0.45);

    let build = |nxt: &[usize]| -> (String, i64, Vec<String>) {
        let items = nxt.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ");
        let mut p = start_p;
        let mut sum: i64 = 0;
        let mut tr: Vec<String> = Vec::with_capacity(n_hops);
        for _ in 0..n_hops {
            p = nxt[p - 1];
            sum += p as i64;
            if use_sum {
                tr.push(format!("total={}", sum));
            } else {
                tr.push(format!("{}={}", vp, p));
            }
        }
        if use_sum {
            let code = format!(
                "local {} = {{{}}}\nlocal {} = {}\nlocal total = 0\nfor {} = 1, {} do\n  {} = {}[{}]\n  total = total + {}\nend\nreturn total",
                vt, items, vp, start_p, vk, n_hops, vp, vt, vp, vp
            );
            (code, sum, tr)
        } else {
            let code = format!(
                "local {} = {{{}}}\nlocal {} = {}\nfor {} = 1, {} do\n  {} = {}[{}]\nend\nreturn {}",
                vt, items, vp, start_p, vk, n_hops, vp, vt, vp, vp
            );
            (code, p as i64, tr)
        }
    };

    let (code_a, ans_a, tr_a) = build(&nxt_a);
    let (code_b, ans_b, tr_b) = build(&nxt_b);
    let g_a = GeneratedLua {
        code: code_a,
        answer: ans_a.to_string(),
        trace: tr_a,
        family: "table_pointer",
        ops: n_hops,
    };
    let g_b = if ans_a != ans_b {
        Some(GeneratedLua {
            code: code_b,
            answer: ans_b.to_string(),
            trace: tr_b,
            family: "table_pointer",
            ops: n_hops,
        })
    } else {
        None
    };
    (g_a, g_b)
}

/// Family 5: Core Lua 5.4 builtins (`#s`, inclusive 1-indexed `string.sub`, `..`, `table.insert`/`remove`, `ipairs`).
fn gen_lua_builtins(
    rng: &mut ChaCha8Rng, min_ops: usize, max_ops: usize, legacy: bool,
) -> (GeneratedLua, Option<GeneratedLua>) {
    let vs = pick_distinct_vars(rng, 3);
    let (v0, v1, v2) = (vs[0], vs[1], vs[2]);
    let variant: u8 = rng.gen_range(0..2);
    if variant == 0 || (!legacy && max_ops == 2) {
        // String slicing & concatenation across 3 words (millions of unique combinations)
        let w1 = *WORDS.choose(rng).unwrap();
        let w2 = *WORDS.choose(rng).unwrap();
        let w3 = *WORDS.choose(rng).unwrap();
        let sep = *["", "_", "-", ":"].choose(rng).unwrap();
        let combined = format!("{}{}{}{}{}", w1, sep, w2, sep, w3);
        let len = combined.len();
        let i_a = rng.gen_range(1..=(len.saturating_sub(2)).max(1));
        let j_a = rng.gen_range(i_a..=if legacy { len } else { len.min(i_a + 6) });
        let depth = if legacy { min_ops.max(2) } else { rng.gen_range(min_ops.max(2)..=max_ops) };
        let i_b = if i_a < j_a { i_a + 1 } else { i_a.saturating_sub(1).max(1) };

        let build = |i: usize, j: usize| -> (String, String, Vec<String>) {
            let mut sub = combined[(i - 1)..j].to_owned();
            let mut code = format!(
                "local {} = \"{}\" .. \"{}\" .. \"{}\" .. \"{}\" .. \"{}\"\nlocal {} = string.sub({}, {}, {})",
                v0, w1, sep, w2, sep, w3, v1, v0, i, j,
            );
            let mut tr = vec![
                format!("#{}={}", v0, combined.len()),
                format!("#{}={}", v1, sub.len()),
            ];
            // Each further step rotates and transforms one byte of the previous value.
            // Keep string lengths bounded so even D4 answers fit the execution budget.
            if !legacy {
                for k in 2..depth {
                    code.push_str(&format!(
                        "\n{v1} = string.sub({v1}, 2) .. string.char(97 + (string.byte({v1}) + {k}) % 26)"
                    ));
                    let first = sub.remove(0) as usize;
                    sub.push((b'a' + ((first + k) % 26) as u8) as char);
                    tr.push(format!("{v1}={}", sub.as_bytes()[0]));
                }
            }
            code.push_str(&format!("\nreturn {v1} .. tostring(#{v1})"));
            (code, format!("{}{}", sub, sub.len()), tr)
        };
        let (ca, aa, tra) = build(i_a, j_a);
        let (cb, ab, trb) = build(i_b, j_a);
        let g_a = GeneratedLua {
            code: ca,
            answer: aa.clone(),
            trace: tra,
            family: "lua_builtins",
            ops: depth,
        };
        let g_b = if aa != ab {
            Some(GeneratedLua {
                code: cb,
                answer: ab,
                trace: trb,
                family: "lua_builtins",
                ops: depth,
            })
        } else {
            None
        };
        (g_a, g_b)
    } else {
        // table.insert / table.remove + ipairs accumulator
        // Two mutations, optionally a front insert, then one update per remaining item.
        let target = if legacy { 0 } else { rng.gen_range(min_ops..=max_ops) };
        let n_init = if legacy { rng.gen_range(3..=6) } else if target >= 6 { target - 4 } else { target - 2 };
        let arr: Vec<i64> = (0..n_init).map(|_| rng.gen_range(-10..=25)).collect();
        let ins_a: i64 = rng.gen_range(-8..=20);
        let ins_b: i64 = ins_a + 3;
        let rem_pos: usize = rng.gen_range(1..=n_init);
        let n_ops = if legacy { rng.gen_range(min_ops..=max_ops).clamp(2, 12) } else { target };

        let build = |ins_v: i64| -> (String, i64, Vec<String>) {
            let mut t = arr.clone();
            let mut tr: Vec<String> = Vec::with_capacity(n_init + 4);
            let mut ls = vec![format!(
                "local {} = {{{}}}",
                v0,
                arr.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")
            )];
            ls.push(format!("table.insert({}, {})", v0, ins_v));
            t.push(ins_v);
            tr.push(format!("#{}={}", v0, t.len()));
            ls.push(format!("table.remove({}, {})", v0, rem_pos));
            t.remove(rem_pos - 1);
            tr.push(format!("#{}={}", v0, t.len()));
            if n_ops >= (if legacy { 4 } else { 6 }) {
                ls.push(format!("table.insert({}, 1, {})", v0, ins_v + 1));
                t.insert(0, ins_v + 1);
                tr.push(format!("#{}={}", v0, t.len()));
            }
            let mut total: i64 = 0;
            for (idx, &v) in t.iter().enumerate() {
                total += (idx as i64 + 1) * v;
                tr.push(format!("{}={}", v2, total));
            }
            ls.push(format!("local {} = 0", v2));
            ls.push(format!("for i, {} in ipairs({}) do {} = {} + i * {} end", v1, v0, v2, v2, v1));
            ls.push(format!("return {}", v2));
            (ls.join("\n"), total, tr)
        };
        let (ca, aa, tra) = build(ins_a);
        let (cb, ab, trb) = build(ins_b);
        let g_a = GeneratedLua {
            code: ca,
            answer: aa.to_string(),
            trace: tra,
            family: "lua_builtins",
            ops: n_ops,
        };
        let g_b = if aa != ab {
            Some(GeneratedLua {
                code: cb,
                answer: ab.to_string(),
                trace: trb,
                family: "lua_builtins",
                ops: n_ops,
            })
        } else {
            None
        };
        (g_a, g_b)
    }
}

/// Family 6: Local helper functions & captured-upvalue closures invoked 1..N times.
fn gen_local_functions(rng: &mut ChaCha8Rng, min_calls: usize, max_calls: usize) -> (GeneratedLua, Option<GeneratedLua>) {
    let vs = pick_distinct_vars(rng, 4);
    let (vk, vx, vv, vfn) = (vs[0], vs[1], vs[2], vs[3]);
    let n_calls = rng.gen_range(min_calls..=max_calls).clamp(1, 5);
    let bias_a: i64 = rng.gen_range(-15..=18);
    let bias_b: i64 = bias_a + if rng.gen_bool(0.5) { 2 } else { -2 };
    let mult: i64 = rng.gen_range(2..=3);
    let mod_n: i64 = rng.gen_range(17..=47);
    let init_v: i64 = rng.gen_range(-20..=25);
    let use_mod = rng.gen_bool(0.5);

    let build = |bias: i64| -> (String, i64, Vec<String>) {
        let body = if use_mod {
            format!("return ({} * {} + {}) % {}", vx, mult, vk, mod_n)
        } else {
            format!("return {} * {} + {}", vx, mult, vk)
        };
        let mut ls = vec![
            format!("local {} = {}", vk, bias),
            format!("local function {}({}) {} end", vfn, vx, body),
            format!("local {} = {}", vv, init_v),
        ];
        let mut v = init_v;
        let mut tr: Vec<String> = Vec::with_capacity(n_calls);
        for _ in 0..n_calls {
            ls.push(format!("{} = {}({})", vv, vfn, vv));
            v = v * mult + bias;
            if use_mod {
                v = lua_mod(v, mod_n);
            }
            tr.push(format!("{}={}", vv, v));
        }
        ls.push(format!("return {}", vv));
        (ls.join("\n"), v, tr)
    };

    let (ca, aa, tra) = build(bias_a);
    let (cb, ab, trb) = build(bias_b);
    let g_a = GeneratedLua {
        code: ca,
        answer: aa.to_string(),
        trace: tra,
        family: "local_functions",
        ops: n_calls * 2,
    };
    let g_b = if aa != ab {
        Some(GeneratedLua {
            code: cb,
            answer: ab.to_string(),
            trace: trb,
            family: "local_functions",
            ops: n_calls * 2,
        })
    } else {
        None
    };
    (g_a, g_b)
}

#[cfg(test)]
pub fn generate_one_lua_exec(
    rng: &mut ChaCha8Rng,
    family_idx: usize,
    bucket: &'static str,
) -> (GeneratedLua, Option<GeneratedLua>) {
    generate_one_lua_exec_with_opts(rng, family_idx, bucket, false, false)
}

pub fn generate_one_lua_exec_with_opts(
    rng: &mut ChaCha8Rng,
    family_idx: usize,
    bucket: &'static str,
    wide: bool,
    legacy: bool,
) -> (GeneratedLua, Option<GeneratedLua>) {
    let (min_ops, max_ops, min_calls, max_calls) = match bucket {
        "D1" => (1, 2, 1, 1),
        "D2" => (3, 5, 2, 2),
        "D3" => (6, 8, 3, 3),
        _ => (9, 14, if legacy { 4 } else { 5 }, 5), // D4 OOD
    };
    match family_idx % 6 {
        0 => gen_local_state(rng, min_ops, max_ops),
        1 => gen_lua_truthiness(rng, min_ops, max_ops, wide),
        2 => gen_numeric_for(rng, min_ops.min(10), max_ops.min(10), wide),
        3 => gen_table_pointer(rng, min_ops.min(10), max_ops.min(10)),
        4 => gen_lua_builtins(rng, min_ops, max_ops, legacy),
        _ => gen_local_functions(rng, min_calls, max_calls),
    }
}

fn pick_bucket(rng: &mut ChaCha8Rng, easy_only: bool) -> &'static str {
    let r: f64 = rng.gen();
    if easy_only {
        if r < 0.35 { "D1" } else { "D2" }
    } else if r < 0.15 {
        "D1"
    } else if r < 0.55 {
        "D2"
    } else {
        "D3"
    }
}

pub fn run_lua_exec_generation(
    out_dir: &Path,
    train_bytes: usize,
    shard_bytes: usize,
    eval_per_family: usize,
    seed: u64,
    emit_trace: bool,
    legacy: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use rand::SeedableRng;

    let eval_dir = out_dir.join("eval");
    let train_easy_dir = out_dir.join("train_easy");
    let train_full_dir = out_dir.join("train_full");
    fs::create_dir_all(&eval_dir)?;
    fs::create_dir_all(&train_easy_dir)?;
    fs::create_dir_all(&train_full_dir)?;

    let mut forbidden: HashSet<u64> = HashSet::new();
    let mut rng_eval = ChaCha8Rng::seed_from_u64(seed ^ 0xA11CE_10A);

    // 1. Sealed eval splits first (val_id D1-D3, test_ood D4, val_pairs)
    let mut f_id = BufWriter::new(File::create(eval_dir.join("val_id.jsonl"))?);
    let mut f_ood = BufWriter::new(File::create(eval_dir.join("test_ood.jsonl"))?);
    let mut f_vp = BufWriter::new(File::create(eval_dir.join("val_pairs.jsonl"))?);

    for fam in 0..6 {
        let mut count_id = 0usize;
        while count_id < eval_per_family {
            let bkt = pick_bucket(&mut rng_eval, false);
            let (ga, gb_opt) = generate_one_lua_exec_with_opts(&mut rng_eval, fam, bkt, false, legacy);
            let h = hash_code(&ga.code);
            if forbidden.contains(&h) {
                continue;
            }
            forbidden.insert(h);
            let prompt = format_prompt(&mut rng_eval, &ga.code);
            let rec = LuaEvalRecord {
                code: ga.code.clone(),
                prompt: prompt.clone(),
                answer: format!(" {}", ga.answer),
                trace: if emit_trace { Some(ga.trace.clone()) } else { None },
                family: ga.family,
                bucket: bkt,
                ops: ga.ops,
                split: "val_id",
                depth_version: (!legacy).then_some(2),
            };
            serde_json::to_writer(&mut f_id, &rec)?;
            f_id.write_all(b"\n")?;
            if let Some(gb) = gb_opt {
                if count_id < eval_per_family / 2 {
                    forbidden.insert(hash_code(&gb.code));
                    let pb = format_prompt(&mut rng_eval, &gb.code);
                    let pr = PairedLuaRecord {
                        pair_id: format!("val_{}_{}", ga.family, count_id),
                        family: ga.family,
                        bucket: bkt,
                        ops: ga.ops,
                        a: PairedSide {
                            prompt,
                            answer: format!(" {}", ga.answer),
                            trace: if emit_trace { Some(ga.trace) } else { None },
                        },
                        b: PairedSide {
                            prompt: pb,
                            answer: format!(" {}", gb.answer),
                            trace: if emit_trace { Some(gb.trace) } else { None },
                        },
                    };
                    serde_json::to_writer(&mut f_vp, &pr)?;
                    f_vp.write_all(b"\n")?;
                }
            }
            count_id += 1;
        }

        let mut count_ood = 0usize;
        let mut attempts_ood = 0usize;
        while count_ood < eval_per_family {
            attempts_ood += 1;
            if attempts_ood > eval_per_family * 50 {
                return Err(format!("Exceeded max attempts generating OOD family {}", fam).into());
            }
            let (ga, _) = generate_one_lua_exec_with_opts(&mut rng_eval, fam, "D4", false, legacy);
            let h = hash_code(&ga.code);
            if forbidden.contains(&h) {
                continue;
            }
            forbidden.insert(h);
            let prompt = format_prompt(&mut rng_eval, &ga.code);
            let rec = LuaEvalRecord {
                code: ga.code,
                prompt,
                answer: format!(" {}", ga.answer),
                trace: if emit_trace { Some(ga.trace) } else { None },
                family: ga.family,
                bucket: "D4",
                ops: ga.ops,
                split: "test_ood",
                depth_version: (!legacy).then_some(2),
            };
            serde_json::to_writer(&mut f_ood, &rec)?;
            f_ood.write_all(b"\n")?;
            count_ood += 1;
        }
    }
    f_id.flush()?;
    f_ood.flush()?;
    f_vp.flush()?;

    // Helper to write a train split (75% single structured docs + 25% counterfactual pairs)
    let write_split = |dir: &Path, target_bytes: usize, easy_only: bool, split_seed: u64| -> Result<(usize, usize), Box<dyn std::error::Error>> {
        let mut rng = ChaCha8Rng::seed_from_u64(split_seed);
        let mut total_b = 0usize;
        let mut shard_idx = 0usize;
        let mut n_single = 0usize;
        let mut n_pairs = 0usize;
        let pair_file = File::create(dir.join("pairs.jsonl.zst"))?;
        let mut pair_enc = zstd::stream::Encoder::new(BufWriter::with_capacity(2 << 20, pair_file), 3)?;
        let mut line_buf = Vec::with_capacity(2048);

        while total_b < target_bytes {
            let spath = dir.join(format!("single_{:04}.jsonl.zst", shard_idx));
            let mut enc = zstd::stream::Encoder::new(BufWriter::with_capacity(4 << 20, File::create(spath)?), 3)?;
            let mut shard_b = 0usize;
            while shard_b < shard_bytes && total_b < target_bytes {
                let fam = rng.gen_range(0..6);
                let bkt = pick_bucket(&mut rng, easy_only);
                let (ga, gb_opt) = generate_one_lua_exec_with_opts(&mut rng, fam, bkt, emit_trace, legacy);
                if forbidden.contains(&hash_code(&ga.code)) {
                    continue;
                }
                if rng.gen_bool(0.25) {
                    if let Some(gb) = gb_opt {
                        if !forbidden.contains(&hash_code(&gb.code)) {
                            let pa = format_prompt(&mut rng, &ga.code);
                            let pb = format_prompt(&mut rng, &gb.code);
                            let pr = PairedLuaRecord {
                                pair_id: format!("{}_{}", if easy_only { "easy" } else { "full" }, n_pairs),
                                family: ga.family,
                                bucket: bkt,
                                ops: ga.ops,
                                a: PairedSide {
                                    prompt: pa,
                                    answer: format!(" {}", ga.answer),
                                    trace: if emit_trace { Some(ga.trace) } else { None },
                                },
                                b: PairedSide {
                                    prompt: pb,
                                    answer: format!(" {}", gb.answer),
                                    trace: if emit_trace { Some(gb.trace) } else { None },
                                },
                            };
                            line_buf.clear();
                            serde_json::to_writer(&mut line_buf, &pr)?;
                            line_buf.push(b'\n');
                            pair_enc.write_all(&line_buf)?;
                            total_b += line_buf.len();
                            shard_b += line_buf.len();
                            n_pairs += 1;
                            continue;
                        }
                    }
                }
                let prompt = format_prompt(&mut rng, &ga.code);
                let rec = StructuredLuaRecord {
                    prompt,
                    answer: format!(" {}", ga.answer),
                    trace: if emit_trace { Some(ga.trace) } else { None },
                    meta: LuaMeta {
                        source: "hula_lua_exec",
                        family: ga.family,
                        bucket: bkt,
                        ops: ga.ops,
                    },
                };
                line_buf.clear();
                serde_json::to_writer(&mut line_buf, &rec)?;
                line_buf.push(b'\n');
                enc.write_all(&line_buf)?;
                total_b += line_buf.len();
                shard_b += line_buf.len();
                n_single += 1;
            }
            enc.finish()?;
            shard_idx += 1;
        }
        pair_enc.finish()?;
        Ok((n_single, n_pairs))
    };

    let easy_bytes = (train_bytes / 4).max(1);
    let (es, ep) = write_split(&train_easy_dir, easy_bytes, true, seed ^ 0xEA57)?;
    let (fs_n, fp) = write_split(&train_full_dir, train_bytes, false, seed ^ 0xF011)?;
    eprintln!(
        "[hula-synth lua-exec] Done: val_id={} test_ood={} easy=({} single, {} pairs) full=({} single, {} pairs)",
        6 * eval_per_family,
        6 * eval_per_family,
        es,
        ep,
        fs_n,
        fp
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn test_lua_floored_div_and_mod() {
        assert_eq!(lua_idiv(7, 3), 2);
        assert_eq!(lua_mod(7, 3), 1);
        assert_eq!(lua_idiv(-7, 3), -3);
        assert_eq!(lua_mod(-7, 3), 2);
        assert_eq!(lua_idiv(7, -3), -3);
        assert_eq!(lua_mod(7, -3), -2);
    }

    #[test]
    fn test_all_six_lua_exec_families_and_pairs() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for fam in 0..6 {
            for bkt in ["D1", "D2", "D3", "D4"] {
                let mut saw_pair = false;
                for _ in 0..30 {
                    let (ga, gb_opt) = generate_one_lua_exec(&mut rng, fam, bkt);
                    assert!(!ga.code.is_empty());
                    assert!(!ga.answer.is_empty());
                    if let Some(gb) = gb_opt {
                        assert_ne!(ga.answer, gb.answer);
                        assert_ne!(ga.code, gb.code);
                        saw_pair = true;
                    }
                }
                assert!(saw_pair, "Family {} bucket {} produced no counterfactual pair", fam, bkt);
            }
        }
    }

    #[test]
    fn builtins_have_realized_depth() {
        let mut rng = ChaCha8Rng::seed_from_u64(75);
        for (bucket, low, high) in [("D1", 1, 2), ("D2", 3, 5), ("D3", 6, 8), ("D4", 9, 14)] {
            for _ in 0..512 {
                let (a, b) = generate_one_lua_exec(&mut rng, 4, bucket);
                for row in std::iter::once(a).chain(b) {
                    assert_eq!(row.ops, row.trace.len());
                    assert!((low..=high).contains(&row.ops));
                }
            }
        }
    }
}
