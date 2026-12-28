"""210 fresh, non-overlapping Lua 5.4 evaluation items (70 dev + 140 blind test)."""

from __future__ import annotations

from typing import Any


def _lua_impl_items() -> list[dict[str, Any]]:
    """30 distinct Lua 5.4 implementation tasks (first 10 -> dev, next 20 -> test)."""
    specs = [
        # --- DEV (10) ---
        (
            "clamp_ratio",
            "Write a Lua 5.4 function `clamp_ratio(num, den)` returning raw Lua code only without Markdown. Return `0` when `den <= 0`, otherwise return `num / den` clamped to `[0, 1]`.",
            "function clamp_ratio(num, den)\n  if den <= 0 then return 0 end\n  local r = num / den\n  if r < 0 then return 0 end\n  if r > 1 then return 1 end\n  return r\nend",
            "assert(clamp_ratio(3, 4) == 0.75)\nassert(clamp_ratio(-2, 5) == 0)\nassert(clamp_ratio(9, 4) == 1)\nassert(clamp_ratio(5, 0) == 0)\nassert(clamp_ratio(5, -3) == 0)",
        ),
        (
            "tide_span",
            "Write raw Lua 5.4 code only (no Markdown) defining `tide_span(heights)` for a sequence of tide readings. Return `nil` for an empty table; otherwise return `max_val - min_val`.",
            "function tide_span(heights)\n  if #heights == 0 then return nil end\n  local lo, hi = heights[1], heights[1]\n  for i = 2, #heights do\n    local h = heights[i]\n    if h < lo then lo = h end\n    if h > hi then hi = h end\n  end\n  return hi - lo\nend",
            "assert(tide_span({}) == nil)\nassert(tide_span({4}) == 0)\nassert(tide_span({-2, 5, 1, 9}) == 11)\nassert(tide_span({3.5, 1.5, 2.0}) == 2.0)",
        ),
        (
            "count_vowels_ascii",
            "Define a Lua 5.4 function `count_vowels_ascii(s)` (raw Lua code only, no fences) that counts ASCII vowels `a, e, i, o, u` case-insensitively in string `s`.",
            "function count_vowels_ascii(s)\n  local n = 0\n  for i = 1, #s do\n    local c = s:sub(i, i):lower()\n    if c == 'a' or c == 'e' or c == 'i' or c == 'o' or c == 'u' then\n      n = n + 1\n    end\n  end\n  return n\nend",
            "assert(count_vowels_ascii('') == 0)\nassert(count_vowels_ascii('rhythm') == 0)\nassert(count_vowels_ascii('AEIOUaeiou') == 10)\nassert(count_vowels_ascii('Harbor Bell 42') == 3)",
        ),
        (
            "dot_product",
            "Return only raw Lua 5.4 code without Markdown for `dot_product(a, b)`. Compute the dot product across `1 .. math.min(#a, #b)`, returning `0` if either array is empty.",
            "function dot_product(a, b)\n  local lim = #a < #b and #a or #b\n  local sum = 0\n  for i = 1, lim do\n    sum = sum + a[i] * b[i]\n  end\n  return sum\nend",
            "assert(dot_product({}, {1, 2}) == 0)\nassert(dot_product({2, -3, 4}, {5, 6, -1}) == -12)\nassert(dot_product({1, 2, 3}, {4, 5}) == 14)",
        ),
        (
            "pad_left_zeros",
            "Provide raw Lua 5.4 code only (no fences) for `pad_left_zeros(n, width)`. Format non-negative integer `n` as a decimal string left-padded with `'0'` to at least `width` characters, leaving longer numbers untouched.",
            "function pad_left_zeros(n, width)\n  local s = tostring(n)\n  if #s >= width then return s end\n  return string.rep('0', width - #s) .. s\nend",
            "assert(pad_left_zeros(7, 4) == '0007')\nassert(pad_left_zeros(0, 3) == '000')\nassert(pad_left_zeros(12345, 3) == '12345')\nassert(pad_left_zeros(9, 1) == '9')",
        ),
        (
            "drop_prefix_literal",
            "Write only raw Lua 5.4 code without Markdown defining `drop_prefix_literal(s, pref)`. If `s` begins literally with `pref` (no pattern matching), return `s` without that prefix; otherwise return `s` unchanged.",
            "function drop_prefix_literal(s, pref)\n  if pref == '' then return s end\n  if s:sub(1, #pref) == pref then\n    return s:sub(#pref + 1)\n  end\n  return s\nend",
            "assert(drop_prefix_literal('v1.2-beta', 'v1.2-') == 'beta')\nassert(drop_prefix_literal('abc', 'a.c') == 'abc')\nassert(drop_prefix_literal('dock', '') == 'dock')\nassert(drop_prefix_literal('short', 'longer') == 'short')",
        ),
        (
            "running_max",
            "Implement `running_max(xs)` in raw Lua 5.4 without fences. Return a new sequence where element `i` is the maximum of `xs[1..i]`, leaving `xs` unmodified.",
            "function running_max(xs)\n  local out = {}\n  local best = nil\n  for i = 1, #xs do\n    if best == nil or xs[i] > best then best = xs[i] end\n    out[i] = best\n  end\n  return out\nend",
            "local src = {3, 1, 5, 2, 5, -1}\nlocal r = running_max(src)\nassert(#r == 6 and r[1] == 3 and r[2] == 3 and r[3] == 5 and r[4] == 5 and r[5] == 5 and r[6] == 5)\nassert(src[2] == 1)\nassert(#running_max({}) == 0)",
        ),
        (
            "is_strictly_increasing",
            "Write raw Lua 5.4 code only without Markdown for `is_strictly_increasing(seq)`. Return `true` if every adjacent pair satisfies `seq[i] < seq[i+1]` (including empty or 1-element sequences), else `false`.",
            "function is_strictly_increasing(seq)\n  for i = 2, #seq do\n    if seq[i] <= seq[i - 1] then return false end\n  end\n  return true\nend",
            "assert(is_strictly_increasing({}) == true)\nassert(is_strictly_increasing({9}) == true)\nassert(is_strictly_increasing({-5, 0, 2, 10}) == true)\nassert(is_strictly_increasing({1, 2, 2, 3}) == false)\nassert(is_strictly_increasing({4, 3}) == false)",
        ),
        (
            "invert_unique_map",
            "Return only raw Lua 5.4 code without Markdown defining `invert_unique_map(t)`. Given a table with unique values, return a new table mapping each value back to its key AND a second return value giving the total number of entries inverted.",
            "function invert_unique_map(t)\n  local inv, count = {}, 0\n  for k, v in pairs(t) do\n    inv[v] = k\n    count = count + 1\n  end\n  return inv, count\nend",
            "local r, n = invert_unique_map({north = 1, south = 2, west = 3})\nassert(n == 3 and r[1] == 'north' and r[2] == 'south' and r[3] == 'west')\nlocal e, n0 = invert_unique_map({})\nassert(n0 == 0 and next(e) == nil)",
        ),
        (
            "split_once_literal",
            "Define `split_once_literal(text, sep)` in raw Lua 5.4 only (no Markdown). Find the first literal occurrence of non-empty `sep` in `text`. If found, return two strings: the part before and the part after `sep`; if absent, return `text, nil`.",
            "function split_once_literal(text, sep)\n  local s, e = text:find(sep, 1, true)\n  if not s then return text, nil end\n  return text:sub(1, s - 1), text:sub(e + 1)\nend",
            "local a, b = split_once_literal('kiln::420::oak', '::')\nassert(a == 'kiln' and b == '420::oak')\nlocal c, d = split_once_literal('a.b.c', '.')\nassert(c == 'a' and d == 'b.c')\nlocal e, f = split_once_literal('plain', '::')\nassert(e == 'plain' and f == nil)",
        ),
        # --- TEST (20) ---
        (
            "harmonic_mean",
            "Write raw Lua 5.4 code only without Markdown for `harmonic_mean(xs)`. For a non-empty array of positive numbers return `#xs / sum(1/x)`. Return `nil` if `xs` is empty or contains any value `<= 0`.",
            "function harmonic_mean(xs)\n  if #xs == 0 then return nil end\n  local inv = 0\n  for i = 1, #xs do\n    if xs[i] <= 0 then return nil end\n    inv = inv + 1 / xs[i]\n  end\n  return #xs / inv\nend",
            "assert(harmonic_mean({}) == nil)\nassert(harmonic_mean({2, 0, 4}) == nil)\nassert(harmonic_mean({-1, 3}) == nil)\nassert(math.abs(harmonic_mean({2, 6}) - 3) < 1e-9)\nassert(math.abs(harmonic_mean({5}) - 5) < 1e-9)",
        ),
        (
            "rotate_left",
            "Return raw Lua 5.4 code only (no fences) for `rotate_left(arr, k)` that returns a new sequence rotated left by `k` steps (`k` may be `0`, negative, or larger than `#arr`), without mutating `arr`.",
            "function rotate_left(arr, k)\n  local n = #arr\n  if n == 0 then return {} end\n  local shift = k % n\n  local out = {}\n  for i = 1, n do\n    out[i] = arr[((i - 1 + shift) % n) + 1]\n  end\n  return out\nend",
            "local a = {10, 20, 30, 40}\nlocal r = rotate_left(a, 1)\nassert(r[1] == 20 and r[2] == 30 and r[3] == 40 and r[4] == 10)\nlocal r2 = rotate_left(a, -1)\nassert(r2[1] == 40 and r2[2] == 10)\nlocal r3 = rotate_left(a, 6)\nassert(r3[1] == 30 and r3[3] == 10)\nassert(a[1] == 10 and #rotate_left({}, 3) == 0)",
        ),
        (
            "take_while_seq",
            "Write only raw Lua 5.4 code without Markdown defining `take_while_seq(xs, pred)`. Return a new array containing the leading elements of `xs` for which `pred(val)` is truthy, stopping at the first falsy result.",
            "function take_while_seq(xs, pred)\n  local out = {}\n  for i = 1, #xs do\n    if not pred(xs[i]) then break end\n    out[#out + 1] = xs[i]\n  end\n  return out\nend",
            "local r = take_while_seq({2, 4, 5, 6}, function(v) return v % 2 == 0 end)\nassert(#r == 2 and r[1] == 2 and r[2] == 4)\nassert(#take_while_seq({1, 2}, function(v) return v % 2 == 0 end) == 0)\nassert(#take_while_seq({}, function() return true end) == 0)",
        ),
        (
            "drop_suffix_literal",
            "Provide raw Lua 5.4 code only (no Markdown) for `drop_suffix_literal(s, suf)`. Remove `suf` literally from the end of `s` if present, otherwise return `s` unchanged.",
            "function drop_suffix_literal(s, suf)\n  if suf == '' or #suf > #s then return s end\n  if s:sub(#s - #suf + 1) == suf then\n    return s:sub(1, #s - #suf)\n  end\n  return s\nend",
            "assert(drop_suffix_literal('report.tar.gz', '.gz') == 'report.tar')\nassert(drop_suffix_literal('abc', '.c') == 'abc')\nassert(drop_suffix_literal('dock', '') == 'dock')\nassert(drop_suffix_literal('hi', 'hello') == 'hi')",
        ),
        (
            "sign_changes",
            "Write raw Lua 5.4 code only without fences defining `sign_changes(seq)`. Count how many adjacent non-zero numbers in `seq` switch sign (ignoring zeros when comparing to the previous non-zero value).",
            "function sign_changes(seq)\n  local changes, prev = 0, 0\n  for i = 1, #seq do\n    local v = seq[i]\n    if v ~= 0 then\n      if prev ~= 0 and (v > 0) ~= (prev > 0) then changes = changes + 1 end\n      prev = v\n    end\n  end\n  return changes\nend",
            "assert(sign_changes({}) == 0)\nassert(sign_changes({0, 3, 0, -2, -5, 0, 4}) == 2)\nassert(sign_changes({1, 2, 3}) == 0)\nassert(sign_changes({-1, 1, -1}) == 2)",
        ),
        (
            "median_of_three",
            "Define `median_of_three(a, b, c)` in raw Lua 5.4 only without Markdown. Return the middle value among three numbers without creating any tables.",
            "function median_of_three(a, b, c)\n  if a > b then a, b = b, a end\n  if b > c then b, c = c, b end\n  if a > b then a, b = b, a end\n  return b\nend",
            "assert(median_of_three(3, 1, 2) == 2)\nassert(median_of_three(5, 5, 1) == 5)\nassert(median_of_three(-9, -2, -5) == -5)\nassert(median_of_three(7, 7, 7) == 7)",
        ),
        (
            "prefix_sums",
            "Return only raw Lua 5.4 code (no Markdown) for `prefix_sums(nums)`. Return a fresh sequence of cumulative sums without altering `nums`.",
            "function prefix_sums(nums)\n  local out, acc = {}, 0\n  for i = 1, #nums do\n    acc = acc + nums[i]\n    out[i] = acc\n  end\n  return out\nend",
            "local s = {4, -1, 3, 2}\nlocal p = prefix_sums(s)\nassert(#p == 4 and p[1] == 4 and p[2] == 3 and p[3] == 6 and p[4] == 8)\nassert(s[2] == -1 and #prefix_sums({}) == 0)",
        ),
        (
            "find_last_index",
            "Write raw Lua 5.4 code only without Markdown for `find_last_index(xs, target)`. Return the highest 1-based index `i` where `xs[i] == target`, or `nil` if absent.",
            "function find_last_index(xs, target)\n  for i = #xs, 1, -1 do\n    if xs[i] == target then return i end\n  end\n  return nil\nend",
            "assert(find_last_index({'k', 'm', 'k', 'n'}, 'k') == 3)\nassert(find_last_index({1, 2, 3}, 9) == nil)\nassert(find_last_index({false, true, false}, false) == 3)",
        ),
        (
            "interleave_two",
            "Implement `interleave_two(a, b)` in raw Lua 5.4 only without fences. Return a new sequence alternating `a[1], b[1], a[2], b[2], ...` and appending any remaining tail from the longer input.",
            "function interleave_two(a, b)\n  local out = {}\n  local lim = #a > #b and #a or #b\n  for i = 1, lim do\n    if i <= #a then out[#out + 1] = a[i] end\n    if i <= #b then out[#out + 1] = b[i] end\n  end\n  return out\nend",
            "local r = interleave_two({1, 3, 5, 7}, {2, 4})\nassert(#r == 6 and r[1] == 1 and r[2] == 2 and r[3] == 3 and r[4] == 4 and r[5] == 5 and r[6] == 7)\nlocal r2 = interleave_two({}, {'x', 'y'})\nassert(#r2 == 2 and r2[1] == 'x' and r2[2] == 'y')",
        ),
        (
            "ascii_caesar",
            "Return raw Lua 5.4 code only without Markdown defining `ascii_caesar(text, shift)`. Shift ASCII lowercase letters `'a'..'z'` and uppercase `'A'..'Z'` cyclically by integer `shift` (positive or negative), leaving all other bytes unchanged.",
            "function ascii_caesar(text, shift)\n  local out = {}\n  for i = 1, #text do\n    local b = text:byte(i)\n    if b >= 65 and b <= 90 then\n      out[i] = string.char(65 + ((b - 65 + shift) % 26))\n    elseif b >= 97 and b <= 122 then\n      out[i] = string.char(97 + ((b - 97 + shift) % 26))\n    else\n      out[i] = text:sub(i, i)\n    end\n  end\n  return table.concat(out)\nend",
            "assert(ascii_caesar('Abz-9!', 2) == 'Cdb-9!')\nassert(ascii_caesar('Cdb-9!', -2) == 'Abz-9!')\nassert(ascii_caesar('Lua 5.4', 26) == 'Lua 5.4')",
        ),
        (
            "parse_kv_line",
            "Write raw Lua 5.4 code only (no fences) for `parse_kv_line(line)` splitting a semicolon-separated string of `key=value` pairs into a table. Trim leading/trailing spaces around keys and values; skip empty segments and segments without `'='`.",
            "function parse_kv_line(line)\n  local out = {}\n  for seg in (line .. ';'):gmatch('(.-);') do\n    local eq = seg:find('=', 1, true)\n    if eq then\n      local k = seg:sub(1, eq - 1):match('^%s*(.-)%s*$')\n      local v = seg:sub(eq + 1):match('^%s*(.-)%s*$')\n      if k ~= '' then out[k] = v end\n    end\n  end\n  return out\nend",
            "local t = parse_kv_line(' dock = B4 ; tide = 2.1 ; ; bad ; note=a=b ')\nassert(t.dock == 'B4' and t.tide == '2.1' and t.note == 'a=b' and t.bad == nil)\nassert(next(parse_kv_line('')) == nil)",
        ),
        (
            "table_key_diff",
            "Define `table_key_diff(a, b)` in raw Lua 5.4 only without Markdown. Return a sorted array of string keys that exist in `a` (`a[k] ~= nil`) and do not exist in `b` (`b[k] == nil`).",
            "function table_key_diff(a, b)\n  local out = {}\n  for k in pairs(a) do\n    if b[k] == nil then out[#out + 1] = k end\n  end\n  table.sort(out)\n  return out\nend",
            "local r = table_key_diff({zeta = 1, alpha = false, beta = 2}, {beta = 9})\nassert(#r == 2 and r[1] == 'alpha' and r[2] == 'zeta')\nassert(#table_key_diff({x = 1}, {x = false}) == 0)",
        ),
        (
            "lcm_pair",
            "Write raw Lua 5.4 code only without Markdown for `lcm_pair(a, b)` computing the non-negative least common multiple of two integers `a` and `b` (`0` if either input is `0`).",
            "function lcm_pair(a, b)\n  a, b = math.abs(a), math.abs(b)\n  if a == 0 or b == 0 then return 0 end\n  local x, y = a, b\n  while y ~= 0 do x, y = y, x % y end\n  return (a // x) * b\nend",
            "assert(lcm_pair(12, 18) == 36)\nassert(lcm_pair(-6, 8) == 24)\nassert(lcm_pair(0, 9) == 0)\nassert(lcm_pair(7, 5) == 35)",
        ),
        (
            "collapse_runs",
            "Return only raw Lua 5.4 code without fences for `collapse_runs(seq)` returning a new array with consecutive identical elements collapsed to a single occurrence, preserving original order.",
            "function collapse_runs(seq)\n  local out = {}\n  for i = 1, #seq do\n    if i == 1 or seq[i] ~= seq[i - 1] then\n      out[#out + 1] = seq[i]\n    end\n  end\n  return out\nend",
            "local r = collapse_runs({1, 1, 2, 2, 2, 1, 3, 3})\nassert(#r == 4 and r[1] == 1 and r[2] == 2 and r[3] == 1 and r[4] == 3)\nassert(#collapse_runs({}) == 0)",
        ),
        (
            "weighted_average",
            "Implement `weighted_average(vals, weights)` in raw Lua 5.4 only (no Markdown). Compute `sum(vals[i]*weights[i]) / sum(weights[i])` over `1..#vals`; return `nil` if lengths differ, inputs are empty, or total weight is `<= 0`.",
            "function weighted_average(vals, weights)\n  if #vals == 0 or #vals ~= #weights then return nil end\n  local num, den = 0, 0\n  for i = 1, #vals do\n    num = num + vals[i] * weights[i]\n    den = den + weights[i]\n  end\n  if den <= 0 then return nil end\n  return num / den\nend",
            "assert(weighted_average({10, 20}, {1, 3}) == 17.5)\nassert(weighted_average({}, {}) == nil)\nassert(weighted_average({1, 2}, {1}) == nil)\nassert(weighted_average({5, 6}, {0, 0}) == nil)",
        ),
        (
            "flatten_one_level",
            "Write raw Lua 5.4 code only without Markdown for `flatten_one_level(items)`. Return a fresh sequence where each element that is a table has its `1..#elem` entries appended, while non-table elements are appended directly.",
            "function flatten_one_level(items)\n  local out = {}\n  for i = 1, #items do\n    local v = items[i]\n    if type(v) == 'table' then\n      for j = 1, #v do out[#out + 1] = v[j] end\n    else\n      out[#out + 1] = v\n    end\n  end\n  return out\nend",
            "local r = flatten_one_level({1, {2, 3}, {}, 4, {false}})\nassert(#r == 5 and r[1] == 1 and r[2] == 2 and r[3] == 3 and r[4] == 4 and r[5] == false)",
        ),
        (
            "is_palindrome_alnum",
            "Provide raw Lua 5.4 code only (no fences) for `is_palindrome_alnum(s)`. Ignore all non-alphanumeric ASCII characters and case, returning `true` if the remaining characters read the same forward and backward.",
            "function is_palindrome_alnum(s)\n  local clean = s:lower():gsub('[^%w]', '')\n  return clean == clean:reverse()\nend",
            "assert(is_palindrome_alnum('A man, a plan, a canal: Panama!') == true)\nassert(is_palindrome_alnum('12321') == true)\nassert(is_palindrome_alnum('harbor') == false)\nassert(is_palindrome_alnum('!!!') == true)",
        ),
        (
            "deep_equal_seq",
            "Define `deep_equal_seq(a, b)` in raw Lua 5.4 only without Markdown. Recursively compare two values that may be primitives or nested sequences (arrays), returning `true` iff they have identical structure and values.",
            "function deep_equal_seq(a, b)\n  if type(a) ~= type(b) then return false end\n  if type(a) ~= 'table' then return a == b end\n  if #a ~= #b then return false end\n  for i = 1, #a do\n    if not deep_equal_seq(a[i], b[i]) then return false end\n  end\n  return true\nend",
            "assert(deep_equal_seq({1, {2, {3}}}, {1, {2, {3}}}) == true)\nassert(deep_equal_seq({1, {2}}, {1, {3}}) == false)\nassert(deep_equal_seq({1, 2}, {1, 2, 3}) == false)\nassert(deep_equal_seq(5, '5') == false)",
        ),
        (
            "second_largest",
            "Write raw Lua 5.4 code only without Markdown for `second_largest(nums)`. Return the second largest distinct numeric value in `nums`, or `nil` if fewer than two distinct values exist.",
            "function second_largest(nums)\n  local first, second = nil, nil\n  for i = 1, #nums do\n    local v = nums[i]\n    if first == nil or v > first then\n      if first ~= nil then second = first end\n      first = v\n    elseif v < first and (second == nil or v > second) then\n      second = v\n    end\n  end\n  return second\nend",
            "assert(second_largest({5, 9, 9, 3, 7}) == 7)\nassert(second_largest({-10, -2, -5}) == -5)\nassert(second_largest({4, 4, 4}) == nil)\nassert(second_largest({}) == nil)",
        ),
        (
            "make_ring_buffer",
            "Return only raw Lua 5.4 code without Markdown defining `make_ring_buffer(cap)`. Return a table with methods `push(v)` (appends `v`, evicting the oldest element when full) and `items()` (returns a fresh ordered array from oldest to newest).",
            "function make_ring_buffer(cap)\n  local buf = {}\n  return {\n    push = function(v)\n      if cap <= 0 then return end\n      if #buf == cap then table.remove(buf, 1) end\n      buf[#buf + 1] = v\n    end,\n    items = function()\n      local out = {}\n      for i = 1, #buf do out[i] = buf[i] end\n      return out\n    end,\n  }\nend",
            "local rb = make_ring_buffer(3)\nrb.push('a'); rb.push('b'); rb.push('c'); rb.push('d')\nlocal it = rb.items()\nassert(#it == 3 and it[1] == 'b' and it[2] == 'c' and it[3] == 'd')\nit[1] = 'mutated'\nassert(rb.items()[1] == 'b')",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (entry, user, ref, tests) in enumerate(specs):
        split = "dev" if idx < 10 else "test"
        num = idx + 1 if split == "dev" else idx - 9
        tag = "D" if split == "dev" else "T"
        rows.append(
            {
                "id": f"EV1-LUA-I-{tag}{num:02d}",
                "family_id": f"EV1-LUA-I-{tag}{num:02d}",
                "dataset": "lua",
                "split": split,
                "primary_intent": "implement",
                "output_format": "code",
                "entry_name": entry,
                "messages": [{"role": "user", "content": user}],
                "reference_answer": ref,
                "tests": tests,
            }
        )
    return rows


def _lua_fix_items() -> list[dict[str, Any]]:
    """30 distinct Lua 5.4 bug-fix tasks (10 dev + 20 test). Alternate raw code & sentence+code."""
    specs = [
        # (entry, buggy_code, request_text, fixed_code, explain_sentence, tests)
        # --- DEV (10) ---
        (
            "sum_evens",
            "function sum_evens(xs)\n  local total = 0\n  for i = 1, #xs - 1 do\n    if xs[i] % 2 == 0 then total = total + xs[i] end\n  end\n  return total\nend",
            "This function misses the last element when summing even integers. Fix `sum_evens(xs)`.",
            "function sum_evens(xs)\n  local total = 0\n  for i = 1, #xs do\n    if xs[i] % 2 == 0 then total = total + xs[i] end\n  end\n  return total\nend",
            "Loop through `#xs` instead of `#xs - 1` so the final element is included.",
            "assert(sum_evens({1, 2, 3, 4}) == 6)\nassert(sum_evens({8}) == 8)\nassert(sum_evens({}) == 0)",
        ),
        (
            "resolve_setting",
            "function resolve_setting(primary, secondary, key)\n  local v = primary[key] or secondary[key]\n  return v\nend",
            "`resolve_setting` skips an explicit `false` in `primary` and falls through to `secondary`. Fix it so `primary[key]` wins whenever `primary[key] ~= nil`.",
            "function resolve_setting(primary, secondary, key)\n  if primary[key] ~= nil then return primary[key] end\n  return secondary[key]\nend",
            "Test `primary[key] ~= nil` explicitly so an explicit `false` override in `primary` is not ignored.",
            "assert(resolve_setting({tls = false}, {tls = true}, 'tls') == false)\nassert(resolve_setting({}, {tls = true}, 'tls') == true)\nassert(resolve_setting({n = 0}, {n = 9}, 'n') == 0)",
        ),
        (
            "replace_stars",
            "function replace_stars(s, repl)\n  return s:gsub('*', repl)\nend",
            "`replace_stars` tries to replace literal `*` characters with `repl` and return only the resulting string, but `*` is unescaped and `gsub` returns two values. Fix it.",
            "function replace_stars(s, repl)\n  local safe = repl:gsub('%%', '%%%%')\n  local out = s:gsub('%*', safe)\n  return out\nend",
            "Escape `%*` in the pattern and `%` in `repl`, and return only the substituted string.",
            "assert(replace_stars('a*b*c', '-') == 'a-b-c')\nassert(replace_stars('x*y', '10%') == 'x10%y')\nassert(select('#', replace_stars('a*b', 'c')) == 1)",
        ),
        (
            "make_deck",
            "local shared_cards = {}\nfunction make_deck(label)\n  return {label = label, cards = shared_cards}\nend",
            "Every deck created by `make_deck(label)` accidentally shares the same `cards` table. Fix it so each deck gets its own empty `cards` table.",
            "function make_deck(label)\n  return {label = label, cards = {}}\nend",
            "Allocate a fresh `{}` table inside `make_deck` so separate decks do not share card storage.",
            "local a, b = make_deck('north'), make_deck('south')\ntable.insert(a.cards, 'ace')\nassert(#a.cards == 1 and #b.cards == 0)",
        ),
        (
            "prune_negatives",
            "function prune_negatives(xs)\n  for i = 1, #xs do\n    if xs[i] and xs[i] < 0 then table.remove(xs, i) end\n  end\n  return xs\nend",
            "Removing negative numbers in place skips adjacent negatives when shifting indices. Fix `prune_negatives(xs)` so all negative numbers are removed in place.",
            "function prune_negatives(xs)\n  for i = #xs, 1, -1 do\n    if xs[i] < 0 then table.remove(xs, i) end\n  end\n  return xs\nend",
            "Iterate backward from `#xs` down to `1` so removing an element does not shift unvisited indices.",
            "local a = {-1, -2, 3, -4, -5, 6}\nprune_negatives(a)\nassert(#a == 2 and a[1] == 3 and a[2] == 6)",
        ),
        (
            "find_tag_span",
            "function find_tag_span(text, tag)\n  local s, e = text:find(tag)\n  return s, e\nend",
            "`find_tag_span` treats pattern characters like `[`, `-`, or `%` inside `tag` as Lua patterns instead of literal text. Fix it so it returns the literal start and end positions (or `nil`).",
            "function find_tag_span(text, tag)\n  if tag == '' then return nil end\n  local s, e = text:find(tag, 1, true)\n  return s, e\nend",
            "Enable plain literal search with `text:find(tag, 1, true)` and return `nil` for an empty `tag`.",
            "local s, e = find_tag_span('bay [a-1] ok', '[a-1]')\nassert(s == 5 and e == 9)\nassert(find_tag_span('abc', 'a.c') == nil)\nassert(find_tag_span('abc', '') == nil)",
        ),
        (
            "max_temp",
            "function max_temp(readings)\n  local best = 0\n  for i = 1, #readings do\n    if readings[i] > best then best = readings[i] end\n  end\n  return best\nend",
            "`max_temp(readings)` fails when all temperatures are below zero and should return `nil` on empty input. Fix it.",
            "function max_temp(readings)\n  if #readings == 0 then return nil end\n  local best = readings[1]\n  for i = 2, #readings do\n    if readings[i] > best then best = readings[i] end\n  end\n  return best\nend",
            "Initialize `best` from `readings[1]` after guarding against empty tables so negative readings are handled accurately.",
            "assert(max_temp({-12, -4, -9}) == -4)\nassert(max_temp({}) == nil)\nassert(max_temp({2, 8, 5}) == 8)",
        ),
        (
            "word_counts",
            "function word_counts(words)\n  local m = {}\n  for i = 1, #words do\n    local w = words[i]\n    m[w] = m[w] + 1\n  end\n  return m\nend",
            "`word_counts(words)` crashes with an attempt to perform arithmetic on a nil value on the first sighting of a word. Fix it.",
            "function word_counts(words)\n  local m = {}\n  for i = 1, #words do\n    local w = words[i]\n    m[w] = (m[w] or 0) + 1\n  end\n  return m\nend",
            "Default missing counts to `0` using `(m[w] or 0) + 1` before incrementing.",
            "local c = word_counts({'oak', 'pine', 'oak'})\nassert(c.oak == 2 and c.pine == 1)\nassert(next(word_counts({})) == nil)",
        ),
        (
            "clone_matrix_add",
            "function clone_matrix_add(grid, delta)\n  local out = {}\n  for i = 1, #grid do\n    out[i] = grid[i]\n    for j = 1, #out[i] do out[i][j] = out[i][j] + delta end\n  end\n  return out\nend",
            "`clone_matrix_add(grid, delta)` aliases each row so adding `delta` mutates the original `grid`. Fix it to allocate fresh rows without mutating `grid`.",
            "function clone_matrix_add(grid, delta)\n  local out = {}\n  for i = 1, #grid do\n    local row = {}\n    for j = 1, #grid[i] do row[j] = grid[i][j] + delta end\n    out[i] = row\n  end\n  return out\nend",
            "Create a new inner table per row before adding `delta` so the input matrix stays untouched.",
            "local g = {{1, 2}, {3, 4}}\nlocal c = clone_matrix_add(g, 10)\nassert(g[1][1] == 1 and c[1][1] == 11 and c[2][2] == 14)",
        ),
        (
            "slice_tail",
            "function slice_tail(s, n)\n  if n <= 0 then return '' end\n  return s:sub(#s - n)\nend",
            "`slice_tail(s, n)` returns `n + 1` characters instead of the last `n` characters when `n < #s`. Fix the off-by-one bug.",
            "function slice_tail(s, n)\n  if n <= 0 then return '' end\n  if n >= #s then return s end\n  return s:sub(#s - n + 1)\nend",
            "Start the slice at `#s - n + 1` and return `s` whole when `n >= #s`.",
            "assert(slice_tail('harbor', 3) == 'bor')\nassert(slice_tail('hi', 5) == 'hi')\nassert(slice_tail('abc', 0) == '')",
        ),
        # --- TEST (20) ---
        (
            "page_count",
            "function page_count(total_items, per_page)\n  return total_items // per_page\nend",
            "`page_count` rounds down instead of rounding up to full pages (returning `0` when `total_items == 0`). Fix it.",
            "function page_count(total_items, per_page)\n  if total_items <= 0 then return 0 end\n  return (total_items + per_page - 1) // per_page\nend",
            "Use ceiling integer division `(total_items + per_page - 1) // per_page` with a zero guard.",
            "assert(page_count(0, 10) == 0)\nassert(page_count(10, 10) == 1)\nassert(page_count(11, 10) == 2)\nassert(page_count(25, 4) == 7)",
        ),
        (
            "rank_boats",
            "function rank_boats(boats)\n  local res = {}\n  for i = 1, #boats do res[i] = {name = boats[i].name, knots = boats[i].knots} end\n  table.sort(res, function(a, b) return a.knots >= b.knots end)\n  return res\nend",
            "`rank_boats` uses a non-strict `>=` comparator that crashes on tied speeds. Fix it to sort descending by `knots` and break ties ascending by `name`.",
            "function rank_boats(boats)\n  local res = {}\n  for i = 1, #boats do res[i] = {name = boats[i].name, knots = boats[i].knots} end\n  table.sort(res, function(a, b)\n    if a.knots ~= b.knots then return a.knots > b.knots end\n    return a.name < b.name\n  end)\n  return res\nend",
            "Replace `>=` with strict `>` on `knots` and fall back to `a.name < b.name` on ties.",
            "local r = rank_boats({{name='Tern', knots=12}, {name='Alba', knots=12}, {name='Gull', knots=15}})\nassert(r[1].name == 'Gull' and r[2].name == 'Alba' and r[3].name == 'Tern')",
        ),
        (
            "try_default",
            "function try_default(fn, fallback)\n  local ok, res = pcall(fn)\n  if not ok or not res then return fallback end\n  return res\nend",
            "`try_default(fn, fallback)` wrongly replaces a valid `false` return from `fn()` with `fallback`. Fix it so `fallback` is returned only when `fn()` raises an error.",
            "function try_default(fn, fallback)\n  local ok, res = pcall(fn)\n  if not ok then return fallback end\n  return res\nend",
            "Return `fallback` only when `not ok` so legitimate `false` or `nil` results from `fn()` are preserved.",
            "assert(try_default(function() return false end, true) == false)\nassert(try_default(function() error('fail', 0) end, 'safe') == 'safe')\nassert(try_default(function() return 7 end, 0) == 7)",
        ),
        (
            "count_above",
            "function count_above(xs, limit)\n  local n\n  for i = 1, #xs do\n    n = 0\n    if xs[i] > limit then n = n + 1 end\n  end\n  return n or 0\nend",
            "`count_above` resets its counter on every iteration instead of accumulating. Fix it.",
            "function count_above(xs, limit)\n  local n = 0\n  for i = 1, #xs do\n    if xs[i] > limit then n = n + 1 end\n  end\n  return n\nend",
            "Initialize `n = 0` once before the loop instead of resetting it on each element.",
            "assert(count_above({1, 5, 8, 2, 9}, 4) == 3)\nassert(count_above({}, 4) == 0)\nassert(count_above({4, 3}, 4) == 0)",
        ),
        (
            "memo_bool",
            "function memo_bool(fn)\n  local cache = {}\n  return function(k)\n    if not cache[k] then cache[k] = fn(k) end\n    return cache[k]\n  end\nend",
            "`memo_bool` recomputes `fn(k)` whenever the cached result is `false`. Fix it so `false` is cached too.",
            "function memo_bool(fn)\n  local cache = {}\n  return function(k)\n    if cache[k] == nil then cache[k] = fn(k) end\n    return cache[k]\n  end\nend",
            "Check `cache[k] == nil` rather than `not cache[k]` so cached `false` results are not recomputed.",
            "local calls = 0\nlocal f = memo_bool(function(k) calls = calls + 1; return k == 'yes' end)\nassert(f('no') == false and f('no') == false and calls == 1)\nassert(f('yes') == true and calls == 2)",
        ),
        (
            "unique_order",
            "function unique_order(xs)\n  local seen, out = {}, {}\n  for i = 1, #xs do\n    if not seen[xs[i]] then\n      out[#out + 1] = xs[i]\n    end\n  end\n  return out\nend",
            "`unique_order` forgets to record seen items in `seen`, so duplicates remain. Fix it.",
            "function unique_order(xs)\n  local seen, out = {}, {}\n  for i = 1, #xs do\n    local v = xs[i]\n    if not seen[v] then\n      seen[v] = true\n      out[#out + 1] = v\n    end\n  end\n  return out\nend",
            "Mark `seen[v] = true` whenever an item is first appended to `out`.",
            "local r = unique_order({'b', 'a', 'b', 'c', 'a'})\nassert(#r == 3 and r[1] == 'b' and r[2] == 'a' and r[3] == 'c')",
        ),
        (
            "build_adders",
            "function build_adders(n)\n  local fns = {}\n  local k = 0\n  for i = 1, n do\n    k = i\n    fns[i] = function(x) return x + k end\n  end\n  return fns\nend",
            "Every closure returned by `build_adders(n)` captures the same mutated upvalue `k`, so all add `n`. Fix it so `fns[i](x)` returns `x + i`.",
            "function build_adders(n)\n  local fns = {}\n  for i = 1, n do\n    fns[i] = function(x) return x + i end\n  end\n  return fns\nend",
            "Capture the loop variable `i` directly, which Lua allocates per iteration, rather than a shared outer local `k`.",
            "local f = build_adders(3)\nassert(f[1](10) == 11 and f[2](10) == 12 and f[3](10) == 13)",
        ),
        (
            "parse_nonneg",
            "function parse_nonneg(s)\n  local n = tonumber(s)\n  if n or n >= 0 then return n end\n  return nil\nend",
            "`parse_nonneg` crashes on non-numeric strings and accepts negative numbers due to wrong `or`/`and` logic. Fix it to return `n` only when `n` is a number `>= 0`.",
            "function parse_nonneg(s)\n  local n = tonumber(s)\n  if n and n >= 0 then return n end\n  return nil\nend",
            "Replace `or` with `and` so `n >= 0` is only evaluated when `tonumber(s)` succeeded.",
            "assert(parse_nonneg('0') == 0)\nassert(parse_nonneg('42') == 42)\nassert(parse_nonneg('-3') == nil)\nassert(parse_nonneg('abc') == nil)",
        ),
        (
            "reverse_copy",
            "function reverse_copy(xs)\n  local out = {}\n  for i = 0, #xs - 1 do\n    out[i] = xs[#xs - i]\n  end\n  return out\nend",
            "`reverse_copy` writes starting at index `0`, so the first reversed element is lost from the 1-based sequence. Fix it to produce a 1-based reversed copy.",
            "function reverse_copy(xs)\n  local out = {}\n  for i = #xs, 1, -1 do\n    out[#out + 1] = xs[i]\n  end\n  return out\nend",
            "Append elements from `#xs` down to `1` into 1-based indices so the first reversed element is stored at `out[1]`.",
            "local r = reverse_copy({'p', 'q', 'r'})\nassert(#r == 3 and r[1] == 'r' and r[2] == 'q' and r[3] == 'p')\nassert(#reverse_copy({}) == 0)",
        ),
        (
            "total_with_tax",
            "acc_tax = 0\nfunction total_with_tax(prices, rate)\n  for i = 1, #prices do acc_tax = acc_tax + prices[i] * (1 + rate) end\n  return acc_tax\nend",
            "`total_with_tax` leaks state across calls via global `acc_tax`. Fix it so each call computes only the taxed total of `prices`.",
            "function total_with_tax(prices, rate)\n  local acc_tax = 0\n  for i = 1, #prices do acc_tax = acc_tax + prices[i] * (1 + rate) end\n  return acc_tax\nend",
            "Make `acc_tax` local inside `total_with_tax` so previous calls do not carry over.",
            "assert(math.abs(total_with_tax({10, 20}, 0.1) - 33) < 1e-9)\nassert(math.abs(total_with_tax({5}, 0.2) - 6) < 1e-9)",
        ),
        (
            "first_matching",
            "function first_matching(xs, pred)\n  local found = nil\n  for i = 1, #xs do\n    if pred(xs[i]) then found = xs[i] end\n  end\n  return found\nend",
            "`first_matching` returns the *last* match instead of the *first* match. Fix it.",
            "function first_matching(xs, pred)\n  for i = 1, #xs do\n    if pred(xs[i]) then return xs[i] end\n  end\n  return nil\nend",
            "Return `xs[i]` immediately upon the first truthy predicate result instead of continuing the loop.",
            "assert(first_matching({3, 8, 12, 15}, function(x) return x > 5 end) == 8)\nassert(first_matching({1, 2}, function(x) return x > 5 end) == nil)",
        ),
        (
            "index_by_code",
            "function index_by_code(records)\n  local out = {}\n  for _, rec in ipairs(records) do\n    out[#out + 1] = rec.code\n  end\n  return out\nend",
            "`index_by_code` builds an array of codes instead of mapping each record's `code` string to its `label`. Fix it.",
            "function index_by_code(records)\n  local out = {}\n  for _, rec in ipairs(records) do\n    out[rec.code] = rec.label\n  end\n  return out\nend",
            "Store `out[rec.code] = rec.label` instead of appending codes to array positions.",
            "local m = index_by_code({{code='B1', label='North'}, {code='B2', label='South'}})\nassert(m.B1 == 'North' and m.B2 == 'South' and m[1] == nil)",
        ),
        (
            "repeat_join",
            "function repeat_join(word, n, sep)\n  local s = ''\n  for i = 1, n do\n    s = s .. word .. sep\n  end\n  return s\nend",
            "`repeat_join` leaves a trailing `sep` at the end. Fix it so `sep` appears only between repetitions, returning `''` when `n <= 0`.",
            "function repeat_join(word, n, sep)\n  if n <= 0 then return '' end\n  local parts = {}\n  for i = 1, n do parts[i] = word end\n  return table.concat(parts, sep)\nend",
            "Collect `n` copies in a table and join them with `table.concat(parts, sep)` so no trailing separator is appended.",
            "assert(repeat_join('go', 3, '-') == 'go-go-go')\nassert(repeat_join('go', 1, '-') == 'go')\nassert(repeat_join('go', 0, '-') == '')",
        ),
        (
            "in_closed_range",
            "function in_closed_range(x, lo, hi)\n  return x > lo and x < hi\nend",
            "`in_closed_range` excludes both endpoints `lo` and `hi`. Fix it to be inclusive on both ends.",
            "function in_closed_range(x, lo, hi)\n  return x >= lo and x <= hi\nend",
            "Use `>=` and `<=` so values equal to `lo` or `hi` are included.",
            "assert(in_closed_range(5, 5, 10) == true)\nassert(in_closed_range(10, 5, 10) == true)\nassert(in_closed_range(4, 5, 10) == false)\nassert(in_closed_range(11, 5, 10) == false)",
        ),
        (
            "format_pair",
            "function format_pair(a, b)\n  print(tostring(a) .. ':' .. tostring(b))\nend",
            "`format_pair` prints the string instead of returning it. Fix it to return the formatted string.",
            "function format_pair(a, b)\n  return tostring(a) .. ':' .. tostring(b)\nend",
            "Replace `print(...)` with `return ...` so callers receive the formatted string.",
            "assert(format_pair('bay', 7) == 'bay:7')\nassert(format_pair(true, 0) == 'true:0')",
        ),
        (
            "count_true_flags",
            "function count_true_flags(flags)\n  local c = 0\n  for i = 1, #flags do\n    if flags[i] ~= nil then c = c + 1 end\n  end\n  return c\nend",
            "`count_true_flags` counts `false` entries because `false ~= nil`. Fix it to count only `true` values.",
            "function count_true_flags(flags)\n  local c = 0\n  for i = 1, #flags do\n    if flags[i] == true then c = c + 1 end\n  end\n  return c\nend",
            "Compare `flags[i] == true` so `false` entries are not counted.",
            "assert(count_true_flags({true, false, true, false}) == 2)\nassert(count_true_flags({false, false}) == 0)",
        ),
        (
            "merge_defaults",
            "function merge_defaults(opts, defaults)\n  for k, v in pairs(defaults) do\n    if opts[k] == nil then opts[k] = v end\n  end\n  return opts\nend",
            "`merge_defaults` mutates `opts` in place instead of returning a fresh merged table. Fix it without mutating either input.",
            "function merge_defaults(opts, defaults)\n  local out = {}\n  for k, v in pairs(defaults) do out[k] = v end\n  for k, v in pairs(opts) do out[k] = v end\n  return out\nend",
            "Copy `defaults` and then `opts` into a fresh `out` table so neither input table is mutated.",
            "local o = {retries = 0, cache = false}\nlocal d = {retries = 3, cache = true, host = 'local'}\nlocal m = merge_defaults(o, d)\nassert(m.retries == 0 and m.cache == false and m.host == 'local')\nassert(o.host == nil)",
        ),
        (
            "split_csv_simple",
            "function split_csv_simple(s)\n  local out = {}\n  for part in s:gmatch('[^,]+') do\n    out[#out + 1] = part\n  end\n  return out\nend",
            "`split_csv_simple` drops empty fields like the middle field in `'a,,c'` or a trailing empty field in `'a,'`. Fix it to preserve empty fields (returning `{}` for `''`).",
            "function split_csv_simple(s)\n  if s == '' then return {} end\n  local out = {}\n  for part in (s .. ','):gmatch('(.-),') do\n    out[#out + 1] = part\n  end\n  return out\nend",
            "Append a sentinel comma and match `(.-),` lazily so empty fields are preserved.",
            "local r = split_csv_simple('a,,c,')\nassert(#r == 4 and r[1] == 'a' and r[2] == '' and r[3] == 'c' and r[4] == '')\nassert(#split_csv_simple('') == 0)",
        ),
        (
            "pack_values",
            "function pack_values(...)\n  return {...}\nend",
            "`pack_values(...)` drops trailing `nil` length information so `#pack_values(1, nil, 3, nil)` is unreliable. Fix it to return a packed table with `.n` set via `table.pack`.",
            "function pack_values(...)\n  return table.pack(...)\nend",
            "Use `table.pack(...)` so the exact argument count including embedded and trailing `nil`s is stored in `.n`.",
            "local p = pack_values(1, nil, 3, nil)\nassert(p.n == 4 and p[1] == 1 and p[2] == nil and p[3] == 3 and p[4] == nil)\nassert(pack_values().n == 0)",
        ),
        (
            "trim_ascii",
            "function trim_ascii(s)\n  return s:gsub('%s+', '')\nend",
            "`trim_ascii(s)` deletes spaces inside the string instead of only leading and trailing whitespace. Fix it and return only the trimmed string.",
            "function trim_ascii(s)\n  return (s:match('^%s*(.-)%s*$'))\nend",
            "Match only the interior substring with `^%s*(.-)%s*$` so internal spaces remain intact.",
            "assert(trim_ascii('  blue heron  ') == 'blue heron')\nassert(trim_ascii('\\t\\n ') == '')\nassert(select('#', trim_ascii(' ok ')) == 1)",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (entry, buggy, desc, fixed, sentence, tests) in enumerate(specs):
        split = "dev" if idx < 10 else "test"
        num = idx + 1 if split == "dev" else idx - 9
        tag = "D" if split == "dev" else "T"
        is_mixed = (idx % 2 == 1)
        if is_mixed:
            fmt_instr = "Reply with one concise explanatory sentence followed by exactly one fenced `lua` block."
            ref = f"{sentence}\n```lua\n{fixed}\n```"
            out_fmt = "sentence_and_code"
        else:
            fmt_instr = "Return only the raw Lua 5.4 replacement code without Markdown."
            ref = fixed
            out_fmt = "code"
        user = f"{desc} {fmt_instr}\n\n```lua\n{buggy}\n```"
        rows.append(
            {
                "id": f"EV1-LUA-F-{tag}{num:02d}",
                "family_id": f"EV1-LUA-F-{tag}{num:02d}",
                "dataset": "lua",
                "split": split,
                "primary_intent": "fix",
                "output_format": out_fmt,
                "entry_name": entry,
                "messages": [{"role": "user", "content": user}],
                "reference_answer": ref,
                "tests": tests,
                "buggy_code": buggy,
            }
        )
    return rows


def _lua_edit_items() -> list[dict[str, Any]]:
    """30 distinct Lua 5.4 code-edit tasks (10 dev + 20 test). Alternate raw code & sentence+code."""
    specs = [
        # (entry, original_code, request_text, edited_code, sentence, tests)
        # --- DEV (10) ---
        (
            "join_tags",
            "function join_tags(tags)\n  return '[' .. table.concat(tags, ', ') .. ']'\nend",
            "Update `join_tags(tags, sep)` to accept an optional separator `sep` defaulting to `', '` inside the brackets, while keeping `join_tags(tags)` working unchanged.",
            "function join_tags(tags, sep)\n  return '[' .. table.concat(tags, sep or ', ') .. ']'\nend",
            "Default `sep` to `', '` inside `table.concat` while preserving the surrounding brackets.",
            "assert(join_tags({'a', 'b'}) == '[a, b]')\nassert(join_tags({'a', 'b'}, '|') == '[a|b]')\nassert(join_tags({}, '-') == '[]')",
        ),
        (
            "filter_long",
            "function filter_long(words, min_len)\n  local out = {}\n  for i = 1, #words do\n    if #words[i] >= min_len then out[#out + 1] = words[i] end\n  end\n  return out\nend",
            "Edit `filter_long(words, min_len, limit)` to accept an optional `limit` stopping after at most `limit` kept words, while keeping 2-argument calls unchanged.",
            "function filter_long(words, min_len, limit)\n  local out = {}\n  for i = 1, #words do\n    if limit and #out >= limit then break end\n    if #words[i] >= min_len then out[#out + 1] = words[i] end\n  end\n  return out\nend",
            "Stop appending once `#out` reaches the optional `limit` while preserving full filtering when `limit` is nil.",
            "local a = filter_long({'hi', 'dock', 'ferry', 'harbor'}, 4)\nassert(#a == 3)\nlocal b = filter_long({'hi', 'dock', 'ferry', 'harbor'}, 4, 2)\nassert(#b == 2 and b[1] == 'dock' and b[2] == 'ferry')",
        ),
        (
            "count_matches",
            "function count_matches(xs, val)\n  local n = 0\n  for i = 1, #xs do\n    if xs[i] == val then n = n + 1 end\n  end\n  return n\nend",
            "Extend `count_matches(xs, val)` so it returns two values: the match count and the 1-based index of the first match (or `nil` if none matched).",
            "function count_matches(xs, val)\n  local n, first = 0, nil\n  for i = 1, #xs do\n    if xs[i] == val then\n      n = n + 1\n      if first == nil then first = i end\n    end\n  end\n  return n, first\nend",
            "Track the first matching index alongside the total count and return both values.",
            "local n, f = count_matches({'x', 'y', 'x'}, 'x')\nassert(n == 2 and f == 1)\nlocal n2, f2 = count_matches({'a', 'b'}, 'z')\nassert(n2 == 0 and f2 == nil)",
        ),
        (
            "has_word",
            "function has_word(list, target)\n  for i = 1, #list do\n    if list[i] == target then return true end\n  end\n  return false\nend",
            "Edit `has_word(list, target, ignore_case)` to support an optional boolean `ignore_case` flag; default remains case-sensitive.",
            "function has_word(list, target, ignore_case)\n  local needle = ignore_case and target:lower() or target\n  for i = 1, #list do\n    local item = ignore_case and list[i]:lower() or list[i]\n    if item == needle then return true end\n  end\n  return false\nend",
            "Lowercase both `target` and each element when `ignore_case` is true while keeping default exact matching.",
            "assert(has_word({'Oak', 'Elm'}, 'oak') == false)\nassert(has_word({'Oak', 'Elm'}, 'oak', true) == true)\nassert(has_word({'Oak', 'Elm'}, 'Elm') == true)",
        ),
        (
            "scale_list",
            "function scale_list(xs, factor)\n  for i = 1, #xs do\n    xs[i] = xs[i] * factor\n  end\n  return xs\nend",
            "Change `scale_list(xs, factor)` so it returns a new scaled array instead of mutating `xs` in place.",
            "function scale_list(xs, factor)\n  local out = {}\n  for i = 1, #xs do\n    out[i] = xs[i] * factor\n  end\n  return out\nend",
            "Write scaled elements into a fresh table `out` so the caller's input array stays intact.",
            "local orig = {2, 4, 6}\nlocal res = scale_list(orig, 3)\nassert(res[1] == 6 and res[3] == 18 and orig[1] == 2 and orig[3] == 6)",
        ),
        (
            "sum_squares_range",
            "function sum_squares_range(xs)\n  local s = 0\n  for i = 1, #xs do s = s + xs[i] * xs[i] end\n  return s\nend",
            "Update `sum_squares_range(xs, start_i, end_i)` to accept optional inclusive bounds `start_i` (default `1`) and `end_i` (default `#xs`), clamping them to `[1, #xs]`.",
            "function sum_squares_range(xs, start_i, end_i)\n  local a = math.max(1, start_i or 1)\n  local b = math.min(#xs, end_i or #xs)\n  local s = 0\n  for i = a, b do s = s + xs[i] * xs[i] end\n  return s\nend",
            "Clamp optional `start_i` and `end_i` to `[1, #xs]` before summing the squared elements.",
            "assert(sum_squares_range({2, 3, 4}) == 29)\nassert(sum_squares_range({2, 3, 4}, 2, 2) == 9)\nassert(sum_squares_range({2, 3}, -1, 9) == 13)",
        ),
        (
            "find_by_field",
            "function find_by_field(rows, field, target)\n  for i = 1, #rows do\n    if rows[i][field] == target then return i end\n  end\n  return nil\nend",
            "Edit `find_by_field(rows, field, target, from_end)` to search backward from `#rows` to `1` when optional `from_end` is truthy.",
            "function find_by_field(rows, field, target, from_end)\n  if from_end then\n    for i = #rows, 1, -1 do\n      if rows[i][field] == target then return i end\n    end\n    return nil\n  end\n  for i = 1, #rows do\n    if rows[i][field] == target then return i end\n  end\n  return nil\nend",
            "Scan backward from `#rows` down to `1` whenever `from_end` is truthy.",
            "local r = {{k='a'}, {k='b'}, {k='a'}}\nassert(find_by_field(r, 'k', 'a') == 1)\nassert(find_by_field(r, 'k', 'a', true) == 3)\nassert(find_by_field(r, 'k', 'z', true) == nil)",
        ),
        (
            "lookup_field",
            "function lookup_field(tbl, key)\n  return tbl[key]\nend",
            "Edit `lookup_field(tbl, key, default)` so if `tbl[key] == nil`, it returns `default` (which may be `false`), while still returning a stored `false` in `tbl` unchanged.",
            "function lookup_field(tbl, key, default)\n  if tbl[key] ~= nil then return tbl[key] end\n  return default\nend",
            "Check `tbl[key] ~= nil` so both stored and default `false` values are returned accurately.",
            "assert(lookup_field({a = false}, 'a', true) == false)\nassert(lookup_field({}, 'a', false) == false)\nassert(lookup_field({}, 'a', 9) == 9)",
        ),
        (
            "collect_names",
            "function collect_names(items)\n  local out = {}\n  for i = 1, #items do out[i] = items[i].name end\n  return out\nend",
            "Update `collect_names(items, pred)` to accept an optional filter function `pred(item)` that skips items where `pred(item)` is falsy.",
            "function collect_names(items, pred)\n  local out = {}\n  for i = 1, #items do\n    if not pred or pred(items[i]) then\n      out[#out + 1] = items[i].name\n    end\n  end\n  return out\nend",
            "Only append `items[i].name` when `pred` is omitted or returns truthy for that item.",
            "local xs = {{name='a', ok=true}, {name='b', ok=false}, {name='c', ok=true}}\nassert(#collect_names(xs) == 3)\nlocal f = collect_names(xs, function(x) return x.ok end)\nassert(#f == 2 and f[1] == 'a' and f[2] == 'c')",
        ),
        (
            "mean_positive",
            "function mean_positive(nums)\n  local s, c = 0, 0\n  for i = 1, #nums do\n    if nums[i] > 0 then s, c = s + nums[i], c + 1 end\n  end\n  return s / c\nend",
            "Edit `mean_positive(nums)` so if no element is strictly positive it returns `nil, 'no_positive'` instead of `nan`.",
            "function mean_positive(nums)\n  local s, c = 0, 0\n  for i = 1, #nums do\n    if nums[i] > 0 then s, c = s + nums[i], c + 1 end\n  end\n  if c == 0 then return nil, 'no_positive' end\n  return s / c\nend",
            "Check `c == 0` before dividing and return `nil, 'no_positive'` when no positive values exist.",
            "local v, err = mean_positive({-2, 0})\nassert(v == nil and err == 'no_positive')\nassert(mean_positive({-1, 4, 8}) == 6)",
        ),
        # --- TEST (20) ---
        (
            "pick_keys",
            "function pick_keys(tbl, keys)\n  local out = {}\n  for i = 1, #keys do\n    local k = keys[i]\n    if tbl[k] ~= nil then out[k] = tbl[k] end\n  end\n  return out\nend",
            "Edit `pick_keys(tbl, keys)` to return two values: the picked table and the count of requested keys that were missing from `tbl`.",
            "function pick_keys(tbl, keys)\n  local out, missing = {}, 0\n  for i = 1, #keys do\n    local k = keys[i]\n    if tbl[k] ~= nil then out[k] = tbl[k] else missing = missing + 1 end\n  end\n  return out, missing\nend",
            "Count each key whose value in `tbl` is `nil` and return that missing count as the second value.",
            "local r, m = pick_keys({a = 1, b = false}, {'a', 'b', 'c', 'd'})\nassert(r.a == 1 and r.b == false and r.c == nil and m == 2)",
        ),
        (
            "sort_records",
            "function sort_records(rows)\n  local out = {}\n  for i = 1, #rows do out[i] = rows[i] end\n  table.sort(out, function(a, b) return a.priority < b.priority end)\n  return out\nend",
            "Update `sort_records(rows, desc)` so ties in `priority` are broken ascending by `id`, and optional boolean `desc` sorts `priority` highest-first while still breaking ties ascending by `id`.",
            "function sort_records(rows, desc)\n  local out = {}\n  for i = 1, #rows do out[i] = rows[i] end\n  table.sort(out, function(a, b)\n    if a.priority ~= b.priority then\n      if desc then return a.priority > b.priority end\n      return a.priority < b.priority\n    end\n    return a.id < b.id\n  end)\n  return out\nend",
            "Support descending priority via `desc` and break equal-priority ties by `a.id < b.id`.",
            "local d = {{priority=2, id=9}, {priority=1, id=5}, {priority=2, id=3}}\nlocal r1 = sort_records(d)\nassert(r1[1].id == 5 and r1[2].id == 3 and r1[3].id == 9)\nlocal r2 = sort_records(d, true)\nassert(r2[1].id == 3 and r2[2].id == 9 and r2[3].id == 5)",
        ),
        (
            "map_with_offset",
            "function map_with_offset(xs, fn)\n  local out = {}\n  for i = 1, #xs do out[i] = fn(xs[i]) end\n  return out\nend",
            "Edit `map_with_offset(xs, fn, base)` so `fn` receives `(value, base + i - 1)` where optional `base` defaults to `1`.",
            "function map_with_offset(xs, fn, base)\n  local start = base or 1\n  local out = {}\n  for i = 1, #xs do out[i] = fn(xs[i], start + i - 1) end\n  return out\nend",
            "Compute `start = base or 1` and pass `start + i - 1` as the second callback argument.",
            "local r = map_with_offset({10, 20}, function(v, idx) return v + idx end, 100)\nassert(r[1] == 110 and r[2] == 121)\nlocal r2 = map_with_offset({10, 20}, function(v, idx) return v + idx end)\nassert(r2[1] == 11 and r2[2] == 22)",
        ),
        (
            "trim_chars",
            "function trim_chars(s)\n  return (s:match('^%s*(.-)%s*$'))\nend",
            "Edit `trim_chars(s, char)` so if an optional single character `char` is given, it trims leading and trailing occurrences of that literal character instead of whitespace.",
            "function trim_chars(s, char)\n  if not char then return (s:match('^%s*(.-)%s*$')) end\n  local i, j = 1, #s\n  while i <= j and s:sub(i, i) == char do i = i + 1 end\n  while j >= i and s:sub(j, j) == char do j = j - 1 end\n  return s:sub(i, j)\nend",
            "Trim literal `char` from both ends with index scans when supplied, keeping whitespace trimming as the default.",
            "assert(trim_chars('  hi  ') == 'hi')\nassert(trim_chars('...ok...', '.') == 'ok')\nassert(trim_chars('---', '-') == '')",
        ),
        (
            "step_counter",
            "function step_counter(start)\n  local v = start or 0\n  return function()\n    v = v + 1\n    return v\n  end\nend",
            "Edit `step_counter(start, step)` to accept an optional `step` defaulting to `1`.",
            "function step_counter(start, step)\n  local v = start or 0\n  local d = step or 1\n  return function()\n    v = v + d\n    return v\n  end\nend",
            "Capture `step or 1` and increment `v` by that delta on every call.",
            "local c1 = step_counter(10)\nassert(c1() == 11 and c1() == 12)\nlocal c2 = step_counter(10, -3)\nassert(c2() == 7 and c2() == 4)",
        ),
        (
            "clamp_list",
            "function clamp_list(xs, lo, hi)\n  local out = {}\n  for i = 1, #xs do\n    local v = xs[i]\n    if v < lo then v = lo elseif v > hi then v = hi end\n    out[i] = v\n  end\n  return out\nend",
            "Update `clamp_list(xs, lo, hi)` to also return a second value counting how many elements were clamped.",
            "function clamp_list(xs, lo, hi)\n  local out, changed = {}, 0\n  for i = 1, #xs do\n    local v = xs[i]\n    if v < lo then v = lo; changed = changed + 1\n    elseif v > hi then v = hi; changed = changed + 1 end\n    out[i] = v\n  end\n  return out, changed\nend",
            "Increment a `changed` counter whenever a value falls outside `[lo, hi]` and return it second.",
            "local r, n = clamp_list({-2, 3, 15, 5}, 0, 10)\nassert(r[1] == 0 and r[2] == 3 and r[3] == 10 and r[4] == 5 and n == 2)",
        ),
        (
            "find_all_pos",
            "function find_all_pos(xs, target)\n  local pos = {}\n  for i = 1, #xs do\n    if xs[i] == target then pos[#pos + 1] = i end\n  end\n  return pos\nend",
            "Edit `find_all_pos(xs, target, start_at)` to begin searching at optional 1-based index `start_at` (default `1`).",
            "function find_all_pos(xs, target, start_at)\n  local pos = {}\n  local first = math.max(1, start_at or 1)\n  for i = first, #xs do\n    if xs[i] == target then pos[#pos + 1] = i end\n  end\n  return pos\nend",
            "Start the loop at `math.max(1, start_at or 1)` so earlier positions are skipped when requested.",
            "local a = find_all_pos({'a', 'b', 'a', 'c', 'a'}, 'a')\nassert(#a == 3 and a[1] == 1)\nlocal b = find_all_pos({'a', 'b', 'a', 'c', 'a'}, 'a', 2)\nassert(#b == 2 and b[1] == 3 and b[2] == 5)",
        ),
        (
            "dispatch_op",
            "local ops = {\n  double = function(x) return x * 2 end,\n  square = function(x) return x * x end,\n}\nfunction dispatch_op(name, x)\n  return ops[name](x)\nend",
            "Update `dispatch_op(name, x)` so unknown operation names return `nil, 'unknown_op'` instead of raising an error, and add `'negate'` returning `-x`.",
            "local ops = {\n  double = function(x) return x * 2 end,\n  square = function(x) return x * x end,\n  negate = function(x) return -x end,\n}\nfunction dispatch_op(name, x)\n  local fn = ops[name]\n  if not fn then return nil, 'unknown_op' end\n  return fn(x)\nend",
            "Add `negate` to `ops` and check `ops[name]` before calling so unknown names return `nil, 'unknown_op'`.",
            "assert(dispatch_op('double', 4) == 8)\nassert(dispatch_op('negate', 4) == -4)\nlocal v, e = dispatch_op('cube', 4)\nassert(v == nil and e == 'unknown_op')",
        ),
        (
            "chunk_array",
            "function chunk_array(xs, size)\n  local out = {}\n  for i = 1, #xs, size do\n    local c = {}\n    for j = i, math.min(i + size - 1, #xs) do c[#c + 1] = xs[j] end\n    out[#out + 1] = c\n  end\n  return out\nend",
            "Edit `chunk_array(xs, size)` so if `size <= 0` it returns `nil, 'invalid_size'` instead of looping forever.",
            "function chunk_array(xs, size)\n  if size <= 0 then return nil, 'invalid_size' end\n  local out = {}\n  for i = 1, #xs, size do\n    local c = {}\n    for j = i, math.min(i + size - 1, #xs) do c[#c + 1] = xs[j] end\n    out[#out + 1] = c\n  end\n  return out\nend",
            "Validate `size <= 0` up front and return `nil, 'invalid_size'`.",
            "local v, e = chunk_array({1, 2, 3}, 0)\nassert(v == nil and e == 'invalid_size')\nlocal c = chunk_array({1, 2, 3, 4, 5}, 2)\nassert(#c == 3 and #c[3] == 1 and c[3][1] == 5)",
        ),
        (
            "copy_with_prefix",
            "function copy_with_prefix(tbl, pref)\n  local out = {}\n  for k, v in pairs(tbl) do out[pref .. k] = v end\n  return out\nend",
            "Edit `copy_with_prefix(tbl, pref, omit)` to accept an optional set table `omit` whose original keys are skipped.",
            "function copy_with_prefix(tbl, pref, omit)\n  local out = {}\n  for k, v in pairs(tbl) do\n    if not (omit and omit[k]) then out[pref .. k] = v end\n  end\n  return out\nend",
            "Skip any key marked truthy in `omit` before prefixing and copying into `out`.",
            "local c = copy_with_prefix({a = 1, b = 2}, 'p_', {b = true})\nassert(c.p_a == 1 and c.p_b == nil)\nassert(copy_with_prefix({x = 9}, 'k_').k_x == 9)",
        ),
        (
            "sum_field",
            "function sum_field(rows, field)\n  local s = 0\n  for i = 1, #rows do s = s + rows[i][field] end\n  return s\nend",
            "Edit `sum_field(rows, field)` so rows where `rows[i][field]` is `nil` are safely skipped instead of causing a nil arithmetic error.",
            "function sum_field(rows, field)\n  local s = 0\n  for i = 1, #rows do\n    local v = rows[i][field]\n    if v ~= nil then s = s + v end\n  end\n  return s\nend",
            "Check `rows[i][field] ~= nil` before adding it to the running sum.",
            "assert(sum_field({{kg = 3}, {}, {kg = 4.5}}, 'kg') == 7.5)\nassert(sum_field({}, 'kg') == 0)",
        ),
        (
            "prefix_match",
            "function prefix_match(words, pref)\n  local out = {}\n  for i = 1, #words do\n    if words[i]:sub(1, #pref) == pref then out[#out + 1] = words[i] end\n  end\n  return out\nend",
            "Edit `prefix_match(words, pref, case_insensitive)` to support an optional `case_insensitive` boolean flag.",
            "function prefix_match(words, pref, case_insensitive)\n  local out = {}\n  local p = case_insensitive and pref:lower() or pref\n  for i = 1, #words do\n    local head = words[i]:sub(1, #pref)\n    if case_insensitive then head = head:lower() end\n    if head == p then out[#out + 1] = words[i] end\n  end\n  return out\nend",
            "Compare lowercased prefixes when `case_insensitive` is true while preserving original element casing in the output.",
            "local r = prefix_match({'Pine', 'pear', 'oak'}, 'pi', true)\nassert(#r == 1 and r[1] == 'Pine')\nassert(#prefix_match({'Pine', 'pear'}, 'pi') == 0)",
        ),
        (
            "dedup_strings",
            "function dedup_strings(xs)\n  local seen, out = {}, {}\n  for i = 1, #xs do\n    if not seen[xs[i]] then\n      seen[xs[i]] = true\n      out[#out + 1] = xs[i]\n    end\n  end\n  return out\nend",
            "Edit `dedup_strings(xs, key_fn)` to accept an optional `key_fn(s)` computing the deduplication key (defaulting to `s` itself), keeping the first original element per key.",
            "function dedup_strings(xs, key_fn)\n  local seen, out = {}, {}\n  for i = 1, #xs do\n    local k = key_fn and key_fn(xs[i]) or xs[i]\n    if not seen[k] then\n      seen[k] = true\n      out[#out + 1] = xs[i]\n    end\n  end\n  return out\nend",
            "Compute the lookup key via `key_fn(xs[i])` when provided while still appending the original `xs[i]`.",
            "local r = dedup_strings({'Bay', 'bay', 'Dock'}, string.lower)\nassert(#r == 2 and r[1] == 'Bay' and r[2] == 'Dock')",
        ),
        (
            "partition_nums",
            "function partition_nums(xs, pivot)\n  local lo, hi = {}, {}\n  for i = 1, #xs do\n    if xs[i] < pivot then lo[#lo + 1] = xs[i] else hi[#hi + 1] = xs[i] end\n  end\n  return lo, hi\nend",
            "Edit `partition_nums(xs, pivot)` to return three arrays: values `< pivot`, values `== pivot`, and values `> pivot`, preserving relative order in each.",
            "function partition_nums(xs, pivot)\n  local lo, eq, hi = {}, {}, {}\n  for i = 1, #xs do\n    local v = xs[i]\n    if v < pivot then lo[#lo + 1] = v\n    elseif v == pivot then eq[#eq + 1] = v\n    else hi[#hi + 1] = v end\n  end\n  return lo, eq, hi\nend",
            "Split elements into three separate tables for `<`, `==`, and `>` relative to `pivot`.",
            "local a, b, c = partition_nums({5, 1, 5, 9, 2}, 5)\nassert(#a == 2 and a[1] == 1 and a[2] == 2)\nassert(#b == 2 and b[1] == 5 and b[2] == 5)\nassert(#c == 1 and c[1] == 9)",
        ),
        (
            "take_first",
            "function take_first(xs, n)\n  local out = {}\n  for i = 1, math.min(n, #xs) do out[i] = xs[i] end\n  return out\nend",
            "Edit `take_first(xs, n)` so negative or zero `n` safely returns `{}` and also returns the remaining uncopied tail as a second array.",
            "function take_first(xs, n)\n  local k = math.max(0, math.min(n, #xs))\n  local head, tail = {}, {}\n  for i = 1, k do head[i] = xs[i] end\n  for i = k + 1, #xs do tail[#tail + 1] = xs[i] end\n  return head, tail\nend",
            "Clamp `k` to `[0, #xs]` and populate both `head` (`1..k`) and `tail` (`k+1..#xs`).",
            "local h, t = take_first({1, 2, 3, 4}, 2)\nassert(#h == 2 and h[2] == 2 and #t == 2 and t[1] == 3)\nlocal h0, t0 = take_first({1, 2}, -5)\nassert(#h0 == 0 and #t0 == 2)",
        ),
        (
            "zip_sum",
            "function zip_sum(a, b)\n  local out = {}\n  for i = 1, math.min(#a, #b) do out[i] = a[i] + b[i] end\n  return out\nend",
            "Edit `zip_sum(a, b, fill)` so if optional `fill` is provided, it pads the shorter array with `fill` up to `math.max(#a, #b)`; when `fill == nil`, keep truncating to the shorter length.",
            "function zip_sum(a, b, fill)\n  local out = {}\n  local lim = fill ~= nil and math.max(#a, #b) or math.min(#a, #b)\n  for i = 1, lim do\n    local x = a[i] ~= nil and a[i] or fill\n    local y = b[i] ~= nil and b[i] or fill\n    out[i] = x + y\n  end\n  return out\nend",
            "Extend the loop to `math.max(#a, #b)` using `fill` for missing positions when `fill ~= nil`.",
            "local r1 = zip_sum({1, 2, 3}, {10})\nassert(#r1 == 1 and r1[1] == 11)\nlocal r2 = zip_sum({1, 2, 3}, {10}, 0)\nassert(#r2 == 3 and r2[1] == 11 and r2[2] == 2 and r2[3] == 3)",
        ),
        (
            "wrap_lines",
            "function wrap_lines(lines, prefix)\n  local out = {}\n  for i = 1, #lines do out[i] = prefix .. lines[i] end\n  return out\nend",
            "Edit `wrap_lines(lines, prefix, suffix)` to append an optional `suffix` (default `''`) to each line.",
            "function wrap_lines(lines, prefix, suffix)\n  local suf = suffix or ''\n  local out = {}\n  for i = 1, #lines do out[i] = prefix .. lines[i] .. suf end\n  return out\nend",
            "Default `suffix` to `''` and concatenate it after each line.",
            "local r = wrap_lines({'a', 'b'}, '[', ']')\nassert(r[1] == '[a]' and r[2] == '[b]')\nassert(wrap_lines({'x'}, '> ')[1] == '> x')",
        ),
        (
            "min_entry",
            "function min_entry(xs)\n  if #xs == 0 then return nil end\n  local best = xs[1]\n  for i = 2, #xs do if xs[i] < best then best = xs[i] end end\n  return best\nend",
            "Edit `min_entry(xs)` to return both the minimum value and its first 1-based index (or `nil, nil` on empty input).",
            "function min_entry(xs)\n  if #xs == 0 then return nil, nil end\n  local best, idx = xs[1], 1\n  for i = 2, #xs do\n    if xs[i] < best then best, idx = xs[i], i end\n  end\n  return best, idx\nend",
            "Track `idx` whenever a strictly smaller value is found and return `best, idx`.",
            "local v, i = min_entry({7, 2, 5, 2})\nassert(v == 2 and i == 2)\nlocal v0, i0 = min_entry({})\nassert(v0 == nil and i0 == nil)",
        ),
        (
            "count_bytes",
            "function count_bytes(s, byte_val)\n  local n = 0\n  for i = 1, #s do\n    if s:byte(i) == byte_val then n = n + 1 end\n  end\n  return n\nend",
            "Edit `count_bytes(s, target)` so `target` may be either an integer byte code OR a 1-character string.",
            "function count_bytes(s, target)\n  local b = type(target) == 'string' and target:byte(1) or target\n  local n = 0\n  for i = 1, #s do\n    if s:byte(i) == b then n = n + 1 end\n  end\n  return n\nend",
            "Convert a string `target` to its first byte via `target:byte(1)` before counting.",
            "assert(count_bytes('banana', 'a') == 3)\nassert(count_bytes('banana', 97) == 3)\nassert(count_bytes('banana', 'z') == 0)",
        ),
        (
            "remove_first",
            "function remove_first(xs, target)\n  for i = 1, #xs do\n    if xs[i] == target then\n      table.remove(xs, i)\n      return true\n    end\n  end\n  return false\nend",
            "Edit `remove_first(xs, target)` to return `true, removed_index` when found, or `false, nil` when absent, still removing in place.",
            "function remove_first(xs, target)\n  for i = 1, #xs do\n    if xs[i] == target then\n      table.remove(xs, i)\n      return true, i\n    end\n  end\n  return false, nil\nend",
            "Return the index `i` alongside `true` when an element is removed, or `false, nil` if not found.",
            "local t = {'m', 'n', 'm'}\nlocal ok, idx = remove_first(t, 'm')\nassert(ok == true and idx == 1 and #t == 2 and t[1] == 'n')\nlocal ok2, idx2 = remove_first(t, 'z')\nassert(ok2 == false and idx2 == nil)",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (entry, orig, desc, edited, sentence, tests) in enumerate(specs):
        split = "dev" if idx < 10 else "test"
        num = idx + 1 if split == "dev" else idx - 9
        tag = "D" if split == "dev" else "T"
        is_mixed = (idx % 2 == 1)
        if is_mixed:
            fmt_instr = "Respond with one concise sentence explaining the edit followed by exactly one fenced `lua` block."
            ref = f"{sentence}\n```lua\n{edited}\n```"
            out_fmt = "sentence_and_code"
        else:
            fmt_instr = "Return only the raw Lua 5.4 full replacement without Markdown."
            ref = edited
            out_fmt = "code"
        user = f"{desc} {fmt_instr}\n\n```lua\n{orig}\n```"
        rows.append(
            {
                "id": f"EV1-LUA-E-{tag}{num:02d}",
                "family_id": f"EV1-LUA-E-{tag}{num:02d}",
                "dataset": "lua",
                "split": split,
                "primary_intent": "edit",
                "output_format": out_fmt,
                "entry_name": entry,
                "messages": [{"role": "user", "content": user}],
                "reference_answer": ref,
                "tests": tests,
                "original_code": orig,
            }
        )
    return rows


def _lua_test_items() -> list[dict[str, Any]]:
    """30 distinct Lua 5.4 test-writing tasks (10 dev + 20 test)."""
    specs = [
        # (entry, contract_prompt, ref_tests, reference_impl, alternate_impl, mutant_impl)
        # --- DEV (10) ---
        (
            "clamp_int",
            "Write plain executable Lua 5.4 `assert(...)` statements ONLY (no Markdown, no implementation) testing `clamp_int(x, lo, hi)` which clamps `x` to inclusive `[lo, hi]`. Include boundary equality cases.",
            "local cases = {{5, 0, 10, 5}, {0, 0, 10, 0}, {10, 0, 10, 10}, {-3, 0, 10, 0}, {14, 0, 10, 10}}\nfor i = 1, #cases do\n  local c = cases[i]\n  assert(clamp_int(c[1], c[2], c[3]) == c[4])\nend",
            "function clamp_int(x, lo, hi) if x < lo then return lo elseif x > hi then return hi else return x end end",
            "function clamp_int(x, lo, hi) return math.max(lo, math.min(hi, x)) end",
            "function clamp_int(x, lo, hi) if x < lo then return lo elseif x >= hi then return hi - 1 else return x end end",
        ),
        (
            "safe_div",
            "Write plain Lua 5.4 `assert(...)` statements ONLY (no fences, no function body) for `safe_div(a, b)` which returns `nil` when `b == 0`, otherwise `a / b`. Cover negative inputs and zero denominator.",
            "local q1 = safe_div(10, 2)\nassert(q1 == 5)\nlocal q2 = safe_div(-9, 3)\nassert(q2 == -3)\nlocal q3 = safe_div(7, 0)\nassert(q3 == nil)",
            "function safe_div(a, b) if b == 0 then return nil end return a / b end",
            "function safe_div(a, b) return b ~= 0 and (a / b) or nil end",
            "function safe_div(a, b) if b == 0 then return 0 end return a / b end",
        ),
        (
            "starts_with",
            "Write raw Lua 5.4 `assert(...)` tests ONLY (no Markdown, no implementation) for `starts_with(s, pref)` using literal matching (never Lua patterns). Include a pattern metacharacter like `.` or `%`.",
            "local ok_hit = starts_with('harbor.log', 'harbor.')\nlocal bad_hit = starts_with('harborXlog', 'harbor.')\nassert(ok_hit == true and bad_hit == false)\nassert(starts_with('abc', '') == true and starts_with('ab', 'abc') == false)",
            "function starts_with(s, pref) return s:sub(1, #pref) == pref end",
            "function starts_with(s, pref) local a = s:find(pref, 1, true); return a == 1 end",
            "function starts_with(s, pref) return s:find('^' .. pref) ~= nil end",
        ),
        (
            "sum_pos",
            "Write plain Lua 5.4 `assert(...)` statements ONLY (no fences, no implementation) testing `sum_pos(xs)` which sums strictly positive numbers (`> 0`) in `xs`, returning `0` on empty or all-non-positive arrays.",
            "assert(sum_pos({-4, 0, 3, 7}) == 10)\nassert(sum_pos({-5, -1, 0}) == 0)\nassert(sum_pos({}) == 0)",
            "function sum_pos(xs) local s=0; for i=1,#xs do if xs[i]>0 then s=s+xs[i] end end; return s end",
            "function sum_pos(xs) local s=0; for _,v in ipairs(xs) do if v>0 then s=s+v end end; return s end",
            "function sum_pos(xs) local s=0; for i=1,#xs do s=s+xs[i] end; return s end",
        ),
        (
            "copy_rev",
            "Write plain Lua 5.4 `assert(...)` statements ONLY (no Markdown, no implementation) verifying `copy_rev(xs)` returns a reversed copy of `xs` without mutating the original table.",
            "local orig = {10, 20, 30}\nlocal rev = copy_rev(orig)\nassert(#rev == 3 and rev[1] == 30 and rev[2] == 20 and rev[3] == 10)\nassert(orig[1] == 10 and orig[3] == 30)\nassert(#copy_rev({}) == 0)",
            "function copy_rev(xs) local o={}; for i=#xs,1,-1 do o[#o+1]=xs[i] end; return o end",
            "function copy_rev(xs) local o={}; local n=#xs; for i=1,n do o[i]=xs[n-i+1] end; return o end",
            "function copy_rev(xs) local i,j=1,#xs; while i<j do xs[i],xs[j]=xs[j],xs[i]; i=i+1; j=j-1 end; return xs end",
        ),
        (
            "opt_val",
            "Write plain Lua 5.4 `assert(...)` tests ONLY (no fences, no implementation) for `opt_val(t, k, def)` returning `t[k]` whenever `t[k] ~= nil` (including `false`) and `def` only when `t[k] == nil`.",
            "assert(opt_val({flag = false}, 'flag', true) == false)\nassert(opt_val({n = 0}, 'n', 5) == 0)\nassert(opt_val({}, 'flag', true) == true)",
            "function opt_val(t, k, def) if t[k] ~= nil then return t[k] end return def end",
            "function opt_val(t, k, def) local v = t[k]; if v == nil then return def else return v end end",
            "function opt_val(t, k, def) return t[k] or def end",
        ),
        (
            "last_pos",
            "Write plain Lua 5.4 `assert(...)` tests ONLY (no Markdown, no implementation) for `last_pos(xs, v)` returning the last 1-based index of `v` in `xs`, or `nil` if absent.",
            "assert(last_pos({'a', 'b', 'a', 'c'}, 'a') == 3)\nassert(last_pos({4, 5}, 9) == nil)\nassert(last_pos({}, 1) == nil)",
            "function last_pos(xs, v) for i=#xs,1,-1 do if xs[i]==v then return i end end return nil end",
            "function last_pos(xs, v) local p=nil; for i=1,#xs do if xs[i]==v then p=i end end return p end",
            "function last_pos(xs, v) for i=1,#xs do if xs[i]==v then return i end end return nil end",
        ),
        (
            "pad_right",
            "Write plain Lua 5.4 `assert(...)` statements ONLY (no fences, no implementation) testing `pad_right(s, width, ch)` which pads `s` on the right with single character `ch` (default `' '`) to at least `width`, never truncating longer strings.",
            "assert(pad_right('hi', 5, '.') == 'hi...')\nassert(pad_right('hi', 4) == 'hi  ')\nassert(pad_right('harbor', 3, '.') == 'harbor')",
            "function pad_right(s, w, ch) ch = ch or ' '; if #s >= w then return s end return s .. string.rep(ch, w - #s) end",
            "function pad_right(s, w, ch) local c = ch or ' '; local n = w - #s; return n > 0 and (s .. c:rep(n)) or s end",
            "function pad_right(s, w, ch) ch = ch or ' '; return (s .. string.rep(ch, w)):sub(1, w) end",
        ),
        (
            "count_in_range",
            "Write plain Lua 5.4 `assert(...)` statements ONLY (no Markdown, no implementation) for `count_in_range(xs, lo, hi)` counting elements satisfying `lo <= x <= hi` (inclusive endpoints).",
            "local sample = {1, 2, 5, 10, 11}\nlocal hit = count_in_range(sample, 2, 10)\nassert(hit == 3)\nassert(count_in_range({2, 10}, 2, 10) == 2 and count_in_range({}, 0, 5) == 0)",
            "function count_in_range(xs, lo, hi) local c=0; for i=1,#xs do if xs[i]>=lo and xs[i]<=hi then c=c+1 end end return c end",
            "function count_in_range(xs, lo, hi) local c=0; for _,x in ipairs(xs) do if not (x<lo or x>hi) then c=c+1 end end return c end",
            "function count_in_range(xs, lo, hi) local c=0; for i=1,#xs do if xs[i]>lo and xs[i]<hi then c=c+1 end end return c end",
        ),
        (
            "merge_add",
            "Write plain Lua 5.4 `assert(...)` tests ONLY (no fences, no implementation) for `merge_add(a, b)` returning a fresh table summing numeric values for keys present in both `a` and `b` without mutating either input.",
            "local a, b = {oak = 2, elm = 5}, {oak = 3, ash = 4}\nlocal m = merge_add(a, b)\nassert(m.oak == 5 and m.elm == 5 and m.ash == 4)\nassert(a.oak == 2 and a.ash == nil and b.elm == nil)",
            "function merge_add(a, b) local o={}; for k,v in pairs(a) do o[k]=v end; for k,v in pairs(b) do o[k]=(o[k] or 0)+v end return o end",
            "function merge_add(a, b) local o={}; for k,v in pairs(b) do o[k]=v end; for k,v in pairs(a) do o[k]=(o[k] or 0)+v end return o end",
            "function merge_add(a, b) local o={}; for k,v in pairs(a) do o[k]=v end; for k,v in pairs(b) do o[k]=v end return o end",
        ),
        # --- TEST (20) ---
        (
            "ends_with",
            "Supply bare Lua 5.4 `assert` checks (no fences or implementation) verifying `ends_with(s, suf)` matches literal suffixes even when `suf` holds `.` or `$`.",
            "local good = ends_with('log.txt', '.txt')\nlocal miss = ends_with('logXtxt', '.txt')\nassert(good)\nassert(not miss)\nassert(ends_with('abc', ''))\nassert(not ends_with('a', 'ab'))",
            "function ends_with(s, suf) return suf == '' or s:sub(-#suf) == suf end",
            "function ends_with(s, suf) return #suf <= #s and s:sub(#s - #suf + 1) == suf end",
            "function ends_with(s, suf) return s:find(suf .. '$') ~= nil end",
        ),
        (
            "min_of_all",
            "Write plain Lua 5.4 `assert(...)` statements ONLY (no fences, no implementation) testing `min_of_all(xs)` which returns the minimum number in `xs` (handling all-negative lists) or `nil` if empty.",
            "assert(min_of_all({-3, -9, -1}) == -9)\nassert(min_of_all({7, 2, 5}) == 2)\nassert(min_of_all({}) == nil)",
            "function min_of_all(xs) if #xs==0 then return nil end local m=xs[1]; for i=2,#xs do if xs[i]<m then m=xs[i] end end return m end",
            "function min_of_all(xs) if #xs==0 then return nil end return math.min(table.unpack(xs)) end",
            "function min_of_all(xs) if #xs==0 then return nil end local m=0; for i=1,#xs do if xs[i]<m then m=xs[i] end end return m end",
        ),
        (
            "is_even",
            "Write plain Lua 5.4 `assert(...)` statements ONLY (no Markdown, no implementation) testing `is_even(n)` for positive, zero, and negative integers.",
            "assert(is_even(0) == true)\nassert(is_even(4) == true)\nassert(is_even(-6) == true)\nassert(is_even(3) == false)\nassert(is_even(-5) == false)",
            "function is_even(n) return n % 2 == 0 end",
            "function is_even(n) return (n // 2) * 2 == n end",
            "function is_even(n) return n > 0 and n % 2 == 0 end",
        ),
        (
            "take_n",
            "Write plain Lua 5.4 `assert(...)` tests ONLY (no fences, no implementation) for `take_n(xs, n)` returning a fresh slice of the first `n` items (empty for `n <= 0`, full copy for `n >= #xs`).",
            "local src = {1, 2, 3}\nlocal a = take_n(src, 2)\nassert(#a == 2 and a[1] == 1 and a[2] == 2)\nassert(#take_n(src, 0) == 0)\nassert(#take_n(src, -2) == 0)\nlocal b = take_n(src, 9)\nassert(#b == 3 and b[3] == 3)\nb[1] = 99\nassert(src[1] == 1)",
            "function take_n(xs, n) local o={}; for i=1,math.min(math.max(0,n),#xs) do o[i]=xs[i] end return o end",
            "function take_n(xs, n) local o={}; if n<=0 then return o end; for i=1,#xs do if i>n then break end o[i]=xs[i] end return o end",
            "function take_n(xs, n) if n >= #xs then return xs end local o={}; for i=1,n do o[i]=xs[i] end return o end",
        ),
        (
            "drop_n",
            "Write plain Lua 5.4 `assert(...)` tests ONLY (no Markdown, no implementation) for `drop_n(xs, n)` returning a fresh array skipping the first `n` items (`n <= 0` returns full copy, `n >= #xs` returns `{}`).",
            "local orig = {4, 5, 6}\nlocal rest = drop_n(orig, 1)\nassert(table.concat(rest, ',') == '5,6')\nassert(#drop_n(orig, 5) == 0)\nlocal full = drop_n(orig, 0)\nfull[1] = 0\nassert(orig[1] == 4 and #full == 3)",
            "function drop_n(xs, n) local o={}; local s=math.max(0,n)+1; for i=s,#xs do o[#o+1]=xs[i] end return o end",
            "function drop_n(xs, n) local o={}; for i=1,#xs do if i>n then o[#o+1]=xs[i] end end return o end",
            "function drop_n(xs, n) if n <= 0 then return xs end local o={}; for i=n+1,#xs do o[#o+1]=xs[i] end return o end",
        ),
        (
            "count_keys",
            "Write plain Lua 5.4 `assert(...)` statements ONLY (no fences, no implementation) testing `count_keys(t)` counting all entries in any table (both array and hash keys, including `false` values).",
            "assert(count_keys({}) == 0)\nassert(count_keys({a = 1, b = false, [3] = 'x'}) == 3)\nassert(count_keys({10, 20}) == 2)",
            "function count_keys(t) local n=0; for _ in pairs(t) do n=n+1 end return n end",
            "function count_keys(t) local n=0; local k=next(t); while k~=nil do n=n+1; k=next(t,k) end return n end",
            "function count_keys(t) return #t end",
        ),
        (
            "all_match",
            "Write plain Lua 5.4 `assert(...)` statements ONLY (no Markdown, no implementation) for `all_match(xs, pred)` returning `true` if `pred(x)` is truthy for every element (vacuously `true` on `{}`).",
            "assert(all_match({}, function() return false end) == true)\nassert(all_match({2, 4, 6}, function(x) return x % 2 == 0 end) == true)\nassert(all_match({2, 3, 6}, function(x) return x % 2 == 0 end) == false)",
            "function all_match(xs, pred) for i=1,#xs do if not pred(xs[i]) then return false end end return true end",
            "function all_match(xs, pred) for _,v in ipairs(xs) do if not pred(v) then return false end end return true end",
            "function all_match(xs, pred) if #xs==0 then return false end; for i=1,#xs do if not pred(xs[i]) then return false end end return true end",
        ),
        (
            "any_match",
            "Supply raw Lua 5.4 assertions (no fences or implementation) for `any_match(xs, pred)` returning `true` when at least one element passes `pred` and `false` on `{}`.",
            "local is_big = function(v) return v > 10 end\nassert(not any_match({}, is_big))\nassert(any_match({2, 15, 4}, is_big))\nassert(not any_match({1, 3, 9}, is_big))",
            "function any_match(xs, pred) for i=1,#xs do if pred(xs[i]) then return true end end return false end",
            "function any_match(xs, pred) for _,v in ipairs(xs) do if pred(v) then return true end end return false end",
            "function any_match(xs, pred) if #xs==0 then return true end; for i=1,#xs do if pred(xs[i]) then return true end end return false end",
        ),
        (
            "replace_plain",
            "Provide standalone Lua 5.4 assertions (no fences or function code) checking `replace_plain(s, old, new)` treats `.` and `%` literally.",
            "local r1 = replace_plain('a.b.c', '.', '-')\nassert(r1 == 'a-b-c')\nlocal r2 = replace_plain('50% off', '%', ' pct')\nassert(r2 == '50 pct off')\nassert(replace_plain('aaa', 'aa', 'b') == 'ba')",
            "function replace_plain(s, old, new) local out, i = {}, 1; while true do local a, b = s:find(old, i, true); if not a then out[#out+1] = s:sub(i); break end out[#out+1] = s:sub(i, a-1); out[#out+1] = new; i = b + 1 end return table.concat(out) end",
            "function replace_plain(s, old, new) local esc = old:gsub('(%W)', '%%%1'); local rep = new:gsub('%%', '%%%%'); return (s:gsub(esc, rep)) end",
            "function replace_plain(s, old, new) return (s:gsub(old, new)) end",
        ),
        (
            "ceil_div",
            "Author raw Lua 5.4 `assert` calls only (no Markdown, no definition) for `ceil_div(n, d)` with non-negative `n` and positive `d`.",
            "local expected = {{0, 5, 0}, {10, 5, 2}, {11, 5, 3}, {1, 5, 1}}\nfor _, row in ipairs(expected) do\n  assert(ceil_div(row[1], row[2]) == row[3])\nend",
            "function ceil_div(n, d) if n == 0 then return 0 end return (n + d - 1) // d end",
            "function ceil_div(n, d) return math.ceil(n / d) end",
            "function ceil_div(n, d) return n // d end",
        ),
        (
            "wrap_idx",
            "Provide raw Lua 5.4 `assert` tests only (no fences, no body) checking `wrap_idx(i, n)` wraps integers cyclically into `1..n` (`0->3, -1->2, 4->1` for `n=3`).",
            "local got = {wrap_idx(1, 3), wrap_idx(3, 3), wrap_idx(4, 3), wrap_idx(0, 3), wrap_idx(-1, 3)}\nlocal want = {1, 3, 1, 3, 2}\nfor i = 1, #want do assert(got[i] == want[i]) end",
            "function wrap_idx(i, n) return ((i - 1) % n) + 1 end",
            "function wrap_idx(i, n) local r = i % n; return r == 0 and n or r end",
            "function wrap_idx(i, n) return (i % n) + 1 end",
        ),
        (
            "dedup_sorted",
            "Write plain Lua 5.4 `assert(...)` tests ONLY (no fences, no implementation) for `dedup_sorted(xs)` returning a fresh array of unique values from an already sorted array `xs`.",
            "local r = dedup_sorted({1, 1, 2, 3, 3, 3, 5})\nassert(#r == 4 and r[1] == 1 and r[2] == 2 and r[3] == 3 and r[4] == 5)\nassert(#dedup_sorted({}) == 0)\nassert(#dedup_sorted({9}) == 1)",
            "function dedup_sorted(xs) local o={}; for i=1,#xs do if i==1 or xs[i]~=xs[i-1] then o[#o+1]=xs[i] end end return o end",
            "function dedup_sorted(xs) local o,prev={},nil; for _,v in ipairs(xs) do if v~=prev then o[#o+1]=v; prev=v end end return o end",
            "function dedup_sorted(xs) local o={}; for i=1,#xs-1 do if xs[i]~=xs[i+1] then o[#o+1]=xs[i] end end return o end",
        ),
        (
            "map_keep_false",
            "Write plain Lua 5.4 `assert(...)` statements ONLY (no Markdown, no implementation) verifying `map_keep_false(xs, fn)` applies `fn` to every element and preserves `false` results in the returned array.",
            "local r = map_keep_false({1, 2, 3}, function(x) return x % 2 == 0 end)\nassert(#r == 3 and r[1] == false and r[2] == true and r[3] == false)",
            "function map_keep_false(xs, fn) local o={}; for i=1,#xs do o[i]=fn(xs[i]) end return o end",
            "function map_keep_false(xs, fn) local o={}; for i,v in ipairs(xs) do o[i]=fn(v) end return o end",
            "function map_keep_false(xs, fn) local o={}; for i=1,#xs do o[i]=fn(xs[i]) or 'none' end return o end",
        ),
        (
            "pair_diffs",
            "Write plain Lua 5.4 `assert(...)` statements ONLY (no fences, no implementation) testing `pair_diffs(xs)` returning `{xs[2]-xs[1], xs[3]-xs[2], ...}` (empty for length `< 2`).",
            "local out = pair_diffs({5, 8, 3, 3})\nassert(table.concat(out, ':') == '3:-5:0')\nassert(#pair_diffs({4}) == 0 and #pair_diffs({}) == 0)",
            "function pair_diffs(xs) local o={}; for i=2,#xs do o[i-1]=xs[i]-xs[i-1] end return o end",
            "function pair_diffs(xs) local o={}; for i=1,#xs-1 do o[i]=xs[i+1]-xs[i] end return o end",
            "function pair_diffs(xs) local o={}; for i=2,#xs do o[i-1]=math.abs(xs[i]-xs[i-1]) end return o end",
        ),
        (
            "count_chars",
            "Write plain Lua 5.4 `assert(...)` tests ONLY (no Markdown, no implementation) for `count_chars(s, ch)` counting literal occurrences of 1-byte string `ch` in `s` (including regex metacharacters like `.` or `%`).",
            "assert(count_chars('a.b.c.', '.') == 3)\nassert(count_chars('100%%!', '%') == 2)\nassert(count_chars('hello', 'z') == 0)",
            "function count_chars(s, ch) local n,b=0,ch:byte(1); for i=1,#s do if s:byte(i)==b then n=n+1 end end return n end",
            "function count_chars(s, ch) local n=0; for i=1,#s do if s:sub(i,i)==ch then n=n+1 end end return n end",
            "function count_chars(s, ch) local _, n = s:gsub(ch, ''); return n end",
        ),
        (
            "split_pairs",
            "Write plain Lua 5.4 `assert(...)` statements ONLY (no fences, no implementation) for `split_pairs(xs)` returning chunks of size 2 including a final 1-element chunk when `#xs` is odd.",
            "local p = split_pairs({1, 2, 3, 4, 5})\nassert(#p == 3 and #p[1] == 2 and p[1][1] == 1 and p[1][2] == 2 and #p[3] == 1 and p[3][1] == 5)\nassert(#split_pairs({}) == 0)",
            "function split_pairs(xs) local o={}; for i=1,#xs,2 do local c={xs[i]}; if i+1<=#xs then c[2]=xs[i+1] end o[#o+1]=c end return o end",
            "function split_pairs(xs) local o={}; for i=1,#xs,2 do o[#o+1]={table.unpack(xs,i,math.min(i+1,#xs))} end return o end",
            "function split_pairs(xs) local o={}; for i=1,#xs-1,2 do o[#o+1]={xs[i],xs[i+1]} end return o end",
        ),
        (
            "zip_shorter",
            "Write plain Lua 5.4 `assert(...)` tests ONLY (no Markdown, no implementation) for `zip_shorter(a, b)` returning `{ {a[1], b[1]}, ... }` up to `math.min(#a, #b)`.",
            "local z = zip_shorter({1, 2, 3}, {'x', 'y'})\nassert(#z == 2 and z[1][1] == 1 and z[1][2] == 'x' and z[2][1] == 2 and z[2][2] == 'y')\nassert(#zip_shorter({}, {1}) == 0)",
            "function zip_shorter(a, b) local o={}; for i=1,math.min(#a,#b) do o[i]={a[i],b[i]} end return o end",
            "function zip_shorter(a, b) local o,i={},1; while i<=#a and i<=#b do o[i]={a[i],b[i]}; i=i+1 end return o end",
            "function zip_shorter(a, b) local o={}; for i=1,math.max(#a,#b) do o[i]={a[i],b[i]} end return o end",
        ),
        (
            "is_sorted_asc",
            "Write plain Lua 5.4 `assert(...)` tests ONLY (no fences, no implementation) for `is_sorted_asc(xs)` returning `true` when `xs` is non-decreasing (`xs[i-1] <= xs[i]`), including duplicates and empty tables.",
            "assert(is_sorted_asc({}) == true)\nassert(is_sorted_asc({5}) == true)\nassert(is_sorted_asc({1, 2, 2, 4}) == true)\nassert(is_sorted_asc({1, 3, 2}) == false)",
            "function is_sorted_asc(xs) for i=2,#xs do if xs[i]<xs[i-1] then return false end end return true end",
            "function is_sorted_asc(xs) for i=1,#xs-1 do if xs[i]>xs[i+1] then return false end end return true end",
            "function is_sorted_asc(xs) for i=2,#xs do if xs[i]<=xs[i-1] then return false end end return true end",
        ),
        (
            "trim_spaces",
            "Give bare Lua 5.4 assertions (no fences or implementation) confirming `trim_spaces(s)` strips edge whitespace while keeping interior spaces.",
            "local a = trim_spaces('  oak tree  ')\nlocal b = trim_spaces('\\t\\nhi\\n')\nlocal c = trim_spaces('   ')\nassert(a == 'oak tree' and b == 'hi' and c == '')",
            "function trim_spaces(s) return (s:match('^%s*(.-)%s*$')) end",
            "function trim_spaces(s) local a = s:gsub('^%s+', ''); return (a:gsub('%s+$', '')) end",
            "function trim_spaces(s) return (s:gsub('%s+', '')) end",
        ),
        (
            "abs_diff",
            "Give bare Lua 5.4 assertions (no Markdown or implementation) testing `abs_diff(a, b)` for `|a - b|` across signed and equal inputs.",
            "local d1, d2 = abs_diff(3, 8), abs_diff(8, 3)\nassert(d1 == 5 and d2 == 5)\nassert(abs_diff(-4, 2) == 6 and abs_diff(7, 7) == 0)",
            "function abs_diff(a, b) return math.abs(a - b) end",
            "function abs_diff(a, b) return a >= b and (a - b) or (b - a) end",
            "function abs_diff(a, b) return a - b end",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (entry, user, ref_tests, ref_impl, alt_impl, mut_impl) in enumerate(specs):
        split = "dev" if idx < 10 else "test"
        num = idx + 1 if split == "dev" else idx - 9
        tag = "D" if split == "dev" else "T"
        rows.append(
            {
                "id": f"EV1-LUA-T-{tag}{num:02d}",
                "family_id": f"EV1-LUA-T-{tag}{num:02d}",
                "dataset": "lua",
                "split": split,
                "primary_intent": "test",
                "output_format": "code",
                "entry_name": entry,
                "messages": [{"role": "user", "content": user}],
                "reference_answer": ref_tests,
                "reference": ref_impl,
                "alternate": alt_impl,
                "mutant": mut_impl,
            }
        )
    return rows


def _lua_predict_items() -> list[dict[str, Any]]:
    """30 distinct Lua 5.4 stdout-prediction tasks (10 dev + 20 test)."""
    programs = [
        # --- DEV (10) ---
        ("for i = 10, 4, -3 do print(i) end", "10\n7\n4"),
        ("local a, b = 3, 7\na, b = b, a + b\nprint(a)\nprint(b)", "7\n10"),
        ("print(false or 0)\nprint(0 and false)\nprint(nil or '')", "0\nfalse\n"),
        ("local s = 'lighthouse'\nprint(s:sub(-5, -1))\nprint(s:sub(1, 5))", "house\nlight"),
        ("local function pair() return 4, 9 end\nprint(pair(), 1)\nprint((pair()))", "4\t1\n4"),
        ("local t = {10, 20, 30}\ntable.insert(t, 2, 15)\ntable.remove(t, 4)\nprint(table.concat(t, '-'))", "10-15-20"),
        ("local function acc(x) return function(y) x = x + y; return x end end\nlocal f = acc(5)\nprint(f(2))\nprint(f(3))", "7\n10"),
        ("local base = {port = 80}\nlocal cfg = setmetatable({host = 'oak'}, {__index = base})\nprint(cfg.host)\nprint(cfg.port)\nprint(rawget(cfg, 'port'))", "oak\n80\nnil"),
        ("local function f(...) print(select('#', ...)); print(select(2, ...)) end\nf('a', nil, 'c')", "3\nnil\tc"),
        ("local n = 0\nfor i = 1, 4 do\n  for j = 1, 4 do\n    if j == 3 then break end\n    n = n + 1\n  end\nend\nprint(n)", "8"),
        # --- TEST (20) ---
        ("print(7 // 2)\nprint(-7 // 2)\nprint(-7 % 2)", "3\n-4\n1"),
        ("local x = 1\ndo\n  local x = 5\n  x = x + 2\n  print(x)\nend\nprint(x)", "7\n1"),
        ("local t = {1, 2, nil, 4}\nlocal c = 0\nfor _ in ipairs(t) do c = c + 1 end\nprint(c)", "2"),
        ("print(string.rep('ab', 3, ':'))\nprint(string.reverse('kiln'))", "ab:ab:ab\nnlik"),
        ("local p = {x = 2, y = 5}\nlocal q = p\nq.x = p.y * 3\nprint(p.x - q.y)", "10"),
        ("local s = '2026-04-19'\nlocal y, m, d = s:match('(%d+)%-(%d+)%-(%d+)')\nprint(d .. '/' .. m .. '/' .. y)", "19/04/2026"),
        ("local t = {5, 1, 4, 2}\ntable.sort(t, function(a, b) return a > b end)\nprint(table.concat(t, ','))", "5,4,2,1"),
        ("local function g(x) return x * 2, x + 1 end\nlocal p, q, r = g(6)\nprint(p)\nprint(q)\nprint(r)", "12\n7\nnil"),
        ("local s, n = ('banana'):gsub('a', 'o', 2)\nprint(s)\nprint(n)", "bonona\n2"),
        ("local mt = {__add = function(a, b) return {v = a.v + b.v} end}\nlocal x = setmetatable({v = 4}, mt)\nlocal y = setmetatable({v = 6}, mt)\nprint((x + y).v)", "10"),
        ("local ok, msg = pcall(function() error('halt', 0) end)\nprint(ok)\nprint(msg)", "false\nhalt"),
        ("local s = ''\nfor i = 1, 5 do\n  if i % 2 == 1 then s = s .. i end\nend\nprint(s)", "135"),
        ("local t = table.pack(10, nil, 30)\nprint(t.n)\nprint(t[2])\nprint(t[3])", "3\nnil\n30"),
        ("local function fact(n)\n  if n <= 1 then return 1 end\n  return n * fact(n - 1)\nend\nprint(fact(5))", "120"),
        ("local x = 12\nlocal y = 5\nprint(x & y)\nprint(x | y)\nprint(x ~ y)", "4\n13\n9"),
        ("local a, b, c = 1, 2\nprint(a)\nprint(b)\nprint(c)", "1\n2\nnil"),
        ("local w = {'oak', 'elm', 'ash', 'fir'}\nprint(table.concat(w, '/', 2, 3))", "elm/ash"),
        ("local function make()\n  local n = 0\n  return function() n = n + 2; return n end\nend\nlocal it = make()\nprint(it() + it())", "6"),
        ("print(tonumber('1f', 16))\nprint(tonumber('1011', 2))", "31\n11"),
        ("local n = 1\nrepeat\n  n = n * 3\nuntil n > 10\nprint(n)", "27"),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (code, expected) in enumerate(programs):
        split = "dev" if idx < 10 else "test"
        num = idx + 1 if split == "dev" else idx - 9
        tag = "D" if split == "dev" else "T"
        extra_blank_note = " Preserve any blank line." if expected.endswith("\n") or expected.startswith("\n") else ""
        user = (
            f"What does this Lua 5.4 snippet print? Return only the exact stdout lines without fences, omitting only the final newline.{extra_blank_note}\n\n"
            f"```lua\n{code}\n```"
        )
        rows.append(
            {
                "id": f"EV1-LUA-P-{tag}{num:02d}",
                "family_id": f"EV1-LUA-P-{tag}{num:02d}",
                "dataset": "lua",
                "split": split,
                "primary_intent": "predict",
                "output_format": "stdout",
                "program": code,
                "expected_stdout": expected,
                "messages": [{"role": "user", "content": user}],
                "reference_answer": expected,
            }
        )
    return rows


def _lua_explain_items() -> list[dict[str, Any]]:
    """30 distinct Lua 5.4 explanation/review tasks (10 dev + 20 test) — rubric_pending."""
    specs = [
        # (code, question, reference_answer, rubric)
        # --- DEV (10) ---
        (
            "local t = {a = 1}\nlocal u = t\nu.a = 2\nprint(t.a)",
            "Why does this print `2` instead of `1`? Answer in 1-2 sentences without fenced code.",
            "Tables in Lua are assigned by reference, so `u` and `t` refer to the same table; updating `u.a` mutates the table seen through `t`.",
            "Must state tables are referenced (aliased) rather than copied on assignment.",
        ),
        (
            "local t = {10, 20, nil, 40}\nfor i, v in ipairs(t) do print(i, v) end",
            "Why does `40` never get printed here? Reply in 1-2 sentences without fenced code.",
            "`ipairs` iterates sequentially from index `1` and stops at the first `nil` value, so the hole at index `3` terminates the loop before index `4`.",
            "Must explain that ipairs stops at the first nil (index 3).",
        ),
        (
            "local function f() return 1, 2 end\nprint((f()))",
            "Why does this print only `1`? Explain concisely without fenced code.",
            "Enclosing a function call in extra parentheses `(f())` forces Lua to adjust its multiple return list down to a single value, discarding `2`.",
            "Must state parentheses adjust multiple returns to one value.",
        ),
        (
            "local base = {x = 9}\nlocal t = setmetatable({}, {__index = base})\nprint(t.x, rawget(t, 'x'))",
            "Why do `t.x` and `rawget(t, 'x')` disagree here? Answer in 1-2 sentences without fenced code.",
            "`t.x` triggers the `__index` metamethod and falls back to `base.x` (`9`), whereas `rawget` bypasses metatables and reads only keys stored directly in `t` (`nil`).",
            "Must contrast normal table lookup invoking __index with rawget bypassing metatables.",
        ),
        (
            "local function count()\n  local n = 0\n  return function() n = n + 1; return n end\nend",
            "How does the returned function remember `n` after `count()` finishes? Answer in 1-2 sentences without fenced code.",
            "The inner function is a closure that captures the local variable `n` as an upvalue, keeping that variable alive and mutable across subsequent calls.",
            "Must identify closure capturing local variable n as an upvalue.",
        ),
        (
            "local obj = {v = 3}\nfunction obj:inc(d) self.v = self.v + d end\nobj.inc(obj, 2)",
            "Why does calling `obj.inc(obj, 2)` with a dot still work after defining `obj:inc` with a colon? Reply concisely without fenced code.",
            "Defining `function obj:inc(d)` is syntactic sugar for `function obj.inc(self, d)`, so passing `obj` explicitly as the first argument with dot notation matches the hidden `self` parameter.",
            "Must explain colon syntax inserts implicit self parameter.",
        ),
        (
            "local function fact(n)\n  if n <= 1 then return 1 end\n  return n * fact(n - 1)\nend",
            "Why does `local function fact(n)` allow recursion while `local fact = function(n) ... fact(n-1) end` does not? Answer in 1-2 sentences without fenced code.",
            "`local function fact(n)` declares `fact` in scope before compiling the body so the recursive call binds to the local variable, whereas `local fact = function(n)` evaluates the right-hand side before `fact` is in scope.",
            "Must explain local declaration order / scoping difference.",
        ),
        (
            "local s = 'a-b'\nprint(s:find('a-b'))",
            "Why does `s:find('a-b')` fail to match `'a-b'`? Explain in 1-2 sentences without fenced code.",
            "In Lua patterns, `-` is a lazy zero-or-more quantifier rather than a literal hyphen, so `'a-b'` matches zero or more `a`s followed by `b` (matching just `'b'`); pass `1, true` or escape `%-` for a literal hyphen.",
            "Must identify `-` as a pattern quantifier rather than a literal hyphen.",
        ),
        (
            "table.sort(xs, function(a, b) return a <= b end)",
            "What is wrong with using `<=` in a `table.sort` comparator? Reply in 1-2 sentences without fenced code.",
            "`table.sort` requires a strict weak ordering where `comp(a, a)` is always `false`; using `<=` violates irreflexivity on equal elements and can cause runtime errors or infinite/out-of-bounds swaps.",
            "Must explain strict weak ordering / comp(a,a) must be false.",
        ),
        (
            "local ok, val = pcall(function() return false end)",
            "What are `ok` and `val` here, and why? Answer in 1-2 sentences without fenced code.",
            "`ok` is `true` because the callback completed without raising an error, and `val` is `false` because `pcall` returns the function's own return values after the status boolean.",
            "Must state ok is true (no error) and val is false (returned value).",
        ),
        # --- TEST (20) ---
        (
            "local n = 0\nif n then print('truthy') end",
            "Why does this print `'truthy'` in Lua? Answer in 1-2 sentences without fenced code.",
            "In Lua, only `false` and `nil` are falsy, so `0` (and empty strings) evaluate as truthy in conditions.",
            "Must state only false and nil are falsy in Lua.",
        ),
        (
            "local s = 'hi'\nlocal t = s .. 5\nprint(type(t))",
            "What does this print and why? Answer concisely without fenced code.",
            "It prints `string` because the `..` concatenation operator coerces numeric operands to strings and produces a new string.",
            "Must state string and numeric-to-string coercion by `..`.",
        ),
        (
            "local t = {1, 2, 3}\nfor i = 1, #t do table.remove(t, i) end",
            "Why does this loop fail to empty `t`? Reply in 1-2 sentences without fenced code.",
            "The numeric `for` limit `#t` is evaluated once at loop entry, and each `table.remove` shifts later elements left so alternating items are skipped and later indices become nil.",
            "Must explain shifting left skips elements and/or fixed loop bound.",
        ),
        (
            "local function f(x)\n  local y = x + 1\n  return y\nend\nprint(y)",
            "Why does `print(y)` output `nil`? Reply concisely without fenced code.",
            "`y` is declared `local` inside `f`, so it is inaccessible outside the function and `print(y)` reads an undefined global variable `y`, which defaults to `nil`.",
            "Must explain local lexical scope vs undefined global returning nil.",
        ),
        (
            "local a, b = 1, 2\na, b = b, a",
            "Why does `a, b = b, a` swap values without a temporary variable? Reply in 1-2 sentences without fenced code.",
            "Lua evaluates the entire right-hand expression list (`b, a`) before assigning to the left-hand variables, so neither variable is overwritten before both values are read.",
            "Must state RHS is fully evaluated before assignments occur.",
        ),
        (
            "local function g() return 10, 20 end\nlocal t = {g(), 30}",
            "What elements end up in `t` and why? Answer in 1-2 sentences without fenced code.",
            "`t` contains `{10, 30}` because a multi-return call only expands all its results when it is the last element in a table constructor; in an earlier position it is adjusted to one value.",
            "Must state {10, 30} and non-final position adjusts to single value.",
        ),
        (
            "print(1 == '1')",
            "What does `print(1 == '1')` output and why? Answer concisely without fenced code.",
            "It prints `false` because Lua's `==` operator never coerces values of different types; a number and a string are always unequal.",
            "Must state false and no type coercion in `==`.",
        ),
        (
            "local t = {[0] = 'zero', [1] = 'one', [2] = 'two'}\nprint(#t)",
            "Why does `#t` print `2` instead of `3`? Explain concisely without fenced code.",
            "Lua's length operator `#` inspects positive integer sequence indices starting at `1`, so the key `0` is stored in the hash part and ignored by `#t`.",
            "Must explain `#` counts 1-based sequence indices and ignores key 0.",
        ),
        (
            "print(-7 // 2, -7 / 2)",
            "Why does `-7 // 2` yield `-4` rather than `-3`? Reply concisely without fenced code.",
            "Lua's `//` operator performs floor division toward negative infinity, so `-3.5` floors down to `-4` rather than truncating toward zero.",
            "Must explain floor division toward negative infinity.",
        ),
        (
            "local s = 'abc'\ns:upper()\nprint(s)",
            "Why does this print `'abc'` instead of `'ABC'`? Answer concisely without fenced code.",
            "Strings in Lua are immutable, so `s:upper()` returns a new uppercase string without modifying `s` in place.",
            "Must state strings are immutable and upper returns a new string.",
        ),
        (
            "local t = {a = 1, b = 2}\nt.a = nil",
            "What does assigning `t.a = nil` do to the table `t`? Reply in 1-2 sentences without fenced code.",
            "Assigning `nil` to a table key removes that key-value entry from `t`, so `pairs(t)` will no longer visit `'a'`.",
            "Must state assigning nil deletes the key from the table.",
        ),
        (
            "local function f(a, b) return a, b end\nlocal x = f(5)",
            "What values do `a`, `b`, and `x` receive? Reply concisely without fenced code.",
            "`a` receives `5`, omitted parameter `b` defaults to `nil`, and `x` receives `5` while the extra `nil` return is discarded.",
            "Must state omitted params become nil and extra returns are discarded.",
        ),
        (
            "local s = ''\nfor i = 1, 10000 do s = s .. 'x' end",
            "Why is repeated `..` concatenation in a large loop slow in Lua, and what is the idiomatic alternative? Reply in 1-2 sentences without fenced code.",
            "Because strings are immutable, each `s .. 'x'` allocates and copies the growing string in quadratic total time; collecting parts in a table and calling `table.concat` runs in linear time.",
            "Must mention string immutability/copying and table.concat.",
        ),
        (
            "local t = setmetatable({}, {__newindex = function(tbl, k, v) rawset(tbl, k, v * 2) end})",
            "Why does the `__newindex` handler use `rawset` instead of `tbl[k] = v * 2`? Answer concisely without fenced code.",
            "Assigning `tbl[k] = v * 2` on a missing key inside `__newindex` would invoke `__newindex` recursively until stack overflow, whereas `rawset` writes directly to the table bypassing metamethods.",
            "Must explain avoiding infinite recursion on __newindex via rawset.",
        ),
        (
            "local a = {1, 2}\nlocal b = {1, 2}\nprint(a == b)",
            "Why does `a == b` print `false` even though both tables hold `{1, 2}`? Reply concisely without fenced code.",
            "Without a custom `__eq` metamethod, Lua compares tables by reference identity rather than contents, and `a` and `b` are two distinct table instances.",
            "Must explain reference/identity equality for tables without __eq.",
        ),
        (
            "for k, v in pairs({a = 1, b = 2, c = 3}) do print(k) end",
            "Can you rely on this loop printing `a`, `b`, `c` in alphabetical order? Answer in 1-2 sentences without fenced code.",
            "No; `pairs` traverses hash table keys in an unspecified order, so deterministic ordering requires collecting keys into a sequence and calling `table.sort`.",
            "Must state pairs order is unspecified and sorting keys is required.",
        ),
        (
            "local function wrap(x) return x and 'yes' or 'no' end\nprint(wrap(false))",
            "What happens if `'yes'` in `x and 'yes' or 'no'` is replaced by `false`? Explain concisely without fenced code.",
            "The idiom breaks because when `x` is truthy, `x and false` evaluates to `false`, causing `or 'no'` to trigger and return `'no'` instead of `false`.",
            "Must explain ternary idiom fails when the true-branch value is false or nil.",
        ),
        (
            "local x = 1 / 0\nprint(x == x, (0 / 0) == (0 / 0))",
            "Why does `(0 / 0) == (0 / 0)` evaluate to `false`? Answer concisely without fenced code.",
            "`0 / 0` produces IEEE 754 NaN (Not-a-Number), which by definition is never equal to any value including itself, whereas infinity (`1 / 0`) equals itself.",
            "Must identify 0/0 as NaN and NaN ~= NaN.",
        ),
        (
            "local function f(...)\n  return select('#', ...)\nend",
            "Why is `select('#', ...)` safer than `#{...}` for counting varargs? Reply in 1-2 sentences without fenced code.",
            "`select('#', ...)` returns the exact count of passed arguments including embedded and trailing `nil`s without allocating a table, whereas `#{...}` can stop early at `nil` holes.",
            "Must contrast exact count with nil holes in `{...}`.",
        ),
        (
            "local co = coroutine.create(function() coroutine.yield(1); return 2 end)\nprint(coroutine.resume(co))\nprint(coroutine.resume(co))",
            "What do the two `coroutine.resume` calls return? Answer concisely without fenced code.",
            "The first returns `true, 1` when the coroutine yields, and the second returns `true, 2` when the coroutine finishes normally.",
            "Must state true,1 then true,2.",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (code, q, ref, rubric) in enumerate(specs):
        split = "dev" if idx < 10 else "test"
        num = idx + 1 if split == "dev" else idx - 9
        tag = "D" if split == "dev" else "T"
        user = f"{q}\n\n```lua\n{code}\n```"
        rows.append(
            {
                "id": f"EV1-LUA-X-{tag}{num:02d}",
                "family_id": f"EV1-LUA-X-{tag}{num:02d}",
                "dataset": "lua",
                "split": split,
                "primary_intent": "explain",
                "output_format": "explanation",
                "messages": [{"role": "user", "content": user}],
                "reference_answer": ref,
                "rubric": rubric,
            }
        )
    return rows


def _lua_clarify_items() -> list[dict[str, Any]]:
    """30 distinct Lua 5.4 clarification tasks (10 dev + 20 test) — rubric_pending."""
    specs = [
        # --- DEV (10) ---
        ("Write a Lua function `trim_log(entries, n)` to shorten a log list.", "Should `trim_log` keep the first `n` entries or the last `n` entries, and should it mutate `entries` or return a copy?", "Missing whether to keep leading or trailing entries (and mutation vs copy)."),
        ("Write a Lua function `merge_maps(a, b)` to combine two lookup tables.", "When the same key exists in both `a` and `b`, should `b`'s value overwrite `a`'s, keep `a`'s, or combine them?", "Missing key-collision precedence rule."),
        ("Write a Lua function `filter_dates(rows, cutoff)` to filter event rows by date.", "Should events dated strictly on `cutoff` be included or excluded, and what date format is stored in each row?", "Missing inclusive/exclusive boundary and row schema."),
        ("Write a Lua function `rank_teams(teams)` to sort teams by points.", "Should teams be sorted from highest to lowest points, and how should ties in points be broken?", "Missing sort direction and tie-breaking rule."),
        ("Write a Lua function `dedup_records(items)` to remove duplicate records.", "Which field defines a duplicate, and should the first or last occurrence be kept?", "Missing deduplication key and first-vs-last retention policy."),
        ("Write a Lua function `normalize_code(s)` to clean product codes.", "What exact characters should be stripped or uppercased/lowercased when normalizing a product code?", "Missing normalization rules."),
        ("Write a Lua function `parse_duration(text)` to convert a duration string into a number.", "What input units and formats should `parse_duration` accept, and should it return seconds or minutes?", "Missing input format and output unit."),
        ("Write a Lua function `find_item(inventory, query)` to look up an item.", "Should `find_item` match by exact ID or case-insensitive substring on name, and what should it return when nothing matches?", "Missing match field/strategy and not-found return value."),
        ("Write a Lua function `round_price(amount)` to round prices.", "Should `round_price` round to whole integers or two decimal places, and how should `.5` midpoint ties be rounded?", "Missing decimal precision and midpoint rounding rule."),
        ("Write a Lua function `slice_window(xs, center, radius)` to extract nearby elements.", "How should `slice_window` handle indices that extend past `1` or `#xs`—clamp to bounds, wrap around, or pad?", "Missing out-of-bounds handling."),
        # --- TEST (20) ---
        ("Write a Lua function `batch_orders(orders, cap)` to group orders into batches.", "Is `cap` a maximum number of orders per batch or a maximum sum of an order field like weight or cost?", "Missing meaning of cap."),
        ("Write a Lua function `format_phone(raw)` to format phone numbers.", "Which country format and punctuation layout should `format_phone` produce, and how should invalid lengths be handled?", "Missing target format and error handling."),
        ("Write a Lua function `diff_lists(old, new)` to compare two sequences.", "Should `diff_lists` treat the inputs as unordered sets or positional sequences, and what output shape should it return?", "Missing set vs positional semantics and return format."),
        ("Write a Lua function `compact_table(t)` to remove empty entries.", "Which values count as empty (only `nil`, or also empty strings, `false`, and empty subtables) and should it preserve sequence order?", "Missing definition of empty values."),
        ("Write a Lua function `score_quiz(answers, key)` to compute a quiz score.", "Should wrong or blank answers deduct points or score zero, and should the function return a raw count or a percentage?", "Missing scoring weights and return scale."),
        ("Write a Lua function `extract_tags(text)` to pull tags out of a note.", "What syntax marks a tag in `text` (for example `#tag` or `[tag]`), and should duplicates or casing be preserved?", "Missing tag delimiter syntax and deduplication/casing rule."),
        ("Write a Lua function `rotate_grid(grid)` to rotate a 2D Lua table.", "Should `rotate_grid` rotate 90 degrees clockwise or counterclockwise, and should it return a new table or modify `grid` in place?", "Missing rotation direction."),
        ("Write a Lua function `validate_user(rec)` to check a user record.", "Which fields are required in `rec`, what constraints must they satisfy, and what error format should failed validation return?", "Missing validation schema and return contract."),
        ("Write a Lua function `compress_spaces(lines)` to clean up lines of text.", "Should `compress_spaces` preserve leading indentation or collapse all whitespace runs including blank lines?", "Missing indentation and blank-line rules."),
        ("Write a Lua function `lookup_rate(table_rates, tier)` to get a rate.", "What should `lookup_rate` return when `tier` is missing or falls between defined tiers?", "Missing fallback/interpolation behavior."),
        ("Write a Lua function `prune_cache(cache, max_age)` to expire old entries.", "Which timestamp field and unit does each cache entry store, and what reference `now` time should be passed?", "Missing timestamp schema and clock parameter."),
        ("Write a Lua function `split_name(full_name)` to split a person's name.", "How should names with middle names, suffixes, or a single word be split between first and last name?", "Missing handling of multi-part and single-token names."),
        ("Write a Lua function `summarize_sales(rows)` to aggregate sales.", "Which field should rows be grouped by (such as region, product, or date), and which summary metrics should be computed?", "Missing grouping key and aggregation metrics."),
        ("Write a Lua function `mask_token(s)` to hide part of a sensitive string.", "How many leading or trailing characters should remain visible, and what masking character should replace the rest?", "Missing visible character count and mask symbol."),
        ("Write a Lua function `sort_versions(vers)` to order version strings.", "Are version strings numeric dot-separated tuples like `1.10.2`, and can they include prerelease tags like `-beta`?", "Missing version grammar."),
        ("Write a Lua function `flatten_map(tbl)` to flatten a nested table.", "What key separator should join nested keys, and should array tables be flattened by index or left intact?", "Missing separator and array handling."),
        ("Write a Lua function `sample_items(xs, k)` to pick `k` items from a table.", "Should the selection be deterministic (for example evenly spaced or seeded) or random, and is sampling with or without replacement?", "Missing sampling strategy and replacement policy."),
        ("Write a Lua function `convert_temp(val, unit)` to convert temperatures.", "Which source and target temperature scales (Celsius, Fahrenheit, Kelvin) should `unit` specify?", "Missing source/target scale convention."),
        ("Write a Lua function `merge_intervals(spans)` to combine ranges.", "Should adjacent ranges like `[1, 3]` and `[3, 5]` (or integer `[1, 3]` and `[4, 5]`) be merged, and are input spans already sorted?", "Missing adjacency/touching merge rule."),
        ("Write a Lua function `truncate_text(s, limit)` to shorten strings.", "Should `limit` count bytes or UTF-8 characters, and should an ellipsis like `'...'` be appended within that limit?", "Missing unit (bytes vs UTF-8) and ellipsis rule."),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (user, ref, rubric) in enumerate(specs):
        split = "dev" if idx < 10 else "test"
        num = idx + 1 if split == "dev" else idx - 9
        tag = "D" if split == "dev" else "T"
        rows.append(
            {
                "id": f"EV1-LUA-C-{tag}{num:02d}",
                "family_id": f"EV1-LUA-C-{tag}{num:02d}",
                "dataset": "lua",
                "split": split,
                "primary_intent": "clarify",
                "output_format": "question",
                "messages": [{"role": "user", "content": user}],
                "reference_answer": ref,
                "rubric": rubric,
            }
        )
    return rows


def build_lua_eval_items() -> list[dict[str, Any]]:
    """Return all 210 Lua eval items (70 dev + 140 blind test)."""
    items = (
        _lua_impl_items()
        + _lua_fix_items()
        + _lua_edit_items()
        + _lua_test_items()
        + _lua_predict_items()
        + _lua_explain_items()
        + _lua_clarify_items()
    )
    assert len(items) == 210
    return items
