"""Zero-leakage Hula anchor suite for Stage-0 spectral grafting.

Balances four domains matched to Project Hula's pretraining and evaluation mix:
  1. prose_narrative   : technical writing, dialogue, narrative & entity coreference
  2. lua_code          : idiomatic Lua 5.4 functions, tables, loops, closures & traces
  3. reasoning_rules   : deductive chains, state tracking, arithmetic & conditionals
  4. general_code_math : clean Python/C/JS algorithms & step-by-step math

All passages are original and held strictly disjoint from Hula validation shards,
`data/eval/quick_mid_2048_v1.json`, and `data/loop_fuel/lua_eval_v1/eval/val_pairs.jsonl`.
"""

from __future__ import annotations

import hashlib
from typing import List, Tuple

PROSE_NARRATIVE_ANCHORS: list[str] = [
    """Before replacing a bridge deck, engineers measure both dead load and cyclic traffic stress.
A thin overlay saves weight in the short term, yet thermal expansion opens hairline cracks along the joints if drainage channels stay clogged through winter.
Once water reaches the reinforcing bars, corrosion expands the steel and spalls the surrounding concrete from inside out.""",
    """Mara checked the tide chart taped beside the galley door and pulled her wool cap lower.
Her brother Devon had left the mooring line coiled neatly on the forward cleat, though he forgot to latch the battery box under the bench.
She snapped the brass catch shut, listened to the bilge pump cycle twice, and stepped onto the wet pier before the ferry horn sounded.""",
    """A good index in a relational database trades write speed for predictable lookup latency.
B-trees keep keys sorted inside fixed-size pages so range scans read sequential blocks from disk instead of chasing scattered pointers.
When a table accepts mostly append-only logs, a log-structured merge tree batches small writes in memory and compacts sorted runs in the background.""",
    """During the dry season, valley farmers open the upper sluice gate before dawn so evaporation steals less water from the clay ditches.
Each plot receives a timed share measured by a notched cedar post rather than a mechanical meter.
Because every household depends on the same canal, repairing a collapsed bank is treated as a shared Saturday obligation.""",
    """Question: Why do mountain lakes often look intensely turquoise in late summer?
Answer: Glacial meltwater carries fine rock flour suspended in the water column.
Those microscopic mineral particles scatter shorter blue-green wavelengths while absorbing longer red light, giving the basin a bright opaque tint even on overcast afternoons.""",
    """Nora slid the brass caliper across the cedar soundboard and penciled 2.4 millimeters near the bridge plate.
If she shaved the spruce braces any thinner, the top would project louder at first but belly upward under medium-gauge steel strings within two seasons.
She set the thumb plane aside and tapped the lower bout with her knuckle, listening for a clean ring.""",
    """Packet loss over wireless links rarely means congestion in the same way it does on wired fiber.
Interference from neighboring channels or a passing truck can corrupt a single frame without any queue filling up at the router.
Modern transport protocols distinguish random corruption from sustained delay growth so throughput does not collapse after one dropped burst.""",
    """The archive room smelled of linen bindings and dry cedar shelves.
Inside the third cabinet, Priya found three ledgers from the municipal waterworks dated between 1912 and 1919.
Each entry listed the pump station pressure at noon, the coal tonnage burned since midnight, and the initials of the shift foreman who signed off on the gauge.""",
    """Sourdough fermentation balances two organisms that thrive at slightly different temperatures.
Wild yeasts produce carbon dioxide faster in a warm kitchen, while lactic acid bacteria build deeper tang during a cold overnight rest.
Bakers steer both flavor and crumb structure simply by adjusting hydration, starter ratio, and proofing time.""",
    """When Sam asked whether the trail looped back to the trailhead, the ranger pointed past the basalt ridge.
The southern fork drops gently through aspen groves and crosses a wooden footbridge over Alder Creek.
The northern fork climbs loose scree to the fire lookout, where afternoon thunderheads tend to build quickly after two o'clock.""",
    """Floating-point numbers represent values across a wide dynamic range by storing a sign, an exponent, and a fixed number of significand bits.
Because spacing between adjacent representable numbers doubles with every power of two, adding a tiny increment to a large running sum can lose precision silently.
Compensated summation keeps a separate error term so small contributions accumulate accurately over millions of terms.""",
    """Every autumn the observatory replaces the desiccant cartridges inside the spectrograph housing.
Even trace humidity condenses on chilled detector windows and distorts narrow absorption lines near the infrared edge.
Technicians record the dew point before sealing the flange and verify dark-frame noise with the dome shutter closed.""",
    """Dialogue:
"Did the shipment of bronze bushings arrive before noon?" asked Tomas.
"Half of it did," replied Elena, flipping through the packing slip. "The metric sleeves are on rack four, but the flanged bearings were backordered until Thursday."
"Then let's finish reaming the housing today so assembly takes twenty minutes once they land." """,
    """Memory bandwidth often limits small neural network decoding more than raw arithmetic throughput.
Generating one token at a time reads every model weight matrix from main GPU memory just to perform a single vector-matrix product.
Keeping shared weights small enough to stay resident in on-chip L2 cache turns a bandwidth-bound loop into a compute-efficient inner kernel.""",
    """In coastal redwood groves, summer fog supplies a large fraction of the moisture trees need during rainless months.
Fine needles comb droplets from drifting marine air until water drips steadily onto the duff below.
Shallow interlocking roots spread widely rather than deep, anchoring tall trunks against winter gales.""",
    """Before signing a software release, the build system hashes every source file, dependency lockfile, and compiler flag into a manifest.
If two engineers run the pipeline on separate machines and get different digests, they inspect timestamp injection or nondeterministic file ordering first.
Reproducible builds let teams verify that a binary matches the audited code rather than trusting a single workstation.""",
    """Clara watched the kiln pyrometer climb past nine hundred degrees while stacking stoneware bowls on the cooling rack.
Reduction firing starves the chamber of oxygen briefly, pulling atoms out of iron-bearing glazes and shifting warm browns toward slate blue.
Opening the damper ten minutes too early turns the whole shelf dull olive instead.""",
    """Garbage collectors face a classic trade-off between throughput, pause latency, and memory overhead.
Generational collectors exploit the observation that most allocated objects die young, scanning a small nursery quickly without touching long-lived structures.
Concurrent marking trims worst-case stop-the-world pauses at the cost of write barriers on pointer updates.""",
    """At the town meeting, residents debated converting the disused rail spur into a gravel bike corridor.
Supporters pointed out that the flat grade connects two elementary schools with the grocery district without crossing the highway.
Adjacent landowners asked for sturdy fencing, clear drainage ditches, and regular brush clearing before construction starts.""",
    """Sound travels roughly four times faster through fresh water than through air because liquid water resists compression far more strongly.
Its higher density would slow waves down on its own, yet the huge jump in bulk modulus dominates the ratio.
As a result, submerged hydrophones detect distant ship hulls long before any rumble reaches the surface.""",
    """Owen sorted the brass screws by thread pitch while the rain drummed on the corrugated porch roof.
He needed six matching fasteners to rehang the cellar door, whose oak stile had swollen enough to bind against the jamb.
After planing two thin shavings off the latch edge, the door swung shut with a quiet click.""",
    """Cryptographic hash functions are designed so flipping a single input bit changes roughly half the output bits unpredictably.
That avalanche property makes it infeasible to craft two distinct messages with the same digest or to recover the input from the output alone.
Checksums like CRC32 detect accidental transmission errors quickly, but they are linear and never suitable for tamper resistance.""",
    """Bees navigate between blossoms and the hive using both the sun's azimuth and the polarization pattern of blue sky.
Even when clouds obscure the solar disk, small patches of clear sky reveal the sun's bearing through scattered light angles.
Foragers adjust their internal compass continuously as the sun arcs across the sky over the afternoon.""",
    """The librarian noticed that the atlas was missing its foldout map of the river delta.
She checked the circulation log and saw that only one researcher had requested the volume during the previous month.
A quick phone call confirmed the map had slipped inside the visitor's notebook and would be returned intact the next morning.""",
    """Thermal throttling protects laptop processors by lowering clock frequency whenever junction temperature approaches its rated ceiling.
Sustained workloads therefore depend as much on heat-pipe geometry, fin cleanliness, and fan acoustics as on peak boost specifications.
Short benchmarks often hide steady-state slowdowns that appear only after five minutes of continuous load.""",
    """During low tide, tidepool anemones retract their tentacles and close into damp rubbery domes to avoid drying out.
Bits of broken shell stick to their outer columns, reflecting sunlight and camouflaging them against the wet granite ledge.
When incoming surf covers the basin again, they unfurl slowly to sweep plankton from the swirling water.""",
    """Question: How does a heat pump warm a house when outdoor winter air feels cold?
Answer: Even air below freezing holds substantial thermal energy relative to absolute zero.
A refrigerant boils at a still lower temperature in the outdoor coil, absorbs heat from the air, and releases it indoors at higher temperature after compression.""",
    """Hannah sketched three layouts for the community garden on graph paper before ordering cedar planks.
Placing the tall pole-bean trellises along the north edge prevents them from shading the lettuce and radish beds at midday.
She left wide wheelbarrow paths between rows and tucked the compost bins beside the rainwater barrels.""",
    """When two clocks run from independent quartz crystals, tiny manufacturing tolerances cause their frequencies to drift apart by parts per million.
Over several hours, that drift shifts timestamps by milliseconds unless synchronized periodically against a reference server.
Network time protocols filter out asymmetric packet delays and slew the local oscillator smoothly instead of jumping backward.""",
    """The baker dusted the peel with coarse cornmeal and slid four loaves onto the preheated hearth stone.
A quick burst of steam during the first ten minutes keeps the dough skin supple so oven spring expands evenly along the scored slash.
Once the vent opens, dry heat caramelizes the starches into a blistered mahogany crust.""",
]

LUA_CODE_ANCHORS: list[str] = [
    """local function sum_range(a, b)
  local total = 0
  for i = a, b do
    total = total + i
  end
  return total
end
-- sum_range(1, 5) == 15
-- sum_range(4, 6) == 15""",
    """local function filter_even(xs)
  local out = {}
  for i = 1, #xs do
    if xs[i] % 2 == 0 then
      out[#out + 1] = xs[i]
    end
  end
  return out
end
-- filter_even({3, 4, 7, 8, 10}) -> {4, 8, 10}""",
    """local function map_array(xs, fn)
  local res = {}
  for i = 1, #xs do
    res[i] = fn(xs[i], i)
  end
  return res
end
local doubled = map_array({2, 5, 9}, function(v) return v * 2 end)
-- doubled == {4, 10, 18}""",
    """local function count_words(text)
  local counts = {}
  for w in string.gmatch(text, "%a+") do
    local k = string.lower(w)
    counts[k] = (counts[k] or 0) + 1
  end
  return counts
end""",
    """local function reverse_in_place(t)
  local i, j = 1, #t
  while i < j do
    t[i], t[j] = t[j], t[i]
    i = i + 1
    j = j - 1
  end
  return t
end""",
    """local function clamp(x, lo, hi)
  if x < lo then
    return lo
  elseif x > hi then
    return hi
  end
  return x
end
-- clamp(12, 0, 10) == 10
-- clamp(-3, 0, 10) == 0""",
    """local function make_counter(start, step)
  local n = start or 0
  local inc = step or 1
  return function()
    n = n + inc
    return n
  end
end
local c = make_counter(10, 3)
-- c() -> 13, c() -> 16""",
    """local function binary_search(arr, target)
  local lo, hi = 1, #arr
  while lo <= hi do
    local mid = (lo + hi) // 2
    if arr[mid] == target then
      return mid
    elseif arr[mid] < target then
      lo = mid + 1
    else
      hi = mid - 1
    end
  end
  return nil
end""",
    """local function gcd(a, b)
  a, b = math.abs(a), math.abs(b)
  while b ~= 0 do
    a, b = b, a % b
  end
  return a
end
-- gcd(48, 18) == 6""",
    """local function truthy_count(items)
  -- In Lua only false and nil are falsy; 0 and "" are truthy.
  local n = 0
  for i = 1, #items do
    if items[i] then
      n = n + 1
    end
  end
  return n
end
-- truthy_count({0, "", false, true, 1}) == 4""",
    """local Vec2 = {}
Vec2.__index = Vec2

function Vec2.new(x, y)
  return setmetatable({ x = x, y = y }, Vec2)
end

function Vec2:__add(other)
  return Vec2.new(self.x + other.x, self.y + other.y)
end

function Vec2:dot(other)
  return self.x * other.x + self.y * other.y
end""",
    """local function prefix_sums(xs)
  local ps = {}
  local acc = 0
  for i = 1, #xs do
    acc = acc + xs[i]
    ps[i] = acc
  end
  return ps
end
-- prefix_sums({3, 1, 4, 2}) -> {3, 4, 8, 10}""",
    """local function dedup_ordered(xs)
  local seen = {}
  local out = {}
  for i = 1, #xs do
    local v = xs[i]
    if not seen[v] then
      seen[v] = true
      out[#out + 1] = v
    end
  end
  return out
end""",
    """local function shallow_merge(dst, src)
  local out = {}
  for k, v in pairs(dst) do
    out[k] = v
  end
  for k, v in pairs(src) do
    out[k] = v
  end
  return out
end""",
    """local function split_csv(line)
  local fields = {}
  local start = 1
  while true do
    local pos = string.find(line, ",", start, true)
    if not pos then
      fields[#fields + 1] = string.sub(line, start)
      break
    end
    fields[#fields + 1] = string.sub(line, start, pos - 1)
    start = pos + 1
  end
  return fields
end""",
    """local function fib_iter(n)
  local a, b = 0, 1
  for _ = 1, n do
    a, b = b, a + b
  end
  return a
end
-- fib_iter(0) == 0, fib_iter(7) == 13""",
    """local function argmax(xs)
  if #xs == 0 then
    return nil, nil
  end
  local best_i, best_v = 1, xs[1]
  for i = 2, #xs do
    if xs[i] > best_v then
      best_i, best_v = i, xs[i]
    end
  end
  return best_i, best_v
end""",
    """local function flatten_once(nested)
  local out = {}
  for i = 1, #nested do
    local row = nested[i]
    for j = 1, #row do
      out[#out + 1] = row[j]
    end
  end
  return out
end""",
    """local function ring_buffer(cap)
  local buf, head, size = {}, 1, 0
  return {
    push = function(val)
      local idx = ((head - 1 + size) % cap) + 1
      buf[idx] = val
      if size < cap then
        size = size + 1
      else
        head = (head % cap) + 1
      end
    end,
    len = function() return size end,
  }
end""",
    """local function step_sim(x, n)
  for i = 1, n do
    if x % 2 == 0 then
      x = x // 2 + i
    else
      x = x * 3 - 1
    end
  end
  return x
end
-- step_sim(4, 3): i=1 -> 3, i=2 -> 8, i=3 -> 7""",
    """local function invert_table(t)
  local inv = {}
  for k, v in pairs(t) do
    inv[v] = k
  end
  return inv
end""",
    """local function dot_product(a, b)
  local n = math.min(#a, #b)
  local s = 0
  for i = 1, n do
    s = s + a[i] * b[i]
  end
  return s
end""",
    """local function histogram_bins(xs, width)
  local bins = {}
  for i = 1, #xs do
    local b = math.floor(xs[i] / width)
    bins[b] = (bins[b] or 0) + 1
  end
  return bins
end""",
    """local function safe_div(a, b, fallback)
  if b == 0 then
    return fallback
  end
  return a / b
end
-- safe_div(10, 0, -1) == -1""",
    """local function join_with(parts, sep)
  local n = #parts
  if n == 0 then
    return ""
  end
  local out = tostring(parts[1])
  for i = 2, n do
    out = out .. sep .. tostring(parts[i])
  end
  return out
end""",
    """local function transpose(mat)
  local rows = #mat
  local cols = rows > 0 and #mat[1] or 0
  local out = {}
  for c = 1, cols do
    local row = {}
    for r = 1, rows do
      row[r] = mat[r][c]
    end
    out[c] = row
  end
  return out
end""",
    """local function run_length_encode(xs)
  local out = {}
  local i = 1
  while i <= #xs do
    local val, cnt = xs[i], 1
    while i + cnt <= #xs and xs[i + cnt] == val do
      cnt = cnt + 1
    end
    out[#out + 1] = { val, cnt }
    i = i + cnt
  end
  return out
end""",
    """local function memoize(fn)
  local cache = {}
  return function(x)
    local hit = cache[x]
    if hit == nil then
      hit = fn(x)
      cache[x] = hit
    end
    return hit
  end
end""",
    """local function partition(xs, pred)
  local yes, no = {}, {}
  for i = 1, #xs do
    if pred(xs[i]) then
      yes[#yes + 1] = xs[i]
    else
      no[#no + 1] = xs[i]
    end
  end
  return yes, no
end""",
    """local function eval_poly(coeffs, x)
  -- Horner's rule: coeffs[1] is highest degree.
  local acc = 0
  for i = 1, #coeffs do
    acc = acc * x + coeffs[i]
  end
  return acc
end
-- eval_poly({2, -3, 5}, 4) == 25""",
    """local function is_palindrome(s)
  local i, j = 1, #s
  while i < j do
    if string.byte(s, i) ~= string.byte(s, j) then
      return false
    end
    i = i + 1
    j = j - 1
  end
  return true
end""",
    """local function merge_sorted(a, b)
  local out = {}
  local i, j = 1, 1
  while i <= #a and j <= #b do
    if a[i] <= b[j] then
      out[#out + 1] = a[i]
      i = i + 1
    else
      out[#out + 1] = b[j]
      j = j + 1
    end
  end
  while i <= #a do out[#out + 1] = a[i]; i = i + 1 end
  while j <= #b do out[#out + 1] = b[j]; j = j + 1 end
  return out
end""",
    """local function sliding_sum(xs, k)
  local out = {}
  local win = 0
  for i = 1, #xs do
    win = win + xs[i]
    if i > k then
      win = win - xs[i - k]
    end
    if i >= k then
      out[#out + 1] = win
    end
  end
  return out
end""",
    """local function nested_loop_trace(rows, cols)
  local acc = 0
  for r = 1, rows do
    for c = 1, cols do
      if (r + c) % 2 == 0 then
        acc = acc + r * c
      else
        acc = acc - c
      end
    end
  end
  return acc
end""",
    """local function format_kv(tbl)
  local keys = {}
  for k in pairs(tbl) do
    keys[#keys + 1] = k
  end
  table.sort(keys)
  local parts = {}
  for i = 1, #keys do
    local k = keys[i]
    parts[i] = k .. "=" .. tostring(tbl[k])
  end
  return table.concat(parts, "; ")
end""",
    """local function stack_new()
  local s = {}
  return {
    push = function(v) s[#s + 1] = v end,
    pop = function()
      local v = s[#s]
      s[#s] = nil
      return v
    end,
    peek = function() return s[#s] end,
    empty = function() return #s == 0 end,
  }
end""",
]

REASONING_RULES_ANCHORS: list[str] = [
    """Rules:
1. Every granite slab is dense.
2. Everything dense sinks in fresh water.
3. No object that sinks in fresh water floats in a creek.
Fact: Sample K is a granite slab.
Deduction: Sample K is dense, so Sample K sinks in fresh water, therefore Sample K does not float in a creek.""",
    """Inventory trace:
Start with 18 copper rivets in bin A and 7 in bin B.
Move 6 rivets from bin A to bin B: bin A now has 12, bin B has 13.
Use 4 rivets from bin B on the hinge: bin B has 9.
Add 5 new rivets to bin A: bin A has 17, total across both bins is 26.""",
    """Rules:
- If the relay is latched and the pressure exceeds 4 bar, the vent opens.
- If the vent opens, the warning lamp glows amber.
State: The relay is latched. The gauge reads 4.6 bar.
Conclusion: The pressure exceeds 4 bar and the relay is latched, so the vent opens and the warning lamp glows amber.""",
    """Ordering puzzle:
Four crates sit on a loading dock: Alpha, Bravo, Charlie, and Delta.
Bravo is heavier than Alpha. Charlie is lighter than Alpha. Delta is heavier than Bravo.
Sorted from lightest to heaviest: Charlie, Alpha, Bravo, Delta.""",
    """Variable trace:
Set p = 5, q = 2, r = 9.
Step 1: p = p + q -> p = 7.
Step 2: if p > 6 then r = r - p -> r = 2.
Step 3: q = q * r + 1 -> q = 5.
Final values: p = 7, q = 5, r = 2.""",
    """Rules:
1. All spruce planks are softwood.
2. Every softwood board cuts cleanly with a rip blade.
3. Any board that cuts cleanly with a rip blade needs light sanding.
Item: Board 14 is a spruce plank.
Chain: Board 14 -> softwood -> cuts cleanly with a rip blade -> needs light sanding.""",
    """Schedule check:
The clinic opens at 08:30.
Appointment 1 takes 40 minutes, ending at 09:10.
Cleaning takes 15 minutes, ending at 09:25.
Appointment 2 takes 50 minutes, ending at 10:15.
Because the courier arrives at 10:00, Appointment 2 is still in progress when the courier arrives.""",
    """Set membership:
Every brass valve is corrosion-resistant.
Every corrosion-resistant fitting is approved for marine lines.
Nothing approved for marine lines uses uncoated carbon steel.
Given: Part 9 is a brass valve.
Therefore Part 9 is approved for marine lines and does not use uncoated carbon steel.""",
    """Grid walk:
Start at (0, 0) facing north.
Move 3 steps north -> (0, 3).
Turn east and move 4 steps -> (4, 3).
Turn south and move 1 step -> (4, 2).
Manhattan distance from the origin is |4| + |2| = 6.""",
    """Switch logic:
Lamp L turns on if and only if switch A is up and either switch B is up or switch C is down.
Case 1: A=up, B=down, C=up -> B is not up and C is not down -> Lamp L is off.
Case 2: A=up, B=down, C=down -> A is up and C is down -> Lamp L is on.""",
    """Pointer chain:
Node 1 points to Node 4.
Node 4 points to Node 2.
Node 2 points to Node 5.
Node 5 points to Node 3.
Following three hops from Node 1: 1 -> 4 -> 2 -> 5. Destination is Node 5.""",
    """Cost breakdown:
A workshop buys 3 spools of wire at 14 dollars each (42 dollars) and 2 packs of connectors at 9 dollars each (18 dollars).
Subtotal is 60 dollars. A 10 percent trade discount removes 6 dollars, leaving 54 dollars before shipping.
Adding 7 dollars for parcel post brings the final invoice to 61 dollars.""",
    """Rules:
1. Every deciduous oak drops its leaves in autumn.
2. Any tree that drops its leaves in autumn enters winter dormancy.
3. No tree in winter dormancy grows fresh shoots during January frost.
Given: The courtyard tree is a deciduous oak.
Answer: It enters winter dormancy and does not grow fresh shoots during January frost.""",
    """State machine:
Mode starts at IDLE.
Event 'start' transitions IDLE -> WARMUP.
Event 'ready' transitions WARMUP -> ACTIVE.
Event 'fault' transitions any state -> SAFE_STOP.
Trace: start -> WARMUP, ready -> ACTIVE, fault -> SAFE_STOP. Final mode is SAFE_STOP.""",
    """Comparison chain:
Tank W holds 120 liters.
Tank X holds half as much as Tank W, so 60 liters.
Tank Y holds 25 liters more than Tank X, so 85 liters.
Tank Z holds twice as much as Tank Y, so 170 liters.
Total capacity of all four tanks is 120 + 60 + 85 + 170 = 435 liters.""",
    """Parity reasoning:
An odd integer plus an odd integer is always even.
An even integer times any integer is even.
Let m = 17 (odd) and n = 23 (odd). Then m + n = 40 is even, so (m + n) * 9 = 360 is guaranteed even without multiplying first.""",
    """Rules:
- All stoneware mugs are kiln-fired.
- Every kiln-fired vessel resists boiling water.
- No vessel that resists boiling water melts on a warming plate.
Fact: Cup 7 is a stoneware mug.
Therefore Cup 7 resists boiling water and does not melt on a warming plate.""",
    """Calendar arithmetic:
A contract begins on Monday, Day 1.
Workdays are Monday through Friday; Saturday and Sunday are off.
Day 5 is Friday. Day 8 is Monday. Day 12 is Friday.
A 10-workday milestone finishes at the end of Day 12.""",
    """Contrapositive check:
Rule: If the seal is intact, the vacuum gauge holds below 50 pascals.
Observation: The vacuum gauge rose to 180 pascals.
By contrapositive, the seal is not intact, so technicians inspect the O-ring before restarting the chamber.""",
    """Bucket transfer:
You have a 5-liter jug and a 3-liter jug.
Fill the 5-liter jug (5, 0). Pour into the 3-liter jug until full (2, 3).
Empty the 3-liter jug (2, 0). Pour the remaining 2 liters into the 3-liter jug (0, 2).
Fill the 5-liter jug again (5, 2), then top off the 3-liter jug (4, 3). Exactly 4 liters remain in the large jug.""",
    """Rules:
1. Every certified dive tank passes hydrostatic testing.
2. Every tank that passes hydrostatic testing receives a stamped inspection date.
3. No tank with an expired stamp may be filled at the dock compressor.
Given: Cylinder 3 is certified with a current stamp from this year.
Result: Cylinder 3 has a stamped date and may be filled at the dock compressor.""",
    """Queue simulation:
Jobs arrive in order: J1 (4 min), J2 (2 min), J3 (5 min).
With first-come-first-served scheduling: J1 finishes at t=4, J2 finishes at t=6, J3 finishes at t=11.
With shortest-job-first: J2 finishes at t=2, J1 finishes at t=6, J3 finishes at t=11.
Average completion time drops from (4+6+11)/3 = 7.0 min to (2+6+11)/3 = 6.33 min.""",
    """Tree depth check:
Root R has children A and B.
A has child C. C has children D and E.
B has child F.
Depth of R is 0, A and B are 1, C and F are 2, and D and E are 3.
The maximum leaf depth is 3 and the shallowest leaf is F at depth 2.""",
    """Ratio scaling:
A mortar mix uses 1 part cement, 2 parts lime, and 9 parts sand by volume.
There are 1 + 2 + 9 = 12 total parts.
To prepare 36 buckets of mortar, multiply each component by 3: 3 buckets cement, 6 buckets lime, and 27 buckets sand.""",
    """Rules:
- Every prime number greater than 2 is odd.
- Adding 1 to any odd integer produces an even integer.
- Every even integer greater than 2 is divisible by 2 and therefore composite.
Applying this to p = 29: 29 is prime and greater than 2, so 29 is odd, and 29 + 1 = 30 is composite.""",
    """Constraint satisfaction:
Three workshops (wood, metal, glass) run on Tuesday, Wednesday, and Thursday.
Wood cannot run on Thursday. Glass must run immediately after Metal.
Possible pairs for (Metal, Glass) are (Tue, Wed) or (Wed, Thu).
If (Tue, Wed), Wood would land on Thursday (forbidden). So Metal is Wednesday, Glass is Thursday, and Wood is Tuesday.""",
    """Rate problem:
Pump A fills a cistern in 6 hours (1/6 cistern per hour).
Pump B fills the same cistern in 3 hours (1/3 cistern per hour).
Together they deliver 1/6 + 1/3 = 1/2 cistern per hour, filling the entire cistern in exactly 2 hours.""",
    """Exclusion chain:
Every insulated copper wire is sleeved in polymer.
No polymer-sleeved wire should be clamped directly to a hot exhaust manifold.
Wire H is an insulated copper wire.
Therefore Wire H must be routed away from the exhaust manifold using a heat-shielded standoff.""",
]

GENERAL_CODE_MATH_ANCHORS: list[str] = [
    """def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    mid = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + mid + quicksort(right)""",
    """Solve 3x - 7 = 2x + 9.
Subtract 2x from both sides: x - 7 = 9.
Add 7 to both sides: x = 16.
Check: 3(16) - 7 = 41 and 2(16) + 9 = 41.""",
    """def bfs_shortest_path(graph, start, goal):
    queue = [(start, [start])]
    seen = {start}
    while queue:
        node, path = queue.pop(0)
        if node == goal:
            return path
        for nxt in graph.get(node, ()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, path + [nxt]))
    return None""",
    """Quadratic formula derivation:
Given a*x^2 + b*x + c = 0 with a != 0, divide by a and complete the square:
(x + b / (2a))^2 = (b^2 - 4ac) / (4a^2).
Taking square roots yields x = (-b +/- sqrt(b^2 - 4ac)) / (2a).
For x^2 - 5x + 6 = 0, discriminant is 25 - 24 = 1, so x = 2 or x = 3.""",
    """int popcount32(unsigned int x) {
    int count = 0;
    while (x != 0) {
        x &= (x - 1);
        count++;
    }
    return count;
}""",
    """Matrix multiplication dimension check:
If A has shape (m, k) and B has shape (k, n), then C = A @ B has shape (m, n).
Each entry C[i, j] is the dot product of row i of A with column j of B, taking k multiplications and k - 1 additions.
Total multiply-add operations scale as m * k * n.""",
    """function debounce(fn, delayMs) {
  let timer = null;
  return (...args) => {
    if (timer !== null) clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delayMs);
  };
}""",
    """Bayes' theorem example:
Suppose 1% of batches contain a defective sensor.
A test flags defective batches 95% of the time and falsely flags good batches 5% of the time.
P(flag) = 0.01 * 0.95 + 0.99 * 0.05 = 0.0095 + 0.0495 = 0.059.
P(defective | flag) = 0.0095 / 0.059 ≈ 16.1%.""",
    """def rle_decode(pairs):
    out = []
    for sym, count in pairs:
        out.extend([sym] * count)
    return out""",
    """Derivative of f(x) = x^3 - 4x^2 + 6x - 2:
f'(x) = 3x^2 - 8x + 6.
Check discriminant of f'(x): (-8)^2 - 4(3)(6) = 64 - 72 = -8 < 0.
Since the leading coefficient 3 > 0 and f'(x) has no real roots, f'(x) > 0 everywhere and f is strictly increasing.""",
    """struct RingQueue {
    int *buf;
    int cap;
    int head;
    int count;
};
int rq_push(struct RingQueue *q, int v) {
    if (q->count == q->cap) return 0;
    q->buf[(q->head + q->count) % q->cap] = v;
    q->count++;
    return 1;
}""",
    """Ridge regression closed form:
Minimize ||X W - Y||_F^2 + lambda * ||W||_F^2 with respect to W.
Setting the gradient 2 X^T (X W - Y) + 2 lambda W = 0 gives (X^T X + lambda I) W = X^T Y.
Adding positive lambda along the diagonal guarantees a symmetric positive definite Gram matrix that Cholesky factors stably.""",
    """def merge_intervals(intervals):
    ordered = sorted(intervals)
    merged = []
    for lo, hi in ordered:
        if not merged or lo > merged[-1][1]:
            merged.append([lo, hi])
        else:
            merged[-1][1] = max(merged[-1][1], hi)
    return merged""",
    """Geometric series sum:
Let S = 1 + r + r^2 + ... + r^(n-1).
Multiply by r: r*S = r + r^2 + ... + r^n.
Subtracting gives (1 - r) S = 1 - r^n, so S = (1 - r^n) / (1 - r) for r != 1.
For r = 1/2 and n = 6, S = (1 - 1/64) / (1/2) = 63/32.""",
    """SELECT dept, COUNT(*) AS n_staff, AVG(tenure_years) AS avg_tenure
FROM employees
WHERE active = 1
GROUP BY dept
HAVING COUNT(*) >= 5
ORDER BY avg_tenure DESC;""",
    """Orthogonal Procrustes problem:
Given paired matrices A and B of shape (N, R), minimize ||A Q - B||_F over orthogonal matrices Q^T Q = I.
Compute the SVD of M = A^T B = U Sigma V^T.
The exact minimizer is Q* = U V^T, which preserves all Euclidean norms and inner products.""",
    """def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]""",
    """Modular exponentiation by squaring:
To compute a^e mod m in O(log e) multiplications, maintain result = 1 and base = a % m.
While e > 0: if e is odd multiply result by base mod m, then square base mod m and shift e right by one bit.
For 3^13 mod 7: 3^13 = 3 * (3^2)^6 = 3 * 2^6 = 3 * 64 ≡ 3 * 1 = 3 (mod 7).""",
    """def top_k_indices(values, k):
    indexed = sorted(enumerate(values), key=lambda kv: (-kv[1], kv[0]))
    return [i for i, _ in indexed[:k]]""",
    """Shannon entropy and bits per byte:
If a model assigns probability p_t to target token t, cross-entropy in nats is H_nat = -mean(log p_t).
Summing nats across a UTF-8 document of B bytes and dividing by B * ln(2) yields bits per byte (BPB).
Because BPB normalizes by raw UTF-8 bytes, models with different tokenizers can be compared directly.""",
    """def moving_average(xs, window):
    if window <= 0 or window > len(xs):
        raise ValueError("invalid window")
    total = sum(xs[:window])
    out = [total / window]
    for i in range(window, len(xs)):
        total += xs[i] - xs[i - window]
        out.append(total / window)
    return out""",
    """Singular value decomposition and effective rank:
Write W = U diag(s) V^T with singular values s_1 >= s_2 >= ... >= s_r >= 0.
Normalize p_i = s_i / sum(s) (or squared energy s_i^2 / sum(s^2)) and compute H = -sum(p_i log p_i).
The effective rank exp(H) smoothly measures how many orthogonal directions carry non-negligible energy.""",
    """def is_balanced_brackets(s):
    match = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in s:
        if ch in "([{":
            stack.append(ch)
        elif ch in match:
            if not stack or stack.pop() != match[ch]:
                return False
    return not stack""",
    """Eigenvalues of a 2x2 symmetric matrix [[a, b], [b, d]]:
Trace is t = a + d and determinant is det = a*d - b^2.
The characteristic equation lambda^2 - t*lambda + det = 0 gives lambda = (t +/- sqrt((a - d)^2 + 4b^2)) / 2.
Because the discriminant is a sum of squares, every real symmetric matrix has real eigenvalues.""",
]


def get_hula_anchors() -> List[Tuple[str, str]]:
    """Return `(domain, text)` pairs interleaved so stride-7 validation stays balanced."""
    buckets = [
        ("prose_narrative", PROSE_NARRATIVE_ANCHORS),
        ("lua_code", LUA_CODE_ANCHORS),
        ("reasoning_rules", REASONING_RULES_ANCHORS),
        ("general_code_math", GENERAL_CODE_MATH_ANCHORS),
    ]
    out: List[Tuple[str, str]] = []
    max_len = max(len(items) for _, items in buckets)
    for i in range(max_len):
        for name, items in buckets:
            if i < len(items):
                out.append((name, items[i]))
    return out


def anchor_suite_sha256() -> str:
    """Deterministic digest of the ordered `(domain, text)` anchor suite."""
    h = hashlib.sha256()
    for dom, txt in get_hula_anchors():
        h.update(dom.encode("utf-8"))
        h.update(b"\x00")
        h.update(txt.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()
