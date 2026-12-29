# The first 100 Lua SFT briefs

Use these briefs with the [Lua SFT plan](../../LUA_SFT_PLAN.md). Each row reserves one training conversation. Write a natural request, supply any snippet the user would need, and draft independent checks before the answer. The check column gives one high-value case. Add ordinary cases and any missing boundary conditions. Keep private checks out of the conversation.

Start with the ten examples in the first row. Review each batch before moving on.

| Batch | Implement | Fix | Edit | Test | Predict | Explain | Clarify |
|---|---|---|---|---|---|---|---|
| First 10 | I01–I03 | F01–F02 | E01 | T01 | P01 | X01 | C01 |
| Next 30 | I04–I12 | F03–F08 | E02–E06 | T02–T04 | P02–P04 | X02–X04 | C02 |
| Next 30 | I13–I21 | F09–F14 | E07–E11 | T05–T07 | P05–P07 | X05–X07 | C03 |
| Last 30 | I22–I30 | F15–F20 | E12–E15 | T08–T10 | P08–P10 | X08–X10 | C04–C05 |

## Implement a behavior · 30

Vary the requested interface. Ask for a single expression, a complete function, a closure factory or a small module as appropriate. Make empty-input and mutation rules explicit.

| ID | Request to draft | Check that catches a mistake |
|---|---|---|
| I01 | Write `partition(xs, limit)` returning two new lists, below the limit and at least the limit, preserving order. | A value equal to the limit goes in the second list. Keep duplicates. |
| I02 | Write a plain-text splitter for a nonempty, possibly multi-character separator. Preserve empty fields. | Splitting `"..a...."` on `".."` gives four fields, three empty. |
| I03 | Return a closure that hands out successive ticket numbers starting at a supplied integer. | Interleave two counters. Neither advances the other. |
| I04 | Compute a cart total in integer cents from a list of price and quantity records. | An item with zero quantity contributes nothing. |
| I05 | Turn a list of key/value records into a map. Keep the first value for each key. | A stored false value still counts as present. |
| I06 | Insert a dated event into a sorted list after existing events with the same timestamp. | Equal timestamps preserve arrival order. |
| I07 | Build a FIFO with `push`, `pop` and `size` methods for non-nil values. | Drain completely, push false, then pop again. |
| I08 | Return an iterator over adjacent pairs in a dense list. | A singleton yields no pairs. Three items yield two overlapping pairs. |
| I09 | Write a function that returns the first differing byte position in two strings, or nil if equal. | When one string is a prefix, the first missing byte is the difference. |
| I10 | Format a nonnegative duration in seconds as hours, minutes and seconds with two-digit minimum widths. | Hours can exceed 99. Minutes and seconds must roll over. |
| I11 | Parse a single setting at its first equals sign. Reject an empty key and allow an empty value. | Later equals signs remain in the value. |
| I12 | Combine overlapping closed intervals into a new sorted list without altering the input pairs. | An interval contained in another cannot shorten it. |
| I13 | Create a histogram of ASCII letters, ignoring case and punctuation. | Uppercase and lowercase occurrences share a bucket. |
| I14 | Return the longest common prefix of a nonempty list of ASCII strings. | One empty member forces an empty result. |
| I15 | Compress consecutive identical labels into records containing a label and a count. | Separated runs of the same label stay separate. |
| I16 | Implement a stack with a non-destructive peek and a nil result on underflow. | Two peeks leave the next pop unchanged. |
| I17 | Turn a dense list into batches of a specified positive size. | A short final batch survives. Exact multiples add no extra batch. |
| I18 | Write a function that returns the median of a nonempty numeric list without reordering it. | An even length needs both central values. |
| I19 | Convert a one-based grid index into one-based row and column returns for a given width. | The last cell of a row stays in that row. |
| I20 | Return the names of enabled features in ascending ASCII order as one comma-separated string. | False values and a trailing comma must be absent. |
| I21 | Implement a small state machine for a turnstile given coin and push events. Return the final state and entry count. | Extra coins while unlocked grant no additional entries. |
| I22 | Write a safe division helper with one success return or two error returns. Specify the exact error text. | Zero numerator succeeds with one result. Zero divisor has two results. |
| I23 | Write an iterator yielding a countdown by a positive step, stopping before negative values. | A step that skips zero must terminate. |
| I24 | Test whether two positive-size axis-aligned rectangles overlap with positive area. | A shared edge or corner does not count. |
| I25 | Flatten a dense list of dense lists by exactly one level. | A table inside an inner list stays the same object. |
| I26 | Return a table mapping each tag to the ordered IDs of records carrying it. | Repeated tags within one record add its ID only once. |
| I27 | Implement a bounded log that keeps just the last three messages and returns snapshots. | A previously returned snapshot cannot change on a fourth append. |
| I28 | Write a padding helper that left-pads an ASCII string with a supplied single byte up to a minimum width. | An already longer string is preserved intact. |
| I29 | Given ordered timestamps, return the largest gap and the earlier index of the winning pair. Break ties by first occurrence. | Two equal maxima retain the first index. |
| I30 | Return a Lua module table with Celsius and Fahrenheit conversion functions and no global writes. | Both directions agree at minus forty. Loading it leaves globals unchanged. |

## Diagnose and fix · 20

Provide the broken code and observable symptom. For some requests ask for just the replacement. For others ask for a one-sentence cause followed by the fix. Verify that the supplied code actually fails.

| ID | Request to draft | Regression case |
|---|---|---|
| F01 | Fix the fallback that replaces explicit false in a plain options table. Return only the function. | See the [worked example](../../LUA_SFT_PLAN.md#worked-example-f01). |
| F02 | Repair a forward loop that removes expired items while traversing a list. Keep the same list object. | Two adjacent expired items disappear. Survivors retain order. |
| F03 | Fix a wrapper that returns the extra replacement count from `string.gsub`. | Count the results with `select`, including a call with no matches. |
| F04 | Fix a counter method whose receiver goes missing when passed to a callback registrar. | Invoke the saved callback after registration with a nonzero increment. |
| F05 | Fix a search that treats a literal filename fragment as a Lua pattern. | A fragment containing an unmatched bracket must work literally. |
| F06 | Repair a shared default list that causes two new objects to share updates. | Add an item to one instance and inspect the other. |
| F07 | Fix a loop that stops on the first missing reading. The caller supplies an explicit reading count. | A valid sample after a nil slot still contributes. |
| F08 | Repair an uninitialized numeric accumulator in a per-category total. | Two unseen categories start independently. |
| F09 | Fix a retry loop that makes one more attempt than its stated positive limit. | A limit of one makes exactly one call even on failure. |
| F10 | Correct a byte-based substring that cuts a UTF-8 character. Take a prefix by code point. | Test a multibyte first character, zero requested characters and an oversized request. |
| F11 | Repair a non-strict ordering function passed to `table.sort`. Order by score, then name. | The comparator returns false for two identical keys. |
| F12 | A memoized predicate recomputes false answers. Fix it without changing the public API. | Count calls to an injected predicate on a repeated negative result. |
| F13 | Repair option parsing that treats the string `"false"` as enabled. Specify the allowed spellings. | Reject an unknown spelling instead of silently disabling it. |
| F14 | Fix an event loop that invokes a newly registered handler during the same dispatch. | The added handler starts on the next event. |
| F15 | Repair a formatter that uses user-provided text as a format string. | A literal percent sign survives without adding an argument. |
| F16 | Fix an early return inside a loop that checks whether every field is valid. | The first field passes and a later field fails. |
| F17 | Fix a module-local cache accidentally recreated on every lookup. | A repeated key is fetched once. A second key is fetched separately. |
| F18 | Correct a function that uses table identity to compare the coordinates of two points. | Two fresh tables with equal coordinates compare equal. |
| F19 | A wrapper mistakes a successful `pcall` that returns false for a thrown error. Preserve the distinction. | Test a thrown error, false and a normal value separately. |
| F20 | Fix a parser that drops the last complete record unless the input ends with a newline. | With and without a final newline yield the same records. |

## Change or refactor · 15

Supply the working starting code. Specify what must stay compatible and any output restriction. Include both changed behavior and at least one unaffected case in the grader.

| ID | Request to draft | Invariant or new requirement |
|---|---|---|
| E01 | Extend a fixed-comma list formatter with an optional separator. Keep the original one-argument call. | Omitted separator uses a comma. An empty separator joins directly. |
| E02 | Turn a recursive traversal of a nested list into an explicit stack traversal. | Deep data works and leaf order is unchanged. |
| E03 | Change a function that prints a report to return the exact same text. | Preserve the final newline and capture no printed output. |
| E04 | Add a custom equality predicate to a membership check. | Without the predicate, ordinary Lua equality still applies. |
| E05 | Refactor a global stopwatch into a factory using an injected clock. | Two independently started watches report different elapsed times. |
| E06 | Extend a parser to return the bad record's position along with its existing error result. | Valid inputs keep their original return count. |
| E07 | Change a function that sorts records in place to return a sorted shallow copy. | List identity changes. Record identities and input order survive. |
| E08 | Replace a long conditional of command names with a handler table. | An unknown command still follows the old error path. |
| E09 | Allow a text highlighter to take a replacement function instead of fixed text. | The callback receives the matched text exactly once per match. |
| E10 | Add a maximum number of matches to a filter while preserving lazy predicate evaluation. | Zero limit makes no calls. Stop calling once the limit is reached. |
| E11 | Modify a router to support unsubscribing by the original callback. | Removing a missing handler is harmless. Other handlers remain active. |
| E12 | Change a dense-list builder to accept varargs including nil and retain their count. | Both interior and trailing nils survive a round trip. |
| E13 | Adapt a countdown timer to accept elapsed time as an argument instead of reading a global. | Firing exactly at the boundary works and fires only once. |
| E14 | Turn a stateful tokenizer returning a whole list into an iterator over the same tokens. | Consecutive iterators over different strings do not share a cursor. |
| E15 | Add an opt-in strict mode to a configuration merge that rejects unknown fields. | The default remains permissive. An error leaves both inputs untouched. |

## Write tests · 10

Give the public function signature and expected behavior. Request portable Lua assertions. Run the answer against two correct implementations and at least one hidden faulty implementation. Check that it actually exercises the provided function.

| ID | Request to draft | Fault the tests must expose |
|---|---|---|
| T01 | Test a circular array lookup with one-based positions and wraparound in both directions. | A bad implementation maps index zero to the first element. |
| T02 | Test a range check with an inclusive lower bound and exclusive upper bound. | The upper endpoint is accidentally accepted. |
| T03 | Test a function that copies a two-level settings table. Check independence by mutation. | Only the outer table was copied. |
| T04 | Test a function that percent-escapes spaces and literal percent signs in text. | A second replacement accidentally escapes the percent introduced by the first. |
| T05 | Write tests for an iterator that yields all non-nil results, including false. | False prematurely ends iteration. |
| T06 | Test a collection that evicts the least recently used key at capacity two. | The implementation evicts by insertion order instead. |
| T07 | Test rounding to the nearest whole number with ties away from zero. | Negative halves round toward zero. |
| T08 | Write regression tests for a command tokenizer with quoted arguments. | An empty quoted argument vanishes. |
| T09 | Test a promise-like callback that must run once after a result becomes available. Use a supplied synchronous fake. | Calling the completion method twice invokes the callback twice. |
| T10 | Test a parser that accepts valid clock times in a strict two-digit hour and minute format. | The parser accepts a valid prefix followed by trailing junk. |

## Predict a result · 10

Supply a small complete program, with deterministic inputs. Specify the answer form, such as stdout only or a comma-separated list of return values. Save the result from the pinned runtime.

| ID | Request to draft | What to verify |
|---|---|---|
| P01 | Predict the printed results of `and` and `or` expressions involving zero and an empty string. | Check the actual operands returned. |
| P02 | Trace two variables referring to the same table before one variable is rebound. | Distinguish a shared mutation from reassignment. |
| P03 | Predict a call's argument count when a multi-result function appears first versus last. | Only the final unparenthesized call expands in the argument list. |
| P04 | Trace a closure over a local that is reassigned before the closure runs. | The result reflects the changed binding. |
| P05 | Predict lookups through a supplied `__index` table before and after removing an overriding key. | A missing field reveals the fallback. |
| P06 | Trace a coroutine through two successful resumes, one yield and a normal return. | Separate the success flag, yielded value and final return. |
| P07 | Predict the captured substrings from a Lua pattern applied to a fixed log line. | Distinguish captures from the whole match. |
| P08 | Predict the results of integer floor division and remainder for a negative dividend. | Both outputs must be consistent with the divisor. |
| P09 | Trace a repeat-until loop with a condition checked after the body. | The initial condition alone cannot skip the first iteration. |
| P10 | Predict which variable an inner local initializer reads when it shadows an outer local. | Check the inner value and the unaffected outer value. |

## Explain or review · 10

Include a concrete snippet or API choice. Specify audience and length. A reviewer checks the requested facts and rejects misleading generalizations. Require code only when the user asks for it.

| ID | Request to draft | Essential point |
|---|---|---|
| X01 | Explain to a beginner why a function that calls itself needs a local binding visible inside its body. | Contrast a local function declaration with the supplied anonymous initializer. |
| X02 | Review a loop that builds a long string by appending small fragments. Recommend one change without rewriting the function. | Explain repeated copying and buffering with a final join. |
| X03 | Explain why assigning nil removes a table field and how to represent an explicit missing value. | A distinct sentinel can be stored and compared. |
| X04 | Review a function whose printed report changes order between runs. | A map traversal supplies no sorting contract. Sort collected keys for a stable report. |
| X05 | Explain a module's private state to a developer who expects each `require` call to reset it. | Explain caching and when a factory is appropriate. |
| X06 | Explain the difference between `rawget` and regular indexing in a supplied fallback example. | Identify which lookup can invoke a metamethod. |
| X07 | Review an iterator that allocates a new table for each result. Explain the trade-off of reusing one table. | A caller retaining results can observe later mutations. |
| X08 | Explain why a pattern written with regular-expression alternation fails in Lua. | Describe a workable alternative for the supplied two literals. |
| X09 | Explain why parentheses around a function call can change what a caller receives. | Show the consequence for the supplied return expression. |
| X10 | Explain the difference between a byte count and a code point count for a supplied string. | Avoid promising a count of displayed characters for combining sequences. |

## Ask a clarifying question · 5

Make the missing decision consequential. Let the user describe the problem without explicitly asking for clarification. The target asks one focused question. Give enough information to proceed in the other categories so the model learns when a question is useful.

| ID | Request to draft | Decision to surface |
|---|---|---|
| C01 | Merge two customer lists that contain conflicting records for the same ID. | Which record wins or how should conflicts be resolved? |
| C02 | Write a function for converting numeric timestamps in a feed with no unit specified. | Are the inputs in seconds or milliseconds? |
| C03 | Adapt a Lua script using only the libraries available in the user's unspecified host. | Which host and Lua runtime are available? |
| C04 | Calculate distance on a tile map before the allowed moves are specified. | Are diagonal moves allowed and what do they cost? |
| C05 | Parse dates from an ambiguous source that contains values such as `03/04/2026`. | Which field denotes the month? |
