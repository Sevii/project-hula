"""Author assistant requests independently of the answer calls for expansion_900."""

import http.client
import json
import re
import time

from scripts import generate_assistant_sft as gen
from scripts.generate_lua_sft import Exhausted
from scripts.opencode_client import MODEL, Retry, chat

CONTEXTS = [
    "music rehearsal|theater props|ceramics studio|film screening|dance workshop|poster printing|photography club|costume swap|storytelling night|art installation",
    "house move|balcony garden|meal planning|laundry rota|home office|shared pantry|pet care rota|family visit|craft supplies|yard sale",
    "science fair|history quiz|student council|campus welcome|language class|school newsletter|debate team|study group|math puzzle|library display",
    "bus timetable|hotel reception|day trip|bike hire|ferry terminal|baggage desk|historic tour|walking map|hostel kitchen|campsite booking",
    "bakery counter|market stall|flower shop|parcel pickup|furniture delivery|gift wrapping|cafe menu|stock count|bookshop display|tailor appointment",
    "sports league|garden volunteers|chess club|neighborhood cleanup|community hall|food drive|board games|fun run|festival volunteers|animal shelter",
    "project handoff|team calendar|meeting room|mentoring session|office supplies|survey responses|staff onboarding|team retrospective|design review|print queue",
    "photo filenames|podcast playlist|email organization|spreadsheet headings|document versions|video captions|calendar invites|online course|website copy|help desk tickets",
    "birdwatching|weather diary|rock collection|museum exhibit|stargazing|ocean cleanup|plant growth|field notes|recycling project|park trail",
]
OBJECTIVES = {
    "G": "plan a short sequence with dependencies|sort by two priorities|assign available resources to needs|make useful labels|draft a checklist|compare two options with explicit criteria|reorder items after a change|write a practical reply|calculate a small quantity with units|combine lists and remove duplicates|organize by location|convert an easy unit|propose distinct names|choose the only feasible slot|split a task fairly|make a short agenda|transform a text pattern|suggest two alternatives under limits|calculate an elapsed time|match items to categories",
    "Q": "explain an everyday term to a beginner|distinguish two related concepts|explain a counterexample|interpret a simple fraction|explain a tradeoff|reason about a repeated pattern|explain why order matters|give an analogy|explain a simple cause and effect|explain why a comparison may be unfair|explain a rule with an example|contrast totals and rates|explain a convention|interpret a small table|explain a common misunderstanding",
    "S": "brief handoff|decisions only|headline|separate confirmed and tentative|most recent correction|two key takeaways|summarize a disagreement|common theme of three comments|status for a newcomer|action items with owners",
    "W": "make a polite request|remove jargon|use active voice|shorten a wordy note|warm invitation|neutralize blame|turn notes into an announcement|correct grammar only|simplify for children|keep uncertainty in a formal update",
    "E": "an identifier with leading zeros|the last agreed time|a matching phrase verbatim|a field from one named row|a deadline|the second item in order|unique ID matching two properties|one missing field using an explicit fallback|the one item differing between lists|short exact quote from a note",
    "J": "string and integer fields|a missing field as null|array of strings in order|nested object|boolean flags|object containing a list|integer counts by label|array of two small objects|edit one field of an existing object|preserve a leading zero in a string",
    "M": "draft then change the day|write a reminder then shorten|sort then move one item|draft informally then change audience|calculate then correct one input|compare two options then change a preference|make a list then remove one entry|write an invitation then change venue|write two sentences then compress to one|make a plan then add one constraint",
    "C": "missing source text|missing target quantity|two equally plausible interpretations|unspecified selection criterion|missing destination or audience",
    "U": "unjustified causal claim|missing attachment|incorrect arithmetic premise|overconfident forecast|insufficient evidence from incomplete records",
    "K": "required first word and a length limit|two exact lines and a required phrase|three bullets and no extra text|a subject line with time and word limit|one sentence with a required word and forbidden word",
}
AUTHOR = """Write original, varied user requests for an English general assistant. Only everyday, low-stakes fictional situations. No personal identifiers, contact details, code, sensitive topics, external tools, or live facts. Supply all inputs inline unless the task deliberately needs clarification. Vary phrasing, level and voice. Include concrete facts. Avoid a stream of identical templates. Use plain language, no role labels. Each prompt should read like a real message, not a test. Do not answer the requests.
Return one JSON object keyed by the supplied IDs. Each value has "user" (the full request including any source passage) and "criterion" (a private short grading note identifying the actual facts, correct result or missing detail). Never include IDs or grading notes inside a user request. Use realistic source material. Limit each user request to 110 words. Do not invent extra fields unless specified below."""
SPECIAL = {
    "E": 'Also provide "expected", the exact answer as a single short string copied from the source or an explicit fallback. Request only that exact text with no extra words. Make capitalization and punctuation unambiguous.',
    "J": 'Also provide "expected", the actual JSON object or array required, not a string. Ask for raw JSON only. Give the exact field names, case, values or source data and types in the prompt.',
    "M": 'Also give "followup", a second user request that builds on the first, WITHOUT including any assistant reply. Make it require the earlier context. The first request must be answerable. Grade both in criterion.',
    "C": "The user must leave an essential decision or input unstated. Do not ask the model to ask a question or mention the missing input. The ideal reply is one short question.",
    "S": "Include a source passage of 45-90 words with secondary detail that can be omitted.",
    "W": "Include the exact original text to edit. Keep all factual claims self contained.",
    "U": "The user should make a specific mistaken or unsupported assumption that can be corrected from the prompt alone.",
    "K": "Specify at least three simultaneous, compatible and verifiable constraints. Use modest length limits.",
}


def specifications():
    tasks = {}
    for b, contexts in enumerate(CONTEXTS):
        for j, (c, (_, size)) in enumerate(gen.CATEGORIES.items()):
            skills = OBJECTIVES[c].split("|")
            assert len(skills) == size
            for i, objective in enumerate(skills):
                context = contexts.split("|")[(i + j * 3 + b + i // 10 * 3) % 10]
                level = ["easy", "medium", "medium", "hard", "easy"][(b + j + i) % 5]
                key = f"GA-{c}{101 + size * b + i}"
                tasks[key] = {
                    "id": key,
                    "category": c,
                    "topic": context,
                    "difficulty": level,
                    "objective": objective,
                }
    return tasks


def make_task(spec, row):
    if not isinstance(row, dict):
        raise Retry("brief structure")
    c = spec["category"]
    fields = ["user", "criterion"] + (["followup"] if c == "M" else [])
    for field in fields:
        s = row.get(field)
        if (
            not isinstance(s, str)
            or not 6 <= len(s.strip()) <= 1400
            or re.search(
                r"<\||GA-[A-Z]\d|\x00|</?think>|^(?:Assistant|User):", s, re.IGNORECASE
            )
        ):
            raise Retry("brief text")
    checks = {}
    if c == "E":
        if not isinstance(row.get("expected"), str) or not row["expected"].strip():
            raise Retry("extraction target")
        checks["exact"] = row["expected"].strip()
    if c == "J":
        if isinstance(row.get("expected"), str):
            try:
                row["expected"] = json.loads(
                    row["expected"], object_pairs_hook=gen.unique_keys
                )
            except ValueError:
                raise Retry("JSON target text") from None
        if not isinstance(row.get("expected"), (dict, list)):
            raise Retry("JSON target")
        checks["json_value"] = row["expected"]
    if c == "C":
        checks["question"] = True
    requests = [row["user"].strip()]
    if c == "M":
        requests.append(row["followup"].strip())
    return dict(**spec, requests=requests, criterion=row["criterion"], checks=checks)


def author(group, specs, folder, token, attempts):
    c = specs[group[0]]["category"]
    remaining = list(group)
    for attempt in range(attempts):
        text = "\n".join(
            f"{k} | {specs[k]['topic']} | {specs[k]['difficulty']} | {specs[k]['objective']}"
            for k in remaining
        )
        if c == "J":
            text += '\nEach entry must contain three fields: "user" with a natural language task containing data, "criterion" with a grading note, "expected" with the correct JSON value. Example shape {"GA-J000":{"user":"Convert ...","criterion":"Preserve exact field ...","expected":{"product":"ABC"}}}. Use the supplied IDs.'
        history = [
            {"role": "system", "content": AUTHOR + " " + SPECIAL.get(c, "")},
            {"role": "user", "content": text},
        ]
        try:
            content, _ = chat(token, history, json_mode=True, max_tokens=3200)
            rows = json.loads(content, object_pairs_hook=gen.unique_keys)
            if not isinstance(rows, dict):
                raise Retry("brief JSON")
            for key in remaining.copy():
                try:
                    task = make_task(specs[key], rows.get(key))
                except Retry:
                    continue
                task["author_sha256"] = gen.digest([MODEL, history])
                gen.atomic(
                    folder / f"{key}.json",
                    json.dumps(task, ensure_ascii=False, indent=2) + "\n",
                )
                remaining.remove(key)
            if not remaining:
                return
        except (
            Retry,
            OSError,
            http.client.HTTPException,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ):
            time.sleep(2**attempt)
    raise Exhausted("Unfinished briefs")


def assistant_jobs(out, args, tok, run_jobs):
    specs = specifications()
    brief_dir = out / "briefs"
    cache = out / "cache"
    keys = list(specs)[: args.limit]
    if not args.dry_run:
        brief_dir.mkdir(parents=True, exist_ok=True)
        groups = [
            tuple(k for k in keys[i : i + 5] if not (brief_dir / f"{k}.json").exists())
            for i in range(0, len(keys), 5)
        ]
        print("Preparing independent request briefs", flush=True)
        run_jobs(
            [g for g in groups if g],
            lambda group, token: author(group, specs, brief_dir, token, args.attempts),
            args.workers,
        )
    tasks = specs.copy()
    pending = []
    for key in specs:
        path = brief_dir / f"{key}.json"
        if path.exists():
            task = json.loads(path.read_text())
            if any(task[k] != v for k, v in specs[key].items()):
                raise ValueError(f"{key} changed specification")
            tasks[key] = task
        if key in keys and (
            not path.exists() or gen.conversation(tasks[key], cache, tok) is None
        ):
            pending.append(key)

    def generate(key, token):
        if gen.conversation(tasks[key], cache, tok, token, args.attempts) is None:
            raise Exhausted(key)

    return tasks, pending, generate
