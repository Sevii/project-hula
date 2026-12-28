"""Evidence scattered through synthetic records, plus a reviewed-book import contract."""

import hashlib
import json

NAMES = [
    "Harbor",
    "Grove",
    "North",
    "Vale",
    "Delta",
    "Arbor",
    "Lake",
    "Ridge",
    "Cedar",
    "Flint",
    "Tower",
    "Ocean",
    "Moss",
    "Ash",
    "Bay",
    "Meadow",
    "Quarry",
    "River",
    "Cape",
    "Plain",
]
PEOPLE = [
    "Ada",
    "Ben",
    "Iris",
    "Rory",
    "Kate",
    "Will",
    "Jo",
    "Liam",
    "Amy",
    "Max",
    "Sam",
    "Dawn",
    "Eve",
    "Lee",
    "Grace",
    "Jack",
    "Alice",
    "Sara",
    "June",
    "Ray",
]
LETTERS = "ABCDE"


def question(passage, stem, options, correct):
    if len(options) != 5 or len(set(options)) != 5 or correct not in options:
        raise ValueError("Expected five distinct choices and one key")
    lines = [passage, "", stem] + [f"{k}. {v}" for k, v in zip(LETTERS, options)]
    return {
        "prompt": "\n".join(lines + ["Reply with the letter alone."]),
        "answer": LETTERS[options.index(correct)],
    }


def synthetic(rng, number, edit):
    family = ("archive", "roster", "counts", "sequence", "editions")[number % 5]
    names = rng.sample(NAMES, 20)
    painters = rng.sample(PEOPLE, 20)
    values = rng.sample(range(21, 95), 20)
    years = rng.sample(range(1910, 1949), 20)
    codes = rng.sample(range(112, 998), 20)
    indices = [0, 1, 2, 3, 4]
    rng.shuffle(indices)
    alt = rng.randrange(2) ^ int(edit == "change")
    size = (6, 10, 14, 18)[(number // 5) % 4]
    notes = []
    for i in range(size):
        name = names[i]
        who = painters[i]
        year = years[i]
        code = codes[i]
        # The location changes without changing any queried relationship.
        place = "west" if (i % 2 == 0) ^ (i == 0 and edit == "control") else "east"
        if family == "archive":
            notes.append(
                f"The {place} wing holds {name}, catalog number {code}. The volume was first issued in {year}."
            )
            notes.append(
                f"File {code} lists {who} as the editor of the original edition."
            )
        elif family == "roster":
            notes.append(f"At the {place} desk, {who} registered for team {name}.")
            notes.append(f"Team {name} was assigned locker {code} for the week.")
        elif family == "counts":
            notes.append(
                f"{name} branch on the {place} bank sent {values[i]} crates to depot {code}."
            )
            notes.append(
                f"The clerk at depot {code} rejected {i % 5 + 1} crates from the delivery."
            )
        elif family == "editions":
            kind = "abridged" if (alt if i == 0 else i % 2) else "complete"
            notes.append(
                f"In the {place} wing, {who} donated a copy of {name}. "
                f"The slip carries the year {year + 50}, when this copy was printed. "
                f"The work first appeared in {year}."
            )
            notes.append(
                f"The curator classified {name} as a {kind} reprint."
                if kind == "complete"
                else f"The curator classified {name} as an abridged reprint."
            )
        else:
            notes.append(f"The {place} gallery displayed {who}'s work in {year}.")
            notes.append(
                f"The work from {year} was purchased by the {name} collection."
            )
        if size == 18:
            notes.append(
                f"An earlier register indexed {name} under {code + 1000}. "
                f"The clerk retired that entry in {year + 58} and issued a replacement."
            )
    rng.shuffle(notes)
    if family == "archive":
        stem = "Who edited the volume selected for restoration?"
        lead = f"Only the volume first issued in {years[alt]} was selected for restoration."
        choices = painters
    elif family == "roster":
        lead = f"The award goes to the person assigned locker {codes[alt]}."
        stem = "Who wins the award?"
        choices = painters
    elif family == "counts":
        lead = f"The audit covers only the delivery from {names[alt]} branch."
        stem = "How many crates in the audited delivery were accepted? All crates not rejected were accepted."
        choices = [v - i - 1 for i, v in enumerate(values[:5])]
        if len(set(choices)) != 5:
            # Reject colliding distractors in all three versions of this case.
            return synthetic(rng, number, edit)
    elif family == "editions":
        lead = (
            "For each donation use the year printed on the slip, except for complete "
            "reprints. For those use the year the work first appeared."
        )
        stem = f"Which year must be recorded for the book donated by {painters[0]}?"
        choices = [years[0], years[0] + 50, years[1], years[1] + 50, years[2]]
    else:
        lead = f"The museum borrowed the work purchased by the {names[alt]} collection."
        stem = "Whose work did the museum borrow?"
        choices = painters
    notes.insert(rng.choice([0, len(notes) // 2, len(notes)]), lead)
    paragraphs = [" ".join(notes[i : i + 3]) for i in range(0, len(notes), 3)]
    return dict(
        family=family,
        **question(
            "\n\n".join(paragraphs), stem, [choices[j] for j in indices], choices[alt]
        ),
    )


def reviewed_books(path):
    """Import previously reviewed items. Never send passages or keys to an API."""
    if path is None:
        return []
    seen = set()
    records = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if (
            row["id"] in seen
            or row["split"] != "dev"
            or row["authoring_model"].lower().find("luna") == -1
        ):
            raise ValueError("Invalid trial packet identity")
        seen.add(row["id"])
        text = row["passage"]
        if not all(
            row[k]
            for k in (
                "work",
                "edition",
                "source",
                "rights",
                "reviewer",
                "evidence",
                "stem",
            )
        ):
            raise ValueError("Missing attribution or review")
        if row["passage_sha256"] != hashlib.sha256(text.encode()).hexdigest():
            raise ValueError("Stale passage")
        if row["answer"] != row["blind_answer"] or row["answer"] not in list(LETTERS):
            raise ValueError("Unresolved review")
        if not isinstance(row["evidence"], list) or any(
            not e or e not in text for e in row["evidence"]
        ):
            raise ValueError("Missing evidence")
        options = row["options"]
        if (
            not isinstance(options, list)
            or len(options) != 5
            or not all(isinstance(v, str) and v.strip() for v in options)
        ):
            raise ValueError("Expected five nonempty options")
        records.append(
            dict(
                family="books",
                work=row["work"],
                source_id=row["id"],
                **question(
                    text, row["stem"], options, options[LETTERS.index(row["answer"])]
                ),
            )
        )
    if len(records) > 300 or len(records) % 3:
        raise ValueError("Supply 0–300 reviewed items in multiples of three")
    return records
