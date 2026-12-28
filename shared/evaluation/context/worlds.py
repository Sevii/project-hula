"""Matched file and database worlds. Only the runner sees reference programs."""

import base64
import io
import sqlite3
import tarfile

INTERFACES = ("lua", "bash", "sqlite")
HELP = {
    "lua": "Lua 5.4. ls() returns all relative filenames. read(path) returns text. Use print or return.",
    "bash": "Bash plus BusyBox utilities. Current directory contains the files.",
    "sqlite": "SQLite. Send one SELECT per turn. Discover tables and definitions using sqlite_schema.",
}


def prompt(case):
    return (
        HELP[case["track"]]
        + "\nFresh process per turn. Only the original data persists. "
        "Reply RUN on the first line then code, or FINAL on the first line then the answer alone.\n"
        + case["task"]
    )


def world(rng, number, edit):
    family = ("lookup", "count", "balance", "retries", "join")[number % 5]
    tag = rng.randint(100, 999)
    change = int(edit == "change")
    letters = rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", 10)
    target = letters[0]
    other = letters[1]
    codes = rng.sample(range(100, 999), 10)
    rows = []
    for j, key in enumerate(letters):
        units = rng.randint(8, 65)
        rows.append([key, codes[j], units, rng.randint(0, units - 1)])
    # Controls alter an unrelated record.
    rows[-1][2] += int(edit == "control")
    files = {}
    tables = {}
    if family == "retries":
        task = f"For service {tag}, how many distinct requests had a timeout followed by ok at a strictly later time? Use all its logs. Times are UTC on one day."
        n = rng.randrange(1, 7)
        events = []
        for i, key in enumerate(letters):
            events.extend([[key, 10, "timeout"], [key, 20 if i < n else 5, "ok"]])
        events.append([target, 22, "ok"])
        if change:
            events[-1][0] = letters[n]
        events.append([other, 24 + int(edit == "control"), "timeout"])
        rng.shuffle(events)
        rows = sorted(events, key=lambda r: r[1])
        answer = len(
            {
                a
                for a, t, s in rows
                for b, u, v in rows
                if a == b and s == "timeout" and v == "ok" and t < u
            }
        )
        tables[f"service_{tag}"] = ("request TEXT, minute INTEGER, status TEXT", rows)
        for part in (0, 1):
            files[f"logs/{tag}_{part}.log"] = "request minute status\n" + "".join(
                f"{a} {t} {s}\n" for a, t, s in rows if (t > 10) == part
            )
    elif family == "count":
        total = rng.randint(2, 13) + change
        task = f"Count the .csv files directly in batch{tag}. Exclude backups and files elsewhere."
        paths = [f"batch{tag}/part{i}.csv" for i in range(total)]
        paths.extend(
            [
                f"batch{tag}/old.csv.bak",
                f"batch{tag + 1}/sample{int(edit == 'control')}.csv",
            ]
        )
        files = {p: "id\n" for p in paths}
        tables["inventory"] = (
            "folder TEXT, filename TEXT",
            [p.split("/") for p in paths],
        )
        answer = sum(p.startswith(f"batch{tag}/") and p.endswith(".csv") for p in paths)
    else:
        if family != "join":
            rows[0][2] += change
        if family == "join":
            names = rng.sample(
                [
                    "May",
                    "Kim",
                    "Ray",
                    "Zoe",
                    "Ian",
                    "Vic",
                    "Gus",
                    "Leo",
                    "Bo",
                    "Liz",
                    "Vera",
                    "Rob",
                    "Ted",
                    "Pam",
                    "Eve",
                ],
                10,
            )
            if change:
                names[0], names[1] = names[1], names[0]
            people = list(zip(codes, names))
            rng.shuffle(people)
            tables["managers"] = ("code INTEGER, name TEXT", people)
            task = f"Find the manager name for depot {target} in batch {tag}. Match by code."
            answer = dict(people)[codes[0]]
        elif family == "balance":
            task = f"For depots {target} and {other} together in batch {tag}, how many units were shipped minus returns?"
            answer = sum(u - v for k, _, u, v in rows if k in (target, other))
        else:
            task = f"How many units were shipped from depot {target} in batch {tag}, before returns?"
            answer = rows[0][2]
        rng.shuffle(rows)
        tables[f"batch{tag}"] = (
            "depot TEXT, code INTEGER, shipped INTEGER, returned INTEGER",
            rows,
        )
        for name, (schema, data) in tables.items():
            header = ",".join(c.split()[0] for c in schema.split(","))
            files[f"{name}.csv"] = (
                header + "\n" + "".join(",".join(map(str, r)) + "\n" for r in data)
            )
    return {
        "family": family,
        "task": task,
        "answer": str(answer),
        "files": files,
        "tables": tables,
    }


def payload(case):
    """Construct scratch inputs from generated records, never from a model response."""
    if case["track"] == "sqlite":
        db = sqlite3.connect(":memory:")
        try:
            for name, (schema, rows) in case["tables"].items():
                db.execute(f"CREATE TABLE {name} ({schema})")
                params = ",".join("?" for _ in rows[0])
                db.executemany(f"INSERT INTO {name} VALUES ({params})", rows)
            db.commit()
            raw = db.serialize()
        finally:
            db.close()
    else:
        files = case["files"].copy()
        if case["track"] == "lua":
            files[".inventory"] = "".join(k + "\n" for k in sorted(files))
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode="w") as archive:
            for name, value in files.items():
                if name.startswith("/") or ".." in name.split("/"):
                    raise ValueError("Invalid fixture path")
                data = value.encode()
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        raw = out.getvalue()
    return base64.b64encode(raw) + b"\n"
