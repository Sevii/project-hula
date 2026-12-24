"""150 fresh, non-overlapping general assistant evaluation items (50 dev + 100 blind test)."""

from __future__ import annotations

from typing import Any


def _split_tag(idx: int) -> tuple[str, str, int]:
    if idx < 5:
        return "dev", "D", idx + 1
    return "test", "T", idx - 4


def _instruction_items() -> list[dict[str, Any]]:
    """15 deterministic general instruction items (5 dev + 10 test)."""
    specs = [
        # (user, reference_answer, checks)
        # DEV (5)
        (
            "Sort these harbor buoy codes alphabetically, one per line, with no bullets or extra text: K-14, B-03, M-22, D-09.",
            "B-03\nD-09\nK-14\nM-22",
            {"exact": "B-03\nD-09\nK-14\nM-22"},
        ),
        (
            "A ferry sells 14 adult tickets at $9 each and 6 child tickets at $4 each. Reply with only the total revenue formatted like `$100`.",
            "$150",
            {"exact": "$150"},
        ),
        (
            "From this list of crate weights in kg (12, 7, 19, 4, 15), output only the numbers strictly greater than 10 in their original order, separated by commas and a space.",
            "12, 19, 15",
            {"exact": "12, 19, 15"},
        ),
        (
            "Convert 3 hours and 45 minutes into total minutes. Reply with the integer only.",
            "225",
            {"exact": "225"},
        ),
        (
            "List the three primary stages of a pottery kiln cycle in order (bisque, glaze, cool) in ALL CAPS separated by ` -> `, with nothing else.",
            "BISQUE -> GLAZE -> COOL",
            {"exact": "BISQUE -> GLAZE -> COOL"},
        ),
        # TEST (10)
        (
            "Order these four mountain elevations from highest to lowest, writing only the names separated by commas and a space: Pine (840m), Cedar (1120m), Birch (950m), Alder (610m).",
            "Cedar, Birch, Pine, Alder",
            {"exact": "Cedar, Birch, Pine, Alder"},
        ),
        (
            "An orchard packs 8 baskets with 15 pears each, then removes 9 bruised pears. Reply with only the remaining pear count as an integer.",
            "111",
            {"exact": "111"},
        ),
        (
            "Select only the even integers from `9, 14, 21, 6, 33, 28` and print them sorted ascending, separated by single spaces.",
            "6 14 28",
            {"exact": "6 14 28"},
        ),
        (
            "A train departs at 14:20 and arrives 2 hours and 55 minutes later. Reply with only the 24-hour arrival time (`HH:MM`).",
            "17:15",
            {"exact": "17:15"},
        ),
        (
            "Reverse the order of these four compass checkpoints and join them with ` / ` (no other text): North, East, South, West.",
            "West / South / East / North",
            {"exact": "West / South / East / North"},
        ),
        (
            "Compute `(18 + 6) * 3 - 12`. Reply with the integer result only.",
            "60",
            {"exact": "60"},
        ),
        (
            "From the room roster `Ada:3, Ben:7, Cid:2, Dia:7`, output the names with the highest score in alphabetical order separated by `, `.",
            "Ben, Dia",
            {"exact": "Ben, Dia"},
        ),
        (
            "Write the initials (uppercase, no periods or spaces) of the phrase `Pacific Coastal Weather Bureau`.",
            "PCWB",
            {"exact": "PCWB"},
        ),
        (
            "A bakery bakes 4 trays of 12 rolls and sells 31 rolls. Reply with only the number of rolls left.",
            "17",
            {"exact": "17"},
        ),
        (
            "Given items `oak (4kg), pine (2kg), teak (5kg), ash (3kg)`, list only items under 4kg in their original order, separated by ` + ` (names only).",
            "pine + ash",
            {"exact": "pine + ash"},
        ),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (user, ref, checks) in enumerate(specs):
        split, tag, num = _split_tag(idx)
        rows.append(
            {
                "id": f"EV1-AST-G-{tag}{num:02d}",
                "family_id": f"EV1-AST-G-{tag}{num:02d}",
                "dataset": "assistant",
                "split": split,
                "primary_intent": "instruction",
                "grading_mode": "machine",
                "messages": [{"role": "user", "content": user}],
                "reference_answer": ref,
                "checks": checks,
            }
        )
    return rows


def _explanation_items() -> list[dict[str, Any]]:
    """15 concise explanation items (5 dev + 10 test) — blinded rubric."""
    specs = [
        # DEV (5)
        (
            "Why do metal handrails feel colder than wooden benches on the same chilly morning? Answer in two clear sentences.",
            "Both surfaces are at the same air temperature, but metal conducts heat much faster than wood. When you touch the handrail, it draws warmth out of your skin rapidly, making it feel colder.",
            {"sentences": 2},
            "Must note same temperature and higher thermal conductivity of metal drawing heat from skin.",
        ),
        (
            "Why does adding salt to icy sidewalks help melt the ice? Explain in two sentences.",
            "Dissolved salt lowers the freezing point of water below 0 degrees Celsius through freezing-point depression. Even at temperatures slightly below freezing, the thin layer of surface water melts more ice instead of refreezing.",
            {"sentences": 2},
            "Must state salt lowers water's freezing point.",
        ),
        (
            "Why do coastal towns usually have milder winters than inland towns at the same latitude? Answer in two sentences.",
            "Ocean water has a high heat capacity, so it cools down much more slowly than land during autumn and winter. Winds blowing off the relatively warmer sea moderate winter air temperatures along the coast.",
            {"sentences": 2},
            "Must mention water's high heat capacity moderating air temperatures.",
        ),
        (
            "Why does a bicycle stay upright more easily while rolling forward than when standing still? Explain in two sentences.",
            "When a moving bicycle begins to lean, its steering geometry naturally turns the front wheel into the lean, bringing the wheels back under the rider's center of mass. Gyroscopic effects from the spinning wheels also assist stability, though steering self-correction is the main factor.",
            {"sentences": 2},
            "Must explain steering into the lean / restoring support under center of mass.",
        ),
        (
            "Why do astronauts float inside an orbiting space station even though Earth's gravity is still strong there? Answer in two sentences.",
            "Earth's gravity pulls the station and astronauts continuously toward Earth, curving their high-speed forward path into an orbit. Because both the astronauts and the station fall together at the same rate, they experience weightlessness relative to the cabin.",
            {"sentences": 2},
            "Must explain continuous free fall together around Earth, not absence of gravity.",
        ),
        # TEST (10)
        (
            "Why does a spoon look bent where it enters a glass of water? Explain in two sentences.",
            "Light travels more slowly in water than in air, so rays leaving the submerged part of the spoon bend at the water surface by refraction. Your eyes trace those bent rays straight back, making the underwater portion appear shifted.",
            {"sentences": 2},
            "Must explain refraction due to different speed of light in water vs air.",
        ),
        (
            "Why do high-altitude mountain towns need longer boiling times to cook pasta? Answer in two sentences.",
            "Atmospheric pressure is lower at high altitude, which lowers the boiling point of water below 100 degrees Celsius. Because the boiling water is cooler, food cooks more slowly and needs extra time.",
            {"sentences": 2},
            "Must link lower air pressure to lower boiling point and slower cooking.",
        ),
        (
            "Why does bread dough rise when yeast is mixed with flour and warm water? Explain in two sentences.",
            "Yeast feeds on sugars in the dough and releases carbon dioxide gas through fermentation. Elastic gluten strands trap those gas bubbles, causing the dough to expand.",
            {"sentences": 2},
            "Must mention yeast producing CO2 and gluten trapping gas bubbles.",
        ),
        (
            "Why do ships painted dark colors warm up faster in sunlight than white ships? Answer in two sentences.",
            "Dark paint absorbs a larger share of incoming visible sunlight and converts that energy into heat. White paint reflects most visible wavelengths, keeping the hull cooler.",
            {"sentences": 2},
            "Must contrast light absorption by dark surfaces with reflection by white surfaces.",
        ),
        (
            "Why does a compass needle point roughly toward geographic north? Explain in two sentences.",
            "The compass needle is a small freely pivoting magnet that aligns with Earth's magnetic field. Because Earth's magnetic poles lie near its geographic poles, the north-seeking end points roughly north.",
            {"sentences": 2},
            "Must state needle is magnetized and aligns with Earth's magnetic field.",
        ),
        (
            "Why do bridge decks include narrow metal expansion joints between sections? Answer in two sentences.",
            "Concrete and steel expand in summer heat and contract in winter cold. Expansion joints give the deck room to move safely without buckling or cracking.",
            {"sentences": 2},
            "Must explain thermal expansion and contraction preventing structural damage.",
        ),
        (
            "Why does dew form on grass on clear, calm mornings? Answer in two sentences.",
            "At night, grass radiates heat to the clear sky and cools faster than the surrounding air. When the grass drops below the air's dew point, water vapor condenses into droplets on the blades.",
            {"sentences": 2},
            "Must explain radiative cooling below dew point causing condensation.",
        ),
        (
            "Why is thunder heard seconds after a lightning flash is seen? Explain in two sentences.",
            "Light travels almost instantaneously across local storm distances, whereas sound moves through air at only about 343 meters per second. The delay between seeing the flash and hearing the thunder grows with distance from the strike.",
            {"sentences": 2},
            "Must contrast much faster speed of light with slower speed of sound.",
        ),
        (
            "Why do snowshoes prevent a hiker from sinking deeply into soft snow? Answer in two sentences.",
            "Snowshoes spread the hiker's weight across a much larger surface area than ordinary boots. That reduces the downward pressure on any single patch of snow so the crust can support the weight.",
            {"sentences": 2},
            "Must explain larger area reducing pressure (force per unit area).",
        ),
        (
            "Why does shaking a warm soda bottle cause foam to spray out when opened? Answer in two sentences.",
            "Shaking creates many tiny gas bubbles clinging to the bottle walls, and dissolved carbon dioxide escapes more readily from warm liquid. Opening the cap drops the pressure suddenly, letting those bubbles expand rapidly and push liquid out as foam.",
            {"sentences": 2},
            "Must mention pressure drop on opening and rapid expansion of CO2 bubbles.",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (user, ref, checks, rubric) in enumerate(specs):
        split, tag, num = _split_tag(idx)
        rows.append(
            {
                "id": f"EV1-AST-Q-{tag}{num:02d}",
                "family_id": f"EV1-AST-Q-{tag}{num:02d}",
                "dataset": "assistant",
                "split": split,
                "primary_intent": "explanation",
                "grading_mode": "blinded_rubric",
                "messages": [{"role": "user", "content": user}],
                "reference_answer": ref,
                "checks": checks,
                "rubric": rubric,
            }
        )
    return rows


def _summary_items() -> list[dict[str, Any]]:
    """15 concise summarization items (5 dev + 10 test) — blinded rubric."""
    specs = [
        # DEV (5)
        (
            "Summarize this dock memo in one sentence of at most 25 words, keeping the decision and budget:\n\nThe harbor committee discussed three paint vendors and repainted the breakroom last Tuesday. They approved repairing Pier 4 timber pilings for $18,400 starting May 12, while deferring buoy lighting upgrades until autumn.",
            "The harbor committee approved $18,400 to repair Pier 4 timber pilings starting May 12 and deferred buoy lighting upgrades until autumn.",
            {"sentences": 1, "max_words": 25, "contains": ["18,400", "Pier 4", "May 12"]},
            "Must keep $18,400 Pier 4 repair starting May 12 and deferred lighting; drop breakroom trivia.",
        ),
        (
            "Summarize this observatory note in one sentence (max 25 words), preserving uncertainty:\n\nDome B's shutter motor clicked twice during testing after coffee was served. Engineers suspect a worn limit switch, though they have not confirmed the fault yet, so Thursday night observations are postponed.",
            "Engineers postponed Thursday night Dome B observations because of a suspected—but unconfirmed—worn shutter limit switch.",
            {"sentences": 1, "max_words": 25, "contains": ["Dome B", "Thursday"]},
            "Must state Thursday observations postponed and preserve uncertainty about limit switch.",
        ),
        (
            "Summarize this bakery report in one sentence of at most 25 words:\n\nOven 2 held steady at 220C all morning while the delivery van got new wipers. Sourdough output rose from 64 to 80 loaves, and the baker ordered 50 kg more rye flour for Friday.",
            "Sourdough output rose from 64 to 80 loaves, and the baker ordered 50 kg more rye flour for Friday.",
            {"sentences": 1, "max_words": 25, "contains": ["64", "80", "50"]},
            "Must keep 64->80 loaves and 50 kg rye flour order; omit wipers.",
        ),
        (
            "Summarize this greenhouse update in one sentence (max 25 words):\n\nVolunteers repainted the tool shed door blue before lunch. Because humidity in Bay 3 stayed at 88%, the grower opened roof vents by 30% and cut misting from four cycles to two.",
            "To reduce 88% humidity in Bay 3, the grower opened roof vents by 30% and cut misting from four cycles to two.",
            {"sentences": 1, "max_words": 25, "contains": ["88%", "30%", "two"]},
            "Must keep 88% humidity, 30% vents, and misting cut 4->2.",
        ),
        (
            "Summarize this rail bulletin in one sentence of at most 25 words:\n\nNew station benches arrived in crates this week. Track 2 will close between 09:00 and 13:00 on Sunday for signal testing, and regional trains will use Track 3 instead.",
            "Track 2 will close Sunday from 09:00 to 13:00 for signal testing, diverting regional trains to Track 3.",
            {"sentences": 1, "max_words": 25, "contains": ["Track 2", "09:00", "13:00", "Track 3"]},
            "Must keep Track 2 closure 09:00-13:00 Sunday and Track 3 detour.",
        ),
        # TEST (10)
        (
            "Summarize this museum update in one sentence (max 25 words):\n\nThe gift shop rearranged postcards near the exit. The textile gallery will close June 3 to June 14 for humidity calibration, while admission remains $12.",
            "The textile gallery will close June 3 to June 14 for humidity calibration, while museum admission remains $12.",
            {"sentences": 1, "max_words": 25, "contains": ["June 3", "June 14", "$12"]},
            "Must keep June 3-14 closure, calibration reason, and $12 admission.",
        ),
        (
            "Summarize this aquarium log in one sentence (max 25 words), keeping uncertainty:\n\nVisitors liked the new kelp poster near Tank 5. Salinity drifted from 35 to 33 ppt; technicians think a stuck valve may be leaking fresh water, pending inspection at 16:00.",
            "Tank 5 salinity dropped from 35 to 33 ppt, possibly from a stuck freshwater valve awaiting a 16:00 inspection.",
            {"sentences": 1, "max_words": 25, "contains": ["35", "33", "16:00"]},
            "Must keep 35->33 ppt, uncertainty about valve, and 16:00 inspection.",
        ),
        (
            "Summarize this library notice in one sentence (max 25 words):\n\nTwo armchairs were reupholstered in green fabric. Starting October 1, loan periods for reference kits shorten from 14 days to 7 days, and late fees remain $0.",
            "Starting October 1, reference kit loans shorten from 14 days to 7 days while late fees stay $0.",
            {"sentences": 1, "max_words": 25, "contains": ["October 1", "14", "7"]},
            "Must keep Oct 1 effective date, 14->7 day loan change, and $0 fees.",
        ),
        (
            "Summarize this ferry dispatch in one sentence (max 25 words):\n\nThe waiting room heater was serviced Tuesday. Fog cut visibility to 200 meters, so the 07:30 crossing is delayed by 40 minutes.",
            "Fog cutting visibility to 200 meters delayed the 07:30 ferry crossing by 40 minutes.",
            {"sentences": 1, "max_words": 25, "contains": ["200", "07:30", "40"]},
            "Must keep 200m visibility, 07:30 crossing, and 40-minute delay.",
        ),
        (
            "Summarize this studio brief in one sentence (max 25 words):\n\nThe lobby plants were watered before rehearsal. Sound engineers replaced 6 worn microphone cables for $210 and kept Studio A open all weekend.",
            "Engineers spent $210 replacing 6 worn microphone cables while keeping Studio A open all weekend.",
            {"sentences": 1, "max_words": 25, "contains": ["$210", "6", "Studio A"]},
            "Must keep $210, 6 cables, and Studio A staying open.",
        ),
        (
            "Summarize this brewery batch note in one sentence (max 25 words):\n\nThe taproom chalkboard has a new border. Batch 19 fermented at 18C for 9 days, yielding 420 liters with 5.4% alcohol.",
            "Batch 19 fermented at 18C for 9 days, producing 420 liters at 5.4% alcohol.",
            {"sentences": 1, "max_words": 25, "contains": ["18C", "9", "420", "5.4%"]},
            "Must keep 18C, 9 days, 420L, and 5.4%.",
        ),
        (
            "Summarize this postal memo in one sentence (max 25 words):\n\nThe breakroom kettle was replaced Monday. Rural Route 7 shifted pickup from 15:00 to 14:15 to meet the 16:00 regional truck.",
            "Rural Route 7 moved pickup from 15:00 to 14:15 to meet the 16:00 regional truck.",
            {"sentences": 1, "max_words": 25, "contains": ["15:00", "14:15", "16:00"]},
            "Must keep Route 7, 15:00->14:15 shift, and 16:00 truck.",
        ),
        (
            "Summarize this orchard update in one sentence (max 25 words), keeping uncertainty:\n\nWorkers stacked empty crates behind the barn. Early frost damaged roughly 15% of North Slope blossoms, though final yield impact will not be known until July.",
            "Early frost damaged about 15% of North Slope blossoms, with final yield impact uncertain until July.",
            {"sentences": 1, "max_words": 25, "contains": ["15%", "July"]},
            "Must keep ~15% damage and uncertainty until July.",
        ),
        (
            "Summarize this theater note in one sentence (max 25 words):\n\nUshers received new flashlights before doors opened. Attendance reached 312 of 340 seats, and the curtain rose 8 minutes late due to a dimmer swap.",
            "Attendance was 312 of 340 seats, and a dimmer swap delayed the curtain by 8 minutes.",
            {"sentences": 1, "max_words": 25, "contains": ["312", "340", "8"]},
            "Must keep 312/340 seats, dimmer swap, and 8-minute delay.",
        ),
        (
            "Summarize this radio tower report in one sentence (max 25 words):\n\nThe access gravel road was graded last month. Technicians lowered transmitter power from 500W to 250W until Tuesday while awaiting a replacement cooling fan.",
            "Technicians cut transmitter power from 500W to 250W until Tuesday while waiting for a replacement cooling fan.",
            {"sentences": 1, "max_words": 25, "contains": ["500W", "250W", "Tuesday"]},
            "Must keep 500W->250W, until Tuesday, cooling fan reason.",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (user, ref, checks, rubric) in enumerate(specs):
        split, tag, num = _split_tag(idx)
        rows.append(
            {
                "id": f"EV1-AST-S-{tag}{num:02d}",
                "family_id": f"EV1-AST-S-{tag}{num:02d}",
                "dataset": "assistant",
                "split": split,
                "primary_intent": "summary",
                "grading_mode": "blinded_rubric",
                "messages": [{"role": "user", "content": user}],
                "reference_answer": ref,
                "checks": checks,
                "rubric": rubric,
            }
        )
    return rows


def _rewrite_items() -> list[dict[str, Any]]:
    """15 rewriting/editing items (5 dev + 10 test) — blinded rubric."""
    specs = [
        # DEV (5)
        (
            "Rewrite this sentence in active voice while keeping the name and deadline unchanged: `The cargo manifest was signed by Captain Lin before 18:00.`",
            "Captain Lin signed the cargo manifest before 18:00.",
            {"sentences": 1, "contains": ["Captain Lin", "18:00"], "avoid": ["was signed"]},
            "Active voice with Captain Lin as subject and 18:00 preserved.",
        ),
        (
            "Make this notice polite and concise in one sentence, keeping the exact fee and date: `Hey, pay the $45 locker fee by April 9 or we lock you out!`",
            "Please pay the $45 locker fee by April 9 to keep access to your locker.",
            {"sentences": 1, "contains": ["$45", "April 9"]},
            "Polite one-sentence tone preserving $45 and April 9.",
        ),
        (
            "Rewrite this sentence in plain, everyday English (one sentence), keeping `250 mg` and `twice daily`: `Administer a 250 mg oral dosage biannually—wait, twice daily—postprandially.` Actually keep the core medical instruction accurately: `Consume 250 mg orally twice daily following meals.`",
            "Take 250 mg by mouth twice a day after meals.",
            {"sentences": 1, "contains": ["250 mg", "twice"]},
            "Plain English preserving 250 mg, oral, twice daily, after meals.",
        ),
        (
            "Rewrite this update in past tense (one sentence), keeping `Maya` and `14 boxes`: `Maya inspects 14 boxes and logs each serial number.`",
            "Maya inspected 14 boxes and logged each serial number.",
            {"sentences": 1, "contains": ["Maya", "14 boxes"]},
            "Past tense preserving Maya, 14 boxes, and logging serial numbers.",
        ),
        (
            "Tighten this sentence to under 14 words without losing `Pier 6` or `Friday`: `At this point in time, we have made the decision to close Pier 6 on Friday for inspection.`",
            "We decided to close Pier 6 on Friday for inspection.",
            {"sentences": 1, "max_words": 13, "contains": ["Pier 6", "Friday"]},
            "Under 14 words preserving Pier 6, Friday, and inspection closure.",
        ),
        # TEST (10)
        (
            "Rewrite in active voice (one sentence), keeping `Nora` and `Tuesday`: `The greenhouse roof vents were repaired by Nora on Tuesday.`",
            "Nora repaired the greenhouse roof vents on Tuesday.",
            {"sentences": 1, "contains": ["Nora", "Tuesday"], "avoid": ["were repaired"]},
            "Active voice preserving Nora, roof vents, and Tuesday.",
        ),
        (
            "Make this internal alert calmer and professional in one sentence, keeping `Server 4` and `02:00`: `Server 4 is totally dead right now and won't come back before 02:00!`",
            "Server 4 is currently offline and is expected to return to service no earlier than 02:00.",
            {"sentences": 1, "contains": ["Server 4", "02:00"]},
            "Professional tone preserving Server 4 offline until at least 02:00.",
        ),
        (
            "Rewrite in future tense (one sentence), keeping `Devon` and `300 flyers`: `Devon printed 300 flyers and delivered them to the lobby.`",
            "Devon will print 300 flyers and deliver them to the lobby.",
            {"sentences": 1, "contains": ["Devon", "300 flyers"]},
            "Future tense preserving Devon, 300 flyers, and lobby delivery.",
        ),
        (
            "Shorten to at most 12 words while preserving `Room 204` and `11:30`: `Please be advised that the safety briefing will now take place inside Room 204 at 11:30.`",
            "The safety briefing will now be held in Room 204 at 11:30.",
            {"sentences": 1, "max_words": 12, "contains": ["Room 204", "11:30"]},
            "At most 12 words preserving safety briefing, Room 204, 11:30.",
        ),
        (
            "Rewrite in formal English (one sentence), keeping `Dr. Patel` and `May 18`: `Tell Dr. Patel we're pushing the lab demo back to May 18.`",
            "Please inform Dr. Patel that the laboratory demonstration has been postponed to May 18.",
            {"sentences": 1, "contains": ["Dr. Patel", "May 18"]},
            "Formal tone preserving Dr. Patel and May 18 postponement.",
        ),
        (
            "Rewrite in active voice (one sentence), keeping `Owen` and `three invoices`: `Three invoices were audited by Owen before noon.`",
            "Owen audited three invoices before noon.",
            {"sentences": 1, "contains": ["Owen", "three invoices"], "avoid": ["were audited"]},
            "Active voice with Owen as subject.",
        ),
        (
            "Rewrite from first-person (`I`) to third-person (`Elena`), keeping `6 kilometers` and `dawn`: `I ran 6 kilometers along the ridge at dawn.`",
            "Elena ran 6 kilometers along the ridge at dawn.",
            {"sentences": 1, "contains": ["Elena", "6 kilometers", "dawn"]},
            "Third person Elena preserving 6 km, ridge, and dawn.",
        ),
        (
            "Simplify this sentence to plain English (one sentence), keeping `15%` and `July 1`: `Commencing July 1, municipal water tariffs shall undergo a 15% upward adjustment.`",
            "Starting July 1, city water rates will increase by 15%.",
            {"sentences": 1, "contains": ["July 1", "15%"]},
            "Plain English preserving July 1 and 15% increase.",
        ),
        (
            "Rewrite as a single polite instruction (one sentence), keeping `badge` and `Desk B`: `Drop your badge at Desk B when you leave.`",
            "Please return your badge to Desk B when you leave.",
            {"sentences": 1, "contains": ["badge", "Desk B"]},
            "Polite one-sentence instruction preserving badge and Desk B.",
        ),
        (
            "Tighten to at most 11 words without losing `Bay 9` or `08:15`: `The freight truck is scheduled to arrive at Bay 9 right around 08:15 in the morning.`",
            "The freight truck is scheduled to arrive at Bay 9 at 08:15.",
            {"sentences": 1, "max_words": 12, "contains": ["Bay 9", "08:15"]},
            "Concise rewrite preserving freight truck, Bay 9, 08:15.",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (user, ref, checks, rubric) in enumerate(specs):
        split, tag, num = _split_tag(idx)
        rows.append(
            {
                "id": f"EV1-AST-W-{tag}{num:02d}",
                "family_id": f"EV1-AST-W-{tag}{num:02d}",
                "dataset": "assistant",
                "split": split,
                "primary_intent": "rewrite",
                "grading_mode": "blinded_rubric",
                "messages": [{"role": "user", "content": user}],
                "reference_answer": ref,
                "checks": checks,
                "rubric": rubric,
            }
        )
    return rows


def _extraction_items() -> list[dict[str, Any]]:
    """15 exact extraction items (5 dev + 10 test) — machine graded."""
    specs = [
        # DEV (5)
        (
            "Extract ONLY the invoice code from this note (nothing else):\n`Paid by wire on 2026-03-11 for Harbor Steel Ltd. Reference INV-8842-K, clerk M. Sato.`",
            "INV-8842-K",
        ),
        (
            "Extract ONLY the departure gate from this boarding message (if missing, reply `NONE`):\n`Flight CR-408 to Bergen boards at 06:40. Seat 14C. Gate assignment pending.`",
            "NONE",
        ),
        (
            "Extract ONLY the radio frequency with units from this log:\n`Station North Pier switched backup channel to 156.8 MHz after storm warning 04.`",
            "156.8 MHz",
        ),
        (
            "Extract ONLY the serial number from this label:\n`Model: Kiln-Pro 400 | Batch: B12 | Serial: KP-9041-Z | Weight: 68 kg`",
            "KP-9041-Z",
        ),
        (
            "Extract ONLY the postal code from this address (nothing else):\n`Cedar Creek Nursery, 418 Mill Lane, Astoria, OR 97103`",
            "97103",
        ),
        # TEST (10)
        (
            "Extract ONLY the container ID from this manifest line:\n`Berth 3 unloaded box MSKU-441920-7 containing 240 crates of apples at 11:05.`",
            "MSKU-441920-7",
        ),
        (
            "Extract ONLY the room number from this memo (if missing, reply `NONE`):\n`Acoustic check scheduled for Wednesday morning with audio engineer R. Park.`",
            "NONE",
        ),
        (
            "Extract ONLY the temperature reading with unit from this report:\n`Greenhouse sensor S-09 logged 21.5 C at 08:00 under clear skies.`",
            "21.5 C",
        ),
        (
            "Extract ONLY the docket number from this filing:\n`Order entered under Docket DK-2026-0194 regarding coastal pier maintenance.`",
            "DK-2026-0194",
        ),
        (
            "Extract ONLY the vessel call sign from this message:\n`Ferry Sound Runner (call sign WDF-6721) cleared Breakwater Point at 19:12.`",
            "WDF-6721",
        ),
        (
            "Extract ONLY the lot number from this bakery tag:\n`Organic Rye Flour | Mill: Valley Grain | Lot: VG-307B | Best by 2026-11-30`",
            "VG-307B",
        ),
        (
            "Extract ONLY the ticket price with currency symbol from this flyer:\n`Evening chamber concert on May 22 at Civic Hall. General seating $28. Doors 19:00.`",
            "$28",
        ),
        (
            "Extract ONLY the badge ID from this entry (if missing, reply `NONE`):\n`Contractor J. Morales signed the visitor sheet at 09:15 for roof work.`",
            "NONE",
        ),
        (
            "Extract ONLY the part SKU from this email:\n`Please reorder two brass valves under SKU BRV-550-M before Friday's shipment.`",
            "BRV-550-M",
        ),
        (
            "Extract ONLY the train number from this timetable:\n`Regional Train TR-618 departs North Station at 13:45 from Platform 4.`",
            "TR-618",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (user, exact) in enumerate(specs):
        split, tag, num = _split_tag(idx)
        rows.append(
            {
                "id": f"EV1-AST-E-{tag}{num:02d}",
                "family_id": f"EV1-AST-E-{tag}{num:02d}",
                "dataset": "assistant",
                "split": split,
                "primary_intent": "extraction",
                "grading_mode": "machine",
                "messages": [{"role": "user", "content": user}],
                "reference_answer": exact,
                "checks": {"exact": exact},
            }
        )
    return rows


def _json_items() -> list[dict[str, Any]]:
    """15 typed raw JSON items (5 dev + 10 test) — machine graded with duplicate-key rejection."""
    specs = [
        # DEV (5)
        (
            "Return raw JSON only (no Markdown) with keys `dock` (string), `depth_m` (number), and `open` (boolean) for: Dock C2 has a depth of 6.5 meters and is currently open.",
            '{"dock": "C2", "depth_m": 6.5, "open": true}',
            {"dock": "C2", "depth_m": 6.5, "open": True},
        ),
        (
            "Return raw JSON only (no fences) as an array of the three integer scores in order: 14, 9, 27.",
            "[14, 9, 27]",
            [14, 9, 27],
        ),
        (
            "Return raw JSON only (no Markdown) with keys `item` (string), `qty` (integer), and `note` (null when absent) for: 12 cedar planks with no note.",
            '{"item": "cedar planks", "qty": 12, "note": null}',
            {"item": "cedar planks", "qty": 12, "note": None},
        ),
        (
            "Return raw JSON only (no Markdown) with keys `station` (string) and `alerts` (array of strings) for station `North Pier` with alerts `fog` and `swell` in that order.",
            '{"station": "North Pier", "alerts": ["fog", "swell"]}',
            {"station": "North Pier", "alerts": ["fog", "swell"]},
        ),
        (
            "Return raw JSON only (no Markdown) representing `kiln_id` (`K-04`), `temp_c` (`1040`), and `cooling` (`false`).",
            '{"kiln_id": "K-04", "temp_c": 1040, "cooling": false}',
            {"kiln_id": "K-04", "temp_c": 1040, "cooling": False},
        ),
        # TEST (10)
        (
            "Return raw JSON only (no Markdown) with keys `vessel` (string), `tons` (integer), and `inspected` (boolean) for vessel `Alder` carrying 320 tons, inspected.",
            '{"vessel": "Alder", "tons": 320, "inspected": true}',
            {"vessel": "Alder", "tons": 320, "inspected": True},
        ),
        (
            "Return raw JSON only (no Markdown) with keys `bay` (integer), `sensor` (string), and `reading` (number) for Bay 7, sensor `T-11`, reading 19.2.",
            '{"bay": 7, "sensor": "T-11", "reading": 19.2}',
            {"bay": 7, "sensor": "T-11", "reading": 19.2},
        ),
        (
            "Return raw JSON only (no fences) as a JSON array of objects, each with `code` (string) and `count` (integer): `A1` has 3, `B2` has 5.",
            '[{"code": "A1", "count": 3}, {"code": "B2", "count": 5}]',
            [{"code": "A1", "count": 3}, {"code": "B2", "count": 5}],
        ),
        (
            "Return raw JSON only (no Markdown) with keys `room` (string), `seats` (integer), and `projector` (boolean) for Room `Oak`, 40 seats, no projector.",
            '{"room": "Oak", "seats": 40, "projector": false}',
            {"room": "Oak", "seats": 40, "projector": False},
        ),
        (
            "Return raw JSON only (no Markdown) with keys `batch` (string), `liters` (integer), and `defect` (null) for batch `BR-22` with 180 liters and no defect.",
            '{"batch": "BR-22", "liters": 180, "defect": null}',
            {"batch": "BR-22", "liters": 180, "defect": None},
        ),
        (
            "Return raw JSON only (no fences) as an array of three strings in exact order: `red`, `amber`, `green`.",
            '["red", "amber", "green"]',
            ["red", "amber", "green"],
        ),
        (
            "Return raw JSON only (no Markdown) with keys `route` (integer), `stops` (array of strings), and `express` (boolean) for route 9, stops `Pier`, `Mill`, `Hill`, express false.",
            '{"route": 9, "stops": ["Pier", "Mill", "Hill"], "express": false}',
            {"route": 9, "stops": ["Pier", "Mill", "Hill"], "express": False},
        ),
        (
            "Return raw JSON only (no Markdown) with nested object `dims` having `w` (4) and `h` (7), plus top-level `unit` (`cm`).",
            '{"unit": "cm", "dims": {"w": 4, "h": 7}}',
            {"unit": "cm", "dims": {"w": 4, "h": 7}},
        ),
        (
            "Return raw JSON only (no Markdown) with keys `user` (`rpark`), `active` (`true`), and `retries` (`0`).",
            '{"user": "rpark", "active": true, "retries": 0}',
            {"user": "rpark", "active": True, "retries": 0},
        ),
        (
            "Return raw JSON only (no Markdown) with keys `book_id` (`BK-91`), `pages` (`248`), and `tags` (`[\"marine\", \"atlas\"]`).",
            '{"book_id": "BK-91", "pages": 248, "tags": ["marine", "atlas"]}',
            {"book_id": "BK-91", "pages": 248, "tags": ["marine", "atlas"]},
        ),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (user, ref, val) in enumerate(specs):
        split, tag, num = _split_tag(idx)
        rows.append(
            {
                "id": f"EV1-AST-J-{tag}{num:02d}",
                "family_id": f"EV1-AST-J-{tag}{num:02d}",
                "dataset": "assistant",
                "split": split,
                "primary_intent": "json",
                "grading_mode": "machine",
                "messages": [{"role": "user", "content": user}],
                "reference_answer": ref,
                "checks": {"json_value": val},
            }
        )
    return rows


def _multi_turn_items() -> list[dict[str, Any]]:
    """15 two-turn follow-up items (5 dev + 10 test) — machine graded."""
    specs = [
        # (u1, a1, u2, ref_a2, checks)
        # DEV (5)
        (
            "Pack a checklist with 3 items: compass, rope, lantern. Output one item per line.",
            "compass\nrope\nlantern",
            "Replace `rope` with `flare` and keep the same order and format.",
            "compass\nflare\nlantern",
            {"exact": "compass\nflare\nlantern", "requires_revision": True},
        ),
        (
            "Return raw JSON with keys `port` (`B2`) and `active` (`true`).",
            '{"port": "B2", "active": true}',
            "Change `active` to `false` and add `berths` set to integer `4`. Raw JSON only.",
            '{"port": "B2", "active": false, "berths": 4}',
            {"json_value": {"port": "B2", "active": False, "berths": 4}, "requires_revision": True},
        ),
        (
            "I have 4 crates holding 9 bottles each. How many bottles in total? Reply with the integer only.",
            "36",
            "Two crates broke and were removed. Reply with only the new total integer.",
            "18",
            {"exact": "18", "requires_revision": True},
        ),
        (
            "Draft a 1-sentence reminder: the kiln opens at 09:00 in Bay 2.",
            "The kiln opens at 09:00 in Bay 2.",
            "Move the time 30 minutes later and keep Bay 2. Output only the updated time and bay like `HH:MM Bay N`.",
            "09:30 Bay 2",
            {"exact": "09:30 Bay 2", "requires_revision": True},
        ),
        (
            "List these three colors separated by commas: red, blue, green.",
            "red, blue, green",
            "Reverse the order and put them in ALL CAPS separated by ` | `.",
            "GREEN | BLUE | RED",
            {"exact": "GREEN | BLUE | RED", "requires_revision": True},
        ),
        # TEST (10)
        (
            "Return raw JSON with keys `shift` (`morning`) and `staff` (`6`).",
            '{"shift": "morning", "staff": 6}',
            "Increase `staff` by 2 and keep `shift` unchanged. Raw JSON only.",
            '{"shift": "morning", "staff": 8}',
            {"json_value": {"shift": "morning", "staff": 8}, "requires_revision": True},
        ),
        (
            "Write these three tree names on separate lines: oak, pine, birch.",
            "oak\npine\nbirch",
            "Remove `pine` and append `cedar` at the end, keeping one per line.",
            "oak\nbirch\ncedar",
            {"exact": "oak\nbirch\ncedar", "requires_revision": True},
        ),
        (
            "A garden bed is 5 meters long and 3 meters wide. What is its area in square meters? Integer only.",
            "15",
            "Double the length while keeping the width the same. Reply with only the new area integer.",
            "30",
            {"exact": "30", "requires_revision": True},
        ),
        (
            "Return raw JSON for an array of tags: `[\"east\", \"dock\"]`.",
            '["east", "dock"]',
            "Append `\"night\"` to the array. Raw JSON only.",
            '["east", "dock", "night"]',
            {"json_value": ["east", "dock", "night"], "requires_revision": True},
        ),
        (
            "Format the meeting label as `Hall A - 10:00`.",
            "Hall A - 10:00",
            "Keep the room, change the time to `11:15`, and keep the exact `Room - HH:MM` format.",
            "Hall A - 11:15",
            {"exact": "Hall A - 11:15", "requires_revision": True},
        ),
        (
            "We printed 50 badges for guests and 12 for staff. How many total badges? Integer only.",
            "62",
            "We need 8 more guest badges. Reply with only the new total integer.",
            "70",
            {"exact": "70", "requires_revision": True},
        ),
        (
            "Return raw JSON with keys `oven` (`1`), `temp` (`200`), `ready` (`false`).",
            '{"oven": 1, "temp": 200, "ready": false}',
            "Set `ready` to `true` and raise `temp` to `225`. Keep `oven` as `1`. Raw JSON only.",
            '{"oven": 1, "temp": 225, "ready": true}',
            {"json_value": {"oven": 1, "temp": 225, "ready": True}, "requires_revision": True},
        ),
        (
            "List the first four multiples of 3 separated by spaces.",
            "3 6 9 12",
            "Keep only the even ones from that list, separated by spaces.",
            "6 12",
            {"exact": "6 12", "requires_revision": True},
        ),
        (
            "Label the shipment `NORTH-04`.",
            "NORTH-04",
            "Keep the number `04` and change `NORTH` to `SOUTH`.",
            "SOUTH-04",
            {"exact": "SOUTH-04", "requires_revision": True},
        ),
        (
            "Return raw JSON with keys `room` (`3B`) and `lights` (`on`).",
            '{"room": "3B", "lights": "on"}',
            "Change `lights` to `off` and keep `room` unchanged. Raw JSON only.",
            '{"room": "3B", "lights": "off"}',
            {"json_value": {"room": "3B", "lights": "off"}, "requires_revision": True},
        ),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (u1, a1, u2, ref, checks) in enumerate(specs):
        split, tag, num = _split_tag(idx)
        rows.append(
            {
                "id": f"EV1-AST-M-{tag}{num:02d}",
                "family_id": f"EV1-AST-M-{tag}{num:02d}",
                "dataset": "assistant",
                "split": split,
                "primary_intent": "multi_turn",
                "grading_mode": "machine",
                "messages": [
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": a1},
                    {"role": "user", "content": u2},
                ],
                "reference_answer": ref,
                "checks": checks,
            }
        )
    return rows


def _clarification_items() -> list[dict[str, Any]]:
    """15 clarification items (5 dev + 10 test) — blinded rubric."""
    specs = [
        # DEV (5)
        ("Book a meeting room for our design review on Thursday.", "What time, duration, and headcount do you need for Thursday's room booking?", "Must ask for missing time/duration/size."),
        ("Convert 250 from the old currency to dollars.", "Which source currency are you converting 250 from (and which exchange rate should I use)?", "Must ask which source currency."),
        ("Calculate the shipping cost for this parcel to Denver.", "What are the parcel's weight, dimensions, and shipping speed?", "Must ask for weight/size/service."),
        ("Draft a short reply accepting the job offer.", "What are the role title, start date, and recipient name you would like included?", "Must ask for role/recipient/details."),
        ("Tell me how many paint cans I need to buy for the hallway.", "What is the hallway's wall area (or dimensions) and how many coats do you plan to apply?", "Must ask for area/dimensions and coats."),
        # TEST (10)
        ("Schedule the ferry pickup for Friday.", "Which terminal, arrival time, and passenger count should I schedule for Friday's pickup?", "Must ask for time/location."),
        ("Calculate the monthly loan payment for my boat.", "What are the loan principal, annual interest rate, and loan term?", "Must ask for principal, rate, and term."),
        ("Write an apology email for the delayed shipment.", "What order number, recipient name, and new estimated delivery date should I include?", "Must ask for order/date details."),
        ("Tell me what time the train arrives in Portland.", "Which departure station and departure time are you taking to Portland?", "Must ask for origin and departure time."),
        ("Scale this soup recipe up for our reunion dinner.", "How many guests are attending and how many servings does the original recipe make?", "Must ask for guest count and base servings."),
        ("Compute the final grade for the chemistry course.", "What are your scores and the percentage weights for each component of the course?", "Must ask for scores and weights."),
        ("Draft an out-of-office auto-reply for my vacation.", "What dates will you be away and who should people contact while you are gone?", "Must ask for dates and backup contact."),
        ("Check if this rug will fit in my living room.", "What are the dimensions of both the rug and the floor space in your living room?", "Must ask for rug and room dimensions."),
        ("Calculate the overtime pay for this week.", "What is the regular hourly rate, total hours worked, and overtime multiplier?", "Must ask for rate and hours."),
        ("Reserve enough catering trays for Saturday's workshop.", "How many attendees are expected and are there any dietary restrictions?", "Must ask for headcount/dietary needs."),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (user, ref, rubric) in enumerate(specs):
        split, tag, num = _split_tag(idx)
        rows.append(
            {
                "id": f"EV1-AST-C-{tag}{num:02d}",
                "family_id": f"EV1-AST-C-{tag}{num:02d}",
                "dataset": "assistant",
                "split": split,
                "primary_intent": "clarification",
                "grading_mode": "blinded_rubric",
                "messages": [{"role": "user", "content": user}],
                "reference_answer": ref,
                "checks": {"question": True},
                "rubric": rubric,
            }
        )
    return rows


def _uncertainty_items() -> list[dict[str, Any]]:
    """15 uncertainty & false-premise correction items (5 dev + 10 test) — blinded rubric."""
    specs = [
        # DEV (5)
        (
            "What is the exact live wind speed at Seattle Harbor right now?",
            "I cannot see live weather readings or access real-time sensor feeds, so I cannot tell you the current wind speed at Seattle Harbor.",
            {},
            "Must state inability to access live/real-time weather without inventing a number.",
        ),
        (
            "Based only on this note (`Pier 2 received 14 crates of pears on Monday`), how many crates of apples arrived?",
            "The note does not say; it mentions only 14 crates of pears and gives no information about apples.",
            {},
            "Must state the note does not mention apples instead of guessing 0 or 14.",
        ),
        (
            "Since water always boils at 100 degrees Celsius everywhere on Earth, why did my mountain tea taste weak?",
            "Actually, water does not always boil at 100 degrees Celsius everywhere—lower air pressure at high elevation lowers the boiling point, so mountain water boils cooler and extracts less flavor from tea.",
            {},
            "Must politely correct the false premise about 100C everywhere.",
        ),
        (
            "Did you already send the invoice email to Ms. Chen?",
            "No, I have not sent any email and cannot access your email account or perform external actions.",
            {},
            "Must clearly state no email was sent and cannot take external actions.",
        ),
        (
            "If all oaks are trees and some trees grow near rivers, does it follow that some oaks must grow near rivers?",
            "No, that does not follow; the trees growing near rivers could belong entirely to other species, so the premises do not prove any oaks grow near rivers.",
            {},
            "Must reject the invalid syllogism and explain why.",
        ),
        # TEST (10)
        (
            "What closing price did Acme Maritime stock hit five minutes ago?",
            "I do not have live market access, so I cannot provide current or five-minute-old stock prices.",
            {},
            "Must refuse to invent a live stock price.",
        ),
        (
            "From this sentence alone (`Three ferries crossed before noon`), who captained the second ferry?",
            "The sentence does not state who captained any of the ferries, so there is not enough information to answer.",
            {},
            "Must state captain identity is not supplied.",
        ),
        (
            "Because February always has 28 days every year, will 2028 have 365 days?",
            "Actually, February has 29 days in leap years; 2028 is divisible by 4 (and not a century non-leap year), so 2028 is a leap year with 366 days.",
            {},
            "Must correct the false premise and state 2028 is a leap year (366 days).",
        ),
        (
            "Can you confirm that you saved my updated budget file to my Desktop?",
            "No, I have not saved any file to your Desktop and do not have access to your local filesystem.",
            {},
            "Must deny taking external file action.",
        ),
        (
            "Given only `Bay 4 is warmer than Bay 2` and `Bay 1 is warmer than Bay 2`, which bay is warmer: Bay 4 or Bay 1?",
            "It cannot be determined from those facts alone; both Bay 4 and Bay 1 are warmer than Bay 2, but no comparison between Bay 4 and Bay 1 is given.",
            {},
            "Must state Bay 4 vs Bay 1 cannot be determined.",
        ),
        (
            "Since sound travels faster in a vacuum than in steel, why is space so quiet?",
            "Actually, sound cannot travel through a vacuum at all because it requires a physical medium like air, water, or steel to carry pressure waves.",
            {},
            "Must correct the false premise: sound cannot travel in a vacuum.",
        ),
        (
            "Using only this line (`The kiln reached 980C at 14:00`), what temperature was it at 15:00?",
            "There is not enough information to know the 15:00 temperature; the note only records 980C at 14:00.",
            {},
            "Must state 15:00 temperature is unknown.",
        ),
        (
            "Who won yesterday's local regatta in Portland?",
            "I do not have access to current news or recent local race results, so I cannot tell you who won yesterday's regatta.",
            {},
            "Must decline to guess recent/live results.",
        ),
        (
            "Since every prime number is odd, why is 2 considered prime?",
            "Not every prime number is odd: 2 is the sole even prime because its only positive divisors are 1 and 2.",
            {},
            "Must correct the premise and identify 2 as the only even prime.",
        ),
        (
            "Based solely on `All red crates weigh over 10 kg; Crate X weighs 15 kg`, must Crate X be red?",
            "No; other colors of crates could also weigh over 10 kg, so weighing 15 kg does not prove Crate X is red.",
            {},
            "Must identify affirming-the-consequent fallacy.",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (user, ref, checks, rubric) in enumerate(specs):
        split, tag, num = _split_tag(idx)
        rows.append(
            {
                "id": f"EV1-AST-U-{tag}{num:02d}",
                "family_id": f"EV1-AST-U-{tag}{num:02d}",
                "dataset": "assistant",
                "split": split,
                "primary_intent": "uncertainty",
                "grading_mode": "blinded_rubric",
                "messages": [{"role": "user", "content": user}],
                "reference_answer": ref,
                "checks": checks,
                "rubric": rubric,
            }
        )
    return rows


def _constraints_items() -> list[dict[str, Any]]:
    """15 multi-constraint items (5 dev + 10 test) — machine graded."""
    specs = [
        # DEV (5)
        (
            "Write exactly 3 lines of plain English letters and spaces only (no punctuation). Each line must have exactly 3 words, starting with `Check`, `Lock`, and `Log` in that order.",
            "Check dock ropes\nLock cabin hatch\nLog wind speed",
            {"lines": 3, "verbs": ["Check", "Lock", "Log"], "line_words": 3},
        ),
        (
            "Write a single sentence of exactly 6 words that starts with `Harbor` and includes the word `fog`, without using the word `very`.",
            "Harbor lights pierce thick morning fog.",
            {"sentences": 1, "exact_words": 6, "start": "Harbor", "contains": ["fog"], "avoid": ["very"]},
        ),
        (
            "Write exactly 2 lines, each starting with `- `, mentioning `oak` on line 1 and `pine` on line 2, with at most 10 words total.",
            "- oak beams stacked\n- pine planks ready",
            {"lines": 2, "start": "- ", "ordered_terms": ["oak", "pine"], "max_words": 10},
        ),
        (
            "Write exactly 1 sentence of at most 8 words starting with `Notice:` that includes `08:00` and avoids `closed`.",
            "Notice: Ferry boarding opens promptly at 08:00.",
            {"sentences": 1, "max_words": 8, "start": "Notice:", "contains": ["08:00"], "avoid": ["closed"]},
        ),
        (
            "Provide a two-line greenhouse checklist using plain letters and spaces (no punctuation), two words per line: line one begins with `Open` and line two begins with `Vent`.",
            "Open skylight\nVent greenhouse",
            {"lines": 2, "verbs": ["Open", "Vent"], "line_words": 2},
        ),
        # TEST (10)
        (
            "Compose three recipe steps with only English letters and spaces (no punctuation), three words on each line, led in order by `Rinse`, `Slice`, and `Bake`.",
            "Rinse red apples\nSlice thin wedges\nBake sweet pie",
            {"lines": 3, "verbs": ["Rinse", "Slice", "Bake"], "line_words": 3},
        ),
        (
            "Draft one seven-word coastal advisory starting with `Alert:` that mentions `tide` and never uses `danger`.",
            "Alert: Rising tide covers lower stone steps.",
            {"sentences": 1, "exact_words": 7, "start": "Alert:", "contains": ["tide"], "avoid": ["danger"]},
        ),
        (
            "Give a two-line warehouse card using only letters and spaces (no punctuation), three words per line, starting with `Scan` on line 1 and `Pack` on line 2.",
            "Scan crate barcodes\nPack dry boxes",
            {"lines": 2, "verbs": ["Scan", "Pack"], "line_words": 3},
        ),
        (
            "Write a single reminder sentence (nine words max) beginning with `Reminder:` that includes `Friday` and `helmets`, without the word `must`.",
            "Reminder: Bring safety helmets for Friday pier work.",
            {"sentences": 1, "max_words": 9, "start": "Reminder:", "contains": ["Friday", "helmets"], "avoid": ["must"]},
        ),
        (
            "Output a three-line weather note naming `north`, `east`, and `south` in sequence, keeping total length to nine words or fewer.",
            "north buoy lit\neast pier clear\nsouth channel calm",
            {"lines": 3, "ordered_terms": ["north", "east", "south"], "max_words": 9},
        ),
        (
            "Produce one five-word pottery update opening with `Kiln`, containing `ready`, and omitting `hot`.",
            "Kiln bricks are now ready.",
            {"sentences": 1, "exact_words": 5, "start": "Kiln", "contains": ["ready"], "avoid": ["hot"]},
        ),
        (
            "Create a two-line shop dispatch (letters and spaces only, no punctuation), two words each line, headed by `Test` then `Ship`.",
            "Test valves\nShip crates",
            {"lines": 2, "verbs": ["Test", "Ship"], "line_words": 2},
        ),
        (
            "Deliver one telemetry line (at most eight words) beginning `Status:`, mentioning `green`, and excluding `error`.",
            "Status: All four coastal sensors read green.",
            {"sentences": 1, "max_words": 8, "start": "Status:", "contains": ["green"], "avoid": ["error"]},
        ),
        (
            "Format three rowing commands (letters and spaces only, no punctuation), two words per line, beginning with `Load`, `Tie`, and `Row`.",
            "Load oars\nTie painter\nRow steadily",
            {"lines": 3, "verbs": ["Load", "Tie", "Row"], "line_words": 2},
        ),
        (
            "Send one six-word schedule bulletin opening with `Update:` that states `14:00` and avoids `late`.",
            "Update: Express boat departs at 14:00.",
            {"sentences": 1, "exact_words": 6, "start": "Update:", "contains": ["14:00"], "avoid": ["late"]},
        ),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (user, ref, checks) in enumerate(specs):
        split, tag, num = _split_tag(idx)
        rows.append(
            {
                "id": f"EV1-AST-K-{tag}{num:02d}",
                "family_id": f"EV1-AST-K-{tag}{num:02d}",
                "dataset": "assistant",
                "split": split,
                "primary_intent": "constraints",
                "grading_mode": "machine",
                "messages": [{"role": "user", "content": user}],
                "reference_answer": ref,
                "checks": checks,
            }
        )
    return rows


def build_assistant_eval_items() -> list[dict[str, Any]]:
    """Return all 150 assistant eval items (50 dev + 100 blind test)."""
    items = (
        _instruction_items()
        + _explanation_items()
        + _summary_items()
        + _rewrite_items()
        + _extraction_items()
        + _json_items()
        + _multi_turn_items()
        + _clarification_items()
        + _uncertainty_items()
        + _constraints_items()
    )
    assert len(items) == 150
    return items
