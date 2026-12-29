"""Candidate examples for the website, from the real engines (nothing here is written by hand except the inputs).

uv run --no-sync python scripts/website_examples.py grammar     # Standard + Thorough, the release CLI on the app's model folder
uv run --no-sync python scripts/website_examples.py rewrite URL # RS2b through llama-server at URL: Rewrite (best of 4) and Rewrite more, the app's own code
uv run --no-sync python scripts/website_examples.py dictation   # clean-up B + commands + email layout (Python reference), grammar from the Standard check
uv run --no-sync python scripts/website_examples.py build       # data/website-examples/candidates.json and pick.html

Raw engine answers are cached in data/website-examples/cache/, so `build` can be run again after editing JUDGE.
The inputs are written for this file; none comes from a test set.
"""
import html
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "website-examples"
CACHE = OUT / "cache"
CLI = ROOT / "desktop" / "target" / "release" / "nitpicky-engine-cli.exe"
APP = ROOT / "data" / "app-grammar-2026-12-11" / "standard"
RUNON = "This sentence runs long. A break could go here."
THREADS = os.environ.get("WE_THREADS", "3")

# id, text, keep (voice that must stay as written), expected (wrong, right or alternatives, kind), note
GRAMMAR = [
    ("g01", "ok so i think your going to love this place. Its tiny, loud, and the tacos are sooo good. we should of gone last week lol",
     ["sooo", "lol"], [("ok so", ("Ok so", "OK so", "OK, so", "Ok, so"), "capital"), ("i think", "I think", "capital"), ("your going", "you're going", "sound-alike"), ("Its tiny", "It's tiny", "apostrophe"), ("we should of", "We should have", "should of")], "text to a friend"),
    ("g02", "Hey Dana, quick heads up, the client moved the call to thursday at 3 and their expecting the deck before then. Can you send me you're latest version?",
     ["Hey Dana, quick heads up"], [("thursday", "Thursday", "capital"), ("their expecting", "they're expecting", "sound-alike"), ("you're latest", "your latest", "sound-alike")], "work Slack message"),
    ("g03", "Thanks for getting back to me so quickly. I've attached the invoice, please let me know if there is any problems with it. Their is no rush",
     ["Thanks for getting back to me so quickly."], [("there is any problems", ("there are any problems", "there is any problem"), "agreement"), ("Their is", "There is", "sound-alike")], "email, no rush"),
    ("g04", "Three hours in line for a donut. Worth it? Honestly yes. Best one I ever ate, and I'm not even a donut person. Its not even close.",
     ["Three hours in line for a donut.", "Worth it?", "Honestly yes.", "Best one I ever ate,"], [("Its not", "It's not", "apostrophe")], "social post, fragments"),
    ("g05", "She didn't look at him. Couldn't. The kitchen smelled like burnt toast and old coffe, and he was standing their with his coat still on, like he'd never planned to stay.",
     ["Couldn't."], [("coffe", "coffee", "spelling"), ("standing their", "standing there", "sound-alike")], "story line, fragment"),
    ("g06", "My brother and me went hiking on saturday and it rained the hole time. We was soaked. Still, best day in weeks.",
     ["Still, best day in weeks."], [("My brother and me", "My brother and I", "pronoun case"), ("saturday", "Saturday", "capital"), ("hole time", "whole time", "sound-alike"), ("We was", "We were", "agreement")], "casual recap"),
    ("g07", "dont forget to bring ur charger, the hotel wifi is garbage. and Im not sharing mine again lol",
     ["ur", "lol", "wifi is garbage"], [("dont", ("don't", "Don't"), "apostrophe"), ("Im", "I'm", "apostrophe")], "text message"),
    ("g08", "Just a reminder that the report is due friday. If you haven't started yet thats ok, but I'll need the numbers by noon tomorrow so I can have a look before it goes out.",
     ["Just a reminder that the report is due"], [("friday", "Friday", "capital"), ("thats", "that's", "apostrophe")], "work email"),
    ("g09", "We stayed two nights. Room was clean and the staff was freindly, but the walls are paper thin and we could hear everthing the people next door said. Would not stay again, tbh.",
     ["Room was clean", "walls are paper thin", "tbh"], [("freindly", "friendly", "spelling"), ("everthing", "everything", "spelling")], "review"),
    ("g10", "Hi Mr. Alvarez, the heater in the bedroom has stoped working again. It worked fine untill last week, then it just died. Could someone take a look this week please",
     ["then it just died"], [("stoped", "stopped", "spelling"), ("untill", "until", "spelling"), ("this week please", ("this week please.", "this week, please."), "end punctuation")], "message to a landlord"),
    ("g11", "I finished the report last night, it took me forever but I'm happy with it. Anyway, I'm going to bed early tonight, you should to.",
     ["Anyway,"], [("night, it took", ("night. It took", "night; it took", "night, and it took"), "comma splice"), ("you should to", "you should too", "sound-alike")], "text to a coworker, comma splice"),
    ("g12", "And then he just left. No goodbye, no nothing. I'm still mad about it, honestly, but im trying not to think about it to much.",
     ["And then he just left.", "No goodbye, no nothing."], [("im trying", "I'm trying", "apostrophe"), ("to much", "too much", "sound-alike")], "vent, And opener, double negative on purpose"),
    ("g13", "It was a long, long day. The kids were loud, the dog threw up on the rug, and nobody ate they're dinner. I'm so tired I could cry.",
     ["long, long day", "I'm so tired I could cry."], [("they're dinner", "their dinner", "sound-alike")], "parent's evening, repeat for emphasis"),
    ("g14", "Its been a week since we moved in and the place still dosent feel like home. Maybe it will. Maybe it wont.",
     ["Maybe it will.", "Maybe it"], [("Its been", "It's been", "apostrophe"), ("dosent", "doesn't", "spelling"), ("wont", "won't", "apostrophe")], "reflective post, repeated structure"),
    ("g15", "Hi team, I wanted to follow up on yesterdays meeting. Their were a few action items that didnt get assigned, so please reply with whichever ones you can take. Thanks all",
     ["Hi team,", "Thanks all"], [("yesterdays", "yesterday's", "apostrophe"), ("Their were", "There were", "sound-alike"), ("didnt", "didn't", "apostrophe")], "team email"),
    ("g16", "Who else watched the finale?? I'm not ok. Seriously not ok. If they kill of another main character I'm done lol",
     ["??", "Seriously not", "lol"], [("kill of", "kill off", "wrong word")], "fan post"),
    ("g17", "I could of sworn I left my keys on the counter, but theyre not their. Maybe the dog took them again.",
     ["Maybe the dog took them again."], [("could of", "could have", "should of"), ("theyre", "they're", "apostrophe"), ("not their", "not there", "sound-alike")], "message, sound-alikes"),
    ("g18", "Each of the kids have a job on saturday mornings. Mine sweep the porch, and my youngest, who is five, mostly just supervises.",
     ["mostly just supervises"], [("Each of the kids have", "Each of the kids has", "agreement"), ("saturday", "Saturday", "capital")], "family chat, agreement"),
    ("g19", "The Smiths are hosting this year so we'll bring the drinks and desserts. Dont bring wine, her husbands allergic to sulfites. Weird, I know.",
     ["Weird, I know."], [("Dont", "Don't", "apostrophe"), ("husbands allergic", ("husband's allergic", "husband is allergic"), "apostrophe")], "group chat, missing apostrophes"),
    ("g20", "Hi Priya, I enjoyed our conversation on Tuesday and wanted to say thank you for you're time. Im very excited about the role. And I look forward too hearing from you.",
     ["And I look forward"], [("you're time", "your time", "sound-alike"), ("Im very", "I'm very", "apostrophe"), ("forward too hearing", "forward to hearing", "sound-alike")], "follow-up note, And opener"),
    ("g21", "Okay. So. Here's the thing. I love him, I do, but he cannot cook. At all. Last night: cereal for dinner. Again.",
     ["Okay. So. Here's the thing.", "At all.", "Last night: cereal for dinner. Again."], [], "restraint: no mistakes, all voice; should come back unchanged"),
    ("g22", "whos coming saturday? I can drive, but only if somebody else pays for gas, i'm broke until payday.",
     ["I can drive, but only if somebody else pays for gas"], [("whos", ("who's", "Who's"), "apostrophe"), ("saturday", "Saturday", "capital"), ("i'm broke", "I'm broke", "capital")], "group chat, run-on"),
    ("g23", "Honestly? I think your overthinking it. Send the message, if she says no, she says no. Its not the end of the world.",
     ["Honestly?", "she says no, she says no"], [("your overthinking", "you're overthinking", "sound-alike"), ("Its not", "It's not", "apostrophe")], "advice to a friend, repetition for effect"),
    ("g24", "lol I just realised I've been spelling definately wrong my whole life. Whos teaching this stuff?? Anyway the meeting is at 3 not 4, so dont be late.",
     ["lol", "??"], [("definately", "definitely", "spelling"), ("Whos", "Who's", "apostrophe"), ("dont", "don't", "apostrophe")], "chatty team note"),
    ("g25", "I got to the airport at six and the line was insane and then they told me my flight was delayed so I sat at the gate for three hours eating terrible fries and reading the same chapter over and over until they finally called us and honestly I just wanted to go home.",
     ["honestly I just wanted to go home"], [("delayed so", ("delayed, so", "delayed. So"), "run-on")], "one long breathless sentence, a run-on flag is the point"),
    ("g26", "Update: the printer on 3 is fixed!! Turns out it just needed paper lol. If anyone sees Jordan tell him thank you, he stayed late to figure it out and nobody even noticed untill this morning.",
     ["!!", "lol", "stayed late"], [("untill", "until", "spelling")], "office chat, run-on tail"),
    ("g27", "\"Dont look at me like that,\" she said. \"I told you it would rain, you never listen.\" He shrugged. Maybe he didnt. Maybe he just liked being wrong.",
     ["Maybe he", "He shrugged."], [("Dont", "Don't", "apostrophe"), ("didnt", "didn't", "apostrophe")], "fiction with dialogue, repeated Maybe"),
    ("g28", "my sister is coming to visit next month and shes bringing the twins, so if you see me sleeping in the hallway thats why. Their going to destroy the house, I love them though",
     ["I love them though"], [("my sister", "My sister", "capital"), ("shes", "she's", "apostrophe"), ("thats", "that's", "apostrophe"), ("Their going", "They're going", "sound-alike")], "message to a neighbour, no ending period"),
]

# id, text, note
REWRITE = [
    ("w01", "The thing about the new schedule is that it's honestly kind of hard to know what's going to happen from one day to the next, which makes it a bit stressful for those of us who like to plan ahead.", "wordy, plain voice"),
    ("w02", "It was decided by the committee that the meeting, which had originally been scheduled for Monday, would be postponed until such time as everyone was able to attend.", "passive, wordy"),
    ("w03", "So I went to the store to get milk, and then I remembered I also needed eggs, and while I was there I figured I might as well pick up some bread too, and by the time I got to the register I had like twelve things and no basket.", "rambling, casual"),
    ("w04", "My grandmother, who was born in a small village that doesn't exist anymore, used to tell us stories every night before bed, and I can still remember the sound of her voice, even though it's been years since she passed.", "tangled personal sentence"),
    ("w05", "I just wanted to reach out and let you know that I would be more than happy to help out with anything that you might need help with on the project.", "wordy email"),
    ("w06", "The reason that I am writing to you today is because I have been having a lot of trouble with the internet at my apartment, and it has been going on for over two weeks now.", "wordy complaint"),
    ("w07", "Due to the fact that the road was closed, we had to take a detour that added about an hour to our trip, which was frustrating because we were already running late.", "wordy, travel story"),
    ("w08", "I think what I'm trying to say is that I feel like I don't really get listened to at work, and it's sort of making me not want to be there anymore.", "hedged, honest"),
    ("w09", "Look, I'm not saying the plan is bad, I'm just saying that it's got a lot of moving parts and if even one of them breaks the whole thing falls apart and then we're back to square one.", "casual, run-on, voicey"),
    ("w10", "In my opinion, I believe that the best way to learn a language is to just talk to people as much as possible, even if you make a lot of mistakes while you are doing it.", "redundant"),
    ("w11", "The old house at the end of the street had been empty for years, and nobody really knew who owned it, but every kid in the neighborhood had a story about what had happened inside of it.", "story, loose"),
    ("w12", "We are currently in the process of reviewing your application, and we will be getting back to you as soon as we possibly can with an update on where things stand.", "corporate filler"),
    ("w13", "I've been meaning to tell you that the dinner we had last weekend was one of the best meals that I've had in a really long time, and I wanted to say thanks for having us over.", "thank-you note"),
    ("w14", "There are a number of reasons why I decided to leave the job, but the main one was that I was not being given any opportunities to grow and learn new things.", "wordy, personal"),
    ("w15", "My dog, who is a golden retriever and is about six years old, has this habit of bringing me a shoe every time I come home from work, which is weird but also kind of the best part of my day.", "personal, charming"),
    ("w16", "I wanted to ask if it would be at all possible for you to take a look at the draft I sent over on Tuesday at some point this week, if you have the time, since I am hoping to get it finished before the end of the month.", "over-polite request"),
]

# id, what the speech model heard, previous dictation, text before the caret, email layout on, note
DICTATION = [
    ("d01", "Um, hi Sam, so I wanted to, uh, check if we're still on for Tuesday, no, Wednesday. Thanks, Maya.", "", "", True, "greeting, fillers, self-correction, sign-off (email layout)"),
    ("d02", "I think we should should move the launch to the fifteenth. Scratch that. I think we should keep the launch on the first.", "", "", False, "repeat and scratch that"),
    ("d03", "Hi Sam. Thanks for the update. New paragraph. Can you send the deck before noon? Thanks, Maya.", "", "", True, "new paragraph in an email"),
    ("d04", "The meeting is at 3 PM, no, 4 PM in the main room.", "", "", False, "number correction"),
    ("d05", "So, um, I'm running about ten minutes late, sorry, fifteen minutes late. Start without me.", "", "", False, "self-correction, fragment kept"),
    ("d06", "Dear Dr. Patel, I'm writing to confirm my appointment on Friday. Best regards, Jordan.", "", "", True, "title, greeting, sign-off"),
    ("d07", "We need milk, eggs, and, uh, bread. Oh and and coffee.", "", "", False, "fillers, repeated word"),
    ("d08", "Honestly I I think it went fine. Not great, not terrible. Just fine.", "", "", False, "repeat, voice kept"),
    ("d09", "Hey Priya, thanks for sending that over. I'll read it tonight and get back to you tomorrow. New line. Talk soon.", "", "", True, "new line then sign-off"),
    ("d10", "Let's meet on Monday, no, Tuesday at noon. I'll bring the the slides.", "", "", False, "day correction + repeated 'the'"),
    ("d11", "Thanks, Anna. Sorry Ben. I mean, thanks, Ben.", "", "", False, "'sorry' that is not a correction (should be left alone)"),
    ("d12", "I'll send it today. Actually scratch that, I'll send it tomorrow morning.", "", "", False, "scratch that with the replacement in the same dictation"),
    ("d13", "I'll be there at noon. Delete that. I'll be there at one. Uh, probably closer to one thirty.", "", "", False, "delete that, filler"),
    ("d14", "We're meeting in room 12. Replace room 12 with room 14. See you there.", "", "", False, "replace command"),
    ("d15", "Hey, um, I just wanted to say, I I really liked the draft. Honestly it's the best one yet. Thanks, Jordan.", "", "", True, "voice kept, repeat, sign-off"),
    ("d16", "So, uh, yesterday I went to the store and, um, I forgot my wallet, so I had to go back. Kind of annoying, honestly.", "", "", False, "fillers, casual voice kept"),
]

# Read aloud: no engine, the text only
READ_ALOUD = [
    ("a01", "Hi Dana,\n\nThanks again for the call yesterday. I've attached the revised quote, and I moved the delivery date to the 14th so your team has the weekend to set up. Let me know if anything looks off before I send it to finance.\n\nBest,\nMaya", "email draft before sending"),
    ("a02", "I have spent six years running the front desk at a clinic that sees about two hundred people a day, and the part I like best is the first minute with a new patient: if I get that minute right, the rest of the visit goes easier for everyone.", "cover-letter line"),
    ("a03", "The rain had stopped by the time she reached the bridge, but the whole town still smelled like wet stone. She stood there a while, watching the river carry nothing in particular somewhere else. Then she went home and told them she was staying.", "story paragraph"),
    ("a04", "Reminder for Thursday: bring your ID, the signed form, and a pen that works. The office closes at five and they will not make exceptions. Park in the lot behind the pharmacy, not out front.", "reminder to read back"),
    ("a05", "Dear neighbors, the water will be off on Tuesday between nine and one while the city replaces a valve on our street. Please fill a few jugs ahead of time. Sorry for the trouble, and thank you for your patience.", "notice to read back"),
    ("a06", "I'm writing to say how much I enjoyed working with you these past three years. You taught me to ask the second question, the one after the polite answer, and I still do. I hope we get to work together again.", "farewell note"),
]

# What I decided after looking at the real output: id -> {"issue": text} (an engine issue), or {"note": text}. Filled in by hand; see `build`.
JUDGE = {
    "g07": {"issue": "Standard and Thorough change the slang 'ur' to 'your' (the writer's voice), and leave the comma splice and the lowercase 'and' after the full stop."},
    "g09": {"issue": "Standard adds 'The' to the clipped 'Room was clean' and turns 'are paper thin' into 'were paper-thin' (tense changed against the writer's present tense). Thorough also changes the tense, keeps 'paper thin'. The two spelling fixes are right."},
    "g10": {"issue": "Misses the missing full stop after 'please' (a request left unfinished); the two misspellings are fixed."},
    "g14": {"issue": "Thorough turns \"doesn't\" into \"does\": 'still does feel like home' says the opposite. Standard is right."},
    "g16": {"issue": "'kill of' becomes 'kill' (the 'of' is dropped, the writer meant 'kill off'). Standard also capitalises the first 'ok' to 'OK' but not the second; Thorough does both."},
    "g19": {"comment": "'her husbands allergic' becomes 'her husband is allergic': right meaning, but the apostrophe fix would have kept the writer's words."},
    "g24": {"comment": "'realised' becomes 'realized': the app's default dialect is US, so a UK writer sees this unless they switch the setting."},
    "g26": {"issue": "'stayed late' becomes 'stayed up late' in both tiers: a different meaning (he was working late, not awake late). The 'untill' fix is right."},
    "g21": {"comment": "Restraint example: no mistakes, every fragment kept; the engine suggests nothing."},
    "g25": {"comment": "No run-on flag appeared on this long sentence: Standard added one comma, Thorough three; the 'long sentence' flag shows only when the stretch left after the sure marks is still long."},
    "w01": {"issue": "Rewrite more: 'What's cool about the new schedule' adds an opinion the writer did not give ('cool'). The plain Rewrite is a small, fair tightening."},
    "w02": {"comment": "Rewrite more is the better one (active voice, 'postpone the meeting'); the plain Rewrite ends on the clunky 'until all people could make it'."},
    "w03": {"issue": "The plain Rewrite is longer than the original ('some milk', 'at the store') and drops 'also': no gain. Rewrite more is looser but also changes 'pick up' and 'no basket' ('things to carry, no basket')."},
    "w04": {"issue": "Rewrite changes a fact: 'was born in' becomes 'used to live in', and 'passed away'. Rewrite more says 'she's been dead for years', colder than the writer's 'passed', and drops 'the sound of'."},
    "w05": {"issue": "Rewrite swaps 'reach out' for 'send a message' and 'help' for 'assistance', so it is no shorter. Rewrite more turns 'would be more than happy' into 'was more than happy' (an offer becomes a past fact)."},
    "w06": {"comment": "Plain Rewrite is a clean, believable tightening: 'The reason that I am writing to you today is because' becomes 'I am writing to you today because'. Good candidate."},
    "w07": {"issue": "Plain Rewrite swaps 'Due to the fact that' for 'Because of the fact that': not shorter. Rewrite more adds 'than we expected', which the writer did not say."},
    "w08": {"issue": "The app's gate refused the plain Rewrite ('Barely changed': it only dropped 'really'). Rewrite more says 'nobody really listens to me', a stronger claim than 'I don't really get listened to'."},
    "w09": {"issue": "Rewrite more starts 'Hey,' for 'Look,' and turns 'I'm just saying' into 'I just say': a tense error and a changed voice. The plain Rewrite is fine (drops 'that' and 'then') but barely different."},
    "w10": {"issue": "The plain Rewrite makes it worse: 'I think, in my opinion,' says the same thing twice, the redundancy it was meant to remove. Rewrite more is better ('Personally, I think ...')."},
    "w11": {"issue": "Rewrite more is garbled: 'a house ... that nobody really knew who had owned it'. The plain Rewrite is a good light edit ('who it belonged to', 'inside it')."},
    "w12": {"comment": "Plain Rewrite removes the corporate filler ('in the process of', 'will be getting back') and keeps the meaning. Fair candidate, though the output is itself corporate."},
    "w13": {"comment": "Light edits in both ('wanted to thank you'). Rewrite more says 'inviting us over' for 'having us over', a small change."},
    "w14": {"comment": "Plain Rewrite: 'why I decided to leave' becomes 'why I left'; small, correct. Rewrite more 'room to grow' is natural but changes 'opportunities'."},
    "w15": {"comment": "Rewrite more is the best result here: it splits the long sentence, keeps the writer's 'Weird, but also kind of the best part of my day.' and moves the dog to the end. The plain Rewrite barely changes it. Strong candidate."},
    "w16": {"comment": "Only word-level swaps ('sometime this week', 'have time'); the over-polite structure stays. Weak."},
    "d05": {"issue": "Misses the self-correction 'ten minutes late, sorry, fifteen minutes late' (three words each, but the engine only takes numbers, days, months, names and nouns of the same length)."},
    "d11": {"comment": "'Sorry Ben' is left alone, as it should be: not a correction."},
    "d12": {"issue": "'Actually scratch that,' removes only the word 'Actually': 'I'll send it today. I'll send it tomorrow morning.' now contradicts itself. The previous sentence should go."},
}


def run_cli(*args, env=None):
    subprocess.run([str(CLI), *map(str, args)], check=True, env={**os.environ, "NITPICKY_THREADS": THREADS, **(env or {})}, timeout=3600)


def apply(text, suggestions):
    for s in sorted(suggestions, key=lambda s: -s["start"]):
        text = text[:s["start"]] + s["replacement"] + text[s["end"]:]
    return text


def edit_rows(text, suggestions):
    return [{"start": s["start"], "end": s["end"], "from": text[s["start"]:s["end"]], "to": s["replacement"], "rule": s.get("rule"), "type": s.get("type"),
             "kind": s.get("kind"), "reason": s["reason"], "runon_flag": s["reason"] == RUNON} for s in sorted(suggestions, key=lambda s: s["start"])]


def grammar():
    """Each text's check result is cached by id per tier (a new text only runs itself)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    for tier in ("standard", "thorough"):
        path = CACHE / f"grammar.{tier}.json"
        done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        todo = [(i, t) for i, t, *_ in GRAMMAR if i not in done]
        if not todo:
            continue
        steps, out = CACHE / f"grammar.{tier}.steps.json", CACHE / f"grammar.{tier}.out.json"
        steps.write_text(json.dumps([{"op": "check", "text": t} for _, t in todo]), encoding="utf-8")
        run_cli("check", APP, steps, out, *(["thorough"] if tier == "thorough" else []))
        done.update({i: r for (i, _), r in zip(todo, json.loads(out.read_text(encoding="utf-8")))})
        path.write_text(json.dumps(done), encoding="utf-8")
        print(tier, "done", len(todo), flush=True)


def gector():
    """GECToR-2024 (Grammarly's open research model) as the showcase ran it: nitpicky_eval.github_typo.gector, the voice filter on."""
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)  # the model paths are relative to the repo
    from nitpicky_eval.github_typo import gector as run
    CACHE.mkdir(parents=True, exist_ok=True)
    outs = run([t for _, t, *_ in GRAMMAR], "gector-2024")
    (CACHE / "grammar.gector.json").write_text(json.dumps({i: o for (i, *_), o in zip(GRAMMAR, outs)}, indent=1), encoding="utf-8")
    print("gector done", len(outs))


def rewrite(url):
    CACHE.mkdir(parents=True, exist_ok=True)
    for id_, text, _ in REWRITE:
        for mode in ("best4", "force"):
            out = CACHE / f"rewrite.{id_}.{mode}.json"
            if out.exists():
                continue
            src = CACHE / f"rewrite.{id_}.txt"
            src.write_text(text, encoding="utf-8", newline="")
            run_cli("rewrite", url, src, out, "--grammar", APP, env={"NITPICKY_REWRITE_MODE": mode})
            print(id_, mode, json.loads(out.read_text(encoding="utf-8"))["text"], flush=True)


def dictation():
    sys.path.insert(0, str(ROOT))
    from nitpicky_model import dictation as d
    CACHE.mkdir(parents=True, exist_ok=True)
    # pass 1: the clean-up without grammar, to know the text the grammar model will be asked about
    cleaned = [d.clean(heard, "b") for _, heard, *_ in DICTATION]
    steps, out = CACHE / "dictation.steps.json", CACHE / "dictation.check.json"
    steps.write_text(json.dumps([{"op": "check", "text": t} for t in cleaned]), encoding="utf-8")
    run_cli("check", APP, steps, out)
    checks = dict(zip(cleaned, json.loads(out.read_text(encoding="utf-8"))))
    rows = []
    for (id_, heard, prev, before, layout_on, _), c in zip(DICTATION, cleaned):
        grammar_hook = lambda t: checks[t]["suggestions"]  # the same text the clean-up asks about
        full = d.dictate(heard, "b", prev, before, layout_on, "us", grammar_hook)
        rows.append({"id": id_, "heard": heard, "cleaned": c, "cleaned_grammar": d.clean(heard, "b", grammar_hook), "result": full,
                     "grammar_suggestions": [{k: s[k] for k in ("start", "end", "replacement", "rule")} for s in checks[c]["suggestions"]]})
    (CACHE / "dictation.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for r in rows:
        print(r["id"], "|", r["heard"], "->", json.dumps(r["result"]["text"]), r["result"]["notes"])


# ---- build

def load(name):
    return json.loads((CACHE / name).read_text(encoding="utf-8"))


def expand(t):
    for a, b in (("you're", "you are"), ("they're", "they are"), ("It's", "It is"), ("it's", "it is"), ("I'm", "I am"), ("who's", "who is"), ("Who's", "Who is"), ("she's", "she is"), ("that's", "that is"),
                 ("doesn't", "does not"), ("don't", "do not"), ("Don't", "Do not"), ("didn't", "did not"), ("won't", "will not"), ("yesterday's", "yesterday is")):
        t = t.replace(a, b)
    return t


def toks(t):
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", t)]


def score_system(text, output, keep, expected):
    """Per error: fixed (the intended text is there), wrong fix (the words were changed to something else) or missed (unchanged); per voice phrase:
    left alone or changed it; and the changes that touch neither (extra). Words are aligned with difflib, so an apostrophe split into tokens is no problem."""
    import difflib
    a, b = toks(text), toks(output)
    sm = difflib.SequenceMatcher(None, [x[0] for x in a], [x[0] for x in b], autojunk=False)
    ops = sm.get_opcodes()
    errors, spans = [], []
    for wrong, rights, kind in expected:
        rights = (rights,) if isinstance(rights, str) else tuple(rights)
        expanded = tuple(x for x in (expand(r) for r in rights) if x not in rights)  # "you are" for "you're": the grammar is right, the writer's contraction is lost
        want = [t[0] for t in toks(wrong)]
        at = next((i for i in range(len(a) - len(want) + 1) if [t[0] for t in a[i:i + len(want)]] == want), None)
        assert at is not None, (wrong, text)
        i, j = at, at + len(want)
        spans.append((i, j))
        s = e = None
        for tag, a1, a2, b1, b2 in ops:
            if tag == "insert":
                if a1 == i:
                    s = b2 if s is None else s
                if a1 == j:
                    e = b2
            elif a1 <= i < a2 and s is None:
                s = b1 + i - a1 if tag == "equal" else b1
            if tag != "insert" and a1 < j <= a2 and e is None:
                e = b1 + j - a1 if tag == "equal" else b2
        # an insert right at the end boundary extends the window (a closing full stop); recompute so it wins over an equal block's end
        for tag, a1, a2, b1, b2 in ops:
            if tag == "insert" and a1 == j:
                e = b2
        got = "".join(t[0] for t in b[s:e])
        was = "".join(t[0] for t in a[i:j])
        note = ""
        if got == was:
            outcome = "missed"
        elif any(w in got and not re.search(r"\w", got.replace(w, "", 1)) for w in ["".join(t[0] for t in toks(r)) for r in rights + expanded]):  # the fix, with at most a mark beside it
            outcome = "fixed"
            note = "contraction written out" if not any(w in got and not re.search(r"\w", got.replace(w, "", 1)) for w in ["".join(t[0] for t in toks(r)) for r in rights]) else ""
        else:
            outcome = "wrong fix"
        errors.append({"wrong": wrong, "right": rights[0], "alternatives": list(rights[1:]), "kind": kind, "outcome": outcome, "got": output_span(output, b, s, e), "note": note})
    extra = []
    for tag, a1, a2, b1, b2 in ops:
        if tag == "equal":
            continue
        if not any((i <= a1 <= j) if tag == "insert" else (a1 < j and a2 > i) for i, j in spans):
            extra.append({"from": text[a[a1][1]:a[a2 - 1][2]] if a2 > a1 else "", "to": output_span(output, b, b1, b2)})
    voice = [{"phrase": k, "outcome": "left alone" if re.search((r"(?<!\w)" if k[0].isalnum() else "") + re.escape(k) + (r"(?!\w)" if k[-1].isalnum() else ""), output) else "changed it"} for k in keep]
    return {"errors": errors, "fixed": sum(x["outcome"] == "fixed" for x in errors), "of": len(errors), "wrong_fixes": sum(x["outcome"] == "wrong fix" for x in errors),
            "missed": sum(x["outcome"] == "missed" for x in errors), "voice": voice, "voice_changed": sum(v["outcome"] == "changed it" for v in voice), "extra_changes": extra}


def output_span(output, b, s, e):
    return output[b[s][1]:b[e - 1][2]] if s is not None and e is not None and e > s else ""


def grammar_entries():
    std, thr, gec = load("grammar.standard.json"), load("grammar.thorough.json"), (load("grammar.gector.json") if (CACHE / "grammar.gector.json").exists() else {})
    entries = []
    for id_, text, keep, expected, note in GRAMMAR:
        e = {"id": id_, "section": "grammar", "input": text, "note": note, "voice_to_keep": keep,
             "expected": [{"wrong": w, "right": (r if isinstance(r, str) else r[0]), "alternatives": ([] if isinstance(r, str) else list(r[1:])), "kind": k} for w, r, k in expected], "outputs": {}}
        for tier, r in (("thorough", thr[id_]), ("standard", std[id_])):
            fixes = [x for x in r["suggestions"] if x["reason"] != RUNON]
            out = apply(text, fixes)
            e["outputs"][tier] = {"output": out, "output_with_runon_flags": apply(text, r["suggestions"]), "partial": r.get("partial"), "edits": edit_rows(text, r["suggestions"]),
                                  "score": score_system(text, out, keep, expected)}
        if id_ in gec:
            e["outputs"]["gector2024"] = {"output": gec[id_], "score": score_system(text, gec[id_], keep, expected)}
        e["auto_flags"] = grammar_flags(e)
        e.update(JUDGE.get(id_, {}))
        entries.append(e)
    return entries


def grammar_flags(e):
    """What the scoring found per system, for the reader: wrong fixes, misses, changed voice, extra changes, run-on flags."""
    flags = []
    names = {"thorough": "Thorough", "standard": "Standard", "gector2024": "GECToR-2024"}
    for tier, o in e["outputs"].items():
        sc = o["score"]
        flags += [f"{names[tier]}: {x['outcome']}: {x['wrong']!r} -> {x['got']!r} (wanted {x['right']!r})" for x in sc["errors"] if x["outcome"] != "fixed"]
        flags += [f"{names[tier]}: fixed but {x['note']}: {x['wrong']!r} -> {x['got']!r}" for x in sc["errors"] if x["outcome"] == "fixed" and x["note"]]
        flags += [f"{names[tier]}: changed voice: {v['phrase']!r}" for v in sc["voice"] if v["outcome"] == "changed it"]
        flags += [f"{names[tier]}: extra change {x['from']!r} -> {x['to']!r}" for x in sc["extra_changes"]]
        flags += [f"{names[tier]}: run-on flag at {x['from']!r}" for x in o.get("edits", []) if x["runon_flag"]]
    return flags


def rewrite_entries():
    entries = []
    for id_, text, note in REWRITE:
        if not (CACHE / f"rewrite.{id_}.force.json").exists():
            continue  # not run yet
        e = {"id": id_, "section": "rewrite", "input": text, "note": note, "outputs": {}}
        for mode, label in (("best4", "rewrite"), ("force", "rewrite_more")):
            r = load(f"rewrite.{id_}.{mode}.json")
            ok = all(not p for p in r["problems"])
            e["outputs"][label] = {"output": r["text"], "gate_accepted": ok, "problems": r["problems"], "tries": r["tries"], "changed_by_more": r.get("forced")}
        e["auto_flags"] = [f"{k}: gate refused: {sum(o['problems'], [])}" for k, o in e["outputs"].items() if not o["gate_accepted"]]
        e.update(JUDGE.get(id_, {}))
        entries.append(e)
    return entries


def dictation_entries():
    rows = {r["id"]: r for r in load("dictation.json")}
    entries = []
    for id_, heard, prev, before, layout_on, note in DICTATION:
        r = rows[id_]
        e = {"id": id_, "section": "dictation", "input": heard, "note": note, "email_layout": layout_on,
             "outputs": {"cleanup_b": {"output": r["result"]["text"], "cleaned_only": r["cleaned"], "cleaned_with_grammar": r["cleaned_grammar"], "notes": r["result"]["notes"], "undone": r["result"].get("undone")}}, "auto_flags": []}
        e.update(JUDGE.get(id_, {}))
        entries.append(e)
    return entries


def read_entries():
    return [{"id": i, "section": "read_aloud", "input": t, "note": n, "outputs": {}, "auto_flags": []} for i, t, n in READ_ALOUD]


def spans(text, edits, key):
    """Non-overlapping (start, end) of each edit in the `key` side's text (output side: shifted by the earlier edits)."""
    out, shift = [], 0
    for x in sorted(edits, key=lambda x: x["start"]):
        if key == "from":
            out.append((x["start"], x["end"]))
        else:
            out.append((x["start"] + shift, x["start"] + shift + len(x["to"])))
            shift += len(x["to"]) - (x["end"] - x["start"])
    return out


def mark(text, ranges, css):
    """text with the (start, end, class) ranges wrapped in <mark>; ranges sorted, not overlapping"""
    res, at = [], 0
    for a, b, c in sorted(ranges):
        if a < at:
            continue
        res.append(html.escape(text[at:a]))
        res.append(f'<mark class="{c}">{html.escape(text[a:b]) or "&nbsp;"}</mark>')
        at = b
    res.append(html.escape(text[at:]))
    return "".join(res).replace("\n", "<br>")


def keep_ranges(text, output, keep):
    return [(text.find(k), text.find(k) + len(k), "keep") for k in keep if k in text and k in output]


NAMES = {"thorough": "Nitpicky Thorough", "gector2024": "GECToR-2024", "standard": "Nitpicky Standard"}


def diff_ranges(text, output, css="fix"):
    """Where `output` differs from `text`, as ranges in `output` (word-level), for a system that gives no edit spans."""
    import difflib
    a, b = toks(text), toks(output)
    out = []
    for tag, a1, a2, b1, b2 in difflib.SequenceMatcher(None, [x[0] for x in a], [x[0] for x in b], autojunk=False).get_opcodes():
        if tag in ("replace", "insert"):
            out.append((b[b1][1], b[b2 - 1][2], css))
    return out


def score_data(e):
    if e["section"] != "grammar" or "gector2024" not in e["outputs"]:
        return ""
    o = e["outputs"]
    return f' data-of="{o["thorough"]["score"]["of"]}" data-nit="{o["thorough"]["score"]["fixed"]}" data-gec="{o["gector2024"]["score"]["fixed"]}"'


def render(e):
    sec, flags = e["section"], e.get("auto_flags", [])
    issue = e.get("issue")
    head = f'<h3>{e["id"]} <span class="note">{html.escape(e["note"])}</span>{" <span class=issue>engine issue</span>" if issue else ""}</h3>'
    body = ""
    if sec == "grammar":
        body += f'<div class="inp"><b>You write</b><p>{mark(e["input"], keep_ranges(e["input"], e["outputs"]["thorough"]["output"], e["voice_to_keep"]), "keep")}</p></div>'
        body += "<p class=want>Intended fixes: " + "; ".join(f'{html.escape(x["wrong"])} &rarr; {html.escape(x["right"])}' for x in e["expected"]) + "</p>" if e["expected"] else "<p class=want>No mistakes: nothing should change.</p>"
        for tier, o in e["outputs"].items():
            name = NAMES[tier]
            sc = o["score"]
            if tier == "thorough" or tier == "gector2024":
                pass
            if "edits" in o:
                fixes = [x for x in o["edits"] if not x["runon_flag"]]
                rng = [(a, b, "fix") for a, b in spans(e["input"], fixes, "to")]
                flagged = [x for x in o["edits"] if x["runon_flag"]]
            else:
                rng, flagged = diff_ranges(e["input"], o["output"]), []
            tags = "".join(f'<span class="tag {x["outcome"].replace(" ", "-")}">{x["outcome"]}{" (" + html.escape(x["note"]) + ")" if x["note"] else ""}: {html.escape(x["wrong"])} &rarr; {html.escape(x["got"])}</span>' for x in sc["errors"])
            tags += "".join(f'<span class="tag {"voice-kept" if v["outcome"] == "left alone" else "voice-lost"}">{v["outcome"]}: {html.escape(v["phrase"])}</span>' for v in sc["voice"])
            tags += "".join(f'<span class="tag extra">changed too: {html.escape(x["from"])} &rarr; {html.escape(x["to"])}</span>' for x in sc["extra_changes"])
            first = tier in ("thorough", "gector2024")
            body += f'<div class="out {tier}{"" if first else " small"}"><b>{name}</b> <span class="score">{sc["fixed"]} of {sc["of"]} fixed</span><p>{mark(o["output"], rng, "fix")}</p><div class="tags">{tags}</div>'
            if flagged:
                body += "<p class=runon>Run-on flags (shown, not applied): " + ", ".join(f'after &ldquo;{html.escape(x["from"])}&rdquo;' for x in flagged) + "</p>"
            body += "</div>"
    elif sec == "rewrite":
        body += f'<div class="inp"><b>You write</b><p>{html.escape(e["input"])}</p></div>'
        for label, o in e["outputs"].items():
            body += f'<div class="out"><b>{label.replace("_", " ").title()}</b> <span class="{"ok" if o["gate_accepted"] else "bad"}">{"gate accepted" if o["gate_accepted"] else "gate refused: " + html.escape(" ".join(sum(o["problems"], [])))}</span><p>{html.escape(o["output"])}</p></div>'
    elif sec == "dictation":
        o = e["outputs"]["cleanup_b"]
        body += f'<div class="inp"><b>Heard</b><p>{html.escape(e["input"])}</p></div><div class="out"><b>Clean-up B{" + email layout" if e["email_layout"] else ""}</b><p>{html.escape(o["output"]).replace(chr(10), "<br>")}</p>'
        if o["cleaned_with_grammar"] != o["cleaned_only"]:
            body += f'<p class=runon>Grammar model changed it too: {html.escape(o["cleaned_with_grammar"])}</p>'
        body += "</div>"
    else:
        body += f'<div class="inp"><p>{html.escape(e["input"]).replace(chr(10), "<br>")}</p></div>'
    if e.get("comment"):
        body += f'<p class="comment">{html.escape(e["comment"])}</p>'
    if issue:
        body += f'<p class="issuetext">Engine issue: {html.escape(issue)}</p>'
    if flags and sec in ("grammar", "rewrite"):
        body += "<details><summary>automatic checks (" + str(len(flags)) + ")</summary><ul>" + "".join(f"<li>{html.escape(f)}</li>" for f in flags) + "</ul></details>"
    data = score_data(e)
    return f'<section class="ex" id="{e["id"]}"{data}><label class="pick"><input type="checkbox" value="{e["id"]}"> pick</label>{head}{body}</section>'


PAGE = """<!doctype html><meta charset="utf-8"><title>Website example candidates</title>
<style>
@font-face{font-family:"Atkinson Hyperlegible Next";src:url("../../extension/public/fonts/atkinson-hyperlegible-next-latin.woff2") format("woff2");font-weight:200 800}
body{margin:0;background:#fbf7ee;color:#1d1b16;font:17px/1.5 "Atkinson Hyperlegible Next",system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:24px 20px 120px}
h1{font-size:28px} h2{margin-top:44px;border-bottom:2px solid #1d1b16;padding-bottom:4px} h3{margin:0 0 8px;font-size:16px}
.note{font-weight:400;color:#6b6558} .issue{background:#b3261e;color:#fff;border-radius:4px;padding:1px 7px;font-size:13px;margin-left:6px}
.ex{background:#fffdf8;border:1px solid #d9d2c0;border-radius:8px;padding:14px 16px;margin:16px 0;position:relative}
.pick{position:absolute;top:12px;right:14px;font-size:14px} .pick input{width:20px;height:20px;vertical-align:middle}
.inp,.out{margin:8px 0} .inp p,.out p{margin:2px 0 4px} b{font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:#6b6558}
.out{border-left:4px solid #2f7a4a;padding-left:12px} ul{margin:2px 0;padding-left:20px;font-size:14px;color:#4a463c} li i{color:#8a8374}
mark{border-radius:3px;padding:0 2px} mark.fix{background:#bfe3c9} mark.keep{background:#f5e3a3}
.runon{font-size:14px;color:#6b6558} .ok{color:#1f6b3b;font-size:14px} .bad{color:#b3261e;font-size:14px}
.comment{font-size:14px;color:#4a463c;margin:6px 0;background:#f5e3a3;padding:4px 8px;border-radius:4px} .issuetext{color:#b3261e;font-size:14px;margin:6px 0} details{font-size:13px;color:#6b6558}
#bar{position:fixed;left:0;right:0;bottom:0;background:#1d1b16;color:#fbf7ee;padding:10px 20px;display:flex;gap:14px;align-items:center}
#bar button{font:inherit;padding:6px 14px;border-radius:6px;border:0;background:#f5e3a3;color:#1d1b16;cursor:pointer}
.legend mark{margin-right:8px} .want{font-size:14px;color:#6b6558;margin:2px 0 6px} .small{font-size:15px;opacity:.85} .score{font-weight:700;font-size:14px;margin-left:6px}
.tags{display:flex;flex-wrap:wrap;gap:4px;margin:4px 0} .tag{font-size:12.5px;border-radius:10px;padding:1px 8px;background:#eee8d8}
.tag.fixed{background:#bfe3c9} .tag.wrong-fix{background:#f2b8b2} .tag.missed{background:#f6d9a8} .tag.voice-kept{background:#f5e3a3} .tag.voice-lost{background:#f2b8b2} .tag.extra{background:#e6dfcc}
.out.gector2024{border-left-color:#6b6558} .same{border-left-color:#d9d2c0;font-size:14px;color:#6b6558}
</style>
<main><h1>Website example candidates</h1>
<p class="legend"><mark class="fix">green</mark> fixed by the engine &nbsp; <mark class="keep">butter</mark> voice left as written (input side) &nbsp; <span class="issue">engine issue</span> a wrong, unnecessary or missed change, shown anyway.
Grammar: the release CLI on the app's Standard and Thorough folders, default settings (US spelling, run-on flags on: shown, not applied). Rewrite: RS2b through the app's own decoding, gate and banlist. The app has no Shorter, Simpler or More formal option, only Rewrite and Rewrite more.</p>
%BODY%
</main>
<div id="bar"><span id="n">0 picked</span><span id="sc"></span><button id="copy">Copy my picks</button></div>
<script>
const boxes=[...document.querySelectorAll('.pick input')],n=document.getElementById('n');
const picks=()=>boxes.filter(b=>b.checked).map(b=>b.value);
const upd=()=>{n.textContent=picks().length+' picked';let t=0,a=0,g=0;boxes.filter(b=>b.checked).forEach(b=>{const d=b.closest('.ex').dataset;if(d.of){t+=+d.of;a+=+d.nit;g+=+d.gec}});document.getElementById('sc').textContent=t?`grammar picks: Nitpicky Thorough fixed ${a} of ${t}, GECToR-2024 ${g} of ${t}`:''};
boxes.forEach(b=>b.addEventListener('change',upd));
document.getElementById('copy').onclick=async()=>{const t=JSON.stringify(picks());try{await navigator.clipboard.writeText(t)}catch(e){prompt('Copy:',t)};upd();n.textContent+=', copied'};
</script>"""


def build():
    entries = grammar_entries() + rewrite_entries() + dictation_entries() + read_entries()
    (OUT / "candidates.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False), encoding="utf-8")
    titles = {"grammar": "Grammar", "rewrite": "Rewrite (RS2b)", "dictation": "Dictation", "read_aloud": "Read aloud"}
    g = [e for e in entries if e["section"] == "grammar" and "gector2024" in e["outputs"]]
    tot = {t: (sum(e["outputs"][t]["score"]["fixed"] for e in g), sum(e["outputs"][t]["score"]["of"] for e in g), sum(e["outputs"][t]["score"]["wrong_fixes"] for e in g)) for t in ("thorough", "gector2024", "standard")}
    body = "<p><b>All %d grammar candidates:</b> " % len(g) + "; ".join(f"{NAMES[t]} fixed {a} of {n}, {w} wrong fixes" for t, (a, n, w) in tot.items()) + ". Per error, the intended fixes are my own list (candidates.json, <code>expected</code>); GECToR writing out a contraction counts as fixed, with a note.</p>"
    for sec, title in titles.items():
        body += f"<h2>{title}</h2>" + "".join(render(e) for e in entries if e["section"] == sec)
    (OUT / "pick.html").write_text(PAGE.replace("%BODY%", body), encoding="utf-8")
    print({s: sum(e["section"] == s for e in entries) for s in titles}, "->", OUT / "pick.html")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"grammar": grammar, "rewrite": lambda: rewrite(sys.argv[2]), "dictation": dictation, "gector": gector, "build": build}[cmd]()
