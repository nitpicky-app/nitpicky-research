"""Writes extension/public/word-list.json: the synonyms, opposites and word forms both apps' word cards use, word-labels.json (the names of
the meanings, apart so that each file stays under the 5 MB Firefox's add-on store reads) and NOTICE-WordNet.txt beside them.
Run it again when an input changes:  python -I scripts/build_word_list.py
Inputs (none in git): Open English WordNet 2026's JSON and licence files under data/wordnet/ (DATA_LICENSES.md), and the Standard model's
word counts (spelling.json) and verb forms (verb-form-vocab.txt)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORDNET = ROOT / "data" / "wordnet" / "oewn-2026" / "src" / "yaml"  # JSON, despite the folder's name
LICENSES = ROOT / "data" / "wordnet" / "license"
STANDARD = ROOT / "data" / "release-2026-12-28" / "app" / "standard"
OUT = ROOT / "extension" / "public"

PARTS = {"n": "noun", "v": "verb", "a": "adjective", "s": "adjective", "r": "adverb"}
TAGS = ["VBZ", "VBD", "VBN", "VBG"]
OFFERED = 25        # how often a word must appear in the counts to be offered from WordNet
COMMON = 200        # and to be taken as common: Wiktionary's own words and plurals (lower, and "informations" is offered)
FORM = 10           # and a made-up regular form to be taken as one people write ("halts" is rarer than "halt")
GROUPS, MOST = 8, 6  # meanings kept per part of speech; words kept per meaning
# The counts come from C4, web text that drops whole pages over words like these: their counts say nothing about how common they are.
SCRUBBED = """anal anus arse arses ass asses asshole assholes bastard bastards bitch bitches bitchy bollocks boob boobs bullshit butt butts
clitoris cock cocks cum cunt cunts dick dicks dickhead dildo erotic erotica fag faggot fuck fucked fucker fucking fucks horny jizz
masturbate masturbation motherfucker negro nigger nipple nude nudes nudity orgasm orgasms penis porn porno pornography prick pussy rape
raped rapes raping rapist semen sex sexy shit shits shitting shitty slut sluts sperm suck sucked sucking sucks tit tits twat vagina
vibrator wank whore whores""".split()
# The verbs the model's form list lacks whose forms aren't regular.
IRREGULAR = {
    "be": ["is", "was|were", "been", "being"], "bear": ["bears", "bore", "borne", "bearing"], "bind": ["binds", "bound", "bound", "binding"],
    "do": ["does", "did", "done", "doing"], "have": ["has", "had", "had", "having"], "lay": ["lays", "laid", "laid", "laying"],
    "spring": ["springs", "sprang|sprung", "sprung", "springing"],
}


def plural_of(word):
    if re.search(r"[^aeiou]y$", word):
        return word[:-1] + "ies"
    return word + ("es" if re.search(r"(s|x|z|ch|sh)$", word) else "s")


def regular_forms(lemma, counts):
    """The regular forms people write, for a verb the model's list lacks: "halt" gives halts, halted, halted, halting."""
    consonant_y = re.search(r"[^aeiou]y$", lemma)

    def ended(suffix):
        if re.fullmatch(r"[^aeiou]*[aeiou][^aeiouwxy]", lemma):
            return [lemma + lemma[-1] + suffix]  # only "gapped": "gaped" is the past of "gape"
        if re.search(r"[^aeiou][aeiou][^aeiouwxy]$", lemma):
            return [lemma + suffix, lemma + lemma[-1] + suffix]  # "opened", "embedded": whichever people write
        return [lemma + suffix]

    third = lemma[:-1] + "ies" if consonant_y else lemma + ("es" if re.search(r"(s|x|z|ch|sh|o)$", lemma) else "s")
    past = [lemma + "d"] if lemma.endswith("e") else [lemma[:-1] + "ied"] if consonant_y else ended("ed")
    if lemma.endswith("ie"):
        going = [lemma[:-2] + "ying"]
    elif lemma.endswith("e") and not re.search(r"(ee|oe|ye)$", lemma):
        going = [lemma[:-1] + "ing"]
    else:
        going = ended("ing")

    def written(forms):
        best = max(forms, key=lambda f: counts.get(f, 0))
        return best if counts.get(best, 0) >= FORM else ""

    return [written([third]), written(past), written(past), written(going)]


def label(definition):
    """A meaning's name on the card: its definition without the brackets, cut to one clause."""
    text, found = definition, 1
    while found:  # inner brackets first
        text, found = re.subn(r"\s*\([^()]*\)", "", text)
    text = text.split(";")[0].replace("(", "").replace(")", "").strip()
    return text if len(text) <= 70 else text[:70].rsplit(" ", 1)[0].rstrip(",:") + "\u2026"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    entries, synsets = {}, {}
    for path in sorted(WORDNET.glob("*.json")):
        kind = path.name.split("-")[0].split(".")[0]
        if kind == "entries":
            entries.update(read(path))
        elif kind in ("noun", "verb", "adj", "adv"):
            synsets.update(read(path))
    counts = read(STANDARD / "spelling.json")["counts"]
    counts.update({w: max(counts.get(w, 0), COMMON) for w in SCRUBBED})
    lemma_of = {s["id"]: lemma for lemma, parts in entries.items() for v in parts.values() for s in v.get("sense", [])}

    split = lambda w: re.split(r"[ -]", w)
    usable = lambda w: w == w.lower() and all(counts.get(p, 0) >= OFFERED for p in split(w))

    # One group per meaning, so that a word for one meaning is never offered as if it fitted them all.
    words, labels = {}, {"": 0}
    for lemma, parts in entries.items():
        if not (lemma.isalpha() and lemma.islower()):
            continue
        senses = {}
        for pos, value in parts.items():
            senses[PARTS.get(pos[0])] = senses.get(PARTS.get(pos[0]), 0) + len(value.get("sense", []))
        row, seen = {}, {}
        for pos, value in parts.items():
            part = PARTS.get(pos[0])
            if not part:
                continue
            had_syn, had_ant = seen.setdefault(part, ({lemma}, {lemma}))
            for sense in value.get("sense", []):
                if len(row.get(part, [])) >= GROUPS:
                    break
                synset = synsets[sense["synset"]]
                similar = synset.get("similar", []) if part == "adjective" else []
                own = [w for sid in [sense["synset"], *similar] for w in synsets[sid]["members"] if w != lemma]
                # A noun meaning with no other word for it gets the broader one ("way" for a passage), marked as more general. Verbs
                # don't: the broader verb rarely fits the sentence ("know" for "like").
                general = not own and part == "noun"
                if general:
                    own = [w for sid in synset.get("hypernym", []) for w in synsets[sid]["members"]]
                against = [lemma_of[a] for a in sense.get("antonym", []) if a in lemma_of]
                syn, ant = ([w for w in dict.fromkeys(found) if w not in had and usable(w)][:MOST] for found, had in ((own, had_syn), (against, had_ant)))
                had_syn.update(syn)
                had_ant.update(ant)
                if syn or ant:
                    alone = senses[part] == 1 and not general  # a word with one meaning needs no name for it
                    name = labels.setdefault("" if alone else label(synset["definition"][0]), len(labels))
                    row.setdefault(part, []).append([name, syn, ant] + ([1] if general and syn else []))
        if row:
            words[lemma] = row

    offered = lambda part: {w for row in words.values() for group in row.get(part, []) for w in group[1] + group[2]}
    verbs_wanted = {w for w, row in words.items() if "verb" in row} | {split(w)[0] for w in offered("verb")}
    forms = {}
    for line in (STANDARD / "verb-form-vocab.txt").read_text(encoding="utf-8").splitlines():
        pair, _, tags = line.partition(":")
        source, _, target = tags.partition("_")
        lemma, _, form = pair.partition("_")
        # The list wrongly gives some "-er" verbs another verb's forms ("halter" has "halted").
        borrowed = lemma.endswith("er") and form in (lemma[:-2] + "ed", lemma[:-2] + "ing", lemma[:-2] + "s")
        if source == "VB" and target in TAGS and lemma in verbs_wanted and not borrowed:
            slot = forms.setdefault(lemma, [[], [], [], []])[TAGS.index(target)]
            if form not in slot:
                slot.append(form)
    # A made-up form that is another verb's ("ad" + "ded", "fee" + "d") is left out.
    taken = {f for slots in forms.values() for slot in slots for f in slot} | {w for w, parts in entries.items() if any(p[0] == "v" for p in parts)}
    for lemma in verbs_wanted - forms.keys():
        made = ["" if f in taken else f for f in regular_forms(lemma, counts)] if len(lemma) > 2 and lemma.isalpha() else []
        if any(made):
            forms[lemma] = [[form] if form else [] for form in made]
    forms.update({lemma: [[slot] for slot in slots] for lemma, slots in IRREGULAR.items()})
    verb = {lemma: ["|".join(slot) for slot in slots] for lemma, slots in sorted(forms.items())}

    nouns_wanted = {w for w, row in words.items() if "noun" in row} | {split(w)[-1] for w in offered("noun")}
    plural, graded = {}, set()
    for lemma, parts in sorted(entries.items()):
        for pos, value in parts.items():
            made = value.get("form") or []
            if made and pos[0] == "n" and lemma in nouns_wanted:
                odd = next((f for f in made if counts.get(f, 0) >= COMMON), made[0])
                usual = counts.get(plural_of(lemma), 0)
                # WordNet's rare plural ("camerae", "brethren") must not push out the one people write.
                if not (usual >= COMMON and (odd == lemma or counts.get(odd, 0) < usual)):
                    plural[lemma] = odd
            elif made and pos[0] in "as" and lemma.islower():
                graded.update(made)

    table = {
        "words": dict(sorted(words.items())), "verb": verb, "plural": plural, "graded": sorted(graded),
        "common": " ".join(sorted(w for w, n in counts.items() if n >= COMMON and re.fullmatch(r"[a-z']+", w))),
    }
    out = OUT / "word-list.json"
    for path, value in ((out, table), (OUT / "word-labels.json", list(labels))):
        path.write_text(json.dumps(value, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    licence = (LICENSES / "LICENSE.md").read_text(encoding="utf-8").split("\nCreative Commons Attribution 4.0 International\n\n=")[0]
    princeton = re.sub(r"(?m)^ *\d+ ?", "", (LICENSES / "WNDB_License.txt").read_text(encoding="utf-8"))  # the file numbers its own lines
    notice = ("word-list.json and word-labels.json are made from Open English WordNet 2026 (https://github.com/globalwordnet/english-wordnet),\n"
              "modified: only synonyms, opposites, shortened definitions and irregular forms of common words are kept, in another layout.\n\n" + licence.strip() + "\n\n" + princeton.strip() + "\n")
    (OUT / "NOTICE-WordNet.txt").write_text(notice, encoding="utf-8", newline="\n")
    print(f"{len(words)} words, {len(verb)} verbs, {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
