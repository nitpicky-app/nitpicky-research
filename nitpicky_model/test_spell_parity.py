"""The extension's spelling layer (extension/public/spell.js) must choose the same edits as
nitpicky_eval.easy_merge.spelling_edits, with sentence counts, with a document's counts, and with the repeated-typo guard, with
spell.FLAGS pinned to spell.PORTED (the noisy channel, context ranking, the code/chat and quoted skips).

Context ranking reads the main tagger's label probabilities at the word. Every side gets the same ones: Python computes them once
(spell.label_probs, the context model) and the JS and Rust rank from that copy, so float noise between model runtimes can't move a
margin-0 choice here (test_correct_parity covers the engines' own passes).

Four arms. sp0 is the pinned one above (data/onnx/browser2-heads/spelling.json, no sp / bf keys). sp1 and sp_browser
run data/onnx/se2-heads/spelling.json (the `sp`, `sp_browser`, `sp_common`, `sp_foreign_min` and `bf` keys: spell.SP1 / spell.SP_BROWSER and
BF1's keep_rerank) with the desktop's (`desk`) or the extension's (`browser`) set: the SP filter on sure fixes (spell.sp_leave / sp_same),
the message-level foreign check, and BF1's rerank, which asks the main tagger for the keep probability of the top 8 candidates in place.
Those probabilities are Python's (every keep_prob call spelling_edits makes is recorded and handed to both sides as a table), so the
engines' own rerank arithmetic is what is compared; a side that asks for a sentence Python didn't is an error. test_correct_parity covers
the engines' own tagger passes and the named rows.

Speed: each side times spell.candidates on 300 Wikipedia misspellings and on an 81-letter keysmash (flags on); the JS also in
headless Chrome (extension/tests/run-page-tests.mjs).

uv run --no-sync python -m nitpicky_model.test_spell_parity [--rust]

--rust checks the native engine (desktop/engine-cli, built by nitpicky_model.rust_engine) instead of the JavaScript.
NITPICKY_DATA_ROOT=<a checkout with data/>: read the data there (data/ is git-ignored, so a git worktree has none); the code under
test still comes from this checkout.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from nitpicky_eval.easy_merge import document, spelling_edits
from nitpicky_model import rust_engine
from nitpicky_model.test_everyday import FIX, KEEP

EXTENSION = Path("extension/public").resolve()
DATA = Path("data/onnx/browser2-heads/spelling.json")
SE2_DATA = Path("data/onnx/se2-heads/spelling.json")
DOCS = [
    *([s] for s in (*FIX, *KEEP)),  # everyday slips, and sentences that only look like them
    ["I like excercise a lot.", "My excercise is long.", "We ate at Puerquitour today.", "Puerquitour is great."],
    ["Excercise is good.", "I like excercise.", "I recieved the leter yesterday."],
    ["I do excercise and more excercise.", "Thats the plan, becuase I said so."],
    # Typos from real use, a quoted mention, inline code, chat abbreviations, drawn-out words, rare words
    ["I literaly dotn know why.", "It doesn't cach mistakes like that.", 'Nor does it catch "cach" or `fetchh` in code.',
     "idk smh hmu, yasss sooo good.", "The dresssing was acccused of nothing.", "The wind did wail apace, as it doth.",
     "We dont want our modle to be strong in benchmrks only.", "teh cat sat on teh mat, i think."],
    # names the dictionary has only capitalized, chat slang, foreign words
    ["imma go home now", "my son jaxon is five", "srsly tho, that was wild", "love you fam", "can you send me smth",
     "pero no se que hacer", "das ist so schoen hier", "omw, ppl are waiting", "bruh that was lowkey funny"],
    # The second reading: short words, first words and (the light arm) dictionary words, against their look-alikes; names and lowercase style stay
    ["Helo there! How you dong lad?", "Hw are you doing today?", "I ahve a question fo you.", "Thsi is teh best cofee ever.", "Can yuo send me teh file?", "i dont konw waht to do"],
    ["Thay went to teh shop.", "Im goin home, ma.", "I ma here now.", "My freind Alls lives in Hw.", "We stayed at teh hotle fro three days.", "She is form Spain.", "Ot is raining."],
    # long words: two-letter edits are skipped above LONG_WORD letters, so a keysmash can't stall the engine
    [("asdfghjklqwertyuiopzxcvbnm" * 4)[:81] + " lol.", "That was counterrevolutionaires, innternationalizationss."],
    # Coinages keep their affix, a new first letter or 3+ changes needs a clear win
    # Terms and abbreviations are left by every fix (common web words, no vowels), a listed misspelling is not
    ["I love gow so much.", "That vid is rlly cool.", "Check my pfp lol, becuase thats the plan.", "My ttrpgs are acurate."],
    # BF1 keep_rerank: the tagger's reading of the sentence picks among the top candidates ("motives denigy the": deny, not density)
    ["Only people with ideological motives denigy the existence of the Berber language.", "She has a buld of bricks and the weigth of it.",
     "Wich libary do you use, definately the new one?", "We will begining the proces tomorow."],
    # SP "listed_caps": a Capitalized listed misspelling is fixed, also when the text writes it Capitalized twice; names are not
    ["Nowdays I trust no one.", "My note says Nowdays is a typo.", "Excercise is good.", "We met Alessandro at Puerquitour, then Puerquitour again."],
    # SP "real", "starts", "used", "listed": how a word is used in 200M web sentences, against how often it would turn up as a slip
    ["I woud like somthing to eat, of couse.", "Accordng to him it works.", "It broke. Unforunately we lost it.", "(Fisrt, a word.) \"Intead of that.\" Anothe one, Anothe two.",
     "Whats the plan?", "Anthropic made it.", "Gradle builds it.", "Thue is a town.", "The submachine gun got three upvotes.", "We went to a highschool dance in a storebought dress.",
     "He layed it down in the new millenium for fourty days.", "Millenium is a big word.", "It is a hinderance and an inbetween thing.", "My dewormer and bloodworm order.", "Conda and commonjs are tools, buildozer too."],
    # After a title, an initial or an abbreviation comes a name
    ["Dr. Failey is professional.", "I saw Dr. Failey and Mrs. Accordng today.", "It was J. Accordng, of the U.S. Accordng.", "(Rev.) Accordng came, etc. Accordng left.", "No. Accordng to him it works.",
     "Well... Accordng to him it works.", "He has a Ph.D. Accordng to him.", "Plan ahead! Accordng to him.", "See file_a. Accordng to him.", "Ask \u00e9. Accordng said.", "Mr. Holliday called W. J. Northen, vs. Thats and etc. definately."],
    ["I'll track who unfollowed me today", "it might be time for me to koncede", "How can I watch the aprodites chamber cutscene?",
     "we reroll the dice", "the team works dedicatedly on it", "I recommand this one", "I love xans and oxy", "it uses a websocket here"],
]
# PF1's merge-level helpers, held to spell.foreign, spell.keeps_affix and easy_merge.no_new_end
PF = {"spLeave": ["gow", "vid", "Gow", "rlly", "pfp", "ttrpgs", "becuase", "acurate", "the", "RLLY", "gö", "teh", "xyz", "wail"],
      "spSame": [["thats", "That's"], ["infront", "in front"], ["gow", "grow"], ["Gow", "gow"], ["dont", "don't"], ["teh", "the"],
                 ["dont", "doesn't"], ["informations", "information is"], ["childrens", "children"], ["mins", "minutes"], ["gows", "grow"], ["thats", "that"], ["someones", "someone"],
                 ["feedbacks", "feedback"]],
      "foreign": ["Flamengo fez 21 faltas jogando contra o Boavista, quase o dobro do adversario.", "I dont drink but thats a funny remark",
                  "Em sap molt greu pero avui ja no ho puc fer millor.", "@a @b see https://x.co/abc for the fix", "Was im Winter oefter mal wandern sollte",
                  "Ara toca dinar! Gràcies a tots i totes!", "pero no se que hacer",
                  "Me declaro mestiza", "no se que hacer hoy", "Hola amigo, como estas hoy?", "gracias por todo mi hermano", "esta noche vamos a comer pizza con la familia",
                  "la persona mas importante es mi madre", "que pena, no me gusta nada", "muchas gracias for the help", "vamos a la playa this weekend",
                  "te quiero mucho mi amor", "Flamengo fez 21 faltas jogando contra o Boavista, quase o dobro do adversario.", "eu gosto muito de musica",
                  "bom dia, tudo bem com voce?", "on va au cinema ce soir", "je ne sais pas quoi faire", "merci beaucoup pour le cadeau", "bonjour tout le monde",
                  "c'est la vie mon ami", "ich habe heute keine zeit", "das ist gut, danke", "wir gehen morgen in die stadt", "guten morgen, wie geht es dir",
                  "mein bruder ist im garten", "ik ga morgen naar de markt", "dank je wel voor alles", "het weer is mooi vandaag", "domani andiamo al mare",
                  "la mia famiglia e molto grande", "grazie mille per la cena", "come stai oggi, tutto bene?", "yaar kya scene hai today", "kal milte hai office me",
                  "bhai party kab hai", "mujhe nahi pata what to do", "jag vet inte vad jag ska", "tack for maten den var god", "selamat pagi semua", "apa kabar kawan lama",
                  "kumusta ka na kaibigan", "salam alaikum brother kif halak", "inshallah bukra we go", "nie wiem co robic dzisiaj", "dziekuje bardzo za pomoc",
                  "arigato gozaimasu for the gift", "ohayo minna how are you", "we ate tacos al pastor con salsa verde", "he said mi casa es su casa",
                  "la vida loca is a great song", "schadenfreude ist eine schone sache", "ordem e progresso no brasil", "we gaan morgen naar huis",
                  "de kinderen spelen buiten in de tuin", "to jest moja ulica", "she is my hermana, muy simpatica", "he told me ni hao ma",
                  "my abuela makes the best tamales and mole poblano", "the chai at my dadi's house, bahut accha", "we had bandeja paisa and arepas con queso",
                  "you are so kawaii desu ne", "hey waht time does the store close", "i cnat find my keys anywere", "Im runing late, be their in ten",
                  "did you se the game last nihgt?", "my phoen died sorry", "Can we rescedule for tommorow?", "she sad she would be here by now",
                  "what are yuo dong this weekend?", "the wether is realy nice today", "I hvae a doctors appointment at three.", "We shoud order pizza tonigt.",
                  "let me knwo when you get home", "i tihnk we took a wrong trun", "Its to cold to go out side.", "Do you wnat to watch a moive?", "he didnt anser my cal",
                  "Your the best, thank you som uch!", "where did you prak the car", "I ned to finsh this by friday", "Teh meeting was moved to next weak.",
                  "Please snd me the adress.", "im so hungrey right now", "We are gong to the beech tomorrow.", "He runed all the way home.",
                  "can you pik up some bred on the way", "I forgott my passwrod again.", "Thnak you for you help yesterday.", "what hapened to your cra?",
                  "The food was deliciuos but the servise was slow.", "i havent herd from him since monday", "Good mroning, how did you sleap?", "is this teh right plcae?",
                  "She is bettr then me at chess.", "i cant beleive its allready december", "we ned mroe milk", "Could yuo turn donw the music?",
                  "The trian leaves at sevne.", "i boght you a presnet", "Have a good wekend!", "I am looking foward to meeting you."],
      "affix": [["unfollowed", "followed"], ["reroll", "enroll"], ["dedicatedly", "dedicated"], ["recommand", "recommend"], ["untill", "until"],
                ["finially", "finally"], ["stay", "say"], ["unfollowed", "un followed"], ["Unfollowed", "Followed"]],
      "ends": [["i love the new version", "i love the new version."], ["do u have a cat", "do u have a cat?"],
               ["they never come back 😔", "they never come back. 😔"], ['He said "hi"', 'He said "hi."'], ["the end", "the end ."],
               ["I'm home please call me", "I'm home. Please call me."], ["when I open it.", "when I open it?"], ["How are you,", "How are you?"],
               ["today..", "today."], ["at 5", "at 5."], ["wow (really)", "wow (really)."], ["café", "café."]],
      # the meaning guard plan (g10): the same after a stop, where a sentence (not a label or list item) keeps its new end mark
      "endsAfterStop": [["Could someone take a look this week please", "Could someone take a look this week please."], ["ok see you", "ok see you."],
                        ["- bring the charger and all the cables too", "- bring the charger and all the cables too."], ["i love the new version", "i love the new version."],
                        ["I'm home please call me when you land tonight", "I'm home. Please call me when you land tonight."],
                        ["Could someone take a look this week please", "Could someone take a look this week please"],
                        ["Let me know if you need anything else Thank You 🙂", "Let me know if you need anything else Thank You 🙂"],
                        ["We should look at it again next week", "We should look at it again next week"]]}
KEYSMASH = DOCS[-1][0].split()[0]
SCRIPT = """
const fs = require("fs");
require(process.argv[2] + "/rules.js");
require(process.argv[2] + "/spell.js");
require(process.argv[2] + "/rules-new.js");
require(process.argv[2] + "/grammar-engine.js");
const S = globalThis.NitpickySpell, G = globalThis.NitpickyGrammar;
globalThis.NITPICKY_TIER = process.argv[6] || undefined;
S.load(JSON.parse(fs.readFileSync(process.argv[3], "utf8")));
const input = JSON.parse(fs.readFileSync(process.argv[5], "utf8"));
S.setRereadKnown(!!input.known);
// BF1's keep probabilities: Python's, by (candidate sentence, word start); asking for one Python didn't is an error
const table = new Map(input.keep.map(([s, k, p]) => [s + "|" + k, p]));
const keep = S.bf().keep_rerank ? (sentences, start) => sentences.map((s) => {
  const p = table.get(s + "|" + start);
  if (p === undefined) throw new Error("asked for a keep probability Python didn't: " + JSON.stringify([s, start]));
  return p;
}) : null;
const contextOf = (s) => { const l = input.labels[s]; return S.contextFor(l.words, l.first.map((w) => w && new Map(w)), input.label2id); };
const out = [], viaEngine = [];
let t0 = performance.now(); S.candidates(input.keysmash); const keysmashMs = performance.now() - t0;
const wordMs = input.words.map((w) => { const t = performance.now(); S.candidates(w); return performance.now() - t; });
for (const sents of input.docs) {
  const doc = S.documentOf(sents.join(" "));
  for (const s of sents) for (const [d, guard] of [[null, false], [doc, false], [doc, true]]) out.push(S.edits(s, [], d, guard, contextOf(s), keep));
  // the extension's path: llm-engine.js sends each sentence's repeated words, grammar-engine.js rebuilds them with docOf
  for (const s of sents) {
    const sent = [...new Set([...s.matchAll(/[\\p{L}\\p{M}]+(?:'[\\p{L}\\p{M}]+)?/gu)].map((m) => m[0].toLowerCase()))];
    const repeated = sent.filter((w) => doc.counts.get(w) > 1).map((w) => [w, doc.capitalized.has(w)]);
    viaEngine.push(S.edits(s, [], G.docOf(s, repeated), true, contextOf(s), keep));
  }
}
const pf = { foreign: input.pf.foreign.map((s) => S.foreign(s)), affix: input.pf.affix.map(([a, b]) => S.keepsAffix(a, b)),
             ends: input.pf.ends.map(([a, b]) => G.noNewEnd(a, b)), endsAfterStop: input.pf.endsAfterStop.map(([a, b]) => G.noNewEnd(a, b, true)),
             spLeave: input.pf.spLeave.map((w) => S.spLeave(w)), spSame: input.pf.spSame.map(([a, b]) => S.spSame(a, b)),
             foreignText: input.pf.foreign.map((s) => S.foreign(s, S.spForeignMin())) };
fs.writeFileSync(process.argv[4], JSON.stringify({ out, viaEngine, keysmashMs, wordMs, pf }));
"""
PAGE = """<!doctype html><meta charset="utf-8"><title>spell speed</title><pre id="results"></pre>
<script>globalThis.chrome = { runtime: { getURL: (p) => p } };</script><script src="rules.js"></script><script src="spell.js"></script>
<script type="module">
const out = document.getElementById("results");
try {
  const S = globalThis.NitpickySpell;
  S.load(await (await fetch("spelling.json")).json());
  const input = await (await fetch("input.json")).json();
  let t0 = performance.now(); S.candidates(input.keysmash); const keysmashMs = performance.now() - t0;
  for (const w of input.words.slice(0, 20)) S.candidates(w);  // warm-up
  const wordMs = input.words.map((w) => { const t = performance.now(); S.candidates(w); return performance.now() - t; });
  out.textContent = "RESULT " + JSON.stringify({ keysmashMs, wordMs });
} catch (e) { out.textContent = "CRASHED " + (e && e.stack || e); }
</script>
"""


def speed_words():
    """300 of Wikipedia's common misspellings (unknown words of every length), every k-th in sorted order."""
    from nitpicky_model import spell
    words = sorted(w for w in spell.misspellings() if w.isalpha() and w.islower() and not spell.known(w))
    return words[::max(1, len(words) // 300)][:300]


def labels_for(sentences):
    """{sentence: {words, first}} from spell.label_probs, and the tagger's $REPLACE_ labels, as the JS and Rust take them."""
    from nitpicky_model import spell
    out = {}
    for s in sentences:
        words, first = spell.label_probs(s)
        out[s] = {"words": [list(w) for w in words], "first": [sorted(first[k].items()) if k in first else None for k in range(len(words))]}
    label2id = {k: v for k, v in spell.context_model().config.label2id.items() if k.startswith("$REPLACE_")}
    return out, label2id


def chrome_speed(input_path):
    with tempfile.TemporaryDirectory() as tmp:
        site = Path(tmp)
        shutil.copy(EXTENSION / "spell.js", site / "spell.js")
        shutil.copy(EXTENSION / "rules.js", site / "rules.js")
        shutil.copy(DATA, site / "spelling.json")
        shutil.copy(input_path, site / "input.json")
        (site / "speed.html").write_text(PAGE, encoding="utf-8")
        proc = subprocess.run(["node", str(EXTENSION.parent / "tests/run-page-tests.mjs"), "--folder", str(site), "--timeout", "600", "speed.html"],
                              capture_output=True, text=True, encoding="utf-8")
    lines = [l.strip()[len("RESULT "):] for l in proc.stdout.splitlines() if l.strip().startswith("RESULT ")]
    if proc.returncode or not lines:
        raise SystemExit(f"the Chrome speed page failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return json.loads(lines[0])


def report(side, got):
    ms = sorted(got["wordMs"])
    print(f"{side}: {sum(ms) / len(ms):.2f} ms a word on average (median {ms[len(ms) // 2]:.2f}, slowest {ms[-1]:.1f}, "
          f"{len(ms)} misspellings); the 81-letter keysmash {got['keysmashMs']:.1f} ms")
    assert got["keysmashMs"] < 500, f"{side}: an 81-letter keysmash took {got['keysmashMs']:.0f} ms"


ARMS = {  # name -> (spelling.json, spell.SP, spell.BF, the tier the engines run: spell.js NITPICKY_TIER / the CLI's argument)
    "sp0": (DATA, frozenset(), set(), None),
    "sp1": (SE2_DATA, "SP1", "BF1", "desk"),
    "sp_browser": (SE2_DATA, "SP_BROWSER", "BF1", "browser"),
    "light": (SE2_DATA, "SP_BROWSER", "BF1", "browser"),  # with spell.REREAD_KNOWN, as config.json's "easy_wide" turns it on
}


def main():
    from nitpicky_model import spell
    spell.FLAGS.update({f: f in spell.PORTED for f in spell.FLAGS})  # exactly what spell.js and spell.rs have
    rust = "--rust" in sys.argv
    if os.environ.get("NITPICKY_DATA_ROOT"):
        os.chdir(os.environ["NITPICKY_DATA_ROOT"])  # DATA and nitpicky_model.spell's files are read relative to the working folder
    labels, label2id = labels_for([s for sents in DOCS for s in sents])
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(ARMS)
    for name in names:
        arm(name, labels, label2id, rust)
    from nitpicky_model.spell import candidates
    words = speed_words()
    t0 = time.perf_counter()
    candidates(KEYSMASH)
    keysmash = time.perf_counter() - t0
    times = []
    for w in words:
        t = time.perf_counter()
        candidates(w)
        times.append((time.perf_counter() - t) * 1000)
    report("Python", {"keysmashMs": keysmash * 1000, "wordMs": times})
    spell.SP.clear(), spell.BF.clear()
    with tempfile.TemporaryDirectory() as tmp:  # speed, on the sp0 file: spell.candidates (no rerank) is what is timed
        given, answers = Path(tmp, "input.json"), Path(tmp, "answers.json")
        given.write_text(json.dumps({"docs": [], "labels": {}, "label2id": {}, "words": words, "keysmash": KEYSMASH, "keep": [],
                                     "pf": {"spLeave": [], "spSame": [], "foreign": [], "affix": [], "ends": [], "endsAfterStop": []}}), encoding="utf-8")
        if rust:
            rust_engine.run("spell", str(DATA.resolve()), str(answers), str(given))
        else:
            Path(tmp, "run.js").write_text(SCRIPT, encoding="utf-8")
            subprocess.run(["node", str(Path(tmp, "run.js")), str(EXTENSION), str(DATA.resolve()), str(answers), str(given)], check=True)
        got = json.loads(answers.read_text(encoding="utf-8"))
        report("Rust" if rust else "JS (Node)", got)
        in_chrome = None if rust else chrome_speed(given)
    if in_chrome:
        report("JS (Chrome)", in_chrome)
    print("ALL CHECKS PASSED")


def arm(name, labels, label2id, rust):
    """One arm: Python's spelling_edits against the JS or Rust spelling layer, on every DOCS sentence alone, with a document and with the guard."""
    from nitpicky_eval.easy_merge import no_new_end
    from nitpicky_model import spell
    path, sp, bf, tier = ARMS[name]
    spell.SP.clear(), spell.SP.update(getattr(spell, sp) if isinstance(sp, str) else sp)
    spell.BF.clear(), spell.BF.update(getattr(spell, bf) if isinstance(bf, str) else bf)
    spell.REREAD_KNOWN["on"] = name == "light"
    kept, real = {}, spell.keep_prob

    def spy(sentence, start, capital=False, own=False):  # BF1's keep probability, recorded for the engines
        kept[(sentence, start)] = p = real(sentence, start, capital, own)
        return p
    spell.keep_prob = spy
    try:
        expected, adopted = [], []
        view = lambda edits: [{k: e[k] for k in ("start", "end", "replacement")} for e in edits]
        for sents in DOCS:
            doc = document(sents)
            for s in sents:
                for d, guard in ((None, False), (doc, False), (doc, True)):
                    expected.append(view(spelling_edits(s, [], doc=d, guard=guard)))
            adopted += [view(spelling_edits(s, [], doc=doc, guard=True)) for s in sents]  # E2's version C, as the tier now runs
        pf_want = {"foreign": [spell.foreign(s) for s in PF["foreign"]], "affix": [spell.keeps_affix(a, b) for a, b in PF["affix"]],
                   "ends": [no_new_end(a, b) for a, b in PF["ends"]], "endsAfterStop": [no_new_end(a, b, True) for a, b in PF["endsAfterStop"]], "spLeave": [spell.sp_leave(w) for w in PF["spLeave"]],
                   "spSame": [spell.sp_same(a, b) for a, b in PF["spSame"]],
                   "foreignText": [spell.foreign(s, spell.SP_FOREIGN_MIN) for s in PF["foreign"]]}
    finally:
        spell.keep_prob = real
    words = speed_words()
    with tempfile.TemporaryDirectory() as tmp:
        script, answers, given = Path(tmp, "run.js"), Path(tmp, "answers.json"), Path(tmp, "input.json")
        script.write_text(SCRIPT, encoding="utf-8")
        given.write_text(json.dumps({"docs": DOCS, "labels": labels, "label2id": label2id, "words": words[:20], "keysmash": KEYSMASH, "pf": PF, "known": spell.REREAD_KNOWN["on"],
                                     "keep": [[s, k, p] for (s, k), p in kept.items()]}), encoding="utf-8")
        if rust:
            rust_engine.run("spell", str(path.resolve()), str(answers), str(given), *([tier] if tier else []))
        else:
            subprocess.run(["node", str(script), str(EXTENSION), str(path.resolve()), str(answers), str(given), *([tier] if tier else [])], check=True)
        got = json.loads(answers.read_text(encoding="utf-8"))
    bad = [k for k, (g, e) in enumerate(zip(got["out"], expected)) if g != e]
    flat = [(s, d) for sents in DOCS for s in sents for d in ("alone", "doc", "doc+guard")]
    for k in bad:
        print(f"  [{k}] {flat[k]}\n     want {expected[k]}\n     got  {got['out'][k]}")
    assert not bad and len(got["out"]) == len(expected), f"{name}: {len(bad)} of {len(expected)} cases differ"
    assert got["viaEngine"] == adopted, json.dumps({"got": got["viaEngine"], "expected": adopted})[:2000]
    assert any(expected), "the cases must exercise at least one fix"
    for key, want in pf_want.items():
        if name == "sp0" and key in ("spLeave", "foreign", "foreignText"):
            continue  # the SP0-era file has no sp keys and no list of slips: spLeave is always False there (and Python's SP is empty)
        assert got["pf"][key] == want, f"{name} {key}: " + json.dumps({"got": got["pf"][key], "want": want}, ensure_ascii=False)
    assert pf_want["foreign"][:3] == [True, False, True] and pf_want["affix"][:4] == [False, False, False, True], pf_want
    pf_fixed = {e["replacement"] for es in adopted[-8:] for e in es}
    # left on purpose: "aprodites" -> "parodies" wins by more than RISKY_GAP; "dedicatedly" -> "delicately" keeps "-ly"
    assert not {"followed", "enroll", "dedicated", "cuisine", "cans", "socket"} & pf_fixed and "recommend" in pf_fixed, pf_fixed
    fixed = {e["replacement"] for es in adopted for e in es}
    assert {"literally", "don't"} <= fixed, f"the owner's typos must be fixed: {sorted(fixed)}"
    if "listed_caps" in spell.SP:  # the Nowdays doc: the part's fixes are on in this arm, and only the listed words
        assert {"Nowadays", "Exercise"} <= fixed and not {"Alessandro", "Puerquitour"} & fixed, sorted(fixed)
    else:  # the SP0 arm: the part is off
        assert "Nowadays" not in fixed and name == "sp0", sorted(fixed)
    if "used" in spell.SP:
        assert {"something", "According", "Unfortunately", "laid", "millennium", "store bought"} <= fixed and not {"submarine", "updates", "bookworm", "dormer"} & fixed, sorted(fixed)
    if sp:  # the arm must exercise its parts: terms left by sp_leave, and BF1's tagger readings
        assert any(pf_want["spLeave"]) and (name != "sp1" or pf_want["spLeave"][0]), pf_want["spLeave"]
        assert kept, "keep_rerank asked the tagger nothing"
    print(f"{name}: {len(expected)} cases identical, and {len(adopted)} through the engine's path "
          f"({len(kept)} keep probabilities asked of the tagger by Python); pf helpers equal; SP {sorted(spell.SP)}, BF {sorted(spell.BF)}")
    spell.SP.clear(), spell.BF.clear()
    spell.REREAD_KNOWN["on"] = False


if __name__ == "__main__":
    main()
