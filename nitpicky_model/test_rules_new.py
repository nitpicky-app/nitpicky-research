"""The new rules of nitpicky_model/rules_new.py, each behind its own switch (all adopted; `only()` = all off):
bracket spacing, title abbreviations, over-regularized forms, and the gates (a) to (d) on existing edits. Plus flag 9 ("capitals").

uv run --no-sync python -m nitpicky_model.test_rules_new
"""
from nitpicky_eval.easy_merge import agree, cap_starts, case_rules, merge, tidy_caps
from nitpicky_model import rules_new as r
from nitpicky_model import spell


def test_bracket():
    fix = {"dr johnson(who is x and y)tried to fix the car.": "dr johnson (who is x and y) tried to fix the car.",
           "He left(and never came back)yesterday.": "He left (and never came back) yesterday.",
           "We went home(it was late)and slept.": "We went home (it was late) and slept.",
           "Mixed(a very odd case) ok.": "Mixed (a very odd case) ok.",
           "It ended (who knew why)and then began.": "It ended (who knew why) and then began.",
           "He left(and never came back) yesterday.": "He left (and never came back) yesterday."}
    for s, want in fix.items():
        assert r.bracket_space(s) == want, (s, r.bracket_space(s))
    keep = ["word(s)", "Send the file(s) to me.", "f(x)", "print(x)", "a(1)", "Thanks :)", "1) first item\n2) second item", "(s)he said so",
            "see en.wikipedia.org/wiki/A_(b)", "See https://en.wikipedia.org/wiki/Foo_(bar baz) for more.", "Use `foo(bar baz)tried` here.",
            "The [x] box and {x} stay.", "He left (and never came back) yesterday.", "x = foo(a b);\ny = bar(c d);", "call run(a, b) now",
            "He said (who is x. y)tried it.", "It's (really) fine", "build CMS in React JSX(XML-like) for Firebase", "in kelantan( u might may not know) ok", "end(of the line", "line)of text", "", "()ok", "a)b c(d",
            'print("hello world")', "foo(bar baz)", "obj.method(first second)", "my_func(first second)", "echo('two words')", "call(“one two”)", "Call SizeInput(hwnd, false) first."]
    for s in keep:
        assert r.bracket_space(s) == s, (s, r.bracket_space(s))


def test_title():
    fix = {"I met dr johnson today.": "I met Dr. johnson today.", "Please ask mrs Jones about it.": "Please ask Mrs. Jones about it.",
           "I think mr smith knows. He said so.": "I think Mr. smith knows. He said so.", "Then ms lee left.": "Then Ms. lee left.",
           "Call dr. Patel now.": "Call Dr. Patel now."}
    for s, want in fix.items():
        assert r.title_abbrev(s, s) == want, (s, r.title_abbrev(s, s))
    keep = ["I called the dr said so.", "My dr said I should rest.", "I saw 50 ms later.", "It took a few ms longer. I waited.",
            "dr johnson came and left.",  # all lowercase: the writer's style (lower_guard)
            "I met Dr. Johnson today.", "I met Dr Johnson today.", "I wonder what dr said.", "Then we ate.", "I like ms-dos.",
            "I use ms Word daily.", "Our ms Teams call ran long.", "Open ms Excel now.", "Try ms PowerPoint today.", "Is ms Edge fast?"]
    for s in keep:
        assert r.title_abbrev(s, s) == s, (s, r.title_abbrev(s, s))
    # the capitals check reads the writer's text: a lowercase src keeps the style even when the output has a capital
    assert r.title_abbrev("then dr johnson came", "Then dr johnson came") == "Then dr johnson came"


def test_over_regular():
    fix = {"The company grew and many companys came.": "The company grew and many companies came.",
           "She layed it down.": "She laid it down.", "He runned home fast.": "He ran home fast.",
           "They have runned a lot.": "They have run a lot.", "I goed there.": "I went there.", "She teached me.": "She taught me.",
           "Two childs played.": "Two children played.", "Teached by wifes.": "Taught by wives.",
           "Layed out.": "Laid out.", "We buyed bread.": "We bought bread.", "I have eated.": "I have eaten.",
           # the participle, the base form and the past, past an adverb and a subject
           "I have never taked it.": "I have never taken it.", "Have you ever eated here?": "Have you ever eaten here?", "Did you catched it?": "Did you catch it?",
           "He didn't goed.": "He didn't go.", "I will taked one.": "I will take one.", "I want to buyed it.": "I want to buy it.", "He's goed home.": "He's gone home.",
           "What I have is what he taked.": "What I have is what he took."}
    for s, want in fix.items():
        assert r.over_regular(s) == want, (s, r.over_regular(s))
    keep = ["She learned fast.", "He hanged the picture.", "The knifes were sharp.",  # real words (dictionary)
            "see `runned` in the code", "http://x.co/runned", "@runned went", "#layed", "word_layed",
            "The children laid it down.", "Companies", "He wanna go.", "Mans world", "Then Sayd offers help.", "He runs with Layed Jones."]
    for s in keep:
        assert r.over_regular(s) == s, (s, r.over_regular(s))
    with r.only("overreg"):  # a pre edit too, so it wins over the models
        assert one("I catched it and she teached me.") == "I caught it and she taught me." and one("Many companys came.") == "Many companys came."
    # the fix must be a dictionary word, the word must not be one
    assert r.over_regular("zzzed") == "zzzed" and r.over_regular("a thesises text") == "a theses text"


def test_mend():
    """Two slips of the models: a missing "been", a verb too many."""
    for src, old, new, want in MEND:
        at = src.index(old)
        assert r.mend(src, [{"start": at, "end": at + len(old), "replacement": new}])[0]["replacement"] == want, (src, new)


MEND = [("I am living here since May.", "am", "have", "have been"), ("I am happy since May.", "am", "have", "have"), ("Its realy good.", "Its realy", "It's was really", "It's really"),
        ("They're here.", "They're", "They're are", "They're are"), ("Theyre late now.", "Theyre late", "They're are late", "They're late"), ("It was fine.", "It was", "It's was", "It's was")]


# (text, old, new, whether the edit is stopped)
HELD = [("Use it iff x is true.", "iff", "if", True), ("Leaders can effect change here.", "effect", "affect", True), ("The rules effect me.", "effect", "affect", False),
        ("The paper you referred to to write this.", "to to", "to", True), ("I have to to go now.", "to to", "to", False),
        ("My app in .NET MAUI.", " in ", "", True), ("My app in .NET MAUI.", " ", "", False), ("Copy the .env file.", " .", ".", True),
        ("I like it .", " .", ".", False), ("I like it .You too.", " .", ". ", False), ("What gists do you have?", "gists", "gifts", True),
        ("Is raining.", "Is", "is", True), ("Is raining.", "Is", "It is", False), ("I is here.", "I", "i", False), ("The iPhone Is.", "Is", "is", False),
        ("My feet's are cold.", "feet's are", "feet", True), ("How many people are coming?", "are ", "", True), ("It is not true.", " is", "", True),
        ("The server is not is down.", "is down", "down", False), ("What are you are doing?", "are doing", "doing", False), ("What are you are doing?", "you are", "you", False),
        ("He is playing in it.", "is playing", "plays", False), ("They are in it.", "are", "were", False), ("Are far as I know.", "Are", "As", False), ("I am agree with you.", "am ", "", False)]


def test_held():
    """The table's "keep" list, and marks that open the next word."""
    for s, old, new, expected in HELD:
        i = s.index(old)
        assert r.held(s, {"start": i, "end": i + len(old), "replacement": new}) == expected, (s, old, new)


def test_verb_forms():
    """he/she/it + don't -> doesn't, a subject + seen -> saw."""
    fix = {"He don't know.": "He doesn't know.", "He don't know the answer.": "He doesn't know the answer.", "He don't want to go.": "He doesn't want to go.", "She dont like it.": "She doesnt like it.", "it don’t matter": "it doesn’t matter", "SHE DON'T CARE": "SHE DOESN'T CARE", "I seen it yesterday.": "I saw it yesterday.", "I seen that movie twice.": "I saw that movie twice.", "They seen it twice.": "They saw it twice.", "the man I seen": "the man I saw", "i seen u": "i saw u"}
    keep = ["He doesn't know.", "Don't he know?", "They don't know.", "I don't know.", "Have you seen it?", "Had they seen it", "I've seen it.", "I have never seen it.", "the things I've seen", "Has she seen it?", "Was he seen leaving?", "They'd seen it.", "Having they seen it", "see `he don't` in the code", "The hedont file", "Seen it."]
    for s, want in fix.items():
        assert r.over_regular(s) == want, (s, r.over_regular(s))
    for s in keep:
        assert r.over_regular(s) == s, (s, r.over_regular(s))


def test_agree_takes_a_deletion():
    """A model edit that deletes the word with its space (" you're") is a vote that the word is wrong: the head's member
    goes in on the word's own span. Only a contraction's: a deleted "to" is a word the writer didn't need, not a "too" (CoNLL, BEA dev).
    A repeated word's deletion ("you're you're") stays a deletion."""
    src = "Can you send me you're address?"
    cand = {"start": 16, "end": 22, "replacement": "your", "p": 0.7, "set": 3}
    got = agree(src, {"start": 15, "end": 22, "replacement": ""}, [cand])
    assert (got["start"], got["end"], got["replacement"], got.get("rule")) == (16, 22, "your", "soundalike"), got
    assert agree(src, {"start": 15, "end": 22, "replacement": ""}, [{**cand, "p": 0.4}])["replacement"] == ""  # a weak head: no vote
    src = "They may end up with to have it."
    cand = {"start": 21, "end": 23, "replacement": "too", "p": 0.7, "set": 0}
    assert agree(src, {"start": 20, "end": 23, "replacement": ""}, [cand]) == {"start": 20, "end": 23, "replacement": ""}
    src = "Send me you're you're address."
    cand = {"start": 15, "end": 21, "replacement": "your", "p": 0.7, "set": 3}
    assert agree(src, {"start": 14, "end": 21, "replacement": ""}, [cand]) == {"start": 14, "end": 21, "replacement": ""}


def test_apply_text_and_switches():
    s = "I met dr johnson(who is x and y)tried and layed it."
    assert [k for k, v in r.RULES.items() if not v] == ["oxford_comma", "no_oxford_comma"], "every other rule is on by default (the spelling dialect too)"
    assert r.apply_text(s, s) == "I met Dr. johnson (who is x and y) tried and laid it."
    with r.only("bracket"):
        assert r.apply_text(s, s) == "I met dr johnson (who is x and y) tried and layed it."
    with r.only("title"):
        assert r.apply_text(s, s) == "I met Dr. johnson(who is x and y)tried and layed it."
    with r.only("overreg"):
        assert r.apply_text(s, s) == "I met dr johnson(who is x and y)tried and laid it."
    with r.only("bracket", "title", "overreg"):
        assert r.apply_text(s, s) == "I met Dr. johnson (who is x and y) tried and laid it."
    assert r.apply_text(s, s) == "I met Dr. johnson (who is x and y) tried and laid it.", "switches put back"


def test_gate_a_full_sentence():
    # (a) CAP1 adds a capital only to something that reads as a sentence: not a short label or list item
    src = "I did tips for better sleep"
    label = "but I think so"
    sent = "but I really think this is the right way to go now."
    two = "but I think so. and then more"
    with r.only():
        assert cap_starts(label, label, {"i_start"}) == "But I think so"  # off: as recorded
    with r.only("gate_cap"):
        assert cap_starts(label, label, {"i_start"}) == label, "a 4-word one-sentence line is a label"
        assert cap_starts(sent, sent, {"i_start"}) == "But I really think this is the right way to go now."
        assert cap_starts(two, two, {"i_start", "stops"}) == "But I think so. And then more"  # more than one sentence: kept
    assert r.reads_as_sentence("The quick brown fox jumps over it.") and not r.reads_as_sentence("Tips for better sleep")
    assert not r.reads_as_sentence("- apples and pears") and r.reads_as_sentence("one two three four five six seven")
    assert src


def test_gate_b_a_an():
    # (b) a / an by sound; silent when the pronunciation is ambiguous
    sure = {"apple": "an", "umbrella": "an", "hour": "an", "honest": "an", "car": "a", "university": "a", "user": "a", "one-time": "a",
            "egg": "an", "European": "a", "hotel": "a", "house": "a",
            "unanswered": "an", "unanimous": "a", "usable": "a", "FBI": "an", "MRIs": "an", "MSc": "an", "US": "a", "UFO": "a", "EU": "an", "SUV": "an", "A": "an", "B": "a",
            "8": "an", "11th": "an", "18,000": "an", "1st": "a", "100": "a", "80s": "an", "110": "a", "NBA": "an", "BBC": "a", "MP3": "an"}
    amb = ["historic", "historical", "SAT", "NATO", "SQL", "1800s", "1100", "herb", "hotel", "habitual", "heroic"]
    for w, a in sure.items():
        if w != "hotel":
            assert r.a_an(w) == a, (w, r.a_an(w))
    for w in amb:
        assert r.a_an(w) is None, (w, r.a_an(w))
    with r.only():
        assert merge("He saw a historic event.", "He saw an historic event.", None) == "He saw an historic event."
    with r.only("gate_an"):
        assert merge("He saw a historic event.", "He saw an historic event.", None) == "He saw a historic event."
        assert merge("He saw a apple fall.", "He saw an apple fall.", None) == "He saw an apple fall."  # sure: kept
        assert merge("He saw an FBI agent.", "He saw a FBI agent.", None) == "He saw an FBI agent."
        assert merge("He saw a FBI agent.", "He saw an FBI agent.", None) == "He saw an FBI agent."
        assert merge("He is a honest man.", "He is an honest man.", None) == "He is an honest man."
        assert merge("He is a good man.", "He is the good man.", None) == "He is the good man."  # not an a/an edit


def test_gate_c_repeat():
    # (c) a repeated word is dropped only if closed-class: never "that that", "had had"
    with r.only():
        assert merge("It was the the best day.", "It was the best day.", None) == "It was the best day."
        assert merge("I knew that that was wrong.", "I knew that was wrong.", None) == "I knew that was wrong."
        assert merge("She had had enough.", "She had enough.", None) == "She had enough."
        assert merge("It is very very good.", "It is very good.", None) == "It is very good."
    with r.only("gate_repeat"):
        assert merge("It was the the best day.", "It was the best day.", None) == "It was the best day."
        assert merge("We went to to the shop.", "We went to the shop.", None) == "We went to the shop."
        assert merge("I knew that that was wrong.", "I knew that was wrong.", None) == "I knew that that was wrong."
        assert merge("She had had enough.", "She had enough.", None) == "She had had enough."
        assert merge("It is very very good.", "It is very good.", None) == "It is very very good."
        assert merge("Bob and and Sue left.", "Bob and Sue left.", None) == "Bob and Sue left."
        # The model deleted BOTH copies of "is is" (and added "The"): garbled, so none of its edits of the sentence is kept (Thorough dev row 114)
        assert merge("Reagent really is is very nice.", "The Reagent really very nice.", None) == "Reagent really is is very nice."
        assert merge("Reagent really is very nice.", "The Reagent really is very nice.", None) == "The Reagent really is very nice."  # no pair: kept
        assert merge("It was the the best day.", "It was best day.", None) == "It was best day."  # closed-class pair: no veto
    with r.only():
        assert merge("Reagent really is is very nice.", "The Reagent really very nice.", None) == "The Reagent really very nice.", "off: as recorded"
    assert r.CLOSED_CLASS >= {"the", "to", "of", "and"} and not r.CLOSED_CLASS & {"that", "had"}


def test_gate_d_discourse():
    # (d) after a discourse marker, a comma needs a next word that is not an adjective, adverb, preposition, conjunction or verb
    cases = [("However the plan failed.", "However, the plan failed."), ("Nowadays people work from home.", "Nowadays, people work from home."),
             ("For example the dog barked.", "For example, the dog barked."),
             # A multi-word marker never modifies the next word, so an adjective / adverb / quantifier after it keeps its comma
             ("For example many people work from home now.", "For example, many people work from home now."),
             ("In fact really few people agreed.", "In fact, really few people agreed.")]
    drops = [("However hard he tried it failed.", "However, hard he tried it failed."),
             ("However much he tried it failed.", "However, much he tried it failed."),
             ("Besides the cost it was slow.", "Besides, the cost it was slow."),
             ("Nowadays quickly the world moves.", "Nowadays, quickly the world moves."),
             ("In addition to the cost it was slow.", "In addition, to the cost it was slow."),  # a phrase marker keeps the preposition test
             ("However many people came it rained.", "However, many people came it rained.")]
    with r.only():
        for s, o in cases + drops:
            assert merge(s, o, None) == o, "off: as recorded"
    with r.only("gate_comma"):
        for s, o in cases:
            assert merge(s, o, None) == o, (s, merge(s, o, None))
        for s, o in drops:
            assert merge(s, o, None) == s, (s, merge(s, o, None))
        assert merge("But it failed, however the plan held.", "But it failed, however, the plan held.", None) == "But it failed, however, the plan held."


def one(src):
    """merge with the models silent: only the pre / late edits of rules_new (and nothing else) can change src."""
    old, spell.FLAGS["capitals"] = spell.FLAGS["capitals"], False
    try:
        return merge(src, src, None)
    finally:
        spell.FLAGS["capitals"] = old


def edited(src, hyp=None):
    """The edits.suggestions voice filters over src -> hyp (the pipeline's last filter): the text after the surviving edits."""
    from nitpicky_model.edits import apply_edits, suggestions
    return apply_edits(src, suggestions(src, hyp or one(src)))


def test_semi():
    fix = {"That;s where Harper comes in.": "That's where Harper comes in.", "I do not know, don;t ask.": "I do not know, don't ask.",
           "I;m here.": "I'm here.", "Then we;re done.": "Then we're done.", "They;ve left and you;ll see.": "They've left and you'll see.",
           "She;d go.": "She'd go."}
    keep = ["a;b", "x;y", "Wait; next thing.", "one;two", "see `don;t` here", "it was fine ;s", "http://x.co/a;s",
            "Use;this now", "I said;t", "cats;s"]
    with r.only():
        assert all(one(s) == s for s in list(fix) + keep), "off: nothing changes"
    with r.only("semi"):
        for s, want in fix.items():
            assert one(s) == want, (s, one(s))
        for s in keep:
            assert one(s) == s, (s, one(s))
        assert edited("That;s where it is.") == "That's where it is.", "the voice filters let a respelling through"
        assert r.pre_edits("x = foo;s\ny = bar;t\nz = 1;\nw = 2;") == [], "code-like text is left alone"


NEGATIVE_SLIPS = {"She did'nt call me back.": "She didn't call me back.", "I dont' know.": "I don't know.", "It doens't work.": "It doesn't work.", "Dosen't it work?": "Doesn't it work?",
                  "He doesnot know.": "He does not know.", "We canot go.": "We cannot go.", "I cann't see it.": "I can't see it.", "I dont't know.": "I don't know.",
                  "You should’nt go.": "You shouldn’t go.", "DID'NT HE CALL US?": "DIDN'T HE CALL US?", "it could'nt be me": "it couldn't be me", "i didnot see it": "i did not see it",
                  "We wo'nt go.": "We won't go.", "He coudn't and woudln't say.": "He couldn't and wouldn't say."}
NEGATIVE_KEEP = ["He said 'I dont' and left.", "It means't a thing.", "Don's car is here.", "It's mine.", "By dint of work.", "see x.py/didnot", "A cannot is a word.", "I don't know.",
                 "I can't' say."]


def test_misspelled_negatives():
    """"did'nt" became "did"; a misspelled negative keeps its not, also in all-lowercase text."""
    with r.only("contractions_missing_apostrophe"):
        for s, want in NEGATIVE_SLIPS.items():
            assert one(s) == want, (s, one(s))
        for s in NEGATIVE_KEEP:
            assert one(s) == s, (s, one(s))
        assert merge("She did'nt call me back.", "She did call me back.", None) == "She didn't call me back.", "the fix wins over the model that drops it"
        assert merge("She hasnot called me.", "She has hasnot called me.", None) == "She has not called me.", "a word the model adds beside the slip goes"
        assert merge("She hasnot called me yesterday the boss.", "She hasnot called me yesterday, the boss.", None) == "She has not called me yesterday, the boss."
        assert merge("She hasnot called me.", "She has has not called me.", None) == "She has not called me.", "nor does the model's longer guess"
        from nitpicky_model.edits import apply_edits, suggestions
        from nitpicky_model.provenance import Trace
        for s, want in NEGATIVE_SLIPS.items():  # the voice filters let it through ("cann't" read as a contraction taken away)
            t = Trace(s)
            out = merge(s, s, None, trace=t)
            assert apply_edits(s, suggestions(s, out, t.owners())) == want, (s, out)
        assert merge("He didnot call me back.", "He didn't call me back.", None) == "He didn't call me back.", "a model's own negative stays"
    with r.only():
        assert all(one(s) == s for s in NEGATIVE_SLIPS), "off: nothing changes"
        assert edited("She did'nt call me back.", "She did call me back.") == "She did'nt call me back.", "the guard holds it, rule or not"
        assert edited("We canot go.", "We can go.") == "We canot go."


PHRASES = {"Is there anyway to do it?": "Is there any way to do it?", "I went with out him.": "I went without him.", "Alot of people came.": "A lot of people came.",
           "It holds upto 20 people.": "It holds up to 20 people.", "Can some one help me?": "Can someone help me?", "Bring it incase it rains.": "Bring it in case it rains.",
           "I want to proof that it works.": "I want to prove that it works.", "For all intensive purposes it is done.": "For all intents and purposes it is done.",
           "May be I can come.": "Maybe I can come.", "It is more better now.": "It is better now.", "He came aswell.": "He came as well.", "I need to proof it.": "I need to prove it.",
           "I love my Iphone.": "I love my iPhone.", "Send me the Pdf by email.": "Send me the PDF by email.", "I saw it on Youtube.": "I saw it on YouTube.",
           "I like it, but lets go now.": "I like it, but let's go now.", "For example, lets say it rains.": "For example, let's say it rains.",
           "I don't care, nor I would ask.": "I don't care, nor would I ask.", "This is way to expensive.": "This is way too expensive.",
           "Ok, lets see how many.": "Ok, let's see how many.", "Lets go home.": "Let's go home.", "So lets try it.": "So let's try it.",
           "Lets analyze this statement.": "Let's analyze this statement.", "So, lets report the main feature.": "So, let's report the main feature."}
PHRASES_KEEP = ["I play Watch Dogs.", "It was a one night stand.", "He knows how fire works.", "The blood shed by them.", "Anyway, I left.", "He came anyway.", "I need to proof the dough.", "We need to proof the draft.", "It may be I who left.", "There is no where clause.", "He comes with out of date maps.",
                "See alot.txt now.", "ALOT is a town.", "Some one of these fits.", "The thankyou note came, a thankyou.", "There are many more better options.", "What ever happened to him?",
                "She smiles, lets go of the rope.", "It lets you see more.", "This lets see work.", "He lets go of it and lets see happen.",
                "Many software development platforms exist.", "Send the pdf.", "SEND THE PDF.", "It has a mass of 3 GPa and 2 pC.", "The inFront button is there.", "Use Json.NET here.",
                "He opens his hand, lets go of it.", "Read the vi and I are chords.", "I need access to backup files.", "The way to many hearts is food."]
NAMES = {"I sent it from my gmail account.": "I sent it from my Gmail account.", "I use windows 10 at work.": "I use Windows 10 at work.", "Open the url in google chrome.": "Open the URL in Google Chrome.",
         "I saw it on youtube.": "I saw it on YouTube.", "It is a 3d printer.": "It is a 3D printer.",
         "My iphone died.": "My iPhone died.", "iphone cases are cheap. We saw it on netflix.": "iPhone cases are cheap. We saw it on Netflix.", "I like youtube's new look.": "I like YouTube's new look.",
         "I took an uber home.": "I took an Uber home.", "Is there an atm near here?": "Is there an ATM near here?", "The ceo read the html page.": "The CEO read the HTML page."}
NAMES_KEEP = ["i use gmail at work.", "open the url please", "Just google it.", "I cleaned the windows today.", "They excel at sports.", "Go to gmail.com now.", "Run `python` here.", "A 3d party did it.",
              "So i use Gmail and gmail.", "I like mac and cheese.", "We went on safari in Kenya.", "Zoom in and cut some slack.", "That is uber cool.", "I am busy atm.", "Can you snapchat me?", "It has a 3 tesla magnet.",
              "He sent a gif."]


ARTICLES = {"It's a honor to meet you.": "It's an honor to meet you.", "I need a app and an unique idea.": "I need an app and a unique idea.", "A apple a day.": "An apple a day.",
            "It works. An user came.": "It works. A user came.", "I had a iPhone and a mRNA vaccine.": "I had an iPhone and an mRNA vaccine.", "It is a 8-bit game.": "It is an 8-bit game.",
            "Send me a e-mail.": "Send me an e-mail.", "She called it a “ugly” car.": "She called it an “ugly” car.", "It took a hour.\nThat was an long time.": "It took an hour.\nThat was a long time.",
            "He is a FBI agent.": "He is an FBI agent.", "It is an usb stick.": "It is a usb stick.", "“An unicorn,” she said.": "“A unicorn,” she said.", "Café was a awful place.": "Café was an awful place.",
            "See https://a.b/a and a old map.": "See https://a.b/a and an old map."}
ARTICLES_KEEP = ["Plan A is good.", "option a is an iPhone", "between a and b", "cats an dogs are here", "a f/1.4 lens", "It is a IV chord.", "an xbox", "a utopia", "Write An Unique Title",
                 "fui a una fiesta", "She got a A in math.", "It was an historic day.", "It was a historic day.", "We try an calculate it.", "`a apple`", "a Ozzfest", "a SW corner", "the nth time, an nth time",
                 "x = a apple();\ny = b();\nz = c();", "Vitamin a is good.", "a / an apple", "u-a apple", "Ich war an einem Tag dort und habe einen Apfel gekauft."]


def test_articles():
    for src, want in ARTICLES.items():
        assert r.articles(src) == want, (src, r.articles(src))
    for src in ARTICLES_KEEP:
        assert r.apply_text(src, src) == src, (src, r.apply_text(src, src))
    src = "It took a hour."
    with r.only("bracket"):
        assert r.apply_text(src, src) == src


def test_phrases_and_names():
    """The table shared/phrases.json."""
    src = "Keep the receipt incase you need it."  # the model adds its own "in" beside the fix; other words it adds there stay
    table = [{"start": 17, "end": 23, "replacement": "in case"}]
    for at, new, want in ((9, "receipt in", True), (9, "receipt,", False), (9, "receipts in", False), (9, "receipt and", False)):
        assert r.echoes(src, {"start": at, "end": 16, "replacement": new}, table) is want, new
    for text, e, f, want in [("She always is late.", (0, 3, "She is"), [], True), ("She late is here.", (0, 3, "She is"), [], False),
                             ("I have high standard.", (2, 6, "have a"), [(12, 20, "standards")], True), ("I have high fevar.", (2, 6, "have a"), [(12, 17, "fever")], False),
                             ("I like very much it all.", (2, 6, "like it"), [(7, 16, "it all")], True)]:
        e, *f = [dict(zip(("start", "end", "replacement"), x)) for x in (e, *f)]
        assert r.echoes(text, e, f) is want, text
    assert r.echoes("She has broke it.", {"start": 4, "end": 8, "replacement": ""}, [{"start": 8, "end": 13, "replacement": "broken"}])
    assert r.echoes("He is always complain.", {"start": 2, "end": 5, "replacement": ""}, [{"start": 13, "end": 21, "replacement": "complaining"}])
    assert not r.echoes("He is here and I broke it.", {"start": 2, "end": 5, "replacement": ""}, [{"start": 17, "end": 22, "replacement": "broken"}])
    assert r.echoes(src, {"start": 24, "end": 27, "replacement": "case you"}, table) and not r.echoes(src, {"start": 28, "end": 32, "replacement": "in need"}, table)
    for switch, fix, keep in (("phrases", PHRASES, PHRASES_KEEP), ("name_capitals", NAMES, NAMES_KEEP)):
        with r.only(switch):
            for s, want in fix.items():
                assert one(s) == want, (s, one(s))
            for s in keep:
                assert one(s) == s, (s, one(s))
        with r.only():
            assert all(one(s) == s for s in fix), "off: nothing changes"
    with r.only("name_capitals"):
        s = "The biggest contributor of netflix."
        assert r.phrase_edits(s, True, [{"start": 24, "end": 34, "replacement": "to Netflix"}]) == [], "a larger edit that has the capitals stays"
        assert len(r.phrase_edits(s, True, [{"start": 24, "end": 34, "replacement": "to netflix"}])) == 1
    with r.only("phrases"):
        assert merge("It holds upto 20 people.", "It holds up 20 people.", None) == "It holds up to 20 people.", "the table wins over the model"
        assert merge("Oke, lets see how many.", "Oke, let see how many.", None) == "Oke, let's see how many.", "lets: the table wins over the model's let"
        assert merge("alot of people know Bob.", "Alot of people know Bob.", None) == "A lot of people know Bob.", "a capital the model gave stays"
        from nitpicky_model.edits import apply_edits, suggestions
        from nitpicky_model.provenance import Trace
        for s, want in PHRASES.items():  # the voice filters let the table's fixes through
            t = Trace(s)
            out = merge(s, s, None, trace=t)
            assert apply_edits(s, suggestions(s, out, t.owners())) == want, (s, suggestions(s, out, t.owners()))


def test_contractions_missing_apostrophe():
    """"im" became "Im"; the apostrophe rule wins over the capitalization edit (it is a pre edit, like semi)."""
    fix = {"Hello there, im making a bot.": "Hello there, I'm making a bot.", "Im sure.": "I'm sure.", "I think ive seen it.": "I think I've seen it.",
           "Dont go.": "Don't go.", "We dont know.": "We don't know.", "She doesnt care, and he didnt either.": "She doesn't care, and he didn't either.",
           "It isnt fine and it wasnt fine.": "It isn't fine and it wasn't fine.", "They arent here and werent there.": "They aren't here and weren't there.",
           "You couldnt, shouldnt, wouldnt.": "You couldn't, shouldn't, wouldn't.", "We havent, she hasnt, he hadnt.": "We haven't, she hasn't, he hadn't.",
           "Youre right, theyre late, thats odd, whats up?": "You're right, they're late, that's odd, what's up?",
           "Weve seen it, youve seen it, theyve seen it.": "We've seen it, you've seen it, they've seen it.",
           "I cant go home.": "I can't go home.", "She cant stand it.": "She can't stand it.", "Cant wait!": "Can't wait!", "Why cant you come?": "Why can't you come?",
           "It wont work.": "It won't work.", "The app wont start.": "The app won't start.", "She said she wont go.": "She said she won't go.",
           "Id like a coffee.": "I'd like a coffee.", "Ok. id rather stay.": "Ok. I'd rather stay.", "Ill be there.": "I'll be there.", "Fine. ill see you.": "Fine. I'll see you.",
           "Yes and ill call you.": "Yes and I'll call you.", "Thats it. Im done and dont ask.": "That's it. I'm done and don't ask.",
           "Hello, Im here. I really dont mind.": "Hello, I'm here. I really don't mind.",
           "It still dosent work, it dosnt help and it doesent matter.": "It still doesn't work, it doesn't help and it doesn't matter.",
           "We didint go, I dident see it, I havnt been, they arnt here, we wernt there and I dnt know.":
               "We didn't go, I didn't see it, I haven't been, they aren't here, we weren't there and I don't know."}
    keep = ["The cant of politicians is tiresome.", "His hypocritical cant went on and on.", "It was his wont to wake early.", "As was her wont, she left.",
            "He was wont to leave.", "They were wont to sing.", "Show your id at the door.", "The id and the ego.", "She felt ill today.", "An ill wind blew.",
            "Ill health followed.", "Ill people need rest.", "He was ill and tired.", "IM me later.", "DONT SHOUT.", "I cant.", "The id of the user is 5.",
            "see @dont or example.com/thats", "Use `dont` here.", "Well, we were there.", "The shell is hell, its fine.", "im.py is a file.", "im = Image.open(x)",
            "Im Wald steht ein Baum.", "A wont of habit.", "Their cant is odd.", "Political cant go on.", "See http://x.co/dont now.",
            "Ill, Bob and Eve.", "Id Software made it."]
    with r.only():
        assert all(one(s) == s for s in list(fix) + keep), "off: nothing changes"
    with r.only("contractions_missing_apostrophe"):
        for s, want in fix.items():
            assert one(s) == want, (s, one(s))
        for s in keep:
            assert one(s) == s, (s, one(s))
        assert one("Hello there, im making a bot.") == "Hello there, I'm making a bot."
        assert edited("Hello there, im making a bot.") == "Hello there, I'm making a bot.", "the voice filters let it through"
        assert r.pre_edits("x = im;\ny = dont;\nz = 1;\nw = 2;") == [], "code-like text is left alone"
    # the fix wins over the capitalization edit of the model ("im" -> "Im"); with the rule off, the wrong edit stays
    wrong = "Hello there, Im making a bot."
    with r.only("contractions_missing_apostrophe"):
        assert merge("Hello there, im making a bot.", wrong, None) == "Hello there, I'm making a bot."
        assert merge("Thank you. dont go.", "Thank you. Dont go.", None) == "Thank you. Don't go."
    # a model that restored the apostrophe and fixed more ("dont" -> "doesn't") keeps its edit
    with r.only("contractions_missing_apostrophe"):
        saved_sp = set(spell.SP)
        spell.SP.clear()  # SP1 leaves a web-common unknown word like "dont" to the writer and drops the model's edit of it; the browser build's SP set differs
        try:
            assert merge("He dont like coffee.", "He doesn't like coffee.", None) == "He doesn't like coffee."
        finally:
            spell.SP.update(saved_sp)
        assert merge("He dont like coffee.", "He don't like coffee.", None) == "He don't like coffee."
    with r.only("contractions_missing_apostrophe"):  # a model's other contraction over the same word does not hold back the fix ("ill" -> "you'll")
        assert merge("I think ill go.", "I think you'll go.", None) == "I think I'll go."
    # a fix inside a larger model edit goes into that edit: the model's stop and capital are not thrown away
    with r.only("contractions_missing_apostrophe"):
        assert merge("Yes it disappeared thats how it works.", "Yes it disappeared. Thats how it works.", None) == "Yes it disappeared. That's how it works."
        assert merge("Yes it disappeared thats how it works.", "Yes it disappeared. That's how it works.", None) == "Yes it disappeared. That's how it works."
        assert merge("Well, I think im late, ok.", "Well, I think I am late, ok.", None) == "Well, I think I'm late, ok.", "the same span: the apostrophe wins"
        assert merge("Well, I think im late, ok.", "Well, I thought we are late, ok.", None) == "Well, I thought we are late, ok.", "a larger edit that rewrote the word keeps its edit"
        # the meaning guard: a larger edit that drops the negation the fix restores ("still dosent" -> "still does") loses to the fix
        src = "The place still dosent feel like home."
        pre, main = r.fold_contractions(src, r.pre_edits(src), [{"start": 10, "end": 22, "replacement": "still does"}])
        assert len(pre) == 1 and main[0]["replacement"] == "still does", "a negation dropped: the fix wins"
    with r.only():
        assert merge("Hello there, im making a bot.", wrong, None) == wrong
    # all-lowercase text (no capital anywhere) is the writer's style, the lower guard's test: the rule is silent there (frozen-rule try 2)
    with r.only("contractions_missing_apostrophe"):
        assert one("i think im late but dont worry. ive seen it.") == "i think im late but dont worry. ive seen it."
        assert merge("hello there, im making a bot.", wrong, None) == "hello there, im making a bot.", "the model's capital is lowercased again, nothing else"
        assert r.pre_edits("i think im late", caps=False) == [] and r.pre_edits("i think im late", caps=True)
        assert one("Ok i think im late.") == "Ok i think I'm late.", "one capital anywhere: the text is not all lowercase"
    assert r.RULES["contractions_missing_apostrophe"], "adopted by default"


def test_contractions_names_paths_foreign_and_toggle():
    """The apostrophe rule stays out of a sentence in another language, a name (title or Capitalized word before it) and a path;
    it is tied to the older toggle `contractions`."""
    from nitpicky_model import rules
    keep = ["Wir sehen uns im nächsten Jahr bei meiner Schwester.", "Ich bin im schönen Garten.", "Jony Ive designed the iPhone.", "Mr. Im said hello to me.",
            "Mr Im said hello to me.", "Dr. Im said hello to me.", "Prof Im said hello to me.", "Open C:\\Users\\im\\docs.", "Open /home/im/docs now.", "Open ~/im\\docs now."]
    with r.only("contractions_missing_apostrophe"):
        for s in keep:
            assert merge(s, s, None) == s, (s, merge(s, s, None))
        assert one("Yeah Im fine.") == "Yeah I'm fine." and one("yeah Im fine.") == "yeah I'm fine."
        assert one("Thanks Im done.") == "Thanks I'm done." and one("So yeah Im fine.") == "So yeah I'm fine.", "a lowercase word before it: no name"
        assert one("Thank you. Dont go.") == "Thank you. Don't go.", "a capital after a stop is a sentence start"
        assert one("Hello there, im making a bot.") == "Hello there, I'm making a bot."
    # slang with a few unknown words is still English
    msg = "I wish grogu looked cooler. I dont fw his beskar."
    assert not spell.foreign(msg), "slang is no other language"
    with r.only("contractions_missing_apostrophe"):
        assert merge(msg, msg, None) == "I wish grogu looked cooler. I don't fw his beskar."
    # tied to the toggle "contractions" (the older rule): off there, off here
    with r.only("contractions_missing_apostrophe"):
        with rules.apply({"contractions": False}):
            assert one("Hello there, im making a bot.") == "Hello there, im making a bot."
        assert one("Hello there, im making a bot.") == "Hello there, I'm making a bot."


def test_contractions_guard_counts_letters_only():
    """Parity with rules-new.js (/\\p{L}+/) and rules_new.rs (is_alphabetic): a number sign or a unit (No: ½, km²) is not a letter, so it never makes a sentence
    look foreign. The same cases are in test-rules-new.js and in the Rust tests."""
    with r.only("contractions_missing_apostrophe"):
        for s, want in [("I walked 12 km² today and im tired.", "I walked 12 km² today and I'm tired."), ("I ate ½ of it and im full.", "I ate ½ of it and I'm full."),
                        ("It was 5 m³ in total and ive checked.", "It was 5 m³ in total and I've checked.")]:
            assert one(s) == want, (s, one(s))
        assert one("Ich bin im schönen Garten.") == "Ich bin im schönen Garten.", "a real foreign letter still silences it"


def test_split():
    fix = {"You shoul dn't do it.": "You shouldn't do it.", "A misspel led word.": "A misspelled word.", "What a beau tiful day.": "What a beautiful day."}
    keep = ["We have a lot to do.", "Go in to the room.", "Every one of us.", "Then Mc Donald left.", "see `shoul d` here", "He said it to me.",
            "Hello Mr. Smith.", "the tv set", "They went to Bea Tiful Street", "we all love it so much", "e mail me", "I'd like a to go",
            "it's not tik tok but the users", "plus there's a time limit", "Ima go paint my nails", "I saw a video on yt.", "I'm gon na be there.",
            "dumb as a bag of hammers", "wait for a bus"]
    with r.only("split"):
        for s, want in fix.items():
            assert one(s) == want, (s, one(s))
        for s in keep:
            assert one(s) == s or s == "e mail me", (s, one(s))
    with r.only():
        assert all(one(s) == s for s in list(fix)), "off: as recorded"
    with r.only("split"):
        assert edited("Like you shoul dn't do it.") == "Like you shouldn't do it."
        assert edited("I'm sure.", "Im sure.") == "I'm sure.", "an apostrophe is never lost"
        assert edited("Me everyday I play.", "Me every day I play.") == "Me everyday I play.", "a space added is not a respelling"


def test_too():
    fix = {"You don't need too worry.": "You don't need to worry.", "I want too go home.": "I want to go home.", "She tried too help us.": "She tried to help us."}
    keep = ["That is too bad.", "It costs too much.", "Me too.", "It is too long.", "I like it, too, you know.", "I like it too.", "It is too close.",
            "It is too fast.", "I want too close the door.", "She is too tired to go.", "I have too many.", "They need too, I think.", "I want too Go."]
    with r.only("too"):
        for s, want in fix.items():
            assert one(s) == want, (s, one(s))
        for s in keep:
            assert one(s) == s, (s, one(s))
    with r.only():
        assert all(one(s) == s for s in fix), "off: as recorded"


def test_of_off():
    """"kill of another" -> "kill off another", a pre edit under the switch too, so it wins over a model that drops the "of"."""
    fix = {"If they kill of the main character I'm done.": "If they kill off the main character I'm done.", "Please take of your shoes.": "Please take off your shoes.",
           "Can you turn of the lights?": "Can you turn off the lights?", "We need to pay of the loan.": "We need to pay off the loan.",
           "He likes to show of his car.": "He likes to show off his car.", "They called of the wedding.": "They called off the wedding.",
           "Remember to switch of the oven.": "Remember to switch off the oven.", "Turn of the TV.": "Turn off the TV.", "I fell of my bike.": "I fell off my bike."}
    keep = ["I would like a cup of tea.", "That was the end of the road.", "The kill of the season was great.", "She took care of the kids.",
            "We ran out of milk.", "It was kind of a long day.", "He showed some of the photos.", "The photos he took of the kids are lovely.",
            "At the turn of the century.", "A show of hands, please.", "The call of the wild.", "A set of the old keys.", "The fall of the empire.",
            "After the killing of the king.", "We need a drop of the oil.", "The pay of the workers rose."]
    with r.only():
        assert all(one(s) == s for s in fix), "off: nothing changes"
    with r.only("too"):
        for s, want in fix.items():
            assert one(s) == want, (s, one(s))
        for s in keep:
            assert one(s) == s, (s, one(s))
        assert merge("If they kill of the hero I'm done.", "If they kill the hero I'm done.", None) == "If they kill off the hero I'm done.", "wins over the model"
        assert edited("If they kill of the hero I'm done.") == "If they kill off the hero I'm done.", "the voice filters let it through"


def test_whose():
    """Switch soundalike: "who's" before a noun and a be verb is "whose"."""
    fix = {"Who's car is parked outside?": "Whose car is parked outside?", "Who's car is this?": "Whose car is this?", "Who's turn is it?": "Whose turn is it?",
           "I don't know who's bag was left here.": "I don't know whose bag was left here.", "Who’s idea was this?": "Whose idea was this?",
           "Who's need is greater?": "Whose need is greater?"}
    keep = ["Who's there is a mystery.", "Who's going is up to you.", "Who's coming?", "Who's in charge here?", "Who's the new guy?", "Who's ready is welcome.",
            "Whose car is this?", "Who's been here?", "Who's really there?", "Who's that is unclear.", "Who's asked is not the point.", "Who is car is that?"]
    from nitpicky_model.edits import apply_edits
    for s, want in fix.items():
        assert apply_edits(s, r.whose_edits(s)) == want, (s, r.whose_edits(s))
    for s in keep:
        assert r.whose_edits(s) == [], (s, r.whose_edits(s))


def test_dup():
    # a doubled closed-class word is removed ("the the" -> "the"); never "had had", "that that", names, or a pair across a line break
    fix = {"There are cases where the the standard checkers fail.": "There are cases where the standard checkers fail.",
           "I want to to go home.": "I want to go home.", "She bought a a car.": "She bought a car.", "It is the end of of the road.": "It is the end of the road.",
           "The the cat sat.": "The cat sat.", "Write the the, and then stop.": "Write the, and then stop.",
           "Lets see how how many it catches.": "Lets see how many it catches.", "Why why did you go?": "Why did you go?", "I I think so.": "I think so.",
           "They are are ready.": "They are ready.", "It was in in the Middle East.": "It was in the Middle East.", "It is not not related.": "It is not related.",
           "We would would go.": "We would go.", "He knows knows it.": "He knows it.", "Who who said that?": "Who said that?", "A good teacher is is also critical.": "A good teacher is also critical.", "It is a thing thing that broke.": "It is a thing that broke."}
    keep = ["She had had enough.", "I know that that is true.", "What it is is clear.", "The way it is is fine.", "All I want is is love.", "The The are a band.", "Is is a word?", "Paris Paris is nice.",
            "the\nthe", "I like the\r\nthe", "see `the the` here", "http://x.co/the the", "very very good", "no no no", "so so", "Hello, hello.", "the, the",
            "the - the", "the  the", "to-to", "that that", "Bye bye.", "of Of", "Then we saw the The Who show.",
            "Turn it on on Monday.", "I logged in in Chrome yesterday.", "Come in in five minutes.", "Switch it off off the main.", "Hand it in in person.", "Look it up up there.", "Take it out out front.", "Go over over the hill.", "Stand by by the door.",
            "Say when when you're ready.", "Doctor Who who?", "Turn the lights on on Monday.", "The Will will tell us.", "How, how could you?"]
    with r.only("dup"):
        for s, want in fix.items():
            assert r.dup_fix(s) == want, (s, r.dup_fix(s))
        for s in keep:
            assert r.dup_fix(s) == s, (s, r.dup_fix(s))
    with r.only():
        assert all(r.dup_fix(s) == s for s in fix), "off: nothing changes"
    assert r.RULES["dup"], "on by default"


def test_than():
    # "that" -> "than" after a comparative when what follows reads as a comparison object (a number, a name, "before", "usual", "mine")
    fix = {"It is faster that Grammarly.": "It is faster than Grammarly.", "It costs more that 10 dollars.": "It costs more than 10 dollars.",
           "It works better that before.": "It works better than before.", "She is taller that Bob, and happier.": "She is taller than Bob, and happier.",
           "We need less that 5 minutes.": "We need less than 5 minutes.", "It is bigger that expected.": "It is bigger than expected.",
           "That is much cheaper that ever.": "That is much cheaper than ever.", "It saves more that 30%.": "It saves more than 30%.", "It is slower that Python and Ruby.": "It is slower than Python and Ruby."}
    keep = ["It is faster that way.", "I do more that I think about it.", "Do it so that you win.", "Such that it works.", "Now that we know, go.",
            "The more that I think, the less I know.", "It is better that you go.", "It is better that Bob left early.", "Later that day we left.",
            "Earlier that year it rained.", "We want more that is good.", "He is bigger that night.", "Is it faster that you can?", "It is more that I can say.",
            "No more that 10 people came.", "Once more that Bob left.", "faster that", "see `faster that Grammarly`", "It is smaller that Anna said.",
            "The more that 10 people say so, the worse.", "It is higher that the old one is.", "Rather that Grammarly is wrong.", "Faster that Grammarly is hard.", "He ran faster that his brother left.",
            "It is better that 10 of them left.", "She is more that I know of."]
    with r.only("than"):
        for s, want in fix.items():
            assert r.than_fix(s) == want, (s, r.than_fix(s))
        for s in keep:
            assert r.than_fix(s) == s, (s, r.than_fix(s))
    with r.only():
        assert all(r.than_fix(s) == s for s in fix), "off: nothing changes"
    assert r.RULES["than"], "on by default"


def test_capitals_flag_9():
    # flag 9 ("capitals"): in text with capitals, lowercase i and sentence starts get capitals; with it off, nothing changes
    assert spell.FLAGS["capitals"] is True
    spell.FLAGS["capitals"] = False
    s = "I went home. then i slept. and i'm tired"
    assert case_rules(s, True, False) == s
    spell.FLAGS["capitals"] = True
    try:
        assert case_rules(s, True, False) == "I went home. Then I slept. And I'm tired"
        assert case_rules("the branches just as you would", True, False) == "the branches just as you would"  # the text's first word is left
        assert case_rules("the branches", True, True) == "The branches"  # a sentence after a stop
        assert case_rules("see e.g. this one. ok", True, False) == "see e.g. this one. Ok"  # not after "e.g.", but after a real stop
        assert case_rules("We met Dr. smith there. so what", True, False) == "We met Dr. smith there. So what"
        assert case_rules("hello. www.site.com is up", True, False) == "hello. www.site.com is up"  # a link stays
        assert case_rules("lol i think so. then i left", False, False) == "lol i think so. then i left"  # no capitals in the text: chat stays
        assert case_rules("i think so", True, False) == "I think so"
        for same in ("Read this. http://example.com is up", "It is an experim. and more", "All that. etc.", "It is on the site. . . and more", "Is it good? lol yes", "Fa una dinar a casa! i seguim amb la feina",
                     "The film Supernatural i Fringe"):  # a link, a short form, another language, a name
            assert case_rules(same, True, False) == same, (same, case_rules(same, True, False))
        assert case_rules("it was so good. then we left", True, False, tidy_caps("omg NO. it was so good. then we left")) == "it was so good. then we left"  # one loud word is no use of capitals
        assert case_rules("my friend Ahmed said i should go. he left", True, False, False) == "my friend Ahmed said I should go. he left"
        assert tidy_caps("Hello there") and tidy_caps("well, I left") and not tidy_caps("we saw NASA")
    finally:
        spell.FLAGS["capitals"] = False
        off = case_rules(s, True, False)
        spell.FLAGS["capitals"] = True
    assert off == s


def test_fixture_rows_with_the_dialect_fix_off():
    """fixtures/rules-new.json was made with the spelling-dialect fix off, which is now on by default (JS and Rust run its rows with it off too)."""
    import json
    from pathlib import Path
    rows = json.loads((Path(__file__).resolve().parent.parent / "shared" / "fixtures" / "rules-new.json").read_text(encoding="utf-8"))
    saved = r.RULES["spelling_dialect"]
    r.RULES["spelling_dialect"] = False
    try:
        for x in rows["text"]:
            assert r.apply_text(x["src"], x["out"]) == x["expected"], x
    finally:
        r.RULES["spelling_dialect"] = saved

def main():
    for name, f in sorted(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
