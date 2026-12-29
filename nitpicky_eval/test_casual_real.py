"""Self-check for nitpicky_eval/casual_real.py (no models, no data): python -m nitpicky_eval.test_casual_real"""
from collections import Counter

from .casual_real import bot_user, edit_kinds, half_for, score, usable


def main():
    # message filters: a reason, or None when the message is kept
    assert usable("naps are good") is None
    assert usable("@society_vi Yikes, that is wild 🫣") is None  # handles and emoji stay; three words with letters
    assert usable("lol") == "length"
    assert usable("https://t.co/VCSp5c8At4 https://t.co/abc") == "length"  # links only
    assert usable("🫣🫣🫣 🧵🧵") == "length"  # emoji only
    assert usable(" ".join(["word"] * 61)) == "length"
    assert usable("c'est la vie mon ami vraiment") == "english"  # no English small word
    assert usable("Привет как дела у тебя") == "english"  # not ASCII letters
    assert usable("Por que no me dices la verdad") == "english"  # Spanish: 'no', 'me' are English words too
    assert usable("Ich bin so müde und ich will nicht") == "english"
    assert usable("het is een mooie dag vandaag") == "english"
    assert usable("I went to the cafe de Paris") is None  # one foreign word among English ones
    assert usable("Ti si andjeo bila i ostala") == "english"  # most words aren't English (dictionary share)
    assert usable("Muistahan koulutusaineisto on saakka itsenaisesti") == "english"
    assert usable("Manana se celebra el Campeonato de Extremadura a falta") == "english"
    assert usable("lmao ur so dumb fr ngl") is None and usable("dont know whats up tbh") is None  # slang is English
    assert usable("line one is here\nline two is here") == "multiline"
    assert usable("Candy crush isn�t the right one") == "mojibake"
    assert usable("> quoted text is here") == "markup" and usable("see [this](http://x.y) for it") == "markup"
    assert usable("hey <@1234> are you there") == "markup"
    # bot-like users: mostly links/hashtags, or many messages on one template
    assert bot_user({"n": 10, "linky": 6, "english": 10, "templates": Counter()})
    assert bot_user({"n": 10, "linky": 0, "english": 10, "templates": Counter({"new video is up": 6})})
    assert bot_user({"n": 10, "linky": 0, "english": 4, "templates": Counter()})  # a mostly non-English account
    assert not bot_user({"n": 10, "linky": 2, "english": 9, "templates": Counter({"lol yeah": 5})})
    assert not bot_user({"n": 1000, "linky": 100, "english": 990, "templates": Counter({"@ thank you so much!": 30})})  # 3%
    assert bot_user({"n": 1000, "linky": 100, "english": 990, "templates": Counter({"new blog post: <url>": 60})})  # 6%
    # halves: by user; with a thread, user and thread must hash to the same half (else dropped), so neither is in both
    for u in ("a", "b", "c", "d"):
        assert half_for(u, None) in ("dev", "test")
        for t in ("t1", "t2", "t3"):
            assert half_for(u, t) in (half_for(u, None), None) and half_for(u, t) in (half_for(t, None), None)
    # edit kinds, one per changed word (paired one to one when a replaced run has the same length)
    assert edit_kinds("i dont know lol", "I don't know, lol") == Counter({"capitalization": 1, "punctuation": 2})
    assert edit_kinds("teh game is fun", "the game is fun") == Counter({"spelling": 1})
    assert edit_kinds("I going home", "I am going home") == Counter({"insert": 1})
    assert edit_kinds("it was was fun", "it was fun") == Counter({"other": 1})  # a deletion
    assert edit_kinds("we win alot", "we win a lot") == Counter({"spelling": 1})
    assert edit_kinds("same text", "same text") == Counter()
    # the score: share of messages changed, edits per 100 words, by kind, per source
    rows = [{"id": "1", "source": "reddit", "text": "i dont know lol"}, {"id": "2", "source": "reddit", "text": "naps are good"},
            {"id": "3", "source": "discord", "text": "teh game is fun"}]
    got = score({"1": "I don't know, lol", "2": "naps are good", "3": "teh game is fun"}, rows)
    assert got["reddit"]["changed"] == 50.0 and got["reddit"]["n"] == 2 and got["discord"]["changed"] == 0.0
    assert abs(got["reddit"]["edits_per_100"] - 100 * 3 / 7) < 1e-9 and got["reddit"]["kinds"]["punctuation"] == 2
    assert abs(got["all"]["changed"] - 100 / 3) < 1e-9 and got["all"]["words"] == 11
    print("test_casual_real ok")


if __name__ == "__main__":
    main()
