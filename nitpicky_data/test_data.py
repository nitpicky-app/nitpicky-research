"""Run: uv run python -m nitpicky_data.test_data"""
import random
from collections import Counter

import spacy

from .gutenberg import paragraphs, usable
from .casual_set import fit as casual_fit, style_of
from .inject import (FAMILIES, WEIGHTS, article, extra_article, capital, collocation, confusable, inject, match_case, morph, noun_number, preposition, preposition_use,
                     pronoun, punctuation, rare_confusable, tense, third_person, uncountable, word_order)
from .c4 import pairs as c4_pairs
from .lang8 import keep, repair_spacing
from .open_set import web_sentence
from .restraint import build as restraint_runs, with_target_copies, without_injected
from .scale import ONE_SENTENCE, clean_pools, mixes
from .sources import DANGLING, clean_wikitext
from .voice_set import REPEAT, is_fragment

SENTENCES = [
    "The children have gone to the park with their friends, and they don't want to leave.",
    "We ate lunch with John in Paris last week.",
    "She writes a letter to her mother every week.",
    "We were quite happy about the results of the study.",
    "He is an honest man who walks to work in the morning.",
    "It's a long way from here, but the road is good.",
    "Your dog has eaten the books on the table.",
    "These books are for every student in this class.",
    "We discussed the plan and she gave me much information about the weather.",
    "He took a photo because he made a decision to wait for the heavy rain to stop.",
    "Last week my sister carefully drove the bigger car, and we talked to them.",
    "We know that everyone is here, and he can see that she is happy.",
]


def main():
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    docs = list(nlp.pipe(SENTENCES))
    assert set(WEIGHTS) == set(FAMILIES)

    # Every family fires on some sentence, and every one of its edits changes the text in range.
    for name, family in FAMILIES.items():
        rng = random.Random(1)
        edits = [(d, e) for d in docs for e in family(d, rng)]
        assert edits, f"{name} never applied"
        for doc, (start, end, new) in edits:
            assert 0 <= start <= end <= len(doc.text), (name, start, end)
            assert new != doc.text[start:end], (name, doc.text, start, end, new)

    # Corrupted sentences differ, are reproducible, and cover the error families.
    runs = [(inject(d, random.Random(i)), d.text) for i in range(400) for d in docs]
    results = [r for r, _ in runs if r]
    assert len(results) > 2000
    assert all(r[0] not in SENTENCES for r in results)
    used = Counter(f for _, fams in results for f in fams)
    assert set(used) == set(WEIGHTS), used
    assert inject(docs[0], random.Random(5)) == inject(docs[0], random.Random(5))
    # Most sentences keep the bulk of their words, so the fix stays a minimal edit.
    lengths = [abs(len(r[0].split()) - len(s.split())) for r, s in runs if r]
    assert sum(lengths) / len(lengths) < 2

    assert match_case("are", "Is") == "Are" and match_case("are", "is") == "are"
    assert (third_person("go"), third_person("carry"), third_person("walk")) == ("goes", "carries", "walks")

    assert usable("And then it rained.") and usable('"Not now," she said.')
    assert not usable("lowercase start.")
    assert not usable("Thou art here.")
    assert not usable('An "unbalanced quote.')
    assert not usable("It cost _nothing_ at all.")

    book = "header\n*** START OF THE BOOK ***\n\nOne line\nwrapped.\n\nTwo.\n\n*** END OF THE BOOK ***\nfooter"
    assert paragraphs(book) == ["One line wrapped.", "Two."]

    # Injected article and noun errors must leave the sentence wrong, not just different.
    rng = random.Random(1)
    def changed(family, text):
        doc = nlp(text)
        return {doc.text[:s] + new + doc.text[e:] for s, e, new in family(doc, rng)}
    assert "We sat on a table." not in changed(article, "We sat on the table.")
    assert "We read the results of the studies." not in changed(noun_number, "We read the results of the study.")
    assert "She works every weeks." in changed(noun_number, "She works every week.")
    assert "He saw an dog." in changed(article, "He saw a dog.")
    assert "We got an information." in changed(article, "We got information.") or "We got a information." in changed(article, "We got information.")

    # The new error types, each leaving the sentence wrong.
    assert not changed(tense, "He walks home.") and not changed(tense, "He walked home."), "with nothing to contradict it, a tense is fine"
    assert "He is home yesterday." in changed(tense, "He was home yesterday.")
    assert "She looked up and walks away." in changed(tense, "She looked up and walked away.")
    assert "Me went home." in changed(pronoun, "I went home.")
    assert "She gave it to he." in changed(pronoun, "She gave it to him.")
    assert "They sold them house." in changed(pronoun, "They sold their house.")
    assert "She drove careful." in changed(morph, "She drove carefully.")
    assert "It was more bigger." not in changed(morph, "It was bigger.") and "It was more big." in changed(morph, "It was bigger.")
    assert "It is a house big." in changed(word_order, "It is a big house.")
    assert "We go always there." in changed(word_order, "We always go there.")
    assert "We go school." in changed(preposition, "We go to school.")
    assert "i love cats." in changed(capital, "I love cats.")
    assert "We saw paris." in changed(capital, "We saw Paris.")
    assert "We saw alot." in changed(capital, "We saw a lot.")
    assert "Every one came." in changed(capital, "Everyone came.")
    assert "We left and they stayed behind." in changed(punctuation, "We left, and they stayed behind.")
    assert "The young man, went home." in changed(punctuation, "The young man went home.")
    # A fragment is fine as it is, so the error must not teach the model to complete fragments.
    assert "Long day." not in changed(article, "The long day.")
    assert "Long road ahead lies open." in changed(article, "The long road ahead lies open.")

    # The errors learners make that the first model missed.
    assert "He gave me many informations." in changed(uncountable, "He gave me much information.")
    assert "We need advices now." in changed(uncountable, "We need advice now.")
    assert "We discussed about the problem." in changed(preposition_use, "We discussed the problem.")
    assert "It depends of the weather." in changed(preposition_use, "It depends on the weather.")
    assert "I waited the bus." in changed(preposition_use, "I waited for the bus.")
    assert "She made a photo of the mountain." in changed(collocation, "She took a photo of the mountain.")
    assert "He did a mistake." in changed(collocation, "He made a mistake.")
    assert "We left in strong rain." in changed(collocation, "We left in heavy rain.")
    assert "The news had a big affect on me." in changed(confusable, "The news had a big effect on me.")
    assert "The news had a big affect on me." in changed(rare_confusable, "The news had a big effect on me.")
    assert not changed(rare_confusable, "I want to go there.")

    # A sentence with a rare pattern usually gets that error, or the model would hardly ever see it.
    effect = nlp("The news had a big effect on me.")
    hits = sum("affect" in inject(effect, random.Random(i))[0] for i in range(200))
    assert hits > 100, hits

    # Wikitext comes out as plain prose.
    wiki = "{{date|May 1, 2010}}\n{{w|outer {{inner}}}}Mr [[John Smith|Smith]] went to [[Paris]].<ref>x</ref> '''Bold''' text.\n==Sources==\n* item\n[[Category:News]]"
    assert clean_wikitext(wiki) == "Mr Smith went to Paris. Bold text."
    wiki = "Former {{w|Massachusetts}} Governor {{w|Mitt Romney|Romney}} won{{date|May 1, 2010}} &mdash; easily."
    assert clean_wikitext(wiki) == "Former Massachusetts Governor Romney won — easily."

    # Style choices are never removed as if they were errors.
    assert "Red, white, blue and green cars sat there at last all day long." not in changed(punctuation, "Red, white, blue, and green cars sat there at last all day long.")
    assert "I left my coat here" not in changed(punctuation, "I left my coat here.")
    assert not usable('Speaking at Gaza\'s , he asked.')
    assert DANGLING.search("They want a ban on.") and not DANGLING.search("They want a ban on it.")

    assert not usable("The Suicide of Thought IV.")
    assert not usable("Brushing the eggshell away).")
    assert not usable("Pay attention to your impert'nence.")
    assert not usable("Well, you are a lot,' he shouted back.")
    assert usable("It's the dog's bone, and we don't mind.")

    assert REPEAT.search("It was very, very cold.") and REPEAT.search("It was very very cold.")
    assert REPEAT.search("Nothing could stop it, nothing could take it away.")
    assert REPEAT.search('"No, no," she said.')
    assert not REPEAT.search("He ate the cake.")
    assert not REPEAT.search("She gave her her loaf.")
    assert not REPEAT.search("It sounds like that that is wrong.")

    assert is_fragment("Not a chance.", nlp) and is_fragment("Time to get out the fur coat.", nlp)
    assert not is_fragment("Memories awoke in him.", nlp)
    assert not is_fragment("Come in now.", nlp)
    assert not is_fragment("The Dark Side of Town.", nlp)

    # cLang-8's real corrections stay, and its processing leftovers and full rewrites don't.
    assert keep("I think that today was good day.", "I think that today was a good day.")
    assert keep("alot of people came here.", "a lot of people came here.")
    assert keep("Same words are fine here.", "Same words are fine here.")
    assert not keep("It's hot and humid today.:'(", "It's hot and humid today .:'(")
    assert not keep('I took an account in "Justin.', 'I took an account in " Justin.')
    assert not keep("I know the former song:P", "I know the former song: P")
    assert not keep('"I got it," he said to me.', 'I got it," he said to me.')
    assert not keep('He said "Stop" and "Go" to me.', 'He said " Stop " and "Go" to me.')  # the source's own closing quote doesn't excuse it
    assert repair_spacing('He said "Why not?" and "well," to me.', 'He said, " Why not ?" and " well ," to me.') == 'He said, "Why not?" and "well," to me.'
    assert repair_spacing("Don't get 'em now - later.", "Don't get' em now-later.") == "Don't get 'em now - later."
    assert repair_spacing("We saw it,a dog ran .", "We saw it, a dog ran.") == "We saw it, a dog ran."  # real spacing fixes stay
    assert repair_spacing("She go home.", "She goes home.") == "She goes home."
    assert not keep("I went to the shop to buy some milk.", "Yesterday afternoon a trip for dairy products was made by me.")
    assert not keep("Too short", "Too short now")
    assert not keep("I didn't expect we can drink.", "I did n't expect we could drink.")
    assert keep("I didn't expect we can drink.", "I didn't expect we could drink.")
    fixed = {"kind": "learner", "input": "It was good day today.", "target": "It was a good day today."}
    damaged = {"kind": "learner", "input": "I didn't see it today.", "target": "I did n't see it today."}
    theirs = {"kind": "no_change", "input": "It was fine today.", "target": "It was fine today."}
    ours = {"kind": "no_change", "input": "A clean one here.", "target": "A clean one here."}
    injected = {"kind": "injected", "source": "wikinews", "doc": "a", "task": "gec", "input": "A clean one hear.", "target": "A clean one here."}
    repeat = {**injected, "target": "It was fine today."}
    assert without_injected([fixed, theirs, injected, repeat]) == [fixed, theirs, {"kind": "no_change", "source": "wikinews", "doc": "a", "task": "gec", "input": "A clean one here.", "target": "A clean one here."}]
    pool = [{"kind": "injected", "source": "s", "doc": str(i), "task": "gec", "input": f"bad {i}", "target": f"Clean {i}."} for i in range(10)]
    pool += [{"kind": "no_change", "source": "s", "doc": "n", "task": "gec", "input": "Clean 3.", "target": "Clean 3."}]
    used, clean = clean_pools(pool, 4)
    assert len(used) == 4 and not {r["target"] for r in used} & {r["input"] for r in clean} and len({r["input"] for r in clean}) == len(clean) == 6
    row = lambda kind, i: {"kind": kind, "input": f"{kind} {i}", "target": f"{kind} {i}"}
    a, b = mixes([row("learner", i) for i in range(200)], [row("cl8", i) for i in range(100)], [row("clean", i) for i in range(100)], [row("injected", i) for i in range(100)], 100)
    unchanged = lambda rows: sorted(r["input"] for r in rows if r["kind"] in ("cl8", "clean"))
    assert len(a) == len(b) == 100 and unchanged(a) == unchanged(b) and len(unchanged(a)) == 40
    assert sum(r["kind"] == "injected" for r in b) == 15 and {r["input"] for r in b if r["kind"] == "learner"} < {r["input"] for r in a if r["kind"] == "learner"}
    assert ONE_SENTENCE.search("It rained. Then it stopped.") and not ONE_SENTENCE.search("Mr. Smith left at 5 p.m. today.") and not ONE_SENTENCE.search("Wait... what?")
    from .wi_stage import tidy
    assert [tidy(s) for s in ("a medium - sized city", "and / or", "costs $ 5", "the students ' books")] == ["a medium-sized city", "and/or", "costs $5", "the students' books"]
    copied = with_target_copies([fixed, theirs, damaged])
    assert sorted(r["kind"] for r in copied) == ["learner", "no_change"] and all(r["input"] == r["target"] for r in copied if r["kind"] == "no_change")
    assert {r["input"] for r in copied if r["kind"] == "no_change"} == {fixed["target"]}
    runs = restraint_runs([fixed, damaged, theirs], [ours])
    assert sorted(map(str, runs["learnerfix"])) == sorted(map(str, [fixed, theirs])) and sorted(map(str, runs["learnerclean"])) == sorted(map(str, [fixed, ours]))
    assert not keep("今日は good day today friends.", "It is a good day today, friends.")

    # An unnecessary article, only where it leaves the sentence wrong.
    extra = {doc.text[:s] + new + doc.text[e:] for s, e, new in extra_article(nlp("We ate lunch with John in Paris last week."), random.Random(1)) for doc in [nlp("We ate lunch with John in Paris last week.")]}
    assert {"We ate the lunch with John in Paris last week.", "We ate lunch with the John in Paris last week.", "We ate lunch with John in the Paris last week.", "We ate lunch with John in Paris the last week."} == extra, extra
    assert not extra_article(nlp("The dog saw the big house."), random.Random(1))
    assert "the my" in " ".join(nlp("I saw my friend.").text[:s] + new + nlp("I saw my friend.").text[e:] for s, e, new in extra_article(nlp("I saw my friend."), random.Random(1)))
    # The open set's clean web sentences.
    assert web_sentence("We went to the shop to buy some milk.")
    for bad in ("Focus on what i have obtained.", "It was was late today.", "We dont know why.", "It came,and went.", "Visit https://example.com for more.", "Call 555 123 4567 today.", "1. The first item here.", "lowercase start here.", "No ending"):
        assert not web_sentence(bad), bad

    # The casual style test keeps deliberate repetition, and drops slips a model should fix.
    assert style_of("It was really really good.", True) == "repetition" and style_of("Dark, dark room.", False) == "repetition" and style_of("Cheap cheap cheap!", False) == "repetition"
    for slip in ("Chicken salad salad is great.", "We saw the the dog.", "And and so we left.", "Um, we went home.", "It was a- a good day.", "We ca 'nt go."):
        assert not casual_fit(slip), slip
    assert casual_fit("It was really really good.") and casual_fit("Thanks for the reminder.") and not casual_fit("Genoa City, Wis.")

    # C4_200M: broken lines, unchanged pairs, repeats and rewrites are skipped.
    found = list(c4_pairs(["She go home today.\tShe goes home today.\r\n", "no tab here\n", "It is the same.\tIt is the same.\n",
                           "She go home today.\tShe goes home now.\n", "I went to the shop to buy some milk.\tYesterday afternoon a trip for dairy products was made by me.\n"]))
    assert [(r["input"], r["target"]) for r in found] == [("She go home today.", "She goes home today.")]

    print(Counter(f for _, fams in results for f in fams).most_common())
    for i, doc in enumerate(docs * 4):
        result = inject(doc, random.Random(100 + i))
        print(f"{doc.text}\n  -> {result[0]}  {result[1]}")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
