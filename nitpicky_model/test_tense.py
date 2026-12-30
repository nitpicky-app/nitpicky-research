"""The edit checker's extra fixes may not move a verb to another tense. Form and agreement fixes are no tense change."""
import pytest

from nitpicky_model.tense import moves_tense


def edit(marked, new):
    """"He [do] it", "did" -> the arguments of moves_tense."""
    start, end = marked.index("["), marked.index("]") - 1
    return marked.replace("[", "").replace("]", ""), start, end, new


MOVES = [
    ("the percentage of unemployment [does] not change", "did"),
    ("The percentage of other groups [falls] moderately", "fell"),
    ("the number of residents who [go] abroad", "went"),
    ("the level of unemployment [is] lower", "was"),
    ("America and Sweden [have] the same trend", "had"),
    ("producing of this books [remains] stable", "remained"),
    ("these results [have been changing] during the period", "changed"),
    ("They [walked] home", "walk"),
    ("He [doesn't] know", "didn't"),
    ("He [doesn’t] know", "didn’t"),
    ("I think [it's] fine", "it was"),
    ("They said [they're] late", "they were"),
    ("I [can] swim", "could"),
    ("We [won't] go", "wouldn't"),
    ("She [goes] home", "will go"),
    ("I[ ]go there", " will "),
    ("We [have finished] the work", "finished"),
    ("We [finished] the work", "have finished"),
    ("The walls [are paper thin]", "were paper-thin"),
    ("I [go] there yesterday", "went"),  # strict: a named time is no excuse for an extra fix
]
KEEPS = [
    ("He [go] to school", "goes"),
    ("there [are] a great variety", "is"),
    ("He [don't] know", "doesn't"),
    ("He didn't [went] home", "go"),
    ("I want to [went] home", "go"),
    ("She can [played] well", "play"),
    ("It is [call] football", "called"),
    ("They have [finish] it", "finished"),
    ("goods [produce] by China", "produced"),
    ("I [seen] it", "have seen"),
    ("I [been] there", "have been"),
    ("[We] mad about it", "We are"),
    ("It [called] football", "is called"),
    ("some of [them ]caused by it", "them are "),
    ("the [prefer] way", "preferred"),
    ("to [introducing] laws", "introduce"),
    ("we [discuss about] it", "discuss"),
    ("[They're] late", "They are"),
    ("an increase [of] sales", "in"),
    ("[internet]", "the Internet"),
    ("which [that] is", ""),
    ("We should [hvae] brought a map", "have"),
    ("He should [havee] told me", "have"),
]


@pytest.mark.parametrize("marked,new", MOVES)
def test_tense_changes_are_seen(marked, new):
    assert moves_tense(*edit(marked, new))


@pytest.mark.parametrize("marked,new", KEEPS)
def test_form_and_agreement_fixes_are_not(marked, new):
    assert not moves_tense(*edit(marked, new))


def test_a_named_time_can_excuse_it():
    assert not moves_tense(*edit("I [go] there yesterday", "went"), timed=True)
    assert moves_tense(*edit("I [go] there every year", "went"), timed=True)
    assert not moves_tense(*edit("She got up and [look] around", "looked"), timed=True)
    assert moves_tense(*edit("I received the wrong size and [want] to exchange it", "wanted"), timed=True)
