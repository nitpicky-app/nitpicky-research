"""Everyday mistakes through the whole check, as the apps run it: each sentence on the left must come out as the one on the right, and the sentences of KEEP
must come out as they went in.

python -m nitpicky_model.test_everyday <model folder> [browser]     (browser: the Light model, as the extension runs it)
"""
import json
import sys
import tempfile
from pathlib import Path

from nitpicky_model import rust_engine

FIX = {
    # a word misspelled into another word, or into none
    "helo there! how you dong lad?": "hello there! how you doing lad?", "did you se the game last nihgt?": "did you see the game last night?",
    "Who si your teacher?": "Who is your teacher?", "Close the dor.": "Close the door.", "I am form Canada.": "I am from Canada.",
    "The wether is nice today.": "The weather is nice today.", "I'm so exited for the party!": "I'm so excited for the party!", "I want too go home.": "I want to go home.",
    "I love yo so much.": "I love you so much.", "He gave me good advise.": "He gave me good advice.", "Congratz on your new job!": "Congrats on your new job!",
    "What time is the meting?": "What time is the meeting?", "I dont konw waht to do.": "I don't know what to do.", "I had acomplished my goal.": "I had accomplished my goal.",
    "He behaved in such a mannor.": "He behaved in such a manner.", "We go through thses steps.": "We go through these steps.", "It is agains the law.": "It is against the law.",
    # letters and spaces that slipped, and words run together or apart
    "All over th eworld people do this.": "All over the world people do this.", "I will stop stayingu p late.": "I will stop staying up late.",
    "I need to goto the shop.": "I need to go to the shop.", "I have a lot of home work.": "I have a lot of homework.", "You shoul dn't worry.": "You shouldn't worry.",
    # days, months, places and big names
    "We leave on thrusday.": "We leave on Thursday.", "My birthday is in febuary.": "My birthday is in February.", "I live in califronia.": "I live in California.",
    "She speaks spanish and germen.": "She speaks Spanish and German.", "I saw it on yuotube.": "I saw it on YouTube.",
    "I uploaded it to hugginface.": "I uploaded it to Hugging Face.", "I asked chatgtp about it.": "I asked ChatGPT about it.", "The code is on gihub now.": "The code is on GitHub now.",
    "We met on linkdin.": "We met on LinkedIn.", "She posted it on tik tok.": "She posted it on TikTok.", "I paid with paypall.": "I paid with PayPal.",
    "Open it in photshop.": "Open it in Photoshop.", "We eat at mcdonalds.": "We eat at McDonald's.", "I found it on stackoverflow.": "I found it on Stack Overflow.",
    "I have lived here since march.": "I have lived here since March.",
    "I found it on google maps.": "I found it on Google Maps.", "We met on boxing day.": "We met on Boxing Day.", "I read about world war ii.": "I read about World War II.",
    "He works for nasa.": "He works for NASA.", "My belife in him was shaken.": "My belief in him was shaken.", "HEllo, how are you?": "Hello, how are you?", "We flew to kuala lumpur.": "We flew to Kuala Lumpur.", "I love valentines day.": "I love Valentine's Day.",
    # verb forms
    "He runned to the shop.": "He ran to the shop.", "They not want to go.": "They do not want to go.", "I not know what to do.": "I do not know what to do.",
    "They not going to the party.": "They're not going to the party.", "teh cat sat no the mat": "the cat sat on the mat", "Can you turn donw the music?": "Can you turn down the music?",
    "He did nt go there.": "He didn't go there.", "I love the city thay never sleeps.": "I love the city that never sleeps.",
    "Did you catched the train?": "Did you catch the train?", "The babys are crying.": "The babies are crying.",
    "My foots hurt.": "My feet hurt.", "The jackpot had runed their life.": "The jackpot had ruined their life.",
    # a doubled word, a wrong pair, and a fix that must not take a needed word with it
    "He saw the the movie.": "He saw the movie.", "He is always complain about his job.": "He is always complaining about his job.", "She has broke it.": "She has broken it.",
    "How much people are coming?": "How many people are coming?", "My feet's are cold.": "My feet are cold.",
    # rude words come out right, not as something else
    "This is fuking great.": "This is fucking great.", "What a bicth.": "What a bitch.", "He is such an ashole.": "He is such an asshole.",
    # the wrong one of two words
    "Your the best.": "You're the best.", "We went threw the park.": "We went through the park.", "I have to loose weight.": "I have to lose weight.",
    "Where are my close?": "Where are my clothes?", "I should of called.": "I should have called.", "Does anybody no where he is?": "Does anybody know where he is?",
    "Is there anyway to fix it?": "Is there any way to fix it?", "I was borne in 1998.": "I was born in 1998.",
    # a sentence in capitals gets its fixes in capitals
    "SHE HAVE TWO DOG AND ONE CATS.": "SHE HAS TWO DOGS AND ONE CAT.", "PLEASE STOP SEND ME THIS EMAILS!": "PLEASE STOP SENDING ME THESE EMAILS!",
    "I THINK THEIR GOING HOME TOMMOROW.": "I THINK THEY'RE GOING HOME TOMORROW.",
    # a first letter left out or typed before the word, a third s at the end, and a slip beside a slash
    "This is articularly true.": "This is particularly true.", "He sbegan to run.": "He began to run.", "What is your addresss?": "What is your address?",
    "The infantry/cavalary units moved.": "The infantry/cavalry units moved.",
    # misspellings the nearest word is not the fix of
    "He stood behing the door.": "He stood behind the door.", "Is this a unvalid number?": "Is this an invalid number?", "The car got stucked in the mud.": "The car got stuck in the mud.",
    "The statue of limitations has run out.": "The statute of limitations has run out.", "I can't walk, let along run.": "I can't walk, let alone run.",
    "He paid 50$ for it.": "He paid $50 for it.", "Neither of my brothers like fish.": "Neither of my brothers likes fish.", "Where you go yesterday?": "Where did you go yesterday?",
    "However their are many.": "However, there are many.", "If he waste time, he loses.": "If he wastes time, he loses.",
    # a word written twice, and words the model alone took for others
    "I could barely barely step.": "I could barely step.", "Your the best friend ever!": "You're the best friend ever!",
    "She was sick and therrefore stayed home.": "She was sick and therefore stayed home.", "I scored to goals in the first half.": "I scored two goals in the first half.",
}
KEEP = [
    "JOHN SMITH AND MARY JONES WENT TO PARIS IN MAY.", "FREE SHIPPING ON ALL ORDERS OVER FIFTY DOLLARS",
    "I knew you could do that if you tried.", "The basement never loses power.", "That threw a big wrench in their plans.",
    "We went to Frome last week.", "How did your The Grand Budapest Hotel posters come about?", "My friend Virginio lives in Rome.", "She works at a Trane factory.",
    "They sell vanilla, nopal, and walnut.", "The first commenters were kind.", "She's livin' the dream.", "The dong is the currency of Vietnam.", "Doig scored twice for Dundee.",
    "The pvalue is small.", "Yesss, we won!", "See src/componets for it.",
    "Helo Kitty is a brand from Japan.", "It'll be fine, but ok.", "idk tbh, he was lowkey right", "la persona mas importante es mi madre", "She said she would.", "And then he left. Just like that.",
    "We installed a tankless heater.", "Overbaking dries the bread out.",
    "The model is on Hugging Face.", "The code is on GitHub now.", "I met Ferrara and Nissen there.", "What you believe in may change.", "Arriving late may cost you.",
    "The troops moved in march formation.", "He kept hugging face pillows at night.", "I bought a new jersey for the match.", "We ate black sea bass.", "Two MPs lost their IDs and PCs.", "I am DMing her.", "i live in new zealand lol",
]


def main():
    folder, *mode = sys.argv[1:]
    texts = [*FIX, *KEEP]
    with tempfile.TemporaryDirectory() as t:
        steps, out = Path(t) / "steps.json", Path(t) / "out.json"
        steps.write_text(json.dumps([{"op": "check", "text": x} for x in texts]), encoding="utf-8")
        rust_engine.run("check", folder, str(steps), str(out), *mode)
        replies = json.loads(out.read_text(encoding="utf-8"))
    bad = 0
    for text, reply in zip(texts, replies):
        got = text
        for s in sorted(reply["suggestions"], key=lambda s: -s["start"]):
            got = got[:s["start"]] + s["replacement"] + got[s["end"]:]
        if got != FIX.get(text, text):
            bad += 1
            print(f"{text}\n   got  {got}\n   want {FIX.get(text, text)}")
    print(f"{len(texts) - bad} of {len(texts)} sentences are right")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
