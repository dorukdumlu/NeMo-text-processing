# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# Copyright (c) 2026, Doruk Dumlu.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_DIGIT, NEMO_SPACE, GraphFst, convert_space
from nemo_text_processing.text_normalization.tr.graph_utils import (
    APOSTROPHE,
    LOWER_FIRST,
    TR_LOWER,
    lower_or_capitalized,
)
from nemo_text_processing.text_normalization.tr.inflection import (
    MARK,
    SOFTENING,
    get_suffix_rewrite,
    inflect_word,
    number_words,
    ordinal_word,
)

# Suffix chains read after a number word, in the archiphoneme notation of inflection.py:
# derivation + possessive + case + copula, e.g. "on sekizimde" (Im + DA), "on dörtteydi" (DA + (y)DI).
# The 2nd person singular possessive is left out: "altın" (gold) and "altı" + "n" are the same word.
DERIVATIONS = ("", "lI", "lIk", "sIz", "lAr", "lIlAr", "lIklAr")
POSSESSIVES = ("", "Im", "ImIz", "InIz", "(s)I", "lArI")
# after a vowel the possessive drops its vowel: "ikimiz", "ikiniz"
POSSESSIVES_AFTER_VOWEL = {"Im": "m", "ImIz": "mIz", "InIz": "nIz"}
VOWELS = "aeıioöuü"
CASES = ("", "(y)A", "(y)I", "DA", "DAn", "(n)In", "(y)lA", "DAki", "DAkilAr", "(n)Inki")
COPULAS = ("", "(y)DI", "(y)mIş", "(y)sA", "(y)ken", "DIr", "(y)Im", "(y)Iz", "(y)DIm", "(y)DIk")
# alone, without other suffixes: "beşer" (five each), "onca"
ALONE = ("(ş)Ar", "CA")
# after the 3rd person possessive a case suffix takes "n": "ikisine", "ikisinde"
AFTER_POSSESSIVE = {"(y)A": "nA", "(y)I": "nI", "DA": "nDA", "DAn": "nDAn", "DAki": "nDAki", "DAkilAr": "nDAkilAr"}
# Inflected forms that are more often another word: "birlik" (union), "birlikte" (together), "birim" (unit),
# "yedim", "yediler", "yediniz" (I/they/you ate). "on yedimde" and "on birimiz" are still read.
NOT_AFTER = {"bir": ("lIk",)}
NOT_LAST_WORDS = (
    "birim",
    "birime",
    "birimi",
    "birimde",
    "birimden",
    "birimin",
    "birimle",
    "yedim",
    "yediler",
    "yediniz",
)
# "yüzde" (percent) and "binde" (per mille) are read as words: "taksit sayısı dokuz yüzde iki faizle"
NOT_INFLECTED = ("yüzde", "binde")
# Words that start with a number word but are not one; they do not continue a run: "yirmi beş altın aldım"
NOT_NUMBER_WORDS = ("altın", "biraz", "birey", "birim", "birlik", "yedim", "yedin", "yedik", "yediler")

SCALES = ("bin", "milyon", "milyar", "trilyon", "katrilyon")
# "yüz" (face, swim) and "bin" (get on) alone stay words.
NOT_ALONE = ("yüz", "bin")
# Idioms, with any further suffix: "iki yüzü" (two faces), "iki yüzlü" (two-faced), "iki yüzsüz" (shameless);
# verbs: "yetmişti" (it was enough), "kırktı" (he sheared).
IDIOM_CHAINS = ("(s)I", "lI", "sIz")
VERB_HOMOGRAPHS = ("yetmiş", "kırk")
VERB_SUFFIXES = ("(y)DI", "(y)mIş", "(y)sA", "DIr", "(y)DIm", "(y)DIk")
# 1001-1019 are rare in speech, while "bin" + a small number is often the verb: "otobüse bin, on dakika sonra in"
NOT_DIGITS = tuple(str(n) for n in range(1001, 1020))


def suffix_chains(word: str) -> list:
    """The suffix chains read after a number word."""
    chains = list(ALONE)
    for derivation in DERIVATIONS:
        for possessive in POSSESSIVES:
            if not derivation and word[-1] in VOWELS:
                possessive = POSSESSIVES_AFTER_VOWEL.get(possessive, possessive)
            for case in CASES:
                if possessive in ("(s)I", "lArI"):
                    case = AFTER_POSSESSIVE.get(case, case)
                for copula in COPULAS if case in ("", "DA", "nDA") else ("",):
                    chain = derivation + possessive + case + copula
                    if chain:
                        chains.append(chain)
    return chains


class CardinalFst(GraphFst):
    """
    Finite state transducer for classifying cardinals, e.g.
        "iki bin yirmi altı" -> cardinal { integer: "2026" }
        "eksi on beş" -> cardinal { negative: "-" integer: "15" }
        "on ikiye" -> cardinal { integer: "12'ye" }, "on sekizimde" -> cardinal { integer: "18'imde" }

    Numbers below ten stay words ("bir şey", "beş"), as in the other languages; after "eksi" they are converted.
    The digits are written without thousand separators, as in the other languages.
    A suffix on the last word is written after an apostrophe, as Turkish spelling requires.

    Some numbers stay words because the same words are more often something else:
        - a suffix on "on" is the pronoun "o" ("otuz bin onu da ödedim"), a suffix on "yüz" after "bin" is "face"
          ("kırk bin yüzüne bakmadı"); "yüz" and "bin" alone are words;
        - a number ending in "bin bir" is usually followed by the article "bir" ("yirmi bin bir anda");
        - 1001-1019: "otobüse bin on dakika sonra in".
    Number words in a row that do not form one number are all kept as words (see keep_as_words).

    Args:
        tn_cardinal_tagger: TN cardinal tagger
        input_case: "lower_cased" or "cased"; cased input also accepts a capitalized first word
    """

    def __init__(self, tn_cardinal_tagger: GraphFst, input_case: str = "lower_cased"):
        super().__init__(name="cardinal", kind="classify")
        space = pynini.accep(NEMO_SPACE)
        letters = pynini.closure(TR_LOWER, 1)
        words_before = pynini.closure(letters + space)

        # spoken words -> digits; the TN graph also reads "1.250", drop that output
        spoken_to_digits = pynini.invert(pynini.arcmap(tn_cardinal_tagger.graph, map_type="rmweight"))
        spoken_to_digits = (spoken_to_digits @ pynini.closure(NEMO_DIGIT, 1)).optimize()
        self.graph = spoken_to_digits
        spoken = pynini.project(spoken_to_digits, "input")

        def spoken_for(digits):
            return pynini.project(pynini.union(*digits) @ pynini.invert(spoken_to_digits), "output")

        scale = pynini.union(*SCALES)
        below_ten = spoken_for("0123456789")
        below_ten_words = [w for w in number_words() if pynini.compose(w, below_ten).num_states() > 0]
        numbers = spoken - below_ten - spoken_for(NOT_DIGITS) - (words_before + scale + space + "bir")
        plain = (numbers - pynini.union(*NOT_ALONE)) @ spoken_to_digits

        # the last word with a suffix: "on ikiye" -> "on iki" + MARK + "ye"
        pairs, base_of = [], {}
        for word in number_words():
            stem = SOFTENING.get(word, word)
            for chain in suffix_chains(word):
                if chain.startswith(NOT_AFTER.get(word, ())):
                    continue
                inflected = inflect_word(word, chain)
                base = stem if inflected.startswith(stem) and not inflected.startswith(word) else word
                if inflected.startswith(base) and len(inflected) > len(base):
                    pairs.append((inflected, word + MARK + inflected[len(base) :]))
                    base_of[inflected] = word
        pairs = sorted(set(pairs))
        split_last = words_before + pynini.string_map(pairs)

        def with_suffix_of(number_set):
            return split_last @ ((number_set @ spoken_to_digits) + pynini.cross(MARK, "'") + letters)

        ends_in_common = words_before + pynini.union("on", scale + space + "yüz")
        suffix_numbers = numbers - pynini.union(*NOT_ALONE) - ends_in_common
        verbs = words_before + pynini.union(*[inflect_word(w, c) for w in VERB_HOMOGRAPHS for c in VERB_SUFFIXES])
        with_suffix = with_suffix_of(suffix_numbers)
        idioms = [c for c in suffix_chains("yüz") if c.startswith(IDIOM_CHAINS) and not c.startswith("lIk")]
        idioms = "iki " + pynini.union(*[inflect_word("yüz", c) for c in idioms])
        not_numbers = verbs | idioms | words_before + pynini.union(*NOT_INFLECTED, *NOT_LAST_WORDS)
        with_suffix = (pynini.project(with_suffix, "input") - not_numbers) @ with_suffix

        # the suffix already written after an apostrophe, rebuilt for the spoken word: "on beş'de" -> "15'te";
        # the apostrophe settles the reading, so "on'a" and "yüz'e" are numbers too
        written = (spoken + pynini.cross(APOSTROPHE, MARK) + letters) @ get_suffix_rewrite()
        with_suffix |= written @ with_suffix_of(spoken - below_ten)

        number = plain | with_suffix
        if input_case != "lower_cased":
            number = lower_or_capitalized(pynini.project(number, "input")) @ number
        number = number.optimize()

        # "eksi" before any number but "bir" ("eksi bir şey yok") and "sıfır"; a suffix on "on", "yüz", "bin" alone
        # is still a word ("eksi yüzde beş")
        signed_numbers = spoken - "bir" - "sıfır"
        minus = pynini.cross("eksi" + NEMO_SPACE, 'negative: "-" ')
        if input_case != "lower_cased":
            minus |= pynini.cross("Eksi" + NEMO_SPACE, 'negative: "-" ')
        negative = signed_numbers @ spoken_to_digits
        negative |= with_suffix_of(signed_numbers - pynini.union("on", *NOT_ALONE))
        negative |= written @ with_suffix_of(signed_numbers)
        signed = minus + pynutil.insert('integer: "') + negative + pynutil.insert('"')
        unsigned = pynutil.insert('integer: "') + number + pynutil.insert('"')
        self.fst = self.add_tokens(signed | unsigned).optimize()

        # Kept as words, at a cost between one cardinal and two (see tokenize_and_classify):
        # - number words followed by a form not read yet (an ordinal, a decimal, "binlerce"), so that
        #   "kırk dördüncü" does not become "40 dördüncü";
        # - two or more number words in a row that are not one number ("beş altı bin", "saat dokuz otuzda",
        #   "bin dokuz yüz doksan bin dokuz yüz doksan beş"), so that they are not split into wrong numbers.
        #   A suffix can only be on the last word of such a run, and "eksi"/"artı" only between two number words,
        #   so that "biri on iki bin", "yüz elli artı kdv" and "on iki bin onu" still read the number.
        number_word = pynini.union(*number_words())
        ordinal = pynini.union(*[ordinal_word(w) for w in number_words()]) + pynini.closure(TR_LOWER)
        plural = number_word + pynini.union("lerce", "larca") + pynini.closure(TR_LOWER)
        decimal = pynini.union("virgül", "buçuk") + pynini.closure(TR_LOWER)
        # the part after "virgül" can end in a suffix: "bir virgül otuz beş milyarlık"
        decimal += pynini.closure(space + number_word) + pynini.closure(space + number_word + letters, 0, 1)
        phrase = pynini.closure(number_word + space, 1) + (ordinal | plural | decimal) | plural

        def cased(words):
            return words | pynini.project(LOWER_FIRST @ words, "input")

        # The last word can also be any word that starts with a number word other than "on", "yüz", "bin"
        # ("onay", "yüzük", "bina") or a scale ("milyoner"): a suffix not read here ("on beşçik", "on beş bin
        # yetmişti") keeps the run.
        not_common = number_word - pynini.union("on", "yüz", *SCALES)
        plain_word = cased(number_word + pynini.closure("-" + number_word))
        not_number_words = pynini.union(*NOT_NUMBER_WORDS) + pynini.closure(TR_LOWER)
        last_word = cased((not_common + letters - not_number_words) | number_word + APOSTROPHE + letters)
        between = pynini.union("eksi", "artı") + space
        run = plain_word + (
            pynini.closure(space + pynini.closure(between, 0, 1) + plain_word, 1)
            + pynini.closure(space + last_word, 0, 1)
            | space + last_word
        )

        # "on beş yüzde": a suffixed "yüz"/"bin" after a digit ends a run, so that it is not read as "10 500'de"
        digit = pynini.union(*[w for w in number_words() if w in below_ten_words])
        common_inflected = pynini.union(*[i for i, w in base_of.items() if w in ("yüz", "bin")])
        run |= pynini.closure(plain_word + space, 1) + cased(digit) + space + cased(common_inflected)

        phrase |= run
        if input_case != "lower_cased":
            phrase |= pynini.project(LOWER_FIRST @ phrase, "input")
        self.keep_as_words = (pynutil.insert('name: "') + convert_space(phrase) + pynutil.insert('"')).optimize()
