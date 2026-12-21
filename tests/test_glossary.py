from mcp_asr_mt.backends import TermHint
from mcp_asr_mt.glossary import Glossary
from tests.conftest import REPO_ROOT


def test_matches_term_and_translations_ignoring_case_and_spaces(glossary):
    for query in ["speech recognition", "Speech  Recognition", "РАСПАЗНАВАННЕ маўлення"]:
        assert [e.term for e in glossary.lookup(query)] == ["speech recognition"]


def test_target_lang_keeps_only_that_language(glossary):
    [entry] = glossary.lookup("dataset", target_lang="ru")

    assert entry.translations == {"ru": ["набор данных", "датасет"]}
    assert entry.note == "prefer the first form"


def test_target_lang_without_translation_drops_the_entry(glossary):
    assert glossary.lookup("dataset", target_lang="be") == []


def test_lookup_does_not_change_the_glossary(glossary):
    glossary.lookup("speech recognition", target_lang="pl")

    assert set(glossary.lookup("speech recognition")[0].translations) == {"pl", "be"}


def test_unknown_term(glossary):
    assert glossary.lookup("transformer") == []


def test_missing_file_gives_empty_glossary(tmp_path):
    assert Glossary.load(tmp_path / "missing.yaml").entries == []


def test_repo_glossary_loads():
    glossary = Glossary.load(REPO_ROOT / "data" / "glossary.yaml")

    assert glossary.lookup("tłumaczenie maszynowe")[0].term == "machine translation"


def test_find_in_text_returns_target_translations(glossary):
    hints = glossary.find_in_text("Our Speech  Recognition model works.", "en", "pl")

    assert hints == [TermHint("speech recognition", "rozpoznawanie mowy")]


def test_find_in_text_from_a_translation_back_to_the_term(glossary):
    hints = glossary.find_in_text("Rozpoznawanie mowy działa.", "pl", "en")

    assert hints == [TermHint("rozpoznawanie mowy", "speech recognition")]


def test_find_in_text_matches_whole_words_only(glossary):
    assert glossary.find_in_text("Datasets are big.", "en", "ru") == []
    assert glossary.find_in_text("A dataset is big.", "en", "ru") == [
        TermHint("dataset", "набор данных")
    ]


def test_find_in_text_skips_terms_without_a_target_translation(glossary):
    assert glossary.find_in_text("A dataset is big.", "en", "be") == []


def test_find_in_text_only_matches_the_source_language(glossary):
    # "dataset" is an English term; in Polish text it is not looked for.
    assert glossary.find_in_text("Mamy dataset.", "pl", "ru") == []
