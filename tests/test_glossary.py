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
