from dossier.research.sources import SourceRegistry, normalize, verify_quote

PAGE = (
    "The Eiffel Tower was completed in 1889. It is 330 metres tall — including antennas.\n\n"
    "Gustave Eiffel’s company designed and built it."
)


def registry():
    r = SourceRegistry()
    r.add("https://example.com/eiffel", "Eiffel", PAGE)
    return r


def test_ids_are_sequential_and_urls_deduplicated():
    r = SourceRegistry()
    a = r.add("https://a", "A", "x")
    b = r.add("https://b", "B", "y")
    again = r.add("https://a", "A", "x")
    assert (a.id, b.id, again.id) == ("S1", "S2", "S1")
    assert len(r) == 2


def test_lookup_is_case_and_space_tolerant():
    assert registry().get(" s1 ").title == "Eiffel"
    assert registry().get("S9") is None


def test_exact_quote_verifies():
    assert verify_quote(registry(), "S1", "The Eiffel Tower was completed in 1889.").ok


def test_quote_survives_case_whitespace_dashes_and_smart_quotes():
    r = registry()
    assert verify_quote(r, "S1", "it is 330 METRES   tall - including antennas").ok
    assert verify_quote(r, "S1", "Gustave Eiffel's company designed and built it").ok


def test_paraphrase_is_rejected():
    verdict = verify_quote(registry(), "S1", "The tower was finished in the year 1889")
    assert not verdict.ok and "not found verbatim" in verdict.reason


def test_unknown_source_is_rejected_and_lists_known_ids():
    verdict = verify_quote(registry(), "S7", "The Eiffel Tower was completed in 1889.")
    assert not verdict.ok and "S1" in verdict.reason


def test_too_short_and_too_long_quotes_are_rejected():
    r = registry()
    assert "too short" in verify_quote(r, "S1", "1889").reason
    assert "too long" in verify_quote(r, "S1", "word " * 200).reason


def test_normalize_is_idempotent():
    once = normalize(PAGE)
    assert normalize(once) == once
