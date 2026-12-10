import httpx
import pytest
import respx

from dossier.research.search import BraveSearch, LocalCorpus, WikipediaSearch
from dossier.tools.registry import ToolError, TransientToolError


@respx.mock
def test_wikipedia_results_are_mapped_and_snippets_cleaned():
    respx.get("https://en.wikipedia.org/w/api.php").mock(
        return_value=httpx.Response(
            200,
            json={
                "query": {
                    "search": [
                        {
                            "title": "Eiffel Tower",
                            "snippet": 'The <span class="m">Eiffel</span> Tower &amp; more',
                        }
                    ]
                }
            },
        )
    )
    [hit] = WikipediaSearch().search("eiffel", limit=3)
    assert hit.url == "https://en.wikipedia.org/wiki/Eiffel_Tower"
    assert hit.snippet == "The Eiffel Tower & more"
    assert respx.calls.last.request.url.params["srlimit"] == "3"


@respx.mock
def test_wikipedia_no_results_is_an_empty_list():
    respx.get("https://en.wikipedia.org/w/api.php").mock(
        return_value=httpx.Response(200, json={"query": {"search": []}})
    )
    assert WikipediaSearch().search("zzzz") == []


@respx.mock
def test_search_server_errors_are_transient_and_client_errors_are_not():
    route = respx.get("https://en.wikipedia.org/w/api.php")
    route.mock(return_value=httpx.Response(503))
    with pytest.raises(TransientToolError):
        WikipediaSearch().search("x")
    route.mock(return_value=httpx.Response(400))
    with pytest.raises(ToolError):
        WikipediaSearch().search("x")


@respx.mock
def test_brave_sends_the_key_and_maps_results():
    route = respx.get("https://api.search.brave.com/res/v1/web/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "web": {"results": [{"title": "T", "url": "https://t", "description": "<b>d</b>"}]}
            },
        )
    )
    [hit] = BraveSearch("secret").search("q")
    assert (hit.title, hit.url, hit.snippet) == ("T", "https://t", "d")
    assert route.calls.last.request.headers["x-subscription-token"] == "secret"


def test_brave_requires_a_key():
    with pytest.raises(ToolError):
        BraveSearch("")


@pytest.fixture
def corpus(tmp_path):
    docs = {
        "eiffel": ("Eiffel Tower", "The Eiffel Tower in Paris was completed in 1889. It is iron."),
        "louvre": (
            "Louvre",
            "The Louvre in Paris is the largest art museum. It houses the Mona Lisa.",
        ),
        "everest": (
            "Mount Everest",
            "Everest is the highest mountain above sea level, in the Himalayas.",
        ),
    }
    for stem, (title, body) in docs.items():
        (tmp_path / f"{stem}.md").write_text(
            f"---\ntitle: {title}\nurl: https://corpus.test/{stem}\n---\n{body}\n"
        )
    return LocalCorpus(tmp_path)


def test_corpus_ranks_the_relevant_document_first(corpus):
    assert corpus.search("when was the Eiffel Tower completed")[0].url.endswith("/eiffel")
    assert corpus.search("highest mountain")[0].url.endswith("/everest")


def test_corpus_returns_nothing_for_unrelated_queries(corpus):
    assert corpus.search("quantum chromodynamics") == []


def test_corpus_respects_limit_and_is_deterministic(corpus):
    assert len(corpus.search("Paris", limit=1)) == 1
    assert corpus.search("Paris") == corpus.search("Paris")


def test_corpus_snippet_is_the_most_relevant_sentence(corpus):
    assert "Mona Lisa" in corpus.search("Mona Lisa")[0].snippet


def test_corpus_fetch_by_url_and_404(corpus):
    page = corpus.fetch("https://corpus.test/louvre")
    assert page.title == "Louvre" and "Mona Lisa" in page.text
    with pytest.raises(ToolError, match="404"):
        corpus.fetch("https://corpus.test/missing")


def test_empty_corpus_directory_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        LocalCorpus(tmp_path)
