import httpx
import pytest
import respx

from dossier.research.fetch import HttpPageFetcher, extract_text
from dossier.tools.registry import ToolError, TransientToolError

HTML = """<html><head><title>Tower</title><style>.x{}</style></head><body>
<nav>Home | About</nav><header>Site header</header>
<main><h1>The Tower</h1><p>It is tall.</p><script>evil()</script><p>Built in 1889.</p></main>
<footer>copyright</footer></body></html>"""


def PUBLIC(host):  # noqa: N802
    return ["93.184.216.34"]


def fetcher(**kw):
    kw.setdefault("resolver", PUBLIC)
    kw.setdefault("respect_robots", False)
    return HttpPageFetcher(**kw)


def test_extract_text_drops_boilerplate_and_keeps_main_content():
    title, text = extract_text(HTML)
    assert title == "Tower"
    assert "The Tower" in text and "Built in 1889." in text
    for junk in ("Home | About", "Site header", "evil()", "copyright"):
        assert junk not in text


def test_extract_text_falls_back_to_body_without_main():
    _, text = extract_text("<html><body><p>just a paragraph</p></body></html>")
    assert text == "just a paragraph"


@respx.mock
def test_fetch_returns_title_and_text():
    respx.get("https://ex.com/a").mock(
        return_value=httpx.Response(200, html=HTML, headers={"content-type": "text/html"})
    )
    page = fetcher().fetch("https://ex.com/a")
    assert page.title == "Tower" and "Built in 1889." in page.text


@pytest.mark.parametrize(
    "url", ["ftp://ex.com/x", "file:///etc/passwd", "javascript:alert(1)", "https:///nohost"]
)
def test_non_http_urls_are_refused(url):
    with pytest.raises(ToolError):
        fetcher().fetch(url)


@pytest.mark.parametrize(
    "address", ["127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "::1", "172.16.0.1"]
)
def test_private_addresses_are_refused(address):
    with pytest.raises(ToolError, match="non-public"):
        fetcher(resolver=lambda h: [address]).fetch("https://internal.example/x")


def test_allow_private_is_an_explicit_opt_in():
    with respx.mock:
        respx.get("http://localhost/x").mock(return_value=httpx.Response(200, text="hello"))
        page = HttpPageFetcher(allow_private=True, respect_robots=False).fetch("http://localhost/x")
    assert page.text == "hello"


@respx.mock
def test_redirect_to_private_address_is_blocked():
    respx.get("https://ex.com/r").mock(
        return_value=httpx.Response(302, headers={"location": "http://metadata.internal/"})
    )

    def resolver(host):
        return ["169.254.169.254"] if host == "metadata.internal" else ["93.184.216.34"]

    with pytest.raises(ToolError, match="non-public"):
        fetcher(resolver=resolver).fetch("https://ex.com/r")


@respx.mock
def test_redirects_are_followed_and_final_url_reported():
    respx.get("https://ex.com/old").mock(
        return_value=httpx.Response(301, headers={"location": "/new"})
    )
    respx.get("https://ex.com/new").mock(
        return_value=httpx.Response(200, html=HTML, headers={"content-type": "text/html"})
    )
    assert fetcher().fetch("https://ex.com/old").url == "https://ex.com/new"


@respx.mock
def test_redirect_loop_is_cut_off():
    respx.get("https://ex.com/loop").mock(
        return_value=httpx.Response(302, headers={"location": "/loop"})
    )
    with pytest.raises(ToolError, match="too many redirects"):
        fetcher().fetch("https://ex.com/loop")


@respx.mock
@pytest.mark.parametrize("status", [429, 500, 503])
def test_retryable_statuses_raise_transient(status):
    respx.get("https://ex.com/x").mock(return_value=httpx.Response(status))
    with pytest.raises(TransientToolError):
        fetcher().fetch("https://ex.com/x")


@respx.mock
@pytest.mark.parametrize("status", [401, 403, 404, 410])
def test_client_errors_are_permanent(status):
    respx.get("https://ex.com/x").mock(return_value=httpx.Response(status))
    with pytest.raises(ToolError) as info:
        fetcher().fetch("https://ex.com/x")
    assert not isinstance(info.value, TransientToolError)


@respx.mock
def test_timeout_is_transient():
    respx.get("https://ex.com/x").mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(TransientToolError, match="timed out"):
        fetcher().fetch("https://ex.com/x")


@respx.mock
def test_binary_content_is_refused():
    respx.get("https://ex.com/x").mock(
        return_value=httpx.Response(
            200, content=b"%PDF", headers={"content-type": "application/pdf"}
        )
    )
    with pytest.raises(ToolError, match="unsupported content type"):
        fetcher().fetch("https://ex.com/x")


@respx.mock
def test_oversized_page_is_refused():
    respx.get("https://ex.com/x").mock(
        return_value=httpx.Response(
            200, content=b"a" * 5000, headers={"content-type": "text/plain"}
        )
    )
    with pytest.raises(ToolError, match="larger than"):
        fetcher(max_bytes=1000).fetch("https://ex.com/x")


@respx.mock
def test_empty_page_explains_javascript_hint():
    respx.get("https://ex.com/x").mock(
        return_value=httpx.Response(200, html="<html><body><script>x()</script></body></html>")
    )
    with pytest.raises(ToolError, match="JavaScript"):
        fetcher().fetch("https://ex.com/x")


@respx.mock
def test_robots_txt_is_honoured_and_cached():
    robots = respx.get("https://ex.com/robots.txt").mock(
        return_value=httpx.Response(200, text="User-agent: *\nDisallow: /private\n")
    )
    respx.get("https://ex.com/public").mock(return_value=httpx.Response(200, text="ok"))
    f = fetcher(respect_robots=True)
    assert f.fetch("https://ex.com/public").text == "ok"
    with pytest.raises(ToolError, match="robots.txt"):
        f.fetch("https://ex.com/private/page")
    assert robots.call_count == 1


@respx.mock
def test_missing_robots_txt_allows_fetching():
    respx.get("https://ex.com/robots.txt").mock(return_value=httpx.Response(404))
    respx.get("https://ex.com/x").mock(return_value=httpx.Response(200, text="ok"))
    assert fetcher(respect_robots=True).fetch("https://ex.com/x").text == "ok"
