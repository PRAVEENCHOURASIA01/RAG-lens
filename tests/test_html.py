from rag_lens.ingest.html import html_to_text

PAGE = """<html><head><title>T</title><script>var x = 1;</script></head><body>
<nav>Menu item</nav>
<main>
<span class="visually-hidden">Hidden title</span>
<h1>Guide<a class="headerlink" href="#">¶</a></h1>
<p>First   paragraph &amp; more.</p>
<ul><li>one</li><li>two</li></ul>
<ol><li>first</li><li>second</li></ol>
<pre>def f():
    return 1</pre>
<dl><dt>Author:</dt>
<dd>Ada</dd></dl>
<table><tr><th>k</th><th>v</th></tr><tr><td>a</td><td>1</td></tr></table>
<h2>Next</h2><p>Line<br>break</p>
</main>
<footer>Footer text</footer>
</body></html>"""


def test_html_keeps_main_content_as_markdown_like_text() -> None:
    text = html_to_text(PAGE)
    assert "# Guide\n\nFirst paragraph & more." in text
    assert "- one\n- two" in text
    assert "1. first\n2. second" in text
    assert "```\ndef f():\n    return 1\n```" in text
    assert "Author: Ada\n" in text
    assert "| k | v |" in text
    assert "## Next\n\nLine\nbreak" in text


def test_html_drops_navigation_scripts_hidden_text_and_permalinks() -> None:
    text = html_to_text(PAGE)
    for unwanted in ("Menu item", "var x", "Hidden title", "Footer text", "¶", "<"):
        assert unwanted not in text


def test_html_without_main_uses_body() -> None:
    assert html_to_text("<body><p>Hello</p></body>").strip() == "Hello"
