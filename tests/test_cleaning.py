import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import agent


WIKI_HTML = """<!DOCTYPE html>
<html>
<head><title>Koodiyattam - Wikipedia</title></head>
<body>
  <div id="mw-navigation" role="navigation" class="sidebar">
    <ul><li>Main page</li><li>Contents</li><li>Move to sidebar hide</li></ul>
  </div>
  <div id="mw-content-text">
    <div class="mw-parser-output">
      <div id="toc" class="toc"><h2>Contents</h2><ul><li>1 History</li><li>2 Instruments</li></ul></div>
      <table class="infobox"><tr><th>Origin</th><td>Kerala, India</td></tr></table>
      <div class="ambox metadata">This article needs additional citations for verification.</div>
      <figure class="thumb"><img src="koodiyattam.jpg" alt="Koodiyattam stage"><figcaption>Stage</figcaption></figure>
      <p><a href="/wiki/Koodiyattam">Koodiyattam</a> is a traditional Sanskrit theatre art form performed in Kerala.<sup class="reference"><a href="#cite_note-1">[1]</a></sup></p>
      <h2>History <span class="mw-editsection">[<a href="/edit">edit</a>]</span></h2>
      <p>The <a href="/wiki/Nambiar_(Ambalavasi)" title="Nambiar (Ambalavasi)">Nambiar</a> community plays the <a href="/wiki/Mizhavu" title="Mizhavu">Mizhavu</a> drum in temple theatres called Koothambalams.[citation needed]</p>
      <p>Performances use codified hand gestures and expressive eye movements.<a href="/wiki/Empty"></a></p>
      <h3>Instruments</h3>
      <ul>
        <li>Mizhavu is a large copper drum played with the hands during temple performances.</li>
        <li>Edakka and kuzhitalam accompany the rhythmic chanting on the stage.</li>
      </ul>
      <h2>See also</h2>
      <ul><li>Kathakali and related temple theatre traditions of Kerala</li></ul>
      <h2>References</h2>
      <div class="reflist"><ol class="references"><li>Reference entry one</li></ol></div>
      <h2>External links</h2>
      <ul><li>Official UNESCO listing for Kutiyattam Sanskrit theatre</li></ul>
      <div class="navbox">Navbox links: Kathakali, Mohiniyattam, Theyyam, Thullal</div>
      <div class="stub">This theatre article is a stub.</div>
    </div>
  </div>
  <div id="catlinks">Categories: Indian theatre | Culture of Kerala</div>
  <div class="printfooter">Retrieved from Wikipedia</div>
</body>
</html>
"""

UNESCO_HTML = """<!DOCTYPE html>
<html>
<head><title>Kutiyattam, Sanskrit theatre - UNESCO</title><style>.x{color:red}</style></head>
<body>
  <header role="banner">
    <a href="/">UNESCO Intangible Cultural Heritage</a>
    <nav role="navigation" class="menu">
      <ul>
        <li>About Intangible Heritage</li>
        <li>20th anniversary of the Convention</li>
      </ul>
      <div class="countries">
        Africa: Algeria, Angola, Benin, Botswana, Burkina Faso, Burundi, Cabo Verde, Cameroon.
        Asia and the Pacific: Afghanistan, Australia, Bangladesh, Bhutan, Cambodia, China, India, Japan.
      </div>
    </nav>
  </header>
  <nav class="breadcrumb">Home &gt; Lists &gt; Kutiyattam</nav>
  <div class="cookie">We use cookies to enhance your browsing experience.</div>
  <aside class="sidebar">Related links and upcoming committee meetings.</aside>
  <main id="main">
    <div class="section-content">
      <div class="element-item">
        <h1>Kutiyattam, Sanskrit theatre</h1>
        <div class="element-dive">Your browser is not supported by this application.</div>
        <p><a href="#" title="See it in the constellation"></a><img src="icon.svg" alt="icon"></p>
        <p>Kutiyattam, Sanskrit theatre, which is practised in the province of <a href="/kerala">Kerala</a>, is one of Indiaâ€™s oldest living theatrical traditions.</p>
        <h2>Tradition and Training</h2>
        <p>Actors undergo ten to fifteen years of rigorous training to become fully-fledged performers with sophisticated breathing control.</p>
        <blockquote>Kutiyattam represents a synthesis of Sanskrit classicism and local traditions of Kerala.</blockquote>
        <figure><figcaption>Photo caption credit inside figure</figcaption></figure>
        <div class="caption">Another caption credit</div>
        <div class="image-caption">Image credit line</div>
        <div id="diaporama">© Margi Kathakali and Kutiyattam School</div>
        <div class="module"><h3>Concepts</h3><ol><li>Dance (270)</li></ol></div>
        <button>Share this element</button>
        <form><input type="text" value="Search"></form>
      </div>
    </div>
  </main>
  <footer role="contentinfo" class="footer">
    <h2>Terms &amp; Policies</h2>
    <p>UNESCO Name &amp; Logo, Access to Information, Terms of Use.</p>
  </footer>
  <script>console.log("tracking noise");</script>
</body>
</html>
"""


class TestCleaning(unittest.TestCase):
    def test_wikipedia_dom_cleaning(self):
        cleaned = agent.extract_wikipedia_dom(WIKI_HTML)
        self.assertIn("## History", cleaned)
        self.assertIn("### Instruments", cleaned)
        self.assertIn("Koodiyattam is a traditional Sanskrit theatre art form performed in Kerala.", cleaned)
        self.assertIn("The Nambiar community plays the Mizhavu drum in temple theatres called Koothambalams.", cleaned)
        self.assertIn("Mizhavu is a large copper drum played with the hands during temple performances.", cleaned)

        # Noise, link artifacts, citations, and trailing sections must be removed
        for bad in (
            "Move to sidebar",
            "Contents",
            "Nambiar (Ambalavasi)",
            "[1]",
            "[[1]]",
            "[citation needed]",
            "[](",
            "[]",
            "See also",
            "References",
            "External links",
            "Reference entry one",
            "Navbox links",
            "Categories:",
            "Retrieved from Wikipedia",
            "article is a stub",
            "additional citations",
        ):
            self.assertNotIn(bad, cleaned)

    def test_unesco_dom_cleaning(self):
        cleaned = agent.extract_generic_dom(
            UNESCO_HTML,
            url="https://ich.unesco.org/en/RL/kutiyattam-sanskrit-theatre-00010",
        )
        self.assertIn("# Kutiyattam, Sanskrit theatre", cleaned)
        self.assertIn("## Tradition and Training", cleaned)
        self.assertIn("oldest living theatrical traditions", cleaned)
        self.assertIn("Actors undergo ten to fifteen years of rigorous training", cleaned)
        self.assertIn("synthesis of Sanskrit classicism", cleaned)
        # Mojibake repaired
        self.assertIn("India’s", cleaned)
        self.assertNotIn("Indiaâ€™s", cleaned)

        # Menus, country lists, cookies, sidebars, footers, scripts, and empty links removed
        for bad in (
            "20th anniversary",
            "Algeria",
            "Botswana",
            "We use cookies",
            "Related links",
            "Terms & Policies",
            "UNESCO Name & Logo",
            "tracking noise",
            "Share this element",
            "Your browser is not supported",
            "Margi Kathakali",
            "Photo caption credit",
            "Another caption credit",
            "Image credit line",
            "Concepts",
            "[](",
            "[]",
        ):
            self.assertNotIn(bad, cleaned)

    def test_keralatourism_dom_cleaning(self):
        kt_html = """<!DOCTYPE html>
        <html><body>
          <div class="app__main-navigation">Top Navigation Menu Items</div>
          <section id="045bf2df-f148-11f1-9117-d19b63d3820f" class="css-10x2lpw">
            <div class="chakra-container">
              <p class="chakra-text">Kathakali is a renowned classical dance drama of Kerala featuring elaborate costumes and mudras.</p>
            </div>
          </section>
          <section id="ebrochures"><p>E-Brochures These digital guides serve as invaluable tools for travellers.</p></section>
          <section id="other-performing-artforms"><p>Also, do not miss out on these Koothu Margamkali Oppana.</p></section>
          <section id="other-artforms"><p>Other Artforms Ritual Artforms of Kerala Martial Art Folk Art of Kerala.</p></section>
        </body></html>"""
        cleaned = agent.extract_generic_dom(
            kt_html,
            url="https://www.keralatourism.org/artforms/kathakali-kerala-theatre/15/",
        )
        self.assertIn("Kathakali is a renowned classical dance drama of Kerala", cleaned)
        for bad in ("Top Navigation Menu", "E-Brochures", "do not miss out", "Martial Art"):
            self.assertNotIn(bad, cleaned)

    def test_unicode_zwj_zwnj_preserved(self):
        # \u200b (ZWSP) and \ufeff (BOM) stripped, \u00a0 -> space, \u200c/\u200d kept
        raw = "\ufeffകഥകളി\u200dയും ചില്ലു\u200cഅക്ഷരവും\u200b കേരള\u00a0കലയാണ്."
        out = agent.clean_markdown(raw)
        self.assertIn("\u200d", out)
        self.assertIn("\u200c", out)
        self.assertNotIn("\u200b", out)
        self.assertNotIn("\ufeff", out)
        self.assertNotIn("\u00a0", out)
        self.assertIn("കേരള കലയാണ്.", out)

    def test_clean_markdown_artifacts_and_newlines(self):
        raw = (
            "Kathakali is an art form.[1] Also noted here[[2]]( and here [citation needed].   \n"
            "\n\n\n\n"
            "Empty links [] []( []() should vanish cleanly from this line.\n"
            "## References\n"
            "1. Should be dropped by STOP_HEADINGS."
        )
        out = agent.clean_markdown(raw)
        self.assertIn("Kathakali is an art form. Also noted here and here .", out)
        self.assertIn("Empty links should vanish cleanly from this line.", out)
        self.assertNotIn("[1]", out)
        self.assertNotIn("[[2]]", out)
        self.assertNotIn("[citation needed]", out)
        self.assertNotIn("[]", out)
        self.assertNotIn("[](", out)
        self.assertNotIn("\n\n\n", out)
        self.assertNotIn("References", out)
        self.assertNotIn("Should be dropped", out)

    def test_safety_net_fallback(self):
        # Raw markdown has ~200 words, while <main> has only ~10 words -> triggers fallback
        filler = " ".join(["Kerala traditional performing arts heritage documentation."] * 35)
        html = "<html><body><nav>Menu</nav><main><p>Very short main body.</p></main></body></html>"
        fit_md = " ".join(["Kutiyattam is an ancient Sanskrit theatre tradition of Kerala."] * 20)
        buf = io.StringIO()
        with redirect_stdout(buf):
            text, method, ratio = agent.process_crawled_page(
                "https://example.org/test", html, raw_md=filler, fit_md=fit_md
            )
        self.assertEqual(method, "fit_markdown")
        self.assertGreater(ratio, 0.0)
        self.assertIn("https://example.org/test", buf.getvalue())
        self.assertIn("WARNING", buf.getvalue())
        self.assertIn("Kutiyattam is an ancient Sanskrit theatre tradition", text)

        # Normal case: <main> has plenty of words -> uses dom_main
        long_para = " ".join(["Kathakali combines classical dance, music, and drama in Kerala."] * 20)
        good_html = f"<html><body><main><h1>Kathakali</h1><p>{long_para}</p></main></body></html>"
        text2, method2, ratio2 = agent.process_crawled_page(
            "https://example.org/kathakali", good_html, raw_md=long_para
        )
        self.assertEqual(method2, "dom_main")
        self.assertGreaterEqual(ratio2, 0.25)
        self.assertIn("# Kathakali", text2)

        # Heritage SITE_RULES site with <25% kept_ratio but >=100 words must NOT fall back to raw
        unesco_prose = " ".join(["Kutiyattam is an ancient Sanskrit theatre tradition of Kerala."] * 14)  # 126 words
        huge_raw = " ".join(["Menu country list footer link noise item here."] * 120)  # 960 words (~13% ratio)
        unesco_html = (
            "<html><body><main id='main'><div class='section-content'><div class='element-item'>"
            f"<p>{unesco_prose}</p></div></div></main></body></html>"
        )
        text3, method3, ratio3 = agent.process_crawled_page(
            "https://ich.unesco.org/en/RL/kutiyattam-sanskrit-theatre-00010",
            unesco_html,
            raw_md=huge_raw,
        )
        self.assertEqual(method3, "dom_main")
        self.assertLess(ratio3, 0.25)
        self.assertIn("Kutiyattam is an ancient Sanskrit theatre tradition", text3)

        # Non-SITE_RULES domain with >=150 words and <25% ratio must also keep dom_main
        prose160 = " ".join(["Mohiniyattam is a graceful classical solo dance form of Kerala."] * 16)  # 160 words
        generic_html = f"<html><body><main><p>{prose160}</p></main></body></html>"
        text4, method4, ratio4 = agent.process_crawled_page(
            "https://unknown-heritage.example/mohiniyattam",
            generic_html,
            raw_md=huge_raw,
        )
        self.assertEqual(method4, "dom_main")
        self.assertLess(ratio4, 0.25)

    def test_wikipedia_never_falls_back_to_raw_and_uses_redirects(self):
        # Short Wikipedia stub must keep dom_main (not fall back to raw) so quality_gate skips it
        stub_html = (
            "<html><body><div id='mw-navigation'>Huge sidebar navigation noise</div>"
            "<div id='mw-content-text'><div class='mw-parser-output'>"
            "<p>Short Wikipedia stub article about a Kerala instrument.</p>"
            "</div></div></body></html>"
        )
        huge_raw = " ".join(["Sidebar language link navbox footer noise."] * 100)
        text, method, ratio = agent.process_crawled_page(
            "https://en.wikipedia.org/wiki/Short_Stub",
            stub_html,
            raw_md=huge_raw,
            fit_md=huge_raw,
        )
        self.assertEqual(method, "dom_main")
        self.assertLess(ratio, 0.25)
        self.assertNotIn("Sidebar", text)
        self.assertIn("Short Wikipedia stub article", text)

        # fetch_wikipedia includes redirects=1 in MediaWiki API query params
        fake_resp = mock.Mock(
            status_code=200,
            json=lambda: {
                "query": {
                    "pages": {
                        "123": {
                            "title": "Koodiyattam",
                            "extract": "Koodiyattam is a Sanskrit theatre form of Kerala.\n\n== History ==\nAncient roots in temple theatre.",
                        }
                    }
                }
            },
        )
        with mock.patch("agent.requests.get", return_value=fake_resp) as mget:
            res = agent.fetch_wikipedia("https://en.wikipedia.org/wiki/Kutiyattam")
        self.assertIsNotNone(res)
        self.assertEqual(res["extraction_method"], "wikipedia_api")
        self.assertEqual(str(mget.call_args.kwargs["params"]["redirects"]), "1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
