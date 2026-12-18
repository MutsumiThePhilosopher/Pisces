"""Fixed public reading material is untrusted. No real network or external XML entities."""
from pathlib import Path
import tempfile
import unittest

from native import BASE
from pisces_h01 import library, science, web
from pisces_h01.codec import Rejected, canonical
from sandbox import interval

NOW = web.utc("2026-12-18T12:15:00Z")
PUBLISHED = "Fri, 18 Dec 2026 10:00:00 +0000"


def item(title, body, when=PUBLISHED):
    return (f"<item><title>{title}</title><link>https://unrelated.invalid/item</link>"
            f"<description><![CDATA[{body}]]></description><pubDate>{when}</pubDate></item>")


def rss(body):
    return ('<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel>'
            + body + '</channel></rss>').encode()


class Science(unittest.TestCase):
    def test_T12_closed_rss_without_markup_entities_urls_or_programs(self):
        clean = item("Rings &amp; orbits", "A tiny moon  in orbit.")
        invalid = [item("One", s) for s in ("$(touch nope)", "https://local.invalid", "www.invalid",
                   "&#0000036;(touch nope)", "<a>bad</a>", "wrong\u202e", "x"*512)]
        invalid += [item("Two", "bad", "yesterday"), item("Bad", "bad", "Tue, 19 Dec 2028 09:00:00 +0000")]
        blob = rss("".join(invalid) + clean + "".join(item("Count "+str(i), "More.") for i in range(10)))
        output = science.summaries(blob, NOW)
        self.assertEqual(len(output), 3)
        self.assertEqual(output[0], {"headline":"Rings & orbits", "summary":"A tiny moon in orbit.",
                                    "published_ms":web.utc("2026-12-18T10:00:00Z")})
        self.assertNotIn("unrelated", canonical(output))
        for bad in (b'<!DOCTYPE rss [<!ENTITY x SYSTEM "file:///nonexistent">]><rss>&x;</rss>',
                    b'<!DOCTYPE root><rss/>', b'<?test x?><rss/>', rss("".join(invalid)),
                    b'x'*(science.MAX_BODY+1), rss(clean.replace('Rings','<url/>Rings')),
                    b'<rss>'*28 + b'</rss>'*28):
            with self.assertRaises(Rejected):
                science.summaries(bad, NOW)

    def test_T05_T12_offline_shelf_receipt_is_not_an_observation_or_a_fetch(self):
        article = dict(source="science", url=web.endpoint("science"),
                       description=web.DESCRIPTIONS["science"], fetched_ms=NOW,
                       articles=science.summaries(rss(item("One", "A star.")), NOW))
        self.assertEqual(web.validated([article]), [article])
        for bad in (dict(article, samples=[]), dict(article,url="https://invalid.invalid/"),
                    dict(article,articles=[dict(article["articles"][0],summary=chr(96)+"ls"+chr(96))])):
            with self.assertRaises(Rejected):
                web.validated([bad])
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            raw = canonical(article)
            (folder/"1-science.json").write_text(raw)
            receipt = dict(source="science",fetched_ms=NOW,digest=library.digest(raw))
            record = dict(edition=1, first=True, sources=[receipt], draft=library.index("draft"))
            (folder/"1.json").write_text(canonical(record))
            a = library.library_command("web read", ["science"], folder)
            self.assertEqual((a["status"], a["data"]), ("unverified_public_report",article))
            self.assertEqual(library.library_command("web read", ["weather"], folder)["status"], "unobserved")
            (folder/"1-science.json").write_text(raw+" ")
            with self.assertRaisesRegex(Rejected, "changed_source"):
                library.library_command("web read", ["science"], folder)
            with self.assertRaises(Rejected):
                interval.create(folder/"bad", 2000, False, False, start=1100, articles=True)
            interval.create(folder/"good", 2000, False, True, start=1100, articles=True)
            self.assertTrue(interval.state(folder/"good")["allow_science"])
