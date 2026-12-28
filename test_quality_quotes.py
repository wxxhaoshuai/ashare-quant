"""Independent page-level citation check with PDFium, separate from PDFPlumber."""

import unittest
from collections import Counter
from importlib.util import find_spec

from disclosures.infer import clean
from ingest import ROOT
from quality.reading import checked_reads
from surprise import DB

# The two readers place a table qualifier or running page number differently.
# Changes elsewhere, even on these pages, must still fail the exact-text check.
LAYOUTS = {
    ("statistical", "048", "1225417751", 2, 1): (
        "矿产铜万吨4845.85%(不含卡莫阿权益)",
        "矿产铜(不含卡莫阿权益)万吨4845.85%",
    ),
    ("statistical", "275", "1220628321", 2, 3): (
        "温氏食品集团股份有限公司绩持续向好",
        "温氏食品集团股份有限公司2绩持续向好",
    ),
}


@unittest.skipUnless(DB.is_file(), "需要第五期本地公告库")
@unittest.skipUnless(find_spec("pypdfium2"), "需要独立 PDF 读取工具 PDFium")
class QualityQuotes(unittest.TestCase):
    def test_frozen_quotes_match_pdf_pages(self):
        from surprise.paper_check import text_pages

        pages = {}
        strict = Counter()
        adjusted = set()
        for scope, rows in checked_reads().items():
            for row in rows:
                path = ROOT / row["file"]
                if path not in pages:
                    pages[path] = [
                        clean("".join(lines)) for lines in text_pages(path, count=8)
                    ]
                for ref in row["cited"]:
                    n = ref["page"]
                    key = (scope, row["alias"], row["id"], n, ref["index"])
                    with self.subTest(citation=key):
                        self.assertGreaterEqual(n, 1)
                        self.assertLessEqual(n, len(pages[path]))
                        document = pages[path][n - 1]
                        quote = ref["quote"]
                        self.assertTrue(quote)
                        if quote in document:
                            strict[scope] += 1
                            continue
                        self.assertIn(key, LAYOUTS, "未经复核的引文差异")
                        self.assertNotEqual(row["strength"], "H")
                        original, alternate = LAYOUTS[key]
                        self.assertEqual(quote.count(original), 1)
                        self.assertIn(quote.replace(original, alternate), document)
                        adjusted.add(key)
        self.assertEqual(len(pages), 546)
        self.assertEqual(strict, {"analyst": 33, "statistical": 1134})
        self.assertEqual(adjusted, set(LAYOUTS))
        self.assertEqual(sum(strict.values()) + len(adjusted), 1169)


if __name__ == "__main__":
    unittest.main()
