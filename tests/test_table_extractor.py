from TabFuncFlow.utils.table_utils import dataframe_to_markdown
from extractor.pmid_extractor.html_table_extractor import HtmlTableExtractor


def test_HtmlTableExtractor_31206433():
    extractor = HtmlTableExtractor()
    with open("./tests/data/31206433.html", "r") as fobj:
        html = fobj.read()
        tables = extractor.extract_tables(html)
        assert len(tables) == 5
        assert len(tables[0]["caption"]) == 0
        assert len(tables[0]["footnote"]) == 0
        assert len(tables[1]["caption"]) > 0
        assert len(tables[1]["footnote"]) > 0
        assert len(tables[2]["caption"]) > 0
        assert len(tables[2]["footnote"]) > 0
        assert len(tables[3]["caption"]) > 0
        assert len(tables[3]["footnote"]) > 0
        assert len(tables[4]["caption"]) == 0
        assert len(tables[4]["footnote"]) == 0

        title = extractor.extract_title(html)
        assert title is not None


def test_HtmlTableExtractor_17158945():
    extractor = HtmlTableExtractor()
    with open("./tests/data/17158945.html", "r") as fobj:
        html = fobj.read()
        tables = extractor.extract_tables(html)
        assert len(tables) > 0

        title = extractor.extract_title(html)
        assert title is not None


def test_HtmlTableExtractor_15601346():
    extractor = HtmlTableExtractor()
    with open("./tests/data/15601346.html", "r") as fobj:
        html = fobj.read()
        tables = extractor.extract_tables(html)
        assert len(tables) == 1
        assert len(tables[0]["caption"]) > 0
        assert len(tables[0]["footnote"]) > 0

        title = extractor.extract_title(html)
        assert title is not None

def test_HtmlTableExtractor_18782787():
    extractor = HtmlTableExtractor()
    with open("./tests/data/18782787.html", "r") as fobj:
        html = fobj.read()
        tables = extractor.extract_tables(html)
        assert len(tables) > 0

        title = extractor.extract_title(html)
        assert title is not None

    for table in tables:
        md_table = dataframe_to_markdown(table["table"])
        assert len(md_table) > 0


def test_HtmlTableExtractor_xml_3071444():
    extractor = HtmlTableExtractor()
    with open("./data/20260224/incr.2024-12-17/PMC003xxxxxx/PMC3071444.xml", "r") as fobj:
        xml = fobj.read()
        tables = extractor.extract_tables(xml)
        assert len(tables) == 2
        assert len(tables[0]["caption"]) > 0
        assert tables[0]["table"] is not None

        title = extractor.extract_title(xml)
        assert title == "Clinical Utility of Real-Time Fusion Guidance for Biopsy and Ablation"

        abstract = extractor.extract_abstract(xml)
        assert abstract is not None
        assert len(abstract) > 0

        sections = extractor.extract_sections(xml)
        assert sections is not None
        assert len(sections) > 0
        assert sections[0]["section"] == "Abstract"


def test_HtmlTableExtractor_xml_3063650_table_footnote():
    extractor = HtmlTableExtractor()
    with open("./data/20260224/incr.2024-12-17/PMC003xxxxxx/PMC3063650.xml", "r") as fobj:
        xml = fobj.read()
        tables = extractor.extract_tables(xml)
        assert len(tables) > 0
        assert any(len(t.get("footnote", "")) > 0 for t in tables)


# --- current PMC layout: section.tw + h4.obj_head (PMCSectionHtmlTableParser) ---

def test_HtmlTableExtractor_pmc_section_layout_25463527_caption_is_the_table_caption():
    # Before the section parser, every table of this paper was captioned with the
    # enclosing section heading ("Comparison of concentrations of parabens and
    # phenols in various matrices") and the per-compound name was lost.
    extractor = HtmlTableExtractor()
    with open("./data/pk-individual-2026-12-15/25463527.html", "r", encoding="utf-8") as fobj:
        html = fobj.read()
    tables = extractor.extract_tables(html)
    assert len(tables) == 8
    captions = [t["caption"] for t in tables]
    assert captions[0].startswith("Table 1. Percent of Samples with Detectable Total Concentrations")
    assert captions[1].startswith("Table 2. Urine:Serum (U:S) total concentration ratios")
    assert captions[2] == "Table 3. Individual Benzophenone-3 concentrations (μg/L) by matrices."
    assert captions[3] == "Table 6. Individual propyl paraben concentrations (μg/L) by matrices."  # HTML order
    assert captions[4] == "Table 4. Individual Bisphenol A concentrations (μg/L) by matrices."
    assert captions[5] == "Table 5. Individual methyl paraben concentrations (μg/L) by matrices."
    assert not any("Comparison of concentrations of parabens and phenols" in c for c in captions)
    assert tables[2]["footnote"].startswith("‘Total’ concentrations refer to the sum of the free plus conjugated species")
    assert "MilkA ‘Total’" in dataframe_to_markdown(tables[2]["table"])


def test_HtmlTableExtractor_pmc_section_layout_34348038_label_and_title_are_joined():
    # This journal splits the caption into h4.obj_head ("Table 1.") and a
    # div.caption holding the title; both belong in the caption.
    extractor = HtmlTableExtractor()
    with open("./data/pk-individual-2026-12-15/34348038.html", "r", encoding="utf-8") as fobj:
        html = fobj.read()
    tables = extractor.extract_tables(html)
    assert len(tables) == 1
    assert tables[0]["caption"].startswith("Table 1. Trazodone and m -Chlorophenylpiperazine Concentrations")
    assert tables[0]["footnote"].startswith("TRZ, trazodone; mCPP")
