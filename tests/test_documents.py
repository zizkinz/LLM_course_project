from darbo_rag.documents import ARTICLE_HEADER_RE, PARAGRAPH_RE, _article_paragraphs, _find_article_candidates


def test_article_header_regex_recognises_basic_and_inserted_articles():
    text = "1 straipsnis. Darbo kodekso paskirtis\n\n58-1 straipsnis. Specialus atvejis"
    matches = list(ARTICLE_HEADER_RE.finditer(text))
    assert [match.group("number") for match in matches] == ["1", "58-1"]
    assert matches[0].group("title") == "Darbo kodekso paskirtis"


def test_duplicate_table_of_contents_article_prefers_longer_body():
    text = (
        "1 straipsnis. Pavadinimas\nTrumpa turinio eilutė\n"
        "2 straipsnis. Kitas\nKita turinio eilutė\n"
        "1 straipsnis. Pavadinimas\n1. Pirmoji dalis su ilgesniu tekstu.\n"
        "2. Antroji dalis su dar ilgesniu tekstu.\n"
        "2 straipsnis. Kitas\n1. Kito straipsnio pirmoji dalis."
    )
    candidates = _find_article_candidates(text)
    article_one = next(item for item in candidates if item.article_id == "1")
    assert "Pirmoji dalis" in article_one.body


def test_paragraph_split_preserves_paragraph_numbers():
    body = "1. Pirmoji dalis.\n2. Antroji dalis."
    paragraphs = _article_paragraphs(body)
    assert paragraphs[0][0] == "1"
    assert paragraphs[1][0] == "2"
    assert "Antroji" in paragraphs[1][1]
