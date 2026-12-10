from rag_lens.chunking.tokens import RegexTokenizer, TokenIndex


def test_regex_tokenizer_splits_words_and_symbols_with_offsets() -> None:
    tokens = RegexTokenizer().tokenize("Hello, world_1!")
    assert [(t.text, t.start, t.end) for t in tokens] == [
        ("Hello", 0, 5),
        (",", 5, 6),
        ("world_1", 7, 14),
        ("!", 14, 15),
    ]


def test_token_index_counts_only_tokens_fully_inside_a_span() -> None:
    index = TokenIndex("Hello, world!", RegexTokenizer())
    assert index.count(0, 5) == 1
    assert index.count(0, 6) == 2
    assert index.count(1, 13) == 3
    assert index.count(3, 3) == 0
