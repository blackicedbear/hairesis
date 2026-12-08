

def test_tokenizer_subfolder_with_chat_template(tmp_path):
    from hairesis.preflight import gather

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "tokenizer_config.json").write_text("{}")
    compat = tmp_path / "tokenizer-compat"
    compat.mkdir()
    (compat / "chat_template.jinja").write_text("{% if enable_thinking %}{% endif %}")
    facts = gather(str(tmp_path))
    assert not facts.has_chat_template and facts.compat_tokenizer == str(compat)
    facts = gather(str(tmp_path), tokenizer=str(compat))
    assert facts.has_chat_template and facts.thinking_switch and facts.tokenizer == str(compat)
