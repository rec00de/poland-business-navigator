"""Polish lemmas with spaCy (pl_core_news_md), so word search matches inflected forms.

"przedsiębiorcy", "przedsiębiorców" and "przedsiębiorca" all become
"przedsiębiorca". Lemmas fill the chunk.lemmas column and a full-text index
over them; queries are lemmatized the same way.
"""
