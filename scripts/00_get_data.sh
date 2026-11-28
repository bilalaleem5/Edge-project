#!/usr/bin/env bash
# Downloads the NLTK Gutenberg corpus (public domain) into ./gutenberg
set -e
curl -L -o gutenberg.zip https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip
unzip -o -q gutenberg.zip && rm gutenberg.zip
ls gutenberg/*.txt | wc -l   # expect 18
