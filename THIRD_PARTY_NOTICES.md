# Third-Party Notices

## DeepLearning.AI Retrieval Augmented Generation Course

This repository is an independently authored companion to DeepLearning.AI's
[Retrieval Augmented Generation (RAG) course](https://www.deeplearning.ai/courses/retrieval-augmented-generation/).
The public course syllabus informed the repository's high-level five-module
organisation. No official lesson text, videos, notebooks, assessments, or
solutions are included.

This project is not affiliated with, endorsed by, sponsored by, or maintained
by DeepLearning.AI. DeepLearning.AI and related names and marks belong to their
respective owners. Their use here is solely descriptive.

## Microsoft Documentation Corpus

When network access is available, `ragcourse/corpus.py` downloads selected
articles from the public
[MicrosoftDocs/azure-ai-docs](https://github.com/MicrosoftDocs/azure-ai-docs)
repository. The loader removes documentation scaffolding and converts the
articles into plain text before caching and chunking them for retrieval
exercises.

Microsoft's documentation repository identifies its article content as
licensed under the
[Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/).
Copyright remains with Microsoft and the original contributors. Article source
URLs are retained in corpus records where available. The offline fallback prose
in `ragcourse/fallback_corpus.py` was written independently for this repository.

## Project License

Original repository code and educational materials are distributed under the
[MIT License](LICENSE). That license does not replace or modify the licenses or
ownership terms of the third-party materials identified above.
