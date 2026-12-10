import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from dossier.research.search import LocalCorpus  # noqa: E402
from dossier.research.tools import ResearchState, build_registry  # noqa: E402

DOCS = {
    "eiffel": (
        "Eiffel Tower",
        "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. "
        "Construction finished in March 1889. It is 330 metres tall including antennas.",
    ),
    "louvre": (
        "Louvre",
        "The Louvre is the world's most-visited art museum, located in Paris. "
        "It houses the Mona Lisa.",
    ),
    "long": (
        "Long Page",
        " ".join(f"Sentence number {i} about nothing in particular." for i in range(600)),
    ),
}


@pytest.fixture
def corpus_dir(tmp_path):
    for stem, (title, body) in DOCS.items():
        (tmp_path / f"{stem}.md").write_text(
            f"---\ntitle: {title}\nurl: https://corpus.test/{stem}\n---\n{body}\n"
        )
    return tmp_path


@pytest.fixture
def corpus(corpus_dir):
    return LocalCorpus(corpus_dir)


@pytest.fixture
def research(corpus):
    state = ResearchState(question="How tall is the Eiffel Tower?")
    registry = build_registry(state, corpus, corpus, max_result_chars=1000, sleep=lambda _s: None)
    return state, registry
