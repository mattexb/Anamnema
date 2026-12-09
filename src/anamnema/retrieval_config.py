"""Reviewed retrieval policy, kept separate from service connection configuration."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from anamnema.setup_config import StrictModel, load_policy

Count = Annotated[int, Field(gt=0)]


class RetrievalSettings(StrictModel):
    """Source candidate fusion, paging and first-page reranking coefficients.

    ``record_searches`` is a debug switch, off unless the owner turns it on: on, each search
    appends one line to the local day's file in ``searches`` (``~`` is the service user's home),
    its question clipped to ``search_question_characters`` (``search_log``).
    """

    schema_version: Literal[1]
    vector_candidates: Count
    vector_oversample: Count
    text_candidates: Count
    rank_fusion_k: Count
    pool: Count
    meaning_pool: Count
    page: Count
    header_tokens: Count
    characters_per_token: Count
    header_overhead_characters: Count
    min_similarity: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
    max_words: Count
    max_question_characters: Count
    rerank_enabled: bool
    rerank_page: Count
    rerank_query_characters: Count
    rerank_keep_within: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    record_searches: bool
    searches: str
    search_question_characters: Count
    # How much of a replaced note's text its one line keeps; optional, so an operator file
    # written before it still loads.
    replaced_characters: Count = 160
    # Up to this many notes found by the words of their named subject join a search asked for by
    # hand, after its first page is ordered and cut, never mixed into it; 0 turns it off. The hooks
    # (a raised floor) never get them. Optional, so an operator file written before it still loads.
    subject_extras: int = Field(default=0, ge=0)

    @property
    def searches_folder(self) -> Path:
        """The folder of the search records, ``~`` expanded."""
        return Path(self.searches).expanduser()


def load_retrieval(path: Path | None = None) -> RetrievalSettings:
    """Load a complete explicit policy, without private layer merging."""
    return load_policy(
        RetrievalSettings, "retrieval.json", path, "invalid retrieval configuration ({kind})"
    )
