import json
import os
from typing import Optional

import joblib
import nmslib
import numpy as np
import scipy
from scispacy.candidate_generation import CandidateGenerator, create_tfidf_ann_index
from scispacy.linking import EntityLinker
from scispacy.linking_utils import Entity, UmlsKnowledgeBase
from spacy.language import Language


class DivSurgKnowledgeBase(UmlsKnowledgeBase):
    def __init__(
        self,
        surgeon_terms_path="kb/surgeon.json",
        file_path="",
        types_file_path="",
    ):
        if file_path == "" and types_file_path == "":
            super().__init__()
        elif file_path != "" and types_file_path == "":
            super().__init__(file_path)
        else:
            super().__init__(file_path, types_file_path)

        if surgeon_terms_path.endswith("jsonl"):
            raw = (json.loads(line) for line in open(surgeon_terms_path))
        else:
            raw = json.load(open(surgeon_terms_path))

        alias_to_cuis = self.alias_to_cuis
        # self.cui_to_entity: Dict[str, Entity] = {}

        print("JHA-----------" * 10)
        print(next(iter(raw)))
        for concept in raw:
            unique_aliases = set(concept["aliases"])
            unique_aliases.add(concept["canonical_name"])
            for alias in unique_aliases:
                alias_to_cuis[alias].add(concept["concept_id"])
            self.cui_to_entity[concept["concept_id"]] = Entity(**concept)

        self.alias_to_cuis = {**alias_to_cuis}


class UmlsEntityLinker(EntityLinker):
    def __init__(
        self,
        nlp: Optional[Language] = None,
        name: str = "umls_linker",
        candidate_generator: Optional[CandidateGenerator] = None,
        resolve_abbreviations: bool = True,
        k: int = 30,
        threshold: float = 0.7,
        no_definition_threshold: float = 0.95,
        filter_for_definitions: bool = True,
        max_entities_per_mention: int = 5,
        linker_name: Optional[str] = None,
    ):
        super().__init__(
            nlp,
            name,
            candidate_generator,
            resolve_abbreviations,
            k,
            threshold,
            no_definition_threshold,
            filter_for_definitions,
            max_entities_per_mention,
            linker_name,
        )

    def search_text_kb(self, string):
        try:
            concepts_for_mention = self.candidate_generator.kb.alias_to_cuis[string]
            # print(concepts_for_mention)
            if concepts_for_mention:
                kb_entry = self.candidate_generator.kb.cui_to_entity[
                    list(concepts_for_mention)[0]
                ]
                return kb_entry
            else:
                return None
        except:
            return None

    def get_candidates(self, span):
        candidates = self.candidate_generator([span.text], self.k)
        mention = span
        predicted = []
        for cand in candidates[0]:
            score = max(cand.similarities)
            if (
                self.filter_for_definitions
                and self.kb.cui_to_entity[cand.concept_id].definition is None
                and score < self.no_definition_threshold
            ):
                continue
            # if score > self.threshold:
            if score > 0.1:
                predicted.append((cand.concept_id, score))
        sorted_predicted = sorted(predicted, reverse=True, key=lambda x: x[1])
        mention._.umls_ents = sorted_predicted[: self.max_entities_per_mention]
        mention._.kb_ents = sorted_predicted[: self.max_entities_per_mention]

        return mention


@Language.factory("umls_linker")
def create_umls_linker(
    kb_path: str = "",
    nlp: Optional[Language] = None,
    name: str = "umls_linker",
    candidate_generator: Optional[CandidateGenerator] = None,
    resolve_abbreviations: bool = True,
    k: int = 30,
    threshold: float = 0.7,
    no_definition_threshold: float = 0.95,
    filter_for_definitions: bool = True,
    max_entities_per_mention: int = 2,
):
    if kb_path == "":
        # if no local UMLS kb exists, use UmlsKnowledgeBase() with default variables
        #   this should download the necessary files which can then be moved for future reference/loading
        umls_kb = UmlsKnowledgeBase()
    else:
        umls_kb = UmlsKnowledgeBase(
            file_path=kb_path + "/umls_2022_ab_cat0129.jsonl",
            types_file_path=kb_path + "/umls_semantic_type_tree.tsv",
        )

    """
    Encapsulates all the (possibly remote) paths to data for a scispacy CandidateGenerator.
    ann_index: str
        Path to the approximate nearest neighbours index.
    tfidf_vectorizer: str
        Path to the joblib serialized sklearn TfidfVectorizer.
    tfidf_vectors: str
        Path to the float-16 encoded tf-idf vectors for the entities in the KB.
    concept_aliases_list: str
        Path to the indices mapping concepts to aliases in the index.
    """

    tfidf_vectorizer_path = f"{kb_path}/tfidf_vectorizer.joblib"
    ann_index_path = f"{kb_path}/nmslib_index.bin"
    tfidf_vectors_path = f"{kb_path}/tfidf_vectors_sparse.npz"
    concept_aliases_path = f"{kb_path}/concept_aliases.json"

    # Load tfidf vectorizer and ann index
    if (
        os.path.exists(tfidf_vectorizer_path)
        and os.path.exists(ann_index_path)
        and os.path.exists(tfidf_vectors_path)
        and os.path.exists(concept_aliases_path)
    ):
        print("Loading tfidf vectorizer and ann index ...")
        concept_alias_tfidfs = scipy.sparse.load_npz(tfidf_vectors_path).astype(
            np.float32
        )
        ann_index = nmslib.init(
            method="hnsw",
            space="cosinesimil_sparse",
            data_type=nmslib.DataType.SPARSE_VECTOR,
        )
        ann_index.addDataPointBatch(concept_alias_tfidfs)
        ann_index.loadIndex(ann_index_path)
        tfidf_vectorizer = joblib.load(tfidf_vectorizer_path)
        concept_aliases = json.load(open(concept_aliases_path))
        candidate_generator = CandidateGenerator(
            ann_index,
            tfidf_vectorizer,
            concept_aliases,
            umls_kb,
        )
    else:  # Build tfidf vectorizer and ann index
        print("Building tfidf vectorizer and ann index ...")
        concept_aliases, tfidf_vectorizer, ann_index = create_tfidf_ann_index(
            kb_path, umls_kb
        )

        candidate_generator = CandidateGenerator(
            ann_index,
            tfidf_vectorizer,
            concept_aliases,
            umls_kb,
        )

    # linker = EntityLinker.from_kb(umls_kb)
    # linker = EntityLinker(
    linker = UmlsEntityLinker(
        nlp=nlp,
        name=name,
        candidate_generator=candidate_generator,
        resolve_abbreviations=resolve_abbreviations,
        k=k,
        threshold=threshold,
        no_definition_threshold=no_definition_threshold,
        filter_for_definitions=filter_for_definitions,
        max_entities_per_mention=max_entities_per_mention,
        linker_name="umls_kb",
    )

    return linker
