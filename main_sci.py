import json
import os
import sys

import joblib
import nmslib
import numpy as np
import scipy
import scispacy
import spacy
from scispacy.candidate_generation import CandidateGenerator, create_tfidf_ann_index
from scispacy.linking import EntityLinker
from scispacy.linking_utils import UmlsKnowledgeBase

if __name__ == "__main__":
    nlp_sc = spacy.load("en_ner_bionlp13cg_md")

    kb_path = ".scispacy/datasets"

    # if no local UMLS kb exists, use  UmlsKnowledgeBase() with default variables
    umls_kb = UmlsKnowledgeBase(
        file_path=".scispacy/datasets/umls_2022_ab_cat0129.jsonl",
        types_file_path=".scispacy/datasets/umls_semantic_type_tree.tsv",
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
    linker = EntityLinker(
        name="scispacy_linker",
        candidate_generator=candidate_generator,
        linker_name="umls_kb",
    )

    nlp_sc = spacy.load("en_ner_bionlp13cg_md")

    text = "Spinal and bulbar muscular atrophy (SBMA) is an \
           inherited motor neuron disease caused by the expansion \
           of a polyglutamine tract within the androgen receptor (AR). \
           SBMA can be caused by this easily."
    doc_sc = linker(nlp_sc(text))
    # nlp_sc.add_pipe(
    #    "scispacy_linker", config={"resolve_abbreviations": True, "linker_name": "umls"}
    # )

    # doc_sc = nlp_sc(text)

    # Let's look at a random entity!
    entity = doc_sc.ents[1]
    print(entity)

    # linker = nlp_sc.get_pipe("scispacy_linker")
    for umls_ent in entity._.kb_ents:
        print(linker.kb.cui_to_entity[umls_ent[0]])
