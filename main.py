import os
import sys

import medspacy
import scispacy
import spacy
from medspacy.custom_tokenizer import create_medspacy_tokenizer
from medspacy.ner import TargetRule
from scispacy.abbreviation import AbbreviationDetector

from src.UmlsLinker import create_umls_linker  # "umls_linker" pipe


def generate_nlp_pipeline(
    baseModel: str = "en_ner_bionlp13cg_md",
    spacy_pipes_disable: list[str] = [],
    med_pipes_disable: list[str] = ["medspacy_target_matcher", "medspacy_context"],
    detect_abbreviation: bool = True,
    kb_path: str = "",
    matcher_patterns_path: str = "",
):
    # nlp = spacy.load(baseModel)
    nlp = medspacy.load(
        baseModel,
        load_rules=False,
        medspacy_disable=med_pipes_disable,
        disable=set(spacy_pipes_disable),
    )
    medspacy_tokenizer = create_medspacy_tokenizer(nlp)
    nlp.tokenizer = medspacy_tokenizer

    # nlp.add_pipe("medspacy_target_matcher_f")
    if "ner" not in spacy_pipes_disable:
        if detect_abbreviation == True:
            nlp.add_pipe("abbreviation_detector")
        if matcher_patterns_path != "":
            target_rules = [
                TargetRule(
                    literal="symptom",
                    category="PROBLEM",
                    pattern=[{"LOWER": {"FUZZY": {"IN": ["vomiting", "vomit"]}}}],
                ),
                TargetRule(
                    literal="sob",
                    category="PROBLEM",
                    pattern=[
                        {"LOWER": "shortness", "OP": "?"},
                        {"LOWER": "of", "OP": "?"},
                        {"LOWER": {"FUZZY": {"IN": ["breath", "breathing", "sob"]}}},
                    ],
                ),
            ]
            target_matcher = nlp.get_pipe("medspacy_target_matcher")
            target_matcher.add(target_rules)

            # spacy's pattern matcher in verions < 3.5 are extremely limited,
            # better off using the medspacy metching
            # new_ruler = nlp.add_pipe("entity_ruler", config={"overwrite_ents": True}).from_disk(matcher_patterns_path)
        if kb_path != "":
            nlp.add_pipe(
                "umls_linker",
                config={"kb_path": kb_path, "resolve_abbreviations": True},
            )

    print("----- New NLP pipeline created----")
    print(nlp.pipe_names)
    return nlp


if __name__ == "__main__":
    pcr_text = """
        SOB evening prior
        Nausea since this morning with 3 episodes of vomitting  last episode at 1430L approx 1/2 cup bright red blobs palm size, small amount of frank red blood in stool this AM, no melena
        Had this before post MVC with Esophageal banding and PBC required Feb 2025
        Hgb 119 , Normal ECG, No DM, No Cardiac Hx
    """

    kb_path = "kb/umls/datasets"
    patterns_path = "patterns/pcr_patterns.jsonl"

    nlp = generate_nlp_pipeline(
        med_pipes_disable=[
            "medspacy_context",
            "medspacy_pyrush",
        ],
        kb_path=kb_path,
        matcher_patterns_path=patterns_path,
    )

    doc = nlp(pcr_text)
    for ent in doc.ents:
        print(ent, ent.label_)
    # for tok in doc:
    #    print(tok.text, tok.pos_, tok.dep_)
