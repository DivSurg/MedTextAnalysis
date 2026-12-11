import os
import sys

import scipy
import scispacy
import spacy
from scispacy.abbreviation import AbbreviationDetector

from src.UmlsLinker import create_umls_linker  # "umls_linker" pipe

if __name__ == "__main__":
    nlp_sc = spacy.load("en_ner_bionlp13cg_md")

    kb_path = "kb/umls/datasets"

    nlp_sc = spacy.load("en_ner_bionlp13cg_md")
    nlp_sc.add_pipe("abbreviation_detector")
    nlp_sc.add_pipe(
        "umls_linker", config={"kb_path": kb_path, "resolve_abbreviations": True}
    )
    print(nlp_sc.pipe_names)
    text = "Spinal and bulbar muscular atrophy (SBMA) is an \
           inherited motor neuron disease caused by the expansion \
           of a polyglutamine tract within the androgen receptor (AR). \
           SBMA can be caused by this easily."

    pcr_text = """
        Nausea since this morning with 3 episodes of vomitting  last episode at 1430L approx 1/2 cup bright red blobs palm size, small amount of frank red blood in stool this AM, no melena
        Had this before post MVC with Esophageal banding and PBC required Feb 2025
        Hgb 119 , Normal ECG, No DM, No Cardiac Hx
    """

    doc_sc = nlp_sc(pcr_text)

    for abrv in doc_sc._.abbreviations:
        print(f"{abrv} \t ({abrv.start}, {abrv.end}) {abrv._.long_form}")

    linker = nlp_sc.get_pipe("umls_linker")

    entitiesFound = doc_sc.ents
    nounTokenInds = []
    entTokenInds = []
    lookupSpans = []
    kb_ents_present = []

    for tok in doc_sc:
        if tok.pos_ in ["NOUN", "PROPN"]:
            nounTokenInds.append(tok.i)
            # print(tok.text, tok.pos_, tok.dep_)

    for span in entitiesFound:
        lookupSpans.append(span)
        for tok in span:
            entTokenInds.append(tok.i)

    missingPossileEnts = set(nounTokenInds).difference(set(entTokenInds))
    for id in list(missingPossileEnts):
        lookupSpans.append(doc_sc[id : id + 1])

    print(lookupSpans)
    # exit()
    for ent in lookupSpans:
        # print(ent, type(ent))
        # print(["(" + tok.text + ", " + tok.pos_ + ")" for tok in ent])
        # print("----" * 10)
        kb_candidates = ent._.kb_ents  # all UML kb matches ranked top down
        if len(kb_candidates) < 1:
            # try looking up each token in the cui_to_entity
            for tok in ent:
                # print(tok.text)
                kb_entry = linker.search_text_kb(tok.text)
                if kb_entry:
                    # print(kb_entry)
                    kb_ents_present.append(kb_entry)
                """
                newSpan = doc_sc[tok.i : tok.i + 1]
                testCandidates = linker.get_candidates(newSpan)
                kb_candidates__ = testCandidates._.kb_ents
                kb_candidates__ = (
                    newSpan._.kb_ents
                )  # all UML kb matches ranked top down
                print(newSpan, kb_candidates__)
                for umls_ent in kb_candidates__:
                    print(umls_ent)
                    print(linker.kb.cui_to_entity[umls_ent[0]])
                """
        else:
            mostProbable = kb_candidates[0]
            kb_ents_present.append(linker.kb.cui_to_entity[mostProbable[0]])
            # for umls_ent in kb_candidates:
            #    print(umls_ent)
            #    print(linker.kb.cui_to_entity[umls_ent[0]])

        for entry in kb_ents_present:
            print(entry)
            print("---" * 10)

# TUESDAY: we need to add abbreviations + other words to the KB,
#   ex: MVC, PBC, ECG, DM, AM, melena
