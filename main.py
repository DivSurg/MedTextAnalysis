import sys

sys.path.insert(0, "..")
import medspacy
import spacy
from medspacy.custom_tokenizer import create_medspacy_tokenizer
from medspacy.sentence_splitting import PyRuSHSentencizer

if __name__ == "__main__":
    """
    # nlp = medspacy.load()
    nlp = medspacy.load(
        "en_ner_bionlp13cg_md",
        load_rules=False,
        #medspacy_disable=["medspacy_target_matcher", "medspacy_context"],
    )
    print(nlp.pipe_names)
    """
    # --------------------------
    """
        tokenization 
    """
    nlp = spacy.blank("en")  # blank pipeline
    medspacy_tokenizer = create_medspacy_tokenizer(nlp)

    pcr_text = """
        Nausea since this morning with 3 episodes of vomitting  last episode at 1430L approx 1/2 cup bright red blobs palm size, small amount of frank red blood in stool this AM, no melena
        Had this before post MVC with Esophageal banding and PBC required Feb 2025
        Hgb 119 , Normal ECG, No DM, No Cardiac Hx
    """

    nlp.tokenizer = medspacy_tokenizer
    print(list(nlp(pcr_text)))

    exit()
    doc = nlp(pcr_text)
    for tok in doc:
        print(tok.text, tok.pos_, tok.dep_)
