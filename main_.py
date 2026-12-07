# %% imports
import sys

sys.path.insert(0, "..")
import medspacy
import spacy
from medspacy.custom_tokenizer import create_medspacy_tokenizer
from medspacy.sentence_splitting import PyRuSHSentencizer

# %%

"""
# nlp = medspacy.load()
nlp = medspacy.load(
    "en_ner_bionlp13cg_md",
    load_rules=False,
    #medspacy_disable=["medspacy_target_matcher", "medspacy_context"],
)
print(nlp.pipe_names)
"""

# %% medspacy tokenizer
"""
MEDSPACY TOKENIZER
----------------------------------------------
Clinical language is very different from general natural language.
Abbreviations and punctuation in particularly are used irregularly and tokenizers trained
    on general English sources like Wikipedia perform poorly on clinical text.
To address this, medSpaCy adds a more aggressive tokenizer with rules specifically
    meant to handle clinical text.
"""

nlp = spacy.blank("en")  # blank pipeline
medspacy_tokenizer = create_medspacy_tokenizer(nlp)

pcr_text = """
    Nausea since this morning with 3 episodes of vomitting  last episode at 1430L approx 1/2 cup bright red blobs palm size, small amount of frank red blood in stool this AM, no melena
    Had this before post MVC with Esophageal banding and PBC required Feb 2025
    Hgb 119 , Normal ECG, No DM, No Cardiac Hx
"""
# no segmenter/sentencer seems to be able to identify sentences when no end punctuation present.
# replace newline characterw with periods
pcr_text = pcr_text.replace("\n", ".")
# print(pcr_text)

nlp.tokenizer = medspacy_tokenizer
print(list(nlp(pcr_text)))
# %% spacy sentence segmentation
"""
SPACY SENTENCE SEGMENTATION
----------------------------------------------
standard part-of-speech tagger tagger and dependency parser parser implemented by default in a spaCy model,
"""
nlp_sp = spacy.load("en_ner_bionlp13cg_md")
# nlp_sp.add_pipe("sentencizer") # sentencizer not default componet of pipe

doc_sp = nlp_sp(pcr_text)
for sent in doc_sp.sents:
    print(sent)
    print("--" * 5)

# %% medspacy sentence segmentation
"""
MEDSPACY SENTENCE SEGMENTATION
----------------------------------------------
Using PyRuSH: a rule based sentence splitter designed for clinical text.
"""

pcr_text = """
    Nausea since this morning with 3 episodes of vomitting  last episode at 1430L approx 1/2 cup bright red blobs palm size, small amount of frank red blood in stool this AM, no melena
    Had this before post MVC with Esophageal banding and PBC required Feb 2025
    Hgb 119 , Normal ECG, No DM, No Cardiac Hx
"""
pcr_text2 = "Patient reports sudden onset of cramping pain behind the right knee radiating into the right foot while driving his vehicle. Symptoms began at approximately 14:50 L and remained constant at 8/10 pain. Patient waited approximately 1 hour at home prior to presenting to hospital. On assessment at hospital, no distal pulse was detectable by palpation or Doppler. Right foot noted to be cool and pale, with difficulty bearing weight reported."
# no segmenter/sentencer seems to be able to identify sentences when no end punctuation present.
# replace newline characterw with periods
pcr_text = pcr_text.replace("\n", ".")

# nlp.add_pipe("medspacy_pyrush")
doc = nlp(pcr_text2)
# print(list(doc))

for sent in doc.sents:
    print(sent)
    print("--" * 5)


# %% scispacy entity linker
"""
MEDSPACY SENTENCE SEGMENTATION
----------------------------------------------
Using PyRuSH: a rule based sentence splitter designed for clinical text.
"""
import scispacy
from scispacy.linking import EntityLinker

nlp_sc = spacy.load("en_ner_bionlp13cg_md")
nlp_sc.add_pipe(
    "scispacy_linker", config={"resolve_abbreviations": True, "linker_name": "umls"}
)

doc_sc = nlp_sc(
    "Spinal and bulbar muscular atrophy (SBMA) is an \
           inherited motor neuron disease caused by the expansion \
           of a polyglutamine tract within the androgen receptor (AR). \
           SBMA can be caused by this easily."
)

# Let's look at a random entity!
entity = doc_sc.ents[1]
print(entity)

# Each entity is linked to UMLS with a score
# (currently just char-3gram matching).
linker = nlp_sc.get_pipe("scispacy_linker")
for umls_ent in entity._.kb_ents:
    print(linker.kb.cui_to_entity[umls_ent[0]])
