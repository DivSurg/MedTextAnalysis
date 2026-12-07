# MedTextAnalysis

A tool for NLP of medical text/records/notes as written by practitioners (as opposed to published literature).

Previous attemps to analyse the text with SpaCy alone have proved difficult due to the shorthand and incomplete scentences that dominate the text.
This project is based on medSpaCy (https://github.com/medspacy/medspacy) and SciSpaCy (https://github.com/allenai/scispacy).

There is no specific goal in mind for the analysis aside from general data extraction.

# Set Up Environment

1. Create the environment `med_txt_ana` outlined in `environment.yml`
2. Activate the environment
3. (for Zed users) set up the REPL notebook:
  ```
  pip install ipykernel
  ```
  add the current environment:
  ```
  python -m ipykernel install --user --name med_txt_ana --display-name "Python (med_txt_ana)"
  ```
  then restart Zed
4. Download the scispacy model based of your choice (list of models can be found here: `https://allenai.github.io/scispacy/`), Note: the version of the model must match the version of scispacy you have installed (with the exceptoin of scispacy  v0.5.2 which uses models from v0.5.1)
5. Install the selected model:
  ex.
  ```
  pip install en_ner_bionlp13cg_md-0.5.1.tar.gz
  ```

https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.6.2/en_core_sci_md-0.6.2.tar.gz
https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.1/en_ner_bionlp13cg_md-0.5.1.tar.gz


https://casrai.org/guides/scispacy