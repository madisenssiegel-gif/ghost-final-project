# JWA AI Discovery Assistant

**An experimental AI-powered discovery assistant for the Jewish Women's Archive (JWA).**

## Project Overview

This project explores whether retrieval-augmented generation (RAG) can improve AI-assisted discovery within a specialized historical archive.

Using a curated collection of 21 JWA sources, I developed and evaluated two approaches:

- **Baseline:** General-purpose ChatGPT receives the complete source collection and answers eight benchmark questions.
- **RAG Prototype:** A Python-based TF-IDF retrieval system searches the collection, selects the four most relevant sources for each question, and passes them to an OpenAI model to generate an answer.

## Research Question

Can a lightweight retrieval-augmented generation system improve the accuracy, relevance, and quality of AI-assisted discovery within a specialized historical archive?

## Technical Architecture

1. A curated corpus of 21 JWA sources is loaded into Python.
2. TF-IDF keyword matching ranks sources against each user question.
3. The four highest-ranked sources are selected.
4. The selected sources are passed to an OpenAI language model.
5. The model generates an answer with source references and further-discovery suggestions.

## Evaluation

Eight benchmark questions were used to evaluate both systems against four criteria:

1. Source-groundedness / hallucination
2. Relevancy
3. Engagement / further discovery
4. User agency and alignment with JWA's mission

## Key Findings

Both systems received strong scores for source-groundedness, relevancy, and engagement. The baseline scored slightly higher in user agency and JWA mission alignment.

The experiment also identified limitations in keyword-based retrieval, particularly when questions involved broader historical themes or subjective interpretation.

## Technology

- Python
- Google Colab
- scikit-learn (TF-IDF)
- OpenAI API
- ChatGPT

## Repository Contents

See the files in this repository for the Python implementation, notebook, benchmark questions, evaluation results, and final project report.

## Limitations

This is an experimental proof of concept, not a production-ready application. The corpus contains 21 curated sources rather than the full JWA archive. Retrieval uses lexical matching rather than embedding-based semantic search.

## Responsible Use

The project is intended to support discovery, not replace original source materials or human interpretation. Full source texts are not redistributed in this repository; users should consult the original JWA materials through their published URLs.

## Acknowledgments

ChatGPT supported project planning, prompt development, Python implementation, troubleshooting, and evaluation design. Final project decisions and evaluation judgments were made by the author.
