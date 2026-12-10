# SAVE

**Safeguarded Alignment and Visible Evidence for Cross-Scene Hyperspectral Image Classification with Frozen Foundation Models**  
Kai Li and Ke-Kun Huang · School of Mathematics, Jiaying University

SAVE combines spectral evidence and visible context with predictions from a trained hyperspectral classifier. This initial release contains the self-contained running example from Table I and Figure 2. The full experimental implementation will be released after the paper is accepted.

## Run the example

With Python 3.9 or later, run:

```sh
python -m pip install numpy scipy scikit-learn
python toy_example.py
```

The script runs all three stages on a synthetic nine-pixel scene with road, grass and tree classes. Two-dimensional features stand in for the visible encoder output. It prints intermediate results and checks 86 quoted values and all nine rows of Table I. To save the intermediate arrays, run `python toy_example.py --json out.json`.

## Funding

Natural Science Foundation of Guangdong Province (2026A1515011429).
