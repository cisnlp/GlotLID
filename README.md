
<p align="center">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="./assets/images/glotlid_logo_dark.svg">
<img src="./assets/images/glotlid_logo.svg" alt="GlotLID logo" width="110">
</picture>
</p>
<h1 align="center">GlotLID</h1>
<p align="center">
<a href="https://huggingface.co/cis-lmu/glotlid"><img alt="HuggingFace Model" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-8A2BE2"></a>
<a href="https://huggingface.co/spaces/cis-lmu/glotlid-space"><img alt="HuggingFace Demo" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Space (Demo)-orange"></a>
<a href="https://huggingface.co/datasets/cis-lmu/glotlid-corpus"><img alt="HuggingFace Data" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Data-blue"></a>
<a href="."><img alt="GitHub stars" src="https://img.shields.io/github/stars/cisnlp/GlotLID"></a>
<a href="https://arxiv.org/abs/2310.16248"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2310.16248-b31b1b.svg"></a>
</p>

<p align="center">Open-source language identification for 2,581 labels.</p>

## Models

- **GlotLID v4** (`model.bin` = `model_v4.bin`): 2,581 labels, 2,411 [ISO 639-3](https://iso639-3.sil.org/code_tables/639/data) codes (some in more than one script) plus the `zxx` noise labels. Languages and scores: [languages-v4.md](./languages-v4.md).
- **GlotLID v4 small** (`model_v4_small.bin`): the same labels, 7 to 15 times faster, less accurate on short text.
- Older versions stay in the [Hugging Face repository](https://huggingface.co/cis-lmu/glotlid): see [Versions](#versions).

## Features

- Language identification, top-k labels with probabilities.
- Sentence vectors.
- Prediction limited to a set of languages, with no retraining.
- Code-switching with [MaskLID](https://github.com/cisnlp/MaskLID): the languages of a mixed text and the words of each (also in the Code-Switching tab of the [demo](https://huggingface.co/spaces/cis-lmu/glotlid-space)).

## How to use

### Load the model

```python
# pip install fasttext-turbo huggingface_hub
import fasttext
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(repo_id="cis-lmu/glotlid", filename="model.bin")
model = fasttext.load_model(model_path)
```

- [fastText-turbo](https://github.com/CommonGlot/fastText-turbo) is a drop-in replacement for fastText: same `import fasttext`, model files and API, prebuilt wheels. With GlotLID v4 it is 2.9 times faster on one x86 CPU core and gives the same top labels.
- The original `fasttext` package (or `fasttext-numpy2-wheel`) also works.
- To pin a version, load `model_v4.bin`, `model_v4_small.bin`, `model_v3.bin`, ... instead of `model.bin`.

### Language identification

```python
model.predict("Hello, world!")
# (('__label__eng_Latn',), array([0.99850202]))

model.predict("Hello, world!", k=3)
# (('__label__eng_Latn', '__label__sun_Latn', '__label__ind_Latn'), array([9.98502016e-01, 7.95848144e-04, 3.11827025e-04]))

model.labels
# ['__label__eng_Latn', '__label__rus_Cyrl', '__label__arb_Arab', '__label__por_Latn', ...]
```

### Many lines on a GPU

```python
# pip install "fasttext-turbo[gpu]"
labels, probs = model.predict(list_of_lines, k=1, device="cuda")   # or ["cuda:0", "cuda:1"], "mps"
```

- With fastText-turbo, one NVIDIA L40S predicts GlotLID v4 at about 3.4 million lines per second (`as_arrays=True`).
- The GPU gives the CPU's top labels; probabilities differ in the last digits.

### Sentence vectors

```python
embedding = model.get_sentence_vector(sentence)
```

### Limit the model to a set of languages

No new model is needed. [customlid.py](./assets/inference/customlid.py) limits the prediction to the labels you choose:

- `mode="before"` (default): limit first, then predict; probabilities are normalized over your set.
- `mode="after"`: predict over all labels, then keep yours; a text in none of your languages gets a low probability for all of them.

```python
from huggingface_hub import hf_hub_download
from customlid import CustomLID

model_path = hf_hub_download(repo_id="cis-lmu/glotlid", filename="model.bin")

# labels with or without "__label__"; see model.labels
limited_languages = ['eng_Latn', 'arb_Arab', 'rus_Cyrl', 'por_Latn', 'pol_Latn', 'hin_Deva']
model = CustomLID(model_path, languages=limited_languages, mode='before')

model.predict("Hello, world!", 3)
# (('__label__eng_Latn', '__label__pol_Latn', '__label__hin_Deva'), array([9.9995399e-01, 4.2381755e-05, 3.2946982e-06], dtype=float32))

model.predict(["Hello, world!", "Привет, мир!"], 3)   # many texts at once, one result per text
```

- `model_path` can also be a model loaded with `fasttext.load_model`, so several `CustomLID`s can share one model.
- `predict(text, k=1, threshold=0.0)` works like fastText's: `k=-1` returns all chosen labels, `threshold` drops low ones.
- Labels the model does not have are skipped with a warning.

## Versions

| File | Coverage | Notes |
|---|---|---|
| `model_v1.bin` | 1,665 languages | the GlotLID paper |
| `model_v2.bin` | 1,847 labels | more languages, noisy corpora cleaned |
| `model_v3.bin` | 2,102 labels | macrolanguages excluded, `zxx` and `und` labels; [languages-v3.md](./languages-v3.md) |
| `model_v4.bin` | 2,581 labels | labels kept only where they work on independent benchmarks; trained on short spans and normalized lines, much better on short text; [languages-v4.md](./languages-v4.md) |
| `model_v4_small.bin` | 2,581 labels | 16 dimensions, hierarchical softmax, 131 MB |

- `model.bin` is always the latest stable version (v4 now).
- v4 is 96-dimensional (781 MB), with character n-grams of 2 to 5 and word n-grams of 1. The score of a text is the sum of its words' scores, so MaskLID's per-word scores are exact.
- v4 small with fastText-turbo: 76k full lines and 242k 20-character lines per second on one CPU core (`lid.176.bin`: 85k and 278k). Held-out macro F1 .944 vs .993 (v4) on full lines, .729 vs .942 on 20 characters.
- v4 was trained with [fastText-turbo](https://github.com/CommonGlot/fastText-turbo) and [lid-train](https://github.com/CommonGlot/lid-train) and evaluated with [lid-eval](https://github.com/CommonGlot/lid-eval). The synthetic text of rare-script labels comes from [lid-audit](https://github.com/CommonGlot/lid-audit).

## Data

- Sources: [sources.md](./sources.md).
- The training corpus: [cis-lmu/glotlid-corpus](https://huggingface.co/datasets/cis-lmu/glotlid-corpus) (access on request, for research).

## Evaluation

- [lid-eval](https://github.com/CommonGlot/lid-eval) runs GlotLID and other identifiers on the public benchmarks (FLORES+, UDHR, CommonLID and more) with the same label rules.
- Our cleaned UDHR benchmark: [cis-lmu/udhr-lid](https://huggingface.co/datasets/cis-lmu/udhr-lid).
- F1, recall, precision and FPR: [metrics.py](./assets/inference/metrics.py).

## FAQ

- **A wrong label on a normal text?** Open an [issue](https://github.com/cisnlp/GlotLID/issues).
- **A script the model does not support?** Check the script of the text with [GlotScript](https://github.com/cisnlp/GlotScript). It finds the main script and all scripts of a text. We recommend using GlotLID with GlotScript.
- **Which confidence threshold?** It depends on the language. A language with a close neighbour (such as dyu and bam) can be right at 0.6, while another needs 0.9.
- **Short texts?** v4 is trained on short spans and works well on them; v4 small and older versions are weaker there.
- **False positives?** High-resource languages have a higher false positive rate than low-resource ones. We keep it this way: for a rare language, even a small FPR would fill its corpus with other languages.
- **Only a few languages possible?** Limit the prediction to them (see above).
- **Add a language?** Point us to the text in an [issue](https://github.com/cisnlp/GlotLID/issues). It goes into the next release.
- **Collaboration or other requests:** email amir@cis.lmu.de or open an issue.

## Contributing

Issues and pull requests are welcome, also for new data sources, including more text for languages we already support.

## License
The model is distributed under the Apache License, Version 2.0 plus notices (see LICENSE file for full terms).

- Additional Notice:
This software includes a machine learning model for language identification based on statistical representations (e.g., character n-grams and linear classification).
The model was trained on a mixture of publicly available data sources, which may
include materials subject to copyright or other rights.
The model does not store or encode expressive text content. Instead, it represents aggregated statistical patterns (such as n-gram frequency weights) that are not
intended to reproduce original source material.
No training data is included or distributed with this software. 
Due to its design, this model performs classification only and is not capable of generating or reconstructing source texts.

- Good-Faith Notice:
If you are a rights holder and believe that your content has been included in the
training data and wish to request its exclusion from future versions, please contact
the authors. Reasonable efforts will be made to review and address such requests.


## Citation

If you use GlotLID, its code or its list of data sources, please cite:

```bibtex
@inproceedings{kargaran2023glotlid,
  title = {{GlotLID}: Language Identification for Low-Resource Languages},
  author = {Kargaran, Amir Hossein and Imani, Ayyoob and Yvon, Fran{\c{c}}ois and Sch{\"u}tze, Hinrich},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2023},
  pages = {6155--6218},
  year = {2023},
  publisher = {Association for Computational Linguistics},
  url = {https://aclanthology.org/2023.findings-emnlp.410/},
  doi = {10.18653/v1/2023.findings-emnlp.410}
}
```
