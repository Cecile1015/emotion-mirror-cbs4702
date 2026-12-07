# Emotion Mirror — Emotion Classification of Short English Texts

CBS4702 Final Project. Models are trained and compared on the
[dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) dataset
(six classes: sadness, joy, love, anger, fear, surprise), and the results are
made accessible through an interactive web application.

> This README grows with the project. The sections below cover the steps completed so far.

## Repository layout

```
emotion-mirror-cbs4702/
├── data/                 cached dataset splits and GloVe vectors (downloaded automatically, not committed)
│   └── handcrafted/      hand-written test data: behavioural test suite, annotated error examples (committed)
├── notebooks/            one notebook per project stage
│   ├── 01_eda.ipynb      exploratory data analysis
│   ├── 02_baselines.ipynb  bag-of-words baselines (Naive Bayes, logistic regression, TF-IDF)
│   ├── 03_improved_classical.ipynb  word + character n-gram TF-IDF, class weights, ablation study
│   ├── 04_static_embeddings.ipynb   GloVe coverage, averaged word vectors + LR, Twitter vs Wikipedia GloVe
│   ├── 05_bilstm.ipynb              bidirectional LSTM on GloVe, frozen vs fine-tuned embeddings
│   ├── 06_bert.ipynb                fine-tuned bert-base-uncased (Colab GPU), frozen-BERT control, attention
│   ├── 07_llm_deepseek.ipynb        zero-/few-shot DeepSeek LLM vs all trained models on a 300-text test subset
│   └── 08_error_analysis.ipynb      final comparison, label-noise analysis, error coding, behavioural tests
├── src/                  code shared by all notebooks and the web service
│   ├── config.py         paths, label set, colours, random seed
│   ├── data.py           dataset loading and caching
│   ├── evaluate.py       metrics, summary tables, confusion matrices, significance tests
│   ├── slices.py         diagnostic subsets (unseen words, negation, 'feel' template)
│   ├── embeddings.py     GloVe download/cache and the averaged-vector transformer
│   ├── bilstm.py         BiLSTM vocabulary, dataset, model, training loop, checkpoints
│   ├── bert_infer.py     BERT loading (local or Hugging Face Hub), prediction, attention weights
│   ├── llm.py            DeepSeek prompts, output validation, cached API calls, token cost
│   ├── predictors.py     one loader for every trained model (raw strings in, probabilities out)
│   ├── keywords.py       emotion keyword after 'feel', keyword lexicon, split keywords, look-up classifier
│   ├── error_analysis.py error coding scheme, linear-model word contributions, occlusion
│   └── behavioural.py    CheckList-style behavioural tests (MFT, INV, DIR)
├── models/               saved model files
│   ├── classical/        fitted scikit-learn pipelines (*.joblib, vectoriser + classifier)
│   ├── bilstm/           BiLSTM checkpoints (only bilstm.pt, the selected model, is committed)
│   └── bert/             fine-tuned BERT (weights on the Hugging Face Hub; model card and training info committed)
├── results/
│   ├── app/              JSON files read by the web application (ledger, predictions, errors, behavioural tests)
│   ├── figures/          saved figures corresponding to the final report
│   ├── llm/              evaluation subsets, selected prompts and the cache of every DeepSeek response
│   ├── metrics/          one JSON file per model and split
│   └── predictions/      one CSV file per model and split (used for error analysis)
└── docs/                 documentation and reproducibility records
```

## Setup (macOS)

```bash
cd emotion-mirror-cbs4702
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name emotion-mirror --display-name "Python (emotion-mirror)"
```

Open the notebooks in VS Code or JupyterLab (`jupyter lab`) and select the
**Python (emotion-mirror)** kernel. The first run of any notebook downloads
the dataset into `data/`; later runs work offline.

`04_static_embeddings.ipynb` downloads two pre-trained GloVe files on its first
run (about 1.2 GB in total) into `data/embeddings/` and converts them to a
NumPy cache (about 0.8 GB); this takes a few minutes once. The GloVe-based
models (`glove_*_lr`, `bilstm`) load the vectors from this cache.

`05_bilstm.ipynb` trains on the Apple-silicon GPU (`mps`) when it is available
(CUDA on Colab, otherwise the CPU). It trains six models (two settings × three
seeds); with `RETRAIN = False`, a re-run loads the saved checkpoints instead.

### Fine-tuned BERT (`06_bert.ipynb`)

BERT is fine-tuned on a Google Colab T4 GPU (about 30–40 minutes for the whole
notebook). Before opening it in Colab, push the current `src/` to GitHub, because
Colab clones the repository. The notebook mounts Google Drive to keep finished
training runs (a disconnected runtime resumes from them), uploads the model to the
Hugging Face Hub (§14) and downloads `bert_results.zip` with all metrics,
predictions and figures (§15). The upload needs a Hugging Face access token of
type *Write* (huggingface.co → Settings → Access Tokens), stored in Colab under
*Secrets* as `HF_TOKEN` with notebook access switched on.

On the Mac, unzip the results in the project root and fetch the weights (about 440 MB):

```bash
unzip -o ~/Downloads/bert_results.zip
hf download Cecile1015/emotion-mirror-bert --local-dir models/bert   # or let src/bert_infer.py download them
python -m src.bert_infer "i feel so lonely without you" "i was shocked by the news"
```

`src/bert_infer.py` runs on the CPU or the Apple-silicon GPU and returns
temperature-calibrated probabilities and the self-attention weights of every layer
and head (`BertEmotionClassifier.predict` / `.explain`). The Hub repository name is
`BERT_HUB_REPO` in `src/config.py`.

### DeepSeek LLM (`07_llm_deepseek.ipynb`)

The notebook calls the DeepSeek API, which needs an API key (platform.deepseek.com → API keys;
the account needs a small prepaid balance). Store the key in a file `.env` in the project root;
`.env` is listed in `.gitignore`, so the key is never committed:

```bash
cp .env.example .env      # then replace sk-your-key-here with your key
```

All runs together make about 3,300 short requests (seven prompts on 300 validation texts, a repeat
of the two selected prompts, and the two final prompts on 300 test texts); at DeepSeek's list prices
this costs well under one US dollar and takes about 10–15 minutes with 8 parallel requests. Check
the current prices on the DeepSeek pricing page and update `PRICE_USD_PER_MILLION` in `src/llm.py`
if they have changed. Every response is stored in `results/llm/cache/`; commit this folder, so that
the notebook can be re-run by anyone, without a key and at no cost, with identical results.

## Running on Google Colab

Every notebook starts with a setup cell that detects Colab, clones this
repository into `/content/emotion-mirror-cbs4702` and adds it to the Python
path, so the same notebook runs unchanged in both environments. Open a
notebook directly from GitHub:

| Notebook | Colab |
|---|---|
| `01_eda.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cecile1015/emotion-mirror-cbs4702/blob/main/notebooks/01_eda.ipynb) |
| `02_baselines.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cecile1015/emotion-mirror-cbs4702/blob/main/notebooks/02_baselines.ipynb) |
| `03_improved_classical.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cecile1015/emotion-mirror-cbs4702/blob/main/notebooks/03_improved_classical.ipynb) |
| `04_static_embeddings.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cecile1015/emotion-mirror-cbs4702/blob/main/notebooks/04_static_embeddings.ipynb) |
| `05_bilstm.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cecile1015/emotion-mirror-cbs4702/blob/main/notebooks/05_bilstm.ipynb) |
| `06_bert.ipynb` (GPU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cecile1015/emotion-mirror-cbs4702/blob/main/notebooks/06_bert.ipynb) |
| `07_llm_deepseek.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cecile1015/emotion-mirror-cbs4702/blob/main/notebooks/07_llm_deepseek.ipynb) |

The repository must be public for Colab to clone it without credentials.
Files written on Colab (figures, metrics, models) are lost when the runtime
disconnects; download them or commit them back to the repository.

## Results so far

Test split (2,000 texts); hyper-parameters selected by validation macro-F1.

| Model | Features | Classifier | Accuracy | Macro-F1 |
|---|---|---|---|---|
| `bow_nb` | word counts | Multinomial Naive Bayes (alpha = 0.3) | 0.802 | 0.695 |
| `bow_lr` | word counts | Softmax logistic regression (C = 10) | 0.883 | 0.831 |
| `tfidf_lr` | TF-IDF | Softmax logistic regression (C = 30) | 0.882 | 0.832 |
| `ngram_cnb` | TF-IDF word 1–2 + char 2–5 grams | Complement Naive Bayes | 0.872 | 0.824 |
| `ngram_lr` | TF-IDF word 1–2 + char 2–5 grams | Softmax LR, class weights (C = 30) | 0.880 | 0.828 |
| `improved_lr` | TF-IDF unigrams (sublinear tf) | Softmax LR, class weights (C = 3) | 0.885 | 0.843 |
| `glove_twitter_lr` | mean of GloVe Twitter vectors (200-d) | Softmax LR (C = 0.1) | 0.655 | 0.567 |
| `glove_wiki_lr` | mean of GloVe Wikipedia + Gigaword vectors (300-d) | Softmax LR (C = 3) | 0.674 | 0.601 |
| `bilstm_frozen` | GloVe 300-d, frozen | BiLSTM (H = 128) + linear, class weights | 0.922 | 0.888 |
| `bilstm_finetuned` | GloVe 300-d, fine-tuned | BiLSTM (H = 128) + linear, class weights | 0.932 | 0.894 |
| `bert_frozen` | BERT-base, frozen, pooled `[CLS]` | linear layer only, class weights | 0.483 | 0.418 |
| `bert_frozen_mean` | BERT-base, frozen, mean of token vectors | linear layer only, class weights | 0.608 | 0.530 |
| `bert_finetuned` | BERT-base, fine-tuned (lr = 5e-5) | `[CLS]` → pooler → linear, class weights | 0.930 | 0.896 |
| `d2fuse_single_head` | RoBERTa + DeBERTa-v3 with layer fusion and gated aggregation | Single six-class head | 0.924 | 0.885 |

Logistic regression is significantly better than Naive Bayes on the same features
(McNemar p < 1e-19); counts vs. TF-IDF makes no significant difference in accuracy
(p = 0.81), but TF-IDF + LR gives better-calibrated probabilities.
See `notebooks/02_baselines.ipynb` §7 for the discussion.

Improvement 1 (`03_improved_classical.ipynb`) tunes a word + character n-gram
model with `PredefinedSplit` and runs a 2³ ablation (word bigrams × character
n-grams × class weights) on the validation split. Class weights are the only
component that helps consistently; the selected model (`improved_lr`) is the
unigram model with class weights. No representation change is significant on
the test set, but character n-grams halve the loss of macro-F1 when the test
texts contain spelling mistakes (stress test, §7.3).

Improvement 2 replaces sparse features with pre-trained GloVe vectors.
Averaged into one vector per text (`04_static_embeddings.ipynb`), they are far
weaker than the sparse models (test macro-F1 0.601 vs 0.843 for `improved_lr`; McNemar p < 1e-67):
distributional vectors place opposite emotions close together, and the average
dilutes the emotion words in long texts. The same vectors read by a
bidirectional LSTM (`05_bilstm.ipynb`) give the best model so far, significantly
better than `improved_lr` (Δ macro-F1 = +0.051 [+0.036, +0.068], McNemar
p ≈ 2e-13). Fine-tuning the embeddings adds +0.006 macro-F1, which is not
significant (p = 0.065), but gives more stable results across seeds; shuffling
the words of the test texts costs the BiLSTM 0.09–0.15 macro-F1, so it relies
on word order. Numbers are from the seed-42 models; see `05_bilstm.ipynb` for
the variance across three seeds.

Saved models, which accept raw strings:

* `models/classical/`: `bow_nb`, `bow_lr`, `tfidf_lr`, `improved_lr`, `ngram_lr`
  (13 MB, the typo-robust full model), `glove_twitter_lr`, `glove_wiki_lr` and
  `glove_lr` (the selected variant; these need the GloVe cache in `data/embeddings/`).
* `models/bilstm/bilstm.pt` (33 MB): the selected BiLSTM; load it with
  `src.bilstm.load_checkpoint` and apply the temperature in
  `results/metrics/temperature_bilstm.json` to its probabilities.
* `models/bert/` (Hugging Face Hub): the fine-tuned BERT; load it with
  `src.bert_infer.BertEmotionClassifier`, which applies the temperature stored in
  `models/bert/training_info.json`.

Improvement 3 (`06_bert.ipynb`) fine-tunes `bert-base-uncased` with a linear
classifier on the `[CLS]` vector; the learning rate (5e-5) and the
checkpoint (epoch 3) were selected by validation macro-F1. BERT is significantly
better than `improved_lr` (Δ macro-F1 = +0.053 [+0.035, +0.072], McNemar
p ≈ 3e-11) but statistically tied with the BiLSTM (Δ = +0.002 [−0.013, +0.017],
p = 0.85; seed means 0.894 vs 0.891). Fine-tuning the encoder is essential: a
frozen BERT whose linear layer alone is trained reaches only 0.418 macro-F1
(Δ = +0.478 for full fine-tuning). BERT gives the best-calibrated probabilities
of all models (test log-loss 0.149 after temperature scaling) and is published
on the Hugging Face Hub as
[`Cecile1015/emotion-mirror-bert`](https://huggingface.co/Cecile1015/emotion-mirror-bert).

Step 6 (`07_llm_deepseek.ipynb`) prompts a decoder-only LLM (DeepSeek, temperature 0,
JSON output) without any training: zero-shot with an instruction, and few-shot with labelled
training texts as demonstrations. Prompts are developed on a stratified 300-text validation
subset; all trained models are re-scored on the same stratified 300-text test subset and
compared with McNemar's test and a paired bootstrap. On the 300 test texts, DeepSeek reaches
macro-F1 0.662 zero-shot and 0.713 with 18 demonstrations (Δ = +0.051, Holm p = 0.003), far below
fine-tuned BERT on the same texts (0.925; Δ = −0.212 [−0.284, −0.145], p ≈ 8e-11) and also below
TF-IDF + LR (0.836). The prompt that describes the dataset's labelling convention (the named feeling
word decides) helps far more than everyday definitions of the emotions, and the LLM loses most on
negated texts, where that convention and the literal meaning diverge. At temperature 0 the API
returns one-hot log-probabilities, so the LLM gives no usable confidence. All API runs together cost
about US$0.24.

Step 7 (`08_error_analysis.ipynb`) compares all models along the representation ladder and
analyses the remaining errors. Only three of the six steps up the ladder are significant (Holm-adjusted
McNemar tests): logistic regression over Naive Bayes, the BiLSTM over averaged GloVe vectors, and —
negatively — averaged GloVe vectors against sparse features; BERT is not significantly better than the
BiLSTM (p = 0.85) but clearly better than TF-IDF + LR (Δ macro-F1 = +0.064 [+0.040, +0.087]).
The labels of dair-ai/emotion were assigned by distant supervision, and the trace is visible: predicting
the training label of the single word after *feel* is right for 90% of the test texts that have such a
word, and 20 frequent emotion words (*overwhelmed*, *stressed*, *blessed*, *weird* ...) are labelled with
one of two neighbouring emotions at random — a classifier that sees their context does no better than
the majority baseline. These *split keywords* occur in 12.7% of the test texts; every model is near a
coin flip on them, while BERT is 98.9% accurate on the other texts, and 121 of BERT's 140 errors fall on
them. The annotation also ignores negation (94% of negated keywords keep their label). A rule-based
coding scheme assigns each error to the annotation, lexical, syntactic-semantic, discourse or pragmatic
level, and 18 errors are explained individually. In 60 hand-written behavioural tests (CheckList) no
trained model handles negation or sarcasm, and probabilities do not reflect intensity; on negated sentences
they reproduce the annotation convention. The few-shot LLM passes 57 of 60 tests (6 of 7 negations, 10 of
12 sarcastic sentences) — the reverse of its rank on the test split, whose labels follow the convention. All results for the web application are exported to
`results/app/*.json`.

## Reproducibility

* All randomness is controlled by `SEED = 42` in `src/config.py`.
* Every model is scored by `src/evaluate.py`, which writes its metrics to
  `results/metrics/<model>__<split>.json` and its predictions to
  `results/predictions/<model>__<split>.csv`.
* The training split is used for fitting, the validation split for model
  selection, and the test split only for the final evaluation.

### Single-head D2Fuse

D2Fuse combines contextual representations across layers within RoBERTa and DeBERTa-v3,
then gates the aligned token representations from the two encoders. A single classification
head takes the pooled representation and predicts one of the six emotions.

```bash
python -m pip install -r requirements-dual-encoder.txt
python -m scripts.train_dual_encoder
```

This command saves the checkpoint to `models/dual_encoder/single_head/` and writes
metrics and predictions under the `d2fuse_single_head` identifier. The
[training record](docs/reproducibility/d2fuse_single_head_training.json) documents
the three-epoch run with seed 42. The epoch 2 checkpoint achieved 90.99% validation
macro-F1. On the complete 2,000-text test split, it achieved 88.52% macro-F1,
92.40% accuracy, and 92.46% weighted F1. See the
[test metrics](results/metrics/d2fuse_single_head__test.json) and
[per-text predictions](results/predictions/d2fuse_single_head__test.csv).
The archived `dual_encoder__*` results belong to the earlier checkpoint.

## References

Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global Vectors for
Word Representation. *Proceedings of EMNLP 2014*, 1532–1543.

Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory.
*Neural Computation*, 9(8), 1735–1780.

Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of
Deep Bidirectional Transformers for Language Understanding. *Proceedings of
NAACL-HLT 2019*, 4171–4186.

Brown, T. B., et al. (2020). Language Models are Few-Shot Learners.
*Advances in Neural Information Processing Systems 33*, 1877–1901.

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of
Modern Neural Networks. *Proceedings of ICML 2017*, 1321–1330.

Ribeiro, M. T., Wu, T., Guestrin, C., & Singh, S. (2020). Beyond Accuracy:
Behavioral Testing of NLP Models with CheckList. *Proceedings of ACL 2020*, 4902–4912.

Saravia, E., Liu, H.-C. T., Huang, Y.-H., Wu, J., & Chen, Y.-S. (2018). CARER:
Contextualized Affect Representations for Emotion Recognition. *Proceedings of
EMNLP 2018*, 3687–3697.

## Data source

Saravia, E., Liu, H.-C. T., Huang, Y.-H., Wu, J., & Chen, Y.-S. (2018).
CARER: Contextualized Affect Representations for Emotion Recognition.
*Proceedings of EMNLP 2018*, 3687–3697.


## Step 8 · Saved-model API (`09_model_api.ipynb`)

The API reuses five saved models: `bow_nb`, `tfidf_lr`, `improved_lr`, `bilstm`
and `bert`, plus the selected DeepSeek few-shot configuration as `llm`.
TF-IDF + LR and BERT remain the default comparison. No retraining is performed;
DeepSeek is called only when a request explicitly selects `llm`. `notebooks/09_model_api.ipynb` explains selection,
calibration, contract tests, local inference and an opt-in live DeepSeek comparison in the same style as
the analysis notebooks. Full instructions: [docs/API.md](docs/API.md).

From the project root, using the existing Python 3.11 environment:

```bash
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the interactive API form. `GET /health`
reports model readiness; `GET /models` lists the actual available models.
The service defaults to CPU and loads once per process. Use one worker locally.
The saved weights and temperatures must be present before startup; the API
never downloads models automatically. Optional `llm` predictions require
`DEEPSEEK_API_KEY` in the server environment or ignored project `.env`.
The provider model and prompt reuse notebook 07’s selected configuration.
DeepSeek returns labels and usage, with N/A confidence; use the shared 300-text
subset for historical comparisons across all six models.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"i feel happy today","models":["tfidf_lr","bert","llm"]}'

python -m pytest -q
EMOTION_RUN_MODEL_TESTS=1 python -m pytest -q
```

Before changing artifacts, `python scripts/freeze_artifacts.py` makes a
SHA-256-verified local archive under `local_backups/` (Git-ignored). It includes
ignored BERT weights and BiLSTM checkpoints, but excludes credentials, virtual
environments and re-downloadable GloVe caches. The initial pre-API manifest is
recorded in `docs/reproducibility/baseline_manifest.json`; the environment
inventory is in the same directory. Keep a copy of the backup on another disk
for protection against disk loss; the local copy alone is not an off-device backup.

The remaining work is tracked in [docs/PROJECT_CHECKLIST.md](docs/PROJECT_CHECKLIST.md).
The API milestone above is followed by the implemented local website below.
Optional face/acoustic comparison and public deployment remain later stages.


## Step 9 · Voice-first website (`web/`)

A Next.js website now adapts BooDarling’s mirror design and calls the real API.
The main flow records English speech, transcribes it with local Whisper, lets
the visitor edit the text, and compares selected models (including DeepSeek).
The optional camera is a live mirror only. The Ledger and Crypt of Errors read
the existing research exports. No emotion model is retrained.

On the prepared Mac, double-click **Start Emotion Mirror.command**, or run:

```bash
.venv/bin/python scripts/run_website.py
```

Open **http://127.0.0.1:3000** in Chrome. The launcher starts the website and
local speech service and reuses an existing model API. Stop an older website
process on port 3000 first. Keep the terminal open; Ctrl+C stops owned processes.
Setup, architecture, privacy, validation and manual device checks:
[docs/WEBSITE.md](docs/WEBSITE.md). Public deployment is not yet complete.


### Optional expression and acoustic comparison

The website now includes an opt-in **读心术 / Mind-reading** control. Expression (ViT) and vocal delivery (wav2vec 2.0) can be selected separately. These experimental outputs use native labels and are not fused with the six-class text predictions. See [multimodal methods and validation](docs/MULTIMODAL.md).

```bash
.venv/bin/python -m pip install -r requirements-multimodal.txt
.venv/bin/python scripts/prepare_multimodal.py
```

Restart the local website launcher after installing. Public deployment artifacts are prepared with `scripts/prepare_space.py`; Hugging Face publishing uses `scripts/deploy_space.py` after CLI login. The deployment token is never included in the app.

## Render deployment (prepared, not yet public)

The complete CPU deployment uses one Docker service for the static website and all APIs. Configuration, measured resource requirements, costs and release checks are documented in [docs/RENDER.md](docs/RENDER.md). The proposed 4 GB / 2 CPU plan is paid; deployment awaits cost approval, a reviewed GitHub push and the server-side DeepSeek secret. No public Render URL has been created.

## Selected hosting: Hugging Face Docker Space

The selected public deployment target is now Hugging Face PRO with CPU Basic, preserving the complete interface and all prediction channels. See [docs/HUGGINGFACE.md](docs/HUGGINGFACE.md) for deployment, updates and owner-managed DeepSeek Secrets. The Render files remain an optional alternative; no Render service was created.

### Live application

[Open Emotion Mirror](https://cecile1015-emotion-mirror-cbs4702.hf.space) · [Hugging Face Space](https://huggingface.co/spaces/Cecile1015/emotion-mirror-cbs4702)

Deployed and checked on 2026-11-14: six text models including real DeepSeek, Whisper transcription and both optional bonus channels. Open the direct application link for microphone/camera permissions. Device capture acceptance remains manual. See `docs/HUGGINGFACE.md` for reproducible release details and update instructions.
