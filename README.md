# D2Fuse and Emotion Mirror

CBS4702 final project on classifying short English texts into six emotions: sadness, joy, love, anger, fear, and surprise. The project compares classical baselines, sparse feature improvements, GloVe models, BiLSTM, BERT, and D2Fuse. It also evaluates zero-shot and few-shot DeepSeek on a shared test subset.

[Open Emotion Mirror](https://cecile1015-emotion-mirror-cbs4702.hf.space/)

## Dataset and evaluation

The [Emotion dataset](https://huggingface.co/datasets/dair-ai/emotion) provides 16,000 training texts, 2,000 validation texts, and 2,000 test texts. Validation macro-F1 is used for model and checkpoint selection. Trained models are evaluated on the full test set. DeepSeek and its supervised comparators are evaluated on the same 300 test texts, with few-shot examples drawn from the training split.

### Selected results on the full test set

| Model | Macro-F1 | Accuracy | Weighted F1 |
| --- | ---: | ---: | ---: |
| Fine-tuned BERT with [CLS] pooling | 89.62% | 93.00% | 93.21% |
| BiLSTM with trainable GloVe | 89.39% | 93.15% | 93.29% |
| BiLSTM with frozen GloVe | 88.76% | 92.15% | 92.36% |
| D2Fuse with a single six-class head | 88.52% | 92.40% | 92.46% |
| Sublinear unigram TF-IDF + balanced LR | 84.29% | 88.50% | 88.80% |
| Unigram TF-IDF + LR | 83.20% | 88.15% | 88.01% |

D2Fuse runs RoBERTa and DeBERTa-v3 in parallel, learns how to combine intermediate layers within each encoder, and uses a gate to fuse their representations. A single classification head predicts one of the six labels. See the [test metrics](results/metrics/d2fuse_single_head__test.json) and [training record](docs/reproducibility/d2fuse_single_head_training.json).

On the shared 300-text subset, macro-F1 was **66.16%** for zero-shot DeepSeek and **71.29%** for the selected 18-example few-shot prompt. Unigram TF-IDF + LR and fine-tuned BERT scored **83.58%** and **92.51%** on those same texts. The [selected prompts](results/llm/) and [saved metrics](results/metrics/) contain the experimental records.

## Interactive web application

- **The Mirror** accepts typed English text or an editable speech transcript. It compares five saved models and optional DeepSeek few-shot. The default comparison is TF-IDF + LR and fine-tuned BERT.
- **The Ledger** shows saved full-test and shared-subset results, per-class F1, and confusion matrices.
- **Crypt of Errors** lets users inspect misclassifications and reopen the original text in the Mirror.
- **Mind-reading** is an optional experimental mode. A ViT classifies visible expression and wav2vec 2.0 classifies vocal delivery. Each channel has its own labels and is displayed alongside the text prediction.

D2Fuse is a research experiment. The live comparison uses the model set described in the [API guide](docs/API.md). See the [AI-assisted development log](docs/ai_prompt_log.md) for representative prompts and implementation checks.

### Run locally

Use Python 3.11 and Node.js 22 or later. From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-test.txt
hf download Cecile1015/emotion-mirror-bert --local-dir models/bert
python -m pip install -r requirements-speech.txt -c requirements-models.txt -c requirements-api.txt
python scripts/prepare_speech.py
cd web
npx pnpm@11.25.0 install --frozen-lockfile
npx pnpm@11.25.0 build
cd ..
python scripts/run_website.py --production
```

Open `http://127.0.0.1:3000`. See the [website guide](docs/WEBSITE.md) for setup details and [multimodal setup](docs/MULTIMODAL.md) for the optional expression and voice models. Live DeepSeek requires a server-side `DEEPSEEK_API_KEY` in the ignored root `.env`.

## Reproduce the experiments

Use the Python environment above and open the [notebooks](notebooks/) in Jupyter. Notebooks 01–08 cover data exploration, baselines, model improvements, DeepSeek, and error analysis. Notebooks 09–10 cover the API and the optional multimodal comparison.

To train and evaluate single-head D2Fuse, run the commands below. The training record specifies the three-epoch configuration with seed 42 and the selected epoch 2 checkpoint.

```bash
python -m pip install -r requirements-dual-encoder.txt
python -m scripts.train_dual_encoder
```

The repository includes [evaluation metrics](results/metrics/), [saved predictions](results/predictions/), and [report figures](results/figures/).
