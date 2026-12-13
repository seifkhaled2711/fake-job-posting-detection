# Fake Job Posting Detection

Team project for *Basic of AI Skills* (NLP track, Detection, idea 6). We detect fraudulent job postings with a TF-IDF baseline and six fine-tuned Hugging Face transformers, compare them fairly on the same split, explain their predictions with LIME, and serve them through a local API, a web interface and a live browser client.

**Main findings (test set, fake class):** DistilBERT is the best model (F1 0.790, recall 0.776, PR-AUC 0.880), but the TF-IDF baseline (F1 0.785) is a strong competitor that is about 100 times smaller. The test set contains only 107 fake postings, so small differences are not reliable. Details are in the discussion below.

## Dataset
| Item | Value |
|---|---|
| Name | EMSCAD, *Employment Scam Aegean Dataset* (Kaggle: "Real / Fake Job Posting Prediction") |
| Source | https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction |
| Paper | Vidros, Kolias, Kambourakis, Akoglu. *Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset*. Future Internet, 2017 |
| Size | 17,880 job postings, 18 columns |
| Task | Binary detection: `fraudulent` = 1 (fake) or 0 (real) |
| Metrics | F1 and recall of the fake class (the data is highly imbalanced) |

**Preprocessing (shared notebook).** The text fields `title`, `company_profile`, `description`, `requirements` and `benefits` are merged into one `text` field. HTML, placeholders, links and e-mail addresses are cleaned. 2,013 exact duplicate postings were removed (no postings had conflicting labels), which leaves **15,867 postings, 713 of them fake (4.49%)**. The data is split with a stratified 70/15/15 split and seed 42 into 11,106 training, 2,380 validation and 2,381 test postings (107 fake postings in each of the validation and test sets). Duplicates are removed before the split to avoid leakage.

## Models and fair comparison
- **Baseline:** TF-IDF with Logistic Regression (primary) and Linear SVM, tuned on the validation set.
- **Transformers (fine-tuned):** DistilBERT (`distilbert-base-uncased`), BERT (`bert-base-uncased`), RoBERTa (`roberta-base`), ELECTRA-small (`google/electra-small-discriminator`), ALBERT (`albert-base-v2`), DeBERTa-v3-small (`microsoft/deberta-v3-small`).
- **Same conditions for every model:** the same train / validation / test split, seed 42, input length of 256 tokens, 3 epochs, batch size 16, and a class-weighted loss (errors on fake postings count about 21 times more). All values are stored in `results/config.json`. The best epoch and the decision threshold are chosen on the validation set only; the test set is used once per model.
- **Explainability:** LIME examples (true positive, false negative, false positive) and an error analysis are in section 8 and 9 of every model notebook.

## Repository structure
```
notebooks/    shared notebook (data, EDA, baseline), one notebook per model, final comparison notebook
data/         train / validation / test split files (or download instructions)
models/       put the downloaded model weights (.pt) here; they are not stored in GitHub
results/      metrics of every model (JSON), predictions, shared configuration, final comparison table
docs/         figures and screenshots
api/          FastAPI backend (bonus)
frontend/     Gradio web interface with a live tab (bonus)
client/       live browser client (bonus)
requirements.txt   libraries used by the notebooks
```

## How to reproduce the results
The notebooks were run on Google Colab (free T4 GPU) with a Google Drive folder called `fake-job-project`.
1. Download `fake_job_postings.csv` from Kaggle (link above) and put it in `fake-job-project/data/` on Google Drive.
2. Run the **shared notebook** first. It cleans the data, creates the split files and `results/config.json`, and trains the baseline.
3. Run the **model notebooks** (any order). Each one reads the same split and configuration, trains one transformer, evaluates it once on the test set and saves `results/<ModelName>.json`, the predictions and the weights.
4. Run the **final comparison notebook** to build the comparison table, charts and confidence intervals from the saved result files.

Notes: to switch to another model only `MODEL_NAME` and `MODEL_KEY` change in the first cells. The DeBERTa notebook needs a restart of the session after its first (install) cell. Model weights (about 2 GB for all six) are shared through this Google Drive link: https://drive.google.com/drive/folders/1tW4Y6QjRWkQzxp98Xm7ir3yAf9E-UDmh?usp=sharing


## Final comparison and discussion

### Experimental setup
All models use the same train / validation / test split (70/15/15, stratified), the same seed (42), the same input length (`max_len` = 256) and the same training budget (3 epochs, batch size 16, same learning rate and class weights; see `config.json`). The six transformers were trained and timed on the same GPU type (Tesla T4); the two TF-IDF baselines ran on a CPU. The test set was used once per model. Because the test set contains only 107 fake postings, one posting changes recall by about 0.9 percentage points.

### Results (test set, fake class, validation-tuned threshold)

| Model | F1 | Recall | PR-AUC | Missed fakes (FN) | False alarms (FP) | Size (MB) | Inference (ms/posting) | Training (s) |
|---|---|---|---|---|---|---|---|---|
| DistilBERT | **0.790** | **0.776** | **0.880** | 24 | 20 | 287.9 | 2.50 | 256 |
| TF-IDF + Linear SVM | 0.787 | 0.673 | 0.842 | 35 | 4 | 2.6 | 0.63 | 14 |
| TF-IDF + Logistic Regression (primary baseline) | 0.785 | 0.682 | 0.840 | 34 | 6 | 2.6 | 0.59 | 14 |
| BERT | 0.758 | 0.673 | 0.848 | 35 | 11 | 438.0 | 3.49 | 471 |
| DeBERTa-v3-small | 0.663 | 0.589 | 0.734 | 44 | 20 | 567.6 | 4.32 | 484 |
| ELECTRA-small | 0.646 | 0.589 | 0.685 | 44 | 25 | 54.3 | 1.95 | 125 |
| RoBERTa | 0.621 | 0.505 | 0.681 | 53 | 13 | 498.7 | 3.79 | 508 |
| ALBERT | 0.603 | 0.589 | 0.603 | 44 | 39 | 46.7 | 5.90 | 611 |

FN and FP counts are reconstructed from precision and recall (up to rounding). PR-AUC does not depend on the threshold.

### Which model is best, and why
DistilBERT is the best model on every quality measure: F1 0.790, recall 0.776 and PR-AUC 0.880. Its clearest advantage over the primary baseline is recall: it finds 83 of the 107 fake postings against 73 for the baseline (+9.3 points). The price is more false alarms (20 against 6). Its F1 advantage (+0.6 points) is within the random variation of a test set with 107 fake postings. The 95% confidence interval of its recall (0.688 to 0.844) only just excludes the baseline recall (0.682), so the recall gain is suggestive rather than proven.

### Transformers versus the baseline
The TF-IDF baseline is a strong competitor. Only DistilBERT scores above it, and BERT performs about the same (F1 0.758, recall 0.673; the baseline recall lies inside BERT's confidence interval). The other four transformers (DeBERTa, ELECTRA, RoBERTa, ALBERT) are clearly worse: their recall is 9 to 18 points lower than the baseline and the baseline recall lies above their confidence intervals. Under our protocol, a larger or more modern model was therefore not better.

### Trade-off between accuracy, size and speed
- The baseline reaches almost the same F1 as DistilBERT with a model about 100 times smaller (2.6 MB against 287.9 MB), which is the best cost-efficiency in the comparison. Its precision is also higher (only 4 to 6 false alarms).
- DistilBERT is the best transformer in accuracy and the most economical of the large ones: BERT, RoBERTa and DeBERTa are 1.5 to 2 times larger and slower and are not more accurate.
- ALBERT is the smallest transformer but the slowest to train (611 s) and to run (5.90 ms): sharing weights between layers saves memory, not computation. ELECTRA is the fastest and smallest of the useful-size models but has lower accuracy.
- Inference times of the baselines (CPU) and transformers (GPU) are not directly comparable, and the ratios in the comparison table understate how much slower the transformers would be on a CPU. Inference time includes tokenization.
- Which model to prefer depends on the cost of an error. If flagged postings are reviewed by a person, finding more fake postings (recall) matters most and DistilBERT is the better choice. If flagged postings are removed automatically, false alarms matter most and the TF-IDF models (4 to 6 false alarms) are preferable.

### Why four models scored lower
We did not tune hyperparameters per model: every model used the same 3 epochs, learning rate and class weights. This may suit some models badly. For ALBERT we saw it directly: its training loss did not decrease during the first two epochs and its validation F1 was still rising at the last epoch (0.635), so its budget was too short. For DeBERTa, ELECTRA and RoBERTa a similar cause is plausible but we have not verified it. We kept the shared budget because changing it for one model after seeing the test results would make the comparison unfair.

### Errors shared by the models
Of the 107 fake postings, 42 were detected by all six transformers and 17 (16%) were missed by all six; the rest were detected by some models only. The postings missed by every model look like ordinary job ads (for example an intern assistant, a marketing database consultant, an iSeries team lead, a credit and collections clerk, a Java developer), so a text-only model has no clear signal to use. This suggests a ceiling for text-based detection on this dataset, possibly with some label noise. Since 90 postings were found by at least one transformer, the models also make partly different errors.

### Limitations
The test set has only 107 fake postings, so differences of one or two points are not reliable. Each model was trained once with one seed. Texts are cut at 256 tokens, so the end of most postings (usually requirements and benefits) is not seen by the transformers. In the LIME examples of the BERT notebook, industry words such as "oil" and "gas" pushed postings toward fake, so a transformer can rely on topic words rather than on scam wording, which is a risk for generalization. Results come from one dataset (EMSCAD) and period.

## Bonus features
| Bonus | Where |
|---|---|
| FastAPI backend | `api/` (section below) |
| Small front end (Gradio) | `frontend/` |
| Real-time client | Live tab of the Gradio interface and `client/client.html` |

## FastAPI backend (bonus)

A local REST API serves the fine-tuned models. It is built with FastAPI and served with Uvicorn.

### Features
- The model is **loaded once** and kept in memory (DistilBERT at startup; the other models on their first request, then cached).
- `GET /health`: service status, device and loaded models.
- `GET /models`: models that can be used.
- `POST /predict`: classifies one job posting and returns the label (`fake` or `real`) with its confidence.
- **Model selection:** the `model` field of the request chooses one of the compared models (`DistilBERT`, `BERT`, `RoBERTa`, `ELECTRA`, `ALBERT`, `DeBERTa`).
- **Input validation:** an empty text, a text longer than 20,000 characters, an unknown model, or a model whose weights are missing returns a clear error (422 or 404).
- The text is cleaned with the same function as in the shared notebook (HTML, placeholders, links), because the models were trained on cleaned text.
- Automatic Swagger UI at `/docs`.

The API was tested with DistilBERT and ELECTRA on Windows with Python 3.14 (CPU only). The other four models use the same code path.

### Folder layout expected by the API
```
fake-job-posting-detection/
  api/app.py
  api/requirements.txt
  models/<ModelName>.pt        <- weights (download link below, not stored in GitHub)
  results/config.json          <- gives max_len
  results/<ModelName>.json     <- gives the decision threshold tuned on the validation set
```
File names must match the model names exactly (for example `models/DistilBERT.pt` and `results/DistilBERT.json`).

### Setup and run
1. **Download the weights** from the shared Drive folder and put the `.pt` files you want in the `models/` folder (DistilBERT alone is enough to start):
   https://drive.google.com/drive/folders/1tW4Y6QjRWkQzxp98Xm7ir3yAf9E-UDmh?usp=sharing
2. Open a terminal in the project folder and create a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate          (Windows)
   source venv/bin/activate       (macOS / Linux)
   ```
3. Install PyTorch (CPU version) and the other libraries:
   ```
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r api/requirements.txt
   ```
4. Start the server from the project folder (not from inside `api/`):
   ```
   uvicorn api.app:app --reload
   ```
   Internet access is needed the first time, to download the small tokenizer files from Hugging Face. Wait for `Application startup complete.`
5. Open the Swagger UI at **http://127.0.0.1:8000/docs**, open `POST /predict`, click **Try it out**, edit the request body and click **Execute**.

To load several models at startup instead of on first use, set `PRELOAD` before starting the server (Windows: `set PRELOAD=DistilBERT,ELECTRA`; macOS / Linux: `export PRELOAD=DistilBERT,ELECTRA`).

### Example request
```json
{
  "text": "Data Entry Clerk. We are a growing company. Work from home, no experience needed. Earn money fast. Apply using the link.",
  "model": "DistilBERT"
}
```
Response:
```json
{
  "model": "DistilBERT",
  "label": "fake",
  "confidence": 0.999,
  "fake_probability": 0.999,
  "threshold": 0.7516
}
```
- `text` should contain the title, company profile, description, requirements and benefits of the posting, one after another.
- A posting is labelled `fake` when `fake_probability` is at least `threshold`. The threshold is the one chosen on the validation set for each model, so it differs between models.
- `confidence` is the probability of the returned label; close to the threshold it can be below 0.5.

### Errors
| Request | Result |
|---|---|
| Empty `text` | 422 with an explanation |
| Unknown `model` | 404 listing the known models |
| Known model but weights not in `models/` | 404 listing the available models |

### Screenshots
![Swagger UI](docs/api_swagger_docs.png)
![Prediction with DistilBERT](docs/api_predict_distilbert.png)
![Prediction with ELECTRA](docs/api_predict_electra.png)
![Validation error](docs/api_error_422.png)
![Known model but weights not in `models/`](docs/api_error_404.png)


## Front end and real-time client (bonus)

A simple web interface built with [Gradio](https://www.gradio.app/) lets a user test the models without writing any code. It has two tabs:

- **Classify:** paste a job posting, choose a model, press **Classify**. The interface shows the verdict (`FAKE` or `REAL`), the fake probability, the decision threshold of the chosen model, and a probability bar.
- **Live (real-time client):** the result updates **while the user types**, without pressing any button. It is the real-time client of the project: every change of the text is sent to the model and the result is shown immediately.

The interface loads the models directly (it reuses the code of `api/app.py`), so the FastAPI server does **not** need to be running. The text is cleaned in the same way as in the shared notebook, and each model uses the decision threshold tuned on the validation set.

The interface was tested with DistilBERT and ELECTRA on Windows with Python 3.14 (CPU only).

### Run it
Follow steps 1 to 3 of the FastAPI section above (download the weights into `models/`, create the virtual environment, install PyTorch and `api/requirements.txt`). Then, from the project folder:
```
pip install -r frontend/requirements.txt
python frontend/app_gradio.py
```
Open **http://127.0.0.1:7860** in the browser. Only the models whose weights are in `models/` appear in the model list. The first prediction with a model is slower because the model is loaded then; later predictions are fast. On a CPU the Live tab can lag a little for long texts, because the model runs after every change.

### Screenshots
**Classify tab: a suspicious posting is flagged as fake**

![Classify tab](docs/gradio_classify.png)

**Live tab: the result changes while the same posting is typed**

![Live tab, step 1](docs/gradio_live_1.png)
![Live tab, step 2](docs/gradio_live_2.png)
![Live tab, step 3](docs/gradio_live_3.png)

## Live browser client (bonus)

`client/client.html` is a separate, single-page client for real-time use. It sends the text to the `POST /predict` endpoint of the FastAPI backend while the user types (about 300 ms after the last key press; outdated requests are cancelled) and shows the label, a probability bar with a mark at the decision threshold, the response time and a status line. The model list is read from the API (`GET /models`), and the API address can be changed on the page. In our test it answered in about 56 ms for a short text with DistilBERT on a CPU.

**Run it:** start the backend (`uvicorn api.app:app --reload`, see the FastAPI section) and open `client/client.html` in a browser by double-clicking it. The API allows browser requests (CORS) because it only listens on the local machine.

![Live client, step 1](docs/client_live_1.png)
![Live client, step 2](docs/client_live_2.png)
![Live client, step 3](docs/client_live_3.png)




## Quantization of the best model

`notebooks/quantization_DistilBERT.ipynb` quantizes DistilBERT, the best model of the comparison, and reports the change in **size, speed and accuracy**.

**Method.** PyTorch dynamic quantization (`torch.ao.quantization.quantize_dynamic`): the weights of the 38 linear layers are stored as 8-bit integers instead of 32-bit floats, and activations are quantized on the fly. Embeddings and normalization layers stay in 32 bits. Both models are evaluated on the same test set, with the decision threshold tuned on the validation set for the original model, and timed with the same code on the same CPU (Google Colab). Nothing is trained or tuned on the test set. The results are saved in `results/quantization/`.

| | fp32 (original) | int8 (quantized) | Change |
|---|---|---|---|
| Model size (MB) | 267.9 | 138.7 | -48.2% |
| Inference time (ms per posting, CPU, tokenization included) | 403.5 | 313.0 | -22.4% (1.29x faster) |
| F1 of the fake class | 0.790 | 0.762 | -2.9 points |
| Recall of the fake class | 0.776 | 0.748 | -2.8 points |
| Precision of the fake class | 0.806 | 0.777 | -2.9 points |
| PR-AUC | 0.880 | 0.850 | -3.0 points |

10 of the 2,381 test predictions changed after quantization.

![Size, speed and F1 before and after quantization](docs/13_quantization_DistilBERT.png)

**Discussion**
- **Size** almost halves (-48%), but the model does not become four times smaller, because the embeddings (a large part of DistilBERT) are not quantized.
- **Speed** improves by 1.29 times on the CPU. The time was measured on the first 500 test postings (batch of 32, median of 3 runs after a warm-up) and includes tokenization. It depends on the processor, and it cannot be compared with the GPU time of the comparison table (2.50 ms per posting).
- **Accuracy** drops by about 3 points on every measure, including PR-AUC, which does not depend on the threshold, so this is a real but small loss of quality and not only an effect of the threshold. With 107 fake postings in the test set, 3 postings correspond to about 3 points of recall.
- **Trade-off.** The quantized model keeps most of the quality at about half the size and is faster on a CPU, but its F1 (0.762) is lower than that of the TF-IDF baseline (0.785) and close to that of BERT (0.758), so quantization removes the small advantage DistilBERT had over the baseline. It is a sensible choice only when memory or CPU speed matter more than the last points of F1 and recall.



## Team and roles
| # | Member | GitHub username | Model notebook | Additional responsibility |
|---|---|---|---|---|
| 1 | [Seif eldin khaled] | [seifkhaled2711] | DistilBERT | Data acquisition and preprocessing: shared notebook (data, EDA, split) and TF-IDF baseline; repository management |
| 2 | [Ismail abdelhamid] | [7mmmessi3131-stack] | BERT | Evaluation and visualization: final comparison notebook |
| 3 | [Seif eldin ahmed] | [Seifahmed066] | RoBERTa | Documentation: README and final discussion |
| 4 | [Joudy wael] | [(Jud-wael] | ELECTRA-small | Bonus: FastAPI backend (`api/`) |
| 5 | [Jana adel] | [janaadel3003-cpu] | ALBERT | Bonus: Gradio front end and live browser client (`frontend/`, `client/`) |
| 6 | [Jana reda] | [janareda17-ui] | DeBERTa-v3-small | Bonus: quantization notebook (`notebooks/09_quantization_DistilBERT.ipynb`) |
