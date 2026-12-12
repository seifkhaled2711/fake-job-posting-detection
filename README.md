# fake-job-posting-detection
Fake Job Posting Detection - Basic of AI Skills project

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
The test set has only 107 fake postings, so differences of one or two points are not reliable. Each model was trained once with one seed. Texts are cut at 256 tokens, so the end of most postings (usually requirements and benefits) is not seen by the transformers. The explainability results (LIME) showed that the transformers can rely on industry words such as "oil" and "gas" rather than on scam wording, which is a risk for generalization. Results come from one dataset (EMSCAD) and period.


## FastAPI backend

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




## Front end and real-time client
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
