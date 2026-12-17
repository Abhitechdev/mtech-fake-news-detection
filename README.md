# Fake News Detection

An M.Tech project exploring how a news classifier combines contextual information from XLNet with local patterns from a FastText and CNN branch. The Flask interface displays both class scores and the words that most affect the output.

![Home screen of the Flask application](docs/news-home.webp)

[Article entry](docs/news-form.webp) · [Prediction and word influence](docs/news-result.webp) · [Validation metrics](results/validation.json)

## Two different experiments

| Experiment | Training articles | Test articles | Correct | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| Original hybrid experiment, as reported in the dissertation | 3,200 | 800 | 784 | 98% |
| Separate CPU validation using rebuilt models | 800 | 200 | 188 | 94% |

The original trained weights were unavailable. The screenshots use the rebuilt model. The new experiment uses a different sample, model implementation and feature extraction settings. Its result cannot establish whether the original score is reproducible.

The original hybrid script fits the scaler before the split, so test data influenced preprocessing. The new implementation splits first. It fits FastText, the CNN, normalization and the final classifier on training data only.

### Validation confusion matrix

| Actual label | Predicted fake | Predicted real |
| --- | ---: | ---: |
| Fake | 94 | 6 |
| Real | 6 | 94 |

The data comes from a [Kaggle distribution](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) of the [ISOT Fake News Dataset](https://onlineacademiccommunity.uvic.ca/isot/datasets/). The validation script shuffles each class with seed 42, skips short entries and duplicate normalized 100-word prefixes, and selects 500 examples per class. It reserves 100 per class for testing. See the [recorded archive hash and counts](results/validation.json).

The encoder uses the final token of frozen XLNet base with a 64-token limit. The CNN uses the mean of each FastText word vector over up to 100 words. A network combines the 768 contextual features with 128 CNN features. The decision threshold for the real class is 0.5.

### Interpreting the interface

The dashboard removes all occurrences of one word at a time and subtracts the new real-class score from the original score. It checks up to 35 distinct words and shows up to eight changes in percentage points. This is a leave-one-word-out sensitivity analysis. The dissertation also discusses SHAP, which is a different method.

Scores reflect patterns in a particular dataset. Source names, article format and writing style may influence results. A random holdout can contain related stories from the same publishers. Independent, time-separated and source-separated tests would be needed to evaluate generalization. Always check factual claims independently.

## Run locally

Tested on Windows with Python 3.11 and CPU inference. From the repository root in PowerShell, create and activate an environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
python FrontEnd/app.py
```

Visit [the home screen](http://127.0.0.1:5000/home) directly. Without trained models the form is disabled. Optional local accounts use a SQLite database in the ignored instance directory. Sessions expire on restart. This is a local research demo.

### Enable predictions

Download the dataset ZIP linked above, containing `Fake.csv` and `True.csv` at the root. Save it as `isot.zip`. Stop the preview server and run the following commands in the same environment.

```powershell
python Backend/rebuild.py isot.zip models
$env:NEWS_MODELS = (Resolve-Path models).Path
python FrontEnd/app.py
```

The first run loads the public `xlnet-base-cased` checkpoint. For offline use, set `XLNET_DIR` to a complete local snapshot with configuration, tokenizer and safetensors weights before running either command. The recorded run used cached base weights. The script writes FastText vectors, PyTorch parameters and validation metrics to the output directory. Scores can vary with library versions and hardware.

### Research files

- `Backend/hybrid.py` and `Backend/rebuild.py` implement the self-contained validation path.
- `Backend/Hybrid_model/`, `Backend/train_model.py` and the BERT and RoBERTa notebooks preserve the earlier experiments. Notebook outputs were cleared for publication. These historical files require separate dependencies, datasets and checkpoints and are outside the tested setup.
- `Backend/XLnet/` and `FrontEnd/saved_model/` include historical tokenizer configuration and standalone XLNet reports. The saved standalone confusion matrix is separate from both hybrid experiments. The text report rounds metrics to two decimals.
- `FrontEnd/legacy_model.py` preserves the original inference path for use only with trusted original artifacts. It requires TensorFlow, scikit-learn, joblib, the original hybrid and CNN H5 files, FastText binary, scaler and local XLNet weights. It is disabled by default.
- The public repository excludes datasets, model weights, personal documents, recordings, credentials and local accounts.

The interface adapts [Dimension by HTML5 UP](https://html5up.net/dimension) under [CC BY 3.0](https://html5up.net/license). Changes include a custom background, local account handling, prediction form and word influence display. Bundled libraries and fonts retain their respective licenses.

