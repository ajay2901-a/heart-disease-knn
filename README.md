# Heart disease classification with KNN

How well can a nearest-neighbour classifier distinguish the two heart disease labels in the UCI Cleveland dataset? On a held-out set of 61 records, the model classified **48 correctly**. Always choosing the most frequent training label got 33 right.

![Validation scores by neighbour count and the confusion matrix for 61 held-out records](results.svg)

This is a new Python portfolio implementation of an academic project. It uses only the standard library so the distance calculation, voting, preprocessing and evaluation can all be inspected in [heart_knn.py](heart_knn.py).

## Run the experiment

Use Python 3.10 or later. Run these commands in the project directory.

```sh
python -m unittest -v
python heart_knn.py
python plot_results.py
```

The tests use synthetic rows and run offline. The experiment downloads the UCI archive into memory, verifies the processed Cleveland file and writes [aggregate results](results.json). The final command regenerates the chart. On Windows, you can also use `py` in place of `python`.

For an offline run, download the [UCI archive](https://archive.ics.uci.edu/static/public/45/heart%2Bdisease.zip) and extract the unmodified `processed.cleveland.data` file into a local `data` folder. Then run the following command.

```sh
python heart_knn.py --data data/processed.cleveland.data
```

To check how sensitive the result is to the split, try `python heart_knn.py --seed 7 --output run7.json`. The default seed is 42.

## How the experiment works

1. **Define the target.** Keep all 303 records and 13 features. Map the original label 0 to absence and labels 1–4 to presence.
2. **Set aside the test set.** Split by class to reserve 61 rows for final evaluation. Use the other 242 for model selection.
3. **Fit preprocessing within each fold.** Fill missing numeric values with the training median and missing categories with the training mode. Standardise numeric features and one-hot encode categories so arbitrary category codes do not determine distance. The source has four missing vessel counts and two missing thal values.
4. **Select the neighbour count.** Compare nine odd values of k using five stratified validation folds. Each neighbour has one vote. Rank candidates by mean balanced accuracy, the average of recall for each class. The best score was 82.8% at k = 15.
5. **Evaluate once on the held-out data.** Refit preprocessing on all 242 training examples and compare the selected model with a majority-class baseline. The test covers 33 negative and 28 positive labels.

## What the model missed

| Test metric | 15-neighbour KNN | Majority baseline |
| --- | ---: | ---: |
| Accuracy | 78.7% | 54.1% |
| Balanced accuracy | 79.0% | 50.0% |
| Positive recall | 82.1% | 0.0% |
| Specificity | 75.8% | 100.0% |
| F1 score | 78.0% | 0.0% |

The model missed 5 of the 28 positive labels and flagged 8 of the 33 negative labels incorrectly. With just 61 test examples, a single changed prediction moves accuracy by about 1.6 percentage points. The results come from one split of a small historical dataset and have no independent clinical validation.

**Educational use only.** The target describes the recorded disease label. This experiment does not estimate an individual's future risk or establish early detection. Do not use it for diagnosis or medical decisions.

## Data and reproducibility

Andras Janosi, William Steinbrunn, Matthias Pfisterer and Robert Detrano (1989). [Heart Disease](https://doi.org/10.24432/C52P4X). [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The repository includes the code, synthetic tests and aggregate outputs. The original observations stay outside the repository. See [test_heart_knn.py](test_heart_knn.py) for checks on parsing, missing values, category encoding, voting, fold separation, held-out data leakage and metric calculations.
