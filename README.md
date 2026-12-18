# Predicting age groups from web activity

[Revised notebook in English](Sprint_13_proj_review.ipynb) · [Original Russian notebook](Sprint_13_proj_review.ru.ipynb) · [Russian README](README.ru.md)

Can a user's browsing patterns help distinguish five age groups? A support vector classifier with a radial basis function (RBF) kernel reached **0.8894 macro F1 on 1,166 held-out users**, above the project target of 0.75. Its macro precision was 0.8901 and macro recall was 0.8892.

## From visits to users

After deduplication, the dataset contains 5,826 users and 1,049,995 sessions. The function `build_feature_space` turns each user's visits into shares across 20 website categories and four times of day. It then joins ad activity, browsing depth, primary device and cloud usage to build 28 features per user.

The target `age_category` has five values. Codes 0–4 correspond to under 18, 18–25, 26–40, 41–55 and 56+. The smallest class represents 8.82% of users, the largest 30.31%. Macro F1 gives each age group equal weight.

## Model comparison

A stratified split kept 4,660 users for training and 1,166 for testing, with no user overlap. The table shows five-fold stratified cross-validation on the training users. Only the selected SVC was evaluated on the test set.

| Model | Mean macro F1 ↑ | Standard deviation | Macro precision | Macro recall |
| --- | ---: | ---: | ---: | ---: |
| Stratified random baseline | 0.2150 | 0.0081 | 0.2151 | 0.2153 |
| LinearSVC | 0.7915 | 0.0176 | 0.8177 | 0.7828 |
| Logistic regression | 0.8185 | 0.0182 | 0.8260 | 0.8137 |
| SVC with RBF kernel | **0.9018** | 0.0102 | **0.9076** | **0.8974** |

Grouping device types and filtering features reduced logistic regression's validation macro F1 from 0.8185 to 0.8158. The final search kept the original features. The selected SVC uses `C=1` and `gamma="scale"`.

## Notebooks and review history

| Version | English | Russian |
| --- | --- | --- |
| Revised submission with the feature-building function and replies to the reviewer | [Open](Sprint_13_proj_review.ipynb) | [Open](Sprint_13_proj_review.ru.ipynb) |
| Initial submission with reviewer feedback | [Open](Sprint_13_proj.ipynb) | [Open](Sprint_13_proj.ru.ipynb) |

Both editions retain the review conversation. English figures use the counts and rounded values displayed in the original outputs. The Russian notebooks preserve the original figures. The source category values and feature names stay in Russian where the data and fitted pipeline require them.

## Run the revised notebook

The six input files are **not included**. To rerun the analysis, put them in the repository root or in `/datasets/`. The saved results can be read without those files.

| File | Contents |
| --- | --- |
| `ds_s13_users.csv` | User ID and age group |
| `ds_s13_visits.csv` | Session ID, user ID, date, time of day and site category |
| `ads_activity.csv` | Ad interaction frequency |
| `surf_depth.csv` | Browsing depth per session |
| `primary_device.csv` | Primary device type |
| `cloud_usage.csv` | Cloud service use |

The [original environment](requirements.txt) used Python 3.9. For a fresh Python 3.12 environment, use these versions to keep the same scikit-learn release. Run these commands from the repository root.

```bash
python -m pip install numpy==1.26.4 pandas==2.3.2 scipy==1.14.1 scikit-learn==1.3.2 joblib==1.5.3
python -m pip install matplotlib==3.9.4 seaborn==0.13.2 phik==0.12.5 jupyterlab
python -m jupyter lab Sprint_13_proj_review.ipynb
```

## Reusing the artifacts

`best_model.joblib` includes preprocessing and the SVC. Pass it the user-level features without `age_category`. `preprocessor.joblib` stores preprocessing separately, and `model_metadata.joblib` records the features, scores and scikit-learn version (1.3.2).

`build_feature_space.joblib` references `__main__.build_feature_space`. Run the function definition in the revised notebook before loading that file. The final cells write the artifacts and verify the reloaded model. Run them in a copy to preserve the supplied files, and load only trusted Joblib artifacts.

## License

MIT
