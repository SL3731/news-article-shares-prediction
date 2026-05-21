# News Article Shares Prediction

## Project Objective

This project aims to predict the popularity of online news articles by estimating the number of social media shares using article-level attributes such as title length, content length, comments, keywords, media count, publication weekday, and data channel.

The target variable is:

- `shares`

Because `shares` was highly right-skewed, a log-transformed target `log_shares` was created for model training. 

## Dataset

The dataset contains article-level information including: 

- article metadata such as weekday and data channel
- content features such as number of words, unique tokens, links, images, and videos
- reader engagement such as number of comments
- keyword popularity statistics
- target variable: number of shares

## Exploratory Data Analysis 

Key findings from EDA:

- The target variable `shares` was extremely right-skewed, with a small number of viral articles receiving very high shares.
- A log transformation using `log1p(shares)` made the target distribution more stable and easier to model.
- There were no duplicate rows.
- Identifier/text fields such as `ID` and `URL` were removed from modeling.
- `n_comments`, keyword-related features, links, and image counts showed some relationship with article popularity.
- Most individual correlations with `log_shares` were modest, suggesting popularity is driven by multiple weak signals rather than one dominant feature.

## Data Cleaning and Preprocessing

The following preprocessing steps were applied:

- Removed identifier/text columns not suitable for modelling
- Created `log_shares` as the modelling target
- Split data into training, validation and test sets
- Applied median imputation and scaling to numerical features 
- Applied one-hot encoding to categorical features
- Used Scikit-learn `Pipeline` and `ColumnTransformer` to prevent data leakage 

## Models Tested

Three regression models were evaluated:

1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

## Baseline Model Results 

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 0.6230 | 0.8304 | 0.2087 |
| Random Forest | 0.4902 | 0.7118 | 0.4186 |
| Gradient Boosting | 0.5139 | 0.7214 | 0.4029 |

## Model Selection

Random Forest performed best among the baseline models, with the lowest MAE and RMSE and the highest R² score on the validation set. 

This suggests that Random Forest was better able to capture nonlinear relationships and interactions among article features. 

Tree-based ensemble models significantly outperformed Linear Regression, suggesting that article popularity contains nonlinear relationships and interaction effects that are not fully captured by a linear model. 

## Hyperparameter Tuning

Random Forest was tuned using `RandomizedSearchCV` instead of exhaustive grid search to reduce computational cost while still exploring multiple hyperparameter combinations. 

The tuned parameters included:

- `n_estimators`
- `max_depth` 
- `min_samples_split`
- `min_samples_leaf`

The tuned Random Forest model was then evaluated on the unseen test set. 

## Final Test Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Tuned Random Forest | 0.4848 | 0.6934 | 0.4412 |

The tuned Random Forest improved over the baseline Random Forest, reducing both MAE and RMSE while increasing R².

## Interpretation 

The model achieved an R² score of approximately 0.44 on the unseen test set. 

This indicates that the model explains around 44% of the variation in log-transformed article shares.

This is reasonable for a popularity prediction problem because online article virality and social sharing behaviour are noisy and influenced by many external factors that are not fully captured in the dataset.

## Project Structure 

```text
root/
├── artifacts/
│   ├── best_model.pkl
│   └── metrics.json
├── data/
│   └── online_news_popularity.csv
├── src/
│   ├── config.yaml
│   ├── data_preparation.py
│   └── model_training.py
├── eda.ipynb
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
```

## How to run this Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the full pipeline:

```bash
python main.py
```

## Notes

Model performance is reported on the log-transformed target `log_shares`.

The log transformation reduces the influence of extreme viral outliers while preserving article popularity behaviour, making the regression task more stable. 