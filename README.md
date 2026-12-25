# Melbourne Property Price Predictor

Predicts residential sale prices in Melbourne from property features, compares three models, and uses SHAP to explain what drives the predictions.

**Question:** how accurately can a sale price be predicted from a property's size, type, age and location, and which features matter most?

## Results

Scores are from a random 20% hold-out set (2,716 of 13,580 sales).

| Model | MAE | RMSE | R² (log price) |
|:---|---:|---:|---:|
| Linear regression | $270,255 | $1,421,935 | 0.682 |
| Random forest | $181,805 | $298,965 | 0.831 |
| **XGBoost** | **$172,521** | **$281,112** | **0.853** |

The models predict the logarithm of price, and R² is measured on that scale. MAE and RMSE are converted back to dollars.

**What drives the predictions?** The strongest features by average SHAP value are being in the Southern Metropolitan region, distance from the CBD, whether the property is a unit, land size, and number of rooms.

![Predicted and actual sale prices for the XGBoost model](images/predicted_vs_actual.png)

## Approach

1. **Explore** price distributions, suburbs and correlations.
2. **Prepare** the data: log-transform the price, calculate property age at sale, fill missing values, and one-hot encode property type and region. Preprocessing sits inside a scikit-learn pipeline, so it is fitted on training data only.
3. **Compare** linear regression, random forest and XGBoost on the same split.
4. **Explain** the best model with SHAP, overall and for a single property.

## Limitations

- Building area is missing for 47.5% of sales and is filled with the median, which probably hides some of its effect.
- The split is random, so the scores do not show how well the model would predict future sales.
- The data covers January 2016 to September 2017, so the prices are out of date.
- SHAP values describe how the model behaves. They do not show what causes prices to change.

## How to run

Requires Python 3.11 or 3.12. The dataset is included.

```bash
git clone https://github.com/Dauntingbelief/melbourne-property-predictor.git
cd melbourne-property-predictor
pip install -r requirements.txt
jupyter notebook melbourne-property-predictor.ipynb
```

Random forest scores can differ very slightly between computers.

## Files

| File | Contents |
|:---|:---|
| `melbourne-property-predictor.ipynb` | The full analysis, with outputs |
| `melb_data.csv` | 13,580 sales with 21 columns |
| `requirements.txt` | Package versions used |

## Data

[Melbourne Housing Snapshot](https://www.kaggle.com/datasets/dansbecker/melbourne-housing-snapshot) on Kaggle, licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Acknowledgement

The notebook and documentation were revised with assistance from [Claude Code](https://claude.com/claude-code).
