# Predicting U.S. Apartment Rents at New Locations

Machine learning models that predict monthly rent from an apartment's size, layout, amenities, and location. Final project for STAT 741 at Hunter College, by Songkai Yuan.

## The question

How well can we predict rent for an apartment at a location the model has never seen?

Many listings in the data come from the same building and have nearly the same rent. A random train/test split would put some of these near-duplicates on both sides and make the results look too good. This project keeps every location entirely in either the training set or the test set, and uses the same grouping in cross-validation.

## Data

- About 99,500 U.S. rental listings, collected from December 2018 to December 2019
- 98,860 listings after cleaning: 78,869 for training and 19,991 for testing
- 77,429 training listings after removing extreme rents and areas (the test set was not filtered)

Source: the "Apartment for Rent Classified" dataset from the UCI Machine Learning Repository. The data file is not included in this repository.

## Method

1. **Cleaning and features:** removed columns that leak the target, built amenity flags, and took the log of the area.
2. **Linear model:** OLS on log rent, with residual diagnostics, BIC forward selection, and robust standard errors.
3. **Tree-based models:** random forest, histogram gradient boosting (HistGB), and XGBoost, tuned with 5-fold cross-validation grouped by location.
4. **Final evaluation:** chose the final model by cross-validated RMSE, then measured its error on the test set with a bootstrap interval.

## Results

Test set error in U.S. dollars. "In range" means the rent ($500 to $5,000) and area (324 to 2,737 sq ft) fall inside the range used for training, which covers 98.2% of test listings.

| Model | RMSE, in range | MAE, in range | R², in range | RMSE, all listings |
|---|---:|---:|---:|---:|
| **HistGB (final model)** | **335** | **230** | **0.73** | **790** |
| XGBoost | 336 | 228 | 0.72 | 780 |
| Random forest | 340 | 232 | 0.72 | 799 |
| OLS on log rent | 458 | 320 | 0.49 | 820 |
| Median baseline | 651 | 467 | -0.04 | 1,060 |

- For listings in range, the final model's RMSE is 27% lower than OLS and 49% lower than the baseline.
- The three tree-based models perform about equally well. Their differences are smaller than the variation between folds.
- Location and apartment size matter most. Amenities add little once these are known.

## Limitations

- **Extreme rents:** 1.8% of test listings fall outside the training range and cause 82% of the squared error. Over all test listings, the final model's RMSE is $790 (95% bootstrap interval: $598 to $1,003), only about 4% lower than OLS.
- **Hyperparameter search:** some of the best values lie at the edge of the ranges tried, so a wider search might improve the results slightly.
- **Age of the data:** the listings are from 2018 and 2019, so the predictions do not reflect current rents.
- **Asking rents:** the data contains advertised rents, not signed leases.

## How to run

1. Install the packages:

   ```bash
   pip install numpy pandas matplotlib seaborn scipy statsmodels scikit-learn xgboost geopandas joblib jupyter
   ```

2. Put `apartments_for_rent_classified_100K.csv` in the same folder as the notebook.
3. Open `apartment_rent_prediction.ipynb` and run all cells. Model tuning took about 35 minutes on the original machine.

The notebook saves figures to `images/`, tables to `tables/`, and the fitted pipeline to `models/`.
