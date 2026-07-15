# Univariate Analysis

## Objective

Univariate analysis studies each feature individually to understand its distribution, central tendency, spread, and presence of outliers before building machine learning models.

## Distribution Plot

Distribution plots help visualize how numerical values are distributed.

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.histplot(dataset["Temp"], kde=True)
plt.title("Temperature Distribution")
plt.show()
```

## Box Plot

Box plots are used to detect outliers in numerical features.

```python
sns.boxplot(x=dataset["Temp"])
plt.title("Temperature Box Plot")
plt.show()
```

## Summary Statistics

Statistical information can be generated using:

```python
dataset.describe()
```

This provides:

- Mean
- Median
- Standard Deviation
- Minimum Value
- Maximum Value
- Quartiles

## Benefits

- Understands the distribution of each feature.
- Detects skewness and outliers.
- Helps choose appropriate preprocessing techniques.
- Improves model performance by identifying data issues before training.

## Outcome

The dataset is analyzed feature by feature, providing valuable insights that guide preprocessing and machine learning model development.
