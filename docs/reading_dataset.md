# Reading the Dataset

## Objective
The first step after importing the required libraries is to load the flood prediction dataset into the Python environment. This allows the data to be explored, analyzed, preprocessed, and used for machine learning.

## Dataset
The project uses the file:

- `flood dataset.xlsx`

The dataset contains rainfall and weather-related parameters used to predict flood occurrence.

## Loading the Dataset

The dataset is loaded using the Pandas library.

```python
import pandas as pd

# Read the dataset
dataset = pd.read_excel("flood dataset.xlsx")
```

## Viewing the Data

Display the first few records:

```python
dataset.head()
```

Check the size of the dataset:

```python
dataset.shape
```

View column names and data types:

```python
dataset.info()
```

Generate statistical summary:

```python
dataset.describe()
```

## Outcome

After loading the dataset successfully, the data becomes available for:

- Data visualization
- Exploratory Data Analysis (EDA)
- Data preprocessing
- Machine learning model development
