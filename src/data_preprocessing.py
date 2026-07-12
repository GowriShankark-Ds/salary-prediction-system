import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_and_preprocess():

    data = pd.read_csv(
        "dataset/Salary_dataset.csv"
    )


    # remove missing values
    data.dropna(inplace=True)


    # remove duplicate rows
    data.drop_duplicates(inplace=True)


    # Encode categorical columns

    encoder = LabelEncoder()


    categorical_columns = [
        "Education",
        "Skills"
    ]


    for col in categorical_columns:
        data[col] = encoder.fit_transform(
            data[col]
        )


    X = data.drop(
        "Salary",
        axis=1
    )


    y = data["Salary"]


    return X,y