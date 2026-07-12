import pickle
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from data_preprocessing import load_and_preprocess



X,y = load_and_preprocess()


model = pickle.load(
    open(
        "models/salary_model.pkl",
        "rb"
    )
)


prediction = model.predict(X)



print(
"MAE:",
mean_absolute_error(
    y,
    prediction
)
)


print(
"MSE:",
mean_squared_error(
    y,
    prediction
)
)



rmse = np.sqrt(
    mean_squared_error(
        y,
        prediction
    )
)


print(
"RMSE:",
rmse
)



print(
"R2 Score:",
r2_score(
    y,
    prediction
)
)