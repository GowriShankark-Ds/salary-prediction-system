import pickle
import numpy as np



model = pickle.load(
    open(
        "models/salary_model.pkl",
        "rb"
    )
)



experience = float(
    input("Enter Experience: ")
)


education = int(
    input(
    "Enter Education Level: "
    )
)


skills = int(
    input(
    "Enter Skill Level: "
    )
)



input_data = np.array(
[
[
experience,
education,
skills
]
]
)



result = model.predict(
    input_data
)



print(
f"Predicted Salary: ₹{result[0]:,.2f}"
)